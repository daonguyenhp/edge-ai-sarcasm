// app_main.cc
// ============
// GIAI ĐOẠN 4 — Triển khai suy luận (inference) trên ESP32-S3 bằng
// TensorFlow Lite for Microcontrollers (TFLM) + ESP-NN.
//
// !!! CÁC CHỖ CÒN ĐÁNH DẤU "TODO" BÊN DƯỚI BẮT BUỘC PHẢI ĐIỀN TRƯỚC KHI BUILD !!!
// Xem phần tổng hợp "CÁC VIỆC CÒN THIẾU" ở cuối file.

#include <cstdio>
#include <cstring>

#include "test_samples.h"

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

static const char *TAG = "sarcasm_infer";

// ---------------------------------------------------------------------------
// CẤU HÌNH — khớp với config_module.py bên Giai đoạn 3
// ---------------------------------------------------------------------------
namespace {
constexpr int kMaxLen        = 64;     // MAX_LEN trong config_module.py
constexpr int kImageSize     = 112;    // IMAGE_SIZE trong config_module.py
constexpr int kImageChannels = 3;
constexpr int kNumClasses    = 4;

// TODO: KÍCH THƯỚC TENSOR ARENA — giá trị 512*1024 (512KB) chỉ là điểm khởi
// đầu tạm thời, CHƯA được đo thật. Cách xác định chính xác: chạy thử với giá
// trị này, nếu interpreter->AllocateTensors() báo lỗi thiếu bộ nhớ, tăng dần
// lên (vd 768KB, 1MB...). Nếu chạy được, có thể đo dung lượng thật sự dùng
// bằng interpreter->arena_used_bytes() (in ra ở cuối hàm setup_model() bên
// dưới) rồi giảm kArenaSize xuống sát mức đó để tiết kiệm PSRAM.
constexpr size_t kTensorArenaSize = 900 * 1024;

}  // namespace

// Tensor Arena PHẢI cấp phát trên PSRAM (không phải SRAM nội bộ chỉ có ~512KB) —
// đúng kỹ thuật mô tả trong IDEA.md.
static uint8_t *g_tensor_arena = nullptr;

static const tflite::Model *g_model = nullptr;
static tflite::MicroInterpreter *g_interpreter = nullptr;

// Con trỏ tới các input tensor — gán trong setup_model() sau khi kiểm tra
// thứ tự thật sự (xem TODO ở RegisterOps / setup_model bên dưới).
static TfLiteTensor *g_input_text_custom = nullptr;
static TfLiteTensor *g_input_text_ft     = nullptr;
static TfLiteTensor *g_input_image       = nullptr;
static TfLiteTensor *g_output            = nullptr;

// ---------------------------------------------------------------------------
// ĐĂNG KÝ OPERATOR
// Keras Embedding (kể cả mask_zero=False) sinh LESS + SELECT_V2 clamp index INT32
// → TFLM SelectV2 không hỗ trợ INT32, Invoke() fail (đúng lỗi monitor đã thấy).
// Fix đúng: re-export bằng GatherEmbedding → graph chỉ còn GATHER; khi đó có thể
// bỏ AddLess/AddSelectV2. Giữ đăng ký tạm thời để bản .tflite cũ vẫn Allocate được.
// Conv1D(k=1) thay Dense: hết PACK / REDUCE_PROD / SHAPE.
// Xác nhận: python tools/list_tflite_ops.py model_int8.tflite
// ---------------------------------------------------------------------------
constexpr int kNumOps = 15;
using OpResolver = tflite::MicroMutableOpResolver<kNumOps>;

static TfLiteStatus RegisterOps(OpResolver &resolver) {
    TF_LITE_ENSURE_STATUS(resolver.AddAdd());               // residual (+ Embedding index path bản cũ)
    TF_LITE_ENSURE_STATUS(resolver.AddConcatenation());     // Concatenate (2 nhánh + hybrid embedding)
    TF_LITE_ENSURE_STATUS(resolver.AddConv2D());
    TF_LITE_ENSURE_STATUS(resolver.AddDepthwiseConv2D());
    TF_LITE_ENSURE_STATUS(resolver.AddDequantize());        // trả logits float ra ngoài
    TF_LITE_ENSURE_STATUS(resolver.AddExpandDims());        // Conv1D nhánh text lower qua Conv2D
    TF_LITE_ENSURE_STATUS(resolver.AddFullyConnected());    // các lớp Dense classifier
    TF_LITE_ENSURE_STATUS(resolver.AddGather());            // Embedding / GatherEmbedding lookup
    TF_LITE_ENSURE_STATUS(resolver.AddLess());              // bản .tflite cũ (Keras Embedding); bỏ sau GatherEmbedding
    TF_LITE_ENSURE_STATUS(resolver.AddMean());              // GlobalAveragePooling2D
    TF_LITE_ENSURE_STATUS(resolver.AddPad());                // padding trước stride-2 block
    TF_LITE_ENSURE_STATUS(resolver.AddQuantize());           // nhận ảnh float32 rồi tự quantize
    TF_LITE_ENSURE_STATUS(resolver.AddReduceMax());          // GlobalMaxPooling1D nhánh text
    TF_LITE_ENSURE_STATUS(resolver.AddReshape());
    TF_LITE_ENSURE_STATUS(resolver.AddSelectV2());          // bản .tflite cũ; bỏ sau GatherEmbedding
    return kTfLiteOk;
}

// ---------------------------------------------------------------------------
// KHỞI TẠO MODEL + INTERPRETER
// ---------------------------------------------------------------------------
static bool setup_model() {
    g_model = tflite::GetModel(g_sarcasm_model);
    if (g_model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model schema version %ld không khớp TFLM hỗ trợ (%d)",
                 g_model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }

    // Cấp phát Tensor Arena trên PSRAM — đúng kỹ thuật IDEA.md mô tả, KHÔNG
    // dùng SRAM nội bộ (chỉ ~512KB, không đủ cho ma trận trung gian CNN).
    g_tensor_arena = static_cast<uint8_t *>(
        heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM));
    if (g_tensor_arena == nullptr) {
        ESP_LOGE(TAG, "Cấp phát Tensor Arena trên PSRAM thất bại (%d bytes). "
                      "Kiểm tra board có PSRAM và đã bật CONFIG_SPIRAM trong "
                      "menuconfig chưa.", (int)kTensorArenaSize);
        return false;
    }

    static OpResolver resolver;
    if (RegisterOps(resolver) != kTfLiteOk) {
        ESP_LOGE(TAG, "Đăng ký operator thất bại.");
        return false;
    }

    static tflite::MicroInterpreter static_interpreter(
        g_model, resolver, g_tensor_arena, kTensorArenaSize);
    g_interpreter = &static_interpreter;

    if (g_interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors() thất bại — thường do: (1) thiếu operator "
                      "trong RegisterOps(), xem log phía trên để biết op nào bị "
                      "thiếu; hoặc (2) kTensorArenaSize quá nhỏ.");
        return false;
    }

    ESP_LOGI(TAG, "AllocateTensors() thành công. Arena thực tế đã dùng: %d / %d bytes",
             (int)g_interpreter->arena_used_bytes(), (int)kTensorArenaSize);

    // ------------------------------------------------------------------
    // THỨ TỰ INPUT ĐÃ XÁC MINH BẰNG THỰC NGHIỆM (chạy interpreter.get_input_details()
    // trên model_int8.tflite thật ở Giai đoạn 3) — KHÔNG giống thứ tự khai báo
    // trong Keras (text_custom, text_ft, images). TFLiteConverter tự sắp xếp lại,
    // thứ tự THẬT là:
    //   input(0) = text_custom : (1, 64)          int32
    //   input(1) = images       : (1, 112, 112, 3) float32
    //   input(2) = text_ft      : (1, 64)          int32
    // (Xem MODEL_INPUT_ORDER trong quantization/config_module.py — nếu bạn dùng
    // model .tflite mới sau này, PHẢI kiểm tra lại thứ tự này, converter có thể
    // sắp xếp khác đi nếu đổi kiến trúc.)
    // ------------------------------------------------------------------
    g_input_text_custom = g_interpreter->input(0);
    g_input_image        = g_interpreter->input(1);
    g_input_text_ft     = g_interpreter->input(2);
    g_output              = g_interpreter->output(0);

    ESP_LOGI(TAG, "input(0) text_custom type=%d", g_input_text_custom->type);
    ESP_LOGI(TAG, "input(1) images type=%d", g_input_image->type);
    ESP_LOGI(TAG, "input(2) text_ft type=%d", g_input_text_ft->type);
    ESP_LOGI(TAG, "output type=%d, scale=%f, zero_point=%d",
             g_output->type, g_output->params.scale, g_output->params.zero_point);

    return true;
}

// ---------------------------------------------------------------------------
// NẠP DỮ LIỆU ĐẦU VÀO
// GHI CHÚ QUAN TRỌNG (đã cập nhật sau khi chạy thử Giai đoạn 3 trên model thật):
// Input ảnh KHÔNG phải int8 như dự đoán ban đầu — nó vẫn là float32 ở biên
// ngoài (TFLiteConverter tự chèn node Quantize bên trong graph khi không ép
// inference_input_type=int8, đúng như thiết kế đã chọn). Vì vậy KHÔNG cần tự
// tay lượng tử hóa ảnh nữa — chỉ cần đưa float32 đã chuẩn hóa [-1,1] vào thẳng.
//
// TODO: đây mới chỉ là interface nhận buffer ảnh RGB888 [0,255] + text đã
// tokenize sẵn. Nguồn dữ liệu thật (camera / ảnh test cố định / đọc từ SD
// card...) CHƯA được xác định — cần bạn cho biết ESP32-S3 sẽ lấy ảnh + text
// đầu vào từ đâu trong thực tế triển khai.
// ---------------------------------------------------------------------------
static void fill_input_tensors(const int32_t *text_token_ids,  // độ dài = kMaxLen
                                const uint8_t *rgb888_image) {  // độ dài = 112*112*3, RGB888 [0,255]
    // --- Text: 2 input dùng CHUNG 1 chuỗi chỉ số (đã xác nhận từ code PyTorch gốc) ---
    std::memcpy(g_input_text_custom->data.i32, text_token_ids,
                kMaxLen * sizeof(int32_t));
    std::memcpy(g_input_text_ft->data.i32, text_token_ids,
                kMaxLen * sizeof(int32_t));

    // --- Ảnh: chuẩn hóa (pixel/127.5) - 1.0 -> [-1,1], ĐÃ XÁC NHẬN từ
    // data_preprocessing/image_utils.py (hàm process_image), ghi thẳng
    // float32 vào tensor, KHÔNG tự lượng tử hóa tay.
    const int n_pixels = kImageSize * kImageSize * kImageChannels;
    for (int i = 0; i < n_pixels; ++i) {
        g_input_image->data.f[i] = (rgb888_image[i] / 127.5f) - 1.0f;
    }
}

// ---------------------------------------------------------------------------
// CHẠY INFERENCE + ĐO HIỆU NĂNG (PROFILING)
// Đúng kỹ thuật mô tả trong IDEA.md: esp_timer_get_time() quanh Invoke(),
// esp_get_free_heap_size() để ghi nhận Memory Footprint.
// ---------------------------------------------------------------------------
static void run_inference_and_profile(int expected_label, const char* image_name) {
    size_t free_heap_before = esp_get_free_heap_size();
    int64_t t_start = esp_timer_get_time();  // micro-giây

    TfLiteStatus invoke_status = g_interpreter->Invoke();

    int64_t t_end = esp_timer_get_time();
    size_t free_heap_after = esp_get_free_heap_size();

    if (invoke_status != kTfLiteOk) {
        ESP_LOGE(TAG, "Invoke() thất bại.");
        return;
    }

    double latency_ms = (t_end - t_start) / 1000.0;

    ESP_LOGI(TAG, "===== KẾT QUẢ PROFILING =====");
    ESP_LOGI(TAG, "Latency (Invoke): %.3f ms", latency_ms);
    ESP_LOGI(TAG, "Free heap truoc: %d bytes | sau: %d bytes | chenh lech: %d bytes",
             (int)free_heap_before, (int)free_heap_after,
             (int)(free_heap_before - free_heap_after));

    // Output là logits thô FLOAT32 (không có Softmax) — đúng kiến trúc gốc.
    // (Đã xác nhận thật: output vẫn float32 vì không ép inference_output_type=int8
    // ở Giai đoạn 3 — TFLite tự chèn node Dequantize bên trong, trả logits float
    // ra ngoài, KHÔNG cần tự tay dequantize nữa.)
    // Muốn ra xác suất thì phải tự áp Softmax ở phía C++ (KHÔNG có trong model,
    // vì bản Keras/PyTorch gốc cũng không có).
    int best_class = 0;
    float best_logit = g_output->data.f[0];
    for (int i = 1; i < kNumClasses; ++i) {
        if (g_output->data.f[i] > best_logit) {
            best_logit = g_output->data.f[i];
            best_class = i;
        }
    }
    // Thứ tự lớp: 0=not-sarcasm, 1=text-sarcasm, 2=image-sarcasm, 3=multi-sarcasm
    // (theo mapping_artifacts/preprocessing_mappings.json)
    ESP_LOGI(TAG, "Mẫu: %s | Dự đoán: %d | Thực tế: %d (logit=%.4f)", 
             image_name, best_class, expected_label, best_logit);
}

// ---------------------------------------------------------------------------
// ENTRY POINT
// ---------------------------------------------------------------------------
extern "C" void app_main(void) {
    ESP_LOGI(TAG, "Khoi tao model...");
    if (!setup_model()) {
        ESP_LOGE(TAG, "setup_model() that bai, dung chuong trinh.");
        return;
    }

   ESP_LOGI(TAG, "Bat dau chay test tren %d mau...", kNumTestSamples);

    for (int i = 0; i < kNumTestSamples; ++i) {
        ESP_LOGI(TAG, "--- Dang xu ly mau %d ---", i);

        // Nạp dữ liệu text và ảnh thật vào tensor
        fill_input_tensors(g_test_token_ids[i], g_test_images[i]);

        // Chạy suy luận và in kết quả đối chiếu
        run_inference_and_profile(g_test_true_labels[i], g_test_image_names[i]);

        // Nhường CPU cho IDLE reset TWDT giữa các mẫu (không nằm trong đo Invoke).
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}
