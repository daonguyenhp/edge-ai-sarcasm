"""
GIAI ĐOẠN 3 — exporter_module.py
=================================
Chứa logic gọi TFLiteConverter để lượng tử hóa INT8, và hàm kiểm tra lại
model .tflite sau khi xuất ra (dtype/scale/zero_point của input-output).
"""

import tensorflow as tf

from config_module import OUTPUT_TFLITE_PATH


def convert_to_tflite_int8(model: tf.keras.Model, representative_dataset_fn) -> bytes:
    """
    model                   : model Keras đã load (từ best_model_keras.h5)
    representative_dataset_fn : hàm generator (representative_dataset_gen trong
                                 generator_module.py), PHẢI đã có dữ liệu thật
                                 (không còn raise NotImplementedError)
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_fn

    # Ép toàn bộ operator hỗ trợ được sang INT8 — nếu có op không quantize được,
    # converter báo lỗi rõ ràng thay vì âm thầm giữ lại float (dễ debug hơn nhiều
    # so với việc phát hiện ra sau khi đã build C-array và nạp lên ESP32).
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

    # QUAN TRỌNG: KHÔNG set inference_input_type / inference_output_type = tf.int8
    # ở đây. 2 input text_custom/text_ft là CHỈ SỐ TỪ VỰNG (0-10000), không phải
    # giá trị kích hoạt — nếu ép toàn bộ input về int8 (chỉ chứa được -128..127),
    # chỉ số > 127 sẽ bị cắt xén sai hoàn toàn. Để mặc định, TFLite Converter tự
    # chèn node Quantize/Dequantize ở input ảnh, còn 2 input text vẫn giữ nguyên
    # int32 khi vào lớp Embedding — đây là cách làm đúng cho model có Embedding.

    tflite_model = converter.convert()

    with open(OUTPUT_TFLITE_PATH, "wb") as f:
        f.write(tflite_model)

    print(f"\nĐã lưu model lượng tử hóa tại: {OUTPUT_TFLITE_PATH}")
    print(f"Kích thước file: {len(tflite_model) / 1024:.1f} KB")

    return tflite_model


def inspect_tflite_model(tflite_model_bytes: bytes) -> None:
    """
    Kiểm tra lại model sau khi quantize (input/output dtype, quantization params).
    Chạy bước này để biết chắc dtype/scale/zero_point trước khi viết code C++ ở
    Giai đoạn 4 — đoán sai dtype ở đây sẽ khiến code C++ đưa dữ liệu sai định
    dạng vào Invoke() mà không báo lỗi rõ ràng.
    """
    interpreter = tf.lite.Interpreter(model_content=tflite_model_bytes)
    interpreter.allocate_tensors()

    print("\n=== INPUT DETAILS ===")
    for detail in interpreter.get_input_details():
        print(f"  name={detail['name']}, shape={detail['shape']}, "
              f"dtype={detail['dtype']}, quantization={detail['quantization']}")

    print("\n=== OUTPUT DETAILS ===")
    for detail in interpreter.get_output_details():
        print(f"  name={detail['name']}, shape={detail['shape']}, "
              f"dtype={detail['dtype']}, quantization={detail['quantization']}")
