"""
compare_esp32_pc.py
=====================
Bước C — Cầu nối server <-> board:
So sánh dự đoán của model_int8.tflite chạy trên PC với log thật từ ESP32,
trên đúng các mẫu đã nhúng sẵn trong main/test_samples.cc.

Cách dùng:
    1. Đặt file main/test_samples.cc (bản ĐANG chạy trên board) cùng thư mục.
    2. Chép log Serial Monitor thật, điền vào ESP32_LOG bên dưới (xem hướng dẫn).
    3. python compare_esp32_pc.py
"""

import re
import json
import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
TFLITE_MODEL_PATH = "model_int8.tflite"
TEST_SAMPLES_CC_PATH = "test_samples.cc"

# ---------------------------------------------------------------------------
# ĐIỀN TỪ LOG SERIAL MONITOR THẬT CỦA ESP32 VÀO ĐÂY
# Với MỖI mẫu (theo đúng thứ tự in ra trên board, "Mau 1/8", "Mau 2/8"...),
# điền lớp dự đoán (0-3) mà board in ra. Ví dụ log board in:
#   "Du doan: text-sarcasm (logit=2.3401) | DUNG | Latency: 1400.123 ms"
# -> tra "text-sarcasm" = 1 theo LABEL_NAMES bên dưới, điền vào list này
# theo ĐÚNG THỨ TỰ mẫu (index 0 = "Mau 1/8", index 1 = "Mau 2/8", ...).
# ---------------------------------------------------------------------------
LABEL_NAMES = ["not-sarcasm", "text-sarcasm", "image-sarcasm", "multi-sarcasm"]

ESP32_PREDICTED_LABELS = [
    3, 0, 3, 0, 0, 3, 0, 0,
]

ESP32_LATENCY_MS = [
    1392.133, 1392.514, 1391.938, 1393.384, 1393.177, 1392.001, 1393.751, 1393.633,
]


def parse_test_samples_cc(path: str):
    """Đọc trực tiếp file .cc, trích xuất 3 mảng bằng regex — không cần biên
    dịch C++, chỉ cần parse text."""
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # g_test_images[kNumTestSamples][kTestImagePixels] = { {a,b,c,...}, {...}, ... };
    images_match = re.search(
        r"g_test_images\[.*?\]\s*=\s*\{(.*?)\};", content, re.DOTALL
    )
    tokens_match = re.search(
        r"g_test_token_ids\[.*?\]\s*=\s*\{(.*?)\};", content, re.DOTALL
    )
    labels_match = re.search(
        r"g_test_true_labels\[.*?\]\s*=\s*\{(.*?)\};", content, re.DOTALL
    )
    names_match = re.search(
        r"g_test_image_names\[.*?\]\s*=\s*\{(.*?)\};", content, re.DOTALL
    )

    def extract_int_rows(block: str):
        rows = re.findall(r"\{([^{}]*)\}", block)
        return [np.array([int(x) for x in row.split(",") if x.strip()], dtype=np.int64) for row in rows]

    images = extract_int_rows(images_match.group(1))
    tokens = extract_int_rows(tokens_match.group(1))
    labels = [int(x) for x in labels_match.group(1).split(",") if x.strip()]
    names = re.findall(r'"([^"]+)"', names_match.group(1))

    return images, tokens, labels, names


def main():
    images, tokens, true_labels, names = parse_test_samples_cc(TEST_SAMPLES_CC_PATH)
    n = len(images)
    print(f"Đã đọc {n} mẫu từ {TEST_SAMPLES_CC_PATH}")

    if len(ESP32_PREDICTED_LABELS) != n:
        print(f"\n!!! CHƯA ĐIỀN ĐỦ ESP32_PREDICTED_LABELS (cần {n} giá trị, "
              f"hiện có {len(ESP32_PREDICTED_LABELS)}) — điền xong rồi chạy lại script này.")
        return

    interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    idx_text_custom = next(d["index"] for d in input_details if "text_custom" in d["name"])
    idx_text_ft = next(d["index"] for d in input_details if "text_ft" in d["name"])
    idx_images = next(d["index"] for d in input_details if "images" in d["name"])
    idx_output = output_details[0]["index"]

    n_match = 0
    print(f"\n{'Mau':<4}{'Ten anh':<45}{'That':<15}{'PC-INT8':<15}{'ESP32':<15}{'Khop?'}")
    print("-" * 110)

    for i in range(n):
        # anh nhung san la RGB888 uint8 [0,255], can chuan hoa (px/127.5)-1.0
        # dung y het cong thuc trong fill_input_tensors() cua app_main.cc
        img_float = (images[i].astype(np.float32) / 127.5) - 1.0
        img_float = img_float.reshape(1, 112, 112, 3)
        text_arr = tokens[i].astype(np.int32).reshape(1, -1)

        interpreter.set_tensor(idx_text_custom, text_arr)
        interpreter.set_tensor(idx_text_ft, text_arr)
        interpreter.set_tensor(idx_images, img_float)
        interpreter.invoke()
        logits = interpreter.get_tensor(idx_output)[0]
        pc_pred = int(np.argmax(logits))

        esp_pred = ESP32_PREDICTED_LABELS[i]
        match = (pc_pred == esp_pred)
        n_match += int(match)

        print(f"{i+1:<4}{names[i][:43]:<45}{LABEL_NAMES[true_labels[i]]:<15}"
              f"{LABEL_NAMES[pc_pred]:<15}{LABEL_NAMES[esp_pred]:<15}{'✓' if match else '✗ LỆCH'}")

    print("-" * 110)
    print(f"\nSố mẫu KHỚP giữa PC (INT8) và ESP32: {n_match}/{n}")
    if n_match == n:
        print("=> On-device inference khớp hoàn toàn với quantized model trên PC.")
    else:
        print("=> CÓ LỆCH — cần kiểm tra lại: thứ tự input trong app_main.cc, "
              "công thức chuẩn hóa ảnh, hoặc dtype input/output trên board "
              "có đúng như đã xác nhận ở Giai đoạn 3 không.")


if __name__ == "__main__":
    main()