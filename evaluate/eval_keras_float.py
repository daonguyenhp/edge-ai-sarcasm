"""
eval_keras_float.py
=====================
Đánh giá Accuracy / Macro F1 / Micro F1 của model Keras FLOAT32 gốc
(best_model_keras.h5) trên tập test 1400 mẫu — dùng làm baseline cho Bảng A.

Cách dùng:
    python eval_keras_float.py

Yêu cầu file/thư mục cùng cấp (hoặc chỉnh IMAGES_DIR bên dưới):
    - best_model_keras.h5
    - gather_embedding.py   (định nghĩa custom layer GatherEmbedding)
    - test1400_samples.json (danh sách mẫu: image_filename, token_ids, label_idx)
    - test1400_images/      (folder chứa 1400 ảnh thật, khớp image_filename)
"""

import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, classification_report

from gather_embedding import GatherEmbedding

# ---------------------------------------------------------------------------
KERAS_MODEL_PATH = "best_model_keras.h5"
TEST_SAMPLES_JSON = "test1400_samples.json"
IMAGES_DIR = "test1400_images/"
IMAGE_SIZE = 112
LABEL_NAMES = ["not-sarcasm", "text-sarcasm", "image-sarcasm", "multi-sarcasm"]
BATCH_SIZE = 32  # chạy theo batch cho nhanh, không ảnh hưởng kết quả
# ---------------------------------------------------------------------------


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """Đúng công thức đã xác nhận từ data_preprocessing/image_utils.py:
    BGR->RGB, resize INTER_AREA, chuẩn hóa về [-1, 1]."""
    img = tf.io.read_file(image_path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE], method="area")
    img = tf.cast(img, tf.float32)
    img = (img / 127.5) - 1.0
    return img.numpy()


def main():
    print("Đang load model Keras Float32...")
    model = tf.keras.models.load_model(
        KERAS_MODEL_PATH, custom_objects={"GatherEmbedding": GatherEmbedding}
    )

    with open(TEST_SAMPLES_JSON, "r", encoding="utf-8") as f:
        samples = json.load(f)
    print(f"Tổng số mẫu test: {len(samples)}")

    y_true = []
    y_pred = []
    missing = []

    text_batch, image_batch, label_batch, name_batch = [], [], [], []

    def flush_batch():
        if not text_batch:
            return
        text_arr = np.array(text_batch, dtype=np.int32)
        image_arr = np.array(image_batch, dtype=np.float32)
        logits = model(
            {"text_custom": text_arr, "text_ft": text_arr, "images": image_arr},
            training=False,
        ).numpy()
        preds = np.argmax(logits, axis=1)
        y_pred.extend(preds.tolist())
        y_true.extend(label_batch)
        text_batch.clear()
        image_batch.clear()
        label_batch.clear()

    for i, s in enumerate(samples):
        img_path = f"{IMAGES_DIR}/{s['image_filename']}"
        try:
            img = load_and_preprocess_image(img_path)
        except Exception:
            missing.append(s["image_filename"])
            continue

        text_batch.append(s["token_ids"])
        image_batch.append(img)
        label_batch.append(s["label_idx"])

        if len(text_batch) >= BATCH_SIZE:
            flush_batch()

        if (i + 1) % 200 == 0:
            print(f"  Đã xử lý {i + 1}/{len(samples)} mẫu...")

    flush_batch()

    if missing:
        print(f"\nCẢNH BÁO: thiếu {len(missing)} ảnh, đã bỏ qua. Vài file đầu: {missing[:5]}")

    print(f"\nSố mẫu thực tế đánh giá được: {len(y_true)}")

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    micro_f1 = f1_score(y_true, y_pred, average="micro")

    print("\n===== KẾT QUẢ FLOAT32 (Keras) =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print(f"Micro F1 : {micro_f1:.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4))

    with open("result_keras_float.json", "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": acc,
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "n_samples": len(y_true),
            "n_missing": len(missing),
        }, f, ensure_ascii=False, indent=2)
    print("\nĐã lưu result_keras_float.json")


if __name__ == "__main__":
    main()
