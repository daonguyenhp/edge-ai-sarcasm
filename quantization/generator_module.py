"""
GIAI ĐOẠN 3 — generator_module.py
==================================
Chứa toàn bộ logic tiền xử lý (text + ảnh) và hàm generator cung cấp
Representative Dataset cho TFLiteConverter.
"""

import json
import os
import numpy as np
import tensorflow as tf

from config_module import (
    IMAGE_SIZE,
    N_REPRESENTATIVE_SAMPLES,
    REPRESENTATIVE_SAMPLES_JSON,
    REPRESENTATIVE_IMAGES_DIR,
)


# ---------------------------------------------------------------------------
# TIỀN XỬ LÝ VĂN BẢN
# ---------------------------------------------------------------------------
# GHI CHÚ: KHÔNG cần tự tokenize/pad text nữa. File dữ liệu thật
# (vimmsd-train-preprocessed.json, do nhóm tự chạy Giai đoạn 1 sinh ra) đã có
# sẵn field "token_ids" — chuỗi số nguyên đã tokenize + pad đúng MAX_LEN=64,
# dùng CHÍNH XÁC pipeline thật (kể cả từ điển teencode tùy chỉnh mà trước đó
# tôi không có). Dùng trực tiếp token_ids này AN TOÀN HƠN việc tôi tự viết lại
# encode_and_pad() (đã có rủi ro lệch teencode ở bản trước) — nên hàm
# encode_and_pad cũ đã được loại bỏ khỏi luồng chính, xem representative_samples.json.


# ---------------------------------------------------------------------------
# TIỀN XỬ LÝ ẢNH
# Đã xác nhận CHÍNH XÁC từ data_preprocessing/image_utils.py (hàm process_image):
#   - BGR (cv2.imread) -> RGB (cv2.cvtColor)
#   - resize về IMAGE_SIZE=(112,112) bằng cv2.INTER_AREA
#   - chuẩn hóa: (pixel / 127.5) - 1.0   -> về khoảng [-1, 1]
# ---------------------------------------------------------------------------
def load_and_preprocess_image(image_path: str) -> np.ndarray:
    img = tf.io.read_file(image_path)
    # decode_image trả về RGB sẵn (khác cv2.imread mặc định trả BGR rồi mới
    # convert sang RGB) -> kết quả cuối cùng vẫn là RGB, khớp với gốc.
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    # method="area" tương đương gần nhất với cv2.INTER_AREA trong TensorFlow
    img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE], method="area")
    img = tf.cast(img, tf.float32)

    img = (img / 127.5) - 1.0   # xác nhận từ image_utils.py, KHÔNG còn là giả định

    return img.numpy()


# ---------------------------------------------------------------------------
# REPRESENTATIVE DATASET — 150 mẫu thật đã chuẩn bị (representative_samples.json)
# Lấy stratified theo nhãn từ vimmsd-train-preprocessed.json:
#   not-sarcasm: 70 | multi-sarcasm: 50 | image-sarcasm: 15 | text-sarcasm: 15
# (Nhãn chỉ dùng để lấy mẫu đa dạng, KHÔNG dùng trong quá trình calibrate —
# calibration không cần label.)
# ---------------------------------------------------------------------------
def representative_dataset_gen():
    """
    Yield từng mẫu dưới dạng list 3 phần tử, ĐÚNG THỨ TỰ input thật đã xác
    minh bằng thực nghiệm (xem MODEL_INPUT_ORDER trong config_module.py):
        [text_custom_array, image_array, text_ft_array]
    (KHÔNG phải [text_custom, text_ft, image] như thứ tự khai báo Keras —
    TFLiteConverter đã tự sắp xếp lại đồ thị, xem ghi chú trong config_module.py)
    """
    with open(REPRESENTATIVE_SAMPLES_JSON, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if not os.path.isdir(REPRESENTATIVE_IMAGES_DIR):
        raise FileNotFoundError(
            f"Không tìm thấy thư mục ảnh '{REPRESENTATIVE_IMAGES_DIR}'. "
            f"Cần đặt 150 ảnh trong representative_images_needed.txt vào thư mục "
            f"này (hoặc chỉnh lại REPRESENTATIVE_IMAGES_DIR trong config_module.py)."
        )

    n = min(N_REPRESENTATIVE_SAMPLES, len(samples))
    missing = []

    for sample in samples[:n]:
        image_path = os.path.join(REPRESENTATIVE_IMAGES_DIR, sample["image_filename"])
        if not os.path.isfile(image_path):
            missing.append(sample["image_filename"])
            continue

        # token_ids lấy TRỰC TIẾP từ vimmsd-train-preprocessed.json, không tự
        # tokenize lại -> đảm bảo khớp 100% với pipeline thật đã dùng lúc train
        text_ids = np.array(sample["token_ids"], dtype=np.int32)
        text_ids = np.expand_dims(text_ids, axis=0)          # (1, 64)

        img = load_and_preprocess_image(image_path)
        img = np.expand_dims(img, axis=0)                    # (1, 112, 112, 3)

        # THỨ TỰ ĐÃ XÁC MINH THẬT (xem MODEL_INPUT_ORDER trong config_module.py):
        # input(0)=text_custom, input(1)=images, input(2)=text_ft
        # text_custom và text_ft dùng CHUNG 1 chuỗi chỉ số (đã xác nhận từ code gốc)
        yield [text_ids, img, text_ids]

    if missing:
        raise FileNotFoundError(
            f"Thiếu {len(missing)}/{n} file ảnh trong '{REPRESENTATIVE_IMAGES_DIR}'. "
            f"Vài file đầu tiên bị thiếu: {missing[:5]}"
        )
