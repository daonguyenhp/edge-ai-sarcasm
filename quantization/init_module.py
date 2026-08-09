"""
GIAI ĐOẠN 3 — init_module.py
=============================
File khởi tạo, gom lại các hàm/hằng số quan trọng để import gọn hơn từ bên
ngoài package quantization/, ví dụ:

    from quantization import representative_dataset_gen, convert_to_tflite_int8

LƯU Ý VỀ CÁCH DÙNG:
- Nếu bạn chỉ chạy trực tiếp `python quantize_pipeline.py` bên trong thư mục
  quantization/ (như hướng dẫn ở quantize_pipeline.py), thì KHÔNG cần đụng tới
  file này — 4 file kia tự import lẫn nhau bằng import thường (import tuyệt đối),
  không cần package.
- Nếu bạn muốn import quantization/ như một package Python thật sự từ nơi khác
  trong project (ví dụ from thư mục gốc), cần ĐỔI TÊN file này thành `__init__.py`
  (Python chỉ nhận diện đúng tên `__init__.py`, không nhận `init_module.py`),
  và khi đó các import bên trong 4 file kia cần đổi thành import tương đối
  (ví dụ `from .config_module import ...` thay vì `from config_module import ...`).
"""

from config_module import (
    KERAS_MODEL_PATH,
    TOKENIZER_VOCAB_PATH,
    OUTPUT_TFLITE_PATH,
    MAX_LEN,
    PAD_TOKEN,
    UNK_TOKEN,
    IMAGE_SIZE,
    N_REPRESENTATIVE_SAMPLES,
    MODEL_INPUT_ORDER,
)
from generator_module import (
    load_word_index,
    encode_and_pad,
    load_and_preprocess_image,
    representative_dataset_gen,
)
from exporter_module import (
    convert_to_tflite_int8,
    inspect_tflite_model,
)

__all__ = [
    "KERAS_MODEL_PATH",
    "TOKENIZER_VOCAB_PATH",
    "OUTPUT_TFLITE_PATH",
    "MAX_LEN",
    "PAD_TOKEN",
    "UNK_TOKEN",
    "IMAGE_SIZE",
    "N_REPRESENTATIVE_SAMPLES",
    "MODEL_INPUT_ORDER",
    "load_word_index",
    "encode_and_pad",
    "load_and_preprocess_image",
    "representative_dataset_gen",
    "convert_to_tflite_int8",
    "inspect_tflite_model",
]
