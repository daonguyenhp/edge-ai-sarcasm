"""
GIAI ĐOẠN 3 — quantize_pipeline.py
===================================
Điểm vào (entry point) chạy toàn bộ pipeline lượng tử hóa INT8:
    1. Load model Keras đã cấy trọng số (best_model_keras.h5)
    2. Chạy TFLiteConverter với Representative Dataset
    3. Xuất model_int8.tflite
    4. In lại thông tin input/output để kiểm tra trước khi sang Giai đoạn 4

Chạy trực tiếp:  python quantize_pipeline.py
(chạy trong chính thư mục quantization/, để các import "from config_module import ..."
hoạt động đúng — xem thêm ghi chú trong init_module.py nếu muốn import package
từ bên ngoài)
"""

import tensorflow as tf

from config_module import KERAS_MODEL_PATH
from gather_embedding import GatherEmbedding
from generator_module import representative_dataset_gen
from exporter_module import convert_to_tflite_int8, inspect_tflite_model


def main():
    print("Đang load model Keras...")
    # best_model_keras.h5 dùng GatherEmbedding (không phải Keras Embedding)
    model = tf.keras.models.load_model(
        KERAS_MODEL_PATH,
        custom_objects={"GatherEmbedding": GatherEmbedding},
    )
    model.summary()

    print("\nThứ tự input thật sự của model (phải khớp với generator_module):")
    for inp in model.inputs:
        print(f"  - {inp.name}: shape={inp.shape}, dtype={inp.dtype}")

    tflite_model = convert_to_tflite_int8(model, representative_dataset_gen)
    inspect_tflite_model(tflite_model)


if __name__ == "__main__":
    main()
