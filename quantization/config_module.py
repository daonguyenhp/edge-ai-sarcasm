"""
GIAI ĐOẠN 3 — config_module.py
===============================
Toàn bộ đường dẫn và hằng số dùng chung cho pipeline lượng tử hóa.
Chỉnh sửa các giá trị bên dưới cho khớp với môi trường máy của bạn,
các module khác (generator_module, exporter_module, quantize_pipeline)
đều import từ đây, không hard-code lại ở nơi khác.
"""

# --- Đường dẫn input/output ---
KERAS_MODEL_PATH     = "best_model_keras.h5"    # model Keras đã cấy trọng số, đã verify
TOKENIZER_VOCAB_PATH = "tokenizer_vocab.json"   # word2idx
OUTPUT_TFLITE_PATH   = "model_int8.tflite"      # output của Giai đoạn 3, input cho Giai đoạn 4

# --- Representative Dataset (ĐÃ CÓ ĐỦ 150 mẫu thật, ĐÃ CHẠY THÀNH CÔNG) ---
# caption: dùng "token_ids" lấy TRỰC TIẾP từ vimmsd-train-preprocessed.json
# (không tự tokenize lại, tránh sai lệch teencode — xem generator_module.py)
# ảnh: 150 file thật đã nhận qua selected.zip, copy sẵn vào REPRESENTATIVE_IMAGES_DIR
REPRESENTATIVE_SAMPLES_JSON = "representative_samples.json"
# Đã copy đủ 150/150 ảnh vào đây (khớp representative_images_needed.txt), đã
# chạy thử quantize_pipeline.py thành công, ra model_int8.tflite (~6.9MB).
REPRESENTATIVE_IMAGES_DIR = "representative_images/"

# --- Tham số tiền xử lý văn bản ---
# MAX_LEN = 64 ĐÃ CHỐT theo run_config.json thật của best_model.pth
# (KHÔNG dùng 50, đó là giá trị mặc định cũ trong notebook.ipynb, không phải giá trị
# thật sự dùng để train checkpoint hiện tại)
MAX_LEN   = 64
PAD_TOKEN = 0
UNK_TOKEN = 1

# --- Tham số tiền xử lý ảnh ---
IMAGE_SIZE = 112

# --- Tham số Representative Dataset ---
# Theo khuyến nghị IDEA.md: 100-200 mẫu là đủ để hiệu chuẩn INT8
N_REPRESENTATIVE_SAMPLES = 150

# --- Thứ tự input THẬT SỰ của model sau khi TFLiteConverter chuyển đổi ---
# ĐÃ XÁC MINH BẰNG THỰC NGHIỆM qua interpreter.get_input_details() — KHÔNG
# giống thứ tự khai báo trong Keras (text_custom, text_ft, images)! Converter
# tự sắp xếp lại đồ thị, thứ tự THẬT là:
#   input(0) = text_custom : (1, 64)          int32
#   input(1) = images       : (1, 112, 112, 3) float32
#   input(2) = text_ft      : (1, 64)          int32
# BÀI HỌC: không bao giờ giả định thứ tự input theo thứ tự khai báo — luôn
# kiểm tra lại bằng interpreter.get_input_details() sau mỗi lần convert model
# mới (đặc biệt nếu đổi kiến trúc, converter có thể sắp xếp lại khác đi).
MODEL_INPUT_ORDER = ["text_custom", "images", "text_ft"]
