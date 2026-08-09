#!/usr/bin/env bash
# convert_model_to_header.sh
# ============================
# Chuyển model_int8.tflite (output Giai đoạn 3) thành mảng C++ tĩnh, ghi thẳng
# vào Flash của ESP32-S3 thay vì SRAM (đúng kỹ thuật mô tả trong IDEA.md).
#
# Cách dùng:
#   ./convert_model_to_header.sh /đường/dẫn/model_int8.tflite
#
# Output: main/model_data.cc  (chứa mảng byte thật)
#         main/model_data.h   (đã có sẵn, khai báo extern — KHÔNG bị ghi đè)

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Cách dùng: $0 <đường_dẫn_model_int8.tflite>"
    exit 1
fi

MODEL_PATH="$1"
OUT_DIR="$(dirname "$0")/../main"
OUT_CC="${OUT_DIR}/model_data.cc"

if ! command -v xxd &> /dev/null; then
    echo "Lỗi: chưa cài xxd. Cài bằng: sudo apt install xxd (Linux) hoặc dùng Git Bash (Windows)."
    exit 1
fi

echo "Đang chuyển đổi ${MODEL_PATH} -> ${OUT_CC} ..."

# xxd -i sinh ra tên biến dựa theo tên file gốc (vd: model_int8_tflite[]),
# ta chuẩn hoá lại tên biến cho khớp với model_data.h (g_sarcasm_model / g_sarcasm_model_len)
{
    echo '#include "model_data.h"'
    echo
    # xxd -i đã sinh "unsigned char name[] = {" — chỉ đổi tên, KHÔNG thêm [] lần nữa
    # (bản cũ: ... g_sarcasm_model[]/ khiến ra g_sarcasm_model[][] → lỗi compile)
    xxd -i "$MODEL_PATH" \
        | sed 's/unsigned char [a-zA-Z0-9_]*\[\]/alignas(16) const unsigned char g_sarcasm_model[]/' \
        | sed 's/unsigned int [a-zA-Z0-9_]*_len/const unsigned int g_sarcasm_model_len/'
} > "$OUT_CC"

echo "Xong. Kiểm tra nhanh 2 dòng đầu/cuối của ${OUT_CC}:"
head -n 4 "$OUT_CC"
echo "..."
tail -n 3 "$OUT_CC"

echo
echo "LƯU Ý: nếu kích thước model lớn (vài MB), quá trình build C++ sau này có"
echo "thể chậm hơn bình thường do compiler phải parse mảng hằng số khổng lồ —"
echo "đây là điều bình thường, không phải lỗi."
