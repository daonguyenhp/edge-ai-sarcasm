// model_data.h
// =============
// Khai báo extern cho mảng model đã nhúng vào Flash.
// PHẦN DỮ LIỆU THẬT nằm trong model_data.cc, được SINH TỰ ĐỘNG bởi
// tools/convert_model_to_header.sh — KHÔNG tự tay sửa model_data.cc.
//
// alignas(16): TFLM khuyến nghị căn chỉnh bộ nhớ 16-byte cho vùng dữ liệu
// flatbuffer của model để một số kernel tối ưu (ESP-NN) truy cập hiệu quả hơn.

#pragma once

extern const unsigned char g_sarcasm_model[];
extern const unsigned int g_sarcasm_model_len;
