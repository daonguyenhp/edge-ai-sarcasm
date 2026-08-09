// test_samples.h
// ================
// Nhung san 8 mau test (2 moi nhan) tu representative_samples.json, dung de
// chay inference demo tren ESP32-S3 khi KHONG co camera. LUU Y: day la SMOKE
// TEST (kiem tra pipeline chay dung dau cuoi, KHONG PHAI danh gia do chinh xac
// chinh thuc), vi 8 mau nay lay tu chinh Representative Dataset da dung de
// calibrate INT8 -- model da 'thay' cac mau nay khi hieu chuan, ket qua se lac
// quan hon F1-score thuc te tren du lieu hoan toan moi chua tung thay qua.
#pragma once
#include <cstdint>

constexpr int kNumTestSamples = 8;
constexpr int kTestImagePixels = 112 * 112 * 3;
constexpr int kTestMaxLen = 64;

// Nhan: 0=not-sarcasm 1=text-sarcasm 2=image-sarcasm 3=multi-sarcasm
extern const uint8_t g_test_images[kNumTestSamples][kTestImagePixels];
extern const int32_t g_test_token_ids[kNumTestSamples][kTestMaxLen];
extern const int g_test_true_labels[kNumTestSamples];
extern const char* const g_test_image_names[kNumTestSamples];
