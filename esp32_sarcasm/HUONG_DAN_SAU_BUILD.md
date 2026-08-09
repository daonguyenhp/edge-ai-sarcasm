# Hướng dẫn sau khi `idf.py build` thành công

Board: **ESP32-S3 N16R8** (16 MB flash + 8 MB PSRAM)  
Project: `esp32_sarcasm`  
Giả định: đã build xong, không còn lỗi compile / partition size.

---

## Bước 1 — Cắm board và xác định cổng COM

1. Cắm USB (cáp data, không chỉ sạc).
2. Trên Windows, mở **Device Manager** → **Ports (COM & LPT)**.
3. Ghi lại cổng, ví dụ: `COM5`, `COM7`, …

Nếu không thấy COM:

- Cài driver CP210x / CH340 tùy board.
- Thử cáp/USB khác.

---

## Bước 2 — Flash firmware lên ESP32-S3

Mở **ESP-IDF PowerShell** (hoặc CMD đã `export.bat`), rồi:

```bat
cd C:\Users\ACER\Documents\esp32_sarcasm
idf.py -p COMx flash
```

Đổi `COMx` thành cổng thật (ví dụ `COM5`).

Flash lần đầu có thể lâu vì binary ~7 MB (model TFLite nhúng trong Flash).

### Gặp lỗi “Failed to connect”

Giữ nút **BOOT** (hoặc **IO0**) trên board, bấm **RESET**, thả BOOT, rồi chạy lại lệnh flash.  
Hoặc thử:

```bat
idf.py -p COMx -b 460800 flash
```

---

## Bước 3 — Mở serial monitor xem log

```bat
cd C:\Users\ACER\Documents\esp32_sarcasm
idf.py -p COMx monitor
```

Hoặc flash + monitor một lần:

```bat
idf.py -p COMx flash monitor
```

Thoát monitor: `Ctrl` + `]`  

Baud mặc định thường `115200`.

---

## Bước 4 — Đọc log kỳ vọng (lần chạy đầu)

`app_main` hiện tại: load model → nạp **input dummy toàn 0** → `Invoke()` → in profiling.

Log tốt (ví dụ):

```text
I (...) sarcasm_infer: Khoi tao model...
I (...) sarcasm_infer: AllocateTensors() thanh cong. Arena thuc te da dung: ...
I (...) sarcasm_infer: ===== KET QUA PROFILING =====
I (...) sarcasm_infer: Latency (Invoke): xxx.xxx ms
I (...) sarcasm_infer: Free heap truoc: ... | sau: ...
I (...) sarcasm_infer: Lop du doan (argmax, chua ap Softmax): N (logit=...)
```

### Nếu fail ở setup

| Log | Ý nghĩa | Việc làm |
|-----|---------|----------|
| `Cấp phát Tensor Arena trên PSRAM thất bại` | PSRAM chưa bật / sai mode | Kiểm `sdkconfig`: `CONFIG_SPIRAM=y`, Octal (`CONFIG_SPIRAM_MODE_OCT`) đúng N16R8 |
| `AllocateTensors() thất bại` | Thiếu op / arena nhỏ | Đối chiếu `list_tflite_ops.py` với `RegisterOps()` trong `app_main.cc`; tăng `kTensorArenaSize` nếu cần |
| `Invoke() thất bại` | Lỗi runtime TFLM | Xem full log ngay trên dòng lỗi |
| `SELECT_V2` + `got INT32` | Keras `Embedding` chèn clamp index; TFLM không hỗ trợ INT32 trên SelectV2 | Re-export bằng `GatherEmbedding` trong `convert_keras.ipynb` → quantize lại → `convert_model_to_header` → flash |

Lớp dự đoán với input toàn 0 **không có nghĩa phân loại thật** — chỉ để xác nhận pipeline chạy.

---

## Bước 5 — (Tùy chọn) Đo arena thật để tối ưu RAM

Trong log sau `AllocateTensors()` đã có:

```text
Arena thuc te da dung: X / Y bytes
```

Nếu `X` ổn định và nhỏ hơn `kTensorArenaSize` (trong `app_main.cc`), sau này có thể giảm `kTensorArenaSize` sát `X` (còn biên an toàn) để tiết kiệm PSRAM. **Chưa bắt buộc** lúc mới chạy được.

---

## Bước 6 — Bước tiếp theo về chức năng (sau khi dummy chạy OK)

Hiện `app_main.cc` vẫn dùng:

```cpp
static int32_t dummy_text[kMaxLen] = {0};
static uint8_t dummy_image[...] = {0};
```

Việc làm tiếp (theo thứ tự gợi ý):

1. **Chạy mẫu test có sẵn** (nếu đã có `test_samples.cc` / `test_samples.h`)  
   - Thay dummy bằng token_ids + ảnh RGB888 từ test samples.  
   - So khớp label / logit với kết quả offline (PyTorch / TFLite trên PC).

2. **Nguồn dữ liệu thật**  
   - Ảnh: camera / SD / gửi qua UART.  
   - Text: tokenize offline rồi gửi `int32[64]` xuống board (board không cần build lại tokenizer nặng nếu chưa cần).

3. **Softmax (tuỳ chọn)**  
   - Model trả **logits float**, chưa Softmax.  
   - Nếu cần xác suất 4 lớp: thêm Softmax phía C++ sau `Invoke()`.

4. **Ghi nhận profiling** cho báo cáo NCKH  
   - Latency `Invoke` (ms)  
   - Free heap trước/sau  
   - Arena used bytes  
   - (Nếu có) so sánh predicted class với ground truth trên vài mẫu test

---

## Checklist nhanh

- [ ] `idf.py build` thành công  
- [ ] Sync `partitions.csv` + `sdkconfig.defaults` (flash 16 MB, factory ≥ ~7 MB)  
- [ ] `idf.py -p COMx flash`  
- [ ] `idf.py -p COMx monitor`  
- [ ] Thấy `AllocateTensors() thanh cong`  
- [ ] Thấy `Latency (Invoke)` in ra  
- [ ] (Sau) thay dummy bằng test samples / dữ liệu thật  

---

## Lệnh hay dùng (copy nhanh)

```bat
:: Build lại (khi sửa code)
idf.py build

:: Flash
idf.py -p COMx flash

:: Monitor
idf.py -p COMx monitor

:: Flash + monitor
idf.py -p COMx flash monitor

:: Xóa cấu hình/build cũ nếu đổi partition / target
idf.py fullclean
idf.py set-target esp32s3
idf.py build
```

---

## Ghi chú quan trọng

- Model nằm trong Flash (`model_data.cc`), ~6–7 MB — flash chậm là bình thường.  
- Inference dùng **PSRAM** cho Tensor Arena — board phải đúng Octal PSRAM (N16R8).  
- Đổi model mới:  
  1. `quantize_pipeline.py` → `model_int8.tflite`  
  2. `list_tflite_ops.py` (không còn `REDUCE_PROD` / `PACK` / `SHAPE`)  
  3. `./tools/convert_model_to_header.sh model_int8.tflite`  
  4. `idf.py build` → `flash` lại  
