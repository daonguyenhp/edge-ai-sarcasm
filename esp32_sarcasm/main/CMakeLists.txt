idf_component_register(
    SRCS "app_main.cc" "model_data.cc" "test_samples.cc"
    INCLUDE_DIRS "."
)

# model_data.cc chỉ tồn tại SAU KHI chạy tools/convert_model_to_header.sh.
# Nếu build lỗi "model_data.cc: No such file" -> chạy script đó trước.
# test_samples.cc đã có sẵn (8 mẫu test nhúng sẵn, không cần sinh thêm).
