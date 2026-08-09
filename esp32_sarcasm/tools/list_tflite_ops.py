"""
list_tflite_ops.py
====================
BƯỚC BẮT BUỘC phải chạy TRƯỚC khi hoàn thiện MicroMutableOpResolver trong
main/app_main.cc — vì resolver chỉ đăng ký được đúng những operator THẬT SỰ
có trong file .tflite, thiếu 1 op sẽ khiến interpreter->AllocateTensors()
thất bại ngay khi chạy trên ESP32 (báo lỗi "didn't find op").

Cách dùng:
    python list_tflite_ops.py model_int8.tflite

Yêu cầu: pip install tensorflow

LƯU Ý QUAN TRỌNG: đọc TRỰC TIẾP từ flatbuffer (operator_codes trong schema),
KHÔNG dùng tf.lite.Interpreter để liệt kê op — vì Interpreter mặc định áp
dụng delegate XNNPACK (tăng tốc CPU khi chạy trên PC/server), khiến đồ thị
op bị gộp lại và xuất hiện 1 node giả tên "DELEGATE" không có thật trong
flatbuffer gốc. TFLM (chạy trên ESP32) KHÔNG dùng XNNPACK, nên phải lấy đúng
danh sách op như lưu trong flatbuffer, không phải danh sách sau khi delegate
tối ưu hoá.
"""

import sys
from tensorflow.lite.python import schema_py_generated as schema_fb


def list_ops(tflite_path: str):
    with open(tflite_path, "rb") as f:
        buf = f.read()

    model = schema_fb.Model.GetRootAsModel(buf, 0)
    model_obj = schema_fb.ModelT.InitFromObj(model)

    op_names = set()
    for subgraph in model_obj.subgraphs:
        for op in subgraph.operators:
            opcode = model_obj.operatorCodes[op.opcodeIndex]
            builtin_code = opcode.builtinCode
            if builtin_code == schema_fb.BuiltinOperator.CUSTOM:
                custom_name = opcode.customCode.decode() if opcode.customCode else "?"
                op_names.add(f"CUSTOM:{custom_name}")
            else:
                matches = [
                    k for k, v in schema_fb.BuiltinOperator.__dict__.items()
                    if v == builtin_code and not k.startswith("_")
                ]
                op_names.add(matches[0] if matches else str(builtin_code))

    op_names = sorted(op_names)
    print(f"=== Danh sách {len(op_names)} operator có trong '{tflite_path}' ===")
    for name in op_names:
        print(f"  - {name}")

    print("\n=== Việc cần làm tiếp ===")
    print("Đối chiếu danh sách trên với các lệnh Add<TênOp>() đang có trong")
    print("main/app_main.cc (hàm RegisterOps()). Với mỗi tên op ở trên, TFLM")
    print("có convention đặt tên là AddTênOp (PascalCase), ví dụ:")
    print("  CONV_2D            -> resolver.AddConv2D()")
    print("  DEPTHWISE_CONV_2D   -> resolver.AddDepthwiseConv2D()")
    print("  FULLY_CONNECTED     -> resolver.AddFullyConnected()")
    print("  Op nào thiếu trong app_main.cc thì bổ sung thêm; op nào không")
    print("  xuất hiện trong danh sách trên thì có thể xoá bớt (không bắt buộc).")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Cách dùng: python list_tflite_ops.py <đường_dẫn_model.tflite>")
        sys.exit(1)
    list_ops(sys.argv[1])
