import os
import shutil

# Đường dẫn
txt_file = r"G:\.shortcut-targets-by-id\1rRfU1jD3gBifQ6EppsRYp2e7JDevM96w\[HK262] NCKH\dataset\training-images\test1400_images_needed.txt"
source_folder = r"G:\.shortcut-targets-by-id\1rRfU1jD3gBifQ6EppsRYp2e7JDevM96w\[HK262] NCKH\dataset\training-images\train-images"
destination_folder = r"G:\.shortcut-targets-by-id\1rRfU1jD3gBifQ6EppsRYp2e7JDevM96w\[HK262] NCKH\dataset\training-images\1400pic"

# Tạo thư mục đích nếu chưa có
os.makedirs(destination_folder, exist_ok=True)

copied = 0
missing = 0

with open(txt_file, "r") as f:
    for line in f:
        filename = line.strip()

        if not filename:
            continue

        src = os.path.join(source_folder, filename)
        dst = os.path.join(destination_folder, filename)

        if os.path.exists(src):
            shutil.copy2(src, dst)
            copied += 1
        else:
            print("Không tìm thấy:", filename)
            missing += 1

print(f"\nĐã copy {copied} ảnh.")
print(f"Không tìm thấy {missing} ảnh.")