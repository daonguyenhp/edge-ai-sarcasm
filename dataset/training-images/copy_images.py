import os
import shutil

# ===== Đổi các đường dẫn này =====
source_folder = r"G:\.shortcut-targets-by-id\1rRfU1jD3gBifQ6EppsRYp2e7JDevM96w\[HK262] NCKH\dataset\training-images\train-images"
destination_folder = r"G:\.shortcut-targets-by-id\1rRfU1jD3gBifQ6EppsRYp2e7JDevM96w\[HK262] NCKH\dataset\training-images\selected"
list_file = r"G:\.shortcut-targets-by-id\1rRfU1jD3gBifQ6EppsRYp2e7JDevM96w\[HK262] NCKH\dataset\training-images\representative_images_needed.txt"
# ================================

os.makedirs(destination_folder, exist_ok=True)

# Đọc danh sách tên file
with open(list_file, "r", encoding="utf-8") as f:
    filenames = [line.strip() for line in f if line.strip()]

copied = 0
missing = []

for filename in filenames:
    src = os.path.join(source_folder, filename)

    if os.path.exists(src):
        shutil.copy2(src, destination_folder)
        copied += 1
    else:
        missing.append(filename)

print(f"Đã copy {copied}/{len(filenames)} ảnh.")

if missing:
    print("\nKhông tìm thấy:")
    for name in missing:
        print(name)