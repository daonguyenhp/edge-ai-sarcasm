# config.py

# Kích thước ảnh đầu vào
IMAGE_SIZE = (112, 112)

# Từ điển mapping teencode
TEENCODE_DICT = {
    # Nhóm Phủ định / Khẳng định
    "k": "không", "ko": "không", "kh": "không", "hk": "không", "hong": "không", "hông": "không", "kô": "không", "khg": "không",
    "dc": "được", "đc": "được", "dk": "được", "đk": "được", "ok": "đồng ý", "okie": "đồng ý", "oki": "đồng ý",
    
    # Nhóm Đại từ xưng hô
    "m": "mày", "t": "tao", "mk": "mình", "mik": "mình", "ae": "anh em", "ce": "chị em", 
    "ck": "chồng", "vk": "vợ", "ny": "người yêu", "ox": "ông xã", "bx": "bà xã",
    
    # Nhóm Động từ / Danh từ phổ biến
    "bt": "biết", "bit": "biết", "vs": "với", "j": "gì", "z": "vậy", "v": "vậy", "r": "rồi", 
    "rùi": "rồi", "lun": "luôn", "luon": "luôn", "nt": "nhắn tin", "nc": "nói chuyện", 
    "dt": "điện thoại", "đt": "điện thoại", "tl": "trả lời", "rep": "trả lời", "tn": "tin nhắn",
    "stt": "trạng thái", "ib": "nhắn tin", "cmt": "bình luận", "fb": "facebook",
    "cf": "cà phê", "cafe": "cà phê", "ks": "khách sạn", "nv": "nhân viên", "sv": "sinh viên",
    
    # Nhóm Tính từ / Trạng từ / Cảm thán
    "qá": "quá", "wa": "quá", "wq": "quá", "cx": "cũng", "cng": "cũng", "thik": "thích", "ik": "đi", 
    "thui": "thôi", "lm": "lắm", "nhìu": "nhiều", "đep": "đẹp", "xik": "xinh", "dth": "dễ thương",
    "vl": "vô cùng", "vcl": "vô cùng", "vcc": "vô cùng", "đm": "chửi thề", "đệch": "chửi thề", 
    "haiz": "thở dài", "hix": "buồn", "huhuhu": "khóc",
    
    # Sai chính tả do phát âm vùng miền
    "chug": "chung", "thươg": "thương", "hjhj": "haha", "kkk": "haha", "huhu": "khóc",
    "xài": "dùng", "zui": "vui", "zậy": "vậy", "zề": "về", "giề": "gì"
}

# Class index (Nhãn đa phân loại)
LABEL_MAP = {
    "not-sarcasm":   [1, 0, 0, 0],  # Vị trí số 0 là 1
    "text-sarcasm":  [0, 1, 0, 0],  # Vị trí số 1 là 1
    "image-sarcasm": [0, 0, 1, 0],  # Vị trí số 2 là 1
    "multi-sarcasm": [0, 0, 0, 1]   # Vị trí số 3 là 1
}
