# text_utils.py
import re           # regular expression
import emoji
from underthesea import text_normalize, word_tokenize
from .config import TEENCODE_DICT

def clean_and_normalize_teencode(text):
    text = emoji.demojize(text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '', text)

    text = re.sub(r'(.)\1{2,}', r'\1', text)
    vietnamese_chars = r'a-zA-Z0-9ĂâĐđÊêÔôƠơƯưÀàẢảÃãÁáẠạẰằẲẳẴẵẮắẶặẦầẨẩẪẫẤấẬậÈèẺẻẼẽÉéẸẹỀềỂểỄễẾếỆệÌìỈỉĨĩÍíỊịÒòỎỏÕõÓóỌọỒồỔổỖỗỐốỘộỜờỞởỠỡỚớỢợÙùỦủŨũÚúỤụỪừỬửỮữỨứỰựỲỳỶỷỸỹÝýỴỵ'
    allowed_punctuations = r'\s\.\!\?\:\,\"\_\-'
    pattern = f'[^{vietnamese_chars}{allowed_punctuations}]'

    text = re.sub(pattern, ' ', text)
    text = text.lower()
    
    for word, true_word in TEENCODE_DICT.items():
        pattern = r'\b{}\b'.format(re.escape(word))

        text = re.sub(pattern, true_word, text, flags=re.IGNORECASE)

    return text


def process_vietnamese_text(text):
    # hoc sinh --> hoc_sinh
    # chuẩn hóa lỗi gõ, dấu câu, unicode
    text = text_normalize(text)

    words = word_tokenize(text, format="text")
    return words

