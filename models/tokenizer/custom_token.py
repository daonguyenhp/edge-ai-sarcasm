"""
custom_token.py — Tokenizer cho văn bản tiếng Việt đã qua word-segmentation.

Flow:
    raw text
      → clean_and_normalize_teencode()     [text_utils]
      → process_vietnamese_text()          [text_utils]  → "học_sinh bị buồn"
      → ViTokenizer.encode()               [file này]    → [142, 7, 38]
      → padding / truncating               [collate_fn]  → [142, 7, 38, 0, 0, ...]
"""

import json
import os
from collections import Counter


# ── Special tokens ─────────────────────────────────────────────────────────────
PAD_TOKEN = "<PAD>"   # index 0 — padding
UNK_TOKEN = "<UNK>"   # index 1 — unknown / out-of-vocabulary


class ViTokenizer:
    """
    Attributes:
        word2idx (dict): word → index
        idx2word (dict): index → word
        vocab_size (int): tổng số từ kể cả special tokens
    """

    def __init__(self):
        # Khởi tạo với 2 special tokens
        self.word2idx = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx2word = {0: PAD_TOKEN, 1: UNK_TOKEN}


    # ── Build vocab ────────────────────────────────────────────────────────────
    def build_vocab(self, texts: list[str], max_vocab: int = 10000) -> None:
        counter = Counter()
        for text in texts:
            counter.update(text.split())

        # Lấy top-(max_vocab - 2) từ phổ biến nhất (trừ 2 special tokens)
        for word, _ in counter.most_common(max_vocab - 2):
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx]  = word

        print(f"Vocabulary built: {self.vocab_size} tokens "
              f"(including PAD + UNK)")


    # ── Encode / Decode ────────────────────────────────────────────────────────
    def encode(self, text: str) -> list[int]:
        return [
            self.word2idx.get(word, self.word2idx[UNK_TOKEN])
            for word in text.split()
        ]


    def decode(self, indices: list[int]) -> str:
        return " ".join(
            self.idx2word.get(i, UNK_TOKEN)
            for i in indices
            if i != self.word2idx[PAD_TOKEN]   # bỏ padding khi decode
        )


    def encode_and_pad(self, text: str, max_len: int) -> list[int]:
        indices = self.encode(text)
        if len(indices) < max_len:
            indices += [self.word2idx[PAD_TOKEN]] * (max_len - len(indices))
        else:
            indices = indices[:max_len]
        return indices


    # ── Properties ─────────────────────────────────────────────────────────────
    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)

    # ── Save / Load ────────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        """Lưu word2idx ra file JSON để tái sử dụng"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.word2idx, f, ensure_ascii=False, indent=2)
        print(f"Tokenizer saved → {path}")


    def load(self, path: str) -> None:
        """Load word2idx từ file JSON đã lưu."""
        with open(path, "r", encoding="utf-8") as f:
            self.word2idx = json.load(f)
        self.idx2word = {int(v): k for k, v in self.word2idx.items()}
        print(f"Tokenizer loaded ← {path}  ({self.vocab_size} tokens)")
