import argparse
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_preprocessing.image_utils import process_image
from models.fusion_model import MultimodalModel
from models.image_branch.mobilenetv2 import MobileNetV2
from models.text_branch.text_encoder import TextEncoder
from models.tokenizer.custom_token import ViTokenizer
from utils.metrics import classification_report_from_cm, confusion_matrix_from_predictions

TEXT_PREPROCESS_FALLBACK = False
try:
    from data_preprocessing.text_utils import (
        clean_and_normalize_teencode,
        process_vietnamese_text,
    )
except Exception:
    TEXT_PREPROCESS_FALLBACK = True

    def clean_and_normalize_teencode(text):
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"\s+", " ", text).strip().lower()
        return text

    def process_vietnamese_text(text):
        return text

try:
    import tensorflow as tf
except Exception as exc:
    tf = None
    TF_IMPORT_ERROR = exc


CLASS_NAMES = [
    "not-sarcasm",
    "text-sarcasm",
    "image-sarcasm",
    "multi-sarcasm",
]

LABEL_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


class SplitTestDataset(Dataset):
    def __init__(self, items, image_dir, tokenizer, max_len):
        self.items = items
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        raw_text = item.get("caption", "")
        clean_text = clean_and_normalize_teencode(raw_text)
        processed_text = process_vietnamese_text(clean_text)

        image_path = self.image_dir / item["image"]
        image = process_image(str(image_path))
        image = np.transpose(image, (2, 0, 1))

        text_ids = self.tokenizer.encode_and_pad(processed_text, self.max_len)
        text_tensor = torch.tensor(text_ids, dtype=torch.long)
        image_tensor = torch.from_numpy(image).float()

        return text_tensor, image_tensor


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_keras_model(h5_path: Path):
    if tf is None:
        raise RuntimeError(
            "TensorFlow could not be imported in this environment. "
            f"Original import error: {TF_IMPORT_ERROR}"
        )
    # return tf.keras.models.load_model(h5_path, compile=False)
    return tf.keras.models.load_model(
        h5_path, 
        compile=False, 
        custom_objects={} 
    )


def prepare_unlabeled_copy(source_json: Path, output_json: Path):
    data = load_json(source_json)
    unlabeled = {}
    for key, item in data.items():
        cleaned = dict(item)
        cleaned.pop("label", None)
        unlabeled[key] = cleaned
    save_json(output_json, unlabeled)
    return data, unlabeled


def extract_true_indices(items):
    return [LABEL_TO_INDEX[item["label"]] for item in items]


def build_pytorch_model(vocab_size, embedding_tensor, device):
    text_branch = TextEncoder(
        vocab_size=vocab_size,
        embed_dim=128,
        pretrained_vectors=embedding_tensor,
        final_dim=256,
        out_channels=128,
        kernel_size=3,
        pool_type="max",
    )
    image_branch = MobileNetV2()
    model = MultimodalModel(
        text_branch=text_branch,
        image_branch=image_branch,
        text_out_channels=128,
        image_out_channels=512,
    ).to(device)
    return model


def build_loader(items, image_dir, tokenizer, max_len, batch_size, num_workers):
    dataset = SplitTestDataset(items, image_dir, tokenizer, max_len)

    def collate_fn(batch):
        texts, images = zip(*batch)
        text_custom_tensor = torch.stack(texts, dim=0)
        text_ft_tensor = torch.stack(texts, dim=0)
        image_tensor = torch.stack(images, dim=0)
        return text_custom_tensor, text_ft_tensor, image_tensor

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def predict_pytorch(model, loader, device):
    model.eval()
    preds = []
    confidences = []

    for text_custom, text_ft, images in loader:
        text_custom = text_custom.to(device)
        text_ft = text_ft.to(device)
        images = images.to(device)

        logits = model(text_custom, text_ft, images)
        probs = torch.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)

        preds.extend(pred.detach().cpu().tolist())
        confidences.extend(conf.detach().cpu().tolist())

    return preds, confidences


def predict_keras(model, loader):
    preds = []
    confidences = []

    for text_custom, text_ft, images in loader:
        images_keras = np.transpose(images.numpy(), (0, 2, 3, 1))
        logits = model.predict(
            [text_custom.numpy(), text_ft.numpy(), images_keras],
            verbose=0,
        )
        probs = tf.nn.softmax(logits, axis=1).numpy()
        batch_preds = np.argmax(probs, axis=1).tolist()
        batch_conf = np.max(probs, axis=1).tolist()
        preds.extend(batch_preds)
        confidences.extend(batch_conf)

    return preds, confidences


def write_log(log_path: Path, lines):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate .pth and .h5 models on split test set")
    parser.add_argument(
        "--test-json",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "split" / "vimmsd-test.json",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "training-images" / "train-images",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=PROJECT_ROOT / "research_outputs" / "tokenizer_vocab.json",
    )
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        default=PROJECT_ROOT / "research_outputs" / "embedding_matrix.npy",
    )
    parser.add_argument(
        "--pytorch-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "research_outputs" / "best_model.pth",
    )
    parser.add_argument(
        "--keras-model",
        type=Path,
        default=PROJECT_ROOT / "research_outputs" / "best_model_keras.h5",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR,
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if args.num_workers == 0 and platform.system() == "Linux":
        args.num_workers = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if TEXT_PREPROCESS_FALLBACK:
        print("WARNING: text_utils dependencies missing (emoji/underthesea). Using fallback text preprocessing.")

    unlabeled_json = args.output_dir / "vimmsd-test-unlabeled.json"
    labeled_data, unlabeled_data = prepare_unlabeled_copy(args.test_json, unlabeled_json)
    true_indices = extract_true_indices(list(labeled_data.values()))
    print(f"Saved label-free test copy -> {unlabeled_json}")

    tokenizer = ViTokenizer()
    tokenizer.load(str(args.tokenizer_path))

    embedding_matrix = np.load(args.embedding_cache)
    embedding_tensor = torch.from_numpy(embedding_matrix).float()
    vocab_size = embedding_matrix.shape[0]

    loader = build_loader(
        list(unlabeled_data.values()),
        args.image_dir,
        tokenizer,
        args.max_len,
        args.batch_size,
        args.num_workers,
    )

    pytorch_model = build_pytorch_model(vocab_size, embedding_tensor, device)
    pytorch_ckpt = torch.load(args.pytorch_checkpoint, map_location=device)
    pytorch_model.load_state_dict(pytorch_ckpt["model_state_dict"])
    pytorch_model.eval()
    print(f"Loaded PyTorch checkpoint -> {args.pytorch_checkpoint}")

    pt_preds, pt_conf = predict_pytorch(pytorch_model, loader, device)
    pt_cm = confusion_matrix_from_predictions(true_indices, pt_preds, len(CLASS_NAMES))
    pt_per_class, pt_summary = classification_report_from_cm(pt_cm, CLASS_NAMES)
    keras_summary = None
    keras_preds = []
    keras_conf = []
    mismatch_count = None
    mismatch_rate = None
    accuracy_gap = None

    if tf is not None:
        keras_model = load_keras_model(args.keras_model)
        print(f"Loaded Keras model -> {args.keras_model}")
        keras_preds, keras_conf = predict_keras(keras_model, loader)
        keras_cm = confusion_matrix_from_predictions(true_indices, keras_preds, len(CLASS_NAMES))
        _, keras_summary = classification_report_from_cm(keras_cm, CLASS_NAMES)
        mismatch_count = int(np.sum(np.array(pt_preds) != np.array(keras_preds)))
        mismatch_rate = float(mismatch_count / len(true_indices)) if true_indices else 0.0
        accuracy_gap = abs(pt_summary["accuracy"] - keras_summary["accuracy"])

    log_lines = [
        "--- TEST ACCURACY REPORT ---",
        f"Test samples           : {len(true_indices)}",
        f"Label-free JSON saved   : {unlabeled_json}",
        "",
        "--- PYTORCH (.pth) ---",
        f"Accuracy                : {pt_summary['accuracy']:.6f}",
        f"Macro F1                : {pt_summary['macro_f1']:.6f}",
        f"Weighted F1             : {pt_summary['weighted_f1']:.6f}",
        "",
    ]

    if keras_summary is not None:
        log_lines.extend(
            [
                "--- KERAS (.h5) ---",
                f"Accuracy                : {keras_summary['accuracy']:.6f}",
                f"Macro F1                : {keras_summary['macro_f1']:.6f}",
                f"Weighted F1             : {keras_summary['weighted_f1']:.6f}",
                "",
                "--- COMPARISON ---",
                f"Prediction mismatch     : {mismatch_count}",
                f"Mismatch rate           : {mismatch_rate:.6%}",
                f"Accuracy gap            : {accuracy_gap:.6f}",
            ]
        )
    else:
        log_lines.extend(
            [
                "--- KERAS (.h5) ---",
                "Skipped: TensorFlow could not be imported in this environment.",
                f"TensorFlow error        : {TF_IMPORT_ERROR}",
            ]
        )

    log_path = args.output_dir / "test_accuracy_log.txt"
    write_log(log_path, log_lines)

    save_json(
        args.output_dir / "test_accuracy_summary.json",
        {
            "test_samples": len(true_indices),
            "unlabeled_test_json": str(unlabeled_json),
            "pytorch": {
                "accuracy": pt_summary["accuracy"],
                "macro_f1": pt_summary["macro_f1"],
                "weighted_f1": pt_summary["weighted_f1"],
            },
            "keras": None
            if keras_summary is None
            else {
                "accuracy": keras_summary["accuracy"],
                "macro_f1": keras_summary["macro_f1"],
                "weighted_f1": keras_summary["weighted_f1"],
            },
            "comparison": None
            if keras_summary is None
            else {
                "prediction_mismatch_count": mismatch_count,
                "prediction_mismatch_rate": mismatch_rate,
                "accuracy_gap": accuracy_gap,
            },
            "tensorflow_import_error": None if tf is not None else str(TF_IMPORT_ERROR),
        },
    )

    print("\n=== Test Summary ===")
    print(f"PyTorch Accuracy  : {pt_summary['accuracy']:.4f}")
    if keras_summary is not None:
        print(f"Keras Accuracy    : {keras_summary['accuracy']:.4f}")
        print(f"Mismatch Count    : {mismatch_count}")
    else:
        print("Keras Accuracy    : skipped (TensorFlow import failed)")
    print(f"Log saved to      : {log_path}")


if __name__ == "__main__":
    main()
