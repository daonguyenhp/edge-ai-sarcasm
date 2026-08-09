
import argparse             # CLI
import json                 # JSON
import random               # Suffle data
from collections import defaultdict
from pathlib import Path

LABELS = ["not-sarcasm", "text-sarcasm", "image-sarcasm", "multi-sarcasm"]
DEFAULT_TEST_RATIO = 0.1        # Split 10% data for test
DEFAULT_SEED = 42


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def stratified_split(data: dict, test_ratio: float, seed: int):
    buckets = defaultdict(list)
    for key, item in data.items():
        buckets[item["label"]].append((key, item))

    rng = random.Random(seed)
    train_items = []
    test_items = []

    for label in LABELS:
        group = buckets.get(label, [])
        rng.shuffle(group)

        n = len(group)
        n_test = round(n * test_ratio)

        if n >= 2:
            n_test = max(1, min(n - 1, n_test))
        else:
            n_test = 0

        test_items.extend(group[:n_test])
        train_items.extend(group[n_test:])

    return train_items, test_items


def reindex(items: list) -> dict:
    return {str(i): item for i, (_, item) in enumerate(items)}


def count_by_label(items: list) -> dict:
    counts = defaultdict(int)
    for _, item in items:
        counts[item["label"]] += 1
    return {label: counts.get(label, 0) for label in LABELS}

def main():
    parser = argparse.ArgumentParser(description="Tách tập train thành train/test theo label")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).parent / "vimmsd-train.json",
        help="Đường dẫn file train gốc",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "split",
        help="Thư mục lưu kết quả tách",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=DEFAULT_TEST_RATIO,
        help="Tỷ lệ mẫu dùng cho tập test (mặc định: 0.1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed để tái lập kết quả (mặc định: 42)",
    )
    args = parser.parse_args()

    data = load_json(args.input)
    train_items, test_items = stratified_split(data, args.test_ratio, args.seed)

    train_data = reindex(train_items)
    test_data = reindex(test_items)

    train_counts = count_by_label(train_items)
    test_counts = count_by_label(test_items)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_path = args.output_dir / "vimmsd-train.json"
    test_path = args.output_dir / "vimmsd-test.json"
    info_path = args.output_dir / "split_info.json"

    save_json(train_data, train_path)
    save_json(test_data, test_path)
    save_json(
        {
            "source": str(args.input),
            "test_ratio": args.test_ratio,
            "seed": args.seed,
            "total_samples": len(data),
            "train_samples": len(train_data),
            "test_samples": len(test_data),
            "train_label_counts": train_counts,
            "test_label_counts": test_counts,
        },
        info_path,
    )

    print(f"Saved split to: {args.output_dir}")
    print(f"  - Train: {train_path}")
    print(f"  - Test:  {test_path}")
    print(f"  - Info:  {info_path}")


if __name__ == "__main__":
    main()
