from pathlib import Path
from torchvision.datasets import STL10
from tqdm import tqdm


def prepare_stl10(
    raw_dir: str = "data/raw",
    index_dir: str = "data/images",
    query_dir: str = "data/queries",
    num_queries: int = 50,
) -> None:
    raw_root = Path(raw_dir)
    index_root = Path(index_dir)
    query_root = Path(query_dir)

    print("Downloading STL-10 (train + test splits)...")
    train_ds = STL10(root=raw_root, split="train", download=True)
    test_ds = STL10(root=raw_root, split="test", download=True)

    # 1. Save 5,000 train images into data/images/<class_name>/
    for idx, (img, label) in enumerate(tqdm(train_ds, desc="Saving index images")):
        class_name = train_ds.classes[label]
        out_dir = index_root / class_name
        out_dir.mkdir(parents=True, exist_ok=True)
        img.save(out_dir / f"{class_name}_{idx:05d}.png")

    # 2. Save a balanced set of held-out test images into data/queries/<class_name>/
    per_class = max(1, num_queries // len(test_ds.classes))
    counts = {c: 0 for c in test_ds.classes}
    for idx, (img, label) in enumerate(test_ds):
        class_name = test_ds.classes[label]
        if counts[class_name] >= per_class:
            continue
        out_dir = query_root / class_name
        out_dir.mkdir(parents=True, exist_ok=True)
        img.save(out_dir / f"query_{class_name}_{idx:05d}.png")
        counts[class_name] += 1
        if sum(counts.values()) >= per_class * len(test_ds.classes):
            break

    print(f"Saved {len(train_ds)} index images to {index_root.resolve()}")
    print(f"Saved {sum(counts.values())} query images to {query_root.resolve()}")


if __name__ == "__main__":
    prepare_stl10()