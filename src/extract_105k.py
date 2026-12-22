import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import STL10
from torchvision.models import ViT_B_16_Weights, vit_b_16
from tqdm import tqdm

from src.extract import get_device, l2_normalize


def build_105k_store(
    raw_dir: str = "data/raw",
    output_dir: str = "artifacts",
    pca_dim: int = 16,
    batch_size: int = 128,
    num_workers: int = 4,
    limit: int | None = None,
) -> None:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    device = get_device()
    weights = ViT_B_16_Weights.DEFAULT
    preprocess = weights.transforms()

    model = vit_b_16(weights=weights)
    model.heads = nn.Identity()
    model = model.to(device).eval()

    # Load already-downloaded STL-10 train (5k) + unlabeled (100k)
    train_ds = STL10(root=raw_dir, split="train", download=False, transform=preprocess)
    unlabeled_ds = STL10(root=raw_dir, split="unlabeled", download=False, transform=preprocess)

    datasets_to_run = [("train", train_ds), ("unlabeled", unlabeled_ds)]
    if limit is not None:
        rem = max(0, limit - len(train_ds))
        if limit <= len(train_ds):
            datasets_to_run = [("train", Subset(train_ds, range(limit)))]
        else:
            datasets_to_run = [("train", train_ds), ("unlabeled", Subset(unlabeled_ds, range(rem)))]

    total_items = sum(len(ds) for _, ds in datasets_to_run)
    raw_path = out_root / "raw_embeddings.npy"

    # Pre-allocate memory-mapped .npy file (105k x 768 x 4B = ~322 MB)
    raw_mm = np.lib.format.open_memmap(
        raw_path, mode="w+", dtype=np.float32, shape=(total_items, 768)
    )

    metadata = []
    offset = 0

    with torch.no_grad():
        for split_name, ds in datasets_to_run:
            loader = DataLoader(
                ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
            )
            split_idx = 0
            for imgs, targets in tqdm(loader, desc=f"Extracting {split_name} ({len(ds):,})"):
                feats = model(imgs.to(device)).cpu().numpy().astype(np.float32)
                feats = l2_normalize(feats)
                n_batch = feats.shape[0]
                raw_mm[offset : offset + n_batch] = feats

                for j in range(n_batch):
                    label = (
                        train_ds.classes[int(targets[j])]
                        if split_name == "train"
                        else "unlabeled"
                    )
                    metadata.append(
                        {
                            "id": offset + j,
                            "split": split_name,
                            "split_idx": split_idx + j,
                            "label": label,
                            "path": (
                                f"data/images/{label}/{label}_{split_idx + j:05d}.png"
                                if split_name == "train"
                                else ""
                            ),
                        }
                    )
                offset += n_batch
                split_idx += n_batch

    raw_mm.flush()

    print(f"Fitting {pca_dim}-D randomized PCA on {total_items:,} x 768 embeddings...")
    pca = PCA(n_components=pca_dim, svd_solver="randomized", random_state=42)
    reduced = pca.fit_transform(np.asarray(raw_mm)).astype(np.float32)
    reduced = l2_normalize(reduced)

    explained = pca.explained_variance_ratio_.sum() * 100
    print(f"Done: {total_items:,} images -> 768D to {pca_dim}D ({explained:.1f}% variance retained)")

    np.save(out_root / "embeddings.npy", reduced)
    joblib.dump(pca, out_root / "pca.joblib")
    with open(out_root / "metadata.json", "w") as f:
        json.dump(metadata, f)

    print(f"Saved 105k artifacts to {out_root.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Optional cap (e.g., 25000 for a quick run)")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    build_105k_store(batch_size=args.batch_size, limit=args.limit)