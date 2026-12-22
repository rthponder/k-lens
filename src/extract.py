import json
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.decomposition import PCA
from torchvision.models import ViT_B_16_Weights, vit_b_16
from tqdm import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class FeatureExtractor:
    def __init__(self, pca_path: str | None = None):
        self.device = get_device()
        weights = ViT_B_16_Weights.DEFAULT
        self.preprocess = weights.transforms()

        model = vit_b_16(weights=weights)
        model.heads = nn.Identity()  # Output 768-D [CLS] token embeddings
        self.model = model.to(self.device).eval()

        self.pca = joblib.load(pca_path) if pca_path else None

    @torch.no_grad()
    def extract_batch(
        self, image_paths: List[Path], batch_size: int = 32
    ) -> Tuple[np.ndarray, List[Path]]:
        embeddings = []
        valid_paths = []
        batch_tensors = []

        for path in tqdm(image_paths, desc="Extracting ViT-B/16 features"):
            try:
                img = Image.open(path).convert("RGB")
                batch_tensors.append(self.preprocess(img))
                valid_paths.append(path)
            except Exception as e:
                print(f"Skipping {path}: {e}")
                continue

            if len(batch_tensors) == batch_size:
                batch = torch.stack(batch_tensors).to(self.device)
                feats = self.model(batch).cpu().numpy()
                embeddings.append(feats)
                batch_tensors.clear()

        if batch_tensors:
            batch = torch.stack(batch_tensors).to(self.device)
            feats = self.model(batch).cpu().numpy()
            embeddings.append(feats)

        if not embeddings:
            raise RuntimeError("No valid images could be processed.")

        raw = np.vstack(embeddings).astype(np.float32)
        return l2_normalize(raw), valid_paths

    @torch.no_grad()
    def extract_single(self, image_path: str | Path) -> np.ndarray:
        """Extract a single query image vector (applies PCA if loaded)."""
        img = Image.open(image_path).convert("RGB")
        tensor = self.preprocess(img).unsqueeze(0).to(self.device)
        vec = l2_normalize(self.model(tensor).cpu().numpy().astype(np.float32))
        if self.pca is not None:
            vec = l2_normalize(self.pca.transform(vec).astype(np.float32))
        return vec[0]

    @torch.no_grad()
    def extract_single_pair(
        self, image_path: str | Path
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (vec_16d, vec_768d) in a single ViT forward pass."""
        img = Image.open(image_path).convert("RGB")
        tensor = self.preprocess(img).unsqueeze(0).to(self.device)
        raw = l2_normalize(self.model(tensor).cpu().numpy().astype(np.float32))
        if self.pca is None:
            raise RuntimeError("PCA model must be loaded to produce reduced vectors.")
        reduced = l2_normalize(self.pca.transform(raw).astype(np.float32))
        return reduced[0], raw[0]


def build_feature_store(
    image_dir: str = "data/images",
    output_dir: str = "artifacts",
    pca_dim: int = 16,
    batch_size: int = 32,
) -> None:
    image_root = Path(image_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in image_root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No images found in {image_root.resolve()}")

    extractor = FeatureExtractor()
    raw_embeddings, valid_paths = extractor.extract_batch(
        image_paths, batch_size=batch_size
    )

    n_components = min(pca_dim, raw_embeddings.shape[0], raw_embeddings.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    reduced = pca.fit_transform(raw_embeddings).astype(np.float32)
    reduced = l2_normalize(reduced)

    explained = pca.explained_variance_ratio_.sum() * 100
    print(
        f"Extracted {len(valid_paths)} images -> reduced {raw_embeddings.shape[1]}D "
        f"to {n_components}D ({explained:.1f}% variance retained)"
    )

    np.save(out_root / "raw_embeddings.npy", raw_embeddings)
    np.save(out_root / "embeddings.npy", reduced)
    joblib.dump(pca, out_root / "pca.joblib")

    metadata = [
        {"id": idx, "path": str(path), "label": path.parent.name}
        for idx, path in enumerate(valid_paths)
    ]
    with open(out_root / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved artifacts to {out_root.resolve()}")


if __name__ == "__main__":
    build_feature_store()