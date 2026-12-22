import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rtree_cpp
from src.extract import FeatureExtractor, IMAGE_EXTENSIONS

st.set_page_config(page_title="k-lens | R-Tree Image Search", layout="wide")


@st.cache_resource
def load_engine():
    art = ROOT / "artifacts"
    tree = rtree_cpp.RTree.load(str(art / "index.rtree"))
    embeddings = np.load(art / "embeddings.npy").astype(np.float32)
    with open(art / "metadata.json") as f:
        metadata = json.load(f)
    extractor = FeatureExtractor(pca_path=str(art / "pca.joblib"))
    query_samples = sorted(
        p for p in (ROOT / "data" / "queries").rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return tree, embeddings, metadata, extractor, query_samples


def brute_force_knn(embeddings: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    dists = np.linalg.norm(embeddings - query, axis=1)
    idx = np.argpartition(dists, k)[:k]
    idx = idx[np.argsort(dists[idx])]
    return idx.tolist()


tree, embeddings, metadata, extractor, query_samples = load_engine()

st.title("k-lens — C++ R-Tree Image Search")
st.caption(
    f"ViT-B/16 (768D → 16D PCA) • Custom C++17 R-tree ({tree.size:,} images, {tree.num_nodes:,} nodes)"
)

with st.sidebar:
    st.header("Search Controls")
    k = st.slider("Number of matches (k)", min_value=1, max_value=20, value=5)
    uploaded = st.file_uploader("Upload a query image", type=["jpg", "jpeg", "png", "webp"])

    st.divider()
    if query_samples and st.button("Try random unseen test image", use_container_width=True):
        st.session_state["sample_path"] = str(random.choice(query_samples))

query_bytes = None
query_caption = None

if uploaded is not None:
    query_bytes = uploaded.getvalue()
    query_caption = f"Uploaded: {uploaded.name}"
    st.session_state.pop("sample_path", None)
elif "sample_path" in st.session_state:
    p = Path(st.session_state["sample_path"])
    if p.exists():
        query_bytes = p.read_bytes()
        query_caption = f"Unseen test query ({p.parent.name})"

if query_bytes is None:
    st.info("Upload an image in the sidebar or click **Try random unseen test image** to run a search.")
    st.stop()

# 1. Embed query image
t_emb = time.perf_counter()
q_vec = extractor.extract_single(io.BytesIO(query_bytes))
embed_ms = (time.perf_counter() - t_emb) * 1000

# 2. Search with C++ R-tree
t_rt = time.perf_counter()
results, stats = tree.knn(q_vec, k=k)
rtree_ms = (time.perf_counter() - t_rt) * 1000

# 3. Compare latency against NumPy brute-force
t_bf = time.perf_counter()
_ = brute_force_knn(embeddings, q_vec, k=k)
brute_ms = (time.perf_counter() - t_bf) * 1000
speedup = brute_ms / rtree_ms if rtree_ms > 0 else 0.0

# Layout: Query preview + live telemetry
q_col, m_col = st.columns([1, 3])
with q_col:
    st.image(Image.open(io.BytesIO(query_bytes)), caption=query_caption, width=200)

with m_col:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Embedding (ViT+PCA)", f"{embed_ms:.1f} ms")
    c2.metric("C++ R-tree Search", f"{rtree_ms:.3f} ms", f"{speedup:.1f}x vs brute")
    c3.metric("Nodes Pruned", f"{stats.pruning_ratio * 100:.1f}%")
    c4.metric("Distance Calcs", f"{stats.dist_computations:,} / {tree.size:,}")

st.subheader(f"Top {k} Similar Matches")
cols_per_row = 5
for row_start in range(0, len(results), cols_per_row):
    cols = st.columns(cols_per_row)
    for col, (rank, (item_id, dist)) in zip(
        cols, enumerate(results[row_start : row_start + cols_per_row], start=row_start + 1)
    ):
        item = metadata[item_id]
        cos_sim = max(0.0, 1.0 - (dist ** 2) / 2.0)  # Exact on unit-normalized vectors
        with col:
            st.image(Image.open(ROOT / item["path"]), use_column_width=True)
            st.caption(f"**#{rank} • {item['label']}**  \nsim: `{cos_sim:.3f}` | d: `{dist:.3f}`")