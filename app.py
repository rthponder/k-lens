import io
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

from src.extract import IMAGE_EXTENSIONS
from src.retriever import TwoStageRetriever

st.set_page_config(page_title="k-lens | Two-Stage R-Tree Image Search", layout="wide")


@st.cache_resource
def load_engine():
    retriever = TwoStageRetriever(str(ROOT / "artifacts"))
    raw_in_ram = np.array(retriever.raw_embeddings, dtype=np.float32)
    query_samples = sorted(
        p for p in (ROOT / "data" / "queries").rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    unlabeled_bin = ROOT / "data" / "raw" / "stl10_binary" / "unlabeled_X.bin"
    unlabeled_mm = (
        np.memmap(unlabeled_bin, dtype=np.uint8, mode="r", shape=(100000, 3, 96, 96))
        if unlabeled_bin.exists()
        else None
    )
    return retriever, raw_in_ram, query_samples, unlabeled_mm


def brute_768d_knn(raw_emb: np.ndarray, q_768d: np.ndarray, k: int) -> list[int]:
    sims = raw_emb @ q_768d
    idx = np.argpartition(-sims, k)[:k]
    return idx[np.argsort(-sims[idx])].tolist()


def load_match_image(item_id: int) -> Image.Image:
    meta = retriever.metadata[item_id]
    if meta.get("path"):
        return Image.open(ROOT / meta["path"])
    arr = np.transpose(unlabeled_mm[meta["split_idx"]], (2, 1, 0))
    return Image.fromarray(arr)


retriever, raw_in_ram, query_samples, unlabeled_mm = load_engine()

st.title("k-lens — Two-Stage C++ R-Tree Image Search")
st.caption(
    f"ViT-B/16 (768D → 16D PCA) • Custom C++17 R-tree ({retriever.tree.size:,} images, "
    f"{retriever.tree.num_nodes:,} nodes) • Memory-Mapped 768D Reranking"
)

with st.sidebar:
    st.header("Search Controls")
    k = st.slider("Number of matches (k)", min_value=1, max_value=20, value=5)
    use_rerank = st.toggle("Enable Stage-2 768-D Reranking", value=True)
    rerank_m = st.slider(
        "Stage-1 candidate pool (M)",
        min_value=max(k, 10),
        max_value=500,
        value=100,
        disabled=not use_rerank,
    )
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

# 1. Single-pass ViT-B/16 + PCA embedding
t_emb = time.perf_counter()
q_16d, q_768d = retriever.extractor.extract_single_pair(io.BytesIO(query_bytes))
embed_ms = (time.perf_counter() - t_emb) * 1000

# 2. Two-stage retrieval
results, tel = retriever.search_vectors(
    q_16d, q_768d, k=k, rerank_candidates=rerank_m, use_rerank=use_rerank
)

# 3. 768-D brute-force reference timing
t_bf = time.perf_counter()
_ = brute_768d_knn(raw_in_ram, q_768d, k)
brute_ms = (time.perf_counter() - t_bf) * 1000
speedup = brute_ms / tel.total_ms if tel.total_ms > 0 else 0.0

q_col, m_col = st.columns([1, 3])
with q_col:
    st.image(Image.open(io.BytesIO(query_bytes)), caption=query_caption, width=200)

with m_col:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Embedding (ViT+PCA)", f"{embed_ms:.1f} ms")
    c2.metric("Total Search", f"{tel.total_ms:.3f} ms", f"{speedup:.1f}x vs 768D brute")
    c3.metric("Nodes Pruned", f"{tel.pruning_ratio * 100:.1f}%")
    c4.metric(
        "Stage 1 / Stage 2",
        f"{tel.stage1_ms:.3f} / {tel.stage2_ms:.3f} ms",
        f"{tel.candidates_fetched} cands",
    )

st.subheader(f"Top {k} Similar Matches")
cols_per_row = 5
for row_start in range(0, len(results), cols_per_row):
    cols = st.columns(cols_per_row)
    for col, (rank, res) in zip(
        cols, enumerate(results[row_start : row_start + cols_per_row], start=row_start + 1)
    ):
        with col:
            st.image(load_match_image(res.item_id), use_column_width=True)
            st.caption(
                f"**#{rank} • {res.label}**  \n"
                f"{'768D' if use_rerank else '16D'} sim: `{res.score:.3f}` | d16: `{res.rtree_dist:.3f}`"
            )