# k-lens

Two-stage **k-NN image similarity search** powered by **ViT-B/16** embeddings, a **custom C++17 R-tree spatial index** (`pybind11`), and **memory-mapped 768-D cosine reranking**—scaled to **105,000 STL-10 images** with sub-millisecond retrieval.

## Architecture

1. **Feature Extraction (`src/extract.py`, `src/extract_105k.py`)**
   - Extracts 768-D `[CLS]` embeddings using `torchvision`'s pretrained `ViT-B/16` (Apple Silicon MPS / CUDA accelerated).
   - L2-normalizes vectors so Euclidean distance is monotonically equivalent to cosine similarity ($\Vert{}u - v\Vert{}_2^2 = 2(1 - \cos(u, v))$).
   - Compresses to 16-D via randomized PCA for compact spatial indexing while storing the full 768-D vectors on disk as a memory-mapped array (`raw_embeddings.npy`).
2. **Stage 1 — Custom C++17 R-Tree Engine (`cpp/rtree.hpp`, `cpp/bindings.cpp`)**
   - **Flat arena node storage** (`std::vector<Node>` indexed by `int` IDs) for cache locality and direct binary persistence (`save` / `load`).
   - **Margin-based quadratic splitting** (sum of MBR edge lengths instead of raw hypervolume, preventing floating-point underflow in 16D).
   - **Hjaltason–Samet best-first k-NN search** using a min-heap with live telemetry (`nodes_visited`, `dist_computations`, `pruning_ratio`).
3. **Stage 2 — Memory-Mapped 768-D Reranking (`src/retriever.py`)**
   - Fetches the top-$M$ candidates from the C++ R-tree in 16-D space, pages only those $M$ rows from `raw_embeddings.npy` (`mmap_mode="r"`), and reranks by exact 768-D cosine similarity.
4. **Interactive Search UI (`app.py`)**
   - Streamlit app to upload any image or sample unseen STL-10 queries, toggle Stage-2 reranking, tune $k$ and candidate pool $M$, and inspect live latency, speedup, and pruning stats. Unlabeled STL-10 matches are lazy-read directly from `unlabeled_X.bin` via `np.memmap`.

## Benchmarks (STL-10, 50 Unseen Test Queries)

### 1. Labeled Split — 5,000 Images (509 R-tree nodes, 16-D PCA: 38.2% variance)
- **Index build + serialization:** `8.2 ms` | **Avg query embedding (ViT-B/16 + PCA):** `28.32 ms`

**Stage-1 C++ R-Tree vs. 16-D NumPy Brute-Force**

| $k$ | Precision@$k$ | Exact vs. Brute | R-Tree Mean (p95) | 16-D Brute Mean | Speedup | Nodes Pruned (Avg Dist Calcs) |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 96.0% | 50 / 50 | 0.022 ms (0.037 ms) | 0.346 ms | **15.89x** | 94.5% (187 / 5,000) |
| **5** | 95.6% | 50 / 50 | 0.024 ms (0.038 ms) | 0.204 ms | **8.65x** | 93.1% (245 / 5,000) |
| **10** | 95.2% | 50 / 50 | 0.026 ms (0.042 ms) | 0.146 ms | **5.66x** | 92.6% (268 / 5,000) |

**Two-Stage Retrieve & Rerank ($k=5, M=50$)**

| Strategy | Precision@5 | Recall@5 vs. 768-D Oracle | Mean Latency | Speedup vs. 768-D Brute |
|---|---:|---:|---:|---:|
| 16-D R-Tree only | 95.6% | 16.0% | 0.025 ms | 13.8x |
| **Two-Stage ($M=50 \to$ 768-D)** | **95.2%** | **70.8% (4.4x lift)** | **0.086 ms** (0.024 + 0.062 ms) | **4.0x** |
| 768-D Brute-Force (Oracle) | 95.2% | 100.0% | 0.344 ms | 1.0x |

### 2. Full Scale — 105,000 Images (5k train + 100k unlabeled, 10,676 nodes, 16-D PCA: 23.7% variance)
- **Index build + serialization:** `267.8 ms` | **Avg nodes pruned:** `90.7%`

| Strategy ($k=5$) | Recall@5 vs. 768-D Oracle | Mean Latency | Speedup vs. 768-D Brute |
|---|---:|---:|---:|
| 16-D R-Tree only | 24.0% | 1.035 ms | 4.2x |
| **Two-Stage ($M=50 \to$ 768-D)** | **47.2%** | **0.944 ms** (0.841 + 0.103 ms) | **4.7x** |
| 768-D Brute-Force (Oracle) | 100.0% | 4.396 ms | 1.0x |

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Compile the C++17 R-tree extension (macOS)
clang++ -O3 -Wall -shared -std=c++17 -undefined dynamic_lookup \
  $(python -m pybind11 --includes) -Icpp \
  cpp/bindings.cpp \
  -o rtree_cpp$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

# 3. Download STL-10 (train + unlabeled + 50 held-out test queries)
python src/download_dataset.py

# 4. Extract ViT-B/16 + 16-D PCA features (pick 5k or full 105k)
python src/extract.py                  # 5,000 labeled images (~1 min)
# OR:
PYTHONPATH=. python src/extract_105k.py  # 105,000 images (~20 min on MPS)

# 5. Build & verify the C++ R-tree index
PYTHONPATH=. python src/build_index.py

# 6. Run benchmarks
PYTHONPATH=. python src/evaluate.py      # 16-D R-tree vs. brute-force
PYTHONPATH=. python src/eval_rerank.py   # Two-Stage vs. 768-D oracle

# 7. Launch the Streamlit UI
python -m streamlit run app.py
```

## Project Structure

```text
k-lens/
├── cpp/
│   ├── rtree.hpp              # C++17 R-tree (MBR, quadratic split, best-first k-NN, persistence)
│   └── bindings.cpp           # pybind11 NumPy bindings
├── src/
│   ├── download_dataset.py    # STL-10 dataset & held-out query preparation
│   ├── extract.py             # ViT-B/16 + 16-D PCA extraction (5k labeled split)
│   ├── extract_105k.py        # Batched DataLoader extraction for 105k images (memmap)
│   ├── build_index.py         # C++ R-tree build, serialization & exactness check
│   ├── retriever.py           # Reusable Two-Stage Retrieve & Rerank engine
│   ├── evaluate.py            # Unseen-query Precision@k, latency & pruning benchmark
│   └── eval_rerank.py         # Two-Stage vs. 768-D oracle Recall@k benchmark
├── app.py                     # Streamlit upload & search UI (105k memmap-backed)
└── requirements.txt
```