# k-lens

Fast exact **k-NN image similarity search** powered by **ViT-B/16** embeddings and a **custom C++17 R-tree spatial index** exposed to Python via `pybind11`.

## Architecture

1. **Feature Extraction (`src/extract.py`)**: Extracts 768-D `[CLS]` embeddings using `torchvision`'s pretrained `ViT-B/16` (with Apple Silicon MPS / CUDA acceleration), L2-normalizes them so Euclidean distance is monotonically equivalent to cosine similarity ($\Vert{}u - v\Vert{}_2^2 = 2(1 - \cos(u, v))$), and compresses them to 16-D via PCA (38.2% variance retained) to prevent high-dimensional MBR overlap.
2. **Custom C++17 R-Tree Engine (`cpp/rtree.hpp`, `cpp/bindings.cpp`)**:
   - **Flat arena node storage** (`std::vector<Node>` indexed by `int` IDs) for cache locality and direct binary disk serialization (`save` / `load`).
   - **Margin-based quadratic splitting** (sum of MBR edge lengths instead of raw hypervolume, avoiding floating-point underflow in 16D).
   - **Hjaltason–Samet best-first k-NN search** using a min-heap with live telemetry (`nodes_visited`, `dist_computations`, `pruning_ratio`).
3. **Interactive Search UI (`app.py`)**: Streamlit interface to upload any image (or test held-out STL-10 queries), tune $k$, and inspect live latency, speedup vs. brute-force, and tree pruning stats.

## Benchmarks (STL-10)

Evaluated on **50 unseen test queries** against **5,000 indexed images** (509 R-tree nodes, 16-D embeddings, `max_entries=16`):
- **Index build + serialization:** `15.8 ms`
- **Avg query embedding (ViT-B/16 + PCA):** `28.32 ms`

| $k$ | Precision@$k$ | Exact vs. Brute-Force | R-Tree Mean (p95) | NumPy Brute Mean | Speedup | Nodes Pruned (Avg Dist Calcs) |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 96.0% | 50 / 50 | 0.022 ms (0.037 ms) | 0.346 ms | **15.89x** | 94.5% (187 / 5,000) |
| **5** | 95.6% | 50 / 50 | 0.024 ms (0.038 ms) | 0.204 ms | **8.65x** | 93.1% (245 / 5,000) |
| **10** | 95.2% | 50 / 50 | 0.026 ms (0.042 ms) | 0.146 ms | **5.66x** | 92.6% (268 / 5,000) |

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Compile the C++17 R-tree extension (macOS)
clang++ -O3 -Wall -shared -std=c++17 -undefined dynamic_lookup \
  $(python -m pybind11 --includes) -Icpp \
  cpp/bindings.cpp \
  -o rtree_cpp$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

# 3. Download STL-10 (5,000 train + 50 held-out queries)
python src/download_dataset.py

# 4. Extract ViT-B/16 + 16D PCA features
python src/extract.py

# 5. Build & verify the R-tree index
PYTHONPATH=. python src/build_index.py

# 6. Run unseen-query benchmarks
PYTHONPATH=. python src/evaluate.py

# 7. Launch the upload & search web app
python -m streamlit run app.py
```

## Project Structure

```text
k-lens/
├── cpp/
│   ├── rtree.hpp              # C++17 R-tree (MBR, quadratic split, best-first k-NN, persistence)
│   └── bindings.cpp           # pybind11 NumPy bindings
├── src/
│   ├── download_dataset.py    # STL-10 dataset preparation
│   ├── extract.py             # ViT-B/16 feature extraction + PCA
│   ├── build_index.py         # Index construction & exactness check
│   └── evaluate.py            # Precision@k, latency & pruning benchmark suite
├── app.py                     # Streamlit image upload & search UI
└── requirements.txt
```