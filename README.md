# k-lens

**k-lens** is an image similarity search project. You upload an image, and it returns the $k$ most similar images from a dataset of **105,000 photos** in under a millisecond.

I built this project to practice implementing a spatial index (an **R-tree**) from scratch in C++ and connecting it to a vision model in Python.

---

## How It Works

1. **Image Feature Extraction**
   Each image is passed through a pretrained Vision Transformer (**ViT-B/16**), which converts the image into a list of **768 numbers** representing its visual content. Images that look similar produce similar lists of numbers.

2. **Compression and R-Tree Indexing (C++)**
   Comparing 768 numbers across 105,000 images gets slow. To speed up lookup, we reduce each 768-number vector to **16 numbers** using PCA and store them in a custom **C++17 R-tree**.
   The R-tree groups nearby vectors inside bounding ranges. When a new image is searched, any group whose range is too far from the query is skipped—allowing the search to skip over **90%** of the dataset.

3. **Two-Stage Reranking**
   Compressing 768 numbers down to 16 saves time but loses some visual detail. To recover that detail, `k-lens` first retrieves the **50 closest candidates** using the 16-number R-tree, and then re-scores only those 50 images using their full **768-number** vectors (read directly from disk on demand to keep memory usage low).

---

## Benchmark Results (STL-10 Dataset)

Tested on **50 unseen test images** from the STL-10 dataset (10 everyday categories: airplane, bird, car, cat, deer, dog, horse, monkey, ship, and truck):

### 1. 5,000 Labeled Images
- **Index build time:** `8.2 ms` (509 tree nodes)
- **Category accuracy:** **95.6% Precision@5** (almost all 5 returned matches belong to the same category as the query image)
- **Search speed (16-D R-tree):** **0.024 ms** per query—**8.65x faster** than checking all 5,000 compressed vectors one by one, skipping **93.1%** of the tree and matching brute-force results **50/50** times
- **Two-stage reranking (`M=50`):** Improved overlap with an exhaustive 768-number search from **16.0% → 70.8%** Recall@5 while staying **4.0x faster** (`0.086 ms` vs. `0.344 ms`)

### 2. Full Scale — 105,000 Images (5,000 labeled + 100,000 unlabeled)
- **Index build time:** `267.8 ms` (10,676 tree nodes)
- **Search speed:** **0.944 ms** total (`0.841 ms` R-tree search + `0.103 ms` 768-D rerank)—**4.7x faster** than scanning all 105,000 full 768-D vectors (`4.396 ms`), skipping **90.7%** of the tree
- **Two-stage reranking (`M=50`):** Improved overlap with an exhaustive 768-D search from **24.0% → 47.2%** Recall@5

*(Note: Converting a newly uploaded image into its vector with ViT-B/16 takes ~28 ms on Apple Silicon; the sub-millisecond figures above measure the search step itself.)*

---

## Running It Locally

Tested on macOS with Python 3.11 and Apple Clang:

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Compile the C++ R-tree extension
clang++ -O3 -Wall -shared -std=c++17 -undefined dynamic_lookup \
  $(python -m pybind11 --includes) -Icpp \
  cpp/bindings.cpp \
  -o rtree_cpp$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

# 3. Download STL-10 (5,000 train + 100,000 unlabeled + 50 test queries)
python src/download_dataset.py

# 4. Extract image features (choose either 5,000 or all 105,000 images)
python src/extract.py                     # 5,000 images (~1 min)
# OR:
PYTHONPATH=. python src/extract_105k.py   # 105,000 images (~20 min on Apple Silicon)

# 5. Build the C++ R-tree index
PYTHONPATH=. python src/build_index.py

# 6. (Optional) Run the benchmark scripts
PYTHONPATH=. python src/evaluate.py
PYTHONPATH=. python src/eval_rerank.py

# 7. Start the web app
python -m streamlit run app.py
```

Once the app opens in your browser, you can upload an image from your computer or click **"Try random unseen test image"**, adjust $k$, and toggle Stage-2 reranking to see how the results and timings change.

---

## Project Structure

```text
k-lens/
├── cpp/
│   ├── rtree.hpp              # C++17 R-tree implementation with binary save/load
│   └── bindings.cpp           # pybind11 bindings exposing the R-tree to Python
├── src/
│   ├── download_dataset.py    # Downloads and prepares the STL-10 dataset
│   ├── extract.py             # Feature extraction for the 5,000 labeled images
│   ├── extract_105k.py        # Batched feature extraction for all 105,000 images
│   ├── build_index.py         # Builds the R-tree index and verifies exactness
│   ├── retriever.py           # Two-stage search engine (R-tree + 768-D rerank)
│   ├── evaluate.py            # Accuracy, latency, and pruning benchmarks
│   └── eval_rerank.py         # Compares 16-D search vs. two-stage reranking
├── app.py                     # Streamlit web interface
└── requirements.txt           # Python dependencies
```

---

## Planned Improvements

- **STR bulk loading** in C++ to pack the R-tree more tightly and reduce search latency on 105k images.
- **Comparisons against FAISS** across different PCA dimensions (4D–64D) to study how R-tree pruning changes with dimensionality.
- **A standalone API** (FastAPI + Docker) with automated tests.

Thank you for visiting this repository.