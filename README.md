# k-lens

**k-lens** is a visual search project: you upload an image, and it finds the $k$ most similar images from a collection of **105,000 photos** in under a millisecond.

I built this to explore how image search works under the hood—specifically, how to represent images as numbers and organize them in a custom C++ spatial index (an **R-tree**) so we don't have to compare a new photo against every single image in the dataset one by one.

---

## How It Works (in Plain English)

If you try to search 105,000 images by comparing every pixel of your photo against every other photo, it's both slow and inaccurate (shifting a photo slightly changes almost every pixel). Instead, `k-lens` breaks the problem into three simple steps:

1. **Turning images into numerical "fingerprints"**
   We pass each image through a pretrained vision model (**ViT-B/16**), which summarizes what's in the picture (a dog, an airplane, a ship, etc.) as a list of 768 numbers. Visually similar images end up with similar fingerprints.

2. **Organizing the fingerprints so we can skip most of them (C++ R-tree)**
   Searching through 768 numbers for every image still gets slow as datasets grow. To make lookup fast, we compress each 768-number fingerprint down to a compact **16-number summary** (using PCA) and store those summaries in a custom **C++ R-tree**.
   You can think of an R-tree like a nested map of boxes: if a box of images is far away from your query photo, we skip the entire box without checking the images inside it. In practice, this lets us skip over **90%** of the dataset on every search.

3. **Double-checking the shortlist (Two-Stage Search)**
   Compressing 768 numbers down to 16 is great for speed, but it loses some fine visual detail. So instead of stopping at 16 numbers, `k-lens` asks the R-tree for a quick shortlist of the **50 closest candidates**, and then re-checks just those 50 images using their full **768-number fingerprints** (loaded on demand from disk to keep memory usage low). That gives us the best of both worlds: the speed of a compact index and much closer visual matches.

---

## What I Measured (STL-10 Dataset)

I tested `k-lens` on **50 unseen test photos** from the STL-10 dataset (10 everyday categories like airplanes, birds, cars, cats, dogs, and ships) at two scales:

### 1. 5,000 Labeled Images
- **Index build time:** `8.2 ms` (509 tree nodes)
- **Accuracy:** **95.6% Precision@5** (on average, nearly all 5 returned matches belong to the same category as the uploaded photo)
- **Speed:** **0.024 ms** per R-tree search—**8.65x faster** than checking all 5,000 compressed vectors one by one, while skipping **93.1%** of the tree and returning the exact same top-5 results (`50/50` exact match)
- **Effect of the 768-number double-check (reranking):** Checking a shortlist of 50 candidates with the full 768-number fingerprints lifted agreement with an exhaustive 768-number search from **16.0% → 70.8%**, while staying **4.0x faster** (`0.086 ms` vs. `0.344 ms`)

### 2. Full Scale — 105,000 Images (5,000 labeled + 100,000 unlabeled)
- **Index build time:** `267.8 ms` (10,676 tree nodes)
- **Speed & Pruning:** **0.944 ms** total search time (`0.841 ms` R-tree shortlist + `0.103 ms` 768-number rerank)—**4.7x faster** than scanning all 105,000 full fingerprints (`4.396 ms`), skipping **90.7%** of the tree
- **Match quality:** Reranking the top-50 shortlist nearly doubled agreement with an exhaustive 768-number scan (**24.0% → 47.2%** Recall@5)

*(Note: Converting a newly uploaded image into its fingerprint with the vision model takes ~28 ms on Apple Silicon; the sub-millisecond times above measure the search step itself.)*

---

## Trying It Out Locally

If you'd like to run `k-lens` on your own machine (tested on macOS with Python 3.11 and Apple Clang):

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Compile the C++ R-tree module
clang++ -O3 -Wall -shared -std=c++17 -undefined dynamic_lookup \
  $(python -m pybind11 --includes) -Icpp \
  cpp/bindings.cpp \
  -o rtree_cpp$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

# 3. Download the STL-10 dataset (5,000 train + 100,000 unlabeled + 50 test queries)
python src/download_dataset.py

# 4. Extract image fingerprints (pick either the quick 5k set or the full 105k set)
python src/extract.py                     # 5,000 images (~1 min)
# OR:
PYTHONPATH=. python src/extract_105k.py   # 105,000 images (~20 min on Apple Silicon)

# 5. Build the C++ R-tree index
PYTHONPATH=. python src/build_index.py

# 6. (Optional) Run the benchmark scripts
PYTHONPATH=. python src/evaluate.py
PYTHONPATH=. python src/eval_rerank.py

# 7. Launch the web interface
python -m streamlit run app.py
```

Once the app opens in your browser, you can upload any photo from your computer—or click **"Try random unseen test image"**—and toggle Stage-2 reranking or adjust $k$ to see how the matches and timings change live.

---

## Project Layout

```text
k-lens/
├── cpp/
│   ├── rtree.hpp              # Custom C++17 R-tree implementation and disk save/load
│   └── bindings.cpp           # Bridge connecting the C++ R-tree to Python (pybind11)
├── src/
│   ├── download_dataset.py    # Downloads and prepares STL-10 images
│   ├── extract.py             # Image fingerprint extraction (5,000 labeled images)
│   ├── extract_105k.py        # Batched extraction for all 105,000 images
│   ├── build_index.py         # Builds the R-tree index and checks exactness
│   ├── retriever.py           # Two-stage search engine (R-tree shortlist + 768-D rerank)
│   ├── evaluate.py            # Accuracy, speed, and pruning benchmarks
│   └── eval_rerank.py         # Compares 16-D search vs. two-stage reranking
├── app.py                     # Interactive Streamlit web app
└── requirements.txt           # Python dependencies
```

---

## Ideas for Future Improvements

This is an ongoing learning project—a few things I'd like to explore next:
- **Bulk-loading the R-tree (STR)** to pack bounding boxes even more tightly and speed up 105k-image searches further.
- **Comparing against FAISS** across different compression sizes (4D to 64D) to visualize where R-trees shine and where high-dimensional overlap takes over.
- **Wrapping the engine in a lightweight API** (FastAPI + Docker) with automated tests.

Thanks for taking a look! Feedback, suggestions, and questions are always welcome.