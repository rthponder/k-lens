import time
import numpy as np
import rtree_cpp

embeddings = np.load("artifacts/embeddings.npy").astype(np.float32)
n, dim = embeddings.shape

t0 = time.perf_counter()
tree = rtree_cpp.RTree(dim=dim, max_entries=16)
tree.build(embeddings)
build_ms = (time.perf_counter() - t0) * 1000

tree.save("artifacts/index.rtree")
print(f"Built & saved R-tree: {tree.size} items, {tree.num_nodes} nodes in {build_ms:.1f} ms")

# Reload from disk and verify exactness on 20 random queries
loaded = rtree_cpp.RTree.load("artifacts/index.rtree")
rng = np.random.default_rng(42)
k = 5
matches = 0
total_ms = 0.0
pruning = []

for idx in rng.choice(n, size=20, replace=False):
    q = embeddings[idx]

    t1 = time.perf_counter()
    res, stats = loaded.knn(q, k=k)
    total_ms += (time.perf_counter() - t1) * 1000
    pruning.append(stats.pruning_ratio)

    rtree_ids = [item_id for item_id, _ in res]
    brute_ids = np.argsort(np.linalg.norm(embeddings - q, axis=1))[:k].tolist()
    if rtree_ids == brute_ids:
        matches += 1

print(f"Exactness vs brute-force: {matches}/20 | Avg latency: {total_ms / 20:.3f} ms | "
      f"Avg nodes pruned: {np.mean(pruning) * 100:.1f}%")