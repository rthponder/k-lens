import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import rtree_cpp
from src.extract import FeatureExtractor, IMAGE_EXTENSIONS


def brute_force_knn(embeddings: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    dists = np.linalg.norm(embeddings - query, axis=1)
    idx = np.argpartition(dists, k)[:k]
    idx = idx[np.argsort(dists[idx])]
    return idx.tolist()


def evaluate(
    query_dir: str = "data/queries",
    artifacts_dir: str = "artifacts",
    ks: tuple[int, ...] = (1, 5, 10),
) -> None:
    art = Path(artifacts_dir)
    tree = rtree_cpp.RTree.load(str(art / "index.rtree"))
    embeddings = np.load(art / "embeddings.npy").astype(np.float32)
    with open(art / "metadata.json") as f:
        metadata = json.load(f)
    labels = [m["label"] for m in metadata]

    extractor = FeatureExtractor(pca_path=str(art / "pca.joblib"))

    query_paths = sorted(
        p for p in Path(query_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not query_paths:
        raise ValueError(f"No query images found in {query_dir}")

    # 1. Embed all unseen query images
    t_emb = time.perf_counter()
    query_vecs = [extractor.extract_single(p) for p in query_paths]
    query_labels = [p.parent.name for p in query_paths]
    avg_embed_ms = (time.perf_counter() - t_emb) * 1000 / len(query_paths)

    # Warmup
    _ = tree.knn(query_vecs[0], k=max(ks))
    _ = brute_force_knn(embeddings, query_vecs[0], k=max(ks))

    print(f"Evaluated on {len(query_paths)} unseen queries | "
          f"Index: {tree.size} items, {tree.num_nodes} nodes, {tree.dim}D")
    print(f"Avg ViT-B/16 + PCA query embedding time: {avg_embed_ms:.2f} ms\n")

    for k in ks:
        rtree_times = []
        brute_times = []
        pruning_ratios = []
        dist_evals = []
        precisions = []
        exact_matches = 0
        per_class_p = defaultdict(list)

        for q_vec, q_label in zip(query_vecs, query_labels):
            t0 = time.perf_counter()
            res, stats = tree.knn(q_vec, k=k)
            rtree_times.append((time.perf_counter() - t0) * 1000)
            pruning_ratios.append(stats.pruning_ratio)
            dist_evals.append(stats.dist_computations)

            rtree_ids = [item_id for item_id, _ in res]

            t1 = time.perf_counter()
            brute_ids = brute_force_knn(embeddings, q_vec, k=k)
            brute_times.append((time.perf_counter() - t1) * 1000)

            if rtree_ids == brute_ids:
                exact_matches += 1

            hits = sum(1 for item_id in rtree_ids if labels[item_id] == q_label)
            p_at_k = hits / k
            precisions.append(p_at_k)
            per_class_p[q_label].append(p_at_k)

        rt_mean = float(np.mean(rtree_times))
        rt_p95 = float(np.percentile(rtree_times, 95))
        bf_mean = float(np.mean(brute_times))
        speedup = bf_mean / rt_mean if rt_mean > 0 else 0.0

        print(f"--- k = {k} ---")
        print(f"  Precision@{k}:      {np.mean(precisions) * 100:.1f}%")
        print(f"  Exact vs Brute:   {exact_matches}/{len(query_paths)}")
        print(f"  R-tree latency:   {rt_mean:.3f} ms mean | {rt_p95:.3f} ms p95")
        print(f"  Brute latency:    {bf_mean:.3f} ms mean ({speedup:.2f}x speedup)")
        print(f"  Nodes pruned:     {np.mean(pruning_ratios) * 100:.1f}% "
              f"(avg {np.mean(dist_evals):.0f}/{tree.size} dist calcs)\n")

        if k == 5:
            print("  Per-class Precision@5:")
            for cls in sorted(per_class_p):
                print(f"    {cls:<10} {np.mean(per_class_p[cls]) * 100:5.1f}%")
            print()


if __name__ == "__main__":
    evaluate()