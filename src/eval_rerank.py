import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from src.extract import IMAGE_EXTENSIONS
from src.retriever import TwoStageRetriever


def oracle_768d_knn(raw_emb: np.ndarray, q_768d: np.ndarray, k: int) -> list[int]:
    sims = raw_emb @ q_768d
    idx = np.argpartition(-sims, k)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx.tolist()


def run_benchmark(query_dir: str = "data/queries", k: int = 5, rerank_m: int = 50) -> None:
    retriever = TwoStageRetriever("artifacts")
    raw_in_ram = np.array(retriever.raw_embeddings, dtype=np.float32)  # For 768-D oracle timing
    labels = [m["label"] for m in retriever.metadata]

    query_paths = sorted(
        p for p in Path(query_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    pairs = [retriever.extractor.extract_single_pair(p) for p in query_paths]
    q_labels = [p.parent.name for p in query_paths]

    # Warmup
    retriever.search_vectors(*pairs[0], k=k, rerank_candidates=rerank_m, use_rerank=True)
    oracle_768d_knn(raw_in_ram, pairs[0][1], k)

    stats = {
        "stage1": {"p": [], "recall": [], "ms": [], "per_cls": defaultdict(list)},
        "twostage": {"p": [], "recall": [], "ms": [], "s1": [], "s2": [], "per_cls": defaultdict(list)},
        "oracle": {"p": [], "ms": []},
    }

    for (q16, q768), qlab in zip(pairs, q_labels):
        # 768-D Oracle
        t0 = time.perf_counter()
        ora_ids = oracle_768d_knn(raw_in_ram, q768, k)
        stats["oracle"]["ms"].append((time.perf_counter() - t0) * 1000)
        stats["oracle"]["p"].append(sum(labels[i] == qlab for i in ora_ids) / k)
        ora_set = set(ora_ids)

        # Stage-1 Only (16-D R-tree)
        s1_res, s1_tel = retriever.search_vectors(q16, q768, k=k, use_rerank=False)
        s1_ids = [r.item_id for r in s1_res]
        s1_p = sum(r.label == qlab for r in s1_res) / k
        stats["stage1"]["p"].append(s1_p)
        stats["stage1"]["recall"].append(len(set(s1_ids) & ora_set) / k)
        stats["stage1"]["ms"].append(s1_tel.total_ms)
        stats["stage1"]["per_cls"][qlab].append(s1_p)

        # Two-Stage (16-D R-tree top-M -> 768-D Rerank)
        ts_res, ts_tel = retriever.search_vectors(
            q16, q768, k=k, rerank_candidates=rerank_m, use_rerank=True
        )
        ts_ids = [r.item_id for r in ts_res]
        ts_p = sum(r.label == qlab for r in ts_res) / k
        stats["twostage"]["p"].append(ts_p)
        stats["twostage"]["recall"].append(len(set(ts_ids) & ora_set) / k)
        stats["twostage"]["ms"].append(ts_tel.total_ms)
        stats["twostage"]["s1"].append(ts_tel.stage1_ms)
        stats["twostage"]["s2"].append(ts_tel.stage2_ms)
        stats["twostage"]["per_cls"][qlab].append(ts_p)

    print(f"=== Two-Stage Retrieve & Rerank Benchmark (k={k}, M={rerank_m}, 50 unseen queries) ===\n")
    print(f"16-D R-tree only:        P@{k} = {np.mean(stats['stage1']['p'])*100:5.1f}% | "
          f"Recall@{k} vs 768D = {np.mean(stats['stage1']['recall'])*100:5.1f}% | "
          f"Latency = {np.mean(stats['stage1']['ms']):.3f} ms")
    print(f"Two-Stage (M={rerank_m} -> 768D): P@{k} = {np.mean(stats['twostage']['p'])*100:5.1f}% | "
          f"Recall@{k} vs 768D = {np.mean(stats['twostage']['recall'])*100:5.1f}% | "
          f"Latency = {np.mean(stats['twostage']['ms']):.3f} ms "
          f"(S1: {np.mean(stats['twostage']['s1']):.3f} ms + S2: {np.mean(stats['twostage']['s2']):.3f} ms)")
    print(f"768-D Brute-Force:       P@{k} = {np.mean(stats['oracle']['p'])*100:5.1f}% | "
          f"Recall@{k} vs 768D = 100.0% | "
          f"Latency = {np.mean(stats['oracle']['ms']):.3f} ms "
          f"({np.mean(stats['oracle']['ms'])/np.mean(stats['twostage']['ms']):.1f}x slower than Two-Stage)\n")

    print("Per-class P@5 (16-D R-tree -> Two-Stage 768-D):")
    for cls in sorted(stats["stage1"]["per_cls"]):
        b = np.mean(stats["stage1"]["per_cls"][cls]) * 100
        a = np.mean(stats["twostage"]["per_cls"][cls]) * 100
        delta = a - b
        sign = "+" if delta >= 0 else ""
        print(f"  {cls:<10} {b:5.1f}% -> {a:5.1f}% ({sign}{delta:.1f}%)")


if __name__ == "__main__":
    run_benchmark()