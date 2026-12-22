import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rtree_cpp
from src.extract import FeatureExtractor


@dataclass
class RetrievalResult:
    item_id: int
    score: float       # Cosine similarity (768-D if reranked, 16-D otherwise)
    rtree_dist: float  # Stage-1 16-D Euclidean distance
    label: str
    path: str


@dataclass
class RetrievalTelemetry:
    stage1_ms: float
    stage2_ms: float
    total_ms: float
    nodes_visited: int
    total_nodes: int
    pruning_ratio: float
    dist_computations: int
    candidates_fetched: int


class TwoStageRetriever:
    def __init__(self, artifacts_dir: str = "artifacts"):
        art = Path(artifacts_dir)
        self.tree = rtree_cpp.RTree.load(str(art / "index.rtree"))
        # Memory-mapped so only the top-M candidate rows are paged into RAM per query
        self.raw_embeddings = np.load(art / "raw_embeddings.npy", mmap_mode="r")
        with open(art / "metadata.json") as f:
            self.metadata = json.load(f)
        self.extractor = FeatureExtractor(pca_path=str(art / "pca.joblib"))

    def search_vectors(
        self,
        q_16d: np.ndarray,
        q_768d: np.ndarray,
        k: int = 5,
        rerank_candidates: int = 50,
        use_rerank: bool = True,
    ) -> tuple[list[RetrievalResult], RetrievalTelemetry]:
        m = max(k, rerank_candidates) if use_rerank else k

        # Stage 1: Fast C++ R-tree candidate generation in 16-D
        t0 = time.perf_counter()
        stage1_res, stats = self.tree.knn(q_16d, k=m)
        stage1_ms = (time.perf_counter() - t0) * 1000

        if not use_rerank:
            results = [
                RetrievalResult(
                    item_id=item_id,
                    score=float(1.0 - (dist ** 2) / 2.0),
                    rtree_dist=float(dist),
                    label=self.metadata[item_id]["label"],
                    path=self.metadata[item_id]["path"],
                )
                for item_id, dist in stage1_res[:k]
            ]
            telemetry = RetrievalTelemetry(
                stage1_ms=stage1_ms,
                stage2_ms=0.0,
                total_ms=stage1_ms,
                nodes_visited=stats.nodes_visited,
                total_nodes=stats.total_nodes,
                pruning_ratio=stats.pruning_ratio,
                dist_computations=stats.dist_computations,
                candidates_fetched=len(stage1_res),
            )
            return results, telemetry

        # Stage 2: Exact 768-D cosine reranking on the M candidates
        t1 = time.perf_counter()
        cand_ids = [item_id for item_id, _ in stage1_res]
        dist_map = {item_id: float(dist) for item_id, dist in stage1_res}

        cand_vecs = np.asarray(self.raw_embeddings[cand_ids], dtype=np.float32)
        sims = cand_vecs @ q_768d  # Exact cosine similarity on unit-normalized vectors
        top_order = np.argsort(-sims)[:k]
        stage2_ms = (time.perf_counter() - t1) * 1000

        results = []
        for idx in top_order:
            item_id = cand_ids[int(idx)]
            results.append(
                RetrievalResult(
                    item_id=item_id,
                    score=float(sims[int(idx)]),
                    rtree_dist=dist_map[item_id],
                    label=self.metadata[item_id]["label"],
                    path=self.metadata[item_id]["path"],
                )
            )

        telemetry = RetrievalTelemetry(
            stage1_ms=stage1_ms,
            stage2_ms=stage2_ms,
            total_ms=stage1_ms + stage2_ms,
            nodes_visited=stats.nodes_visited,
            total_nodes=stats.total_nodes,
            pruning_ratio=stats.pruning_ratio,
            dist_computations=stats.dist_computations,
            candidates_fetched=len(stage1_res),
        )
        return results, telemetry