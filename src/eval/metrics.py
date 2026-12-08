"""Ranking metrics for recommender evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence


def precision_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Compute Precision@K for one ranked recommendation list."""
    if k <= 0:
        raise ValueError("k must be positive")
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(item in relevant for item in top_k)
    return hits / len(top_k)


def recall_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Compute Recall@K for one ranked recommendation list."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(item in relevant for item in top_k)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Compute binary-relevance NDCG@K for one ranked recommendation list."""
    if k <= 0:
        raise ValueError("k must be positive")
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg
