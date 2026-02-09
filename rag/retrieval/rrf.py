"""Weighted Reciprocal Rank Fusion (RRF)."""
from typing import Optional

from config import get_settings

_settings = get_settings()


def rrf_merge(
    dense_scores: list[tuple[str, float]],
    sparse_scores: list[tuple[str, float]],
    k: Optional[int] = None,
    dense_weight: Optional[float] = None,
    sparse_weight: Optional[float] = None,
) -> list[tuple[str, float]]:
    """Merge (chunk_id, score) lists with RRF. Returns (chunk_id, rrf_score) sorted by score desc."""
    k = k or _settings.rrf_k
    dense_weight = dense_weight if dense_weight is not None else _settings.rrf_dense_weight
    sparse_weight = sparse_weight if sparse_weight is not None else _settings.rrf_sparse_weight
    rrf_scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(dense_scores):
        rrf_scores[cid] = rrf_scores.get(cid, 0) + dense_weight * (1.0 / (k + rank + 1))
    for rank, (cid, _) in enumerate(sparse_scores):
        rrf_scores[cid] = rrf_scores.get(cid, 0) + sparse_weight * (1.0 / (k + rank + 1))
    sorted_items = sorted(rrf_scores.items(), key=lambda x: -x[1])
    return sorted_items
