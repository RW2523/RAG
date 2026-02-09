"""Unit tests for RRF merge."""
import pytest
from rag.retrieval.rrf import rrf_merge


def test_rrf_merge_basic():
    dense = [("c1", 0.9), ("c2", 0.8), ("c3", 0.7)]
    sparse = [("c2", 10.0), ("c1", 8.0), ("c4", 7.0)]
    merged = rrf_merge(dense, sparse, k=60, dense_weight=0.5, sparse_weight=0.5)
    assert len(merged) >= 3
    ids = [m[0] for m in merged]
    assert "c1" in ids
    assert "c2" in ids
    # c2 appears in both so should rank high
    assert merged[0][1] > 0


def test_rrf_merge_empty():
    merged = rrf_merge([], [], k=60)
    assert merged == []
