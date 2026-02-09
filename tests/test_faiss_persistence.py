"""Unit tests for FAISS persistence + reload."""
import os
import tempfile
import numpy as np

import pytest

# Use faiss-cpu for tests (no GPU required)
os.environ.setdefault("FAISS_USE_GPU", "false")


def test_faiss_add_save_load():
    from storage.faiss_store import FaissStore
    try:
        import faiss
    except ImportError:
        pytest.skip("faiss not installed")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "idx")
        dim = 8
        store = FaissStore(index_path=path, use_gpu=False, dim=dim)
        ids = ["a", "b", "c"]
        vecs = np.random.randn(3, dim).astype(np.float32)
        store.add(ids, vecs)
        assert store.total() == 3
        store.save()
        store2 = FaissStore(index_path=path, use_gpu=False, dim=dim)
        loaded = store2.load()
        assert loaded is True
        assert store2.total() == 3
        scores, indices = store2.search(vecs[0:1], k=2)
        assert len(scores) >= 1
        chunk_ids = store2.get_chunk_ids(indices)
        assert "a" in chunk_ids or "b" in chunk_ids or "c" in chunk_ids
