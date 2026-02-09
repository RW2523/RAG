"""FAISS index: persist/load, incremental add, GPU/CPU support."""
import os
import tempfile
import fcntl
from pathlib import Path
from typing import Optional

import numpy as np
from config import get_settings

_settings = get_settings()

try:
    import faiss
    FAISS_AVAILABLE = True
    FAISS_GPU_AVAILABLE = (
        getattr(faiss, "StandardGpuResources", None) is not None
        and _settings.faiss_use_gpu
    )
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False
    FAISS_GPU_AVAILABLE = False


class FaissStore:
    """FAISS index with chunk_id mapping and atomic writes."""

    def __init__(self, index_path: Optional[str] = None, use_gpu: Optional[bool] = None, dim: Optional[int] = None):
        self.index_path = (index_path or _settings.faiss_index_path).rstrip("/")
        self.use_gpu = use_gpu if use_gpu is not None else _settings.faiss_use_gpu
        self.dim = dim if dim is not None else _settings.embedding_dim
        self._index: Optional[faiss.Index] = None
        self._id_list: list[str] = []
        self._lock_path = f"{self.index_path}.lock"

    def _create_index(self, n: int = 0) -> "faiss.Index":
        if not FAISS_AVAILABLE or faiss is None:
            raise RuntimeError("faiss not installed")
        # L2 distance index; we use inner product later via normalize
        index = faiss.IndexFlatIP(self.dim)
        if self.use_gpu and FAISS_GPU_AVAILABLE and hasattr(faiss, "StandardGpuResources"):
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        return index

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return x.astype(np.float32) / norms

    def add(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        """Add vectors; vectors shape (n, dim), float32."""
        if not FAISS_AVAILABLE:
            raise RuntimeError("faiss not installed")
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        vectors = self._normalize(vectors)
        if self._index is None:
            self._index = self._create_index()
            self._id_list = []
        self._index.add(vectors)
        self._id_list.extend(chunk_ids)

    def search(self, query_vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (distances, indices) where indices refer to self._id_list."""
        if self._index is None:
            return np.array([]), np.array([], dtype=np.int64)
        q = np.asarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q = self._normalize(q)
        scores, indices = self._index.search(q, min(k, self._index.ntotal))
        return scores[0], indices[0]

    def get_chunk_ids(self, indices: np.ndarray) -> list[str]:
        return [self._id_list[i] for i in indices if 0 <= i < len(self._id_list)]

    def save(self) -> None:
        """Atomic write: save to temp then rename."""
        Path(self.index_path).parent.mkdir(parents=True, exist_ok=True)
        index = self._index
        if index is None:
            return
        # If GPU index, copy to CPU for serialization
        if hasattr(faiss, "index_gpu_to_cpu") and hasattr(index, "getDevice"):
            try:
                index = faiss.index_gpu_to_cpu(index)
            except Exception:
                pass
        with open(self._lock_path, "w") as _:
            fcntl.flock(_.fileno(), fcntl.LOCK_EX)
            try:
                fd, tmp = tempfile.mkstemp(dir=Path(self.index_path).parent, prefix="faiss_")
                os.close(fd)
                faiss.write_index(index, tmp)
                os.rename(tmp, f"{self.index_path}.bin")
                id_path = f"{self.index_path}_ids.txt"
                with open(id_path, "w") as f:
                    for i in self._id_list:
                        f.write(i + "\n")
            finally:
                fcntl.flock(_.fileno(), fcntl.LOCK_UN)

    def load(self) -> bool:
        """Load from disk. Returns True if loaded."""
        bin_path = f"{self.index_path}.bin"
        id_path = f"{self.index_path}_ids.txt"
        if not os.path.isfile(bin_path) or not os.path.isfile(id_path):
            return False
        with open(self._lock_path, "w") as _:
            fcntl.flock(_.fileno(), fcntl.LOCK_SH)
            try:
                self._index = faiss.read_index(bin_path)
                if self.use_gpu and FAISS_GPU_AVAILABLE and hasattr(faiss, "StandardGpuResources"):
                    res = faiss.StandardGpuResources()
                    self._index = faiss.index_cpu_to_gpu(res, 0, self._index)
                self._id_list = []
                with open(id_path) as f:
                    self._id_list = [line.strip() for line in f if line.strip()]
            finally:
                fcntl.flock(_.fileno(), fcntl.LOCK_UN)
        return True

    def total(self) -> int:
        if self._index is None:
            return 0
        return self._index.ntotal
