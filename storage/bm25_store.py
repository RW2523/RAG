"""BM25 sparse index: persist corpus tokens + chunk_ids, reload, search."""
import json
import os
import pickle
import fcntl
import tempfile
from pathlib import Path
from typing import Optional

from config import get_settings

_settings = get_settings()

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25Okapi = None
    BM25_AVAILABLE = False


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class Bm25Store:
    """BM25 index over chunk texts with chunk_id mapping."""

    def __init__(self, index_path: Optional[str] = None):
        self.index_path = (index_path or _settings.bm25_index_path).rstrip("/")
        self._bm25: Optional[BM25Okapi] = None
        self._id_list: list[str] = []
        self._lock_path = f"{self.index_path}.lock"

    def add(self, chunk_ids: list[str], texts: list[str]) -> None:
        """Build/replace with tokenized corpus."""
        if not BM25_AVAILABLE:
            raise RuntimeError("rank_bm25 not installed")
        tokenized = [_tokenize(t) for t in texts]
        self._bm25 = BM25Okapi(tokenized)
        self._id_list = list(chunk_ids)

    def add_incremental(self, chunk_ids: list[str], texts: list[str]) -> None:
        """Append to corpus and rebuild (no native incremental in BM25Okapi)."""
        if self._bm25 is None:
            self.add(chunk_ids, texts)
            return
        # Get existing corpus from current id_list (we don't store raw texts; need to rebuild from caller)
        # So we only support full rebuild: caller should pass all chunk_ids + texts.
        self.add(chunk_ids, texts)

    def search(self, query: str, k: int) -> tuple[list[float], list[str]]:
        """Returns (scores, chunk_ids)."""
        if self._bm25 is None or not self._id_list:
            return [], []
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [float(scores[i]) for i in top_indices], [self._id_list[i] for i in top_indices]

    def save(self) -> None:
        """Persist BM25 corpus and id list."""
        if self._bm25 is None:
            return
        Path(self.index_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self._lock_path, "w") as _:
            fcntl.flock(_.fileno(), fcntl.LOCK_EX)
            try:
                fd, tmp = tempfile.mkstemp(dir=Path(self.index_path).parent, prefix="bm25_")
                os.close(fd)
                with open(tmp, "wb") as f:
                    pickle.dump({"bm25": self._bm25, "id_list": self._id_list}, f)
                os.rename(tmp, f"{self.index_path}.pkl")
            finally:
                fcntl.flock(_.fileno(), fcntl.LOCK_UN)

    def load(self) -> bool:
        """Load from disk."""
        pkl_path = f"{self.index_path}.pkl"
        if not os.path.isfile(pkl_path):
            return False
        with open(self._lock_path, "w") as _:
            fcntl.flock(_.fileno(), fcntl.LOCK_SH)
            try:
                with open(pkl_path, "rb") as f:
                    data = pickle.load(f)
                self._bm25 = data["bm25"]
                self._id_list = data.get("id_list", [])
            finally:
                fcntl.flock(_.fileno(), fcntl.LOCK_UN)
        return True

    def total(self) -> int:
        return len(self._id_list)
