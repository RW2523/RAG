"""OpenAI-compatible embedding client for local /v1/embeddings service."""
import time
from typing import Optional

import httpx
from openai import OpenAI
from config import get_settings

_settings = get_settings()


class EmbeddingClient:
    """Calls local OpenAI-compatible embeddings API; batch embed without per-chunk HTTP."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
    ):
        self.base_url = (base_url or _settings.embedding_base_url).rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url = self.base_url + "/v1" if "/v1" not in self.base_url else self.base_url
        self.model = model or _settings.embedding_model
        self.timeout = timeout
        self._client = OpenAI(base_url=self.base_url, api_key="dummy")

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Batch embed texts; returns list of vectors."""
        if not texts:
            return []
        all_vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            for attempt in range(3):
                try:
                    r = self._client.embeddings.create(
                        model=self.model,
                        input=batch,
                        timeout=self.timeout,
                    )
                    # OpenAI returns in order
                    vecs = [d.embedding for d in sorted(r.data, key=lambda x: x.index)]
                    all_vectors.extend(vecs)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        return all_vectors

    def embed_single(self, text: str) -> list[float]:
        vs = self.embed([text])
        return vs[0] if vs else []
