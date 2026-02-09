"""Reranker client for local cross-encoder (OpenAI-like rerank endpoint)."""
import time
from typing import Optional

import httpx
from config import get_settings

_settings = get_settings()


class RerankerClient:
    """Calls local reranker service: POST /rerank with query + documents."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.base_url = (base_url or _settings.reranker_base_url).rstrip("/")
        self.model = model or _settings.reranker_model
        self.timeout = timeout

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int = 50,
    ) -> list[tuple[int, float]]:
        """Returns list of (original_index, score) sorted by score desc."""
        if not documents:
            return []
        for attempt in range(3):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    r = client.post(
                        f"{self.base_url}/rerank",
                        json={
                            "model": self.model,
                            "query": query,
                            "documents": documents,
                            "top_n": top_n,
                        },
                    )
                    r.raise_for_status()
                    data = r.json()
                # Expect { "results": [ {"index": 0, "relevance_score": 0.9}, ... ] }
                results = data.get("results", data) if isinstance(data, dict) else []
                out = [(item["index"], item.get("relevance_score", item.get("score", 0.0))) for item in results]
                return out[:top_n]
            except Exception as e:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        return []
