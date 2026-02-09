"""OpenAI-like rerank endpoint: POST /rerank with query + documents (sentence-transformers cross-encoder)."""
import os
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Reranker API")

MODEL_NAME = os.environ.get("MODEL_NAME", "BAAI/bge-reranker-base")
_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(MODEL_NAME)
    return _model


class RerankRequest(BaseModel):
    model: str
    query: str
    documents: List[str]
    top_n: int = 50


class RerankResult(BaseModel):
    index: int
    relevance_score: float


class RerankResponse(BaseModel):
    results: List[RerankResult]


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest):
    if not req.documents:
        return RerankResponse(results=[])
    model = get_model()
    pairs = [[req.query, d] for d in req.documents]
    scores = model.predict(pairs)
    indexed = [(i, float(s)) for i, s in enumerate(scores)]
    indexed.sort(key=lambda x: -x[1])
    top = indexed[: req.top_n]
    return RerankResponse(results=[RerankResult(index=i, relevance_score=s) for i, s in top])


@app.get("/health")
def health():
    return {"status": "ok"}
