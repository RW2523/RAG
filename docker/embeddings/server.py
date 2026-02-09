"""OpenAI-compatible /v1/embeddings server using sentence-transformers (bge-m3 or e5-large-v2)."""
import os
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Embeddings API")

MODEL_NAME = os.environ.get("MODEL_NAME", "BAAI/bge-m3")
_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


class EmbeddingRequest(BaseModel):
    model: str
    input: str | List[str]


class EmbeddingItem(BaseModel):
    object: str = "embedding"
    embedding: List[float]
    index: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingItem]
    model: str
    usage: dict


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
def embeddings(req: EmbeddingRequest):
    if isinstance(req.input, str):
        texts = [req.input]
    else:
        texts = req.input
    if not texts:
        raise HTTPException(status_code=400, detail="Empty input")
    model = get_model()
    embeddings_list = model.encode(texts, normalize_embeddings=True)
    embeddings_list = embeddings_list.tolist()
    data = [EmbeddingItem(embedding=e, index=i) for i, e in enumerate(embeddings_list)]
    return EmbeddingResponse(
        data=data,
        model=req.model,
        usage={"prompt_tokens": 0, "total_tokens": 0},
    )


@app.get("/health")
def health():
    return {"status": "ok"}
