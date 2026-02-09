"""POST /api/retrieve (debug), POST /api/chat, POST /api/chat/stream."""
from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel

from services.retrieval_service import retrieve
from rag.models import Citation

router = APIRouter()


class RetrieveRequest(BaseModel):
    query: str
    selected_sources: Optional[list[str]] = None
    doc_types: Optional[list[str]] = None
    time_range_minutes_ago: Optional[float] = None
    use_rerank: Optional[bool] = None


@router.post("/retrieve")
async def api_retrieve(body: RetrieveRequest):
    """Debug: returns ranked chunks with scores and metadata."""
    result = await retrieve(
        query=body.query,
        selected_sources=body.selected_sources,
        doc_types=body.doc_types,
        time_range_minutes_ago=body.time_range_minutes_ago,
        use_rerank=body.use_rerank,
    )
    return {
        "query": result.query,
        "used_reranker": result.used_reranker,
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "text": c.text[:500] + "..." if len(c.text) > 500 else c.text,
                "metadata": c.metadata,
                "dense_score": c.dense_score,
                "sparse_score": c.sparse_score,
                "rrf_score": c.rrf_score,
                "rerank_score": c.rerank_score,
                "final_score": c.final_score,
            }
            for c in result.chunks
        ],
    }
