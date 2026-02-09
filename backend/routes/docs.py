"""GET /api/docs, GET /api/docs/{doc_id}."""
from fastapi import APIRouter, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from storage.postgres import get_session
from storage.postgres_models import Document, Chunk

router = APIRouter()


@router.get("/docs")
async def list_docs():
    """List documents with metadata."""
    async with get_session() as session:
        r = await session.execute(select(Document).order_by(Document.created_at.desc()))
        docs = r.scalars().all()
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "content_hash": d.content_hash,
            "mime_type": d.mime_type,
            "metadata": d.metadata_,
            "created_at": d.created_at.isoformat() if d.created_at else None,
            "storage_path": d.storage_path,
        }
        for d in docs
    ]


@router.get("/docs/{doc_id}")
async def get_doc(doc_id: str):
    """Document detail."""
    async with get_session() as session:
        doc = await session.get(Document, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    async with get_session() as session:
        r = await session.execute(select(Chunk).where(Chunk.doc_id == doc_id))
        chunks = r.scalars().all()
    return {
        "id": doc.id,
        "filename": doc.filename,
        "content_hash": doc.content_hash,
        "mime_type": doc.mime_type,
        "metadata": doc.metadata_,
        "created_at": doc.created_at.isoformat() if doc.created_at else None,
        "storage_path": doc.storage_path,
        "chunks": [
            {"id": c.id, "text_preview": c.text[:200] + "..." if len(c.text) > 200 else c.text, "is_parent": c.is_parent}
            for c in chunks
        ],
    }
