"""Ingest: POST /api/ingest, GET /api/ingest/{task_id}, POST /api/stream/ingest."""
import uuid
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, UploadFile, HTTPException
from pydantic import BaseModel
from sqlalchemy import select

from storage.postgres import get_session
from storage.postgres_models import IngestionTask
from services.ingestion_service import run_ingestion_task

router = APIRouter()


class StreamIngestEvent(BaseModel):
    text: str
    timestamp: Optional[float] = None  # optional seconds


@router.post("/ingest")
async def ingest_upload(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Multipart file upload; async background processing; returns task_id."""
    content = await file.read()
    task_id = str(uuid.uuid4())
    async with get_session() as session:
        task = IngestionTask(id=task_id, status="pending", progress=0.0)
        session.add(task)
        await session.commit()
    background_tasks.add_task(
        run_ingestion_task,
        task_id,
        content,
        file.filename or "unknown",
        file.content_type,
    )
    return {"task_id": task_id}


@router.get("/ingest/{task_id}")
async def ingest_status(task_id: str):
    """Get ingestion task status and progress."""
    async with get_session() as session:
        task = await session.get(IngestionTask, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return {
        "task_id": task_id,
        "status": task.status,
        "progress": task.progress,
        "doc_id": task.doc_id,
        "error_message": task.error_message,
    }


@router.post("/stream/ingest")
async def stream_ingest(events: list[StreamIngestEvent]):
    """Accept JSON events for streaming text with timestamps; append as transcript docs."""
    from datetime import datetime, timezone
    from rag.models import DocumentUnit, DocType
    from storage.postgres_models import Document, Chunk
    from storage.minio_store import put_document, content_hash
    from rag.chunking.adaptive import adaptive_chunk, ChunkingConfig
    from adapters.embedding_client import EmbeddingClient
    from storage.faiss_store import FaissStore
    from storage.bm25_store import Bm25Store
    from config import get_settings
    import json

    if not events:
        raise HTTPException(status_code=400, detail="No events")
    text_parts = []
    timestamps = []
    for e in events:
        text_parts.append(e.text)
        timestamps.append((e.timestamp or 0.0, e.timestamp or 0.0))
    full_text = "\n\n".join(text_parts)
    content = full_text.encode("utf-8")
    content_hash_val = content_hash(content)
    doc_id = str(uuid.uuid4())
    path = put_document(doc_id, content, content_hash_val, version=1)
    unit = DocumentUnit(text=full_text, timestamps=timestamps if any(t[0] or t[1] for t in timestamps) else None, doc_type=DocType.TRANSCRIPT)
    config = ChunkingConfig()
    chunks = adaptive_chunk(doc_id, [unit], config=config)
    child_chunks = [c for c in chunks if not c.is_parent] or chunks
    async with get_session() as session:
        doc = Document(id=doc_id, filename="stream_transcript", content_hash=content_hash_val, storage_path=path)
        session.add(doc)
        for c in chunks:
            ch = Chunk(
                id=c.chunk_id, doc_id=doc_id, text=c.text, is_parent=c.is_parent, parent_id=c.parent_id,
                metadata_=c.metadata, page_num=c.page_num, time_range=list(c.time_range) if c.time_range else None,
                row_range=list(c.row_range) if c.row_range else None, doc_type=c.doc_type,
            )
            session.add(ch)
        await session.commit()
    embedding_client = EmbeddingClient()
    vectors = embedding_client.embed([c.text for c in child_chunks])
    faiss_store = FaissStore()
    faiss_store.load()
    faiss_store.add([c.chunk_id for c in child_chunks], vectors)
    faiss_store.save()
    bm25_store = Bm25Store()
    async with get_session() as session:
        from sqlalchemy import select
        r = await session.execute(select(Chunk.id, Chunk.text).where(Chunk.is_parent == False))
        rows = r.fetchall()
    all_ids = [row[0] for row in rows]
    all_texts = [row[1] for row in rows]
    bm25_store.add(all_ids, all_texts)
    bm25_store.save()
    return {"doc_id": doc_id, "chunks": len(chunks)}
