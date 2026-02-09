"""Ingestion: parse -> chunk -> embed -> FAISS/BM25 + Postgres/MinIO."""
import asyncio
import hashlib
import uuid
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import get_settings
from storage.postgres_models import Document, Chunk, IngestionTask
from storage.postgres import get_session
from storage.minio_store import put_document, content_hash
from storage.faiss_store import FaissStore
from storage.bm25_store import Bm25Store
from adapters.parsers.router import parse_bytes
from adapters.embedding_client import EmbeddingClient
from rag.chunking.adaptive import adaptive_chunk, ChunkingConfig
from rag.models import DocType

_settings = get_settings()


async def run_ingestion_task(task_id: str, file_content: bytes, filename: str, mime_type: Optional[str]) -> str:
    """Background ingestion: store file, parse, chunk, embed, update FAISS/BM25, Postgres."""
    async with get_session() as session:
        task = await session.get(IngestionTask, task_id)
        if not task or task.status != "pending":
            return task_id
        task.status = "running"
        task.progress = 0.1
        await session.flush()
    try:
        content_hash_val = content_hash(file_content)
        # Idempotent: check existing doc by hash
        async with get_session() as session:
            r = await session.execute(select(Document).where(Document.content_hash == content_hash_val))
            existing = r.scalar_one_or_none()
            if existing:
                await _update_task(session, task_id, "completed", 1.0, doc_id=existing.id)
                return task_id
        # Store in MinIO
        doc_id = str(uuid.uuid4())
        path = put_document(doc_id, file_content, content_hash_val, version=1)
        # Parse
        units = parse_bytes(file_content, filename=filename, mime_type=mime_type, use_pdf_ocr=False)
        if not units:
            async with get_session() as session:
                await _update_task(session, task_id, "failed", 0.0, error_message="No content extracted")
            return task_id
        # Detect doc type for first unit
        from rag.doc_type_detector import detect_doc_type
        full_text = "\n\n".join(u.text for u in units)
        doc_type = detect_doc_type(full_text, filename=filename)
        for u in units:
            u.doc_type = doc_type
        # Chunk
        config = ChunkingConfig(
            parent_size_min=_settings.chunk_parent_size_min,
            parent_size_max=_settings.chunk_parent_size_max,
            child_size_min=_settings.chunk_child_size_min,
            child_size_max=_settings.chunk_child_size_max,
        )
        chunks = adaptive_chunk(doc_id, units, filename=filename, config=config)
        # Only embed non-parent chunks
        child_chunks = [c for c in chunks if not c.is_parent]
        if not child_chunks:
            child_chunks = chunks
        # Save document and chunks to Postgres
        async with get_session() as session:
            doc = Document(
                id=doc_id,
                filename=filename,
                content_hash=content_hash_val,
                mime_type=mime_type,
                storage_path=path,
            )
            session.add(doc)
            for c in chunks:
                ch = Chunk(
                    id=c.chunk_id,
                    doc_id=doc_id,
                    text=c.text,
                    is_parent=c.is_parent,
                    parent_id=c.parent_id,
                    metadata_=c.metadata,
                    page_num=c.page_num,
                    time_range=list(c.time_range) if c.time_range else None,
                    row_range=list(c.row_range) if c.row_range else None,
                    doc_type=c.doc_type,
                )
                session.add(ch)
            task = await session.get(IngestionTask, task_id)
            if task:
                task.doc_id = doc_id
                task.status = "running"
                task.progress = 0.4
            await session.commit()
        # Embed in batch
        embedding_client = EmbeddingClient()
        texts = [c.text for c in child_chunks]
        vectors = embedding_client.embed(texts)
        # Update FAISS (load, add, save)
        faiss_store = FaissStore()
        faiss_store.load()
        faiss_store.add([c.chunk_id for c in child_chunks], vectors)
        faiss_store.save()
        # BM25: rebuild full corpus from Postgres (all non-parent chunks)
        bm25_store = Bm25Store()
        async with get_session() as session:
            r = await session.execute(select(Chunk.id, Chunk.text).where(Chunk.is_parent == False))
            rows = r.fetchall()
        all_ids = [row[0] for row in rows]
        all_texts = [row[1] for row in rows]
        bm25_store.add(all_ids, all_texts)
        bm25_store.save()
        async with get_session() as session:
            await _update_task(session, task_id, "completed", 1.0, doc_id=doc_id)
    except Exception as e:
        async with get_session() as session:
            await _update_task(session, task_id, "failed", 0.0, error_message=str(e))
    return task_id


async def _update_task(
    session: AsyncSession,
    task_id: str,
    status: str,
    progress: float,
    doc_id: Optional[str] = None,
    error_message: Optional[str] = None,
) -> None:
    task = await session.get(IngestionTask, task_id)
    if task:
        task.status = status
        task.progress = progress
        if doc_id:
            task.doc_id = doc_id
        if error_message:
            task.error_message = error_message
        await session.flush()
