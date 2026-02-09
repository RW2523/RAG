"""Hybrid retrieval: FAISS + BM25 -> RRF -> filter -> rerank -> diversity -> dedupe."""
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional, Union

import numpy as np
from config import get_settings

from rag.models import RetrievedChunk
from rag.retrieval.rrf import rrf_merge
from rag.retrieval.time_decay import time_decay_score
from rag.retrieval.dedupe import dedupe_chunks
from rag.retrieval.diversity import apply_diversity
from storage.faiss_store import FaissStore
from storage.bm25_store import Bm25Store
from adapters.embedding_client import EmbeddingClient
from adapters.reranker_client import RerankerClient

_settings = get_settings()


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    query: str
    used_reranker: bool


async def hybrid_retrieve(
    query: str,
    query_variants: Optional[list[str]] = None,
    top_k: Optional[int] = None,
    rerank_top_n: Optional[int] = None,
    filter_doc_ids: Optional[list[str]] = None,
    filter_doc_types: Optional[list[str]] = None,
    time_range_minutes_ago: Optional[float] = None,
    faiss_store: Optional[FaissStore] = None,
    bm25_store: Optional[Bm25Store] = None,
    embedding_client: Optional[EmbeddingClient] = None,
    reranker_client: Optional[RerankerClient] = None,
    use_rerank: Optional[bool] = None,
    chunk_lookup: Optional[Union[Callable[[list[str]], list[dict]], Callable[[list[str]], Awaitable[list[dict]]]]] = None,
) -> RetrievalResult:
    """
    Two-stage: FAISS topK' -> optional Postgres filter by metadata -> rerank.
    chunk_lookup(chunk_ids) should return list of dict with id, doc_id, text, metadata, parent_id, etc.
    """
    top_k = top_k or _settings.retrieval_top_k
    rerank_top_n = rerank_top_n or _settings.rerank_top_n
    use_rerank = use_rerank if use_rerank is not None else _settings.reranker_enabled
    faiss_store = faiss_store or FaissStore()
    bm25_store = bm25_store or Bm25Store()
    embedding_client = embedding_client or EmbeddingClient()
    reranker_client = reranker_client or RerankerClient() if use_rerank else None
    query_variants = query_variants or [query]

    all_dense: list[tuple[str, float]] = []
    all_sparse: list[tuple[str, float]] = []

    for qv in query_variants:
        # Dense
        faiss_store.load()
        vec = embedding_client.embed_single(qv)
        scores, indices = faiss_store.search(np.array(vec), top_k)
        ids = faiss_store.get_chunk_ids(indices)
        for i, cid in enumerate(ids):
            all_dense.append((cid, float(scores[i]) if i < len(scores) else 0.0))
        # Sparse
        bm25_store.load()
        bm25_scores, bm25_ids = bm25_store.search(qv, top_k)
        for cid, sc in zip(bm25_ids, bm25_scores):
            all_sparse.append((cid, sc))
    # Merge with RRF
    merged = rrf_merge(all_dense, all_sparse)
    merged_ids = [c[0] for c in merged]

    if not chunk_lookup or not merged_ids:
        return RetrievalResult(chunks=[], query=query, used_reranker=False)

    # Resolve chunks (from Postgres or in-memory)
    import asyncio
    result = chunk_lookup(merged_ids)
    chunk_rows = await result if asyncio.iscoroutine(result) else result
    if filter_doc_ids or filter_doc_types or time_range_minutes_ago is not None:
        from datetime import datetime, timedelta, timezone
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=time_range_minutes_ago) if time_range_minutes_ago else None
        filtered_rows = []
        for row in chunk_rows:
            if filter_doc_ids and row.get("doc_id") not in filter_doc_ids:
                continue
            if filter_doc_types and (row.get("doc_type") or "") not in filter_doc_types:
                continue
            if cutoff and row.get("created_at"):
                try:
                    ts = row["created_at"]
                    if hasattr(ts, "replace"):
                        ts = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts
                    if ts < cutoff:
                        continue
                except Exception:
                    pass
            filtered_rows.append(row)
        chunk_rows = filtered_rows
    # Build RetrievedChunk list with RRF score
    id_to_score = {c[0]: c[1] for c in merged}
    chunks = []
    for row in chunk_rows:
        cid = row.get("id")
        if cid not in id_to_score:
            continue
        chunks.append(
            RetrievedChunk(
                chunk_id=cid,
                doc_id=row.get("doc_id", ""),
                text=row.get("text", ""),
                metadata=row.get("metadata_") or row.get("metadata") or {},
                rrf_score=id_to_score[cid],
                parent_id=row.get("parent_id"),
                parent_text=row.get("parent_text"),
            )
        )
    # Time decay
    for c in chunks:
        meta = c.metadata or {}
        ts = meta.get("created_at")
        if ts and c.rrf_score is not None:
            c.final_score = time_decay_score(c.rrf_score, ts)
        else:
            c.final_score = c.rrf_score
    chunks = sorted(chunks, key=lambda x: -(x.final_score or 0))

    # Rerank top N
    if use_rerank and reranker_client and len(chunks) > rerank_top_n:
        top_for_rerank = chunks[: min(len(chunks), 100)]
        docs = [c.text for c in top_for_rerank]
        reranked = reranker_client.rerank(query, docs, top_n=rerank_top_n)
        order = [top_for_rerank[r[0]] for r in reranked]
        for i, (_, score) in enumerate(reranked):
            if i < len(order):
                order[i].rerank_score = score
                order[i].final_score = score
        chunks = order + [c for c in chunks if c not in top_for_rerank][:rerank_top_n]
    else:
        chunks = chunks[:rerank_top_n]

    chunks = apply_diversity(chunks, max_per_doc=10, prefer_authoritative=True)
    chunks = dedupe_chunks(chunks, threshold=0.6)
    return RetrievalResult(chunks=chunks, query=query, used_reranker=use_rerank)
