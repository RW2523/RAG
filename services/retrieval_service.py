"""Retrieval service: query understanding + hybrid retrieve + chunk lookup from Postgres."""
from typing import Optional

from sqlalchemy import select

from rag.query_understanding import (
    classify_intent,
    extract_constraints,
    expand_query_heuristic,
)
from rag.retrieval.hybrid import hybrid_retrieve, RetrievalResult
from storage.postgres import get_session
from storage.postgres_models import Chunk, Document


async def chunk_lookup(chunk_ids: list[str]) -> list[dict]:
    """Fetch chunks by ids from Postgres; return list of dicts for hybrid_retrieve."""
    if not chunk_ids:
        return []
    async with get_session() as session:
        r = await session.execute(
            select(Chunk).where(Chunk.id.in_(chunk_ids))
        )
        chunks = r.scalars().all()
        # Load doc for source name
        doc_ids = list({c.doc_id for c in chunks})
        r2 = await session.execute(select(Document).where(Document.id.in_(doc_ids)))
        docs = {d.id: d for d in r2.scalars().all()}
    out = []
    for c in chunks:
        doc = docs.get(c.doc_id)
        meta = dict(c.metadata_ or {})
        meta["source"] = doc.filename if doc else None
        meta["page_num"] = c.page_num
        meta["time_range"] = c.time_range
        meta["doc_type"] = c.doc_type
        meta["created_at"] = c.created_at
        out.append({
            "id": c.id,
            "doc_id": c.doc_id,
            "text": c.text,
            "metadata": meta,
            "metadata_": meta,
            "parent_id": c.parent_id,
            "created_at": c.created_at,
        })
    # Resolve parent text for parent_id
    parent_ids = list({o["parent_id"] for o in out if o.get("parent_id")})
    if parent_ids:
        async with get_session() as session:
            r = await session.execute(select(Chunk).where(Chunk.id.in_(parent_ids)))
            parents = {p.id: p.text for p in r.scalars().all()}
        for o in out:
            if o.get("parent_id"):
                o["parent_text"] = parents.get(o["parent_id"], "")
    return out


async def retrieve(
    query: str,
    query_variants: Optional[list[str]] = None,
    selected_sources: Optional[list[str]] = None,
    doc_types: Optional[list[str]] = None,
    time_range_minutes_ago: Optional[float] = None,
    use_rerank: Optional[bool] = None,
) -> RetrievalResult:
    """Run query understanding and hybrid retrieval with Postgres chunk lookup."""
    intent = classify_intent(query)
    constraints = extract_constraints(query, intent, time_range_minutes_ago)
    variants = query_variants or expand_query_heuristic(query)
    if not variants:
        variants = [query]
    filter_doc_ids = selected_sources or constraints.selected_sources
    filter_doc_types = doc_types or constraints.doc_types
    time_minutes = time_range_minutes_ago
    if constraints.time_range:
        time_minutes = constraints.time_range[0]  # minutes ago
    result = await hybrid_retrieve(
        query=query,
        query_variants=variants,
        filter_doc_ids=filter_doc_ids or None,
        filter_doc_types=filter_doc_types or None,
        time_range_minutes_ago=time_minutes,
        chunk_lookup=chunk_lookup,
        use_rerank=use_rerank,
    )
    return result
