"""Context builder: parent expansion, evidence compression, citation mapping."""
from typing import Optional

from rag.models import RetrievedChunk, Citation
from adapters.llm_client import LLMClient
from config import get_settings

_settings = get_settings()


def build_context(
    chunks: list[RetrievedChunk],
    max_chars: int = 8000,
    include_parent: bool = True,
    parent_max_chars: int = 1500,
    compress_evidence: bool = False,
    llm_client: Optional[LLMClient] = None,
) -> tuple[str, list[Citation]]:
    """
    Build evidence string and citation list.
    - If child has parent_id, include parent once (truncated).
    - Optionally compress each chunk to relevant sentences (LLM or heuristic).
    - Dedupe evidence sentences.
    """
    seen_parents: set[str] = set()
    evidence_parts: list[str] = []
    citations: list[Citation] = []
    total = 0
    for c in chunks:
        text = c.text
        if compress_evidence:
            text = _compress_chunk_heuristic(text)  # or LLM-based
        if include_parent and c.parent_id and c.parent_text and c.parent_id not in seen_parents:
            parent_snippet = c.parent_text[:parent_max_chars]
            if len(c.parent_text) > parent_max_chars:
                parent_snippet += "..."
            evidence_parts.append(f"[Parent context]\n{parent_snippet}\n[Child]\n{text}")
            seen_parents.add(c.parent_id)
        else:
            evidence_parts.append(text)
        citations.append(
            Citation(
                doc_id=c.doc_id,
                chunk_id=c.chunk_id,
                source=c.metadata.get("source"),
                page=c.metadata.get("page_num"),
                time_range=c.time_range if hasattr(c, "time_range") else c.metadata.get("time_range"),
                score=c.final_score or c.rerank_score,
                excerpt=text[:200] + "..." if len(text) > 200 else text,
            )
        )
        total += len(evidence_parts[-1])
        if total >= max_chars:
            break
    evidence = "\n\n---\n\n".join(evidence_parts)
    return evidence[:max_chars], citations


def _compress_chunk_heuristic(text: str, max_sentences: int = 5) -> str:
    """Heuristic: take first and last sentences up to max_sentences."""
    import re
    s = text.replace("\n", " ")
    sentences = re.split(r'(?<=[.!?])\s+', s)
    sentences = [x.strip() for x in sentences if x.strip()]
    if len(sentences) <= max_sentences:
        return text
    take = max_sentences // 2
    return " ".join(sentences[:take] + sentences[-take:])


def package_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """Build citation list from retrieved chunks."""
    return [
        Citation(
            doc_id=c.doc_id,
            chunk_id=c.chunk_id,
            source=c.metadata.get("source"),
            page=c.metadata.get("page_num"),
            time_range=getattr(c, "time_range", None) or c.metadata.get("time_range"),
            score=c.final_score or c.rerank_score,
            excerpt=(c.text[:200] + "..." if len(c.text) > 200 else c.text),
        )
        for c in chunks
    ]
