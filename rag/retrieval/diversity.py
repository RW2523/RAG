"""Diversity: avoid too many chunks from same doc/section; prefer authoritative."""
from rag.models import RetrievedChunk


def apply_diversity(
    chunks: list[RetrievedChunk],
    max_per_doc: int = 10,
    prefer_authoritative: bool = True,
) -> list[RetrievedChunk]:
    """Limit chunks per doc; optionally demote transcript vs policy/doc."""
    doc_counts: dict[str, int] = {}
    authoritative_types = {"policy", "book", "faq"}
    out: list[RetrievedChunk] = []
    for c in chunks:
        if doc_counts.get(c.doc_id, 0) >= max_per_doc:
            continue
        out.append(c)
        doc_counts[c.doc_id] = doc_counts.get(c.doc_id, 0) + 1
    if prefer_authoritative:
        # Sort: authoritative first, then by score
        def key(ch: RetrievedChunk):
            dt = (ch.metadata.get("doc_type") or "").lower()
            is_auth = 1 if dt in authoritative_types else 0
            return (-is_auth, -(ch.final_score or ch.rerank_score or ch.rrf_score or 0))
        out = sorted(out, key=key)
    return out
