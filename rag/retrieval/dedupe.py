"""Dedupe: near-duplicate chunks via sentence-level Jaccard similarity."""
from rag.models import RetrievedChunk


def _sentences(text: str) -> set[str]:
    import re
    s = text.replace("\n", " ")
    parts = re.split(r'(?<=[.!?])\s+', s)
    return set(p.strip().lower() for p in parts if p.strip())


def jaccard_similarity(a: str, b: str) -> float:
    sa, sb = _sentences(a), _sentences(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def dedupe_chunks(chunks: list[RetrievedChunk], threshold: float = 0.6) -> list[RetrievedChunk]:
    """Remove near-duplicates; keep higher-scoring chunk."""
    if not chunks:
        return []
    out: list[RetrievedChunk] = []
    for c in chunks:
        keep = True
        for o in out:
            if jaccard_similarity(c.text, o.text) >= threshold:
                keep = False
                break
        if keep:
            out.append(c)
    return out
