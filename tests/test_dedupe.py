"""Unit tests for dedupe (Jaccard)."""
from rag.models import RetrievedChunk
from rag.retrieval.dedupe import dedupe_chunks, jaccard_similarity


def test_jaccard_similarity():
    assert jaccard_similarity("A. B. C.", "A. B. C.") == 1.0
    assert jaccard_similarity("A. B.", "C. D.") == 0.0
    assert 0 < jaccard_similarity("A. B. C.", "A. B. D.") < 1.0


def test_dedupe_chunks():
    c1 = RetrievedChunk(chunk_id="1", doc_id="d1", text="Sentence one. Sentence two. Sentence three.")
    c2 = RetrievedChunk(chunk_id="2", doc_id="d1", text="Sentence one. Sentence two. Sentence three.")
    c3 = RetrievedChunk(chunk_id="3", doc_id="d1", text="Different content here.")
    deduped = dedupe_chunks([c1, c2, c3], threshold=0.6)
    assert len(deduped) == 2  # c1/c2 merged, c3 kept
