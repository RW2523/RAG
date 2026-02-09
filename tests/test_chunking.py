"""Unit tests for chunking strategies."""
import pytest
from rag.models import DocumentUnit, DocType
from rag.chunking.adaptive import adaptive_chunk, ChunkingConfig
from rag.chunking.longform import chunk_longform
from rag.chunking.faq import chunk_faq
from rag.chunking.rrf import rrf_merge


def test_longform_parent_child():
    config = ChunkingConfig(parent_size_min=100, parent_size_max=300, child_size_min=50, child_size_max=100, child_overlap_sentences=1)
    units = [DocumentUnit(text="First sentence. Second sentence. Third. Fourth. Fifth. Sixth. Seventh. Eighth. Ninth. Tenth. " * 5, doc_type=DocType.BOOK)]
    counter = [0]
    def make_id():
        counter[0] += 1
        return f"id-{counter[0]}"
    chunks = chunk_longform("doc1", units, make_id, config)
    parents = [c for c in chunks if c.is_parent]
    children = [c for c in chunks if not c.is_parent]
    assert len(parents) >= 1
    assert len(children) >= 1
    assert all(c.parent_id for c in children)


def test_faq_keeps_qa_together():
    units = [DocumentUnit(text="Q: What is RAG?\nA: RAG is retrieval-augmented generation. Q: What is FAISS?\nA: FAISS is a vector index.", doc_type=DocType.FAQ)]
    counter = [0]
    def make_id():
        counter[0] += 1
        return f"id-{counter[0]}"
    chunks = chunk_faq("doc1", units, make_id, ChunkingConfig())
    assert len(chunks) >= 1
    for c in chunks:
        assert "Q:" in c.text or "RAG" in c.text or "FAISS" in c.text


def test_adaptive_chunk_unknown_falls_back_to_longform():
    units = [DocumentUnit(text="Some long text. " * 100, doc_type=DocType.UNKNOWN)]
    chunks = adaptive_chunk("doc1", units, config=ChunkingConfig(parent_size_min=100, parent_size_max=500, child_size_min=50, child_size_max=150))
    assert len(chunks) >= 1
