"""Unit tests for citation packaging."""
from rag.models import RetrievedChunk, Citation
from rag.context_builder import package_citations, build_context


def test_package_citations():
    chunks = [
        RetrievedChunk(chunk_id="c1", doc_id="d1", text="Evidence one.", metadata={"source": "doc.pdf", "page_num": 1}),
        RetrievedChunk(chunk_id="c2", doc_id="d1", text="Evidence two.", metadata={"source": "doc.pdf"}),
    ]
    citations = package_citations(chunks)
    assert len(citations) == 2
    assert citations[0].doc_id == "d1"
    assert citations[0].chunk_id == "c1"
    assert citations[0].page == 1


def test_build_context_includes_parent():
    parent = RetrievedChunk(chunk_id="p1", doc_id="d1", text="Parent context.", parent_id=None)
    child = RetrievedChunk(chunk_id="c1", doc_id="d1", text="Child.", parent_id="p1", parent_text="Parent context.")
    evidence, citations = build_context([child], include_parent=True, max_chars=2000)
    assert "Parent context" in evidence
    assert "Child" in evidence
    assert len(citations) >= 1
