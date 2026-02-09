"""Long-form chunking: parent 2k-4k chars, child 400-800 with sentence-boundary and overlap."""
import re
from typing import Callable

from rag.models import DocumentUnit
from rag.chunking.schemas import ChunkWithMeta, ChunkingConfig


def _sentences(s: str) -> list[str]:
    """Split into sentences (simple)."""
    s = s.replace("\n", " ")
    parts = re.split(r'(?<=[.!?])\s+', s)
    return [p.strip() for p in parts if p.strip()]


def _build_parent_chunks(
    text: str,
    doc_id: str,
    make_id: Callable[[], str],
    size_min: int,
    size_max: int,
) -> list[tuple[str, str]]:
    """Return list of (parent_chunk_id, parent_text)."""
    sentences = _sentences(text)
    if not sentences:
        return []
    parents: list[tuple[str, str]] = []
    current: list[str] = []
    current_len = 0
    for sent in sentences:
        if current_len + len(sent) + 1 > size_max and current:
            parent_text = " ".join(current)
            if len(parent_text) >= size_min or not sentences:
                parent_id = make_id()
                parents.append((parent_id, parent_text))
            current = [sent]
            current_len = len(sent) + 1
        else:
            current.append(sent)
            current_len += len(sent) + 1
    if current:
        parent_text = " ".join(current)
        parent_id = make_id()
        parents.append((parent_id, parent_text))
    return parents


def _build_child_chunks(
    parent_text: str,
    parent_id: str,
    doc_id: str,
    make_id: Callable[[], str],
    size_min: int,
    size_max: int,
    overlap_sentences: int,
) -> list[ChunkWithMeta]:
    """Child chunks 400-800 chars with 1-2 sentence overlap."""
    sentences = _sentences(parent_text)
    if not sentences:
        return []
    children: list[ChunkWithMeta] = []
    start = 0
    while start < len(sentences):
        end = start
        length = 0
        while end < len(sentences) and length + len(sentences[end]) + 1 <= size_max:
            length += len(sentences[end]) + 1
            end += 1
        if length < size_min and end < len(sentences):
            # extend to at least size_min
            while end < len(sentences) and length < size_min:
                length += len(sentences[end]) + 1
                end += 1
        chunk_text = " ".join(sentences[start:end])
        if chunk_text.strip():
            chunk_id = make_id()
            children.append(
                ChunkWithMeta(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    text=chunk_text,
                    is_parent=False,
                    parent_id=parent_id,
                    metadata={},
                    doc_type="book",
                )
            )
        # Overlap: move start back by overlap_sentences
        start = end - overlap_sentences if end - overlap_sentences > start else end
        if start >= len(sentences):
            break
    return children


def chunk_longform(
    doc_id: str,
    units: list[DocumentUnit],
    make_id: Callable[[], str],
    config: ChunkingConfig,
) -> list[ChunkWithMeta]:
    """Parent chunks 2k-4k; child chunks 400-800 with sentence overlap. Store parents, embed only children."""
    all_text = "\n\n".join(u.text for u in units)
    meta = units[0].metadata if units else {}
    page_num = units[0].page_num if units else None
    doc_type = (units[0].doc_type.value if units and units[0].doc_type else "book") or "book"

    parents = _build_parent_chunks(
        all_text, doc_id, make_id,
        config.parent_size_min, config.parent_size_max,
    )
    result: list[ChunkWithMeta] = []
    for parent_id, parent_text in parents:
        result.append(
            ChunkWithMeta(
                chunk_id=parent_id,
                doc_id=doc_id,
                text=parent_text,
                is_parent=True,
                parent_id=None,
                metadata=meta,
                page_num=page_num,
                doc_type=doc_type,
            )
        )
        children = _build_child_chunks(
            parent_text, parent_id, doc_id, make_id,
            config.child_size_min, config.child_size_max,
            config.child_overlap_sentences,
        )
        for c in children:
            c.metadata = meta
            c.page_num = page_num
            c.doc_type = doc_type
        result.extend(children)
    return result
