"""Adaptive chunking: FAQ, BOOK/POLICY, TABLE, TRANSCRIPT, SENSITIVE, CODE."""
import uuid
from typing import Optional

from rag.models import DocType, DocumentUnit
from rag.doc_type_detector import detect_doc_type
from rag.chunking.schemas import ChunkWithMeta, ChunkingConfig
from rag.chunking.faq import chunk_faq
from rag.chunking.longform import chunk_longform
from rag.chunking.table import chunk_table
from rag.chunking.transcript import chunk_transcript
from rag.chunking.sensitive import chunk_sensitive
from rag.chunking.code import chunk_code


def _make_chunk_id() -> str:
    return str(uuid.uuid4())


def adaptive_chunk(
    doc_id: str,
    units: list[DocumentUnit],
    filename: Optional[str] = None,
    config: Optional[ChunkingConfig] = None,
) -> list[ChunkWithMeta]:
    """Route to the appropriate chunking strategy by doc type; return all chunks (parent + child)."""
    config = config or ChunkingConfig()
    full_text = "\n\n".join(u.text for u in units)
    doc_type = units[0].doc_type if units else DocType.UNKNOWN
    if doc_type == DocType.UNKNOWN and full_text.strip():
        doc_type = detect_doc_type(full_text, filename=filename)

    # Override per-unit doc_type from detector if still unknown
    for u in units:
        if u.doc_type == DocType.UNKNOWN:
            u.doc_type = doc_type

    if doc_type == DocType.FAQ:
        return chunk_faq(doc_id, units, _make_chunk_id, config)
    if doc_type in (DocType.BOOK, DocType.POLICY, DocType.UNKNOWN):
        return chunk_longform(doc_id, units, _make_chunk_id, config)
    if doc_type == DocType.TABLE:
        return chunk_table(doc_id, units, _make_chunk_id, config)
    if doc_type == DocType.TRANSCRIPT:
        return chunk_transcript(doc_id, units, _make_chunk_id, config)
    if doc_type == DocType.SENSITIVE:
        return chunk_sensitive(doc_id, units, _make_chunk_id, config)
    if doc_type == DocType.CODE:
        return chunk_code(doc_id, units, _make_chunk_id, config)

    return chunk_longform(doc_id, units, _make_chunk_id, config)
