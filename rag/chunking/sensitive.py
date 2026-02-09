"""Sensitive doc chunking: smaller chunks, minimal overlap, PII redaction placeholder."""
import re
from typing import Callable

from rag.models import DocumentUnit
from rag.chunking.schemas import ChunkWithMeta, ChunkingConfig

# Simple PII redaction (extend as needed)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CC_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")


def _redact(text: str) -> str:
    t = SSN_RE.sub("[SSN_REDACTED]", text)
    t = CC_RE.sub("[CARD_REDACTED]", t)
    return t


SENSITIVE_CHUNK_SIZE = 300
SENSITIVE_OVERLAP = 50


def chunk_sensitive(
    doc_id: str,
    units: list[DocumentUnit],
    make_id: Callable[[], str],
    config: ChunkingConfig,
) -> list[ChunkWithMeta]:
    """Smaller chunks, minimal overlap, redact PII."""
    chunks: list[ChunkWithMeta] = []
    for unit in units:
        text = _redact(unit.text)
        start = 0
        while start < len(text):
            end = min(start + SENSITIVE_CHUNK_SIZE, len(text))
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunk_id = make_id()
                chunks.append(
                    ChunkWithMeta(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=chunk_text,
                        is_parent=False,
                        metadata=unit.metadata,
                        page_num=unit.page_num,
                        doc_type="sensitive",
                    )
                )
            start = end - SENSITIVE_OVERLAP
            if start >= len(text):
                break
    return chunks
