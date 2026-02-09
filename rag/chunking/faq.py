"""FAQ chunking: keep Q+A pairs together, never split question from answer."""
import re
from typing import Callable

from rag.models import DocumentUnit
from rag.chunking.schemas import ChunkWithMeta, ChunkingConfig


# Split into Q/A blocks: "Q: ... A: ..." or "Question: ... Answer: ..."
QA_BLOCK_RE = re.compile(
    r"(?:(?:Q\.?|Question)\s*[:\s]*)(.+?)(?=(?:A\.?|Answer)\s*[:\s]*)((?:A\.?|Answer)\s*[:\s]*.+?)(?=(?:(?:Q\.?|Question)\s*[:\s]*)|$)",
    re.DOTALL | re.IGNORECASE,
)
SIMPLE_QA_RE = re.compile(
    r"(\d+\.\s*)([^\n]+)\n([^\n]+(?:\n(?!\d+\.)[^\n]+)*)",
    re.MULTILINE,
)


def _extract_qa_blocks(text: str) -> list[tuple[str, str]]:
    """Return list of (question, answer) text pairs."""
    pairs: list[tuple[str, str]] = []
    for m in QA_BLOCK_RE.finditer(text):
        q, a = m.group(1).strip(), m.group(2).strip()
        if q and a:
            pairs.append((q, a))
    if not pairs:
        for m in SIMPLE_QA_RE.finditer(text):
            num, q, a = m.group(1), m.group(2).strip(), m.group(3).strip()
            if "?" in q or "?" in a or len(a) > 20:
                pairs.append((f"{num}{q}", a))
    return pairs


def chunk_faq(
    doc_id: str,
    units: list[DocumentUnit],
    make_id: Callable[[], str],
    config: ChunkingConfig,
) -> list[ChunkWithMeta]:
    """One chunk per Q+A pair; no parent/child split for FAQ."""
    chunks: list[ChunkWithMeta] = []
    for unit in units:
        pairs = _extract_qa_blocks(unit.text)
        if not pairs:
            # Fallback: one chunk per unit if no clear Q/A
            text = unit.text.strip()
            if text:
                chunk_id = make_id()
                chunks.append(
                    ChunkWithMeta(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=text,
                        is_parent=False,
                        parent_id=None,
                        metadata=unit.metadata,
                        page_num=unit.page_num,
                        doc_type="faq",
                    )
                )
            continue
        for q, a in pairs:
            block = f"Q: {q}\nA: {a}"
            chunk_id = make_id()
            chunks.append(
                ChunkWithMeta(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    text=block,
                    is_parent=False,
                    parent_id=None,
                    metadata=unit.metadata,
                    page_num=unit.page_num,
                    doc_type="faq",
                )
            )
    return chunks
