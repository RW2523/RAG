"""Code chunking: by functions/classes when possible; fallback to line-window."""
import re
from typing import Callable

from rag.models import DocumentUnit
from rag.chunking.schemas import ChunkWithMeta, ChunkingConfig

CODE_CHUNK_LINES = 40
CODE_OVERLAP_LINES = 5

# Match function/class definitions (Python, JS, etc.)
FUNC_CLASS_RE = re.compile(
    r"^(\s*(?:def|class|async def|function|func|pub fn|impl)\s+\w+.*)$",
    re.MULTILINE,
)


def _split_by_functions(text: str) -> list[str]:
    """Split code into blocks by function/class boundaries."""
    parts: list[str] = []
    last = 0
    for m in FUNC_CLASS_RE.finditer(text):
        if m.start() > last and text[last:m.start()].strip():
            parts.append(text[last:m.start()].strip())
        # Include from this match to next match or end
        start = m.start()
        last = m.end()
    if last < len(text) and text[last:].strip():
        parts.append(text[last:].strip())
    # If no matches, treat whole as one or split by lines
    if not parts and text.strip():
        parts = [text.strip()]
    return parts


def chunk_code(
    doc_id: str,
    units: list[DocumentUnit],
    make_id: Callable[[], str],
    config: ChunkingConfig,
) -> list[ChunkWithMeta]:
    """Chunk by function/class; fallback to line-window."""
    chunks: list[ChunkWithMeta] = []
    for unit in units:
        blocks = _split_by_functions(unit.text)
        for block in blocks:
            if len(block) <= config.child_size_max * 2:
                chunk_id = make_id()
                chunks.append(
                    ChunkWithMeta(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=block,
                        is_parent=False,
                        metadata=unit.metadata,
                        doc_type="code",
                    )
                )
            else:
                lines = block.split("\n")
                for i in range(0, len(lines), CODE_CHUNK_LINES - CODE_OVERLAP_LINES):
                    window = lines[i : i + CODE_CHUNK_LINES]
                    chunk_text = "\n".join(window)
                    if chunk_text.strip():
                        chunk_id = make_id()
                        chunks.append(
                            ChunkWithMeta(
                                chunk_id=chunk_id,
                                doc_id=doc_id,
                                text=chunk_text,
                                is_parent=False,
                                metadata=unit.metadata,
                                doc_type="code",
                            )
                        )
    return chunks
