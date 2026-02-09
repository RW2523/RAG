"""Table chunking: by row groups, repeat header, include row_range in metadata."""
from typing import Callable

from rag.models import DocumentUnit, TableBlock
from rag.chunking.schemas import ChunkWithMeta, ChunkingConfig

ROWS_PER_CHUNK = 15  # configurable row group size


def _table_to_text(table: TableBlock, row_start: int, row_end: int) -> str:
    header = " | ".join(table.headers)
    lines = [header, "---"]
    for row in table.rows[row_start:row_end]:
        lines.append(" | ".join(str(c) for c in row))
    return "\n".join(lines)


def chunk_table(
    doc_id: str,
    units: list[DocumentUnit],
    make_id: Callable[[], str],
    config: ChunkingConfig,
) -> list[ChunkWithMeta]:
    """Chunk by row groups; repeat header; add row_range to metadata."""
    chunks: list[ChunkWithMeta] = []
    for unit in units:
        if not unit.tables:
            if unit.text.strip():
                chunk_id = make_id()
                chunks.append(
                    ChunkWithMeta(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=unit.text.strip(),
                        is_parent=False,
                        metadata=unit.metadata,
                        page_num=unit.page_num,
                        doc_type="table",
                    )
                )
            continue
        for table in unit.tables:
            n_rows = len(table.rows)
            for start in range(0, n_rows, ROWS_PER_CHUNK):
                end = min(start + ROWS_PER_CHUNK, n_rows)
                text = _table_to_text(table, start, end)
                chunk_id = make_id()
                chunks.append(
                    ChunkWithMeta(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=text,
                        is_parent=False,
                        metadata={**unit.metadata, "table_section": True},
                        page_num=unit.page_num,
                        row_range=(start, end),
                        doc_type="table",
                    )
                )
    return chunks
