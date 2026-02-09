"""Base parser and DocumentUnit output."""
from typing import Any, Optional

from rag.models import DocumentUnit, DocType, TableBlock, LayoutBlock


def doc_unit(
    text: str,
    metadata: Optional[dict[str, Any]] = None,
    page_num: Optional[int] = None,
    tables: Optional[list[TableBlock]] = None,
    layout_blocks: Optional[list[LayoutBlock]] = None,
    timestamps: Optional[list[tuple[float, float]]] = None,
    doc_type: DocType = DocType.UNKNOWN,
) -> DocumentUnit:
    return DocumentUnit(
        text=text,
        metadata=metadata or {},
        page_num=page_num,
        tables=tables,
        layout_blocks=layout_blocks,
        timestamps=timestamps,
        doc_type=doc_type,
    )
