"""DOCX parsing with python-docx."""
from rag.models import DocumentUnit, DocType
from adapters.parsers.base import doc_unit

try:
    from docx import Document
    from io import BytesIO
    DOCX_AVAILABLE = True
except ImportError:
    Document = None
    DOCX_AVAILABLE = False


def parse_docx(data: bytes) -> list[DocumentUnit]:
    if not DOCX_AVAILABLE:
        return [doc_unit("", doc_type=DocType.UNKNOWN)]
    doc = Document(BytesIO(data))
    parts = []
    for p in doc.paragraphs:
        parts.append(p.text)
    text = "\n\n".join(parts)
    if doc.tables:
        from rag.models import TableBlock
        tables = []
        for t in doc.tables:
            headers = [c.text for c in t.rows[0].cells] if t.rows else []
            rows = [[c.text for c in row.cells] for row in t.rows[1:]] if len(t.rows) > 1 else []
            tables.append(TableBlock(headers=headers, rows=rows))
        return [doc_unit(text, tables=tables, doc_type=DocType.UNKNOWN)]
    return [doc_unit(text, doc_type=DocType.UNKNOWN)]
