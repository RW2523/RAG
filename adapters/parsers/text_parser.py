"""Plain text and Markdown."""
from rag.models import DocumentUnit, DocType
from adapters.parsers.base import doc_unit


def parse_txt(data: bytes) -> list[DocumentUnit]:
    text = data.decode("utf-8", errors="replace")
    return [doc_unit(text, doc_type=DocType.UNKNOWN)]


def parse_md(data: bytes) -> list[DocumentUnit]:
    return parse_txt(data)
