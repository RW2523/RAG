"""Image OCR (PNG/JPG)."""
from rag.models import DocumentUnit, DocType
from adapters.parsers.base import doc_unit

try:
    from adapters.ocr import run_ocr_bytes
    OCR_AVAILABLE = True
except Exception:
    run_ocr_bytes = None
    OCR_AVAILABLE = False


def parse_image(data: bytes) -> list[DocumentUnit]:
    if not OCR_AVAILABLE or run_ocr_bytes is None:
        return [doc_unit("", doc_type=DocType.UNKNOWN)]
    try:
        text = run_ocr_bytes(data)
        return [doc_unit(text, doc_type=DocType.UNKNOWN)]
    except Exception:
        return [doc_unit("", doc_type=DocType.UNKNOWN)]
