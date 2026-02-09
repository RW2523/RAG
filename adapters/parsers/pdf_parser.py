"""PDF: PyMuPDF primary, pypdf fallback; optional OCR for scanned."""
from typing import Optional

from rag.models import DocumentUnit, DocType, TableBlock
from adapters.parsers.base import doc_unit

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    fitz = None
    PYMUPDF_AVAILABLE = False

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PdfReader = None
    PYPDF_AVAILABLE = False


def _pdf_pymupdf(data: bytes) -> list[DocumentUnit]:
    units = []
    doc = fitz.open(stream=data, filetype="pdf")
    for i in range(len(doc)):
        page = doc[i]
        text = page.get_text()
        units.append(doc_unit(text, metadata={"source": "pymupdf"}, page_num=i + 1, doc_type=DocType.UNKNOWN))
    doc.close()
    return units


def _pdf_pypdf(data: bytes) -> list[DocumentUnit]:
    units = []
    from io import BytesIO
    reader = PdfReader(BytesIO(data))
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        units.append(doc_unit(text, metadata={"source": "pypdf"}, page_num=i + 1, doc_type=DocType.UNKNOWN))
    return units


def parse_pdf(data: bytes, use_ocr: bool = False) -> list[DocumentUnit]:
    """Extract text from PDF; use_ocr=True for scanned (PaddleOCR/Tesseract)."""
    if PYMUPDF_AVAILABLE:
        try:
            units = _pdf_pymupdf(data)
        except Exception:
            units = []
    else:
        units = []
    if not units and PYPDF_AVAILABLE:
        try:
            units = _pdf_pypdf(data)
        except Exception:
            units = []
    if use_ocr or (units and all(not u.text.strip() for u in units)):
        return _pdf_ocr(data)
    return units


def _pdf_ocr(data: bytes) -> list[DocumentUnit]:
    """OCR PDF pages (PaddleOCR preferred, Tesseract fallback)."""
    try:
        from adapters.ocr import run_ocr_bytes
        # Run OCR on first page image for demo; full impl would render each page to image
        import fitz
        doc = fitz.open(stream=data, filetype="pdf")
        units = []
        for i in range(len(doc)):
            page = doc[i]
            pix = page.get_pixmap(dpi=150)
            img_bytes = pix.tobytes("png")
            text = run_ocr_bytes(img_bytes)
            units.append(doc_unit(text, metadata={"source": "ocr"}, page_num=i + 1, doc_type=DocType.UNKNOWN))
        doc.close()
        return units
    except Exception:
        pass
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
        images = convert_from_bytes(data)
        units = []
        for i, img in enumerate(images):
            text = pytesseract.image_to_string(img)
            units.append(doc_unit(text, metadata={"source": "tesseract"}, page_num=i + 1, doc_type=DocType.UNKNOWN))
        return units
    except Exception:
        return []
