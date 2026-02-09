"""Parsing router: dispatch by filename/mime to correct parser."""
import mimetypes
from pathlib import Path
from typing import Optional

from rag.models import DocumentUnit
from adapters.parsers.pdf_parser import parse_pdf
from adapters.parsers.docx_parser import parse_docx
from adapters.parsers.pptx_parser import parse_pptx
from adapters.parsers.html_parser import parse_html
from adapters.parsers.text_parser import parse_txt, parse_md
from adapters.parsers.table_parser import parse_csv, parse_xlsx
from adapters.parsers.image_parser import parse_image
from adapters.parsers.audio_parser import parse_audio


def _mime_from_filename(filename: Optional[str]) -> Optional[str]:
    if not filename:
        return None
    return mimetypes.guess_type(filename)[0]


def parse_bytes(
    data: bytes,
    filename: Optional[str] = None,
    mime_type: Optional[str] = None,
    use_pdf_ocr: bool = False,
) -> list[DocumentUnit]:
    """Parse bytes into list of DocumentUnit. Uses filename/mime to choose parser."""
    mime = mime_type or _mime_from_filename(filename)
    ext = Path(filename).suffix.lower() if filename else ""

    if mime and "pdf" in mime or ext == ".pdf":
        return parse_pdf(data, use_ocr=use_pdf_ocr)
    if mime and "wordprocessingml" in mime or ext in (".docx", ".doc"):
        return parse_docx(data)
    if mime and "presentationml" in mime or ext in (".pptx", ".ppt"):
        return parse_pptx(data)
    if mime and "html" in mime or ext in (".html", ".htm"):
        return parse_html(data)
    if ext == ".csv":
        return parse_csv(data)
    if ext in (".xlsx", ".xls"):
        return parse_xlsx(data)
    if ext in (".txt", ".text"):
        return parse_txt(data)
    if ext == ".md":
        return parse_md(data)
    if mime and "image" in mime or ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp"):
        return parse_image(data)
    if mime and ("audio" in mime or "video" in mime) or ext in (".wav", ".mp3", ".mp4", ".webm", ".m4a"):
        return parse_audio(data)

    # Fallback by content
    if data[:4] == b"%PDF":
        return parse_pdf(data, use_ocr=use_pdf_ocr)
    try:
        data.decode("utf-8")
        return parse_txt(data)
    except Exception:
        pass
    return parse_txt(data)


def parse_file(file_path: str, use_pdf_ocr: bool = False) -> list[DocumentUnit]:
    """Parse file from path."""
    with open(file_path, "rb") as f:
        data = f.read()
    return parse_bytes(data, filename=file_path, use_pdf_ocr=use_pdf_ocr)
