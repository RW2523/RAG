"""HTML extraction: trafilatura preferred, readability-lxml fallback."""
from rag.models import DocumentUnit, DocType
from adapters.parsers.base import doc_unit

try:
    import trafilatura
    TRAFILATURA_AVAILABLE = True
except ImportError:
    trafilatura = None
    TRAFILATURA_AVAILABLE = False

try:
    from readability import Document as ReadabilityDocument
    import lxml.html
    READABILITY_AVAILABLE = True
except ImportError:
    ReadabilityDocument = None
    lxml = None
    READABILITY_AVAILABLE = False


def parse_html(data: bytes) -> list[DocumentUnit]:
    html = data.decode("utf-8", errors="replace")
    text = None
    if TRAFILATURA_AVAILABLE:
        try:
            text = trafilatura.extract(html)
        except Exception:
            pass
    if not text and READABILITY_AVAILABLE and lxml is not None:
        try:
            doc = ReadabilityDocument(html)
            text = doc.summary()
            if text:
                root = lxml.html.fromstring(text)
                text = root.text_content()
        except Exception:
            pass
    if not text:
        text = html[:50000]  # raw fallback
    return [doc_unit(text or "", doc_type=DocType.UNKNOWN)]
