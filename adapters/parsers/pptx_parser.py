"""PPTX parsing with python-pptx."""
from rag.models import DocumentUnit, DocType
from adapters.parsers.base import doc_unit

try:
    from pptx import Presentation
    from pptx.util import Inches
    from io import BytesIO
    PPTX_AVAILABLE = True
except ImportError:
    Presentation = None
    PPTX_AVAILABLE = False


def parse_pptx(data: bytes) -> list[DocumentUnit]:
    if not PPTX_AVAILABLE:
        return [doc_unit("", doc_type=DocType.UNKNOWN)]
    prs = Presentation(BytesIO(data))
    units = []
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                texts.append(shape.text)
        units.append(doc_unit("\n".join(texts), metadata={"slide": i + 1}, page_num=i + 1, doc_type=DocType.UNKNOWN))
    return units if units else [doc_unit("", doc_type=DocType.UNKNOWN)]
