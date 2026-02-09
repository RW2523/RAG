"""OCR: PaddleOCR preferred, Tesseract fallback."""
from typing import Optional

try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    PaddleOCR = None
    PADDLE_AVAILABLE = False

try:
    import pytesseract
    from PIL import Image
    import io
    TESSERACT_AVAILABLE = True
except ImportError:
    pytesseract = None
    Image = None
    io = None
    TESSERACT_AVAILABLE = False

_paddle_ocr: Optional["PaddleOCR"] = None


def _get_paddle():
    global _paddle_ocr
    if _paddle_ocr is None and PADDLE_AVAILABLE:
        _paddle_ocr = PaddleOCR(use_angle_cls=True, show_log=False, use_gpu=False)
    return _paddle_ocr


def run_ocr_bytes(image_bytes: bytes) -> str:
    """Run OCR on image bytes; return extracted text."""
    if PADDLE_AVAILABLE:
        try:
            import numpy as np
            ocr = _get_paddle()
            if ocr is None:
                raise RuntimeError("PaddleOCR not loaded")
            img = Image.open(io.BytesIO(image_bytes))
            img_arr = np.array(img)
            result = ocr.ocr(img_arr, cls=True)
            if not result or not result[0]:
                return ""
            lines = [line[1][0] for line in result[0]]
            return "\n".join(lines)
        except Exception:
            pass
    if TESSERACT_AVAILABLE and Image is not None and io is not None:
        try:
            img = Image.open(io.BytesIO(image_bytes))
            return pytesseract.image_to_string(img)
        except Exception:
            pass
    return ""
