"""Audio/video transcription with faster-whisper (timestamps)."""
from rag.models import DocumentUnit, DocType
from adapters.parsers.base import doc_unit

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WhisperModel = None
    WHISPER_AVAILABLE = False

_whisper_model = None


def _get_whisper():
    global _whisper_model
    if _whisper_model is None and WHISPER_AVAILABLE:
        _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model


def parse_audio(data: bytes) -> list[DocumentUnit]:
    """Transcribe audio; return single unit with segments and timestamps."""
    if not WHISPER_AVAILABLE:
        return [doc_unit("", doc_type=DocType.TRANSCRIPT)]
    import tempfile
    import os
    model = _get_whisper()
    if model is None:
        return [doc_unit("", doc_type=DocType.TRANSCRIPT)]
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            segments, _ = model.transcribe(path)
            texts = []
            timestamps = []
            for s in segments:
                texts.append(s.text)
                timestamps.append((s.start, s.end))
            text = "\n\n".join(texts)
            return [doc_unit(text, timestamps=timestamps, doc_type=DocType.TRANSCRIPT)]
        finally:
            os.unlink(path)
    except Exception:
        return [doc_unit("", doc_type=DocType.TRANSCRIPT)]
