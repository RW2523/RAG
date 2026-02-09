"""Transcript/stream chunking: by time windows (e.g. 30s–2m), time_range in metadata."""
from typing import Callable

from rag.models import DocumentUnit
from rag.chunking.schemas import ChunkWithMeta, ChunkingConfig


def _parse_timestamps(unit: DocumentUnit) -> list[tuple[str, float, float]]:
    """Return (text_segment, start_sec, end_sec). If no timestamps, return one segment 0,0."""
    if unit.timestamps and len(unit.timestamps) > 0:
        # Assume text is split by segments matching timestamps
        parts = unit.text.split("\n\n")
        out: list[tuple[str, float, float]] = []
        for i, (start, end) in enumerate(unit.timestamps):
            text = parts[i] if i < len(parts) else unit.text
            out.append((text, start, end))
        return out
    return [(unit.text.strip(), 0.0, 0.0)]


def chunk_transcript(
    doc_id: str,
    units: list[DocumentUnit],
    make_id: Callable[[], str],
    config: ChunkingConfig,
) -> list[ChunkWithMeta]:
    """Chunk by time windows (configurable 30s–2m)."""
    window_sec = config.transcript_window_sec
    max_window = config.transcript_window_max_sec
    chunks: list[ChunkWithMeta] = []
    for unit in units:
        segments = _parse_timestamps(unit)
        current_text: list[str] = []
        current_start: float | None = None
        current_end: float = 0.0
        for text, start, end in segments:
            if current_start is None:
                current_start = start
            current_text.append(text)
            current_end = end
            total_sec = current_end - current_start if current_start is not None else 0
            if total_sec >= window_sec or (total_sec > 0 and total_sec >= max_window):
                chunk_text = "\n\n".join(current_text)
                if chunk_text.strip():
                    chunk_id = make_id()
                    chunks.append(
                        ChunkWithMeta(
                            chunk_id=chunk_id,
                            doc_id=doc_id,
                            text=chunk_text,
                            is_parent=False,
                            metadata=unit.metadata,
                            time_range=(current_start or 0, current_end),
                            doc_type="transcript",
                        )
                    )
                current_text = []
                current_start = None
        if current_text:
            chunk_text = "\n\n".join(current_text)
            if chunk_text.strip():
                chunk_id = make_id()
                chunks.append(
                    ChunkWithMeta(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=chunk_text,
                        is_parent=False,
                        metadata=unit.metadata,
                        time_range=(current_start or 0, current_end),
                        doc_type="transcript",
                    )
                )
    return chunks
