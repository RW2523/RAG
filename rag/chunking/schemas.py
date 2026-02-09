"""Chunk schemas and chunking config for adaptive chunking."""
from dataclasses import dataclass
from typing import Any, Optional

from pydantic import BaseModel


@dataclass
class ChunkingConfig:
    parent_size_min: int = 2000
    parent_size_max: int = 4000
    child_size_min: int = 400
    child_size_max: int = 800
    child_overlap_sentences: int = 2
    transcript_window_sec: float = 60.0
    transcript_window_max_sec: float = 120.0


class ChunkWithMeta(BaseModel):
    """A single chunk with metadata for storage/embedding."""
    chunk_id: str
    doc_id: str
    text: str
    is_parent: bool = False
    parent_id: Optional[str] = None
    metadata: dict[str, Any]
    page_num: Optional[int] = None
    time_range: Optional[tuple[float, float]] = None
    row_range: Optional[tuple[int, int]] = None
    doc_type: str = "unknown"
