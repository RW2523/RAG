"""Domain models for RAG: DocumentUnit, chunk types, retrieval results."""
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class DocType(str, Enum):
    FAQ = "faq"
    POLICY = "policy"
    BOOK = "book"
    CODE = "code"
    TABLE = "table"
    SENSITIVE = "sensitive"
    TRANSCRIPT = "transcript"
    USER = "user"
    UNKNOWN = "unknown"


class LayoutBlock(BaseModel):
    """Block in a layout (e.g. paragraph, heading, list)."""
    kind: str = "paragraph"
    text: str
    level: Optional[int] = None  # for headings


class TableBlock(BaseModel):
    """Structured table representation."""
    headers: list[str]
    rows: list[list[str]]
    caption: Optional[str] = None


class DocumentUnit(BaseModel):
    """Normalized document unit from parsing (page/section)."""
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    page_num: Optional[int] = None
    tables: Optional[list[TableBlock]] = None
    layout_blocks: Optional[list[LayoutBlock]] = None
    timestamps: Optional[list[tuple[float, float]]] = None  # (start_sec, end_sec) per segment
    doc_type: DocType = DocType.UNKNOWN


class ChunkMetadata(BaseModel):
    """Metadata attached to a chunk."""
    doc_id: str
    chunk_id: str
    source: Optional[str] = None
    page_num: Optional[int] = None
    time_range: Optional[tuple[float, float]] = None
    row_range: Optional[tuple[int, int]] = None
    is_parent: bool = False
    parent_id: Optional[str] = None
    doc_type: str = "unknown"


class RetrievedChunk(BaseModel):
    """A chunk returned from retrieval with scores."""
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    final_score: Optional[float] = None
    parent_id: Optional[str] = None
    parent_text: Optional[str] = None


class Citation(BaseModel):
    """Citation linking answer to source."""
    doc_id: str
    chunk_id: str
    source: Optional[str] = None
    page: Optional[int] = None
    time_range: Optional[tuple[float, float]] = None
    score: Optional[float] = None
    excerpt: Optional[str] = None


class ChatTurn(BaseModel):
    """Single turn in a conversation."""
    role: str  # user | assistant
    content: str


class AnswerOutput(BaseModel):
    """Structured LLM answer with citations."""
    answer: str
    steps: Optional[list[str]] = None
    citations: list[Citation] = Field(default_factory=list)
    follow_ups: Optional[list[str]] = None
