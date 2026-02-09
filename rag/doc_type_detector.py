"""Detect document type for adaptive chunking (FAQ, POLICY, BOOK, CODE, TABLE, etc.)."""
import re
from typing import Optional

from rag.models import DocType


# Patterns for doc type detection
FAQ_PATTERNS = [
    r"\b(?:Q\.?|Question)\s*[:\s]",
    r"\b(?:A\.?|Answer)\s*[:\s]",
    r"^[\s]*\d+\.\s*(?:Q|A)\b",
    r"^(?:Q:|A:)\s*",
    r"\?\s*$",  # line ends with ?
]
FAQ_QUESTION_ANSWER_PAIR = re.compile(
    r"(?:(?:Q\.?|Question)\s*[:\s]*)(.+?)(?=(?:A\.?|Answer)\s*[:\s]*|$)",
    re.DOTALL | re.IGNORECASE,
)

CODE_EXTENSIONS = {".py", ".js", ".ts", ".java", ".go", ".rs", ".cpp", ".c", ".h", ".rb", ".php"}
CODE_PATTERNS = [
    r"^\s*(?:def|class|function|func|pub fn|impl)\s+\w+",
    r"^\s*(?:import|from)\s+\w+",
    r"^\s*#include\s*[<\"].*[\">]",
    r"^\s*\{\s*$",
]

TABLE_INDICATORS = ["\t", "|", "csv", "spreadsheet", "row", "column"]
TRANSCRIPT_INDICATORS = ["speaker", "timestamp", "[00:", "(", ")", "-->", "WEBVTT"]
SENSITIVE_INDICATORS = ["ssn", "social security", "password", "credit card", "confidential", "PII"]


def detect_doc_type(
    text: str,
    filename: Optional[str] = None,
    mime_type: Optional[str] = None,
) -> DocType:
    """Classify document type from text and optional filename/mime."""
    text_lower = text.lower().strip()
    if not text_lower:
        return DocType.UNKNOWN

    # FAQ: Q/A pairs
    faq_score = sum(1 for p in FAQ_PATTERNS if re.search(p, text, re.IGNORECASE | re.MULTILINE))
    if faq_score >= 2 or len(FAQ_QUESTION_ANSWER_PAIR.findall(text)) >= 2:
        return DocType.FAQ

    # Code
    if filename and any(filename.lower().endswith(ext) for ext in CODE_EXTENSIONS):
        return DocType.CODE
    code_lines = sum(1 for p in CODE_PATTERNS for _ in re.finditer(p, text, re.MULTILINE))
    if code_lines >= 3:
        return DocType.CODE

    # Table (CSV/Excel content)
    if filename and any(x in filename.lower() for x in [".csv", ".xlsx", ".xls"]):
        return DocType.TABLE
    if any(x in text_lower[:2000] for x in TABLE_INDICATORS) and "\n" in text and text.count("\t") + text.count("|") > 5:
        return DocType.TABLE

    # Transcript / stream
    if any(x in text_lower[:1500] for x in TRANSCRIPT_INDICATORS):
        return DocType.TRANSCRIPT
    if mime_type and "audio" in (mime_type or "") or "video" in (mime_type or ""):
        return DocType.TRANSCRIPT

    # Sensitive
    if any(x in text_lower for x in SENSITIVE_INDICATORS):
        return DocType.SENSITIVE

    # Policy (short, structured)
    if len(text) < 15000 and (
        "policy" in text_lower[:500] or "terms" in text_lower[:500] or "agreement" in text_lower[:500]
    ):
        return DocType.POLICY

    # Long-form book
    if len(text) > 30000:
        return DocType.BOOK

    return DocType.UNKNOWN
