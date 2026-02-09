"""Query understanding: intent, expansion, constraints."""
from enum import Enum
from typing import Optional

from pydantic import BaseModel


class Intent(str, Enum):
    FACTUAL = "factual"
    PROCEDURAL = "procedural"
    EXPLORATORY = "exploratory"
    TEMPORAL = "temporal"
    TROUBLESHOOTING = "troubleshooting"


class QueryConstraints(BaseModel):
    selected_sources: list[str] = []
    doc_types: list[str] = []
    time_range: Optional[tuple[float, float]] = None  # (start_ts, end_ts) or (minutes_ago, 0)
    required_keywords: list[str] = []


# Lightweight rules for intent
TEMPORAL_PATTERNS = ["last 5 minutes", "last 24 hours", "recent", "today", "yesterday", "last week"]
PROCEDURAL_PATTERNS = ["how do i", "how to", "step", "procedure", "guide"]
TROUBLESHOOTING_PATTERNS = ["error", "fix", "not working", "issue", "debug", "why doesn't"]
EXPLORATORY_PATTERNS = ["what is", "explain", "overview", "tell me about"]


def classify_intent(query: str) -> Intent:
    q = query.lower()
    for p in TEMPORAL_PATTERNS:
        if p in q:
            return Intent.TEMPORAL
    for p in PROCEDURAL_PATTERNS:
        if p in q:
            return Intent.PROCEDURAL
    for p in TROUBLESHOOTING_PATTERNS:
        if p in q:
            return Intent.TROUBLESHOOTING
    for p in EXPLORATORY_PATTERNS:
        if p in q:
            return Intent.EXPLORATORY
    return Intent.FACTUAL


def extract_constraints(
    query: str,
    intent: Intent,
    last_n_minutes: Optional[float] = None,
) -> QueryConstraints:
    """Extract selected_sources, doc_types, time_range, required_keywords from query or defaults."""
    import re
    constraints = QueryConstraints()
    q = query.lower()
    # Time: "last 5 minutes" -> (5, 0) meaning 5 minutes ago to now
    if "last 5 minutes" in q or "past 5 minutes" in q:
        constraints.time_range = (5.0, 0.0)  # minutes ago, 0=now
    elif "last 24 hours" in q or "past 24 hours" in q:
        constraints.time_range = (24 * 60.0, 0.0)
    elif "last hour" in q:
        constraints.time_range = (60.0, 0.0)
    if last_n_minutes is not None and intent == Intent.TEMPORAL:
        constraints.time_range = (last_n_minutes, 0.0)
    return constraints


def expand_query_heuristic(query: str) -> list[str]:
    """Heuristic expansion: return [query] or add simple variants."""
    variants = [query]
    q = query.strip()
    if "?" in q:
        variants.append(q.replace("?", "").strip())
    if len(q.split()) <= 3 and q:
        # Short query: add a "what is" variant
        variants.append(f"What is {q}")
    return variants[:3]
