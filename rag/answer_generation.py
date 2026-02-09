"""Answer generation: grounded prompt, JSON output, citations."""
import json
import re
from typing import Optional

from rag.models import AnswerOutput, Citation, RetrievedChunk
from rag.context_builder import build_context, package_citations
from adapters.llm_client import LLMClient
from config import get_settings

_settings = get_settings()

SYSTEM_PROMPT = """You are a precise assistant. Answer ONLY using the provided evidence. If the evidence is insufficient, say so clearly. If evidence conflicts, present both views and state the conflict. Do not invent information."""


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    conversation_history: Optional[list[dict[str, str]]] = None,
    llm_client: Optional[LLMClient] = None,
    max_context_chars: int = 8000,
) -> AnswerOutput:
    """Call LLM with evidence; return structured AnswerOutput."""
    llm_client = llm_client or LLMClient()
    evidence, citations = build_context(
        chunks,
        max_chars=max_context_chars,
        include_parent=True,
        compress_evidence=False,
    )
    user_content = f"""Evidence:\n{evidence}\n\nQuestion: {query}\n\nRespond with a JSON object: {"answer": "...", "steps": ["..."] (optional), "citations": [], "follow_ups": ["..."] (optional)}. Use only the evidence above."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if conversation_history:
        for m in conversation_history[-10:]:
            messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_content})
    raw = llm_client.chat(messages, temperature=0.2, max_tokens=2048)
    parsed = _parse_json_answer(raw, citations)
    return parsed


def _parse_json_answer(raw: str, fallback_citations: list[Citation]) -> AnswerOutput:
    """Extract JSON from LLM response; fallback to plain answer."""
    try:
        # Find JSON block
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            obj = json.loads(m.group(0))
            return AnswerOutput(
                answer=obj.get("answer", raw),
                steps=obj.get("steps"),
                citations=fallback_citations,
                follow_ups=obj.get("follow_ups"),
            )
    except Exception:
        pass
    return AnswerOutput(answer=raw, citations=fallback_citations)
