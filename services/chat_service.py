"""Chat service: conversation memory, summary, answer generation with optional query rewrite."""
from typing import Optional

from sqlalchemy import select

from config import get_settings
from storage.postgres import get_session
from storage.postgres_models import Chat, ChatMessage, ChatSummary
from rag.retrieval.hybrid import hybrid_retrieve
from rag.answer_generation import generate_answer
from services.retrieval_service import chunk_lookup, retrieve
from rag.models import AnswerOutput
from rag.query_understanding import expand_query_heuristic

_settings = get_settings()


async def create_chat() -> str:
    """Create new chat; return chat_id."""
    async with get_session() as session:
        chat = Chat()
        session.add(chat)
        await session.flush()
        return chat.id


async def add_message(chat_id: str, role: str, content: str) -> str:
    """Append message; return message id."""
    async with get_session() as session:
        msg = ChatMessage(chat_id=chat_id, role=role, content=content)
        session.add(msg)
        await session.flush()
        return msg.id


async def get_messages(chat_id: str, limit: int = 50) -> list[dict]:
    """Get recent messages for context."""
    async with get_session() as session:
        r = await session.execute(
            select(ChatMessage).where(ChatMessage.chat_id == chat_id).order_by(ChatMessage.created_at.desc()).limit(limit)
        )
        msgs = list(reversed(r.scalars().all()))
    return [{"role": m.role, "content": m.content} for m in msgs]


async def get_or_create_summary(chat_id: str, up_to_message_id: Optional[str] = None) -> str:
    """Heuristic summary of conversation (or LLM-based); return summary text."""
    async with get_session() as session:
        r = await session.execute(
            select(ChatSummary).where(ChatSummary.chat_id == chat_id).order_by(ChatSummary.created_at.desc()).limit(1)
        )
        last = r.scalar_one_or_none()
    if last:
        return last.summary
    messages = await get_messages(chat_id, limit=20)
    # Heuristic: concatenate last few turns
    parts = []
    for m in messages[-6:]:
        parts.append(f"{m['role']}: {m['content'][:200]}")
    return " | ".join(parts) if parts else ""


async def chat_turn(
    chat_id: str,
    user_message: str,
    stream: bool = False,
    use_summary_for_retrieval: Optional[bool] = None,
) -> AnswerOutput:
    """One turn: optionally rewrite query with summary, retrieve, generate answer, store messages."""
    use_summary = use_summary_for_retrieval if use_summary_for_retrieval is not None else _settings.use_chat_summary_for_retrieval
    retrieval_query = user_message
    if use_summary:
        summary = await get_or_create_summary(chat_id)
        if summary:
            retrieval_query = f"Context: {summary}\n\nQuery: {user_message}"
    await add_message(chat_id, "user", user_message)
    result = await retrieve(query=retrieval_query, use_rerank=_settings.reranker_enabled)
    answer_output = generate_answer(user_message, result.chunks, conversation_history=await get_messages(chat_id))
    await add_message(chat_id, "assistant", answer_output.answer)
    return answer_output


async def chat_turn_stream(chat_id: str, user_message: str):
    """Streaming chat: retrieve then stream LLM tokens (simplified: same as non-stream but yield tokens at end)."""
    out = await chat_turn(chat_id, user_message, stream=True)
    for char in out.answer:
        yield char
