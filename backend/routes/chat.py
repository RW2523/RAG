"""POST /api/chat (non-stream), POST /api/chat/stream (SSE)."""
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from services.chat_service import chat_turn, chat_turn_stream, create_chat, add_message, get_messages

router = APIRouter()


class ChatRequest(BaseModel):
    chat_id: Optional[str] = None
    message: str
    stream: bool = False


@router.post("/chat")
async def api_chat(body: ChatRequest):
    """Non-streaming chat."""
    chat_id = body.chat_id
    if not chat_id:
        chat_id = await create_chat()
    result = await chat_turn(chat_id, body.message, stream=False)
    return {
        "chat_id": chat_id,
        "answer": result.answer,
        "steps": result.steps,
        "citations": [c.model_dump() for c in result.citations],
        "follow_ups": result.follow_ups,
    }


@router.post("/chat/stream")
async def api_chat_stream(body: ChatRequest):
    """SSE stream tokens."""
    chat_id = body.chat_id
    if not chat_id:
        chat_id = await create_chat()
    async def gen():
        async for token in chat_turn_stream(chat_id, body.message):
            yield f"data: {token}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/chat/new")
async def new_chat():
    """Create new chat; return chat_id."""
    chat_id = await create_chat()
    return {"chat_id": chat_id}


@router.get("/chat/{chat_id}/messages")
async def get_chat_messages(chat_id: str):
    """Get conversation history."""
    messages = await get_messages(chat_id)
    return {"chat_id": chat_id, "messages": messages}
