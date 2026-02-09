"""OpenAI-compatible LLM client for vLLM chat completion."""
from typing import Optional

from openai import OpenAI
from config import get_settings

_settings = get_settings()


class LLMClient:
    """Calls local OpenAI-compatible chat completion (vLLM)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 120.0,
    ):
        self.base_url = (base_url or _settings.llm_base_url).rstrip("/")
        self.model = model or _settings.llm_model
        self.timeout = timeout
        self._client = OpenAI(base_url=self.base_url, api_key="dummy")

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        """Non-streaming completion; returns assistant content."""
        r = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=self.timeout,
        )
        return r.choices[0].message.content or ""

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ):
        """Stream completion; yields content deltas."""
        stream = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            timeout=self.timeout,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
