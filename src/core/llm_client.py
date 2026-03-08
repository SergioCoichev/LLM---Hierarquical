"""LLM client abstraction — wraps OpenAI-compatible APIs."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import openai

logger = logging.getLogger(__name__)


@dataclass
class LLMClient:
    """Thin async wrapper around the OpenAI ChatCompletion API.

    Supports any OpenAI-compatible endpoint (OpenAI, Azure, local vLLM, etc.)
    by setting ``base_url``.
    """

    api_key: str
    model: str = "gpt-4o-mini"
    base_url: str | None = None
    temperature: float = 0.3
    max_tokens: int = 2048
    _client: openai.AsyncOpenAI = field(init=False, repr=False)

    def __post_init__(self) -> None:
        kwargs: dict[str, object] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = openai.AsyncOpenAI(**kwargs)
        logger.info("LLMClient initialised (model=%s, base_url=%s)", self.model, self.base_url or "default")

    async def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat completion request and return the assistant message."""
        logger.debug("LLM request — system: %.120s… | user: %.120s…", system_prompt, user_prompt)

        response = await self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        content = response.choices[0].message.content or ""
        logger.debug("LLM response (%d chars): %.200s…", len(content), content)
        return content
