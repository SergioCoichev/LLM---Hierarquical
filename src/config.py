"""Application configuration — loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Immutable application settings.

    All values fall back to sensible defaults and can be overridden via
    environment variables prefixed with ``LLM_``.
    """

    # OpenAI / compatible API
    openai_api_key: str = field(
        default_factory=lambda: os.environ.get("LLM_OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    )
    openai_base_url: str | None = field(
        default_factory=lambda: os.environ.get("LLM_OPENAI_BASE_URL") or None
    )
    model: str = field(
        default_factory=lambda: os.environ.get("LLM_MODEL", "gpt-4o-mini")
    )

    # LLM parameters
    temperature: float = field(
        default_factory=lambda: float(os.environ.get("LLM_TEMPERATURE", "0.3"))
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.environ.get("LLM_MAX_TOKENS", "2048"))
    )

    # Knowledge base
    knowledge_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("LLM_KNOWLEDGE_DIR", str(_PROJECT_ROOT / "knowledge")))
    )

    # Logging
    log_level: str = field(
        default_factory=lambda: os.environ.get("LLM_LOG_LEVEL", "INFO")
    )

    def validate(self) -> None:
        """Raise if required settings are missing."""
        if not self.openai_api_key:
            raise ValueError(
                "OpenAI API key is required. Set OPENAI_API_KEY or LLM_OPENAI_API_KEY."
            )
        if not self.knowledge_dir.is_dir():
            raise FileNotFoundError(
                f"Knowledge directory does not exist: {self.knowledge_dir}"
            )
