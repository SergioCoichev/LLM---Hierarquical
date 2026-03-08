"""Abstract base class for domain agents."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from src.core.knowledge_loader import KnowledgeLoader
from src.core.models import AgentDomain, AgentResponse

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Every domain agent inherits from this class.

    Responsibilities:
    * Load its own knowledge slice via :class:`KnowledgeLoader`.
    * Build a domain-specific system prompt.
    * Call the LLM and return an :class:`AgentResponse`.
    """

    domain: AgentDomain  # must be set by subclasses

    def __init__(self, knowledge_loader: KnowledgeLoader, llm_client: LLMClient) -> None:  # noqa: F821
        self._knowledge = knowledge_loader
        self._llm = llm_client
        self._context = self._knowledge.get_all_text(self.domain.value)
        logger.info("Agent [%s] initialised with %d chars of context", self.domain.value, len(self._context))

    # ------------------------------------------------------------------
    # Template-method pattern
    # ------------------------------------------------------------------

    async def run(self, question: str) -> AgentResponse:
        """Execute the agent pipeline: build prompt → call LLM → parse."""
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(question)

        logger.info("Agent [%s] processing question: %.80s…", self.domain.value, question)
        raw_answer = await self._llm.chat(system_prompt=system_prompt, user_prompt=user_prompt)

        return self._parse_response(raw_answer)

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------

    @abstractmethod
    def _build_system_prompt(self) -> str:
        """Return the system prompt including domain knowledge."""

    def _build_user_prompt(self, question: str) -> str:
        """Default user prompt — subclasses may override."""
        return question

    def _parse_response(self, raw: str) -> AgentResponse:
        """Convert the raw LLM output into an :class:`AgentResponse`."""
        sources = tuple(self._knowledge.load_domain(self.domain.value).keys())
        return AgentResponse(
            domain=self.domain,
            answer=raw.strip(),
            sources=sources,
            confidence=0.8,  # default; subclasses can refine
        )
