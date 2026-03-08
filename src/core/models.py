"""Data models for the multi-agent system (LangGraph version)."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated

from typing_extensions import TypedDict


class AgentDomain(StrEnum):
    """Available agent domains."""

    FINANCE = "finance"
    CREDIT_RISK = "credit_risk"
    MARKET_RISK = "market_risk"
    FOOTBALL = "football"


@dataclass(frozen=True)
class AgentResponse:
    """Response produced by a single domain agent."""

    domain: AgentDomain
    answer: str
    sources: tuple[str, ...] = ()
    confidence: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence}")


# ---------------------------------------------------------------------------
# LangGraph State
# ---------------------------------------------------------------------------


class GraphState(TypedDict):
    """Shared state that flows through the LangGraph pipeline.

    Uses ``operator.add`` reducer on ``agent_responses`` so that
    parallel agent nodes **append** their results instead of overwriting.
    """

    question: str
    selected_agents: list[str]
    routing_reasoning: str
    agent_responses: Annotated[list[AgentResponse], operator.add]
    final_answer: str
