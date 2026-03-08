"""Data models for the multi-agent system."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class AgentDomain(StrEnum):
    """Available agent domains."""

    FINANCE = "finance"
    CREDIT_RISK = "credit_risk"
    MARKET_RISK = "market_risk"
    FOOTBALL = "football"


@dataclass(frozen=True)
class RoutingDecision:
    """Result of the Router: which agents to activate and why."""

    selected_agents: tuple[AgentDomain, ...]
    reasoning: str

    def __post_init__(self) -> None:
        if not self.selected_agents:
            raise ValueError("At least one agent must be selected.")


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


@dataclass(frozen=True)
class AggregatedResponse:
    """Final consolidated answer produced by the Aggregator."""

    final_answer: str
    agent_responses: tuple[AgentResponse, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)
