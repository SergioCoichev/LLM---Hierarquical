"""Orchestrator — end-to-end pipeline: Router → parallel agents → Aggregator."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from src.agents.credit_risk_agent import CreditRiskAgent
from src.agents.finance_agent import FinanceAgent
from src.agents.football_agent import FootballAgent
from src.agents.market_risk_agent import MarketRiskAgent
from src.core.aggregator import Aggregator
from src.core.models import AgentDomain, AgentResponse, AggregatedResponse
from src.core.router import Router

if TYPE_CHECKING:
    from src.core.base_agent import BaseAgent
    from src.core.knowledge_loader import KnowledgeLoader
    from src.core.llm_client import LLMClient

logger = logging.getLogger(__name__)

# Map each domain to its concrete agent class.
_AGENT_CLASSES: dict[AgentDomain, type[BaseAgent]] = {
    AgentDomain.FINANCE: FinanceAgent,
    AgentDomain.CREDIT_RISK: CreditRiskAgent,
    AgentDomain.MARKET_RISK: MarketRiskAgent,
    AgentDomain.FOOTBALL: FootballAgent,
}


class Orchestrator:
    """Top-level controller that wires Router, Agents, and Aggregator.

    Workflow
    --------
    1. **Router** receives the user question and decides which agents to call.
    2. Selected **Agents** run in parallel via ``asyncio.gather``.
    3. **Aggregator** merges the individual answers into one cohesive response.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        knowledge_loader: KnowledgeLoader,
    ) -> None:
        self._llm = llm_client
        self._knowledge = knowledge_loader
        self._router = Router(llm_client)
        self._aggregator = Aggregator(llm_client)

        # Eagerly instantiate all agents so knowledge is pre-loaded.
        self._agents: dict[AgentDomain, BaseAgent] = {
            domain: cls(knowledge_loader, llm_client) for domain, cls in _AGENT_CLASSES.items()
        }
        logger.info("Orchestrator ready with %d agents", len(self._agents))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def ask(self, question: str) -> AggregatedResponse:
        """Process *question* through the full multi-agent pipeline."""
        t0 = time.perf_counter()

        # Step 1 — Route
        decision = await self._router.route(question)
        logger.info(
            "Router selected agents: %s (reason: %s)",
            [a.value for a in decision.selected_agents],
            decision.reasoning,
        )

        # Step 2 — Run selected agents in parallel
        tasks: list[asyncio.Task[AgentResponse]] = []
        for domain in decision.selected_agents:
            agent = self._agents.get(domain)
            if agent is None:
                logger.error("No agent registered for domain %s", domain)
                continue
            tasks.append(asyncio.create_task(agent.run(question), name=f"agent-{domain.value}"))

        responses: list[AgentResponse] = []
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                logger.error("Agent task failed: %s", result)
            else:
                responses.append(result)

        # Step 3 — Aggregate
        aggregated = await self._aggregator.aggregate(question, responses)

        elapsed = time.perf_counter() - t0
        logger.info("Pipeline completed in %.2fs with %d agent responses", elapsed, len(responses))
        return aggregated
