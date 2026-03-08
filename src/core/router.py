"""Router — classifies a user question and selects the relevant agents."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from src.core.models import AgentDomain, RoutingDecision

if TYPE_CHECKING:
    from src.core.llm_client import LLMClient

logger = logging.getLogger(__name__)

# Mapping of domain keywords used in the LLM JSON output to AgentDomain values.
_DOMAIN_ALIASES: dict[str, AgentDomain] = {
    "finance": AgentDomain.FINANCE,
    "finanças": AgentDomain.FINANCE,
    "credit": AgentDomain.CREDIT_RISK,
    "credit_risk": AgentDomain.CREDIT_RISK,
    "risco_credito": AgentDomain.CREDIT_RISK,
    "market": AgentDomain.MARKET_RISK,
    "market_risk": AgentDomain.MARKET_RISK,
    "risco_mercado": AgentDomain.MARKET_RISK,
    "football": AgentDomain.FOOTBALL,
    "futebol": AgentDomain.FOOTBALL,
}

_SYSTEM_PROMPT = """\
Você é um roteador inteligente de perguntas. Sua tarefa é classificar a pergunta \
do usuário e selecionar quais agentes especializados devem ser acionados.

Agentes disponíveis:
- finance: finanças corporativas, renda fixa, duration, valor presente, VPL, TIR
- credit_risk: risco de crédito, PD, LGD, EAD, AUC-ROC, scoring, Basileia
- market_risk: risco de mercado, VaR, volatilidade, GARCH, opções, derivativos
- football: futebol brasileiro, Brasileirão, clubes, campeonatos

Regras:
1. Selecione UM ou MAIS agentes relevantes para a pergunta.
2. Se a pergunta cobrir múltiplos domínios, selecione todos os relevantes.
3. Se a pergunta não se encaixar em nenhum domínio, selecione o mais próximo.

Responda SOMENTE com JSON válido no formato:
{"agents": ["agent1", "agent2"], "reasoning": "breve justificativa"}
"""


class Router:
    """Use the LLM to decide which domain agents should handle a question."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    async def route(self, question: str) -> RoutingDecision:
        """Classify *question* and return a :class:`RoutingDecision`."""
        logger.info("Routing question: %.100s…", question)

        raw = await self._llm.chat(system_prompt=_SYSTEM_PROMPT, user_prompt=question)
        return self._parse(raw)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse(self, raw: str) -> RoutingDecision:
        """Parse the LLM JSON output into a :class:`RoutingDecision`."""
        # Strip markdown fences if the model wraps the JSON.
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("Router failed to parse JSON, falling back to all agents. Raw: %s", raw)
            return RoutingDecision(
                selected_agents=tuple(AgentDomain),
                reasoning="Falha no parsing — acionando todos os agentes por segurança.",
            )

        raw_agents: list[str] = data.get("agents", [])
        reasoning: str = data.get("reasoning", "")

        selected: list[AgentDomain] = []
        for name in raw_agents:
            domain = _DOMAIN_ALIASES.get(name.lower().strip())
            if domain is not None:
                selected.append(domain)
            else:
                logger.warning("Unknown agent name from router: '%s'", name)

        if not selected:
            logger.warning("No valid agents parsed; defaulting to all agents.")
            selected = list(AgentDomain)
            reasoning += " (fallback: todos os agentes)"

        decision = RoutingDecision(
            selected_agents=tuple(dict.fromkeys(selected)),  # preserve order, deduplicate
            reasoning=reasoning,
        )
        logger.info("Routing decision: %s", decision)
        return decision
