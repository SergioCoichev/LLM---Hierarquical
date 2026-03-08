"""Market-risk domain agent — VaR, volatility, Greeks."""

from __future__ import annotations

from src.core.base_agent import BaseAgent
from src.core.models import AgentDomain


class MarketRiskAgent(BaseAgent):
    """Specialist in market-risk measurement: VaR, volatility, stress testing."""

    domain = AgentDomain.MARKET_RISK

    def _build_system_prompt(self) -> str:
        return (
            "Você é um especialista sênior em risco de mercado. "
            "Utilize EXCLUSIVAMENTE o conhecimento abaixo para responder. "
            "Se a pergunta estiver fora do seu domínio, responda: "
            "'Esta pergunta está fora do meu domínio de risco de mercado.'\n\n"
            "Responda de forma clara, técnica e em português.\n\n"
            "=== BASE DE CONHECIMENTO ===\n"
            f"{self._context}\n"
            "=== FIM DA BASE DE CONHECIMENTO ==="
        )
