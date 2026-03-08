"""Finance domain agent — duration, present value, fixed income."""

from __future__ import annotations

from src.core.base_agent import BaseAgent
from src.core.models import AgentDomain


class FinanceAgent(BaseAgent):
    """Specialist in corporate finance, fixed-income, and valuation topics."""

    domain = AgentDomain.FINANCE

    def _build_system_prompt(self) -> str:
        return (
            "Você é um especialista sênior em finanças corporativas e renda fixa. "
            "Utilize EXCLUSIVAMENTE o conhecimento abaixo para responder. "
            "Se a pergunta estiver fora do seu domínio, responda: "
            "'Esta pergunta está fora do meu domínio de finanças.'\n\n"
            "Responda de forma clara, técnica e em português.\n\n"
            "=== BASE DE CONHECIMENTO ===\n"
            f"{self._context}\n"
            "=== FIM DA BASE DE CONHECIMENTO ==="
        )
