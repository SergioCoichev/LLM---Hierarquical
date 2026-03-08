"""Credit-risk domain agent — PD, LGD, AUC-ROC."""

from __future__ import annotations

from src.core.base_agent import BaseAgent
from src.core.models import AgentDomain


class CreditRiskAgent(BaseAgent):
    """Specialist in credit-risk modelling: PD, LGD, EAD, model validation."""

    domain = AgentDomain.CREDIT_RISK

    def _build_system_prompt(self) -> str:
        return (
            "Você é um especialista sênior em risco de crédito e modelagem de crédito. "
            "Utilize EXCLUSIVAMENTE o conhecimento abaixo para responder. "
            "Se a pergunta estiver fora do seu domínio, responda: "
            "'Esta pergunta está fora do meu domínio de risco de crédito.'\n\n"
            "Responda de forma clara, técnica e em português.\n\n"
            "=== BASE DE CONHECIMENTO ===\n"
            f"{self._context}\n"
            "=== FIM DA BASE DE CONHECIMENTO ==="
        )
