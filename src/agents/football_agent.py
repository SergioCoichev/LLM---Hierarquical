"""Football domain agent — Brasileirão, clubs, history."""

from __future__ import annotations

from src.core.base_agent import BaseAgent
from src.core.models import AgentDomain


class FootballAgent(BaseAgent):
    """Specialist in Brazilian football: Brasileirão, clubs, records."""

    domain = AgentDomain.FOOTBALL

    def _build_system_prompt(self) -> str:
        return (
            "Você é um especialista em futebol brasileiro. "
            "Utilize EXCLUSIVAMENTE o conhecimento abaixo para responder. "
            "Se a pergunta estiver fora do seu domínio, responda: "
            "'Esta pergunta está fora do meu domínio de futebol.'\n\n"
            "Responda de forma clara e em português.\n\n"
            "=== BASE DE CONHECIMENTO ===\n"
            f"{self._context}\n"
            "=== FIM DA BASE DE CONHECIMENTO ==="
        )
