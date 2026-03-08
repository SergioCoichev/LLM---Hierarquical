"""Aggregator — merges responses from multiple domain agents into one answer."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.core.models import AgentResponse, AggregatedResponse

if TYPE_CHECKING:
    from src.core.llm_client import LLMClient

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
Você é um agregador de respostas de agentes especializados. Sua tarefa é \
sintetizar as respostas individuais em UMA resposta final coesa e completa.

Diretrizes:
1. Integre as informações de todos os agentes de forma coerente.
2. Se houver contradições, mencione-as e indique qual perspectiva é mais \
   embasada.
3. Preserve termos técnicos e fórmulas quando relevantes.
4. Cite as fontes (documentos) utilizadas por cada agente.
5. Se algum agente indicou que a pergunta está fora do domínio dele, \
   desconsidere essa resposta.
6. Responda em português, de forma clara e profissional.
7. Ao final, liste brevemente as fontes consultadas.
"""


class Aggregator:
    """Consolidate multiple :class:`AgentResponse` objects into one answer."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    async def aggregate(
        self,
        question: str,
        responses: list[AgentResponse],
    ) -> AggregatedResponse:
        """Merge *responses* into a single :class:`AggregatedResponse`."""
        if not responses:
            return AggregatedResponse(
                final_answer="Nenhum agente foi capaz de responder a esta pergunta.",
            )

        if len(responses) == 1:
            resp = responses[0]
            return AggregatedResponse(
                final_answer=resp.answer,
                agent_responses=(resp,),
                metadata={"sources": ", ".join(resp.sources)},
            )

        # Build a user prompt that feeds every agent response to the LLM.
        user_prompt = self._build_user_prompt(question, responses)
        logger.info("Aggregating %d agent responses…", len(responses))

        final = await self._llm.chat(system_prompt=_SYSTEM_PROMPT, user_prompt=user_prompt)

        all_sources: list[str] = []
        for r in responses:
            all_sources.extend(r.sources)

        return AggregatedResponse(
            final_answer=final.strip(),
            agent_responses=tuple(responses),
            metadata={"sources": ", ".join(dict.fromkeys(all_sources))},
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_user_prompt(question: str, responses: list[AgentResponse]) -> str:
        parts: list[str] = [f"Pergunta original: {question}\n"]
        for resp in responses:
            parts.append(
                f"--- Agente: {resp.domain.value} (confiança: {resp.confidence:.0%}) ---\n"
                f"Fontes: {', '.join(resp.sources)}\n"
                f"Resposta:\n{resp.answer}\n"
            )
        parts.append(
            "\nCom base nas respostas acima, forneça uma resposta final "
            "consolidada e completa para a pergunta original."
        )
        return "\n".join(parts)
