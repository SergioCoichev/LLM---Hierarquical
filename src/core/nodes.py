"""LangGraph node functions — each node is a pure function of GraphState."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_openai import ChatOpenAI

from src.core.knowledge_loader import KnowledgeLoader
from src.core.models import AgentDomain, AgentResponse, GraphState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singletons (initialised by ``init_nodes``)
# ---------------------------------------------------------------------------
_llm: ChatOpenAI | None = None
_knowledge: KnowledgeLoader | None = None

# Domain -> knowledge subfolder mapping
_DOMAIN_FOLDER: dict[AgentDomain, str] = {
    AgentDomain.FINANCE: "finance",
    AgentDomain.CREDIT_RISK: "credit_risk",
    AgentDomain.MARKET_RISK: "market_risk",
    AgentDomain.FOOTBALL: "football",
}

# Aliases the Router LLM may produce -> canonical AgentDomain value
_DOMAIN_ALIASES: dict[str, str] = {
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


def init_nodes(llm: ChatOpenAI, knowledge: KnowledgeLoader) -> None:
    """Inject shared dependencies into the module (called once at startup)."""
    global _llm, _knowledge  # noqa: PLW0603
    _llm = llm
    _knowledge = knowledge


def _get_llm() -> ChatOpenAI:
    if _llm is None:
        raise RuntimeError("Nodes not initialised — call init_nodes() first.")
    return _llm


def _get_knowledge() -> KnowledgeLoader:
    if _knowledge is None:
        raise RuntimeError("Nodes not initialised — call init_nodes() first.")
    return _knowledge


# ===================================================================
# NODE: Router
# ===================================================================

_ROUTER_SYSTEM = """\
Você é um roteador inteligente de perguntas. Classifique a pergunta \
do usuário e selecione quais agentes especializados devem ser acionados.

Agentes disponíveis:
- finance: finanças corporativas, renda fixa, duration, valor presente, VPL, TIR
- credit_risk: risco de crédito, PD, LGD, EAD, AUC-ROC, scoring, Basileia
- market_risk: risco de mercado, VaR, volatilidade, GARCH, opções, derivativos
- football: futebol brasileiro, Brasileirão, clubes, campeonatos

Regras:
1. Selecione UM ou MAIS agentes relevantes.
2. Se a pergunta cobrir múltiplos domínios, selecione todos os relevantes.
3. Se a pergunta não se encaixar em nenhum domínio, selecione o mais próximo.

Responda SOMENTE com JSON válido:
{"agents": ["agent1", "agent2"], "reasoning": "breve justificativa"}
"""


def router_node(state: GraphState) -> dict[str, Any]:
    """Classify the question and select which agents to activate."""
    llm = _get_llm()
    question = state["question"]
    logger.info("Router processing: %.100s…", question)

    raw = llm.invoke([
        {"role": "system", "content": _ROUTER_SYSTEM},
        {"role": "user", "content": question},
    ]).content or ""

    selected, reasoning = _parse_router_output(raw)
    logger.info("Router selected: %s (reason: %s)", selected, reasoning)

    return {
        "selected_agents": selected,
        "routing_reasoning": reasoning,
    }


def _parse_router_output(raw: str) -> tuple[list[str], str]:
    """Parse the Router LLM JSON into a list of canonical domain names."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Router JSON parse failed, falling back to all agents. Raw: %s", raw)
        return [d.value for d in AgentDomain], "Fallback: todos os agentes"

    raw_agents: list[str] = data.get("agents", [])
    reasoning: str = data.get("reasoning", "")

    selected: list[str] = []
    for name in raw_agents:
        canonical = _DOMAIN_ALIASES.get(name.lower().strip())
        if canonical is not None and canonical not in selected:
            selected.append(canonical)

    if not selected:
        selected = [d.value for d in AgentDomain]
        reasoning += " (fallback: todos)"

    return selected, reasoning


# ===================================================================
# NODE: Domain Agents (one function per domain)
# ===================================================================

def _agent_system_prompt(domain: AgentDomain, role_description: str) -> str:
    """Build a system prompt that includes the domain knowledge."""
    knowledge = _get_knowledge()
    context = knowledge.get_all_text(_DOMAIN_FOLDER[domain])
    return (
        f"{role_description} "
        "Utilize EXCLUSIVAMENTE o conhecimento abaixo para responder. "
        "Se a pergunta estiver fora do seu domínio, responda: "
        f"'Esta pergunta está fora do meu domínio de {domain.value}.'\n\n"
        "Responda de forma clara, técnica e em português.\n\n"
        "=== BASE DE CONHECIMENTO ===\n"
        f"{context}\n"
        "=== FIM DA BASE DE CONHECIMENTO ==="
    )


def _run_agent(state: GraphState, domain: AgentDomain, role_description: str) -> dict[str, list[AgentResponse]]:
    """Generic agent runner — reused by every domain node."""
    llm = _get_llm()
    knowledge = _get_knowledge()
    question = state["question"]

    logger.info("Agent [%s] processing question…", domain.value)
    system_prompt = _agent_system_prompt(domain, role_description)

    answer = (
        llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]).content
        or ""
    )

    sources = tuple(knowledge.load_domain(_DOMAIN_FOLDER[domain]).keys())
    response = AgentResponse(
        domain=domain,
        answer=answer.strip(),
        sources=sources,
        confidence=0.8,
    )
    # Return list so the operator.add reducer appends it.
    return {"agent_responses": [response]}


def finance_node(state: GraphState) -> dict[str, list[AgentResponse]]:
    """Finance domain agent node."""
    return _run_agent(
        state,
        AgentDomain.FINANCE,
        "Você é um especialista sênior em finanças corporativas e renda fixa.",
    )


def credit_risk_node(state: GraphState) -> dict[str, list[AgentResponse]]:
    """Credit-risk domain agent node."""
    return _run_agent(
        state,
        AgentDomain.CREDIT_RISK,
        "Você é um especialista sênior em risco de crédito e modelagem de crédito.",
    )


def market_risk_node(state: GraphState) -> dict[str, list[AgentResponse]]:
    """Market-risk domain agent node."""
    return _run_agent(
        state,
        AgentDomain.MARKET_RISK,
        "Você é um especialista sênior em risco de mercado.",
    )


def football_node(state: GraphState) -> dict[str, list[AgentResponse]]:
    """Football domain agent node."""
    return _run_agent(
        state,
        AgentDomain.FOOTBALL,
        "Você é um especialista em futebol brasileiro.",
    )


# ===================================================================
# NODE: Aggregator
# ===================================================================

_AGGREGATOR_SYSTEM = """\
Você é um agregador de respostas de agentes especializados. Sintetize \
as respostas individuais em UMA resposta final coesa e completa.

Diretrizes:
1. Integre as informações de todos os agentes de forma coerente.
2. Se houver contradições, mencione-as e indique qual perspectiva é mais embasada.
3. Preserve termos técnicos e fórmulas quando relevantes.
4. Cite as fontes (documentos) utilizadas por cada agente.
5. Se algum agente indicou que a pergunta está fora do domínio, desconsidere.
6. Responda em português, de forma clara e profissional.
7. Ao final, liste brevemente as fontes consultadas.
"""


def aggregator_node(state: GraphState) -> dict[str, str]:
    """Merge all agent responses into a single final answer."""
    llm = _get_llm()
    responses = state["agent_responses"]
    question = state["question"]

    if not responses:
        return {"final_answer": "Nenhum agente foi capaz de responder a esta pergunta."}

    if len(responses) == 1:
        return {"final_answer": responses[0].answer}

    # Build prompt with all agent responses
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
    user_prompt = "\n".join(parts)

    logger.info("Aggregator merging %d responses…", len(responses))
    final = (
        llm.invoke([
            {"role": "system", "content": _AGGREGATOR_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]).content
        or ""
    )

    return {"final_answer": final.strip()}
