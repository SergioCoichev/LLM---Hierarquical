"""LangGraph definition — builds and compiles the multi-agent graph.

Graph topology::

    START
      |
      v
    router
      |
      v (conditional fan-out via Send)
    +----------+----------+----------+----------+
    | finance  |credit_risk|market_risk| football|
    +----------+----------+----------+----------+
      |  (fan-in: operator.add on agent_responses)
      v
    aggregator
      |
      v
     END
"""

from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.core.models import AgentDomain, GraphState
from src.core.nodes import (
    aggregator_node,
    credit_risk_node,
    finance_node,
    football_node,
    market_risk_node,
    router_node,
)

logger = logging.getLogger(__name__)

# Mapping from domain string -> graph node name
_DOMAIN_TO_NODE: dict[str, str] = {
    AgentDomain.FINANCE: "finance",
    AgentDomain.CREDIT_RISK: "credit_risk",
    AgentDomain.MARKET_RISK: "market_risk",
    AgentDomain.FOOTBALL: "football",
}


def _route_to_agents(state: GraphState) -> list[Send]:
    """Conditional edge: fan-out to the selected agent nodes via Send().

    Each Send() creates a parallel branch with the full state, so
    every agent node receives the question.
    """
    selected = state.get("selected_agents", [])
    sends: list[Send] = []

    for domain_name in selected:
        node_name = _DOMAIN_TO_NODE.get(domain_name)
        if node_name:
            sends.append(Send(node_name, state))
        else:
            logger.warning("Unknown domain '%s' — skipping", domain_name)

    if not sends:
        logger.warning("No agents selected — falling back to all")
        sends = [Send(node, state) for node in _DOMAIN_TO_NODE.values()]

    logger.info("Fan-out to %d agent node(s): %s", len(sends), [s.node for s in sends])
    return sends


def build_graph() -> StateGraph:
    """Construct and return the compiled multi-agent StateGraph."""

    graph = StateGraph(GraphState)

    # --- Register nodes ---
    graph.add_node("router", router_node)
    graph.add_node("finance", finance_node)
    graph.add_node("credit_risk", credit_risk_node)
    graph.add_node("market_risk", market_risk_node)
    graph.add_node("football", football_node)
    graph.add_node("aggregator", aggregator_node)

    # --- Edges ---
    # START -> Router
    graph.add_edge(START, "router")

    # Router -> conditional fan-out to agents (via Send)
    graph.add_conditional_edges("router", _route_to_agents)

    # Each agent -> Aggregator (fan-in)
    graph.add_edge("finance", "aggregator")
    graph.add_edge("credit_risk", "aggregator")
    graph.add_edge("market_risk", "aggregator")
    graph.add_edge("football", "aggregator")

    # Aggregator -> END
    graph.add_edge("aggregator", END)

    logger.info("LangGraph multi-agent graph built successfully")
    return graph.compile()
