#!/usr/bin/env python3
"""Entry point — interactive CLI for the LangGraph multi-agent system."""

from __future__ import annotations

import sys
from typing import Any

from langchain_openai import ChatOpenAI

from src.config import Settings
from src.core.graph import build_graph
from src.core.knowledge_loader import KnowledgeLoader
from src.core.models import GraphState
from src.core.nodes import init_nodes
from src.utils.logging_setup import setup_logging


def _print_separator() -> None:
    print("\n" + "=" * 72)


def _print_banner() -> None:
    print(
        r"""
 ╔══════════════════════════════════════════════════════════════╗
 ║     LLM Hierarchical Multi-Agent System  (LangGraph)        ║
 ║  Domains: Finance · Credit Risk · Market Risk · Football    ║
 ╚══════════════════════════════════════════════════════════════╝
"""
    )


def _run_question(graph: Any, question: str) -> dict[str, Any]:
    """Invoke the compiled LangGraph with a question."""
    initial_state: GraphState = {
        "question": question,
        "selected_agents": [],
        "routing_reasoning": "",
        "agent_responses": [],
        "final_answer": "",
    }
    return graph.invoke(initial_state)


def interactive_loop(graph: Any) -> None:
    """REPL that reads questions from stdin."""
    _print_banner()
    print("Digite sua pergunta (ou 'sair' para encerrar):\n")

    while True:
        try:
            question = input("❓ Pergunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando…")
            break

        if not question:
            continue
        if question.lower() in {"sair", "exit", "quit", "q"}:
            print("Até logo!")
            break

        _print_separator()
        print("⏳ Processando…\n")

        try:
            result = _run_question(graph, question)
        except Exception as exc:
            print(f"❌ Erro: {exc}")
            continue

        print("📝 Resposta Final:\n")
        print(result["final_answer"])

        responses = result.get("agent_responses", [])
        if responses:
            _print_separator()
            print(f"\n📊 Agentes consultados: {len(responses)}")
            for resp in responses:
                print(f"   • {resp.domain.value} (confiança: {resp.confidence:.0%}, fontes: {', '.join(resp.sources)})")

        routing = result.get("routing_reasoning", "")
        if routing:
            print(f"\n🔀 Roteamento: {routing}")

        _print_separator()
        print()


def single_question(graph: Any, question: str) -> None:
    """Answer a single question and exit."""
    result = _run_question(graph, question)
    print(result["final_answer"])

    responses = result.get("agent_responses", [])
    if responses:
        print(f"\n--- Agentes: {', '.join(r.domain.value for r in responses)} ---")
        all_sources: list[str] = []
        for r in responses:
            all_sources.extend(r.sources)
        if all_sources:
            print(f"Fontes: {', '.join(dict.fromkeys(all_sources))}")


def main() -> None:
    """Bootstrap and run the LangGraph application."""
    settings = Settings()
    settings.validate()

    setup_logging(settings.log_level)

    # Create LangChain LLM
    llm_kwargs: dict[str, Any] = {
        "api_key": settings.openai_api_key,
        "model": settings.model,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
    }
    if settings.openai_base_url:
        llm_kwargs["base_url"] = settings.openai_base_url

    llm = ChatOpenAI(**llm_kwargs)
    knowledge = KnowledgeLoader(settings.knowledge_dir)

    # Inject dependencies into node functions
    init_nodes(llm, knowledge)

    # Build and compile the LangGraph
    graph = build_graph()

    # If a question is passed via CLI args, answer and exit.
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        single_question(graph, question)
    else:
        interactive_loop(graph)


if __name__ == "__main__":
    main()
