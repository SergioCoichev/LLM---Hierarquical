#!/usr/bin/env python3
"""Entry point — interactive CLI for the multi-agent system."""

from __future__ import annotations

import asyncio
import sys

from src.config import Settings
from src.core.knowledge_loader import KnowledgeLoader
from src.core.llm_client import LLMClient
from src.core.orchestrator import Orchestrator
from src.utils.logging_setup import setup_logging


def _print_separator() -> None:
    print("\n" + "=" * 72)


def _print_banner() -> None:
    print(
        r"""
 ╔══════════════════════════════════════════════════════════════╗
 ║        LLM Hierarchical Multi-Agent System                  ║
 ║  Domains: Finance · Credit Risk · Market Risk · Football    ║
 ╚══════════════════════════════════════════════════════════════╝
"""
    )


async def interactive_loop(orchestrator: Orchestrator) -> None:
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
            result = await orchestrator.ask(question)
        except Exception as exc:
            print(f"❌ Erro: {exc}")
            continue

        print("📝 Resposta Final:\n")
        print(result.final_answer)

        if result.agent_responses:
            _print_separator()
            print(f"\n📊 Agentes consultados: {len(result.agent_responses)}")
            for resp in result.agent_responses:
                print(f"   • {resp.domain.value} (confiança: {resp.confidence:.0%}, fontes: {', '.join(resp.sources)})")

        if result.metadata:
            print(f"\n📂 Fontes: {result.metadata.get('sources', 'N/A')}")

        _print_separator()
        print()


async def single_question(orchestrator: Orchestrator, question: str) -> None:
    """Answer a single question and exit."""
    result = await orchestrator.ask(question)
    print(result.final_answer)

    if result.agent_responses:
        print(f"\n--- Agentes: {', '.join(r.domain.value for r in result.agent_responses)} ---")
    if result.metadata:
        print(f"Fontes: {result.metadata.get('sources', 'N/A')}")


def main() -> None:
    """Bootstrap and run the application."""
    settings = Settings()
    settings.validate()

    setup_logging(settings.log_level)

    llm_client = LLMClient(
        api_key=settings.openai_api_key,
        model=settings.model,
        base_url=settings.openai_base_url,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
    )
    knowledge = KnowledgeLoader(settings.knowledge_dir)
    orchestrator = Orchestrator(llm_client, knowledge)

    # If a question is passed via CLI args, answer and exit.
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        asyncio.run(single_question(orchestrator, question))
    else:
        asyncio.run(interactive_loop(orchestrator))


if __name__ == "__main__":
    main()
