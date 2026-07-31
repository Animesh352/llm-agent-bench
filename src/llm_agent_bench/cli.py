from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

from llm_agent_bench.benchmark.runner import BenchmarkRunner
from llm_agent_bench.benchmark.tasks import load_tasks
from llm_agent_bench.orchestration.workflow import CollaborativeWorkflow
from llm_agent_bench.providers.local import LocalHeuristicProvider


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run collaborative AI benchmarks.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a benchmark task file.")
    run_parser.add_argument("--tasks", required=True, help="Path to JSONL benchmark tasks.")
    run_parser.add_argument(
        "--provider",
        choices=["local", "anthropic", "openai"],
        default="local",
        help="Model provider. 'local' is deterministic and requires no API keys.",
    )
    run_parser.add_argument(
        "--model",
        default="local-heuristic",
        help="Model identifier. For Anthropic use e.g. claude-sonnet-4-6. For OpenAI use e.g. gpt-4o.",
    )
    run_parser.add_argument(
        "--runtime",
        choices=["simple", "langgraph"],
        default="simple",
        help="Workflow runtime to use.",
    )
    run_parser.add_argument(
        "--persist-postgres",
        action="store_true",
        help="Persist benchmark runs to Postgres using DATABASE_URL.",
    )
    run_parser.add_argument(
        "--log-mlflow",
        action="store_true",
        help="Log benchmark metrics and report artifact to MLflow.",
    )
    run_parser.add_argument("--indent", type=int, default=2, help="JSON output indentation.")

    args = parser.parse_args(argv)
    if args.command == "run":
        if args.provider == "anthropic":
            from llm_agent_bench.providers.anthropic_provider import AnthropicProvider
            provider = AnthropicProvider()
        elif args.provider == "openai":
            from llm_agent_bench.providers.openai_provider import OpenAIProvider
            provider = OpenAIProvider()
        else:
            provider = LocalHeuristicProvider()
        agents = CollaborativeWorkflow.default_agents(model=args.model)
        if args.runtime == "langgraph":
            from llm_agent_bench.orchestration.langgraph_workflow import LangGraphWorkflow

            workflow = LangGraphWorkflow(agents=agents, provider=provider)
        else:
            workflow = CollaborativeWorkflow(agents=agents, provider=provider)

        sinks = []
        if args.persist_postgres:
            database_url = os.getenv("DATABASE_URL")
            if not database_url:
                parser.error("--persist-postgres requires DATABASE_URL")
            from llm_agent_bench.persistence.postgres import PostgresBenchmarkRepository

            repository = PostgresBenchmarkRepository(database_url)
            repository.initialize()
            sinks.append(repository)

        if args.log_mlflow:
            from llm_agent_bench.observability.mlflow_logger import MLflowBenchmarkLogger

            sinks.append(
                MLflowBenchmarkLogger(
                    experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "llm-agent-bench"),
                    tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
                )
            )

        report = BenchmarkRunner(
            workflow,
            provider_name=args.provider,
            model_name=args.model,
            sinks=sinks,
        ).run(load_tasks(args.tasks))
        print(json.dumps(report, indent=args.indent))
        for sink in sinks:
            close = getattr(sink, "close", None)
            if close:
                close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
