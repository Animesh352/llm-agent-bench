from __future__ import annotations

import os
from typing import Any, Literal

from llm_agent_bench.benchmark.runner import BenchmarkRunner
from llm_agent_bench.models import BenchmarkTask
from llm_agent_bench.orchestration.workflow import CollaborativeWorkflow
from llm_agent_bench.providers.local import LocalHeuristicProvider


def create_app():
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise RuntimeError("Install API support with: pip install '.[api]'") from exc

    class TaskRequest(BaseModel):
        id: str
        prompt: str
        expected_answer: str
        metric: str = "exact_match"
        metadata: dict[str, Any] = Field(default_factory=dict)

    class BenchmarkRequest(BaseModel):
        tasks: list[TaskRequest]
        provider: Literal["local"] = "local"
        model: str = "local-heuristic"
        runtime: Literal["simple", "langgraph"] = "langgraph"
        persist: bool = False
        log_mlflow: bool = False

    app = FastAPI(
        title="Collaborative AI Benchmarking API",
        version="0.1.0",
        description="Run and compare multi-agent LLM workflows across benchmark tasks.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/benchmarks/run")
    def run_benchmark(request: BenchmarkRequest) -> dict[str, Any]:
        provider = LocalHeuristicProvider()
        workflow = _build_workflow(request.runtime, provider, request.model)
        sinks = []

        if request.persist:
            database_url = os.getenv("DATABASE_URL")
            if not database_url:
                raise HTTPException(status_code=400, detail="DATABASE_URL is required when persist=true")
            from llm_agent_bench.persistence.postgres import PostgresBenchmarkRepository

            repository = PostgresBenchmarkRepository(database_url)
            repository.initialize()
            sinks.append(repository)

        if request.log_mlflow:
            from llm_agent_bench.observability.mlflow_logger import MLflowBenchmarkLogger

            sinks.append(
                MLflowBenchmarkLogger(
                    experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "llm-agent-bench"),
                    tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
                )
            )

        tasks = [
            BenchmarkTask(
                id=task.id,
                prompt=task.prompt,
                expected_answer=task.expected_answer,
                metric=task.metric,
                metadata=task.metadata,
            )
            for task in request.tasks
        ]
        return BenchmarkRunner(
            workflow=workflow,
            provider_name=request.provider,
            model_name=request.model,
            sinks=sinks,
        ).run(tasks)

    return app


def _build_workflow(runtime: str, provider: LocalHeuristicProvider, model: str):
    agents = CollaborativeWorkflow.default_agents(model=model)
    if runtime == "simple":
        return CollaborativeWorkflow(agents=agents, provider=provider)
    if runtime == "langgraph":
        from llm_agent_bench.orchestration.langgraph_workflow import LangGraphWorkflow

        return LangGraphWorkflow(agents=agents, provider=provider)
    raise ValueError(f"Unsupported workflow runtime: {runtime}")


app = create_app()

