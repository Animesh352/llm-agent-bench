from __future__ import annotations

from dataclasses import asdict
from statistics import mean
from typing import Any, Protocol

from llm_agent_bench.benchmark.metrics import score_task
from llm_agent_bench.models import BenchmarkTask
from llm_agent_bench.orchestration.workflow import CollaborativeWorkflow


class BenchmarkSink(Protocol):
    def record_report(self, report: dict[str, Any]) -> None:
        ...


class BenchmarkRunner:
    def __init__(
        self,
        workflow: CollaborativeWorkflow,
        provider_name: str = "unknown",
        model_name: str = "unknown",
        sinks: list[BenchmarkSink] | None = None,
    ) -> None:
        self.workflow = workflow
        self.provider_name = provider_name
        self.model_name = model_name
        self.sinks = sinks or []

    def run(self, tasks: list[BenchmarkTask]) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        for task in tasks:
            workflow_run = self.workflow.run(task)
            score = score_task(task, workflow_run.final_answer)
            records.append(
                {
                    "task": asdict(task),
                    "run": asdict(workflow_run),
                    "score": asdict(score),
                }
            )

        scores = [record["score"]["score"] for record in records]
        report = {
            "experiment": {
                "provider": self.provider_name,
                "model": self.model_name,
            },
            "summary": {
                "task_count": len(records),
                "average_score": mean(scores) if scores else 0.0,
            },
            "records": records,
        }
        for sink in self.sinks:
            sink.record_report(report)
        return report
