from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from llm_agent_bench.models import BenchmarkTask


def load_tasks(path: str | Path) -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            try:
                tasks.append(
                    BenchmarkTask(
                        id=record["id"],
                        prompt=record["prompt"],
                        expected_answer=record["expected_answer"],
                        metric=record.get("metric", "exact_match"),
                        metadata=record.get("metadata", {}),
                    )
                )
            except KeyError as exc:
                raise ValueError(f"Missing required task field on line {line_number}: {exc}") from exc
    return tasks


def dump_tasks(tasks: Iterable[BenchmarkTask]) -> str:
    return "\n".join(
        json.dumps(
            {
                "id": task.id,
                "prompt": task.prompt,
                "expected_answer": task.expected_answer,
                "metric": task.metric,
                "metadata": task.metadata,
            },
            sort_keys=True,
        )
        for task in tasks
    )

