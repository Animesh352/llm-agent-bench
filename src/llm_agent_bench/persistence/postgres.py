from __future__ import annotations

import json
import uuid
from typing import Any


class PostgresBenchmarkRepository:
    """Durable storage for benchmark reports and task-level traces."""

    def __init__(self, database_url: str) -> None:
        try:
            from psycopg_pool import ConnectionPool
        except ImportError as exc:
            raise RuntimeError("Install Postgres support with: pip install '.[postgres]'") from exc

        self.pool = ConnectionPool(conninfo=database_url, min_size=1, max_size=5, open=True)

    def initialize(self) -> None:
        with self.pool.connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    id UUID PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    task_count INTEGER NOT NULL,
                    average_score DOUBLE PRECISION NOT NULL,
                    report JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_records (
                    id UUID PRIMARY KEY,
                    run_id UUID NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
                    task_id TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    score DOUBLE PRECISION NOT NULL,
                    record JSONB NOT NULL
                )
                """
            )

    def record_report(self, report: dict[str, Any]) -> None:
        run_id = uuid.uuid4()
        experiment = report.get("experiment", {})
        summary = report.get("summary", {})
        records = report.get("records", [])

        with self.pool.connection() as connection:
            connection.execute(
                """
                INSERT INTO benchmark_runs
                    (id, provider, model, task_count, average_score, report)
                VALUES
                    (%s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    run_id,
                    str(experiment.get("provider", "unknown")),
                    str(experiment.get("model", "unknown")),
                    int(summary.get("task_count", 0)),
                    float(summary.get("average_score", 0.0)),
                    json.dumps(report),
                ),
            )
            for record in records:
                score = record.get("score", {})
                task = record.get("task", {})
                connection.execute(
                    """
                    INSERT INTO benchmark_records
                        (id, run_id, task_id, metric, score, record)
                    VALUES
                        (%s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    (
                        uuid.uuid4(),
                        run_id,
                        str(task.get("id", "")),
                        str(score.get("metric", "")),
                        float(score.get("score", 0.0)),
                        json.dumps(record),
                    ),
                )

    def close(self) -> None:
        self.pool.close()

