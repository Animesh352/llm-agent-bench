from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any


class MLflowBenchmarkLogger:
    """Logs benchmark summaries and task traces to MLflow."""

    def __init__(
        self,
        experiment_name: str = "llm-agent-bench",
        tracking_uri: str | None = None,
    ) -> None:
        try:
            import mlflow
        except ImportError as exc:
            raise RuntimeError("Install MLflow support with: pip install '.[mlflow]'") from exc

        self.mlflow = mlflow
        if tracking_uri:
            self.mlflow.set_tracking_uri(tracking_uri)
        self.mlflow.set_experiment(experiment_name)

    def record_report(self, report: dict[str, Any]) -> None:
        experiment = report.get("experiment", {})
        summary = report.get("summary", {})
        records = report.get("records", [])

        with self.mlflow.start_run(run_name=f"{experiment.get('provider')}-{experiment.get('model')}"):
            self.mlflow.log_params(
                {
                    "provider": str(experiment.get("provider", "unknown")),
                    "model": str(experiment.get("model", "unknown")),
                    "task_count": int(summary.get("task_count", 0)),
                }
            )
            self.mlflow.log_metric("average_score", float(summary.get("average_score", 0.0)))

            for index, record in enumerate(records):
                score = record.get("score", {})
                self.mlflow.log_metric(
                    f"task_score_{record.get('task', {}).get('id', index)}",
                    float(score.get("score", 0.0)),
                    step=index,
                )

            with tempfile.TemporaryDirectory() as directory:
                report_path = Path(directory) / "benchmark_report.json"
                report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                self.mlflow.log_artifact(str(report_path))

