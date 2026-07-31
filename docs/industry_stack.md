# Industry Stack Upgrade

This project now has a clear production-style architecture:

```mermaid
flowchart LR
    A["FastAPI Request"] --> B["Benchmark Runner"]
    B --> C["LangGraph Workflow"]
    C --> D["Planner Node"]
    D --> E["Solver Node"]
    E --> F["Reviewer Node"]
    F --> G["Scoring Engine"]
    G --> H["Benchmark Report"]
    H --> I["Postgres Persistence"]
    H --> J["MLflow Experiment"]
```

## Why These Tools

LangGraph solves the orchestration problem. It represents the workflow as state, nodes, and edges, which is the right abstraction for planner-solver-reviewer loops, dynamic handoffs, retries, and future human review.

FastAPI solves the product integration problem. It exposes benchmark execution as an HTTP API so a dashboard, CI job, or internal platform can trigger evaluations.

Postgres solves the auditability problem. It stores benchmark runs and task-level traces so teams can inspect regressions and compare historical performance.

MLflow solves the experiment tracking problem. It records provider/model parameters, benchmark metrics, and full JSON reports for comparing workflow versions.

## Workflow Creation

The LangGraph workflow is implemented in:

```text
src/collab_ai_bench/orchestration/langgraph_workflow.py
```

The workflow state contains:

- benchmark task
- prior agent turns
- shared blackboard
- final answer
- next agent
- turn count

Each agent is a LangGraph node. After a node runs, a conditional edge reads `next_agent` and routes execution to the next node or terminates the workflow.

## API Entry Point

The FastAPI app is implemented in:

```text
src/collab_ai_bench/api/app.py
```

Main endpoint:

```text
POST /benchmarks/run
```

Request options:

- `runtime`: `simple` or `langgraph`
- `persist`: save the benchmark report to Postgres
- `log_mlflow`: log metrics and report artifacts to MLflow

## Persistence

Postgres persistence is implemented in:

```text
src/collab_ai_bench/persistence/postgres.py
```

Tables:

- `benchmark_runs`: one row per benchmark execution
- `benchmark_records`: one row per task result and trace

## Experiment Tracking

MLflow logging is implemented in:

```text
src/collab_ai_bench/observability/mlflow_logger.py
```

It logs:

- provider
- model
- task count
- average score
- task-level scores
- full benchmark report as an artifact

