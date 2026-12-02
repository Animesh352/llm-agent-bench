# LLM Agent Bench

A small Python harness for testing whether a planner, solver and reviewer workflow answers better than a single model call. It runs a workflow over a set of JSONL tasks, scores each answer and records every agent turn, so two configurations can be compared on the same tasks.

## Status

The orchestration, scoring, tracing and optional integrations work, and the tests run in CI. The built-in `local-heuristic` provider is a deterministic stub so the pipeline can run without API keys; its answers are hard-coded and say nothing about model quality. The example task file has 3 tasks. A comparison with a real model on a public benchmark has not been run yet.

## What It Includes

- Multi-agent orchestration with explicit handoffs between agents.
- Shared context between agents through a lightweight blackboard.
- Provider adapters for a local stub, OpenAI and Anthropic.
- Benchmark execution over JSONL task sets.
- Scoring by exact match, numeric match and keyword coverage.
- Per-turn traces with agent outputs, confidence and routing decisions.

## How Workflows Are Made

Workflows are defined in Python using agent specs, a provider, and a router.

```python
from llm_agent_bench import CollaborativeWorkflow, LocalHeuristicProvider

workflow = CollaborativeWorkflow(
    agents=CollaborativeWorkflow.default_agents(model="local-heuristic"),
    provider=LocalHeuristicProvider(),
)
```

The default workflow is:

```text
planner -> solver -> reviewer -> final answer -> scorer
```

Each agent returns structured tags:

```text
REASONING_SUMMARY: ...
HANDOFF: reviewer
FINAL: ...
CONFIDENCE: 0.82
```

The router reads `HANDOFF`, moves control to the next agent, and stores each turn in shared context. You can create a new workflow by changing the agent list, adding a custom router, or swapping the model provider.

## Architecture

```mermaid
flowchart LR
    A["Benchmark Tasks"] --> B["Workflow Orchestrator"]
    B --> C["Planner Agent"]
    C --> D["Solver Agent"]
    D --> E["Reviewer Agent"]
    E --> F["Final Answer"]
    F --> G["Scoring Engine"]
    G --> H["Run Report"]
    B <--> I["Shared Context"]
    C --> J["Provider Adapter"]
    D --> J
    E --> J
    J --> K["Local / OpenAI / Anthropic"]
```

## Quick Start

Run the demo benchmark locally:

```bash
python3 -m llm_agent_bench.cli run --tasks examples/reasoning_tasks.jsonl --provider local --model local-heuristic
```

If running directly from the repository without installing:

```bash
PYTHONPATH=src python3 -m llm_agent_bench.cli run --tasks examples/reasoning_tasks.jsonl --provider local --model local-heuristic
```

Run tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

## Task Format

Tasks are JSONL records:

```json
{"id":"math-001","prompt":"What is 17 + 25?","expected_answer":"42","metric":"numeric_match","metadata":{"skill":"arithmetic"}}
```

Supported built-in metrics:

- `exact_match`
- `numeric_match`
- `keyword_coverage`

## Using Real Models

Install the relevant optional dependency:

```bash
pip install ".[openai]"
pip install ".[anthropic]"
```

Set credentials:

```bash
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
```

Then configure providers in code using `OpenAIProvider` or `AnthropicProvider`.

## Optional Integrations

The core package has no dependencies. LangGraph, FastAPI, Postgres and MLflow support is optional. Install it all with:

```bash
pip install ".[industry]"
```

Start local Postgres and MLflow:

```bash
docker compose -f infra/docker-compose.yml up
```

Export local service settings:

```bash
export DATABASE_URL=postgresql://collab:collab@localhost:5432/llm_agent_bench
export MLFLOW_TRACKING_URI=http://localhost:5000
export MLFLOW_EXPERIMENT_NAME=llm-agent-bench
```

Run the benchmark with LangGraph:

```bash
PYTHONPATH=src python3 -m llm_agent_bench.cli run \
  --tasks examples/reasoning_tasks.jsonl \
  --provider local \
  --model local-heuristic \
  --runtime langgraph
```

Persist to Postgres and log to MLflow:

```bash
PYTHONPATH=src python3 -m llm_agent_bench.cli run \
  --tasks examples/reasoning_tasks.jsonl \
  --provider local \
  --model local-heuristic \
  --runtime langgraph \
  --persist-postgres \
  --log-mlflow
```

Start the API:

```bash
PYTHONPATH=src uvicorn llm_agent_bench.api.app:app --reload
```

Then call `POST /benchmarks/run` with tasks, `runtime=langgraph`, and optional `persist=true` / `log_mlflow=true`.

### What each integration does

- LangGraph owns agent state, nodes, edges, and runtime routing.
- FastAPI owns external access to benchmark execution.
- Postgres owns durable benchmark reports and per-task traces.
- MLflow owns experiment metrics, parameters, and report artifacts.
- The provider adapters own calls to local/OpenAI/Anthropic models.

## Next Steps

- Run single-call vs planner-solver-reviewer on a public set (for example a few hundred GSM8K problems) with one real model, and report accuracy, latency and cost.
- Add latency and token-cost tracking by provider.

See [docs/industry_stack.md](docs/industry_stack.md) for the optional integrations in more detail.
