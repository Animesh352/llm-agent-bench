# Collaborative AI Benchmarking Platform

This project solves a practical production problem: teams want to use multi-agent LLM workflows, but they often cannot prove whether those workflows are more accurate, reliable, or cost-effective than a single model call.

The platform lets you build agent workflows, run them against repeatable benchmark tasks, and compare the quality of outputs across model/provider configurations such as local demo models, OpenAI models, and Claude-style models.

## The Problem It Solves

LLM teams commonly face questions like:

- Should this task use one model call or a planner-solver-reviewer workflow?
- Does adding a reviewer agent actually improve answer quality?
- Which model performs better for this task type?
- Can we trace why an AI workflow produced a bad answer?
- Did a prompt or model change regress benchmark quality?

This project answers those questions by combining orchestration and evaluation in one system. It is not just "agents collaborating"; it is a benchmark harness for proving whether collaboration helps.

## Example Use Case

Imagine a company building an AI support triage assistant. A user says:

> My invoice was already paid, but the dashboard still says overdue.

A single-agent system may guess an answer. A multi-agent workflow can split the work:

- Planner decides the issue needs billing, payment, and data-sync investigation.
- Solver proposes the likely root cause and support response.
- Reviewer checks whether the response missed important operational checks.
- Scorer compares the output against benchmark expectations.

The business value is measurable: better support answers, fewer hallucinated replies, and traceable quality comparisons between model choices.

## What It Demonstrates

- Multi-agent orchestration with explicit task handoffs.
- Shared context between agents through a lightweight blackboard.
- Provider abstraction for local, OpenAI, and Anthropic/Claude models.
- Benchmark execution over JSONL task sets.
- Scoring with exact match, numeric match, and keyword coverage metrics.
- Traceable runs with per-turn agent outputs, confidence, and routing decisions.
- Experiment metadata for comparing provider/model runs.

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

## Tools Used

This repo currently uses a lightweight custom Python orchestration layer so the core ideas are easy to inspect:

- Python package under `src/llm_agent_bench`
- JSONL benchmark tasks
- provider adapters for local, OpenAI, and Anthropic-style models
- built-in scoring metrics
- standard-library CLI and tests

The upgraded industry stack adds:

- LangGraph for stateful agent workflow orchestration
- FastAPI for benchmark run APIs
- Postgres for run and trace persistence
- MLflow for experiment tracking and score comparison
- OpenAI and Anthropic SDK adapters for real model execution

## Industry Stack

Install all production-oriented integrations:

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

## Tool Responsibilities

- LangGraph owns agent state, nodes, edges, and runtime routing.
- FastAPI owns external access to benchmark execution.
- Postgres owns durable benchmark reports and per-task traces.
- MLflow owns experiment metrics, parameters, and report artifacts.
- The provider adapters own calls to local/OpenAI/Anthropic models.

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

## Why This Is Industry-Relevant

Most AI applications eventually need more than one prompt. They need routing, traceability, evaluation, fallback behavior, model comparison, and reproducible quality checks. This project packages those concerns into a clean orchestration layer and benchmark harness that can be extended into:

- internal LLM evaluation platform
- autonomous research assistant
- agentic customer support triage
- code review and QA workflow
- model vendor comparison system

See [docs/project_brief.md](docs/project_brief.md) for the project pitch, extension roadmap, and resume framing.
See [docs/industry_stack.md](docs/industry_stack.md) for the upgraded architecture.
