# Project Brief

## Title

Collaborative AI Benchmarking Platform

## Problem

Single-agent LLM systems often struggle with multi-step tasks because one prompt has to plan, solve, critique, and decide when it is done. In production, teams also need to compare models and prove whether multi-agent workflows improve reliability enough to justify the added latency and cost.

The specific product problem is evaluation: before a company ships an agentic workflow, it needs evidence that the workflow improves quality for real task categories. Without benchmark traces and scores, multi-agent systems become expensive black boxes.

## Solution

This project provides a reusable orchestration layer where specialized agents share context, hand off tasks, and produce traceable outputs. A benchmark runner then scores the final answer for each task and returns aggregate quality metrics.

## Primary User

The primary user is an AI platform engineer, applied AI engineer, or ML evaluation engineer who needs to compare:

- single-agent vs multi-agent workflows
- OpenAI vs Claude-style providers
- old prompts vs new prompts
- planner-solver vs planner-solver-reviewer architectures

## How Workflows Are Created

Workflows are created as Python objects:

1. Define agents with `AgentSpec`.
2. Attach a model provider such as `LocalHeuristicProvider`, `OpenAIProvider`, or `AnthropicProvider`.
3. Choose a router such as the default `HandoffRouter`.
4. Run benchmark tasks through `BenchmarkRunner`.

The current implementation uses explicit text tags such as `HANDOFF`, `FINAL`, and `CONFIDENCE` because they are simple to debug and work across model providers. A production version could replace this with JSON schema outputs or tool/function calling.

## Tooling Choice

This version intentionally uses a custom lightweight Python orchestration layer instead of hiding the logic inside a larger framework. That makes the agent handoff, shared context, and scoring system visible for learning and portfolio review.

The upgraded industry stack includes:

- LangGraph for robust workflow execution.
- FastAPI for exposing benchmark runs.
- Postgres for storing task sets, traces, and score history.
- OpenAI and Anthropic SDKs for model execution.
- MLflow for experiment tracking.

## Core Capabilities

- Planner, solver, and reviewer agent workflow.
- Explicit handoff tags for controlled routing.
- Shared context blackboard for memory across turns.
- Provider interface for local, OpenAI, Anthropic, or internal models.
- JSONL benchmark task format.
- Built-in exact, numeric, and keyword scoring.
- Per-task trace records for debugging and auditability.

## Industry Extensions

- Add latency and token-cost tracking by provider.
- Add LLM-as-judge scoring for subjective outputs.
- Build a dashboard over the FastAPI and Postgres layer.
- Add CI gates that block prompt changes when benchmark scores regress.
- Add experiment configs for comparing OpenAI and Claude models side by side.

## Resume Framing

Built a collaborative AI benchmarking platform for evaluating multi-agent reasoning workflows across OpenAI, Claude, and local model providers. Designed the agent orchestration layer, context-sharing mechanism, task handoff protocol, and benchmark scoring pipeline to compare model performance on multi-step reasoning tasks.
