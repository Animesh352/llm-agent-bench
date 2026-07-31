from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchmarkTask:
    id: str
    prompt: str
    expected_answer: str
    metric: str = "exact_match"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentSpec:
    name: str
    role: str
    instructions: str
    model: str = "local-heuristic"
    temperature: float = 0.0


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentTurn:
    agent_name: str
    role: str
    output: str
    confidence: float
    handoff_to: str | None = None
    final_answer: str | None = None


@dataclass(frozen=True)
class WorkflowRun:
    task_id: str
    final_answer: str
    turns: list[AgentTurn]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoreResult:
    task_id: str
    metric: str
    score: float
    prediction: str
    expected: str
    details: dict[str, Any] = field(default_factory=dict)

