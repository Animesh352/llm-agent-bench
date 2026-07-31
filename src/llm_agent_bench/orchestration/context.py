from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_agent_bench.models import AgentTurn, BenchmarkTask


@dataclass
class SharedContext:
    task: BenchmarkTask
    blackboard: dict[str, Any] = field(default_factory=dict)
    turns: list[AgentTurn] = field(default_factory=list)

    def add_turn(self, turn: AgentTurn) -> None:
        self.turns.append(turn)
        if turn.final_answer:
            self.blackboard["latest_final_answer"] = turn.final_answer

    def latest_final_answer(self) -> str | None:
        value = self.blackboard.get("latest_final_answer")
        return str(value) if value is not None else None

    def render_for_model(self) -> str:
        history = "\n\n".join(
            f"{turn.agent_name} ({turn.role}):\n{turn.output}" for turn in self.turns
        )
        return (
            f"Task ID: {self.task.id}\n"
            f"Task: {self.task.prompt}\n"
            f"Metadata: {self.task.metadata}\n\n"
            f"Shared blackboard: {self.blackboard}\n\n"
            f"Prior turns:\n{history or 'None'}\n\n"
            "Respond using optional tags: REASONING_SUMMARY, HANDOFF, FINAL, CONFIDENCE."
        )

