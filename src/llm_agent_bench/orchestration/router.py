from __future__ import annotations

from llm_agent_bench.models import AgentTurn


class HandoffRouter:
    def __init__(self, default_sequence: list[str]) -> None:
        if not default_sequence:
            raise ValueError("default_sequence must include at least one agent")
        self.default_sequence = default_sequence

    def first_agent(self) -> str:
        return self.default_sequence[0]

    def next_agent(self, current: str, turn: AgentTurn, available_agents: set[str]) -> str | None:
        if turn.handoff_to and turn.handoff_to in available_agents:
            return turn.handoff_to
        if turn.final_answer and not turn.handoff_to:
            return None

        try:
            index = self.default_sequence.index(current)
        except ValueError:
            return None

        next_index = index + 1
        if next_index >= len(self.default_sequence):
            return None
        return self.default_sequence[next_index]

