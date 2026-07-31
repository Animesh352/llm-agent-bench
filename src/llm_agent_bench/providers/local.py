from __future__ import annotations

import re

from llm_agent_bench.models import AgentSpec, ModelResponse
from llm_agent_bench.orchestration.context import SharedContext
from llm_agent_bench.providers.base import ModelProvider


class LocalHeuristicProvider(ModelProvider):
    """Deterministic provider used for demos, tests, and CI without external API calls."""

    def generate(self, agent: AgentSpec, context: SharedContext) -> ModelResponse:
        prompt = context.task.prompt
        role = agent.role.lower()

        if "planner" in role:
            text = (
                "REASONING_SUMMARY: Identify the task type, then send to the solver.\n"
                "HANDOFF: solver\n"
                "CONFIDENCE: 0.80"
            )
        elif "reviewer" in role:
            answer = context.latest_final_answer() or self._answer(prompt)
            text = (
                f"REASONING_SUMMARY: Reviewed prior work for task {context.task.id}.\n"
                f"FINAL: {answer}\n"
                "CONFIDENCE: 0.86"
            )
        else:
            answer = self._answer(prompt)
            text = (
                f"REASONING_SUMMARY: Solved using local deterministic heuristics.\n"
                f"FINAL: {answer}\n"
                "HANDOFF: reviewer\n"
                "CONFIDENCE: 0.74"
            )

        return ModelResponse(text=text, model=agent.model, usage={"prompt_chars": len(prompt)})

    def _answer(self, prompt: str) -> str:
        numbers = [int(value) for value in re.findall(r"(?<!\d)-?\d+", prompt)]
        if "+" in prompt and len(numbers) >= 2:
            return str(sum(numbers[:2]))
        if "capital of france" in prompt.lower():
            return "Paris"
        if "invoice" in prompt.lower() and "overdue" in prompt.lower():
            return "payment, invoice, sync"
        return "insufficient information"

