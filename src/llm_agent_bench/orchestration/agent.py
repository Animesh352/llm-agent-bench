from __future__ import annotations

import re

from llm_agent_bench.models import AgentSpec, AgentTurn
from llm_agent_bench.orchestration.context import SharedContext
from llm_agent_bench.providers.base import ModelProvider


class Agent:
    def __init__(self, spec: AgentSpec, provider: ModelProvider) -> None:
        self.spec = spec
        self.provider = provider

    def act(self, context: SharedContext) -> AgentTurn:
        response = self.provider.generate(self.spec, context)
        return AgentTurn(
            agent_name=self.spec.name,
            role=self.spec.role,
            output=response.text,
            confidence=_extract_confidence(response.text),
            handoff_to=_extract_tag(response.text, "HANDOFF"),
            final_answer=_extract_tag(response.text, "FINAL"),
        )


def _extract_tag(text: str, tag: str) -> str | None:
    match = re.search(rf"^{tag}:\s*(.+)$", text, flags=re.IGNORECASE | re.MULTILINE)
    if not match:
        return None
    value = match.group(1).strip()
    return value or None


def _extract_confidence(text: str) -> float:
    value = _extract_tag(text, "CONFIDENCE")
    if value is None:
        return 0.0
    try:
        return max(0.0, min(1.0, float(value)))
    except ValueError:
        return 0.0

