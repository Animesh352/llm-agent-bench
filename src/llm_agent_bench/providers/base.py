from __future__ import annotations

from abc import ABC, abstractmethod

from llm_agent_bench.models import AgentSpec, ModelResponse
from llm_agent_bench.orchestration.context import SharedContext


class ModelProvider(ABC):
    """Provider interface implemented by local, OpenAI, Anthropic, or internal LLM backends."""

    @abstractmethod
    def generate(self, agent: AgentSpec, context: SharedContext) -> ModelResponse:
        raise NotImplementedError

