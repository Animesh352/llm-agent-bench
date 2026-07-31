from __future__ import annotations

from llm_agent_bench.models import AgentSpec, ModelResponse
from llm_agent_bench.orchestration.context import SharedContext
from llm_agent_bench.providers.base import ModelProvider


class AnthropicProvider(ModelProvider):
    """Anthropic Claude provider adapter with lazy SDK import."""

    def __init__(self, client: object | None = None) -> None:
        if client is not None:
            self.client = client
            return
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("Install Anthropic support with: pip install '.[anthropic]'") from exc
        self.client = Anthropic()

    def generate(self, agent: AgentSpec, context: SharedContext) -> ModelResponse:
        response = self.client.messages.create(
            model=agent.model,
            temperature=agent.temperature,
            max_tokens=1200,
            system=agent.instructions,
            messages=[{"role": "user", "content": context.render_for_model()}],
        )
        text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
        return ModelResponse(text=text, model=agent.model, usage={})

