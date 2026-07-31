from __future__ import annotations

from llm_agent_bench.models import AgentSpec, ModelResponse
from llm_agent_bench.orchestration.context import SharedContext
from llm_agent_bench.providers.base import ModelProvider


class OpenAIProvider(ModelProvider):
    """OpenAI provider adapter.

    The dependency is imported lazily so local tests do not require network SDKs.
    """

    def __init__(self, client: object | None = None) -> None:
        if client is not None:
            self.client = client
            return
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install OpenAI support with: pip install '.[openai]'") from exc
        self.client = OpenAI()

    def generate(self, agent: AgentSpec, context: SharedContext) -> ModelResponse:
        response = self.client.chat.completions.create(
            model=agent.model,
            temperature=agent.temperature,
            messages=[
                {"role": "system", "content": agent.instructions},
                {"role": "user", "content": context.render_for_model()},
            ],
        )
        text = response.choices[0].message.content or ""
        return ModelResponse(text=text, model=agent.model, usage={})

