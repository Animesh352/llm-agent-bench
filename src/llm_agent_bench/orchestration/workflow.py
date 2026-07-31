from __future__ import annotations

from collections.abc import Iterable

from llm_agent_bench.models import AgentSpec, BenchmarkTask, WorkflowRun
from llm_agent_bench.orchestration.agent import Agent
from llm_agent_bench.orchestration.context import SharedContext
from llm_agent_bench.orchestration.router import HandoffRouter
from llm_agent_bench.providers.base import ModelProvider


class CollaborativeWorkflow:
    def __init__(
        self,
        agents: Iterable[AgentSpec],
        provider: ModelProvider,
        router: HandoffRouter | None = None,
        max_turns: int = 6,
    ) -> None:
        self.agents = {spec.name: Agent(spec, provider) for spec in agents}
        if not self.agents:
            raise ValueError("CollaborativeWorkflow requires at least one agent")
        self.router = router or HandoffRouter(list(self.agents.keys()))
        self.max_turns = max_turns

    def run(self, task: BenchmarkTask) -> WorkflowRun:
        context = SharedContext(task=task)
        current_agent_name = self.router.first_agent()

        for _ in range(self.max_turns):
            agent = self.agents[current_agent_name]
            turn = agent.act(context)
            context.add_turn(turn)

            next_agent_name = self.router.next_agent(
                current=current_agent_name,
                turn=turn,
                available_agents=set(self.agents.keys()),
            )
            if next_agent_name is None:
                break
            current_agent_name = next_agent_name

        return WorkflowRun(
            task_id=task.id,
            final_answer=context.latest_final_answer() or "",
            turns=list(context.turns),
            metadata={"max_turns": self.max_turns, "turn_count": len(context.turns)},
        )

    @staticmethod
    def default_agents(model: str = "local-heuristic") -> list[AgentSpec]:
        return [
            AgentSpec(
                name="planner",
                role="Planner",
                model=model,
                instructions="Break the task into a concise plan and hand off to solver.",
            ),
            AgentSpec(
                name="solver",
                role="Solver",
                model=model,
                instructions="Solve the task. Provide FINAL when ready and hand off to reviewer.",
            ),
            AgentSpec(
                name="reviewer",
                role="Reviewer",
                model=model,
                instructions="Check the answer for correctness. Return FINAL with the best answer.",
            ),
        ]

