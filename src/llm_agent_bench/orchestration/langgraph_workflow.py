from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TypedDict

from llm_agent_bench.models import AgentSpec, AgentTurn, BenchmarkTask, WorkflowRun
from llm_agent_bench.orchestration.agent import Agent
from llm_agent_bench.orchestration.context import SharedContext
from llm_agent_bench.orchestration.router import HandoffRouter
from llm_agent_bench.providers.base import ModelProvider


class LangGraphState(TypedDict):
    task: BenchmarkTask
    turns: list[AgentTurn]
    blackboard: dict[str, Any]
    final_answer: str
    next_agent: str | None
    turn_count: int


class LangGraphWorkflow:
    """LangGraph-backed workflow runtime.

    This mirrors CollaborativeWorkflow but delegates routing/state transitions to LangGraph.
    The import is lazy so the default local demo can run without installing LangGraph.
    """

    def __init__(
        self,
        agents: Iterable[AgentSpec],
        provider: ModelProvider,
        router: HandoffRouter | None = None,
        max_turns: int = 6,
    ) -> None:
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError as exc:
            raise RuntimeError("Install LangGraph support with: pip install '.[langgraph]'") from exc

        self.agents = {spec.name: Agent(spec, provider) for spec in agents}
        if not self.agents:
            raise ValueError("LangGraphWorkflow requires at least one agent")

        self.router = router or HandoffRouter(list(self.agents.keys()))
        self.max_turns = max_turns
        self._end_key = "__end__"

        builder = StateGraph(LangGraphState)
        for agent_name, agent in self.agents.items():
            builder.add_node(agent_name, self._build_agent_node(agent_name, agent))

        builder.add_edge(START, self.router.first_agent())
        route_map = {agent_name: agent_name for agent_name in self.agents}
        route_map[self._end_key] = END
        for agent_name in self.agents:
            builder.add_conditional_edges(agent_name, self._route_next, route_map)

        self.graph = builder.compile()

    def run(self, task: BenchmarkTask) -> WorkflowRun:
        state = self.graph.invoke(
            {
                "task": task,
                "turns": [],
                "blackboard": {},
                "final_answer": "",
                "next_agent": self.router.first_agent(),
                "turn_count": 0,
            },
            {"recursion_limit": self.max_turns + 2},
        )
        turns = list(state.get("turns", []))
        return WorkflowRun(
            task_id=task.id,
            final_answer=str(state.get("final_answer") or ""),
            turns=turns,
            metadata={
                "runtime": "langgraph",
                "max_turns": self.max_turns,
                "turn_count": len(turns),
            },
        )

    def _build_agent_node(self, agent_name: str, agent: Agent):
        def run_agent(state: LangGraphState) -> dict[str, Any]:
            context = SharedContext(
                task=state["task"],
                blackboard=dict(state.get("blackboard", {})),
                turns=list(state.get("turns", [])),
            )
            turn = agent.act(context)
            context.add_turn(turn)
            next_agent = self.router.next_agent(
                current=agent_name,
                turn=turn,
                available_agents=set(self.agents.keys()),
            )
            return {
                "turns": list(context.turns),
                "blackboard": dict(context.blackboard),
                "final_answer": context.latest_final_answer() or "",
                "next_agent": next_agent,
                "turn_count": int(state.get("turn_count", 0)) + 1,
            }

        return run_agent

    def _route_next(self, state: LangGraphState) -> str:
        if int(state.get("turn_count", 0)) >= self.max_turns:
            return self._end_key
        next_agent = state.get("next_agent")
        if next_agent in self.agents:
            return str(next_agent)
        return self._end_key

