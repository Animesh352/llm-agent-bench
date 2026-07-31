import unittest

from llm_agent_bench.models import BenchmarkTask
from llm_agent_bench.orchestration.workflow import CollaborativeWorkflow
from llm_agent_bench.providers.local import LocalHeuristicProvider


class WorkflowTest(unittest.TestCase):
    def test_workflow_routes_between_agents_and_returns_final_answer(self) -> None:
        workflow = CollaborativeWorkflow(
            agents=CollaborativeWorkflow.default_agents(),
            provider=LocalHeuristicProvider(),
        )
        task = BenchmarkTask(
            id="math-001",
            prompt="What is 17 + 25?",
            expected_answer="42",
            metric="numeric_match",
        )

        run = workflow.run(task)

        self.assertEqual(run.final_answer, "42")
        self.assertEqual([turn.agent_name for turn in run.turns], ["planner", "solver", "reviewer"])


if __name__ == "__main__":
    unittest.main()
