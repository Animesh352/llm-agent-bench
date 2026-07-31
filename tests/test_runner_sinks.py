import unittest

from llm_agent_bench.benchmark.runner import BenchmarkRunner
from llm_agent_bench.models import BenchmarkTask
from llm_agent_bench.orchestration.workflow import CollaborativeWorkflow
from llm_agent_bench.providers.local import LocalHeuristicProvider


class InMemorySink:
    def __init__(self) -> None:
        self.reports = []

    def record_report(self, report):
        self.reports.append(report)


class RunnerSinksTest(unittest.TestCase):
    def test_runner_records_report_to_sink(self) -> None:
        sink = InMemorySink()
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

        report = BenchmarkRunner(workflow, provider_name="local", model_name="local", sinks=[sink]).run([task])

        self.assertEqual(report["summary"]["average_score"], 1.0)
        self.assertEqual(len(sink.reports), 1)
        self.assertEqual(sink.reports[0]["experiment"]["provider"], "local")


if __name__ == "__main__":
    unittest.main()

