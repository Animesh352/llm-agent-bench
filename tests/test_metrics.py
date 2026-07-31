import unittest

from llm_agent_bench.benchmark.metrics import score_task
from llm_agent_bench.models import BenchmarkTask


class MetricsTest(unittest.TestCase):
    def test_exact_match_normalizes_whitespace_and_case(self) -> None:
        task = BenchmarkTask(id="t1", prompt="", expected_answer="Paris", metric="exact_match")

        result = score_task(task, "  paris  ")

        self.assertEqual(result.score, 1.0)

    def test_numeric_match_extracts_first_number(self) -> None:
        task = BenchmarkTask(id="t1", prompt="", expected_answer="42", metric="numeric_match")

        result = score_task(task, "FINAL: 42")

        self.assertEqual(result.score, 1.0)

    def test_keyword_coverage_scores_partial_credit(self) -> None:
        task = BenchmarkTask(
            id="t1",
            prompt="",
            expected_answer="payment, invoice, sync",
            metric="keyword_coverage",
        )

        result = score_task(task, "Check payment and invoice states.")

        self.assertEqual(result.score, 2 / 3)


if __name__ == "__main__":
    unittest.main()
