from __future__ import annotations

import re

from llm_agent_bench.models import BenchmarkTask, ScoreResult


def score_task(task: BenchmarkTask, prediction: str) -> ScoreResult:
    metric = task.metric
    if metric == "exact_match":
        score, details = exact_match(prediction, task.expected_answer)
    elif metric == "numeric_match":
        score, details = numeric_match(prediction, task.expected_answer)
    elif metric == "keyword_coverage":
        score, details = keyword_coverage(prediction, task.expected_answer)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    return ScoreResult(
        task_id=task.id,
        metric=metric,
        score=score,
        prediction=prediction,
        expected=task.expected_answer,
        details=details,
    )


def exact_match(prediction: str, expected: str) -> tuple[float, dict[str, str]]:
    normalized_prediction = _normalize(prediction)
    normalized_expected = _normalize(expected)
    return (
        1.0 if normalized_prediction == normalized_expected else 0.0,
        {"normalized_prediction": normalized_prediction, "normalized_expected": normalized_expected},
    )


def numeric_match(prediction: str, expected: str) -> tuple[float, dict[str, str | None]]:
    prediction_number = _first_number(prediction)
    expected_number = _first_number(expected)
    score = 1.0 if prediction_number is not None and prediction_number == expected_number else 0.0
    return score, {"prediction_number": prediction_number, "expected_number": expected_number}


def keyword_coverage(prediction: str, expected: str) -> tuple[float, dict[str, object]]:
    expected_keywords = [_normalize(value) for value in re.split(r"[,;]", expected) if value.strip()]
    prediction_text = _normalize(prediction)
    matched = [keyword for keyword in expected_keywords if keyword in prediction_text]
    score = len(matched) / len(expected_keywords) if expected_keywords else 0.0
    return score, {"matched": matched, "expected_keywords": expected_keywords}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _first_number(text: str) -> str | None:
    match = re.search(r"(?<!\d)-?\d+(?:\.\d+)?", text)
    return match.group(0) if match else None

