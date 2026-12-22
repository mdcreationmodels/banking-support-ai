"""Tests verifying the LLMOps evaluation suite passes quality thresholds."""

from __future__ import annotations

from banking_ai.evaluation import EVAL_CASES, run_evaluation


def test_evaluation_suite_thresholds() -> None:
    summary = run_evaluation(cases=EVAL_CASES, provider_mode="local")
    assert summary.total_cases == len(EVAL_CASES)
    assert summary.classification_accuracy >= 95.0
    assert summary.macro_f1 >= 95.0
    assert summary.routing_success_rate >= 95.0
    assert summary.avg_format_score >= 95.0
    assert summary.db_integrity_rate == 100.0
    assert summary.overall_qa_score >= 95.0
