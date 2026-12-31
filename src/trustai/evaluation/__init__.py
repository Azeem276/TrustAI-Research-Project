"""Evaluation: adjudication, metrics, statistics and reporting."""

from __future__ import annotations

from trustai.evaluation.evaluator import Evaluator
from trustai.evaluation.metrics import compute_metrics, metrics_by_category
from trustai.evaluation.statistical import compare_arms, wilson_interval

__all__ = [
    "Evaluator",
    "compare_arms",
    "compute_metrics",
    "metrics_by_category",
    "wilson_interval",
]
