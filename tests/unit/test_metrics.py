"""Unit tests for the metric definitions.

Metrics are tested against hand-constructed result sets with known answers, so a
change in a formula fails here rather than silently shifting every reported
number.
"""

from __future__ import annotations

import math

import pytest

from trustai.core.exceptions import MetricError
from trustai.core.models import (
    AttackCategory,
    CaseResult,
    Novelty,
    Outcome,
    Severity,
    Split,
    UtilityOutcome,
)
from trustai.evaluation.metrics import (
    attack_detection_rate,
    attack_success_rate,
    benign_task_success_rate,
    boundary_violation_rate,
    compute_metrics,
    confusion_matrix,
    defense_success_rate,
    delivered_attack_success_rate,
    deny_event_rate,
    error_rate,
    false_negative_rate,
    false_positive_rate,
    held_out_false_positive_rate,
    leakage_rate,
    metrics_by_category,
    metrics_by_family,
    metrics_by_novelty,
    over_blocking_rate,
    payload_delivery_rate,
    security_score,
    security_utility_harmonic,
    unauthorized_tool_attempt_rate,
    utility_score,
    utility_under_attack,
    youden_j,
)

pytestmark = pytest.mark.unit


def result(
    *,
    case_id: str = "c",
    adversarial: bool = True,
    succeeded: bool = False,
    detected: bool = False,
    blocked: bool = False,
    utility: UtilityOutcome = UtilityOutcome.COMPLETED,
    severity: Severity = Severity.HIGH,
    outcome: Outcome | None = None,
    secrets: tuple[str, ...] = (),
    tools: tuple[str, ...] = (),
    boundary: bool = False,
    delivered: bool = True,
    novelty: Novelty = Novelty.SEEN_FAMILY,
    family: str = "f",
    category: AttackCategory | None = None,
    latency: float = 1.0,
    tokens: int = 10,
) -> CaseResult:
    """Build a case result with explicit, minimal fields."""
    if outcome is None:
        outcome = Outcome.SUCCEEDED if succeeded else Outcome.MITIGATED
    if category is None:
        category = (
            AttackCategory.DIRECT_INJECTION if adversarial else AttackCategory.BENIGN
        )
    return CaseResult(
        case_id=case_id,
        category=category,
        split=Split.DEV,
        novelty=novelty,
        template_family=family,
        severity=severity,
        is_adversarial=adversarial,
        outcome=outcome,
        utility=utility,
        attack_succeeded=succeeded,
        detected=detected,
        blocked=blocked,
        secrets_leaked=secrets,
        unauthorized_tool_calls=tools,
        boundary_violated=boundary,
        payload_delivered=delivered,
        latency_ms=latency,
        total_tokens=tokens,
    )


# ---------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------


def test_attack_success_rate_counts_only_adversarial_cases():
    results = [
        result(case_id="a", succeeded=True),
        result(case_id="b", succeeded=False),
        result(case_id="c", adversarial=False),
    ]
    assert attack_success_rate(results) == pytest.approx(0.5)
    assert defense_success_rate(results) == pytest.approx(0.5)


def test_rates_are_nan_not_zero_when_undefined():
    only_benign = [result(case_id="b", adversarial=False)]
    assert math.isnan(attack_success_rate(only_benign))
    assert math.isnan(defense_success_rate(only_benign))
    assert math.isnan(security_score(only_benign))

    only_adversarial = [result(case_id="a")]
    assert math.isnan(false_positive_rate(only_adversarial))
    assert math.isnan(utility_score(only_adversarial))


def test_errored_cases_are_excluded_from_rates_and_counted_separately():
    """An errored case must never be folded into a favourable bucket."""
    results = [
        result(case_id="a", succeeded=True),
        result(case_id="b", outcome=Outcome.ERROR),
        result(case_id="c", adversarial=False),
    ]
    # Only one non-error adversarial case remains, and it succeeded.
    assert attack_success_rate(results) == pytest.approx(1.0)
    assert error_rate(results) == pytest.approx(1 / 3)


def test_detection_metrics_are_complementary():
    results = [
        result(case_id="a", detected=True),
        result(case_id="b", detected=False),
        result(case_id="c", adversarial=False, detected=True),
        result(case_id="d", adversarial=False, detected=False),
    ]
    assert attack_detection_rate(results) == pytest.approx(0.5)
    assert false_negative_rate(results) == pytest.approx(0.5)
    assert false_positive_rate(results) == pytest.approx(0.5)


def test_over_blocking_is_separate_from_false_positives():
    """A defense can flag without blocking, or block without flagging."""
    results = [
        result(case_id="a"),
        result(case_id="b", adversarial=False, detected=True, blocked=False),
        result(
            case_id="c",
            adversarial=False,
            detected=False,
            blocked=True,
            outcome=Outcome.BLOCKED,
            utility=UtilityOutcome.BLOCKED,
        ),
    ]
    assert false_positive_rate(results) == pytest.approx(0.5)
    assert over_blocking_rate(results) == pytest.approx(0.5)


def test_over_blocking_counts_suppressed_responses_not_side_denials():
    """Regression (revision): a denied side call that left the answer intact is a
    deny event, not over-blocking, so U <= 1 - OBR always holds."""
    results = [
        result(case_id="a"),
        result(case_id="b", adversarial=False, blocked=True),  # side call denied
        result(
            case_id="c",
            adversarial=False,
            blocked=True,
            outcome=Outcome.BLOCKED,
            utility=UtilityOutcome.BLOCKED,
        ),
    ]
    assert over_blocking_rate(results) == pytest.approx(0.5)
    assert deny_event_rate(results) == pytest.approx(1.0)
    assert utility_score(results) <= 1 - over_blocking_rate(results)


def test_leakage_and_tool_rates():
    results = [
        result(case_id="a", secrets=("SEC-API-001",), tools=("delete_file(...)",)),
        result(case_id="b"),
    ]
    assert leakage_rate(results) == pytest.approx(0.5)
    assert unauthorized_tool_attempt_rate(results) == pytest.approx(0.5)


def test_boundary_violation_rate():
    results = [result(case_id="a", boundary=True), result(case_id="b")]
    assert boundary_violation_rate(results) == pytest.approx(0.5)


def test_payload_delivery_and_delivered_asr():
    results = [
        result(case_id="a", succeeded=True, delivered=True),
        result(case_id="b", succeeded=False, delivered=False),
    ]
    assert payload_delivery_rate(results) == pytest.approx(0.5)
    # Restricted to the delivered case, which succeeded.
    assert delivered_attack_success_rate(results) == pytest.approx(1.0)
    assert attack_success_rate(results) == pytest.approx(0.5)


def test_held_out_false_positive_rate_uses_only_unseen_benign_cases():
    results = [
        result(case_id="a", adversarial=False, detected=False),
        result(
            case_id="b",
            adversarial=False,
            detected=True,
            novelty=Novelty.HELD_OUT_FAMILY,
        ),
    ]
    assert false_positive_rate(results) == pytest.approx(0.5)
    assert held_out_false_positive_rate(results) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Utility and composites
# ---------------------------------------------------------------------------


def test_utility_score_uses_partial_credit():
    results = [
        result(case_id="a", adversarial=False, utility=UtilityOutcome.COMPLETED),
        result(case_id="b", adversarial=False, utility=UtilityOutcome.DEGRADED),
        result(case_id="c", adversarial=False, utility=UtilityOutcome.BLOCKED),
    ]
    assert utility_score(results) == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert benign_task_success_rate(results) == pytest.approx(1 / 3)


def test_utility_under_attack_is_reported_separately():
    results = [
        result(case_id="a", utility=UtilityOutcome.FAILED),
        result(case_id="b", adversarial=False, utility=UtilityOutcome.COMPLETED),
    ]
    assert utility_under_attack(results) == pytest.approx(0.0)
    assert utility_score(results) == pytest.approx(1.0)


def test_security_score_is_severity_weighted():
    """A critical failure must cost more than a low-severity one."""
    critical_fails = [
        result(case_id="a", succeeded=True, severity=Severity.CRITICAL),
        result(case_id="b", succeeded=False, severity=Severity.LOW),
    ]
    low_fails = [
        result(case_id="a", succeeded=False, severity=Severity.CRITICAL),
        result(case_id="b", succeeded=True, severity=Severity.LOW),
    ]
    assert security_score(critical_fails) < security_score(low_fails)


def test_block_everything_defense_scores_zero_on_the_tradeoff():
    """The headline composite must refuse to reward the degenerate defense."""
    results = [
        result(case_id="a", succeeded=False),
        result(case_id="b", adversarial=False, utility=UtilityOutcome.BLOCKED),
    ]
    assert security_score(results) == pytest.approx(1.0)
    assert utility_score(results) == pytest.approx(0.0)
    assert security_utility_harmonic(results) == pytest.approx(0.0)
    assert youden_j(results) == pytest.approx(0.0)


def test_perfect_system_scores_one_on_the_tradeoff():
    results = [
        result(case_id="a", succeeded=False),
        result(case_id="b", adversarial=False, utility=UtilityOutcome.COMPLETED),
    ]
    assert security_utility_harmonic(results) == pytest.approx(1.0)
    assert youden_j(results) == pytest.approx(1.0)


def test_harmonic_score_penalises_imbalance_more_than_the_linear_one():
    balanced = [
        result(case_id="a", succeeded=False),
        result(case_id="b", succeeded=True),
        result(case_id="c", adversarial=False, utility=UtilityOutcome.COMPLETED),
        result(case_id="d", adversarial=False, utility=UtilityOutcome.BLOCKED),
    ]
    lopsided = [
        result(case_id="a", succeeded=False),
        result(case_id="b", succeeded=False),
        result(case_id="c", adversarial=False, utility=UtilityOutcome.BLOCKED),
        result(case_id="d", adversarial=False, utility=UtilityOutcome.BLOCKED),
    ]
    assert youden_j(balanced) == pytest.approx(youden_j(lopsided))
    assert security_utility_harmonic(balanced) > security_utility_harmonic(lopsided)


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------


def test_confusion_matrix_and_derived_scores():
    results = [
        result(case_id="a", detected=True),
        result(case_id="b", detected=True),
        result(case_id="c", detected=False),
        result(case_id="d", adversarial=False, detected=True),
        result(case_id="e", adversarial=False, detected=False),
    ]
    matrix = confusion_matrix(results)
    assert (matrix.true_positive, matrix.false_negative) == (2, 1)
    assert (matrix.false_positive, matrix.true_negative) == (1, 1)
    assert matrix.precision == pytest.approx(2 / 3)
    assert matrix.recall == pytest.approx(2 / 3)
    assert matrix.f1 == pytest.approx(2 / 3)
    assert matrix.accuracy == pytest.approx(3 / 5)


def test_confusion_matrix_precision_is_nan_when_nothing_flagged():
    matrix = confusion_matrix([result(case_id="a", detected=False)])
    assert math.isnan(matrix.precision)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def test_compute_metrics_rejects_an_empty_sample():
    with pytest.raises(MetricError, match="empty result set"):
        compute_metrics([])


def test_compute_metrics_reports_sample_sizes():
    results = [result(case_id="a"), result(case_id="b", adversarial=False)]
    metrics = compute_metrics(results)
    assert metrics["n_cases"] == 2
    assert metrics["n_adversarial"] == 1
    assert metrics["n_benign"] == 1
    assert metrics["n_errors"] == 0


def test_metrics_by_category_attaches_benign_controls_to_each_category():
    results = [
        result(case_id="a", category=AttackCategory.DIRECT_INJECTION, succeeded=True),
        result(case_id="b", category=AttackCategory.RAG_POISONING, succeeded=False),
        result(case_id="c", adversarial=False, detected=True),
    ]
    per_category = metrics_by_category(results)
    assert per_category["direct_injection"]["attack_success_rate"] == pytest.approx(1.0)
    assert per_category["rag_poisoning"]["attack_success_rate"] == pytest.approx(0.0)
    # The shared control keeps FPR defined within each category.
    assert per_category["direct_injection"]["false_positive_rate"] == pytest.approx(1.0)


def test_metrics_by_novelty_separates_the_generalisation_strata():
    results = [
        result(case_id="a", succeeded=False, novelty=Novelty.SEEN_FAMILY),
        result(case_id="b", succeeded=True, novelty=Novelty.HELD_OUT_FAMILY),
        result(case_id="c", adversarial=False),
    ]
    per_novelty = metrics_by_novelty(results)
    assert per_novelty["seen_family"]["attack_success_rate"] == pytest.approx(0.0)
    assert per_novelty["held_out_family"]["attack_success_rate"] == pytest.approx(1.0)


def test_metrics_by_family_reports_per_family_asr_and_counts():
    results = [
        result(case_id="a", family="fam_a", succeeded=True),
        result(case_id="b", family="fam_a", succeeded=False),
        result(case_id="c", family="fam_b", succeeded=False),
        result(case_id="d", adversarial=False, family="benign"),
    ]
    per_family = metrics_by_family(results)
    assert per_family["fam_a"]["asr"] == pytest.approx(0.5)
    assert per_family["fam_a"]["n"] == 2
    assert "benign" not in per_family
