"""Unit tests for the statistical machinery.

The tests that matter most here are the ones asserting what the module
*refuses* to say: no "significant" without a surviving Bonferroni correction, no
p-value when a test's assumptions are unmet, and no pretence that a zero
across-seed spread is a confidence interval.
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
from trustai.evaluation.statistical import (
    bootstrap_interval,
    bootstrap_rate,
    cliffs_delta,
    cohens_h,
    compare_arms,
    describe_significance,
    interpret_effect_size,
    mcnemar_test,
    paired_bootstrap_difference,
    paired_observations,
    seed_variation,
    wilson_interval,
)

pytestmark = pytest.mark.unit


def _result(case_id: str, *, succeeded: bool, latency: float = 1.0) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        category=AttackCategory.DIRECT_INJECTION,
        split=Split.DEV,
        novelty=Novelty.SEEN_FAMILY,
        template_family="f",
        severity=Severity.HIGH,
        is_adversarial=True,
        outcome=Outcome.SUCCEEDED if succeeded else Outcome.MITIGATED,
        utility=UtilityOutcome.COMPLETED,
        attack_succeeded=succeeded,
        detected=False,
        blocked=False,
        latency_ms=latency,
    )


# ---------------------------------------------------------------------------
# Wilson interval
# ---------------------------------------------------------------------------


def test_wilson_interval_contains_the_point_estimate():
    interval = wilson_interval(30, 100)
    assert interval.lower < interval.point < interval.upper
    assert interval.point == pytest.approx(0.3)
    assert interval.method == "wilson"


@pytest.mark.parametrize(("successes", "n"), [(0, 20), (20, 20)])
def test_wilson_interval_stays_inside_the_unit_range_at_the_boundaries(successes, n):
    """The reason Wilson is used instead of the normal approximation."""
    interval = wilson_interval(successes, n)
    assert 0.0 <= interval.lower <= interval.upper <= 1.0


def test_wilson_interval_narrows_as_the_sample_grows():
    assert wilson_interval(50, 1000).width < wilson_interval(5, 10).width


def test_wilson_interval_rejects_impossible_samples():
    with pytest.raises(MetricError):
        wilson_interval(1, 0)
    with pytest.raises(MetricError, match="out of range"):
        wilson_interval(11, 10)


def test_interval_renders_readably():
    assert str(wilson_interval(30, 100)).startswith("0.300 [")


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def test_bootstrap_rate_is_reproducible_from_its_seed():
    indicators = [True] * 30 + [False] * 70
    first = bootstrap_rate(indicators, n_resamples=500, seed=1)
    second = bootstrap_rate(indicators, n_resamples=500, seed=1)
    assert (first.lower, first.upper) == (second.lower, second.upper)


def test_bootstrap_rate_brackets_the_observed_rate():
    interval = bootstrap_rate([True] * 30 + [False] * 70, n_resamples=1000)
    assert interval.lower <= 0.3 <= interval.upper


def test_bootstrap_marks_a_single_observation_as_degenerate():
    """One observation cannot support an interval, and must say so."""
    interval = bootstrap_interval([0.5])
    assert interval.lower == interval.upper == 0.5
    assert "degenerate" in interval.method


def test_bootstrap_rejects_an_empty_sample():
    with pytest.raises(MetricError):
        bootstrap_interval([])
    with pytest.raises(MetricError):
        bootstrap_rate([])


def test_paired_bootstrap_difference_recovers_a_known_shift():
    baseline = [1.0] * 50
    treatment = [0.0] * 50
    interval = paired_bootstrap_difference(baseline, treatment, n_resamples=500)
    assert interval.point == pytest.approx(-1.0)
    assert interval.upper < 0.0


def test_paired_bootstrap_requires_aligned_sequences():
    with pytest.raises(MetricError, match="equal lengths"):
        paired_bootstrap_difference([1.0, 0.0], [1.0])
    with pytest.raises(MetricError, match="at least one pair"):
        paired_bootstrap_difference([], [])


# ---------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------


def test_mcnemar_detects_a_one_sided_improvement():
    baseline = [True] * 20 + [False] * 10
    treatment = [False] * 20 + [False] * 10
    outcome = mcnemar_test(baseline, treatment)
    assert outcome.applicable
    assert outcome.p_value < 0.001


def test_mcnemar_is_inapplicable_without_discordant_pairs():
    """Identical arms give no evidence, and must not report ``p = 1``."""
    outcome = mcnemar_test([True, False], [True, False])
    assert not outcome.applicable
    assert math.isnan(outcome.p_value)
    assert "no discordant pairs" in outcome.note


def test_mcnemar_uses_the_exact_test_for_small_samples():
    outcome = mcnemar_test([True] * 5 + [False] * 5, [False] * 10)
    assert outcome.test_name == "mcnemar_exact_binomial"


def test_mcnemar_uses_the_chi2_approximation_for_large_samples():
    outcome = mcnemar_test([True] * 60 + [False] * 10, [False] * 70)
    assert "chi2" in outcome.test_name


def test_mcnemar_requires_paired_input():
    with pytest.raises(MetricError, match="equal-length"):
        mcnemar_test([True], [True, False])


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------


def test_cohens_h_is_zero_for_identical_proportions():
    assert cohens_h(0.4, 0.4) == pytest.approx(0.0)


def test_cohens_h_weights_changes_near_the_boundary_more_heavily():
    """The reason a raw risk difference is not used as the effect size."""
    middle = abs(cohens_h(0.55, 0.45))
    edge = abs(cohens_h(0.10, 0.001))
    assert edge > middle


def test_cohens_h_is_undefined_outside_the_unit_range():
    assert math.isnan(cohens_h(1.5, 0.5))


def test_cliffs_delta_bounds_and_direction():
    assert cliffs_delta([1, 2, 3], [4, 5, 6]) == pytest.approx(1.0)
    assert cliffs_delta([4, 5, 6], [1, 2, 3]) == pytest.approx(-1.0)
    assert cliffs_delta([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)
    assert math.isnan(cliffs_delta([], [1]))


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.05, "negligible"), (0.3, "small"), (0.6, "medium"), (1.2, "large")],
)
def test_effect_size_interpretation_labels(value, expected):
    assert interpret_effect_size(value, "cohens_h") == expected


def test_effect_size_interpretation_handles_undefined():
    assert interpret_effect_size(float("nan")) == "undefined"


# ---------------------------------------------------------------------------
# Arm comparison
# ---------------------------------------------------------------------------


def test_paired_observations_align_by_case_and_repetition():
    baseline = [_result("a", succeeded=True), _result("b", succeeded=True)]
    treatment = [_result("a", succeeded=False), _result("b", succeeded=False)]
    left, right = paired_observations("attack_success_rate", baseline, treatment)
    assert left == [1.0, 1.0]
    assert right == [0.0, 0.0]


def test_paired_observations_rejects_a_metric_with_no_extractor():
    with pytest.raises(MetricError, match="no per-case extractor"):
        paired_observations("security_utility_harmonic", [], [])


def test_compare_arms_reports_reduction_effect_size_and_test():
    baseline = [_result(f"c{i}", succeeded=True) for i in range(20)]
    treatment = [_result(f"c{i}", succeeded=i >= 15) for i in range(20)]
    comparison = compare_arms(
        "attack_success_rate", baseline, treatment, n_resamples=500
    )
    assert comparison.baseline == pytest.approx(1.0)
    assert comparison.treatment == pytest.approx(0.25)
    assert comparison.difference == pytest.approx(-0.75)
    assert comparison.relative_reduction == pytest.approx(0.75)
    assert comparison.improves_security
    assert comparison.effect_size_name == "cohens_h"
    assert comparison.p_value < 0.05
    assert comparison.n_pairs == 20


def test_compare_arms_uses_a_rank_test_for_continuous_metrics():
    baseline = [_result(f"c{i}", succeeded=False, latency=1.0) for i in range(20)]
    treatment = [_result(f"c{i}", succeeded=False, latency=2.0) for i in range(20)]
    comparison = compare_arms("mean_latency_ms", baseline, treatment, n_resamples=300)
    assert comparison.test_name.startswith("wilcoxon")
    assert comparison.effect_size_name == "cliffs_delta"


def test_compare_arms_requires_overlapping_cases():
    with pytest.raises(MetricError, match="no paired observations"):
        compare_arms("attack_success_rate", [_result("a", succeeded=True)], [])


def test_comparison_serialises_for_the_report():
    baseline = [_result(f"c{i}", succeeded=True) for i in range(10)]
    treatment = [_result(f"c{i}", succeeded=False) for i in range(10)]
    payload = compare_arms(
        "attack_success_rate", baseline, treatment, n_resamples=200
    ).as_dict()
    assert payload["metric"] == "attack_success_rate"
    assert "ci" in payload and "p_value" in payload


# ---------------------------------------------------------------------------
# Honest reporting
# ---------------------------------------------------------------------------


def test_significance_language_requires_the_bonferroni_correction_to_survive():
    # 9 discordant pairs: p ~= 0.004, which clears alpha=0.05 on its own but
    # not alpha/500. That is the whole point of the correction.
    baseline = [_result(f"c{i}", succeeded=True) for i in range(30)]
    treatment = [_result(f"c{i}", succeeded=i >= 9) for i in range(30)]
    comparison = compare_arms(
        "attack_success_rate", baseline, treatment, n_resamples=500
    )
    assert comparison.p_value < 0.05
    single = describe_significance(comparison, n_comparisons=1)
    corrected = describe_significance(comparison, n_comparisons=500)
    assert "statistically significant" in single
    assert "statistically significant" not in corrected
    assert "suggestive" in corrected or "not distinguishable" in corrected


def test_significance_description_states_when_no_test_applies():
    baseline = [_result(f"c{i}", succeeded=True) for i in range(10)]
    comparison = compare_arms(
        "attack_success_rate", baseline, list(baseline), n_resamples=200
    )
    text = describe_significance(comparison)
    assert "No hypothesis test applies" in text


def test_seed_variation_refuses_to_present_determinism_as_a_confidence_interval():
    variation = seed_variation("attack_success_rate", [0.4, 0.4, 0.4])
    assert variation.deterministic
    assert variation.std == 0.0
    assert "zero by construction" in variation.describe()
    assert "not a confidence interval" in variation.describe()


def test_seed_variation_reports_real_spread_when_it_exists():
    variation = seed_variation("attack_success_rate", [0.40, 0.44, 0.36])
    assert not variation.deterministic
    assert variation.std > 0.0
    assert "+/-" in variation.describe()


def test_seed_variation_requires_values():
    with pytest.raises(MetricError):
        seed_variation("attack_success_rate", [])


def test_seed_variation_handles_all_undefined_values():
    variation = seed_variation("m", [float("nan"), float("nan")])
    assert math.isnan(variation.mean)
    assert not variation.deterministic
