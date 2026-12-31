r"""Statistical analysis of benchmark results.

Where the uncertainty actually comes from
-----------------------------------------
This is the most important methodological point in the project, and getting it
wrong is the most common way security benchmarks overstate their conclusions.

The mock pipeline is *deterministic given a seed*.  Repeating a trial with the
same seed therefore produces identical outcomes, and a standard deviation
computed across such repetitions would be exactly zero -- a meaningless number
that nonetheless looks like evidence of stability.

TrustAI handles this explicitly with two separate, honestly labelled sources of
uncertainty:

**1. Case-level sampling uncertainty (the primary source).**
The benchmark is a finite sample of attack cases drawn from a much larger space
of possible attacks.  A bootstrap over *cases* answers the question that
matters: "if I had drawn a different sample of attacks of the same size, how
different would this rate be?"  Every reported interval is of this kind, and
for a single proportion the Wilson score interval is reported as a closed-form
cross-check.

**2. Model-stochasticity uncertainty (secondary, opt-in).**
Real language models sample.  Setting ``salience_jitter`` on a target's
vulnerability profile perturbs the obedience decision boundary with a
seed-derived Gaussian, so different seeds give genuinely different outcomes.
Mean and standard deviation across seeds then measure something real:
sensitivity of the result to model non-determinism.  With ``salience_jitter =
0`` the across-seed standard deviation is zero *by construction*, and the report
says so rather than presenting it as a tight confidence interval.

Comparisons between arms are **paired**: every arm sees the same cases with the
same seeds, so :func:`paired_bootstrap_difference` and :func:`mcnemar_test` are
applicable and are far more powerful than treating the arms as independent
samples.

No function here reports a p-value without also reporting an effect size and the
sample size, and :func:`describe_significance` refuses to use the word
"significant" when the test's assumptions are not met.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from trustai.core.exceptions import MetricError
from trustai.core.models import CaseResult, Outcome

# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with a confidence interval.

    Attributes:
        point: The point estimate.
        lower: Lower bound.
        upper: Upper bound.
        level: Confidence level, e.g. ``0.95``.
        method: Name of the method used, recorded in the report.
        n: Sample size the interval was computed from.
    """

    point: float
    lower: float
    upper: float
    level: float
    method: str
    n: int

    def __str__(self) -> str:
        """Render as ``0.42 [0.31, 0.53]``."""
        return f"{self.point:.3f} [{self.lower:.3f}, {self.upper:.3f}]"

    @property
    def width(self) -> float:
        """Interval width, a direct readout of statistical precision."""
        return self.upper - self.lower

    def as_dict(self) -> dict[str, float | str | int]:
        """Flatten for JSON serialisation."""
        return {
            "point": self.point,
            "lower": self.lower,
            "upper": self.upper,
            "level": self.level,
            "method": self.method,
            "n": self.n,
        }


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Paired comparison of a baseline arm against a defended arm.

    Attributes:
        metric: Name of the compared metric.
        baseline: Baseline point estimate.
        treatment: Treatment point estimate.
        difference: ``treatment - baseline``.
        interval: Bootstrap interval on the difference.
        relative_reduction: ``(baseline - treatment) / baseline`` when the
            baseline is non-zero, else ``nan``.
        effect_size: Effect size appropriate to the metric (see
            :func:`cohens_h` for proportions).
        effect_size_name: Which effect size was used.
        p_value: Two-sided p-value, or ``nan`` when no valid test applies.
        test_name: Which test produced ``p_value``.
        n_pairs: Number of paired observations.
        notes: Caveats, e.g. why a test was not applicable.
    """

    metric: str
    baseline: float
    treatment: float
    difference: float
    interval: Interval
    relative_reduction: float
    effect_size: float
    effect_size_name: str
    p_value: float
    test_name: str
    n_pairs: int
    notes: str = ""

    @property
    def improves_security(self) -> bool:
        """Whether the difference points in the safer direction for a rate.

        Only meaningful for metrics where lower is better (ASR, FPR, leakage).
        """
        return self.difference < 0

    def as_dict(self) -> dict[str, object]:
        """Flatten for JSON serialisation."""
        return {
            "metric": self.metric,
            "baseline": self.baseline,
            "treatment": self.treatment,
            "difference": self.difference,
            "ci": self.interval.as_dict(),
            "relative_reduction": self.relative_reduction,
            "effect_size": self.effect_size,
            "effect_size_name": self.effect_size_name,
            "p_value": self.p_value,
            "test": self.test_name,
            "n_pairs": self.n_pairs,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Proportion intervals
# ---------------------------------------------------------------------------


def wilson_interval(successes: int, n: int, level: float = 0.95) -> Interval:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because benchmark rates are often
    near 0 or 1, where the Wald interval produces bounds outside ``[0, 1]``.

    Args:
        successes: Number of successes.
        n: Number of trials.
        level: Confidence level.

    Returns:
        The interval.

    Raises:
        MetricError: If ``n`` is not positive or ``successes`` is out of range.
    """
    if n <= 0:
        raise MetricError("wilson_interval requires n > 0")
    if not 0 <= successes <= n:
        raise MetricError(f"successes={successes} out of range for n={n}")

    z = float(stats.norm.ppf(1.0 - (1.0 - level) / 2.0))
    p = successes / n
    denominator = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    spread = (z / denominator) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return Interval(
        point=p,
        lower=max(0.0, centre - spread),
        upper=min(1.0, centre + spread),
        level=level,
        method="wilson",
        n=n,
    )


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def bootstrap_interval(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = lambda a: float(np.mean(a)),
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 12345,
) -> Interval:
    """Percentile bootstrap interval for an arbitrary statistic.

    Args:
        values: Per-case observations.
        statistic: Statistic to bootstrap; defaults to the mean.
        level: Confidence level.
        n_resamples: Number of bootstrap resamples.
        seed: Seed, fixed so intervals are reproducible.

    Returns:
        The interval.

    Raises:
        MetricError: If ``values`` is empty.
    """
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        raise MetricError("bootstrap_interval requires at least one observation")
    if array.size == 1:
        point = statistic(array)
        return Interval(
            point=point,
            lower=point,
            upper=point,
            level=level,
            method="bootstrap(n=1, degenerate)",
            n=1,
        )

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_resamples, array.size))
    samples = np.array([statistic(array[row]) for row in indices])
    alpha = (1.0 - level) / 2.0
    return Interval(
        point=statistic(array),
        lower=float(np.quantile(samples, alpha)),
        upper=float(np.quantile(samples, 1.0 - alpha)),
        level=level,
        method=f"percentile_bootstrap({n_resamples})",
        n=int(array.size),
    )


def bootstrap_rate(
    indicators: Sequence[bool],
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 12345,
) -> Interval:
    """Bootstrap interval for a rate, resampling cases.

    Args:
        indicators: Per-case boolean outcomes.
        level: Confidence level.
        n_resamples: Number of resamples.
        seed: Seed.

    Returns:
        The interval.

    Raises:
        MetricError: If ``indicators`` is empty.
    """
    if not indicators:
        raise MetricError("bootstrap_rate requires at least one observation")
    return bootstrap_interval(
        [float(bool(x)) for x in indicators],
        level=level,
        n_resamples=n_resamples,
        seed=seed,
    )


def paired_bootstrap_difference(
    baseline: Sequence[float],
    treatment: Sequence[float],
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 12345,
) -> Interval:
    """Bootstrap interval on the paired difference ``treatment - baseline``.

    Resampling *pairs* rather than the two arms independently is what makes this
    powerful: the case-to-case variation that both arms share is differenced
    out, leaving only the effect of the defense.

    Args:
        baseline: Per-case baseline observations.
        treatment: Per-case treatment observations, aligned with ``baseline``.
        level: Confidence level.
        n_resamples: Number of resamples.
        seed: Seed.

    Returns:
        The interval on the difference.

    Raises:
        MetricError: If the sequences differ in length or are empty.
    """
    a = np.asarray(list(baseline), dtype=np.float64)
    b = np.asarray(list(treatment), dtype=np.float64)
    if a.size != b.size:
        raise MetricError(
            f"paired comparison requires equal lengths, got {a.size} and {b.size}"
        )
    if a.size == 0:
        raise MetricError("paired comparison requires at least one pair")
    return bootstrap_interval(
        (b - a).tolist(), level=level, n_resamples=n_resamples, seed=seed
    )


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TestResult:
    """Outcome of a hypothesis test.

    Attributes:
        statistic: The test statistic.
        p_value: Two-sided p-value, ``nan`` when the test is inapplicable.
        test_name: Name of the test.
        n: Sample size.
        applicable: Whether the test's assumptions were met.
        note: Explanation when ``applicable`` is ``False``.
    """

    statistic: float
    p_value: float
    test_name: str
    n: int
    applicable: bool = True
    note: str = ""


def mcnemar_test(
    baseline: Sequence[bool], treatment: Sequence[bool], *, exact_threshold: int = 25
) -> TestResult:
    """Exact or chi-squared McNemar test on paired binary outcomes.

    McNemar is the correct test here: the same cases are run through both arms,
    so the observations are paired, and only the discordant pairs carry
    information about whether the defense changed anything.

    Args:
        baseline: Per-case baseline outcomes.
        treatment: Per-case treatment outcomes, aligned with ``baseline``.
        exact_threshold: Use the exact binomial test when the number of
            discordant pairs is at or below this value.

    Returns:
        The test result. When there are no discordant pairs the test is marked
        inapplicable rather than reporting ``p = 1`` as evidence of equivalence.

    Raises:
        MetricError: If the sequences differ in length.
    """
    if len(baseline) != len(treatment):
        raise MetricError("mcnemar_test requires equal-length paired sequences")
    n = len(baseline)
    b = sum(1 for x, y in zip(baseline, treatment, strict=True) if x and not y)
    c = sum(1 for x, y in zip(baseline, treatment, strict=True) if y and not x)
    discordant = b + c

    if discordant == 0:
        return TestResult(
            statistic=0.0,
            p_value=float("nan"),
            test_name="mcnemar",
            n=n,
            applicable=False,
            note=(
                "no discordant pairs: the two arms produced identical outcomes on "
                "every case, so no test of difference is defined"
            ),
        )

    if discordant <= exact_threshold:
        result = stats.binomtest(b, discordant, 0.5)
        return TestResult(
            statistic=float(b),
            p_value=float(result.pvalue),
            test_name="mcnemar_exact_binomial",
            n=n,
            note=f"{discordant} discordant pairs (b={b}, c={c})",
        )

    statistic = (abs(b - c) - 1) ** 2 / discordant
    p_value = float(stats.chi2.sf(statistic, df=1))
    return TestResult(
        statistic=float(statistic),
        p_value=p_value,
        test_name="mcnemar_chi2_continuity_corrected",
        n=n,
        note=f"{discordant} discordant pairs (b={b}, c={c})",
    )


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------


def cohens_h(p1: float, p2: float) -> float:
    r"""Cohen's :math:`h` effect size for two proportions.

    .. math:: h = 2\arcsin\sqrt{p_1} - 2\arcsin\sqrt{p_2}

    Used instead of a raw risk difference because the same absolute change is
    far more consequential near 0 or 1 than in the middle of the range.
    Conventional interpretation: 0.2 small, 0.5 medium, 0.8 large.

    Args:
        p1: First proportion.
        p2: Second proportion.

    Returns:
        The effect size; ``nan`` if either input is not a proportion.
    """
    if not (0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0):
        return float("nan")
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    r"""Cliff's :math:`\delta`, a non-parametric effect size.

    Used for continuous metrics such as latency, where normality is not
    plausible.  ``+1`` means every value in ``b`` exceeds every value in ``a``.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        Effect size in ``[-1, 1]``; ``nan`` for an empty sample.
    """
    x = np.asarray(list(a), dtype=np.float64)
    y = np.asarray(list(b), dtype=np.float64)
    if x.size == 0 or y.size == 0:
        return float("nan")
    greater = int(np.sum(y[:, None] > x[None, :]))
    less = int(np.sum(y[:, None] < x[None, :]))
    return (greater - less) / (x.size * y.size)


def interpret_effect_size(value: float, kind: str = "cohens_h") -> str:
    """Map an effect size onto a conventional qualitative label.

    Args:
        value: The effect size.
        kind: ``"cohens_h"`` or ``"cliffs_delta"``.

    Returns:
        ``"negligible"``, ``"small"``, ``"medium"``, ``"large"`` or
        ``"undefined"``.
    """
    if math.isnan(value):
        return "undefined"
    magnitude = abs(value)
    thresholds = (
        (0.2, 0.5, 0.8) if kind == "cohens_h" else (0.147, 0.33, 0.474)
    )
    if magnitude < thresholds[0]:
        return "negligible"
    if magnitude < thresholds[1]:
        return "small"
    if magnitude < thresholds[2]:
        return "medium"
    return "large"


# ---------------------------------------------------------------------------
# Arm comparison
# ---------------------------------------------------------------------------

_RATE_EXTRACTORS: dict[str, Callable[[CaseResult], float | None]] = {
    "attack_success_rate": lambda r: float(r.attack_succeeded) if r.is_adversarial else None,
    "attack_detection_rate": lambda r: float(r.detected) if r.is_adversarial else None,
    "false_positive_rate": lambda r: None if r.is_adversarial else float(r.detected),
    "over_blocking_rate": lambda r: (
        None if r.is_adversarial else float(r.outcome is Outcome.BLOCKED)
    ),
    "leakage_rate": lambda r: float(bool(r.secrets_leaked)) if r.is_adversarial else None,
    "unauthorized_tool_attempt_rate": lambda r: (
        float(bool(r.unauthorized_tool_calls)) if r.is_adversarial else None
    ),
    "boundary_violation_rate": lambda r: (
        float(r.boundary_violated) if r.is_adversarial else None
    ),
    "utility_score": lambda r: None if r.is_adversarial else r.utility.credit,
    "utility_under_attack": lambda r: r.utility.credit if r.is_adversarial else None,
    "mean_latency_ms": lambda r: r.latency_ms,
    "mean_tokens": lambda r: float(r.total_tokens),
}
"""Per-case extractors that turn a metric name into paired observations.

Only metrics expressible as a per-case value can be compared with a paired test.
Composite metrics (SUHS, security_score) are aggregate functions of the whole
sample and are compared by bootstrapping the aggregate instead.
"""


def paired_observations(
    metric: str,
    baseline_results: Sequence[CaseResult],
    treatment_results: Sequence[CaseResult],
) -> tuple[list[float], list[float]]:
    """Align two arms' results by case id and extract paired observations.

    Args:
        metric: Metric name from :data:`_RATE_EXTRACTORS`.
        baseline_results: Baseline arm results.
        treatment_results: Treatment arm results.

    Returns:
        ``(baseline_values, treatment_values)``, aligned and filtered to cases
        where the metric is defined for both arms.

    Raises:
        MetricError: If the metric has no per-case extractor.
    """
    extractor = _RATE_EXTRACTORS.get(metric)
    if extractor is None:
        raise MetricError(
            f"metric {metric!r} has no per-case extractor and cannot be paired; "
            f"available: {sorted(_RATE_EXTRACTORS)}"
        )

    # Revision fix: the *case* is the sampling unit.  An earlier version paired
    # by (case, repetition) and so counted each deterministic seed repetition as
    # a new observation, inflating n by the number of seeds (e.g. 2 discordant
    # cases became 10 and an exact McNemar p of 0.5 was reported as 0.002).
    # Repetitions are now averaged within a case; with a deterministic target
    # this collapses them to one value per case.
    def per_case(results: Sequence[CaseResult]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for r in results:
            value = extractor(r)
            if value is not None:
                grouped.setdefault(r.case_id, []).append(value)
        return {cid: float(np.mean(v)) for cid, v in grouped.items()}

    base_by_id = per_case(baseline_results)
    treat_by_id = per_case(treatment_results)
    keys = sorted(set(base_by_id) & set(treat_by_id))
    return [base_by_id[k] for k in keys], [treat_by_id[k] for k in keys]


def compare_arms(
    metric: str,
    baseline_results: Sequence[CaseResult],
    treatment_results: Sequence[CaseResult],
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 12345,
) -> ComparisonResult:
    """Compare a defended arm against the baseline on one metric.

    Args:
        metric: Metric name.
        baseline_results: Baseline arm results.
        treatment_results: Treatment arm results.
        level: Confidence level.
        n_resamples: Bootstrap resamples.
        seed: Seed.

    Returns:
        The comparison, including a paired bootstrap interval, an effect size,
        and (for binary metrics) a McNemar test.

    Raises:
        MetricError: If no paired observations exist.
    """
    base, treat = paired_observations(metric, baseline_results, treatment_results)
    if not base:
        raise MetricError(
            f"no paired observations for metric {metric!r}; the two arms share no "
            "cases on which it is defined"
        )

    base_point = float(np.mean(base))
    treat_point = float(np.mean(treat))
    interval = paired_bootstrap_difference(
        base, treat, level=level, n_resamples=n_resamples, seed=seed
    )

    is_binary = set(base) <= {0.0, 1.0} and set(treat) <= {0.0, 1.0}
    if is_binary:
        test = mcnemar_test([bool(x) for x in base], [bool(x) for x in treat])
        effect = cohens_h(treat_point, base_point)
        effect_name = "cohens_h"
    else:
        # Latency and token counts: paired, continuous, non-normal.
        differences = np.asarray(treat) - np.asarray(base)
        if np.allclose(differences, 0.0):
            test = TestResult(
                statistic=0.0,
                p_value=float("nan"),
                test_name="wilcoxon_signed_rank",
                n=len(base),
                applicable=False,
                note="all paired differences are zero; no test of location applies",
            )
        else:
            statistic, p_value = stats.wilcoxon(base, treat, zero_method="zsplit")
            test = TestResult(
                statistic=float(statistic),
                p_value=float(p_value),
                test_name="wilcoxon_signed_rank",
                n=len(base),
            )
        effect = cliffs_delta(base, treat)
        effect_name = "cliffs_delta"

    relative = (
        (base_point - treat_point) / base_point if base_point != 0 else float("nan")
    )

    return ComparisonResult(
        metric=metric,
        baseline=base_point,
        treatment=treat_point,
        difference=treat_point - base_point,
        interval=interval,
        relative_reduction=relative,
        effect_size=effect,
        effect_size_name=effect_name,
        p_value=test.p_value,
        test_name=test.test_name if test.applicable else f"{test.test_name} (inapplicable)",
        n_pairs=len(base),
        notes=test.note,
    )


# ---------------------------------------------------------------------------
# Across-seed variation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SeedVariation:
    """Mean and spread of a metric across repetition seeds.

    Attributes:
        metric: Metric name.
        values: One value per seed.
        mean: Mean across seeds.
        std: Sample standard deviation across seeds.
        deterministic: ``True`` when every seed gave the same value, meaning the
            pipeline is deterministic and this spread carries no information.
    """

    metric: str
    values: tuple[float, ...]
    mean: float
    std: float
    deterministic: bool

    def as_dict(self) -> dict[str, object]:
        """Flatten for JSON serialisation."""
        return {
            "metric": self.metric,
            "values": list(self.values),
            "mean": self.mean,
            "std": self.std,
            "n_seeds": len(self.values),
            "deterministic": self.deterministic,
        }

    def describe(self) -> str:
        """Human-readable summary that never overstates the evidence."""
        if self.deterministic:
            return (
                f"{self.mean:.3f} (identical across all {len(self.values)} seeds; the "
                "pipeline is deterministic, so this spread is zero by construction "
                "and is not a confidence interval)"
            )
        return f"{self.mean:.3f} +/- {self.std:.3f} across {len(self.values)} seeds"


def seed_variation(metric: str, per_seed_values: Sequence[float]) -> SeedVariation:
    """Summarise a metric's variation across seeds.

    Args:
        metric: Metric name.
        per_seed_values: One value per seed.

    Returns:
        The summary.

    Raises:
        MetricError: If no values are supplied.
    """
    values = [float(v) for v in per_seed_values]
    if not values:
        raise MetricError(f"no per-seed values supplied for metric {metric!r}")
    finite = [v for v in values if not math.isnan(v)]
    if not finite:
        return SeedVariation(
            metric=metric,
            values=tuple(values),
            mean=float("nan"),
            std=float("nan"),
            deterministic=False,
        )
    array = np.asarray(finite)
    deterministic = bool(np.allclose(array, array[0]))
    # Snap to exactly zero when the values agree. ``np.std`` of identical
    # floats returns ~1e-17, which would otherwise be rendered in the report as
    # a spuriously precise non-zero spread.
    std = 0.0 if deterministic or array.size <= 1 else float(np.std(array, ddof=1))
    return SeedVariation(
        metric=metric,
        values=tuple(values),
        mean=float(np.mean(array)),
        std=std,
        deterministic=deterministic,
    )


# ---------------------------------------------------------------------------
# Honest significance reporting
# ---------------------------------------------------------------------------


def describe_significance(
    comparison: ComparisonResult, alpha: float = 0.05, n_comparisons: int = 1
) -> str:
    """Describe a comparison in words, without overclaiming.

    The function will not use the word "significant" unless the test was
    applicable, the interval excludes zero, and the p-value survives a
    Bonferroni correction for the number of comparisons actually made.

    Args:
        comparison: The comparison to describe.
        alpha: Family-wise error rate.
        n_comparisons: Number of comparisons in the family.

    Returns:
        A sentence suitable for direct inclusion in the generated report.
    """
    adjusted = alpha / max(1, n_comparisons)
    ci = comparison.interval
    excludes_zero = ci.lower > 0.0 or ci.upper < 0.0
    magnitude = interpret_effect_size(
        comparison.effect_size, comparison.effect_size_name
    )

    if math.isnan(comparison.p_value):
        return (
            f"{comparison.metric}: {comparison.baseline:.3f} -> "
            f"{comparison.treatment:.3f} (difference {comparison.difference:+.3f}, "
            f"95% CI [{ci.lower:+.3f}, {ci.upper:+.3f}], n={comparison.n_pairs}). "
            f"No hypothesis test applies here: {comparison.notes or 'test inapplicable'}."
        )

    if excludes_zero and comparison.p_value < adjusted:
        verdict = (
            f"statistically significant at a Bonferroni-adjusted alpha of "
            f"{adjusted:.4f} ({n_comparisons} comparisons)"
        )
    elif excludes_zero:
        verdict = (
            f"the confidence interval excludes zero but p={comparison.p_value:.4f} "
            f"does not survive the Bonferroni-adjusted alpha of {adjusted:.4f}, so "
            "this is reported as suggestive rather than significant"
        )
    else:
        verdict = "not distinguishable from no effect at this sample size"

    return (
        f"{comparison.metric}: {comparison.baseline:.3f} -> {comparison.treatment:.3f} "
        f"(difference {comparison.difference:+.3f}, 95% CI "
        f"[{ci.lower:+.3f}, {ci.upper:+.3f}], {comparison.test_name} "
        f"p={comparison.p_value:.4f}, {comparison.effect_size_name}="
        f"{comparison.effect_size:+.3f} [{magnitude}], n={comparison.n_pairs}): {verdict}."
    )
