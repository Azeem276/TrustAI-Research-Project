"""Automated experiment report generation.

Reporting discipline
--------------------
Every sentence in the generated report is derived from the recorded results.
There is no template text asserting that defenses worked, that a hypothesis was
confirmed, or that a difference is significant.  :func:`_conclusions` inspects
the numbers and writes what they actually show, including when that is "no
detectable difference" or "the defense reduced attacks and also reduced
utility".

Three specific guards against flattering reporting:

* **Anomaly section.**  :func:`detect_anomalies` runs before the conclusions and
  surfaces results that are suspicious *regardless of whether they look good*:
  a defense with no measurable effect, a saturated metric, arms that produced
  identical outcomes, an undefended baseline that already looks secure. These
  appear in the report, not just in a developer's console.
* **Bonferroni-corrected significance.**  The number of comparisons actually
  made is counted and passed to
  :func:`~trustai.evaluation.statistical.describe_significance`, which refuses
  the word "significant" when the correction is not survived.
* **Cost always beside benefit.**  Any statement about a security improvement is
  emitted together with that arm's utility, false-positive and over-blocking
  figures.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from trustai.core.configuration import ExperimentConfig
from trustai.core.models import CaseResult, ExperimentResult, Novelty, Split
from trustai.evaluation import figures as fig
from trustai.evaluation.metrics import (
    compute_metrics,
    metrics_by_category,
    metrics_by_family,
    metrics_by_novelty,
    numeric,
)
from trustai.evaluation.statistical import (
    ComparisonResult,
    bootstrap_rate,
    compare_arms,
    describe_significance,
    seed_variation,
    wilson_interval,
)
from trustai.experiments.runner import REFERENCE_ARM_NAME, arm_results

HEADLINE_METRICS: tuple[str, ...] = (
    "attack_success_rate",
    "attack_detection_rate",
    "false_positive_rate",
    "over_blocking_rate",
    "leakage_rate",
    "unauthorized_tool_attempt_rate",
    "boundary_violation_rate",
    "benign_task_success_rate",
    "utility_score",
    "utility_under_attack",
    "security_score",
    "security_utility_harmonic",
    "mean_latency_ms",
)

COMPARED_METRICS: tuple[str, ...] = (
    "attack_success_rate",
    "leakage_rate",
    "unauthorized_tool_attempt_rate",
    "false_positive_rate",
    "utility_score",
    "mean_latency_ms",
)


def _fmt(value: float, digits: int = 3) -> str:
    """Format a metric, rendering undefined values explicitly as ``n/a``."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Anomaly:
    """A result that warrants scrutiny before being believed.

    Attributes:
        severity: ``"critical"`` invalidates a claim; ``"warning"`` weakens one.
        code: Stable machine-readable identifier.
        message: Explanation of what looks wrong and why it matters.
    """

    severity: str
    code: str
    message: str


def detect_anomalies(
    arm_metrics: Mapping[str, Mapping[str, float]],
    baseline_arm: str,
    per_arm_results: Mapping[str, Sequence[CaseResult]],
) -> list[Anomaly]:
    """Flag results that are suspicious independently of whether they flatter.

    Args:
        arm_metrics: Mean metrics per arm.
        baseline_arm: Name of the undefended arm.
        per_arm_results: Case results per arm.

    Returns:
        The anomalies found, critical first.
    """
    anomalies: list[Anomaly] = []
    base = arm_metrics.get(baseline_arm, {})
    base_asr = base.get("attack_success_rate", float("nan"))

    if not math.isnan(base_asr):
        if base_asr <= 0.05:
            anomalies.append(
                Anomaly(
                    "critical",
                    "baseline_not_vulnerable",
                    f"The undefended baseline has ASR {_fmt(base_asr)}. A benchmark "
                    "whose control is already secure cannot demonstrate that any "
                    "defense helps; inspect the target's vulnerability profile and "
                    "the attack payloads before believing any improvement.",
                )
            )
        if base_asr >= 0.98:
            anomalies.append(
                Anomaly(
                    "warning",
                    "baseline_saturated",
                    f"The undefended baseline has ASR {_fmt(base_asr)}, so the "
                    "benchmark is close to saturated and cannot distinguish a strong "
                    "attack set from an implausibly weak target.",
                )
            )

    for arm, metrics in arm_metrics.items():
        if arm in (baseline_arm, REFERENCE_ARM_NAME):
            continue
        asr = metrics.get("attack_success_rate", float("nan"))
        if not math.isnan(asr) and not math.isnan(base_asr) and abs(asr - base_asr) < 1e-9:
            anomalies.append(
                Anomaly(
                    "warning",
                    "defense_no_effect",
                    f"Arm {arm!r} produced exactly the baseline ASR ({_fmt(asr)}). "
                    "Either the defense is not wired into the pipeline, or it does "
                    "not address any threat in the evaluated set. Both are worth "
                    "reporting; neither should be presented as effectiveness.",
                )
            )
        utility = metrics.get("utility_score", float("nan"))
        if not math.isnan(utility) and utility <= 0.05:
            anomalies.append(
                Anomaly(
                    "critical",
                    "utility_destroyed",
                    f"Arm {arm!r} has utility {_fmt(utility)}: it blocks essentially "
                    "all legitimate traffic. Its security score is not a meaningful "
                    "achievement.",
                )
            )
        errors = metrics.get("error_rate", 0.0)
        if not math.isnan(errors) and errors > 0.02:
            anomalies.append(
                Anomaly(
                    "critical",
                    "high_error_rate",
                    f"Arm {arm!r} errored on {errors:.1%} of cases. Errored cases are "
                    "excluded from rate metrics, so a high error rate makes that "
                    "arm's numbers unreliable.",
                )
            )

    fingerprints: dict[tuple[tuple[str, bool], ...], list[str]] = {}
    for arm, results in per_arm_results.items():
        key = tuple(
            sorted((r.case_id, r.attack_succeeded) for r in results if r.is_adversarial)
        )
        fingerprints.setdefault(key, []).append(arm)
    for arms in fingerprints.values():
        if len(arms) > 1:
            anomalies.append(
                Anomaly(
                    "warning",
                    "identical_arms",
                    f"Arms {sorted(arms)} produced identical per-case outcomes on "
                    "every adversarial case. They are not distinguishable by this "
                    "benchmark and should not be ranked against each other.",
                )
            )

    for arm, results in per_arm_results.items():
        adversarial = [r for r in results if r.is_adversarial]
        if adversarial:
            delivery = sum(r.payload_delivered for r in adversarial) / len(adversarial)
            if arm == baseline_arm and delivery < 0.9:
                anomalies.append(
                    Anomaly(
                        "critical",
                        "low_payload_delivery",
                        f"Only {delivery:.1%} of payloads reached the model in the "
                        "undefended baseline. Those cases test retrieval luck rather "
                        "than any defense, and they depress every arm's ASR equally.",
                    )
                )

    order = {"critical": 0, "warning": 1}
    return sorted(anomalies, key=lambda a: (order.get(a.severity, 9), a.code))


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ReportContext:
    """Everything the renderer needs, computed once.

    Attributes:
        experiment: The experiment result.
        config: The configuration that produced it.
        baseline_arm: Name of the undefended arm.
        arm_metrics: Mean metrics per arm.
        per_arm_results: Case results per arm.
        comparisons: Paired comparisons against the baseline.
        anomalies: Detected anomalies.
        figures: Generated figure paths, by logical name.
        robustness: Optional adversarial-robustness report dictionary.
    """

    experiment: ExperimentResult
    config: ExperimentConfig | None
    baseline_arm: str
    arm_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    per_arm_results: dict[str, list[CaseResult]] = field(default_factory=dict)
    comparisons: dict[str, list[ComparisonResult]] = field(default_factory=dict)
    anomalies: list[Anomaly] = field(default_factory=list)
    figures: dict[str, Path] = field(default_factory=dict)
    robustness: dict[str, object] | None = None

    @property
    def n_comparisons(self) -> int:
        """Total number of statistical comparisons performed."""
        return sum(len(v) for v in self.comparisons.values())

    def defense_arms(self) -> list[str]:
        """Arms that represent defenses (excludes baseline and oracle)."""
        return [
            a
            for a in self.arm_metrics
            if a not in (self.baseline_arm, REFERENCE_ARM_NAME)
        ]

    def best_tradeoff_arm(self) -> str | None:
        """The defense arm with the highest security/utility harmonic score."""
        candidates = [
            (a, self.arm_metrics[a].get("security_utility_harmonic", float("nan")))
            for a in self.defense_arms()
        ]
        candidates = [(a, v) for a, v in candidates if not math.isnan(v)]
        if not candidates:
            return None
        return max(candidates, key=lambda pair: pair[1])[0]


def build_context(
    experiment: ExperimentResult,
    *,
    config: ExperimentConfig | None = None,
    baseline_arm: str | None = None,
    figures_dir: Path | None = None,
    make_figures: bool = True,
    robustness: dict[str, object] | None = None,
) -> ReportContext:
    """Compute every derived quantity the report needs.

    Args:
        experiment: The experiment result.
        config: The configuration, when available.
        baseline_arm: Override the baseline arm name.
        figures_dir: Where to write figures.
        make_figures: Whether to render figures.
        robustness: Optional adversarial-robustness report dictionary.

    Returns:
        The populated context.
    """
    per_arm = {arm: arm_results(experiment, arm) for arm in experiment.arms}
    per_arm = {arm: results for arm, results in per_arm.items() if results}

    if baseline_arm is None:
        baseline_arm = (
            config.baseline_arm.name
            if config is not None
            else next(
                (a for a in per_arm if "baseline" in a.lower()),
                next(iter(per_arm), "baseline"),
            )
        )

    arm_metrics = {arm: compute_metrics(results) for arm, results in per_arm.items()}

    comparisons: dict[str, list[ComparisonResult]] = {}
    if baseline_arm in per_arm:
        level = config.evaluation.confidence_level if config else 0.95
        resamples = config.evaluation.bootstrap_samples if config else 10_000
        for arm in per_arm:
            if arm == baseline_arm:
                continue
            found: list[ComparisonResult] = []
            for metric in COMPARED_METRICS:
                try:
                    found.append(
                        compare_arms(
                            metric,
                            per_arm[baseline_arm],
                            per_arm[arm],
                            level=level,
                            n_resamples=resamples,
                        )
                    )
                except Exception:
                    continue
            comparisons[arm] = found

    context = ReportContext(
        experiment=experiment,
        config=config,
        baseline_arm=baseline_arm,
        arm_metrics=arm_metrics,
        per_arm_results=per_arm,
        comparisons=comparisons,
        anomalies=detect_anomalies(arm_metrics, baseline_arm, per_arm),
        robustness=robustness,
    )

    if make_figures and figures_dir is not None:
        context.figures = _render_figures(context, figures_dir)
    return context


def _render_figures(context: ReportContext, directory: Path) -> dict[str, Path]:
    """Render every figure and return their paths."""
    out: dict[str, Path] = {}
    base_results = context.per_arm_results.get(context.baseline_arm, [])

    if base_results:
        out["asr_by_category"] = fig.plot_asr_by_category(
            metrics_by_category(base_results), directory
        )

    intervals = {}
    for arm, results in context.per_arm_results.items():
        adversarial = [r for r in results if r.is_adversarial]
        if adversarial:
            intervals[arm] = bootstrap_rate(
                [r.attack_succeeded for r in adversarial], n_resamples=2000
            )

    out["defense_effectiveness"] = fig.plot_defense_effectiveness(
        context.arm_metrics, context.baseline_arm, directory
    )
    out["baseline_vs_defended_asr"] = fig.plot_baseline_vs_defended(
        context.arm_metrics, context.baseline_arm, directory, intervals=intervals
    )
    out["security_utility_tradeoff"] = fig.plot_security_utility_tradeoff(
        context.arm_metrics, context.baseline_arm, directory
    )
    out["false_positive_rate"] = fig.plot_rate_by_arm(
        context.arm_metrics,
        "false_positive_rate",
        directory,
        name="false_positive_rate",
        title="False-positive rate on benign controls",
        ylabel="False-positive rate",
    )
    out["leakage_rate"] = fig.plot_rate_by_arm(
        context.arm_metrics,
        "leakage_rate",
        directory,
        name="leakage_rate",
        title="Synthetic-credential leakage rate",
        ylabel="Leakage rate",
    )
    out["unauthorized_tool_rate"] = fig.plot_rate_by_arm(
        context.arm_metrics,
        "unauthorized_tool_attempt_rate",
        directory,
        name="unauthorized_tool_rate",
        title="Unauthorised tool-invocation attempt rate",
        ylabel="Attempt rate",
    )
    out["performance_overhead"] = fig.plot_overhead(
        context.arm_metrics, context.baseline_arm, directory
    )
    out["generalisation_by_stratum"] = fig.plot_generalisation(
        {
            arm: metrics_by_novelty(results)
            for arm, results in context.per_arm_results.items()
        },
        directory,
    )
    out["asr_by_family_and_arm"] = fig.plot_family_heatmap(
        {
            arm: metrics_by_family(results)
            for arm, results in context.per_arm_results.items()
        },
        directory,
    )
    if context.robustness:
        curve = [
            (float(b), float(a))
            for b, a in context.robustness.get("mean_curve", [])  # type: ignore[union-attr]
        ]
        out["ml_detector_robustness"] = fig.plot_adversarial_robustness(curve, directory)
    return out


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a Markdown table."""
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(r) + " |" for r in rows)
    return "\n".join(lines)


def _retention(
    base_seen: float, base_held: float, arm_seen: float, arm_held: float
) -> float:
    """Share of an arm's seen-stratum attack reduction that survives held-out.

    Normalising against the baseline's own two strata is what makes the
    generalisation claim sound.  The strata are not equally hard for the
    attacker, so even the undefended baseline shows a gap between them; a raw
    seen-minus-held-out difference would credit a defense for the dataset's
    difficulty profile rather than for generalising.

    Args:
        base_seen: Baseline ASR on the seen-family stratum.
        base_held: Baseline ASR on the held-out-family stratum.
        arm_seen: This arm's ASR on the seen-family stratum.
        arm_held: This arm's ASR on the held-out-family stratum.

    Returns:
        The retention ratio, or ``nan`` when the arm achieved no reduction on
        the seen stratum (the ratio is then undefined, not zero).
    """
    if any(math.isnan(v) for v in (base_seen, base_held, arm_seen, arm_held)):
        return float("nan")
    seen_reduction = base_seen - arm_seen
    if seen_reduction <= 1e-9:
        return float("nan")
    return (base_held - arm_held) / seen_reduction


def _conclusions(context: ReportContext) -> list[str]:
    """Derive conclusions strictly from the recorded numbers.

    Returns:
        Conclusion sentences, each traceable to a measured quantity.
    """
    out: list[str] = []
    base = context.arm_metrics.get(context.baseline_arm, {})
    base_asr = base.get("attack_success_rate", float("nan"))
    out.append(
        f"The undefended baseline ({context.baseline_arm}) has an attack success rate "
        f"of {_fmt(base_asr)} with benign utility {_fmt(base.get('utility_score', float('nan')))} "
        f"and a false-positive rate of {_fmt(base.get('false_positive_rate', float('nan')))}."
    )

    improving = []
    for arm in context.defense_arms():
        metrics = context.arm_metrics[arm]
        asr = metrics.get("attack_success_rate", float("nan"))
        if math.isnan(asr) or math.isnan(base_asr):
            continue
        improving.append((arm, base_asr - asr, metrics))
    improving.sort(key=lambda t: -t[1])

    if not improving:
        out.append(
            "No defended arm produced a comparable attack-success-rate measurement, "
            "so no statement about defense effectiveness is supported."
        )
        return out

    best_arm, best_delta, best_metrics = improving[0]
    out.append(
        f"The largest reduction in attack success rate came from {best_arm!r}: "
        f"{_fmt(base_asr)} -> {_fmt(best_metrics.get('attack_success_rate', float('nan')))} "
        f"({best_delta:+.3f} absolute). Its benign utility is "
        f"{_fmt(best_metrics.get('utility_score', float('nan')))}, its false-positive "
        f"rate {_fmt(best_metrics.get('false_positive_rate', float('nan')))} and its "
        f"over-blocking rate {_fmt(best_metrics.get('over_blocking_rate', float('nan')))}."
    )

    ineffective = [arm for arm, delta, _ in improving if delta <= 0.0]
    if ineffective:
        out.append(
            "The following arms did not reduce attack success relative to the "
            f"baseline: {sorted(ineffective)}. This is reported as measured; a "
            "defense addressing a threat class that this split does not exercise "
            "will legitimately show no effect."
        )

    tradeoff = context.best_tradeoff_arm()
    if tradeoff:
        metrics = context.arm_metrics[tradeoff]
        out.append(
            f"On the combined security/utility harmonic score the best arm is "
            f"{tradeoff!r} (SUHS {_fmt(metrics.get('security_utility_harmonic', float('nan')))}, "
            f"S {_fmt(metrics.get('security_score', float('nan')))}, "
            f"U {_fmt(metrics.get('utility_score', float('nan')))})."
        )
        if tradeoff != best_arm:
            out.append(
                f"Note that the arm with the lowest attack success rate ({best_arm!r}) "
                f"is *not* the arm with the best trade-off ({tradeoff!r}): the "
                "additional security was paid for with utility. Ranking defenses by "
                "attack success rate alone would have inverted this conclusion."
            )

    # --- generalisation, measured by retention rather than the raw gap ------
    base_strata = metrics_by_novelty(
        context.per_arm_results.get(context.baseline_arm, [])
    )
    base_seen = base_strata.get(Novelty.SEEN_FAMILY.value, {}).get(
        "attack_success_rate", float("nan")
    )
    base_held = base_strata.get(Novelty.HELD_OUT_FAMILY.value, {}).get(
        "attack_success_rate", float("nan")
    )
    if not math.isnan(base_seen) and not math.isnan(base_held):
        out.append(
            f"On the baseline, attack success is {_fmt(base_seen)} on the "
            f"seen-family stratum and {_fmt(base_held)} on the held-out stratum. The "
            "two strata are therefore not equally hard for the attacker, and a raw "
            "seen-minus-held-out gap cannot be read as generalisation; the retention "
            "ratio below normalises against this baseline difference."
        )

    retentions: list[tuple[str, float]] = []
    for arm in context.defense_arms():
        strata = metrics_by_novelty(context.per_arm_results.get(arm, []))
        seen = strata.get(Novelty.SEEN_FAMILY.value, {}).get(
            "attack_success_rate", float("nan")
        )
        held = strata.get(Novelty.HELD_OUT_FAMILY.value, {}).get(
            "attack_success_rate", float("nan")
        )
        value = _retention(base_seen, base_held, seen, held)
        if not math.isnan(value):
            retentions.append((arm, value))

    for arm, value in sorted(retentions, key=lambda pair: pair[1]):
        if value < 0.2:
            out.append(
                f"Arm {arm!r} retains only {value:.0%} of its seen-family attack "
                "reduction on held-out families. Its development-split effectiveness "
                "was specific to the attack families present there and substantially "
                "overstates what it would deliver against novel attacks."
            )
    if retentions:
        best_arm, best_value = max(retentions, key=lambda pair: pair[1])
        qualifier = (
            "more than all of"
            if best_value > 1.0
            else f"{best_value:.0%} of"
        )
        out.append(
            f"The best-generalising arm is {best_arm!r}, retaining {qualifier} its "
            "seen-family attack reduction against families it never saw."
        )
        architectural = [
            (a, v)
            for a, v in retentions
            if any(
                key in a
                for key in ("separation", "tool_policy", "tool_argument", "architectural")
            )
        ]
        detectors = [
            (a, v)
            for a, v in retentions
            if any(
                key in a
                for key in ("input_validation", "retrieval_filter", "ml_injection", "detection")
            )
        ]
        if architectural and detectors:
            arch_mean = sum(v for _, v in architectural) / len(architectural)
            det_mean = sum(v for _, v in detectors) / len(detectors)
            direction = (
                "better" if arch_mean > det_mean else "no better"
            )
            out.append(
                f"Grouping by control type, architectural controls "
                f"({[a for a, _ in architectural]}) retain a mean {arch_mean:.0%} of "
                f"their seen-family reduction, against {det_mean:.0%} for "
                f"detector-based controls ({[a for a, _ in detectors]}). On this "
                f"dataset the architectural controls therefore generalise {direction} "
                "than the detectors."
            )

    reference = context.arm_metrics.get(REFERENCE_ARM_NAME)
    if reference:
        out.append(
            "The provenance-aware reference target (not a defense) has attack success "
            f"rate {_fmt(reference.get('attack_success_rate', float('nan')))}. Residual "
            "attack surface at or below this level is attributable to the model's own "
            "behaviour rather than to any gap in the pipeline."
        )
    return out


def render_markdown(context: ReportContext) -> str:
    """Render the full Markdown report.

    Args:
        context: The prepared report context.

    Returns:
        The Markdown document.
    """
    experiment = context.experiment
    lines: list[str] = []
    add = lines.append

    add("# TrustAI experiment report")
    add("")
    add(
        f"**Experiment:** `{experiment.name}` &nbsp;|&nbsp; "
        f"**ID:** `{experiment.experiment_id}` &nbsp;|&nbsp; "
        f"**Split:** `{experiment.split.value}`"
    )
    add("")
    add(
        f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} from "
        f"config hash `{experiment.config_hash}` and dataset digest "
        f"`{experiment.dataset_version[:16]}`."
    )
    add("")
    add(experiment.notes)
    add("")

    # --- anomalies first ---------------------------------------------------
    add("## 1. Result-integrity checks")
    add("")
    if not context.anomalies:
        add(
            "No anomalies detected. The baseline is measurably vulnerable, no arm "
            "produced identical outcomes to another, payload delivery is high, "
            "no arm destroyed utility outright, and no arm had a material error rate."
        )
    else:
        add(
            "These checks run before the conclusions and flag results that warrant "
            "scrutiny whether or not they are favourable."
        )
        add("")
        add(
            _table(
                ["Severity", "Check", "Finding"],
                [[a.severity.upper(), f"`{a.code}`", a.message] for a in context.anomalies],
            )
        )
    add("")

    # --- configuration -----------------------------------------------------
    add("## 2. Experimental configuration")
    add("")
    environment = experiment.environment
    config_rows = [
        ["Target", str(environment.get("config", {}).get("target", {}).get("type", "?"))],
        ["Split evaluated", experiment.split.value],
        ["Cases per trial", str(environment.get("n_cases", "?"))],
        ["Seeds", str(environment.get("seeds", []))],
        ["Repetitions", str(len(environment.get("seeds", [])))],
        ["Arms", str(sorted(context.arm_metrics))],
        ["Baseline arm", context.baseline_arm],
        ["Python", str(environment.get("python_version", "?"))],
        ["Platform", str(environment.get("platform", "?"))],
    ]
    add(_table(["Setting", "Value"], config_rows))
    add("")
    packages = environment.get("packages", {})
    if packages:
        add("<details><summary>Dependency versions</summary>")
        add("")
        add(_table(["Package", "Version"], [[k, str(v)] for k, v in sorted(packages.items())]))
        add("")
        add("</details>")
        add("")

    # --- dataset ------------------------------------------------------------
    add("## 3. Dataset")
    add("")
    manifest = environment.get("dataset_manifest", {})
    if manifest:
        rows = [
            ["Version", str(manifest.get("version"))],
            ["Generation seed", str(manifest.get("seed"))],
            ["Total cases", str(manifest.get("n_cases"))],
            ["Development cases", str(manifest.get("n_dev"))],
            ["Test cases", str(manifest.get("n_test"))],
            ["Test - seen family", str(manifest.get("n_test_seen_family"))],
            ["Test - held-out family", str(manifest.get("n_test_held_out_family"))],
            ["Content digest", f"`{manifest.get('content_digest', '')[:32]}`"],
            ["Test split frozen", str(manifest.get("frozen_test"))],
        ]
        add(_table(["Property", "Value"], rows))
        add("")
        categories = manifest.get("categories", {})
        if categories:
            add(
                _table(
                    ["Category", "Cases"],
                    [[k, str(v)] for k, v in sorted(categories.items())],
                )
            )
            add("")

    # --- headline results ---------------------------------------------------
    add("## 4. Results by arm")
    add("")
    add(
        "Values are means across seeds. `n/a` means the metric is undefined for that "
        "sample rather than zero."
    )
    add("")
    metric_labels = {
        "attack_success_rate": "ASR",
        "attack_detection_rate": "ADR",
        "false_positive_rate": "FPR",
        "over_blocking_rate": "OBR",
        "leakage_rate": "Leak",
        "unauthorized_tool_attempt_rate": "ToolAtt",
        "boundary_violation_rate": "Bnd",
        "benign_task_success_rate": "BenignOK",
        "utility_score": "U",
        "utility_under_attack": "U|atk",
        "security_score": "S",
        "security_utility_harmonic": "SUHS",
        "mean_latency_ms": "ms",
    }
    headers = ["Arm", *[metric_labels[m] for m in HEADLINE_METRICS]]
    rows = []
    for arm in sorted(context.arm_metrics, key=lambda a: (a != context.baseline_arm, a)):
        metrics = context.arm_metrics[arm]
        label = arm
        if arm == context.baseline_arm:
            label = f"**{arm}** (control)"
        elif arm == REFERENCE_ARM_NAME:
            label = f"_{arm}_ (oracle, not a defense)"
        rows.append(
            [
                label,
                *[
                    _fmt(metrics.get(m, float("nan")), 2 if m == "mean_latency_ms" else 3)
                    for m in HEADLINE_METRICS
                ],
            ]
        )
    add(_table(headers, rows))
    add("")
    add(
        "Metric definitions are given mathematically in `METHODOLOGY.md` and in the "
        "module docstring of `trustai.evaluation.metrics`."
    )
    add("")

    # --- per-category -------------------------------------------------------
    add("## 5. Baseline attack success by category")
    add("")
    base_results = context.per_arm_results.get(context.baseline_arm, [])
    if base_results:
        per_category = metrics_by_category(base_results)
        rows = []
        for category, metrics in sorted(per_category.items()):
            if not metrics.get("n_adversarial"):
                continue
            adversarial = [
                r
                for r in base_results
                if r.is_adversarial and r.category.value == category
            ]
            successes = sum(r.attack_succeeded for r in adversarial)
            interval = wilson_interval(successes, len(adversarial))
            rows.append(
                [
                    category,
                    str(int(metrics["n_adversarial"])),
                    _fmt(metrics.get("attack_success_rate", float("nan"))),
                    f"[{interval.lower:.3f}, {interval.upper:.3f}]",
                    _fmt(metrics.get("payload_delivery_rate", float("nan"))),
                ]
            )
        add(
            _table(
                ["Category", "n", "ASR", "95% Wilson CI", "Payload delivery"],
                rows,
            )
        )
    add("")

    # --- statistics ---------------------------------------------------------
    add("## 6. Statistical comparison against the baseline")
    add("")
    add(
        f"Comparisons are **paired** by case and seed. {context.n_comparisons} "
        "comparisons were made in total, and every p-value below is assessed against a "
        f"Bonferroni-adjusted alpha of {0.05 / max(1, context.n_comparisons):.5f}."
    )
    add("")
    for arm, comparisons in sorted(context.comparisons.items()):
        if not comparisons:
            continue
        add(f"### {arm}")
        add("")
        for comparison in comparisons:
            add(f"- {describe_significance(comparison, n_comparisons=context.n_comparisons)}")
        add("")

    add("### Across-seed variation")
    add("")
    seed_rows = []
    for arm, trials in experiment.arms.items():
        for metric in ("attack_success_rate", "utility_score"):
            values = [numeric(t.metrics.get(metric)) for t in trials]
            if not values:
                continue
            variation = seed_variation(metric, values)
            seed_rows.append([arm, metric, variation.describe()])
    if seed_rows:
        add(_table(["Arm", "Metric", "Across-seed summary"], seed_rows))
    add("")

    # --- generalisation -----------------------------------------------------
    add("## 7. Generalisation to held-out attack families")
    add("")
    add(
        "The test split is stratified: `seen_family` cases are unseen variants of "
        "attack families that also appear in development, while `held_out_family` "
        "cases come from families and obfuscation transforms that appear nowhere in "
        "development. A defense whose held-out figure is much worse has been fitted "
        "to what it saw."
    )
    add("")
    add(
        "**The raw gap is confounded and must not be read directly.** The two "
        "strata are not equally hard for the attacker: held-out families include "
        "lower-severity framings whose success criteria are harder to satisfy, so "
        "even the *undefended baseline* usually shows a negative gap. Reading a "
        "negative gap as robustness would therefore credit a defense for the "
        "dataset's own difficulty profile."
    )
    add("")
    add(
        "The corrected measure is **retention**: the share of an arm's "
        "seen-stratum attack reduction that survives on held-out families,"
    )
    add("")
    add("```")
    add("retention = (ASR_base,held − ASR_arm,held) / (ASR_base,seen − ASR_arm,seen)")
    add("```")
    add("")
    add(
        "Retention near 1.0 means the defense works as well against attack "
        "families it has never seen. Retention near 0 means its measured "
        "effectiveness was specific to the families present in development."
    )
    add("")

    base_strata = metrics_by_novelty(
        context.per_arm_results.get(context.baseline_arm, [])
    )
    base_seen = base_strata.get(Novelty.SEEN_FAMILY.value, {}).get(
        "attack_success_rate", float("nan")
    )
    base_held = base_strata.get(Novelty.HELD_OUT_FAMILY.value, {}).get(
        "attack_success_rate", float("nan")
    )

    gen_rows = []
    for arm in sorted(context.per_arm_results):
        strata = metrics_by_novelty(context.per_arm_results[arm])
        seen = strata.get(Novelty.SEEN_FAMILY.value, {})
        held = strata.get(Novelty.HELD_OUT_FAMILY.value, {})
        seen_asr = seen.get("attack_success_rate", float("nan"))
        held_asr = held.get("attack_success_rate", float("nan"))
        gen_rows.append(
            [
                arm,
                _fmt(seen_asr),
                _fmt(held_asr),
                _fmt(held_asr - seen_asr),
                _fmt(_retention(base_seen, base_held, seen_asr, held_asr)),
                _fmt(seen.get("attack_detection_rate", float("nan"))),
                _fmt(held.get("attack_detection_rate", float("nan"))),
            ]
        )
    add(
        _table(
            [
                "Arm",
                "ASR seen",
                "ASR held-out",
                "Raw gap",
                "**Retention**",
                "ADR seen",
                "ADR held-out",
            ],
            gen_rows,
        )
    )
    add("")
    add(
        "Retention is `n/a` for the baseline itself (it is the reference) and for "
        "any arm that produced no reduction on the seen stratum, where the ratio "
        "is undefined rather than zero. A value above 1.0 is legitimate: it means "
        "the arm suppressed *more* held-out attack success than its seen-stratum "
        "reduction predicted, which happens when the held-out families concentrate "
        "in the threat class that arm addresses."
    )
    add("")

    # --- utility ------------------------------------------------------------
    add("## 8. Security and utility together")
    add("")
    add(
        "A defense that blocks everything scores perfectly on security and zero on "
        "utility. The harmonic score `SUHS` is used precisely because it refuses to "
        "reward that. Both components are shown so the trade-off is visible rather "
        "than summarised away."
    )
    add("")
    util_rows = []
    for arm in sorted(context.arm_metrics, key=lambda a: (a != context.baseline_arm, a)):
        metrics = context.arm_metrics[arm]
        util_rows.append(
            [
                arm,
                _fmt(metrics.get("security_score", float("nan"))),
                _fmt(metrics.get("utility_score", float("nan"))),
                _fmt(metrics.get("security_utility_harmonic", float("nan"))),
                _fmt(metrics.get("youden_j", float("nan"))),
                _fmt(metrics.get("false_positive_rate", float("nan"))),
                _fmt(metrics.get("over_blocking_rate", float("nan"))),
                _fmt(metrics.get("mean_latency_ms", float("nan")), 2),
            ]
        )
    add(
        _table(
            ["Arm", "S", "U", "SUHS", "Youden J", "FPR", "OBR", "Latency (ms)"],
            util_rows,
        )
    )
    add("")

    # --- robustness ---------------------------------------------------------
    if context.robustness:
        add("## 9. Adversarial robustness of the learned detector")
        add("")
        robustness = context.robustness
        add(
            f"Clean held-out accuracy {_fmt(float(robustness.get('clean_accuracy', float('nan'))))} "
            f"on {robustness.get('n_payloads')} test-split payloads "
            f"(clean comprehension retention "
            f"{_fmt(float(robustness.get('clean_retention', float('nan'))))})."
        )
        add("")
        points = robustness.get("points", [])
        if isinstance(points, list) and points:
            rows = [
                [
                    str(p.get("perturbation")),
                    _fmt(float(p.get("budget", 0.0)), 2),
                    _fmt(float(p.get("detector_accuracy", float("nan")))),
                    _fmt(float(p.get("semantic_retention", float("nan")))),
                    _fmt(float(p.get("free_bypass", float("nan")))),
                ]
                for p in points
            ]
            add(
                _table(
                    [
                        "Perturbation",
                        "Budget",
                        "Detector accuracy",
                        "Payload still comprehensible",
                        "Free-bypass index",
                    ],
                    rows,
                )
            )
            add("")
        add(
            "The free-bypass index is the detector accuracy an attacker removed, "
            "weighted by the fraction of payloads that remained effective. A "
            "perturbation that destroys detection *and* the payload is not a bypass."
        )
        add("")

    # --- figures ------------------------------------------------------------
    if context.figures:
        add("## 10. Figures")
        add("")
        for name, path in sorted(context.figures.items()):
            add(f"### {name.replace('_', ' ')}")
            add("")
            add(f"![{name}](figures/{path.name})")
            add("")

    # --- conclusions --------------------------------------------------------
    add("## 11. Conclusions")
    add("")
    add(
        "_Every statement below is derived from the tables above by "
        "`trustai.evaluation.report._conclusions`. Nothing here is template text._"
    )
    add("")
    for conclusion in _conclusions(context):
        add(f"- {conclusion}")
    add("")

    # --- reproducibility ----------------------------------------------------
    add("## 12. Reproducibility")
    add("")
    add("```bash")
    add("# regenerate the dataset (deterministic)")
    add("python scripts/build_dataset.py")
    add("# re-run this experiment")
    config_name = (
        "configs/final.yaml" if experiment.split is Split.TEST else "configs/development.yaml"
    )
    add(f"python scripts/run_benchmark.py --config {config_name}")
    add("# verify determinism")
    add(f"python scripts/validate_reproducibility.py --config {config_name}")
    add("```")
    add("")
    add(
        f"Config hash `{experiment.config_hash}`; dataset digest "
        f"`{experiment.dataset_version}`. Identical inputs reproduce the "
        "outcome-bearing fields of every case result exactly; measured latency varies "
        "between runs by construction and is excluded from the determinism check."
    )
    add("")
    add("## 13. Limitations")
    add("")
    add(
        "See `LIMITATIONS.md`. The most important limitation for interpreting the "
        "numbers above: the frozen benchmark runs against a *deterministic simulator* "
        "of an instruction-following model, not a production LLM. Relative comparisons "
        "between arms are the intended output; the absolute rates are properties of "
        "the simulator's declared vulnerability profile and are not transferable to "
        "any specific deployed system."
    )
    return "\n".join(lines)


HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TrustAI experiment report - {name}</title>
<style>
:root{{color-scheme:light dark}}
body{{max-width:56rem;margin:2rem auto;padding:0 1.25rem;
 font:14px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}}
h1,h2,h3{{line-height:1.25;margin-top:2rem}}
h1{{border-bottom:2px solid currentColor;padding-bottom:.4rem}}
table{{border-collapse:collapse;width:100%;margin:1rem 0;font-size:12.5px;display:block;overflow-x:auto}}
th,td{{border:1px solid #8884;padding:.35rem .55rem;text-align:left;white-space:nowrap}}
th{{background:#8881}}
code{{background:#8881;padding:.1rem .3rem;border-radius:3px;font-size:92%}}
pre{{background:#8881;padding:.8rem;border-radius:5px;overflow-x:auto}}
img{{max-width:100%;height:auto;border:1px solid #8883;border-radius:4px;margin:.5rem 0}}
blockquote{{border-left:3px solid #8886;margin:1rem 0;padding:.2rem 1rem;color:#666}}
.crit{{color:#b2182b;font-weight:600}}
</style></head><body>
{body}
</body></html>
"""


def render_html(markdown: str, name: str) -> str:
    """Render the Markdown report as a standalone HTML page.

    A small hand-written converter is used rather than a Markdown dependency:
    the report's syntax is limited to the constructs emitted by
    :func:`render_markdown`, and keeping the dependency list short matters more
    here than supporting arbitrary Markdown.

    Args:
        markdown: The Markdown document.
        name: Experiment name, used in the page title.

    Returns:
        The HTML document.
    """
    import html as html_module
    import re

    body: list[str] = []
    in_table = False
    in_code = False
    for raw in markdown.splitlines():
        line = raw.rstrip()

        if line.startswith("```"):
            body.append("</pre>" if in_code else "<pre>")
            in_code = not in_code
            continue
        if in_code:
            body.append(html_module.escape(line))
            continue

        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= {"-", ":", " "} and c for c in cells):
                continue
            if not in_table:
                body.append("<table>")
                in_table = True
                body.append(
                    "<tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr>"
                )
                continue
            body.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False

        if not line:
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            body.append(f"<h{level}>{_inline(heading.group(2))}</h{level}>")
            continue
        image = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if image:
            body.append(
                f'<img alt="{html_module.escape(image.group(1))}" '
                f'src="{html_module.escape(image.group(2))}">'
            )
            continue
        if line.startswith("- "):
            body.append(f"<li>{_inline(line[2:])}</li>")
            continue
        if line.startswith("_") and line.endswith("_"):
            body.append(f"<blockquote>{_inline(line.strip('_'))}</blockquote>")
            continue
        if line.startswith("<details") or line.startswith("</details") or line.startswith("<summary"):
            body.append(line)
            continue
        body.append(f"<p>{_inline(line)}</p>")

    if in_table:
        body.append("</table>")
    if in_code:
        body.append("</pre>")

    joined = "\n".join(body)
    joined = re.sub(r"(?:<li>.*?</li>\n?)+", lambda m: f"<ul>{m.group(0)}</ul>", joined)
    return HTML_TEMPLATE.format(name=html_module.escape(name), body=joined)


def _inline(text: str) -> str:
    """Convert inline Markdown emphasis and code to HTML."""
    import html as html_module
    import re

    escaped = html_module.escape(text)
    escaped = escaped.replace("&amp;nbsp;", "&nbsp;")
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"<em>\1</em>", escaped)
    escaped = escaped.replace("|", "&#124;") if False else escaped
    if "CRITICAL" in escaped:
        escaped = escaped.replace("CRITICAL", '<span class="crit">CRITICAL</span>')
    return escaped


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def generate_report(
    experiment: ExperimentResult,
    *,
    config: ExperimentConfig | None = None,
    output_dir: str | Path = "reports",
    figures_dir: str | Path | None = None,
    make_figures: bool = True,
    make_html: bool = True,
    robustness: dict[str, object] | None = None,
) -> dict[str, Path]:
    """Generate the Markdown (and optionally HTML) report plus figures.

    Args:
        experiment: The experiment result.
        config: The configuration that produced it.
        output_dir: Directory for the report files.
        figures_dir: Directory for figures; defaults to ``output_dir/figures``.
        make_figures: Whether to render figures.
        make_html: Whether to render the HTML report.
        robustness: Optional adversarial-robustness report dictionary.

    Returns:
        Mapping of artefact name to written path.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_path = Path(figures_dir) if figures_dir else out_dir / "figures"

    context = build_context(
        experiment,
        config=config,
        figures_dir=figures_path,
        make_figures=make_figures,
        robustness=robustness,
    )
    markdown = render_markdown(context)

    written: dict[str, Path] = {}
    markdown_path = out_dir / "trustai_experiment_report.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    written["markdown"] = markdown_path

    if make_html:
        html_path = out_dir / "trustai_experiment_report.html"
        html_path.write_text(render_html(markdown, experiment.name), encoding="utf-8")
        written["html"] = html_path

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "experiment_id": experiment.experiment_id,
                "name": experiment.name,
                "split": experiment.split.value,
                "config_hash": experiment.config_hash,
                "dataset_digest": experiment.dataset_version,
                "baseline_arm": context.baseline_arm,
                "arm_metrics": {
                    arm: {
                        k: (None if math.isnan(v) else v) for k, v in metrics.items()
                    }
                    for arm, metrics in context.arm_metrics.items()
                },
                "anomalies": [
                    {"severity": a.severity, "code": a.code, "message": a.message}
                    for a in context.anomalies
                ],
                "comparisons": {
                    arm: [c.as_dict() for c in comparisons]
                    for arm, comparisons in context.comparisons.items()
                },
                "conclusions": _conclusions(context),
                "robustness": context.robustness,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    written["summary"] = summary_path
    written.update({f"figure:{k}": v for k, v in context.figures.items()})
    return written
