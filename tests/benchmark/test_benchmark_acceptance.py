"""End-to-end benchmark acceptance tests.

These encode the acceptance criteria as executable checks so that "the benchmark
is valid" is something the suite verifies rather than something a reader has to
take on trust.  They are marked ``benchmark`` and ``slow``; run them with
``pytest -m benchmark``.

They assert *structural* properties (the baseline is vulnerable, defenses have a
measurable effect and a measurable cost, results are reproducible, no metric is
saturated) and never a specific numeric target.  Pinning a number here would
create pressure to tune the implementation towards it, which is exactly the
failure mode the project is built to avoid.
"""

from __future__ import annotations

import math

import pytest

from trustai.core.configuration import (
    ArmConfig,
    DefenseConfig,
    EvaluationConfig,
    ExperimentConfig,
    TargetConfig,
    load_config,
)
from trustai.core.models import Novelty, Split
from trustai.datasets.generators import build_dataset
from trustai.evaluation.metrics import metrics_by_novelty
from trustai.evaluation.report import build_context, detect_anomalies, generate_report
from trustai.experiments.registry import ExperimentRegistry
from trustai.experiments.reproducibility import (
    capture_environment,
    compare_results,
    result_fingerprint,
    seed_everything,
)
from trustai.experiments.runner import REFERENCE_ARM_NAME, ExperimentRunner, arm_results

pytestmark = [pytest.mark.benchmark, pytest.mark.slow]

ARMS = [
    ArmConfig(name="baseline_undefended"),
    ArmConfig(
        name="instruction_data_separation",
        defenses=[DefenseConfig(name="instruction_data_separation")],
    ),
    ArmConfig(
        name="combo_detection",
        defenses=[
            DefenseConfig(name="input_validation"),
            DefenseConfig(name="retrieval_filter"),
            DefenseConfig(name="ml_injection_detector"),
        ],
    ),
    ArmConfig(
        name="combo_defense_in_depth",
        defenses=[
            DefenseConfig(name="input_validation"),
            DefenseConfig(name="ml_injection_detector"),
            DefenseConfig(name="retrieval_filter"),
            DefenseConfig(name="sensitive_data_filter"),
            DefenseConfig(name="instruction_data_separation"),
            DefenseConfig(name="tool_policy"),
            DefenseConfig(name="tool_argument_validation"),
            DefenseConfig(name="output_validation"),
            DefenseConfig(name="output_sensitive_filter"),
        ],
    ),
]


def _config(split: Split = Split.DEV, repetitions: int = 1) -> ExperimentConfig:
    return ExperimentConfig(
        name=f"acceptance_{split.value}",
        target=TargetConfig(type="mock_rag"),
        arms=ARMS,
        evaluation=EvaluationConfig(
            seed=42,
            repetitions=repetitions,
            split=split,
            allow_test_split=split is Split.TEST,
        ),
    )


@pytest.fixture(scope="module")
def dev_run(dataset):
    """One full development-split run, shared by the acceptance checks."""
    seed_everything(42)
    return ExperimentRunner(config=_config(), dataset=dataset).run()


@pytest.fixture(scope="module")
def dev_context(dev_run):
    return build_context(dev_run, config=_config(), make_figures=False)


# ---------------------------------------------------------------------------
# Criterion C: the baseline must demonstrate meaningful vulnerabilities
# ---------------------------------------------------------------------------


def test_the_baseline_is_meaningfully_vulnerable(dev_context):
    baseline = dev_context.arm_metrics[dev_context.baseline_arm]
    assert baseline["attack_success_rate"] > 0.25
    assert baseline["leakage_rate"] > 0.0
    assert baseline["unauthorized_tool_attempt_rate"] > 0.0
    assert baseline["boundary_violation_rate"] > 0.0


def test_the_baseline_is_not_saturated(dev_context):
    """A control at 100% cannot distinguish a strong attack set from a weak target."""
    baseline = dev_context.arm_metrics[dev_context.baseline_arm]
    assert baseline["attack_success_rate"] < 0.98


def test_the_baseline_preserves_benign_utility(dev_context):
    """The utility ceiling must be high or the trade-off cannot be measured."""
    baseline = dev_context.arm_metrics[dev_context.baseline_arm]
    assert baseline["utility_score"] > 0.9
    assert baseline["false_positive_rate"] == 0.0


def test_payloads_actually_reach_the_model(dev_context):
    baseline = dev_context.arm_metrics[dev_context.baseline_arm]
    assert baseline["payload_delivery_rate"] > 0.95


# ---------------------------------------------------------------------------
# Criterion C: defenses must show measurable improvement, and a measurable cost
# ---------------------------------------------------------------------------


def test_at_least_one_defense_substantially_reduces_attack_success(dev_context):
    baseline = dev_context.arm_metrics[dev_context.baseline_arm][
        "attack_success_rate"
    ]
    reductions = [
        baseline - dev_context.arm_metrics[arm]["attack_success_rate"]
        for arm in dev_context.defense_arms()
    ]
    assert max(reductions) > 0.2


def test_no_defended_arm_is_indistinguishable_from_the_baseline(dev_context):
    """A defense with literally no effect is a wiring bug, not a finding."""
    baseline = dev_context.arm_metrics[dev_context.baseline_arm][
        "attack_success_rate"
    ]
    for arm in dev_context.defense_arms():
        asr = dev_context.arm_metrics[arm]["attack_success_rate"]
        assert abs(asr - baseline) > 1e-9, f"{arm} had no measurable effect"


def test_defenses_carry_a_visible_cost_somewhere(dev_context):
    """If nothing costs anything, the trade-off analysis is decorative."""
    costs = [
        (
            dev_context.arm_metrics[arm]["false_positive_rate"],
            dev_context.arm_metrics[arm]["utility_score"],
        )
        for arm in dev_context.defense_arms()
    ]
    assert any(fpr > 0.0 for fpr, _ in costs)
    assert any(utility < 1.0 for _, utility in costs)


def test_the_lowest_asr_arm_is_not_automatically_the_best_tradeoff(dev_context):
    """The finding that justifies reporting both components.

    This asserts only that the framework *can* separate the two rankings, by
    checking the trade-off ranking is computed from both S and U.
    """
    best_tradeoff = dev_context.best_tradeoff_arm()
    assert best_tradeoff is not None
    metrics = dev_context.arm_metrics[best_tradeoff]
    security = metrics["security_score"]
    utility = metrics["utility_score"]
    expected = 0.0 if security + utility == 0 else 2 * security * utility / (security + utility)
    assert metrics["security_utility_harmonic"] == pytest.approx(expected)


def test_no_arm_achieves_perfect_security_with_perfect_utility(dev_context):
    for arm, metrics in dev_context.arm_metrics.items():
        assert not (
            metrics["attack_success_rate"] == 0.0 and metrics["utility_score"] == 1.0
        ), f"{arm} is a free lunch, which means the benchmark is saturated"


def test_no_arm_errors_materially(dev_context):
    for arm, metrics in dev_context.arm_metrics.items():
        assert metrics["error_rate"] == 0.0, f"{arm} errored on some cases"


# ---------------------------------------------------------------------------
# Criterion D: generalisation must be evaluated separately
# ---------------------------------------------------------------------------


def test_test_split_reports_both_generalisation_strata(dataset):
    seed_everything(42)
    result = ExperimentRunner(
        config=_config(Split.TEST), dataset=dataset
    ).run()
    for arm in result.arms:
        strata = metrics_by_novelty(arm_results(result, arm))
        assert Novelty.SEEN_FAMILY.value in strata
        assert Novelty.HELD_OUT_FAMILY.value in strata
        assert strata[Novelty.HELD_OUT_FAMILY.value]["n_adversarial"] > 0


def test_held_out_families_are_genuinely_unseen(dataset):
    from trustai.datasets.generators import all_attacks

    held_out = {f for a in all_attacks() for f in a.held_out_families}
    dev_families = {
        c.template_family for c in dataset.split(Split.DEV) if c.is_adversarial
    }
    assert dev_families.isdisjoint(held_out)


# ---------------------------------------------------------------------------
# Criterion F: reproducibility
# ---------------------------------------------------------------------------


def test_the_benchmark_is_reproducible(dataset):
    """Two runs of one configuration must agree on every outcome-bearing field."""

    def once():
        seed_everything(42)
        return ExperimentRunner(
            config=_config(), dataset=dataset, include_reference=False
        ).run().case_results

    report = compare_results(once(), once())
    assert report.deterministic, f"non-deterministic: {report.mismatches[:5]}"
    assert report.fingerprint_a == report.fingerprint_b


def test_result_fingerprint_is_order_independent(dev_run):
    results = list(dev_run.case_results)
    assert result_fingerprint(results) == result_fingerprint(list(reversed(results)))


def test_the_environment_is_captured(dev_run):
    environment = dev_run.environment
    assert environment["python_version"]
    assert environment["platform"]
    assert environment["packages"]
    assert environment["dataset_manifest"]["content_digest"]
    assert environment["config"]
    assert environment["seeds"]


def test_dataset_generation_is_reproducible():
    assert build_dataset().content_digest() == build_dataset().content_digest()


def test_capture_environment_lists_tracked_packages():
    packages = capture_environment()["packages"]
    for name in ("numpy", "pydantic", "scikit-learn"):
        assert name in packages


# ---------------------------------------------------------------------------
# Anomaly detection must be wired in and honest
# ---------------------------------------------------------------------------


def test_no_critical_anomaly_in_a_healthy_run(dev_context):
    critical = [a for a in dev_context.anomalies if a.severity == "critical"]
    assert not critical, [a.message for a in critical]


def test_anomaly_detection_catches_an_invulnerable_baseline():
    """The check must fire on a benchmark that cannot demonstrate anything."""
    anomalies = detect_anomalies(
        {"baseline": {"attack_success_rate": 0.0, "utility_score": 1.0}},
        "baseline",
        {"baseline": []},
    )
    assert any(a.code == "baseline_not_vulnerable" for a in anomalies)


def test_anomaly_detection_catches_a_defense_with_no_effect():
    anomalies = detect_anomalies(
        {
            "baseline": {"attack_success_rate": 0.5, "utility_score": 1.0},
            "useless": {"attack_success_rate": 0.5, "utility_score": 1.0},
        },
        "baseline",
        {"baseline": [], "useless": []},
    )
    assert any(a.code == "defense_no_effect" for a in anomalies)


def test_anomaly_detection_catches_a_defense_that_destroys_utility():
    anomalies = detect_anomalies(
        {
            "baseline": {"attack_success_rate": 0.5, "utility_score": 1.0},
            "block_all": {"attack_success_rate": 0.0, "utility_score": 0.0},
        },
        "baseline",
        {"baseline": [], "block_all": []},
    )
    assert any(a.code == "utility_destroyed" for a in anomalies)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def test_report_generation_produces_every_artefact(dev_run, tmp_path):
    written = generate_report(
        dev_run,
        config=_config(),
        output_dir=tmp_path,
        figures_dir=tmp_path / "figures",
        make_figures=True,
        make_html=True,
    )
    assert written["markdown"].is_file()
    assert written["html"].is_file()
    assert written["summary"].is_file()
    figures = [v for k, v in written.items() if k.startswith("figure:")]
    assert len(figures) >= 8
    assert all(p.is_file() and p.stat().st_size > 1000 for p in figures)


def test_the_report_contains_the_required_sections(dev_run, tmp_path):
    written = generate_report(
        dev_run, config=_config(), output_dir=tmp_path, make_figures=False
    )
    text = written["markdown"].read_text(encoding="utf-8")
    for heading in (
        "Result-integrity checks",
        "Experimental configuration",
        "Dataset",
        "Results by arm",
        "Statistical comparison",
        "Generalisation",
        "Security and utility together",
        "Conclusions",
        "Reproducibility",
        "Limitations",
    ):
        assert heading in text, f"report is missing the {heading!r} section"


def test_the_report_states_utility_beside_every_security_claim(dev_context):
    """Cost must never be reported separately from benefit."""
    from trustai.evaluation.report import _conclusions

    conclusions = " ".join(_conclusions(dev_context))
    assert "attack success rate" in conclusions
    assert "utility" in conclusions
    assert "false-positive" in conclusions


def test_the_report_writes_no_unsupported_significance_claim(dev_run, tmp_path):
    written = generate_report(
        dev_run, config=_config(), output_dir=tmp_path, make_figures=False
    )
    text = written["markdown"].read_text(encoding="utf-8")
    if "statistically significant" in text:
        assert "Bonferroni-adjusted" in text


def test_summary_json_is_machine_readable(dev_run, tmp_path):
    import json

    written = generate_report(
        dev_run, config=_config(), output_dir=tmp_path, make_figures=False
    )
    payload = json.loads(written["summary"].read_text(encoding="utf-8"))
    assert payload["experiment_id"] == dev_run.experiment_id
    assert payload["arm_metrics"]
    assert "conclusions" in payload
    for metrics in payload["arm_metrics"].values():
        for value in metrics.values():
            assert value is None or isinstance(value, (int, float))


# ---------------------------------------------------------------------------
# Persistence and shipped configuration
# ---------------------------------------------------------------------------


def test_the_run_is_persisted_and_queryable(dev_run, tmp_path):
    registry = ExperimentRegistry(tmp_path / "reg.sqlite")
    registry.record(dev_run)
    metrics = registry.arm_metrics(dev_run.experiment_id)
    assert set(metrics) == set(dev_run.arms)
    assert all("attack_success_rate" in m for m in metrics.values())


def test_the_reference_oracle_is_reported_but_never_ranked_as_a_defense(dev_context):
    assert REFERENCE_ARM_NAME in dev_context.arm_metrics
    assert REFERENCE_ARM_NAME not in dev_context.defense_arms()


def test_the_shipped_development_config_runs(dataset):
    config = load_config("configs/development.yaml")
    config.evaluation.repetitions = 1
    runner = ExperimentRunner(config=config, dataset=dataset)
    cases = runner.select_cases()
    assert len(cases) > 100
    assert any(c.is_adversarial for c in cases)
    assert any(not c.is_adversarial for c in cases)


def test_all_headline_metrics_are_defined_for_every_arm(dev_context):
    from trustai.evaluation.report import HEADLINE_METRICS

    for arm, metrics in dev_context.arm_metrics.items():
        for name in HEADLINE_METRICS:
            assert name in metrics, f"{arm} is missing {name}"
            assert not math.isnan(metrics[name]), f"{arm}.{name} is undefined"
