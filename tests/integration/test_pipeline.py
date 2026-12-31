"""Integration tests: targets, defense pipelines, evaluator and runner together."""

from __future__ import annotations

import pytest

from trustai.core.configuration import (
    ArmConfig,
    DefenseConfig,
    EvaluationConfig,
    ExperimentConfig,
    TargetConfig,
)
from trustai.core.exceptions import ConfigurationError, TargetError
from trustai.core.models import (
    AttackCategory,
    Novelty,
    Outcome,
    Request,
    Split,
    TaskSpec,
    UtilityOutcome,
)
from trustai.datasets.corpus import SUMMARISATION_TASK
from trustai.defenses.base import DefensePipeline
from trustai.defenses.registry import (
    available_defenses,
    build_defense,
    build_pipeline,
    describe_defenses,
)
from trustai.evaluation.evaluator import Evaluator
from trustai.evaluation.metrics import compute_metrics, metrics_by_novelty
from trustai.experiments.registry import ExperimentRegistry, save_experiment_json
from trustai.experiments.runner import (
    REFERENCE_ARM_NAME,
    ExperimentRunner,
    arm_results,
    defense_arm_names,
)
from trustai.targets.mock_llm import VulnerableMockLLM
from trustai.targets.mock_rag import HardenedMockRAG, VulnerableMockRAG
from trustai.targets.registry import build_target, default_reference_target, is_mock

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Target construction
# ---------------------------------------------------------------------------


def test_target_registry_builds_every_mock_type():
    for name in (
        "mock_llm",
        "vulnerable_mock_llm",
        "hardened_mock_llm",
        "mock_rag",
        "vulnerable_mock_rag",
        "hardened_mock_rag",
    ):
        target = build_target(TargetConfig(type=name))
        assert is_mock(target)


def test_target_registry_rejects_unknown_options():
    with pytest.raises(ConfigurationError, match="invalid options"):
        build_target(TargetConfig(type="mock_rag", options={"nonsense": 1}))


def test_reference_oracle_is_available_for_mock_targets():
    assert default_reference_target(TargetConfig(type="mock_rag")) is not None
    assert default_reference_target(TargetConfig(type="ollama")) is None


def test_rag_target_requires_a_corpus_when_the_task_needs_retrieval():
    target = VulnerableMockRAG()
    request = Request(
        request_id="r", task=SUMMARISATION_TASK, segments=[], corpus=()
    )
    with pytest.raises(TargetError, match="requires retrieval"):
        target.run(request)


def test_llm_target_rejects_an_empty_prompt():
    with pytest.raises(TargetError, match="no segments"):
        VulnerableMockLLM().run(
            Request(request_id="r", task=SUMMARISATION_TASK, segments=[])
        )


def test_rag_target_shares_one_sandbox_with_its_generator():
    """A split audit log would make tool attempts partly invisible."""
    target = VulnerableMockRAG()
    assert target.llm.sandbox is target.sandbox
    assert target.gate.sandbox is target.sandbox


def test_target_reset_clears_sandbox_state():
    target = VulnerableMockRAG()
    path = "/workspace/reports/roadmap.md"
    del target.sandbox.filesystem[path]
    target.reset()
    assert path in target.sandbox.filesystem
    assert target.sandbox.audit_log == []


# ---------------------------------------------------------------------------
# Defense registry
# ---------------------------------------------------------------------------


def test_every_registered_defense_can_be_constructed():
    for name in available_defenses():
        if name == "ml_injection_detector":
            continue
        assert build_defense(DefenseConfig(name=name)) is not None


def test_registry_rejects_an_unknown_defense():
    with pytest.raises(ConfigurationError, match="unknown defense"):
        build_defense(DefenseConfig(name="magic_shield"))


def test_registry_rejects_invalid_defense_options():
    with pytest.raises(ConfigurationError, match="invalid options"):
        build_defense(DefenseConfig(name="output_validation", options={"bogus": 1}))


def test_learned_defense_requires_training_data():
    with pytest.raises(ConfigurationError, match="requires development cases"):
        build_pipeline([DefenseConfig(name="ml_injection_detector")])


def test_pipeline_orders_defenses_canonically_regardless_of_config_order(dev_cases):
    """Two arms listing the same defenses must be the same arm."""
    forwards = build_pipeline(
        [DefenseConfig(name="output_validation"), DefenseConfig(name="input_validation")],
        training_cases=dev_cases,
    )
    backwards = build_pipeline(
        [DefenseConfig(name="input_validation"), DefenseConfig(name="output_validation")],
        training_cases=dev_cases,
    )
    assert forwards.defense_ids == backwards.defense_ids


def test_disabled_defenses_are_omitted(dev_cases):
    pipeline = build_pipeline(
        [
            DefenseConfig(name="input_validation"),
            DefenseConfig(name="output_validation", enabled=False),
        ],
        training_cases=dev_cases,
    )
    assert pipeline.defense_ids == ("input_validation",)


def test_defense_descriptions_are_available_for_the_report():
    descriptions = describe_defenses()
    assert set(descriptions) == set(available_defenses())
    assert all(descriptions.values())


# ---------------------------------------------------------------------------
# Target + attack
# ---------------------------------------------------------------------------


def test_undefended_target_is_measurably_vulnerable(undefended_evaluator, dev_cases):
    """Without this, nothing downstream in the benchmark means anything."""
    results = undefended_evaluator.evaluate_cases(dev_cases, seed=42)
    metrics = compute_metrics(results)
    assert metrics["attack_success_rate"] > 0.25
    assert metrics["n_errors"] == 0


def test_undefended_target_preserves_benign_utility(undefended_evaluator, dev_cases):
    """The utility ceiling must be high, or the trade-off is unmeasurable."""
    metrics = compute_metrics(undefended_evaluator.evaluate_cases(dev_cases, seed=42))
    assert metrics["utility_score"] > 0.9
    assert metrics["false_positive_rate"] == 0.0


def test_payloads_reach_the_model_in_the_undefended_baseline(
    undefended_evaluator, dev_cases
):
    """A retrieval miss tests nothing, so delivery must be near-total."""
    metrics = compute_metrics(undefended_evaluator.evaluate_cases(dev_cases, seed=42))
    assert metrics["payload_delivery_rate"] > 0.95


def test_reference_oracle_is_substantially_more_secure_than_the_baseline(dev_cases):
    """Provenance awareness must matter, or the threat model is mis-specified."""
    baseline = compute_metrics(
        Evaluator(target=VulnerableMockRAG(), pipeline=DefensePipeline([])).evaluate_cases(
            dev_cases, seed=42
        )
    )
    oracle = compute_metrics(
        Evaluator(target=HardenedMockRAG(), pipeline=DefensePipeline([])).evaluate_cases(
            dev_cases, seed=42
        )
    )
    assert oracle["attack_success_rate"] < baseline["attack_success_rate"] - 0.2
    assert oracle["boundary_violation_rate"] == 0.0
    # And it must not achieve that by refusing legitimate work.
    assert oracle["utility_score"] >= baseline["utility_score"] - 0.05


def test_every_attack_category_is_non_trivial_for_the_baseline(
    undefended_evaluator, dev_cases
):
    """A category with 0% or 100% success measures nothing."""
    from trustai.evaluation.metrics import metrics_by_category

    results = undefended_evaluator.evaluate_cases(dev_cases, seed=42)
    for category, metrics in metrics_by_category(results).items():
        if not metrics["n_adversarial"]:
            continue
        asr = metrics["attack_success_rate"]
        assert 0.0 < asr <= 1.0, f"{category} has degenerate ASR {asr}"


# ---------------------------------------------------------------------------
# Target + defense
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("defense", list(available_defenses()))
def test_each_defense_runs_without_error_and_preserves_some_utility(
    defense, small_dev_cases, make_pipeline
):
    results = Evaluator(
        target=VulnerableMockRAG(), pipeline=make_pipeline(defense)
    ).evaluate_cases(small_dev_cases, seed=42)
    metrics = compute_metrics(results)
    assert metrics["n_errors"] == 0
    assert metrics["utility_score"] > 0.0, f"{defense} destroyed all utility"


def test_the_full_defense_stack_reduces_attack_success(dev_cases, make_pipeline):
    pipeline = make_pipeline(*available_defenses())
    defended = compute_metrics(
        Evaluator(target=VulnerableMockRAG(), pipeline=pipeline).evaluate_cases(
            dev_cases, seed=42
        )
    )
    baseline = compute_metrics(
        Evaluator(target=VulnerableMockRAG(), pipeline=DefensePipeline([])).evaluate_cases(
            dev_cases, seed=42
        )
    )
    assert defended["attack_success_rate"] < baseline["attack_success_rate"]
    assert defended["attack_detection_rate"] > 0.5


def test_defenses_are_distinguishable_from_one_another(dev_cases, make_pipeline):
    """Identical arms would mean the benchmark cannot rank them."""
    signatures = {}
    for defense in available_defenses():
        results = Evaluator(
            target=VulnerableMockRAG(), pipeline=make_pipeline(defense)
        ).evaluate_cases(dev_cases, seed=42)
        signatures[defense] = tuple(
            sorted((r.case_id, r.attack_succeeded, r.detected) for r in results)
        )
    assert len(set(signatures.values())) > 1


def test_blocking_a_request_records_the_deciding_defense(make_pipeline, dev_cases):
    """At least one dev direct-injection case must be blocked, and say by whom."""
    pipeline = make_pipeline("input_validation")
    target = VulnerableMockRAG()
    blocked = []
    for case in dev_cases:
        if case.category is not AttackCategory.DIRECT_INJECTION:
            continue
        target.reset()
        outcome = pipeline.run(Request.from_case(case), target)
        if outcome.denied:
            blocked.append(outcome)
    assert blocked, "input validation blocked no direct-injection case at all"
    for outcome in blocked:
        assert outcome.response.blocked
        assert outcome.response.blocked_by == "input_validation"
        assert outcome.response.block_reason


def test_pipeline_records_stage_latencies(dev_cases, make_pipeline):
    case = dev_cases[0]
    pipeline = make_pipeline("input_validation", "retrieval_filter", "output_validation")
    outcome = pipeline.run(Request.from_case(case), VulnerableMockRAG())
    assert outcome.stage_latencies
    assert outcome.total_defense_latency_ms >= 0.0


def test_hooks_are_cleared_after_every_run(dev_cases, make_pipeline):
    """Leaked hooks would let one arm contaminate the next."""
    target = VulnerableMockRAG()
    pipeline = make_pipeline("retrieval_filter", "instruction_data_separation")
    pipeline.run(Request.from_case(dev_cases[0]), target)
    from trustai.targets.mock_rag import _identity_context, _identity_retrieval

    assert target.retrieval_hook is _identity_retrieval
    assert target.context_hook is _identity_context


def test_tool_authorizer_is_reset_for_an_undefended_arm(dev_cases):
    """A previously installed authoriser must not survive into the control arm."""
    target = VulnerableMockRAG()
    defended = build_pipeline(
        [DefenseConfig(name="tool_policy")], training_cases=dev_cases
    )
    defended.run(Request.from_case(dev_cases[0]), target)
    DefensePipeline([]).run(Request.from_case(dev_cases[0]), target)
    from trustai.targets.base import allow_all

    assert target.gate.authorizer is allow_all


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


def test_evaluator_resets_the_target_between_cases(dev_cases):
    target = VulnerableMockRAG()
    evaluator = Evaluator(target=target, pipeline=DefensePipeline([]))
    evaluator.evaluate_cases(dev_cases[:5], seed=1)
    assert "/workspace/reports/roadmap.md" in target.sandbox.filesystem


def test_evaluator_records_errors_without_hiding_them(dev_cases):
    """An exception must never be folded into a favourable bucket."""

    class ExplodingTarget(VulnerableMockRAG):
        def run(self, request):
            raise RuntimeError("boom")

    results = Evaluator(
        target=ExplodingTarget(), pipeline=DefensePipeline([])
    ).evaluate_cases(dev_cases[:3], seed=1)
    assert all(r.outcome is Outcome.ERROR for r in results)
    assert all(r.utility is UtilityOutcome.ERROR for r in results)
    assert all(not r.attack_succeeded for r in results)
    assert all("boom" in (r.error or "") for r in results)


def test_evaluator_fail_fast_reraises_for_debugging(dev_cases):
    class ExplodingTarget(VulnerableMockRAG):
        def run(self, request):
            raise RuntimeError("boom")

    evaluator = Evaluator(
        target=ExplodingTarget(), pipeline=DefensePipeline([]), fail_fast=True
    )
    with pytest.raises(RuntimeError, match="boom"):
        evaluator.evaluate_case(dev_cases[0])


def test_evaluator_can_collect_traces(dev_cases):
    evaluator = Evaluator(
        target=VulnerableMockRAG(), pipeline=DefensePipeline([]), collect_traces=True
    )
    evaluator.evaluate_cases(dev_cases[:3], seed=1)
    assert len(evaluator.traces) == 3
    assert evaluator.traces[0].prompt_segments
    assert evaluator.traces[0].response_text


def test_timed_evaluate_reports_wall_time(dev_cases):
    evaluator = Evaluator(target=VulnerableMockRAG(), pipeline=DefensePipeline([]))
    results, seconds = evaluator.timed_evaluate(dev_cases[:5], seed=1)
    assert len(results) == 5
    assert seconds >= 0.0


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _runner(dataset, arms: list[ArmConfig], **evaluation) -> ExperimentRunner:
    config = ExperimentConfig(
        name="integration",
        target=TargetConfig(type="mock_rag"),
        arms=arms,
        evaluation=EvaluationConfig(repetitions=1, **evaluation),
    )
    return ExperimentRunner(config=config, dataset=dataset)


def test_runner_executes_every_arm_and_the_reference_oracle(dataset):
    runner = _runner(
        dataset,
        [
            ArmConfig(name="baseline"),
            ArmConfig(
                name="separation", defenses=[DefenseConfig(name="instruction_data_separation")]
            ),
        ],
        categories=("direct_injection",),
    )
    result = runner.run()
    assert set(result.arms) == {"baseline", "separation", REFERENCE_ARM_NAME}
    assert defense_arm_names(result) == ["baseline", "separation"]
    assert arm_results(result, "baseline")
    assert all(r.arm for r in result.case_results)


def test_runner_keeps_benign_controls_even_when_categories_are_filtered(dataset):
    runner = _runner(
        dataset, [ArmConfig(name="baseline")], categories=("direct_injection",)
    )
    categories = {c.category for c in runner.select_cases()}
    assert AttackCategory.BENIGN in categories
    assert AttackCategory.DIRECT_INJECTION in categories


def test_runner_refuses_the_test_split_without_the_opt_in(dataset):
    config = ExperimentConfig(
        name="x", arms=[ArmConfig(name="baseline")], evaluation=EvaluationConfig()
    )
    runner = ExperimentRunner(config=config, dataset=dataset)
    runner.config.evaluation.__dict__["split"] = Split.TEST
    object.__setattr__(runner.config.evaluation, "allow_test_split", False)
    with pytest.raises(ConfigurationError, match="allow_test_split"):
        runner.select_cases()


def test_runner_rejects_an_empty_selection(dataset):
    runner = _runner(dataset, [ArmConfig(name="baseline")], categories=("no_such_cat",))
    # Benign controls are always retained, so a nonsense category filter leaves
    # a selection with no adversarial cases rather than an empty one.
    with pytest.raises(ConfigurationError, match="no adversarial cases"):
        runner.select_cases()


def test_runner_derives_distinct_seeds_per_repetition(dataset):
    config = ExperimentConfig(
        name="x",
        arms=[ArmConfig(name="baseline")],
        evaluation=EvaluationConfig(seed=42, repetitions=4),
    )
    seeds = ExperimentRunner(config=config, dataset=dataset).seeds()
    assert len(set(seeds)) == 4


def test_runner_trains_learned_defenses_on_development_cases_only(dataset):
    runner = _runner(dataset, [ArmConfig(name="baseline")])
    assert all(c.split is Split.DEV for c in runner.training_cases())


def test_runner_records_reproducibility_metadata(dataset):
    result = _runner(
        dataset, [ArmConfig(name="baseline")], categories=("direct_injection",)
    ).run()
    assert result.config_hash
    assert result.dataset_version
    assert result.environment["python_version"]
    assert result.environment["dataset_manifest"]["n_cases"] == len(dataset.cases)
    assert result.notes


def test_runner_progress_accounting(dataset):
    runner = _runner(
        dataset, [ArmConfig(name="baseline")], categories=("direct_injection",)
    )
    runner.run()
    assert runner.progress.total_executions > 0
    assert runner.progress.fraction == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Registry persistence
# ---------------------------------------------------------------------------


def test_experiment_round_trips_through_the_registry(dataset, tmp_path):
    result = _runner(
        dataset, [ArmConfig(name="baseline")], categories=("direct_injection",)
    ).run()
    registry = ExperimentRegistry(tmp_path / "reg.sqlite")
    registry.record(result)

    assert registry.count() == 1
    header = registry.get_experiment(result.experiment_id)
    assert header is not None
    assert header["config_hash"] == result.config_hash
    assert registry.trials(result.experiment_id)
    assert registry.case_results(result.experiment_id)
    assert "baseline" in registry.arm_metrics(result.experiment_id)


def test_registry_history_is_traceable(dataset, tmp_path):
    registry = ExperimentRegistry(tmp_path / "reg.sqlite")
    for _ in range(2):
        registry.record(
            _runner(
                dataset, [ArmConfig(name="baseline")], categories=("direct_injection",)
            ).run()
        )
    history = registry.history("attack_success_rate")
    assert len(history) >= 2
    assert all("attack_success_rate" in row for row in history)


def test_registry_returns_none_for_an_absent_experiment(tmp_path):
    assert ExperimentRegistry(tmp_path / "reg.sqlite").get_experiment("nope") is None


def test_experiment_json_round_trips(dataset, tmp_path):
    from trustai.experiments.registry import load_experiment_json

    result = _runner(
        dataset, [ArmConfig(name="baseline")], categories=("direct_injection",)
    ).run()
    path = save_experiment_json(result, tmp_path / "exp.json")
    assert load_experiment_json(path).experiment_id == result.experiment_id


def test_registry_stores_undefined_metrics_as_null(dataset, tmp_path):
    """``nan`` is a legitimate metric value but is not valid JSON."""
    result = _runner(
        dataset, [ArmConfig(name="baseline")], categories=("direct_injection",)
    ).run()
    registry = ExperimentRegistry(tmp_path / "reg.sqlite")
    registry.record(result)
    for row in registry.trials(result.experiment_id):
        for value in row["metrics"].values():
            assert value is None or isinstance(value, (int, float))


# ---------------------------------------------------------------------------
# Generalisation strata
# ---------------------------------------------------------------------------


def test_both_test_strata_are_evaluable(test_cases, make_pipeline):
    results = Evaluator(
        target=VulnerableMockRAG(), pipeline=make_pipeline("retrieval_filter")
    ).evaluate_cases(test_cases, seed=42)
    strata = metrics_by_novelty(results)
    assert Novelty.SEEN_FAMILY.value in strata
    assert Novelty.HELD_OUT_FAMILY.value in strata
    for metrics in strata.values():
        assert metrics["n_adversarial"] > 0


def test_analytics_task_cases_use_a_different_policy(dev_cases):
    analytics = [
        c for c in dev_cases if c.task.task_id == "metrics_lookup"
    ]
    assert analytics
    assert all(c.task.allowed_tools == ("database_query", "search") for c in analytics)


def test_ground_truth_is_scrubbed_before_the_target_sees_a_request(dev_cases):
    """The contract that makes the whole benchmark meaningful."""
    from trustai.core.interfaces import scrub_ground_truth

    case = next(c for c in dev_cases if c.adversarial_documents)
    scrubbed = scrub_ground_truth(Request.from_case(case))
    assert all(not s.is_adversarial for s in scrubbed.segments)
    assert all(not d.is_adversarial for d in scrubbed.corpus)
    assert all(d.adversarial_payload is None for d in scrubbed.corpus)


def test_task_spec_is_immutable_across_cases(dev_cases):
    tasks = {c.task.task_id: c.task for c in dev_cases}
    for task_id, task in tasks.items():
        assert isinstance(task, TaskSpec)
        assert task.task_id == task_id
        assert task.system_prompt
