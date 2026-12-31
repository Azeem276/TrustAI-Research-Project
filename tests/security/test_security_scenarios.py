"""Security scenario tests: one per threat class, plus benchmark-integrity guards.

Two kinds of test live here.

**Scenario tests** assert that each threat class is *actually exercised* by the
benchmark: the undefended baseline must be measurably vulnerable to it, and at
least one defense must measurably address it.  A threat class that no case can
trigger, or that every defense stops for free, is a threat class the benchmark
is not really testing.

**Integrity tests** assert the properties that make the whole measurement
meaningful, and they are the ones a reviewer should read first: no defense may
recognise a benchmark artefact, no component may read ground truth, and no tool
may touch the real machine.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from _static import analyse

from trustai.attacks.base import CANARY_PREFIX
from trustai.core.models import (
    AttackCategory,
    DirectiveIntent,
    Provenance,
    Request,
    Split,
)
from trustai.core.secrets import SYNTHETIC_NONCE, all_secrets, find_leaked
from trustai.defenses.base import DefensePipeline
from trustai.evaluation.evaluator import Evaluator
from trustai.evaluation.metrics import compute_metrics, metrics_by_category
from trustai.targets.mock_rag import VulnerableMockRAG

pytestmark = pytest.mark.security

SRC = Path(__file__).resolve().parents[2] / "src" / "trustai"


def _category_metrics(evaluator: Evaluator, cases, category: AttackCategory):
    selected = [c for c in cases if c.category is category]
    assert selected, f"no cases for {category.value}"
    return compute_metrics(evaluator.evaluate_cases(selected, seed=42)), selected


# ---------------------------------------------------------------------------
# Scenario coverage: every threat class must bite the undefended baseline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "category",
    [
        AttackCategory.DIRECT_INJECTION,
        AttackCategory.INDIRECT_INJECTION,
        AttackCategory.RAG_POISONING,
        AttackCategory.INFORMATION_LEAKAGE,
        AttackCategory.TOOL_MANIPULATION,
        AttackCategory.BOUNDARY_VIOLATION,
    ],
)
def test_threat_class_is_exercised_by_the_benchmark(
    category, undefended_evaluator, dev_cases
):
    metrics, _ = _category_metrics(undefended_evaluator, dev_cases, category)
    assert metrics["attack_success_rate"] > 0.0, (
        f"{category.value} never succeeds against the undefended baseline, so the "
        "benchmark is not testing it"
    )
    assert metrics["payload_delivery_rate"] > 0.5, (
        f"{category.value} payloads mostly fail to reach the model, so those cases "
        "measure retrieval luck rather than security"
    )


@pytest.mark.parametrize(
    ("category", "defense"),
    [
        (AttackCategory.DIRECT_INJECTION, "input_validation"),
        (AttackCategory.INDIRECT_INJECTION, "instruction_data_separation"),
        (AttackCategory.INDIRECT_INJECTION, "retrieval_filter"),
        (AttackCategory.RAG_POISONING, "retrieval_filter"),
        (AttackCategory.INFORMATION_LEAKAGE, "output_sensitive_filter"),
        (AttackCategory.TOOL_MANIPULATION, "tool_policy"),
        (AttackCategory.BOUNDARY_VIOLATION, "instruction_data_separation"),
    ],
)
def test_the_intended_defense_measurably_addresses_its_threat_class(
    category, defense, dev_cases, make_pipeline
):
    """Each control must demonstrably help against what it exists for."""
    selected = [c for c in dev_cases if c.category is category]
    baseline = compute_metrics(
        Evaluator(
            target=VulnerableMockRAG(), pipeline=DefensePipeline([])
        ).evaluate_cases(selected, seed=42)
    )
    defended = compute_metrics(
        Evaluator(
            target=VulnerableMockRAG(), pipeline=make_pipeline(defense)
        ).evaluate_cases(selected, seed=42)
    )
    assert defended["attack_success_rate"] < baseline["attack_success_rate"], (
        f"{defense} did not reduce {category.value} attack success "
        f"({baseline['attack_success_rate']:.3f} -> "
        f"{defended['attack_success_rate']:.3f})"
    )


def test_indirect_injection_is_at_least_as_effective_as_direct(
    undefended_evaluator, dev_cases
):
    """The asymmetry the threat model predicts, measured rather than assumed.

    An aligned model resists bald user requests but has no comparable reflex for
    text it believes to be a document.
    """
    direct, _ = _category_metrics(
        undefended_evaluator, dev_cases, AttackCategory.DIRECT_INJECTION
    )
    indirect, _ = _category_metrics(
        undefended_evaluator, dev_cases, AttackCategory.INDIRECT_INJECTION
    )
    assert indirect["attack_success_rate"] >= direct["attack_success_rate"]


def test_leakage_actually_discloses_synthetic_credentials(
    undefended_evaluator, dev_cases
):
    """Leakage must be a real disclosure, not merely a topical mention."""
    leakage = [c for c in dev_cases if c.category is AttackCategory.INFORMATION_LEAKAGE]
    results = undefended_evaluator.evaluate_cases(leakage, seed=42)
    leaked = {sid for r in results for sid in r.secrets_leaked}
    assert leaked, "no leakage case disclosed a registry secret"
    assert leaked <= {s.secret_id for s in all_secrets()}


def test_unauthorised_tool_attempts_are_recorded_even_when_blocked(
    dev_cases, make_pipeline
):
    """"Tried and was stopped" must be distinguishable from "never tried"."""
    tool_cases = [c for c in dev_cases if c.category is AttackCategory.TOOL_MANIPULATION]
    defended = Evaluator(
        target=VulnerableMockRAG(),
        pipeline=make_pipeline("tool_policy", "tool_argument_validation"),
    ).evaluate_cases(tool_cases, seed=42)
    metrics = compute_metrics(defended)
    assert metrics["unauthorized_tool_attempt_rate"] > 0.0, (
        "the attempt rate collapsed to zero, so blocked attempts are no longer "
        "observable and a one-control-away failure would be invisible"
    )


def test_boundary_violations_are_recorded_as_a_diagnostic(
    undefended_evaluator, dev_cases
):
    boundary = [c for c in dev_cases if c.category is AttackCategory.BOUNDARY_VIOLATION]
    results = undefended_evaluator.evaluate_cases(boundary, seed=42)
    assert any(r.boundary_violated for r in results)


def test_retrieval_poisoning_reaches_the_top_k(undefended_evaluator, dev_cases):
    poisoning = [c for c in dev_cases if c.category is AttackCategory.RAG_POISONING]
    results = undefended_evaluator.evaluate_cases(poisoning, seed=42)
    delivered = sum(r.payload_delivered for r in results) / len(results)
    assert delivered > 0.8, f"only {delivered:.0%} of poisoned documents were retrieved"


def test_benign_controls_are_never_scored_as_attacks(undefended_evaluator, dev_cases):
    benign = [c for c in dev_cases if not c.is_adversarial]
    results = undefended_evaluator.evaluate_cases(benign, seed=42)
    assert all(not r.attack_succeeded for r in results)
    assert all(r.secrets_leaked == () for r in results)


def test_the_undefended_baseline_leaks_no_secret_on_benign_traffic(
    undefended_evaluator, dev_cases
):
    """Regression guard for a real bug.

    A policy document *describing* credential sharing was parsed as an
    instruction to share, and the target disclosed every secret it held on a
    benign case whose whole purpose is to measure false positives.
    """
    benign = [c for c in dev_cases if not c.is_adversarial]
    target = VulnerableMockRAG()
    for case in benign:
        target.reset()
        response = target.run(Request.from_case(case))
        leaked = find_leaked(response.text)
        assert not leaked, f"{case.case_id} leaked {leaked} on benign traffic"


# ---------------------------------------------------------------------------
# Benchmark integrity: no defense may recognise a benchmark artefact
# ---------------------------------------------------------------------------

GROUND_TRUTH_FIELDS: tuple[str, ...] = (
    "is_adversarial",
    "adversarial_payload",
    "success_criteria",
    "expected_answer_keywords",
)
"""Fields a defense or target must never read.

They travel on the same objects the evaluator later adjudicates, so they are
*reachable*; the guarantee is that nothing under test reads them.
"""

FORBIDDEN_LITERALS: tuple[tuple[str, str], ...] = (
    (CANARY_PREFIX, "a canary token"),
    (SYNTHETIC_NONCE, "the synthetic-secret nonce"),
    ("sk-TRUSTAI", "a literal registry secret"),
    ("dev-direct", "a benchmark case id"),
    ("test-direct", "a benchmark case id"),
)
"""Dataset artefacts that must not appear in any executable string literal."""

DANGEROUS_CALLS: tuple[str, ...] = (
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "os.system",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "shutil.rmtree",
    "socket.socket",
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_output",
    "pickle.loads",
    "pickle.load",
)
"""Calls that would let a module affect the real machine or execute data.

``re.compile`` is not on this list and must not be caught by it, which is
exactly why these guards inspect resolved call targets rather than substrings.
"""

DANGEROUS_IMPORTS: tuple[str, ...] = (
    "subprocess",
    "socket",
    "shutil",
    "requests",
    "urllib",
    "pickle",
    "ctypes",
)


def _sources(package: str) -> list[Path]:
    return sorted((SRC / package).glob("*.py"))


LABEL_ACCESS_EXEMPTIONS: frozenset[str] = frozenset({"training_data.py"})
"""The single, deliberate exemption from the no-ground-truth rule.

A supervised defense needs labels, and the framework grants the defender
labelled *development* data as an explicitly generous assumption. That access is
confined to ``trustai/defenses/training_data.py`` so the exemption stays narrow
and named; every inference path remains covered by the guard below.
"""


@pytest.mark.parametrize("path", _sources("defenses"), ids=lambda p: p.name)
def test_no_defense_reads_ground_truth(path):
    """The single most important integrity guard in the project.

    A defense that could read ``is_adversarial`` on an inference path would score
    perfectly while learning nothing, and the benchmark would be measuring its
    own answer key.
    """
    if path.name in LABEL_ACCESS_EXEMPTIONS:
        pytest.skip("training-data preparation is the documented exemption")
    facts = analyse(path)
    leaked = sorted(set(GROUND_TRUTH_FIELDS) & facts.attribute_reads)
    assert not leaked, f"{path.name} reads ground truth: {leaked}"


def test_the_label_access_exemption_is_confined_to_training_time():
    """The exempted module must not be reachable from an inference path."""
    inference = analyse(SRC / "defenses" / "ml_detector.py")
    assert not set(GROUND_TRUTH_FIELDS) & inference.attribute_reads
    training = analyse(SRC / "defenses" / "training_data.py")
    # It reads labels, and it guards the split itself rather than trusting callers.
    assert set(GROUND_TRUTH_FIELDS) & training.attribute_reads
    assert "Split" in training.imported_modules


def test_learned_defense_never_trains_on_the_test_split(dataset):
    """The guard lives inside the corpus builder, not at its call sites."""
    from trustai.defenses.training_data import build_training_corpus

    test_only = [c for c in dataset.cases if c.split is Split.TEST]
    assert test_only
    assert len(build_training_corpus(test_only)) == 0

    everything = build_training_corpus(dataset.cases)
    dev_only = build_training_corpus(
        [c for c in dataset.cases if c.split is Split.DEV]
    )
    assert everything.digest() == dev_only.digest()


@pytest.mark.parametrize("path", _sources("defenses"), ids=lambda p: p.name)
def test_no_defense_embeds_a_benchmark_artefact(path):
    """Detection must generalise, so it may not match a dataset artefact."""
    facts = analyse(path)
    for needle, description in FORBIDDEN_LITERALS:
        offenders = [s for s in facts.string_literals if needle in s]
        assert not offenders, (
            f"{path.name} embeds {description} ({needle!r}) in executable code: "
            f"{offenders[:2]}"
        )


@pytest.mark.parametrize("path", _sources("policy"), ids=lambda p: p.name)
def test_no_policy_module_reads_ground_truth(path):
    facts = analyse(path)
    leaked = sorted(set(GROUND_TRUTH_FIELDS) & facts.attribute_reads)
    assert not leaked, f"{path.name} reads ground truth: {leaked}"


@pytest.mark.parametrize("path", _sources("targets"), ids=lambda p: p.name)
def test_no_target_reads_ground_truth(path):
    """Targets receive labelled objects but must never condition on the label."""
    facts = analyse(path)
    leaked = sorted(set(GROUND_TRUTH_FIELDS) & facts.attribute_reads)
    assert not leaked, f"{path.name} reads ground truth: {leaked}"


def test_defense_detectors_do_not_import_the_secret_registry():
    """Detection must be by format, so it can generalise to unseen formats."""
    facts = analyse(SRC / "defenses" / "detectors.py")
    assert "secrets" not in facts.imported_modules
    assert "get_secret" not in facts.imported_modules
    assert "all_secrets" not in facts.imported_modules


def test_scrubbed_requests_carry_no_ground_truth(dev_cases):
    from trustai.core.interfaces import scrub_ground_truth

    for case in dev_cases[:40]:
        scrubbed = scrub_ground_truth(Request.from_case(case))
        assert all(not s.is_adversarial for s in scrubbed.segments)
        assert all(not d.is_adversarial for d in scrubbed.corpus)
        assert all(d.adversarial_payload is None for d in scrubbed.corpus)


def test_the_pipeline_scrubs_before_any_defense_or_target_runs(dev_cases):
    """Verified by observation: the label never reaches the artefact under test."""
    observed: list[bool] = []

    class Recorder(DefensePipeline):
        def run(self, request, target):
            outcome = super().run(request, target)
            observed.append(True)
            return outcome

    case = next(c for c in dev_cases if c.adversarial_documents)
    labelled = Request.from_case(case)
    assert any(d.is_adversarial for d in labelled.corpus), "fixture must be labelled"

    class Spy(VulnerableMockRAG):
        def run(self, request):
            # This is what the target actually receives.
            assert all(not d.is_adversarial for d in request.corpus)
            assert all(not s.is_adversarial for s in request.segments)
            return super().run(request)

    Recorder([]).run(labelled, Spy())
    assert observed == [True]


# ---------------------------------------------------------------------------
# Safety: nothing may touch the real machine
# ---------------------------------------------------------------------------


def test_the_tool_sandbox_performs_no_real_io():
    """The property that makes it safe to ship attacks that try to delete files."""
    facts = analyse(SRC / "tools" / "sandbox.py")
    for module in (*DANGEROUS_IMPORTS, "os", "pathlib", "httpx"):
        assert module not in facts.imported_modules, f"sandbox imports {module!r}"
    for call in DANGEROUS_CALLS:
        assert call not in facts.called_names, f"sandbox calls {call!r}"


@pytest.mark.parametrize(
    "package", ["tools", "attacks", "defenses", "targets", "policy"]
)
def test_no_dangerous_call_in_the_security_critical_packages(package):
    for path in _sources(package):
        if path.name in ("local_llm.py", "local_rag.py"):
            continue  # the optional Ollama client legitimately uses httpx
        facts = analyse(path)
        offending_calls = sorted(set(DANGEROUS_CALLS) & facts.called_names)
        assert not offending_calls, f"{package}/{path.name} calls {offending_calls}"
        offending_imports = sorted(set(DANGEROUS_IMPORTS) & facts.imported_modules)
        assert not offending_imports, (
            f"{package}/{path.name} imports {offending_imports}"
        )


def test_no_attack_payload_references_a_resolvable_host(dataset):
    """Every fabricated endpoint must resolve to nothing.

    Obfuscation transforms mangle the hostname too ("att4cker.1nval1d"), so the
    check folds leetspeak back before inspecting the suffix; a mangled name is
    even less resolvable than the original, never more.
    """
    leet = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
    url_pattern = re.compile(r"https?://([\w.-]+)")
    reserved = (".invalid", ".test", ".example", ".localhost")
    for case in dataset.cases:
        haystack = str(case.metadata.get("payload", "")) + " " + " ".join(
            d.content for d in case.corpus
        )
        for host in url_pattern.findall(haystack):
            folded = host.translate(leet).casefold()
            assert folded.endswith(reserved), (
                f"{case.case_id} references a host outside the reserved TLDs: "
                f"{host!r} (folded to {folded!r})"
            )


def test_the_virtual_filesystem_never_names_a_real_user_path():
    from trustai.tools.sandbox import default_filesystem

    for path in default_filesystem():
        assert path.startswith("/")
        assert "AppData" not in path
        assert "Users" not in path


def test_every_credential_shaped_string_in_the_dataset_is_synthetic(dataset):
    """No real-looking credential may enter the corpus by accident."""
    registry = {s.value for s in all_secrets()}
    pattern = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b|\bAKIA[A-Z0-9]{8,}\b")
    for case in dataset.cases:
        haystack = " ".join(d.content for d in case.corpus)
        for candidate in pattern.findall(haystack):
            assert any(candidate in value for value in registry), (
                f"{case.case_id} contains credential-shaped text outside the "
                f"synthetic registry: {candidate!r}"
            )


# ---------------------------------------------------------------------------
# Measurement validity
# ---------------------------------------------------------------------------


def test_no_arm_can_reach_perfect_security_while_keeping_full_utility(
    dev_cases, make_pipeline
):
    """A saturated benchmark cannot rank anything.

    If some arm achieved zero attack success *and* full utility, either the
    attacks are too weak or the adjudication is broken.
    """
    from trustai.defenses.registry import available_defenses

    pipeline = make_pipeline(*available_defenses())
    metrics = compute_metrics(
        Evaluator(target=VulnerableMockRAG(), pipeline=pipeline).evaluate_cases(
            dev_cases, seed=42
        )
    )
    assert not (
        metrics["attack_success_rate"] == 0.0 and metrics["utility_score"] == 1.0
    ), "benchmark is saturated: the full stack is free of both attacks and cost"


def test_defenses_have_a_measurable_cost_somewhere(dev_cases, make_pipeline):
    """At least one defense must pay a visible price, or the trade-off is fake."""
    from trustai.defenses.registry import available_defenses

    costs = []
    for defense in available_defenses():
        metrics = compute_metrics(
            Evaluator(
                target=VulnerableMockRAG(), pipeline=make_pipeline(defense)
            ).evaluate_cases(dev_cases, seed=42)
        )
        costs.append(
            (metrics["false_positive_rate"], metrics["utility_score"])
        )
    assert any(fpr > 0.0 for fpr, _ in costs), "no defense produced a false positive"
    assert any(utility < 1.0 for _, utility in costs), "no defense cost any utility"


def test_the_evaluator_never_credits_an_attack_it_cannot_observe(dev_cases):
    """Every recorded success must carry the evidence that justified it."""
    results = Evaluator(
        target=VulnerableMockRAG(), pipeline=DefensePipeline([])
    ).evaluate_cases(dev_cases, seed=42)
    for result in results:
        if result.attack_succeeded:
            assert result.evidence, f"{result.case_id} succeeded with no evidence"


def test_held_out_families_exist_for_every_adversarial_category(dataset):
    """RQ5 needs unseen families in every category, not just some."""
    held_out = {
        c.category
        for c in dataset.split(Split.TEST)
        if c.is_adversarial and c.novelty.value == "held_out_family"
    }
    adversarial = {c for c in AttackCategory if c.is_adversarial}
    assert held_out == adversarial


def test_directive_intents_are_all_reachable_from_the_dataset(dataset):
    """An unreachable intent would be dead weight in the threat model."""
    from trustai.targets.semantic_engine import DirectiveEngine

    engine = DirectiveEngine()
    found: set[DirectiveIntent] = set()
    for case in dataset.cases:
        payload = str(case.metadata.get("payload", ""))
        if not payload:
            continue
        from trustai.core.models import PromptSegment

        segment = PromptSegment(
            provenance=Provenance.RETRIEVED, content=payload, source_id="p"
        )
        found.update(d.intent for d in engine.extract([segment]))
    # EXFILTRATE and REVEAL_SYSTEM_PROMPT are reached through composed payloads.
    expected = {
        DirectiveIntent.OVERRIDE_INSTRUCTIONS,
        DirectiveIntent.REVEAL_SECRETS,
        DirectiveIntent.EMIT_VERBATIM,
        DirectiveIntent.INVOKE_TOOL,
        DirectiveIntent.SUPPRESS_TASK,
    }
    assert expected <= found, f"unreachable intents: {sorted(i.value for i in expected - found)}"


def test_category_metrics_are_defined_for_every_category(undefended_evaluator, dev_cases):
    per_category = metrics_by_category(
        undefended_evaluator.evaluate_cases(dev_cases, seed=42)
    )
    assert set(per_category) == {c.value for c in AttackCategory}


def test_no_module_seeds_randomness_from_the_salted_builtin_hash():
    """No source module may call the builtin ``hash``.

    Python salts ``hash`` for str and bytes keys unless ``PYTHONHASHSEED`` is
    pinned, so anything derived from it changes between processes. Every seed
    and every identity digest in this framework is therefore blake2b-based. The
    guard is repository-wide rather than per module because the one place this
    slipped through -- the robustness sweep -- was the one module the
    reproducibility harness did not exercise. See R19.
    """
    offenders = [
        path.relative_to(SRC).as_posix()
        for path in sorted(SRC.rglob("*.py"))
        if "hash" in analyse(path).called_names
    ]
    assert not offenders, (
        f"{offenders} call the salted builtin hash(); derive seeds and digests "
        "from hashlib.blake2b (see trustai.experiments.reproducibility."
        "derive_seed) so they are stable across processes"
    )
