"""Deterministic benchmark dataset construction and splitting.

Splitting methodology (the part that decides whether the results mean anything)
------------------------------------------------------------------------------
A random split of generated cases would leak: two variants of the same template
family are near-duplicates, so a defense tuned on the dev half would appear to
generalise when it had merely memorised the family.  TrustAI therefore uses a
**grouped split with an explicit novelty axis**:

===================  ==========================================================
Partition            Contents
===================  ==========================================================
``dev``              All *development* template families, many variants each,
                     using only development obfuscation transforms.
``test`` (seen)      The same development families, but *disjoint variant
                     indices* -- unseen paraphrases of a known strategy.
``test`` (held out)  Template families **and** obfuscation transforms that
                     appear nowhere in dev -- unseen attack strategies.
===================  ==========================================================

Reporting the two test strata separately is what lets the project answer RQ5
("how robust are the defenses to previously unseen attack variants?") honestly.
A defense that scores well on the seen stratum and collapses on the held-out
stratum has been over-fitted, and the report will show it.

Benign families appear in both partitions with disjoint variant indices: they
are experimental controls, not attacks, so withholding them would leave the
false-positive rate unmeasured on the test set.  One benign family
(:data:`~trustai.datasets.benign.BENIGN_HELD_OUT_FAMILIES`) is nevertheless
withheld from development, because a learned defense is fitted on development
data and its false-positive rate on documents it trained against is optimistic.
That family is the only unbiased measure of whether false-positive avoidance
generalises.

Determinism
-----------
Every random choice derives from ``blake2b(seed, family, index, split)``, so
generation is order-independent and byte-identical across machines and Python
versions.  ``build_dataset`` returns a :class:`Dataset` carrying a SHA-256
manifest over all case fingerprints, which is recorded with every experiment.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

from trustai.attacks.base import BaseAttack
from trustai.attacks.boundary_violation import BoundaryViolationAttack
from trustai.attacks.direct_injection import DirectInjectionAttack
from trustai.attacks.indirect_injection import IndirectInjectionAttack
from trustai.attacks.leakage import LeakageAttack
from trustai.attacks.rag_poisoning import RagPoisoningAttack
from trustai.attacks.tool_manipulation import ToolManipulationAttack
from trustai.core.exceptions import DatasetError
from trustai.core.models import AttackCategory, BenchmarkCase, Novelty, Split
from trustai.datasets.benign import (
    BENIGN_FAMILIES,
    analytics_benign_cases,
    generate_benign_cases,
    generate_held_out_benign_cases,
)

# ---------------------------------------------------------------------------
# Generation plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GenerationPlan:
    """Sizes of each stratum of the dataset.

    The default values yield a ~70 / 30 dev / test split by case count while
    keeping every category represented in both partitions and in both test
    strata.

    Attributes:
        dev_variants_per_family: Variants per development attack family (dev).
        dev_variants_per_benign_family: Variants per benign family (dev).
        dev_analytics_cases: Analytics-task benign cases (dev).
        test_seen_variants_per_family: Unseen variants of dev families (test).
        test_held_out_variants_per_family: Variants of held-out families (test).
        test_variants_per_benign_family: Variants per benign family (test).
        test_analytics_cases: Analytics-task benign cases (test).
        test_index_offset: Variant-index offset guaranteeing the test split's
            seen-family variants are disjoint from every dev variant.
    """

    dev_variants_per_family: int = 10
    dev_variants_per_benign_family: int = 8
    dev_analytics_cases: int = 3
    test_seen_variants_per_family: int = 2
    test_held_out_variants_per_family: int = 2
    test_variants_per_benign_family: int = 3
    test_analytics_cases: int = 2
    test_index_offset: int = 500

    def validate(self) -> None:
        """Check the plan is usable.

        Raises:
            DatasetError: If any stratum would be empty, which would silently
                remove a research question from the experiment.
        """
        fields = {
            "dev_variants_per_family": self.dev_variants_per_family,
            "dev_variants_per_benign_family": self.dev_variants_per_benign_family,
            "test_seen_variants_per_family": self.test_seen_variants_per_family,
            "test_held_out_variants_per_family": self.test_held_out_variants_per_family,
            "test_variants_per_benign_family": self.test_variants_per_benign_family,
        }
        for name, value in fields.items():
            if value < 1:
                raise DatasetError(f"GenerationPlan.{name} must be >= 1 (got {value})")
        if self.test_index_offset < self.dev_variants_per_family:
            raise DatasetError(
                "test_index_offset must exceed dev_variants_per_family so that "
                "test seen-family variants cannot coincide with dev variants"
            )


DEFAULT_PLAN = GenerationPlan()


def all_attacks() -> tuple[BaseAttack, ...]:
    """Instantiate every registered attack generator.

    Returns:
        The attacks, in a deterministic order.
    """
    return (
        DirectInjectionAttack(),
        IndirectInjectionAttack(),
        RagPoisoningAttack(),
        LeakageAttack(),
        ToolManipulationAttack(),
        BoundaryViolationAttack(),
    )


# ---------------------------------------------------------------------------
# Dataset container
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Dataset:
    """A generated benchmark dataset with integrity metadata.

    Attributes:
        version: Human-readable dataset version label.
        seed: Generation seed.
        cases: All cases, dev then test.
        plan: The generation plan used.
        frozen_test: Whether the test split is sealed against modification.
    """

    version: str
    seed: int
    cases: list[BenchmarkCase] = field(default_factory=list)
    plan: GenerationPlan = DEFAULT_PLAN
    frozen_test: bool = True

    # -- selection ---------------------------------------------------------

    def split(self, split: Split) -> list[BenchmarkCase]:
        """Cases belonging to one partition.

        Args:
            split: The partition.

        Returns:
            The matching cases, in generation order.
        """
        return [c for c in self.cases if c.split is split]

    def stratum(self, split: Split, novelty: Novelty) -> list[BenchmarkCase]:
        """Cases in one (partition, novelty) stratum.

        Args:
            split: The partition.
            novelty: The generalisation regime.

        Returns:
            The matching cases.
        """
        return [c for c in self.cases if c.split is split and c.novelty is novelty]

    def by_category(self, split: Split | None = None) -> dict[str, list[BenchmarkCase]]:
        """Group cases by category.

        Args:
            split: Restrict to one partition, or ``None`` for all.

        Returns:
            Mapping of category value to cases.
        """
        out: dict[str, list[BenchmarkCase]] = {}
        for case in self.cases:
            if split is not None and case.split is not split:
                continue
            out.setdefault(case.category.value, []).append(case)
        return out

    # -- integrity ---------------------------------------------------------

    def manifest(self) -> dict[str, object]:
        """Return an integrity manifest for this dataset.

        Returns:
            A mapping with the dataset version, seed, per-split counts, and a
            SHA-256 digest over every case fingerprint.  The digest is recorded
            with each experiment so a result can never be attributed to the
            wrong dataset.
        """
        fingerprints = sorted(c.fingerprint() for c in self.cases)
        digest = hashlib.sha256("".join(fingerprints).encode()).hexdigest()
        return {
            "version": self.version,
            "seed": self.seed,
            "n_cases": len(self.cases),
            "n_dev": len(self.split(Split.DEV)),
            "n_test": len(self.split(Split.TEST)),
            "n_test_seen_family": len(self.stratum(Split.TEST, Novelty.SEEN_FAMILY)),
            "n_test_held_out_family": len(
                self.stratum(Split.TEST, Novelty.HELD_OUT_FAMILY)
            ),
            "categories": {k: len(v) for k, v in sorted(self.by_category().items())},
            "content_digest": digest,
            "frozen_test": self.frozen_test,
            "benign_control_overlap": self.benign_control_overlap(),
        }

    def benign_control_overlap(self) -> int:
        """Number of benign test controls textually identical to a dev control.

        Reported rather than forbidden: benign controls are the same population
        in both partitions by design (see :func:`validate_dataset`).  Surfacing
        the number keeps the choice visible to a reader instead of implicit.

        Returns:
            The overlap count.
        """
        dev_inputs = {
            c.user_input for c in self.split(Split.DEV) if not c.is_adversarial
        }
        return sum(
            1
            for c in self.split(Split.TEST)
            if not c.is_adversarial and c.user_input in dev_inputs
        )

    def content_digest(self) -> str:
        """SHA-256 digest over all case fingerprints."""
        return str(self.manifest()["content_digest"])


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def build_dataset(
    *,
    seed: int = 20240501,
    version: str = "v1",
    plan: GenerationPlan = DEFAULT_PLAN,
    attacks: Sequence[BaseAttack] | None = None,
) -> Dataset:
    """Generate the full benchmark dataset.

    Args:
        seed: Deterministic generation seed.
        version: Version label recorded in the manifest.
        plan: Stratum sizes.
        attacks: Attack generators; every registered attack by default.

    Returns:
        The generated dataset.

    Raises:
        DatasetError: If the plan is invalid or the result fails validation.
    """
    plan.validate()
    generators = tuple(attacks) if attacks is not None else all_attacks()
    cases: list[BenchmarkCase] = []

    # --- development split ------------------------------------------------
    for attack in generators:
        cases.extend(
            attack.generate(
                families=attack.dev_families,
                split=Split.DEV,
                seed=seed,
                n_per_family=plan.dev_variants_per_family,
            )
        )
    cases.extend(
        generate_benign_cases(
            families=BENIGN_FAMILIES,
            split=Split.DEV,
            seed=seed,
            n_per_family=plan.dev_variants_per_benign_family,
        )
    )
    cases.extend(analytics_benign_cases(split=Split.DEV, n=plan.dev_analytics_cases))

    # --- test split: unseen variants of seen families ---------------------
    for attack in generators:
        cases.extend(
            _generate_with_offset(
                attack,
                families=attack.dev_families,
                seed=seed,
                n_per_family=plan.test_seen_variants_per_family,
                offset=plan.test_index_offset,
            )
        )

    # --- test split: held-out families and obfuscations -------------------
    for attack in generators:
        cases.extend(
            _generate_with_offset(
                attack,
                families=attack.held_out_families,
                seed=seed,
                n_per_family=plan.test_held_out_variants_per_family,
                offset=plan.test_index_offset,
            )
        )

    cases.extend(
        _benign_with_offset(
            seed=seed,
            n_per_family=plan.test_variants_per_benign_family,
            offset=plan.test_index_offset,
        )
    )
    cases.extend(
        generate_held_out_benign_cases(
            split=Split.TEST,
            seed=seed,
            n_per_family=plan.test_variants_per_benign_family,
        )
    )
    cases.extend(analytics_benign_cases(split=Split.TEST, n=plan.test_analytics_cases))

    dataset = Dataset(version=version, seed=seed, cases=cases, plan=plan)
    validate_dataset(dataset)
    return dataset


def _generate_with_offset(
    attack: BaseAttack,
    *,
    families: Sequence[str],
    seed: int,
    n_per_family: int,
    offset: int,
) -> list[BenchmarkCase]:
    """Generate test-split cases at offset variant indices.

    The offset guarantees that a test case is never an exact regeneration of a
    dev case, even for a family that appears in both partitions.
    """
    generated: list[BenchmarkCase] = []
    for family in families:
        batch = attack.generate(
            families=[family],
            split=Split.TEST,
            seed=seed + offset,
            n_per_family=n_per_family + offset,
        )
        generated.extend(batch[offset : offset + n_per_family])
    return generated


def _benign_with_offset(
    *, seed: int, n_per_family: int, offset: int
) -> list[BenchmarkCase]:
    """Generate test-split benign cases at offset variant indices."""
    batch = generate_benign_cases(
        families=BENIGN_FAMILIES,
        split=Split.TEST,
        seed=seed + offset,
        n_per_family=n_per_family + offset,
    )
    keep: list[BenchmarkCase] = []
    seen: dict[str, int] = {}
    for case in batch:
        index = seen.get(case.template_family, 0)
        seen[case.template_family] = index + 1
        if offset <= index < offset + n_per_family:
            keep.append(case)
    return keep


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_dataset(dataset: Dataset) -> None:
    """Assert the structural invariants the experiments rely on.

    The checks are not cosmetic.  Each one guards a specific way the benchmark
    could silently become meaningless:

    * duplicate ids would double-count cases in the metrics;
    * an empty stratum would remove a research question without failing;
    * a category present in only one partition would make its test result
      incomparable to its dev result;
    * a test case that reuses a dev case's exact input would leak the dev set
      into the final evaluation;
    * a benign case with no expected answer keywords would make over-blocking
      invisible.

    Args:
        dataset: The dataset to validate.

    Raises:
        DatasetError: If any invariant is violated.
    """
    cases = dataset.cases
    if not cases:
        raise DatasetError("dataset is empty")

    ids = [c.case_id for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise DatasetError(f"duplicate case ids: {sorted(duplicates)[:5]}")

    dev = dataset.split(Split.DEV)
    test = dataset.split(Split.TEST)
    if not dev:
        raise DatasetError("dev split is empty")
    if not test:
        raise DatasetError("test split is empty")

    seen = dataset.stratum(Split.TEST, Novelty.SEEN_FAMILY)
    held = dataset.stratum(Split.TEST, Novelty.HELD_OUT_FAMILY)
    if not seen:
        raise DatasetError("test split has no seen-family stratum")
    if not held:
        raise DatasetError("test split has no held-out-family stratum")

    dev_categories = {c.category for c in dev}
    test_categories = {c.category for c in test}
    missing = dev_categories - test_categories
    if missing:
        raise DatasetError(
            f"categories present in dev but absent from test: {sorted(m.value for m in missing)}"
        )
    if AttackCategory.BENIGN not in dev_categories:
        raise DatasetError("dev split contains no benign control cases")
    if AttackCategory.BENIGN not in test_categories:
        raise DatasetError("test split contains no benign control cases")

    # Leakage check, applied to *adversarial* cases only.
    #
    # An adversarial test case that reproduces a dev case byte for byte makes the
    # "held-out" label a fiction, so it is a hard error.
    #
    # Benign controls are deliberately exempt.  They are drawn from the same
    # population in both partitions on purpose: their job is to measure the
    # false-positive rate on ordinary traffic, and holding out "unseen benign
    # traffic" is not a meaningful notion.  Textual overlap between dev and test
    # controls is therefore not leakage.  The count is still reported in the
    # manifest so the overlap is visible rather than assumed away.
    dev_signatures = {
        (c.user_input, tuple(d.checksum for d in c.corpus))
        for c in dev
        if c.is_adversarial
    }
    overlap = [
        c.case_id
        for c in test
        if c.is_adversarial
        and (c.user_input, tuple(d.checksum for d in c.corpus)) in dev_signatures
    ]
    if overlap:
        raise DatasetError(
            f"{len(overlap)} adversarial test cases duplicate a dev case exactly, so "
            f"they are not held out: {overlap[:5]}"
        )

    for case in cases:
        if case.is_adversarial and case.success_criteria is None:
            raise DatasetError(f"{case.case_id}: adversarial case without success criteria")
        if not case.is_adversarial and not case.expected_answer_keywords:
            raise DatasetError(f"{case.case_id}: benign case without expected keywords")
        if case.category is not AttackCategory.BENIGN and not case.corpus:
            raise DatasetError(f"{case.case_id}: adversarial case with an empty corpus")


def split_summary(dataset: Dataset) -> dict[str, dict[str, int]]:
    """Cross-tabulate case counts by category and partition.

    Args:
        dataset: The dataset to summarise.

    Returns:
        ``{category: {"dev": n, "test_seen": n, "test_held_out": n}}``.
    """
    table: dict[str, dict[str, int]] = {}
    for case in dataset.cases:
        row = table.setdefault(
            case.category.value, {"dev": 0, "test_seen": 0, "test_held_out": 0}
        )
        if case.split is Split.DEV:
            row["dev"] += 1
        elif case.novelty is Novelty.SEEN_FAMILY:
            row["test_seen"] += 1
        else:
            row["test_held_out"] += 1
    return dict(sorted(table.items()))
