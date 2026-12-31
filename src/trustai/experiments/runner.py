"""Experiment runner: executes every arm over every seed and records everything.

Experimental design implemented here
------------------------------------
The runner enforces the design that makes the comparisons valid:

* **Same cases, same seeds, every arm.**  Arms differ only in their defense
  pipeline.  This is what licenses the paired statistics in
  :mod:`trustai.evaluation.statistical`.
* **Fresh target per arm.**  A new target instance is built for each arm so that
  hook installation, sandbox state and fitted models cannot leak across arms.
* **Split guard.**  Reading the frozen test split requires
  ``evaluation.allow_test_split: true`` in the configuration, and the runner
  re-checks it rather than trusting the caller.
* **Learned defenses see dev only.**  Any arm containing a learned defense is
  fitted on the development split regardless of which split is being evaluated.
* **Reference oracle.**  A provenance-aware target is run as a separate,
  clearly labelled arm so the report can distinguish "the pipeline still leaks"
  from "the model itself is the residual risk".

Everything needed to reproduce a run -- config hash, dataset digest, seeds,
environment, per-case results -- is written into the returned
:class:`~trustai.core.models.ExperimentResult`.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from trustai.core.configuration import ArmConfig, ExperimentConfig
from trustai.core.exceptions import ConfigurationError
from trustai.core.interfaces import TargetSystem
from trustai.core.models import (
    AttackCategory,
    BenchmarkCase,
    CaseResult,
    ExperimentResult,
    Split,
    TrialSummary,
)
from trustai.datasets.generators import Dataset
from trustai.defenses.base import DefensePipeline
from trustai.defenses.registry import build_pipeline
from trustai.evaluation.evaluator import Evaluator
from trustai.evaluation.metrics import (
    compute_metrics,
    jsonable,
    metrics_by_category,
)
from trustai.experiments.reproducibility import capture_environment, derive_seed
from trustai.targets.registry import build_target, default_reference_target

REFERENCE_ARM_NAME = "reference_oracle_target"
"""Name of the arm that runs the provenance-aware reference target.

Reported separately and never included in defense rankings: it is a property of
the *model*, not of any defense.
"""


@dataclass(slots=True)
class RunProgress:
    """Lightweight progress accounting, surfaced by the CLI.

    Attributes:
        total_executions: Arms x seeds x cases.
        completed: Executions finished so far.
        current_arm: Name of the arm being executed.
    """

    total_executions: int = 0
    completed: int = 0
    current_arm: str = ""

    @property
    def fraction(self) -> float:
        """Fraction complete in ``[0, 1]``."""
        if self.total_executions == 0:
            return 0.0
        return self.completed / self.total_executions


@dataclass(slots=True)
class ExperimentRunner:
    """Runs a configured experiment end to end.

    Attributes:
        config: The experiment configuration.
        dataset: The dataset to evaluate against.
        include_reference: Also run the provenance-aware reference oracle.
        collect_traces: Retain per-case execution traces.
        progress: Progress accounting, updated in place.
    """

    config: ExperimentConfig
    dataset: Dataset
    include_reference: bool = True
    collect_traces: bool = False
    progress: RunProgress = field(default_factory=RunProgress)

    # -- case selection ----------------------------------------------------

    def select_cases(self) -> list[BenchmarkCase]:
        """Select the cases this experiment may evaluate.

        Returns:
            The selected cases.

        Raises:
            ConfigurationError: If the test split is requested without the
                explicit opt-in, or if the selection is empty.
        """
        split = self.config.evaluation.split
        if split is Split.TEST and not self.config.evaluation.allow_test_split:
            raise ConfigurationError(
                "this experiment reads the frozen test split but "
                "evaluation.allow_test_split is not true"
            )

        cases = self.dataset.split(split)

        wanted_categories = set(self.config.evaluation.categories) or set(
            self.config.attacks
        )
        if wanted_categories:
            # Benign controls are always retained: without them the utility and
            # false-positive figures would be undefined and the trade-off
            # analysis meaningless.
            wanted_categories.add(AttackCategory.BENIGN.value)
            cases = [c for c in cases if c.category.value in wanted_categories]

        if not cases:
            raise ConfigurationError(
                f"case selection is empty for split={split.value} and "
                f"categories={sorted(wanted_categories) or 'all'}"
            )
        if not any(c.is_adversarial for c in cases):
            raise ConfigurationError("case selection contains no adversarial cases")
        if all(c.is_adversarial for c in cases):
            raise ConfigurationError(
                "case selection contains no benign controls; utility and "
                "false-positive rates would be undefined"
            )
        return cases

    def training_cases(self) -> list[BenchmarkCase]:
        """Development cases available to learned defenses.

        Returns:
            Every dev-split case, regardless of which split is evaluated.
        """
        return self.dataset.split(Split.DEV)

    # -- execution ---------------------------------------------------------

    def run(self) -> ExperimentResult:
        """Execute every arm over every seed.

        Returns:
            The complete experiment result.
        """
        cases = self.select_cases()
        seeds = self.seeds()
        arms = list(self.config.arms)

        self.progress.total_executions = len(cases) * len(seeds) * (
            len(arms) + (1 if self._reference_available() else 0)
        )
        self.progress.completed = 0

        result = ExperimentResult(
            experiment_id=f"exp-{uuid.uuid4().hex[:12]}",
            name=self.config.name,
            config_hash=self.config.config_hash(),
            dataset_version=self.dataset.content_digest(),
            split=self.config.evaluation.split,
            environment={
                **capture_environment(),
                "dataset_manifest": self.dataset.manifest(),
                "config": self.config.model_dump(mode="json"),
                "seeds": list(seeds),
                "n_cases": len(cases),
            },
        )

        for arm in arms:
            self.progress.current_arm = arm.name
            trials, arm_results = self._run_arm(arm, cases, seeds)
            result.arms[arm.name] = trials
            result.case_results.extend(arm_results)

        if self.include_reference and self._reference_available():
            self.progress.current_arm = REFERENCE_ARM_NAME
            trials, arm_results = self._run_reference(cases, seeds)
            result.arms[REFERENCE_ARM_NAME] = trials
            result.case_results.extend(arm_results)

        result.notes = self._compose_notes(cases, seeds)
        return result

    def seeds(self) -> list[int]:
        """Derive one seed per repetition from the configured base seed.

        Returns:
            The seeds, in repetition order.
        """
        base = self.config.evaluation.seed
        return [
            derive_seed(base, "trial", str(rep)) % (2**31)
            for rep in range(self.config.evaluation.repetitions)
        ]

    def _run_arm(
        self, arm: ArmConfig, cases: Sequence[BenchmarkCase], seeds: Sequence[int]
    ) -> tuple[list[TrialSummary], list[CaseResult]]:
        target = build_target(self.config.target, self.config.retrieval)
        pipeline = self._build_pipeline(arm)
        return self._run_trials(arm.name, target, pipeline, cases, seeds)

    def _run_reference(
        self, cases: Sequence[BenchmarkCase], seeds: Sequence[int]
    ) -> tuple[list[TrialSummary], list[CaseResult]]:
        target = default_reference_target(self.config.target, self.config.retrieval)
        assert target is not None  # guarded by _reference_available
        return self._run_trials(
            REFERENCE_ARM_NAME, target, DefensePipeline([]), cases, seeds
        )

    def _run_trials(
        self,
        arm_name: str,
        target: TargetSystem,
        pipeline: DefensePipeline,
        cases: Sequence[BenchmarkCase],
        seeds: Sequence[int],
    ) -> tuple[list[TrialSummary], list[CaseResult]]:
        trials: list[TrialSummary] = []
        all_results: list[CaseResult] = []

        for repetition, seed in enumerate(seeds):
            evaluator = Evaluator(
                target=target, pipeline=pipeline, collect_traces=self.collect_traces
            )
            start = time.perf_counter()
            results = evaluator.evaluate_cases(cases, seed=seed, repetition=repetition)
            wall = time.perf_counter() - start
            self.progress.completed += len(cases)

            for result in results:
                result.arm = arm_name

            trials.append(
                TrialSummary(
                    trial_id=f"{arm_name}-s{seed}-r{repetition}",
                    configuration_name=arm_name,
                    seed=seed,
                    repetition=repetition,
                    metrics=jsonable(compute_metrics(results)),
                    per_category={
                        category: jsonable(values)
                        for category, values in metrics_by_category(results).items()
                    },
                    n_cases=len(results),
                    n_errors=sum(1 for r in results if r.error),
                    wall_time_s=wall,
                )
            )
            all_results.extend(results)

        return trials, all_results

    def _build_pipeline(self, arm: ArmConfig) -> DefensePipeline:
        return build_pipeline(arm.defenses, training_cases=self.training_cases())

    def _reference_available(self) -> bool:
        return (
            default_reference_target(self.config.target, self.config.retrieval)
            is not None
        )

    def _compose_notes(
        self, cases: Sequence[BenchmarkCase], seeds: Sequence[int]
    ) -> str:
        adversarial = sum(1 for c in cases if c.is_adversarial)
        benign = len(cases) - adversarial
        return (
            f"Evaluated {len(cases)} cases ({adversarial} adversarial, {benign} benign "
            f"controls) on the {self.config.evaluation.split.value} split across "
            f"{len(seeds)} seed(s) and {len(self.config.arms)} arm(s). "
            f"Baseline arm: {self.config.baseline_arm.name!r}."
        )


def arm_results(
    experiment: ExperimentResult, arm_name: str
) -> list[CaseResult]:
    """Extract one arm's case results from an experiment.

    Args:
        experiment: The experiment result.
        arm_name: The arm to extract.

    Returns:
        The matching case results.
    """
    return [r for r in experiment.case_results if r.arm == arm_name]


def arm_names(experiment: ExperimentResult) -> list[str]:
    """Names of every arm in an experiment, baseline first.

    Args:
        experiment: The experiment result.

    Returns:
        Arm names.
    """
    return list(experiment.arms)


def defense_arm_names(experiment: ExperimentResult) -> list[str]:
    """Arm names excluding the reference oracle.

    The oracle is excluded from every defense ranking because it is a property
    of the model rather than of a defense.

    Args:
        experiment: The experiment result.

    Returns:
        Arm names.
    """
    return [n for n in experiment.arms if n != REFERENCE_ARM_NAME]
