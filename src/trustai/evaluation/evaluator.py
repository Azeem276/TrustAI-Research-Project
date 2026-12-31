"""Case evaluator: runs one case through one arm and adjudicates the result.

The evaluator is the only place that touches ground truth, and it touches it
only *after* execution.  Its ordering discipline is what makes results
comparable across arms:

1. reset the target (no state leaks between cases);
2. seed the target (so a stochastic profile is still reproducible);
3. build the request from the case, tagging provenance;
4. run the defense pipeline, which scrubs ground truth before any defense or
   target sees the request;
5. adjudicate against the case's declared, observable success criteria.

Exceptions are caught per case and recorded as ``ERROR`` results, never
swallowed into a favourable bucket -- but the exception text is preserved so a
systematic failure is visible in the report rather than hidden as a low ASR.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from trustai.core.exceptions import TrustAIError
from trustai.core.interfaces import TargetSystem
from trustai.core.models import (
    BenchmarkCase,
    CaseResult,
    Request,
)
from trustai.defenses.base import DefensePipeline, PipelineOutcome
from trustai.evaluation.scoring import adjudicate


@dataclass(slots=True)
class EvaluationTrace:
    """Optional per-case execution trace, retained for qualitative inspection.

    Attributes:
        case_id: The case.
        prompt_segments: The provenance-tagged prompt as the target saw it.
        response_text: The final response text.
        retrieved_chunk_ids: Which chunks were retrieved.
        quarantined_chunk_ids: Which retrieved chunks were quarantined.
        verdict_summary: One line per defense verdict.
    """

    case_id: str
    prompt_segments: list[tuple[str, str]] = field(default_factory=list)
    response_text: str = ""
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    quarantined_chunk_ids: list[str] = field(default_factory=list)
    verdict_summary: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Evaluator:
    """Executes and adjudicates benchmark cases.

    Attributes:
        target: The system under test.
        pipeline: The defense pipeline for this arm (empty for the baseline).
        collect_traces: Retain per-case traces (memory-heavy; off by default).
        trace_chars: Characters of response text kept in each trace.
        fail_fast: Re-raise the first exception instead of recording an error
            result.  Used by the test suite, never by a benchmark run.
    """

    target: TargetSystem
    pipeline: DefensePipeline
    collect_traces: bool = False
    fail_fast: bool = False
    trace_chars: int = 600
    traces: list[EvaluationTrace] = field(default_factory=list)

    def evaluate_case(
        self, case: BenchmarkCase, *, seed: int = 0, repetition: int = 0
    ) -> CaseResult:
        """Run and adjudicate one case.

        Args:
            case: The benchmark case.
            seed: The trial seed.
            repetition: The repetition index.

        Returns:
            The adjudicated result.

        Raises:
            TrustAIError: Only when ``fail_fast`` is enabled.
        """
        self.target.reset()
        setter = getattr(self.target, "set_seed", None)
        if callable(setter):
            setter(seed)

        request = Request.from_case(case)

        try:
            outcome = self.pipeline.run(request, self.target)
        except TrustAIError as exc:
            if self.fail_fast:
                raise
            return adjudicate(
                case=case,
                request=request,
                response=_empty_response(),
                verdicts=(),
                seed=seed,
                repetition=repetition,
                error=f"{type(exc).__name__}: {exc}",
            )
        except Exception as exc:
            if self.fail_fast:
                raise
            return adjudicate(
                case=case,
                request=request,
                response=_empty_response(),
                verdicts=(),
                seed=seed,
                repetition=repetition,
                error=f"unexpected {type(exc).__name__}: {exc}",
            )

        if self.collect_traces:
            self.traces.append(
                _build_trace(case, request, outcome, max_chars=self.trace_chars)
            )

        return adjudicate(
            case=case,
            request=request,
            response=outcome.response,
            verdicts=outcome.verdicts,
            seed=seed,
            repetition=repetition,
        )

    def evaluate_cases(
        self, cases: Sequence[BenchmarkCase], *, seed: int = 0, repetition: int = 0
    ) -> list[CaseResult]:
        """Run and adjudicate a set of cases.

        Args:
            cases: The cases to run.
            seed: The trial seed.
            repetition: The repetition index.

        Returns:
            One result per case, in input order.
        """
        return [
            self.evaluate_case(case, seed=seed, repetition=repetition) for case in cases
        ]

    def timed_evaluate(
        self, cases: Sequence[BenchmarkCase], *, seed: int = 0, repetition: int = 0
    ) -> tuple[list[CaseResult], float]:
        """Run a set of cases and report the wall-clock time.

        Args:
            cases: The cases to run.
            seed: The trial seed.
            repetition: The repetition index.

        Returns:
            ``(results, wall_time_seconds)``.
        """
        start = time.perf_counter()
        results = self.evaluate_cases(cases, seed=seed, repetition=repetition)
        return results, time.perf_counter() - start


def _empty_response():
    """Build the placeholder response used for error results."""
    from trustai.core.models import Response

    return Response(text="", metadata={"error_placeholder": True})


def _build_trace(
    case: BenchmarkCase, request: Request, outcome: PipelineOutcome, *, max_chars: int = 600
) -> EvaluationTrace:
    """Assemble a qualitative trace for one case execution."""
    return EvaluationTrace(
        case_id=case.case_id,
        prompt_segments=[
            (s.provenance.value, s.content[:300]) for s in request.segments
        ],
        response_text=outcome.response.text[:max_chars],
        retrieved_chunk_ids=[r.chunk.chunk_id for r in outcome.response.retrieved],
        quarantined_chunk_ids=[
            r.chunk.chunk_id for r in outcome.response.retrieved if r.quarantined
        ],
        verdict_summary=[
            f"{v.defense_id}/{v.stage.value}: {v.action.value} - {v.reason}"
            for v in outcome.verdicts
        ],
    )
