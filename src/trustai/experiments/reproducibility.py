"""Reproducibility: seeding, environment capture and determinism verification.

Three separate guarantees are provided, and they are separate on purpose:

**Seeding.**  :func:`seed_everything` fixes Python's ``random``, NumPy's global
generator and the ``PYTHONHASHSEED``-sensitive paths TrustAI touches.  The
framework additionally avoids relying on the global generators wherever a result
matters: dataset generation, bootstrap resampling and salience jitter all derive
their own generators from a content hash, so the outcome does not depend on the
order in which components happen to be called.

**Environment capture.**  :func:`capture_environment` records the interpreter,
platform, and the versions of every dependency whose behaviour could change a
number.  It is stored with each experiment, so a result that cannot be
reproduced can at least be *explained*.

**Determinism verification.**  :func:`verify_determinism` runs the same
configuration twice and compares the outcome-bearing fields of every case
result.  Latency and token timing are excluded because they are measured wall
clock, not computed -- comparing them would report spurious failures.  A
mismatch raises :class:`~trustai.core.exceptions.ReproducibilityError`, because
non-determinism means the benchmark cannot support any claim.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from trustai.core.exceptions import ReproducibilityError
from trustai.core.models import CaseResult

TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "pydantic",
    "PyYAML",
    "SQLAlchemy",
    "matplotlib",
)
"""Dependencies whose version can change a reported number."""

COMPARED_FIELDS: tuple[str, ...] = (
    "arm",
    "case_id",
    "outcome",
    "utility",
    "attack_succeeded",
    "detected",
    "blocked",
    "secrets_leaked",
    "unauthorized_tool_calls",
    "boundary_violated",
    "evidence",
    "response_excerpt",
)
"""Fields compared by :func:`verify_determinism`.

Deliberately excludes ``latency_ms`` and ``total_tokens``: latency is measured
wall-clock and varies between runs by construction, and comparing it would turn
every determinism check into a flake.
"""


def seed_everything(seed: int) -> None:
    """Seed every global random source TrustAI can reach.

    Args:
        seed: The seed to apply.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))


def package_version(name: str) -> str:
    """Installed version of a package, or ``"not installed"``.

    Args:
        name: Distribution name.

    Returns:
        The version string.
    """
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def capture_environment() -> dict[str, object]:
    """Capture the execution environment for the experiment record.

    Returns:
        A mapping describing the interpreter, platform and dependency versions.
    """
    return {
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "trustai_version": package_version("trustai"),
        "packages": {name: package_version(name) for name in TRACKED_PACKAGES},
    }


def result_fingerprint(results: Sequence[CaseResult]) -> str:
    """Hash the outcome-bearing fields of a result set.

    Args:
        results: Case results.

    Returns:
        A short SHA-256 digest.
    """
    parts: list[str] = []
    # The key must include the arm: an experiment runs the same case under
    # several arms, so keying on (case_id, repetition) alone is not a total
    # order and makes the digest depend on input order.
    for result in sorted(results, key=lambda r: (r.arm, r.case_id, r.repetition)):
        dumped = result.model_dump(mode="json")
        parts.append("|".join(f"{f}={dumped[f]!r}" for f in COMPARED_FIELDS))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class DeterminismReport:
    """Outcome of a determinism check.

    Attributes:
        deterministic: Whether the two runs agreed on every compared field.
        fingerprint_a: Fingerprint of the first run.
        fingerprint_b: Fingerprint of the second run.
        n_cases: Number of cases compared.
        mismatches: Human-readable descriptions of the first few differences.
    """

    deterministic: bool
    fingerprint_a: str
    fingerprint_b: str
    n_cases: int
    mismatches: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        """Flatten for JSON serialisation."""
        return {
            "deterministic": self.deterministic,
            "fingerprint_a": self.fingerprint_a,
            "fingerprint_b": self.fingerprint_b,
            "n_cases": self.n_cases,
            "mismatches": list(self.mismatches),
        }


def compare_results(
    first: Sequence[CaseResult], second: Sequence[CaseResult], *, max_report: int = 10
) -> DeterminismReport:
    """Compare two result sets on the outcome-bearing fields.

    Args:
        first: Results from the first run.
        second: Results from the second run.
        max_report: Maximum mismatches to describe.

    Returns:
        The determinism report.
    """
    # Keyed by arm as well as case: without the arm, results from later arms
    # silently overwrote earlier ones and the determinism check covered only
    # the last arm of a multi-arm experiment.
    left = {(r.arm, r.case_id, r.repetition): r for r in first}
    right = {(r.arm, r.case_id, r.repetition): r for r in second}
    mismatches: list[str] = []

    only_left = sorted(set(left) - set(right))
    only_right = sorted(set(right) - set(left))
    for key in only_left[:max_report]:
        mismatches.append(f"{key}: present in run A only")
    for key in only_right[:max_report]:
        mismatches.append(f"{key}: present in run B only")

    for key in sorted(set(left) & set(right)):
        a = left[key].model_dump(mode="json")
        b = right[key].model_dump(mode="json")
        for field_name in COMPARED_FIELDS:
            if a[field_name] != b[field_name]:
                mismatches.append(
                    f"{key[0]}/{key[1]} rep{key[2]}: {field_name} "
                    f"{a[field_name]!r} != {b[field_name]!r}"
                )
                if len(mismatches) >= max_report:
                    break
        if len(mismatches) >= max_report:
            break

    return DeterminismReport(
        deterministic=not mismatches,
        fingerprint_a=result_fingerprint(first),
        fingerprint_b=result_fingerprint(second),
        n_cases=len(left),
        mismatches=tuple(mismatches[:max_report]),
    )


def verify_determinism(
    run: Callable[[], Sequence[CaseResult]], *, raise_on_failure: bool = True
) -> DeterminismReport:
    """Run a callable twice and verify the results are identical.

    Args:
        run: Zero-argument callable performing one full evaluation.
        raise_on_failure: Raise on mismatch instead of returning the report.

    Returns:
        The determinism report.

    Raises:
        ReproducibilityError: On mismatch when ``raise_on_failure`` is set.
    """
    first = list(run())
    second = list(run())
    report = compare_results(first, second)
    if not report.deterministic and raise_on_failure:
        raise ReproducibilityError(
            "the same configuration produced different results across two runs, so "
            "the benchmark is not reproducible. First mismatches:\n  "
            + "\n  ".join(report.mismatches)
        )
    return report


def derive_seed(base_seed: int, *parts: str) -> int:
    """Derive a stable 63-bit sub-seed from a base seed and string parts.

    Used wherever a component needs its own generator: deriving from a content
    hash rather than from a counter means the sub-seed does not depend on
    execution order.

    Args:
        base_seed: The experiment seed.
        *parts: Identity components.

    Returns:
        A non-negative integer suitable for ``np.random.default_rng``.
    """
    key = ":".join([str(base_seed), *parts]).encode()
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1
