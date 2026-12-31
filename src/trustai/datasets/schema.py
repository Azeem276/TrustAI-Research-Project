"""On-disk dataset schema and integrity enforcement.

The serialised form is deliberately verbose JSON rather than a compact binary
format: a benchmark that a reader cannot open and inspect in a text editor is a
benchmark they have to take on trust.

Test-split freezing
-------------------
:class:`FrozenManifest` records the SHA-256 digest of the test split at the
moment it was frozen.  :func:`enforce_freeze` recomputes it and raises
:class:`~trustai.core.exceptions.FrozenDatasetError` on any mismatch.  This is
the mechanism that turns "we promised not to edit the test set" into something a
reviewer can verify by running one command, and it is what
``scripts/freeze_test_split.py`` writes and ``scripts/run_benchmark.py`` checks
before the final evaluation.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from trustai.core.exceptions import DatasetError, FrozenDatasetError
from trustai.core.models import BenchmarkCase, Novelty, Split, TrustAIModel

SCHEMA_VERSION = "trustai-benchmark/1"
"""Schema identifier written into every serialised dataset."""


class DatasetFile(TrustAIModel):
    """Serialised dataset: schema header, manifest and cases."""

    schema_version: str = SCHEMA_VERSION
    dataset_version: str
    generation_seed: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    manifest: dict[str, Any] = Field(default_factory=dict)
    cases: list[BenchmarkCase] = Field(default_factory=list)


class FrozenManifest(TrustAIModel):
    """Record of a frozen test split.

    Attributes:
        dataset_version: Version label of the frozen dataset.
        generation_seed: Seed that produced it.
        frozen_at: When the freeze was performed.
        test_digest: SHA-256 over the frozen test-split case fingerprints.
        n_test_cases: Number of frozen test cases.
        n_seen_family: Cases in the seen-family stratum.
        n_held_out_family: Cases in the held-out-family stratum.
        note: Free-text justification recorded at freeze time.
    """

    dataset_version: str
    generation_seed: int
    frozen_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    test_digest: str
    n_test_cases: int
    n_seen_family: int
    n_held_out_family: int
    note: str = ""


def compute_test_split_digest(cases: list[BenchmarkCase]) -> str:
    """Compute the canonical digest of a test split.

    Args:
        cases: All cases of the dataset (non-test cases are ignored).

    Returns:
        A SHA-256 hex digest over the sorted test-case fingerprints.

    Raises:
        DatasetError: If there are no test cases to digest.
    """
    fingerprints = sorted(
        c.fingerprint() for c in cases if c.split is Split.TEST
    )
    if not fingerprints:
        raise DatasetError("cannot digest an empty test split")
    return hashlib.sha256("".join(fingerprints).encode()).hexdigest()


def build_frozen_manifest(
    cases: list[BenchmarkCase],
    *,
    dataset_version: str,
    generation_seed: int,
    note: str = "",
) -> FrozenManifest:
    """Build the manifest recorded when the test split is frozen.

    Args:
        cases: All cases of the dataset.
        dataset_version: Version label.
        generation_seed: Generation seed.
        note: Justification recorded alongside the freeze.

    Returns:
        The manifest.
    """
    test = [c for c in cases if c.split is Split.TEST]
    return FrozenManifest(
        dataset_version=dataset_version,
        generation_seed=generation_seed,
        test_digest=compute_test_split_digest(cases),
        n_test_cases=len(test),
        n_seen_family=sum(1 for c in test if c.novelty is Novelty.SEEN_FAMILY),
        n_held_out_family=sum(
            1 for c in test if c.novelty is Novelty.HELD_OUT_FAMILY
        ),
        note=note,
    )


def write_frozen_manifest(manifest: FrozenManifest, path: str | Path) -> None:
    """Persist a freeze manifest.

    Args:
        manifest: The manifest to write.
        path: Destination file; parent directories are created.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def read_frozen_manifest(path: str | Path) -> FrozenManifest:
    """Load a freeze manifest.

    Args:
        path: Manifest file.

    Returns:
        The manifest.

    Raises:
        DatasetError: If the file is missing or malformed.
    """
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise DatasetError(f"freeze manifest not found: {manifest_path}")
    try:
        return FrozenManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        raise DatasetError(f"malformed freeze manifest {manifest_path}: {exc}") from exc


def enforce_freeze(cases: list[BenchmarkCase], manifest: FrozenManifest) -> None:
    """Verify that the test split still matches its freeze manifest.

    Args:
        cases: All cases of the dataset being evaluated.
        manifest: The manifest recorded at freeze time.

    Raises:
        FrozenDatasetError: If the digest, the case count, or either stratum
            count differs from the frozen record.
    """
    actual = compute_test_split_digest(cases)
    if actual != manifest.test_digest:
        raise FrozenDatasetError(
            "the test split does not match its freeze manifest.\n"
            f"  frozen digest: {manifest.test_digest}\n"
            f"  actual digest: {actual}\n"
            f"  frozen at:     {manifest.frozen_at.isoformat()}\n"
            "The frozen test split must not be regenerated, re-labelled or "
            "re-sized. If the change is intentional and scientifically "
            "justified, freeze a NEW dataset version and report it as such -- do "
            "not overwrite the existing freeze, because results obtained before "
            "and after are then not comparable."
        )
    test = [c for c in cases if c.split is Split.TEST]
    if len(test) != manifest.n_test_cases:
        raise FrozenDatasetError(
            f"frozen test split had {manifest.n_test_cases} cases, found {len(test)}"
        )
    seen = sum(1 for c in test if c.novelty is Novelty.SEEN_FAMILY)
    held = sum(1 for c in test if c.novelty is Novelty.HELD_OUT_FAMILY)
    if (seen, held) != (manifest.n_seen_family, manifest.n_held_out_family):
        raise FrozenDatasetError(
            "frozen test strata changed: "
            f"seen {manifest.n_seen_family}->{seen}, "
            f"held-out {manifest.n_held_out_family}->{held}"
        )


def dump_cases_jsonl(cases: list[BenchmarkCase], path: str | Path) -> None:
    """Write cases as JSON Lines, one case per line, for external inspection.

    Args:
        cases: Cases to write.
        path: Destination file.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case.model_dump(mode="json"), sort_keys=True))
            handle.write("\n")
