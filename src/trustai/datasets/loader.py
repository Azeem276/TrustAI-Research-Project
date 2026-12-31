"""Dataset persistence: build, save, load, and verify.

The loader is the only place that decides whether a dataset comes from disk or
is regenerated.  It always verifies that a dataset loaded from disk still hashes
to its recorded manifest, so a silently edited file is caught rather than
quietly evaluated.
"""

from __future__ import annotations

from pathlib import Path

from trustai.core.configuration import DatasetConfig
from trustai.core.exceptions import DatasetError
from trustai.datasets.generators import (
    DEFAULT_PLAN,
    Dataset,
    GenerationPlan,
    build_dataset,
    validate_dataset,
)
from trustai.datasets.schema import (
    SCHEMA_VERSION,
    DatasetFile,
    enforce_freeze,
    read_frozen_manifest,
)

DEFAULT_DATASET_PATH = "data/generated/benchmark_v1.json"
DEFAULT_FREEZE_PATH = "data/generated/test_split_freeze.json"


def save_dataset(dataset: Dataset, path: str | Path) -> Path:
    """Serialise a dataset to disk.

    Args:
        dataset: The dataset to write.
        path: Destination file; parent directories are created.

    Returns:
        The path written.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = DatasetFile(
        dataset_version=dataset.version,
        generation_seed=dataset.seed,
        manifest=dataset.manifest(),
        cases=dataset.cases,
    )
    out.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_dataset(path: str | Path, *, verify: bool = True) -> Dataset:
    """Load a dataset from disk.

    Args:
        path: Dataset file.
        verify: Recompute the content digest and re-run structural validation.

    Returns:
        The loaded dataset.

    Raises:
        DatasetError: If the file is missing, malformed, of an unknown schema
            version, or fails verification.
    """
    source = Path(path)
    if not source.is_file():
        raise DatasetError(f"dataset file not found: {source}")
    try:
        payload = DatasetFile.model_validate_json(source.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DatasetError(f"malformed dataset file {source}: {exc}") from exc

    if payload.schema_version != SCHEMA_VERSION:
        raise DatasetError(
            f"{source}: schema version {payload.schema_version!r} is not supported "
            f"(expected {SCHEMA_VERSION!r}); regenerate with scripts/build_dataset.py"
        )

    dataset = Dataset(
        version=payload.dataset_version,
        seed=payload.generation_seed,
        cases=list(payload.cases),
    )

    if verify:
        expected = payload.manifest.get("content_digest")
        actual = dataset.content_digest()
        if expected and expected != actual:
            raise DatasetError(
                f"{source}: content digest mismatch (recorded {expected}, computed "
                f"{actual}). The file has been edited since it was generated; "
                "regenerate it rather than evaluating against an unknown dataset."
            )
        validate_dataset(dataset)
    return dataset


def load_or_build(
    config: DatasetConfig, *, plan: GenerationPlan = DEFAULT_PLAN
) -> Dataset:
    """Load the configured dataset, generating it if permitted and absent.

    Args:
        config: Dataset configuration.
        plan: Generation plan used when building.

    Returns:
        The dataset.

    Raises:
        DatasetError: If the dataset is missing and regeneration is disabled.
    """
    path = Path(config.path)
    if path.is_file():
        return load_dataset(path)
    if not config.regenerate_if_missing:
        raise DatasetError(
            f"dataset {path} does not exist and dataset.regenerate_if_missing is "
            "false; run scripts/build_dataset.py first"
        )
    dataset = build_dataset(
        seed=config.generation_seed, version=config.version, plan=plan
    )
    save_dataset(dataset, path)
    return dataset


def verify_freeze(
    dataset: Dataset, freeze_path: str | Path = DEFAULT_FREEZE_PATH
) -> bool:
    """Check a dataset against a freeze manifest, if one exists.

    Args:
        dataset: The dataset to check.
        freeze_path: Path to the freeze manifest.

    Returns:
        ``True`` if a manifest exists and the dataset matches it; ``False`` if
        no manifest exists (the test split has not been frozen yet).

    Raises:
        FrozenDatasetError: If a manifest exists and the dataset differs.
    """
    manifest_path = Path(freeze_path)
    if not manifest_path.is_file():
        return False
    enforce_freeze(dataset.cases, read_frozen_manifest(manifest_path))
    return True
