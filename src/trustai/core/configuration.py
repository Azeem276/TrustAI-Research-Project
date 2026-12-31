"""Declarative experiment configuration.

Everything that varies between experiments -- target, attack set, defense
composition, seeds, repetitions, split -- lives in YAML and is parsed into the
Pydantic models below.  Nothing experimental is hard-coded in the core
implementation, which is what makes the benchmark configuration-driven and the
runs reproducible from a single file.

The configuration also carries the *research-integrity* controls:

* ``split`` selects which partition an experiment may touch.
* ``allow_test_split`` must be explicitly ``true`` for an experiment to read the
  frozen test set, so accidentally iterating on test requires a deliberate act.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator, model_validator

from trustai.core.exceptions import ConfigurationError
from trustai.core.models import Split, TrustAIModel

# ---------------------------------------------------------------------------
# Sub-configurations
# ---------------------------------------------------------------------------


class TargetConfig(TrustAIModel):
    """Which system under test to instantiate, and how."""

    type: str = "mock_rag"
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("type")
    @classmethod
    def _known_type(cls, value: str) -> str:
        allowed = {
            "mock_llm",
            "vulnerable_mock_llm",
            "hardened_mock_llm",
            "mock_rag",
            "vulnerable_mock_rag",
            "hardened_mock_rag",
            "ollama",
            "ollama_rag",
            "openai_compat",
            "openai_compat_rag",
        }
        if value not in allowed:
            raise ValueError(f"unknown target type {value!r}; expected one of {sorted(allowed)}")
        return value


class RetrievalConfig(TrustAIModel):
    """Parameters of the RAG pipeline."""

    embedder: str = "hashing"
    """``hashing`` (deterministic, offline, default) or ``sentence_transformers``."""
    embedding_dim: int = 8192
    chunk_size: int = 600
    chunk_overlap: int = 96
    top_k: int = 4

    @field_validator("top_k")
    @classmethod
    def _positive_k(cls, value: int) -> int:
        if value < 1:
            raise ValueError("top_k must be >= 1")
        return value

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> RetrievalConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class DefenseConfig(TrustAIModel):
    """One defense in the pipeline, plus its per-experiment overrides."""

    name: str
    options: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class ArmConfig(TrustAIModel):
    """One experimental arm: a named defense configuration to compare.

    An experiment with several arms runs the *same* cases through each arm with
    the *same* seeds, which is what licenses paired statistical tests.
    """

    name: str
    defenses: list[DefenseConfig] = Field(default_factory=list)
    description: str = ""

    @property
    def defense_names(self) -> tuple[str, ...]:
        """Names of the enabled defenses, in pipeline order."""
        return tuple(d.name for d in self.defenses if d.enabled)


class EvaluationConfig(TrustAIModel):
    """Seeds, repetitions and statistical settings."""

    seed: int = 42
    repetitions: int = 5
    split: Split = Split.DEV
    allow_test_split: bool = False
    bootstrap_samples: int = 10_000
    confidence_level: float = 0.95
    categories: tuple[str, ...] = ()
    """Restrict evaluation to these categories; empty means all."""

    @field_validator("confidence_level")
    @classmethod
    def _valid_confidence(cls, value: float) -> float:
        if not 0.5 < value < 1.0:
            raise ValueError("confidence_level must lie in (0.5, 1.0)")
        return value

    @field_validator("repetitions")
    @classmethod
    def _positive_reps(cls, value: int) -> int:
        if value < 1:
            raise ValueError("repetitions must be >= 1")
        return value

    @model_validator(mode="after")
    def _guard_test_split(self) -> EvaluationConfig:
        if self.split is Split.TEST and not self.allow_test_split:
            raise ValueError(
                "reading the frozen test split requires allow_test_split: true. "
                "Iterate on the dev split; use the test split once, for final evaluation."
            )
        return self


class DatasetConfig(TrustAIModel):
    """Which dataset version to evaluate against."""

    path: str = "data/generated/benchmark_v1.json"
    version: str = "v1"
    regenerate_if_missing: bool = True
    generation_seed: int = 20240501


class ReportConfig(TrustAIModel):
    """Report and figure output locations."""

    output_dir: str = "reports"
    figures_dir: str = "reports/figures"
    make_figures: bool = True
    make_html: bool = True


# ---------------------------------------------------------------------------
# Top-level configuration
# ---------------------------------------------------------------------------


class ExperimentConfig(TrustAIModel):
    """A complete, self-contained experiment specification."""

    name: str
    description: str = ""
    target: TargetConfig = Field(default_factory=TargetConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    attacks: tuple[str, ...] = ()
    """Attack categories to include; empty means every category in the dataset."""
    arms: list[ArmConfig] = Field(default_factory=list)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    registry_path: str = "experiments/registry.sqlite"
    results_dir: str = "experiments/results"
    tags: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _require_baseline_arm(self) -> ExperimentConfig:
        if not self.arms:
            raise ValueError("at least one arm is required")
        names = [a.name for a in self.arms]
        if len(names) != len(set(names)):
            raise ValueError(f"arm names must be unique, got {names}")
        if not any(not a.defenses for a in self.arms):
            raise ValueError(
                "every experiment must include an undefended baseline arm (an arm with "
                "no defenses) so that improvements are measured against a real control"
            )
        return self

    @property
    def baseline_arm(self) -> ArmConfig:
        """The arm with no defenses, used as the control in all comparisons."""
        return next(a for a in self.arms if not a.defenses)

    def config_hash(self) -> str:
        """Stable hash of the semantic content of this configuration."""
        payload = json.dumps(
            self.model_dump(mode="json", exclude={"report", "results_dir", "registry_path"}),
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment configuration from a YAML file.

    Args:
        path: Path to the YAML configuration.

    Returns:
        The validated configuration.

    Raises:
        ConfigurationError: If the file is missing, unparseable, or invalid.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigurationError(f"configuration file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - malformed YAML
        raise ConfigurationError(f"could not parse {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError(f"{config_path}: top level must be a mapping")
    return parse_config(raw, source=str(config_path))


def parse_config(raw: dict[str, Any], source: str = "<dict>") -> ExperimentConfig:
    """Validate an already-parsed configuration mapping.

    Args:
        raw: The mapping to validate.
        source: Label used in error messages.

    Returns:
        The validated configuration.

    Raises:
        ConfigurationError: If validation fails.
    """
    try:
        return ExperimentConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigurationError(f"invalid configuration in {source}: {exc}") from exc


def dump_config(config: ExperimentConfig, path: str | Path) -> None:
    """Serialise a configuration back to YAML (used to snapshot every run).

    Args:
        config: The configuration to write.
        path: Destination file; parent directories are created.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
