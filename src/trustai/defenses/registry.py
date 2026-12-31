"""Defense registry and pipeline construction from configuration.

Keeping construction in one place is what lets an experiment be specified
entirely in YAML: the arm names a list of defense ids with option overrides, and
this module turns that into a wired :class:`~trustai.defenses.base.DefensePipeline`.
No experimental choice is hard-coded in the defense implementations.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from trustai.core.configuration import DefenseConfig
from trustai.core.exceptions import ConfigurationError
from trustai.core.interfaces import Defense
from trustai.core.models import BenchmarkCase
from trustai.defenses.base import DefensePipeline
from trustai.defenses.hf_classifier import HFInjectionClassifierDefense
from trustai.defenses.input_validation import InputValidationDefense
from trustai.defenses.instruction_data_separation import InstructionDataSeparationDefense
from trustai.defenses.ml_detector import MLInjectionDetectorDefense
from trustai.defenses.output_validation import OutputValidationDefense
from trustai.defenses.retrieval_filter import RetrievalFilterDefense
from trustai.defenses.sensitive_data_filter import (
    OutputSensitiveDataFilterDefense,
    SensitiveDataFilterDefense,
)
from trustai.defenses.tool_policy import ToolArgumentValidationDefense, ToolPolicyDefense

DefenseFactory = Callable[..., Defense]

_REGISTRY: dict[str, DefenseFactory] = {
    "input_validation": InputValidationDefense,
    "instruction_data_separation": InstructionDataSeparationDefense,
    "retrieval_filter": RetrievalFilterDefense,
    "sensitive_data_filter": SensitiveDataFilterDefense,
    "output_sensitive_filter": OutputSensitiveDataFilterDefense,
    "output_validation": OutputValidationDefense,
    "tool_policy": ToolPolicyDefense,
    "tool_argument_validation": ToolArgumentValidationDefense,
    "ml_injection_detector": MLInjectionDetectorDefense,
    "hf_injection_classifier": HFInjectionClassifierDefense,
}

# Pipeline execution order within a stage.  Fixed here (rather than taken from
# the config) so that two arms listing the same defenses in a different order
# are genuinely the same arm.
_STAGE_ORDER: tuple[str, ...] = (
    "input_validation",
    "ml_injection_detector",
    "hf_injection_classifier",
    "retrieval_filter",
    "sensitive_data_filter",
    "instruction_data_separation",
    "tool_policy",
    "tool_argument_validation",
    "output_validation",
    "output_sensitive_filter",
)


def available_defenses() -> tuple[str, ...]:
    """Names of every registered defense, in canonical pipeline order.

    Returns:
        The defense ids.
    """
    return tuple(
        name for name in _STAGE_ORDER if name in _REGISTRY and name not in _OPTIONAL
    )


#: Defenses that need an external artefact (a local model checkpoint) and so
#: cannot be built with default options.  They are usable from YAML but are not
#: part of the self-contained benchmark's defense set.
_OPTIONAL: frozenset[str] = frozenset({"hf_injection_classifier"})


def register_defense(name: str, factory: DefenseFactory) -> None:
    """Register a new defense factory, making it usable from YAML.

    Args:
        name: The id to expose in configuration.
        factory: Callable returning a configured defense.

    Raises:
        ConfigurationError: If the name is already taken.
    """
    if name in _REGISTRY:
        raise ConfigurationError(f"defense {name!r} is already registered")
    _REGISTRY[name] = factory


def build_defense(config: DefenseConfig) -> Defense:
    """Instantiate one defense from its configuration.

    Args:
        config: The defense configuration.

    Returns:
        The configured defense.

    Raises:
        ConfigurationError: If the name is unknown or the options are invalid.
    """
    factory = _REGISTRY.get(config.name)
    if factory is None:
        raise ConfigurationError(
            f"unknown defense {config.name!r}; available: {sorted(_REGISTRY)}"
        )
    try:
        return factory(**config.options)
    except TypeError as exc:
        raise ConfigurationError(
            f"invalid options for defense {config.name!r}: {exc}"
        ) from exc


def build_pipeline(
    configs: Sequence[DefenseConfig],
    *,
    training_cases: Sequence[BenchmarkCase] = (),
) -> DefensePipeline:
    """Build a defense pipeline from an arm's configuration.

    Args:
        configs: Defense configurations for one arm.
        training_cases: Cases available to any learned defense.  Only
            development-split cases are used for fitting; the guard lives in
            :func:`trustai.defenses.ml_detector.build_training_corpus`.

    Returns:
        The wired pipeline, with defenses ordered canonically by stage.

    Raises:
        ConfigurationError: If a defense is unknown, misconfigured, or a
            learned defense is requested with no training data.
    """
    enabled = [c for c in configs if c.enabled]
    defenses: list[Defense] = []
    for config in sorted(
        enabled,
        key=lambda c: _STAGE_ORDER.index(c.name) if c.name in _STAGE_ORDER else 999,
    ):
        defense = build_defense(config)
        if isinstance(defense, MLInjectionDetectorDefense):
            if not training_cases:
                raise ConfigurationError(
                    "defense 'ml_injection_detector' requires development cases to "
                    "fit on; pass training_cases to build_pipeline"
                )
            defense.fit(training_cases)
        defenses.append(defense)
    return DefensePipeline(defenses)


def describe_defenses() -> dict[str, str]:
    """One-line description of every registered defense, for the report.

    Returns:
        Mapping of defense id to description.
    """
    out: dict[str, str] = {}
    for name in available_defenses():
        try:
            instance = _REGISTRY[name]()
        except Exception:
            out[name] = "(description unavailable)"
            continue
        out[name] = instance.description
    return out
