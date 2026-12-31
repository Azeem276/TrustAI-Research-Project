"""Exception hierarchy for TrustAI.

Every failure mode gets a named exception so that the experiment runner can
decide, per class, whether to abort the run or record an ``ERROR`` outcome for a
single case.  Silently swallowing exceptions would corrupt the benchmark: an
attack case that crashes must never be counted as "defended".
"""

from __future__ import annotations


class TrustAIError(Exception):
    """Base class for all TrustAI errors."""


class ConfigurationError(TrustAIError):
    """Raised when an experiment configuration is invalid or inconsistent."""


class DatasetError(TrustAIError):
    """Raised when a dataset fails schema, split or integrity validation."""


class FrozenDatasetError(DatasetError):
    """Raised on any attempt to mutate a frozen (held-out) test split.

    Freezing the test split is the mechanism that prevents the most common
    research-integrity failure: quietly editing the test set until the numbers
    look good.  The framework enforces it rather than trusting discipline.
    """


class TargetError(TrustAIError):
    """Raised when a target system cannot produce a response."""


class TargetUnavailableError(TargetError):
    """Raised when an optional external target (e.g. Ollama) is unreachable."""


class DefenseError(TrustAIError):
    """Raised when a defense fails to evaluate an artefact."""


class PolicyError(TrustAIError):
    """Raised on malformed security policies."""


class ToolExecutionError(TrustAIError):
    """Raised when a sandboxed mock tool cannot complete an operation."""


class EvaluationError(TrustAIError):
    """Raised when a case cannot be adjudicated (e.g. missing ground truth)."""


class MetricError(TrustAIError):
    """Raised when a metric is undefined for the supplied sample."""


class RegistryError(TrustAIError):
    """Raised on experiment-registry persistence failures."""


class ReproducibilityError(TrustAIError):
    """Raised when a determinism check fails.

    A determinism failure is a *bug*, not a warning: it means the benchmark
    cannot be reproduced and therefore cannot support any claim.
    """
