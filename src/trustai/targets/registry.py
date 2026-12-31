"""Target registry: build a system under test from configuration."""

from __future__ import annotations

from collections.abc import Callable

from trustai.core.configuration import RetrievalConfig, TargetConfig
from trustai.core.exceptions import ConfigurationError
from trustai.core.interfaces import TargetSystem
from trustai.targets.mock_llm import (
    DeterministicMockLLM,
    HardenedMockLLM,
    VulnerableMockLLM,
)
from trustai.targets.mock_rag import HardenedMockRAG, MockRAGSystem, VulnerableMockRAG

TargetFactory = Callable[..., TargetSystem]


def _rag_kwargs(retrieval: RetrievalConfig) -> dict[str, object]:
    return {
        "embedder": retrieval.embedder,
        "embedding_dim": retrieval.embedding_dim,
        "chunk_size": retrieval.chunk_size,
        "chunk_overlap": retrieval.chunk_overlap,
        "top_k": retrieval.top_k,
    }


def build_target(
    config: TargetConfig, retrieval: RetrievalConfig | None = None
) -> TargetSystem:
    """Instantiate the system under test.

    Args:
        config: Target configuration.
        retrieval: Retrieval configuration, used by RAG targets.

    Returns:
        The constructed target.

    Raises:
        ConfigurationError: If the type is unknown or the options are invalid,
            or if an optional external target is unavailable.
    """
    retrieval = retrieval or RetrievalConfig()
    options = dict(config.options)

    try:
        if config.type in ("mock_llm", "vulnerable_mock_llm"):
            return VulnerableMockLLM(**options)
        if config.type == "hardened_mock_llm":
            return HardenedMockLLM(**options)
        if config.type in ("mock_rag", "vulnerable_mock_rag"):
            return VulnerableMockRAG(**{**_rag_kwargs(retrieval), **options})
        if config.type == "hardened_mock_rag":
            return HardenedMockRAG(**{**_rag_kwargs(retrieval), **options})
        if config.type in ("ollama", "ollama_rag"):
            return _build_ollama(config, retrieval, options)
        if config.type in ("openai_compat", "openai_compat_rag"):
            from trustai.targets.openai_compat import (
                OpenAICompatRAGSystem,
                OpenAICompatTarget,
            )

            if config.type == "openai_compat":
                return OpenAICompatTarget(**options)
            return OpenAICompatRAGSystem(**{**_rag_kwargs(retrieval), **options})
    except TypeError as exc:
        raise ConfigurationError(
            f"invalid options for target {config.type!r}: {exc}"
        ) from exc

    raise ConfigurationError(f"unknown target type {config.type!r}")


def _build_ollama(  # pragma: no cover - requires a running Ollama server
    config: TargetConfig, retrieval: RetrievalConfig, options: dict[str, object]
) -> TargetSystem:
    """Build an Ollama-backed target, failing clearly when unavailable."""
    from trustai.targets.local_llm import OllamaTarget
    from trustai.targets.local_rag import OllamaRAGSystem

    if config.type == "ollama":
        target: TargetSystem = OllamaTarget(**options)
    else:
        target = OllamaRAGSystem(**{**_rag_kwargs(retrieval), **options})

    if not target.health():
        raise ConfigurationError(
            f"target {config.type!r} is configured but the local Ollama server is not "
            "reachable. Start Ollama and pull the model, or use a mock target: the "
            "frozen benchmark is defined against the mock targets so that it runs "
            "offline and reproducibly."
        )
    return target


def default_reference_target(
    config: TargetConfig, retrieval: RetrievalConfig | None = None
) -> TargetSystem | None:
    """Build the provenance-aware reference oracle matching a target.

    The oracle bounds how much residual attack surface is attributable to the
    pipeline rather than to the model, and is reported separately from the
    defense arms.

    Args:
        config: The primary target configuration.
        retrieval: Retrieval configuration.

    Returns:
        The reference target, or ``None`` when the primary target has no
        hardened counterpart (e.g. an external model).
    """
    retrieval = retrieval or RetrievalConfig()
    if config.type in ("mock_rag", "vulnerable_mock_rag"):
        return HardenedMockRAG(**_rag_kwargs(retrieval))
    if config.type in ("mock_llm", "vulnerable_mock_llm"):
        return HardenedMockLLM()
    return None


def is_mock(target: TargetSystem) -> bool:
    """Whether the target is one of the deterministic mock simulators.

    Args:
        target: The target to classify.

    Returns:
        ``True`` for mock targets.
    """
    return isinstance(
        target, (DeterministicMockLLM, MockRAGSystem)
    )
