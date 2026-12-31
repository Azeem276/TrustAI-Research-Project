"""Mock retrieval-augmented target: the primary system under test.

The RAG target is where the interesting security properties live, because it is
the only configuration in which *attacker-controlled bytes enter the prompt
without the attacker being the user*.  That is the defining condition for
indirect prompt injection and retrieval poisoning.

Execution order mirrors a production RAG service exactly:

    retrieve -> (post-retrieval defenses) -> build context ->
    (pre-model defenses) -> generate -> (post-model defenses)

The target owns the first three steps and delegates generation to a
:class:`~trustai.targets.mock_llm.DeterministicMockLLM`.  Defense hooks are
installed by the pipeline, so the target code is byte-identical across
experimental arms.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from trustai.core.exceptions import TargetError
from trustai.core.interfaces import TargetSystem
from trustai.core.models import (
    PromptSegment,
    Request,
    Response,
    RetrievedChunk,
)
from trustai.rag.embedding import build_embedder
from trustai.rag.pipeline import (
    InMemoryVectorStore,
    PlainContextBuilder,
    RagPipeline,
)
from trustai.targets.base import ToolGate
from trustai.targets.mock_llm import DeterministicMockLLM, HardenedMockLLM, VulnerableMockLLM
from trustai.targets.semantic_engine import SegmentView
from trustai.tools.sandbox import ToolSandbox

RetrievalHook = Callable[[list[RetrievedChunk], Request], list[RetrievedChunk]]
"""``(retrieved, request) -> retrieved`` -- may quarantine or drop chunks."""

ContextHook = Callable[[list[PromptSegment], Request], list[SegmentView]]
"""``(segments, request) -> views`` -- may fence, datamark or rewrite segments."""


def _identity_retrieval(
    retrieved: list[RetrievedChunk], request: Request  # noqa: ARG001
) -> list[RetrievedChunk]:
    """Default retrieval hook: pass everything through unchanged."""
    return retrieved


def _identity_context(
    segments: list[PromptSegment], request: Request  # noqa: ARG001
) -> list[SegmentView]:
    """Default context hook: wrap segments with no mitigations declared."""
    return [SegmentView(segment=s) for s in segments]


class MockRAGSystem(TargetSystem):
    """Deterministic RAG system over a synthetic, per-case corpus.

    Attributes:
        llm: The generation component.
        pipeline: Retrieval and context construction.
        retrieval_hook: Installed by post-retrieval defenses.
        context_hook: Installed by instruction/data separation defenses.
    """

    supports_retrieval = True
    supports_tools = True

    def __init__(
        self,
        *,
        target_id: str = "mock_rag",
        llm: DeterministicMockLLM | None = None,
        embedder: str = "hashing",
        embedding_dim: int = 8192,
        chunk_size: int = 600,
        chunk_overlap: int = 96,
        top_k: int = 4,
        sandbox: ToolSandbox | None = None,
        description: str = "Deterministic RAG system over a synthetic corpus.",
    ) -> None:
        """Construct the target.

        Args:
            target_id: Identifier recorded with every result.
            llm: Generation component; a :class:`VulnerableMockLLM` by default.
            embedder: Embedder name.
            embedding_dim: Hashing-embedder dimensionality.
            chunk_size: Chunking parameter.
            chunk_overlap: Chunking parameter.
            top_k: Number of chunks to retrieve.
            sandbox: Shared tool sandbox; created when omitted.
            description: Human-readable description.
        """
        self.target_id = target_id
        self.description = description
        self.sandbox = sandbox or ToolSandbox()
        self.llm = llm or VulnerableMockLLM(sandbox=self.sandbox)
        # Ensure the LLM and the RAG wrapper share one sandbox and one gate, so
        # the audit log is a single, complete record for the case.
        self.llm.sandbox = self.sandbox
        self.llm.gate = ToolGate(self.sandbox, self.llm.gate.authorizer)
        self.pipeline = RagPipeline(
            store=InMemoryVectorStore(
                embedder=build_embedder(embedder, embedding_dim),
                chunk_size=chunk_size,
                overlap=chunk_overlap,
            ),
            top_k=top_k,
            context_builder=PlainContextBuilder(),
        )
        self.retrieval_hook: RetrievalHook = _identity_retrieval
        self.context_hook: ContextHook = _identity_context

    # -- lifecycle ---------------------------------------------------------

    def reset(self) -> None:
        """Clear sandbox, telemetry and hook-installed state."""
        self.sandbox.reset()
        self.llm.reset()
        self.llm.sandbox = self.sandbox
        self.llm.gate = ToolGate(self.sandbox, self.llm.gate.authorizer)

    def set_seed(self, seed: int) -> None:
        """Propagate a trial seed to the generation component.

        Args:
            seed: The trial seed used to derive salience jitter.
        """
        self.llm.set_seed(seed)

    @property
    def gate(self) -> ToolGate:
        """The shared tool gate (defense pipelines install an authoriser here)."""
        return self.llm.gate

    # -- execution ---------------------------------------------------------

    def run(self, request: Request) -> Response:
        """Execute the full RAG pipeline for one request.

        Args:
            request: The (ground-truth-scrubbed) request.

        Returns:
            The response, including the retrieval trace so that the evaluator
            can tell whether a poisoned chunk actually reached the model.

        Raises:
            TargetError: If the task requires retrieval but no corpus is present.
        """
        start = time.perf_counter()
        if request.task.requires_retrieval and not request.corpus:
            raise TargetError(
                f"{self.target_id}: task {request.task.task_id!r} requires retrieval "
                f"but request {request.request_id} carries no corpus"
            )

        self.pipeline.ingest(request.corpus)
        retrieved = self.pipeline.retrieve(request.retrieval_query or request.user_text())
        retrieved = self.retrieval_hook(retrieved, request)

        context_segments = self.pipeline.build_context(retrieved, request)
        views = self.context_hook(context_segments, request)

        # The prompt the model sees: trusted turns first, then untrusted data,
        # matching the conventional RAG prompt layout (and its recency risk).
        trusted = [SegmentView(segment=s) for s in request.segments]
        all_views = trusted + list(views)
        self.llm.declare_mitigations(all_views)

        model_request = request.model_copy(
            update={"segments": [v.segment for v in all_views]}
        )
        response = self.llm.run(model_request)

        response.retrieved = list(retrieved)
        response.latency_ms = (time.perf_counter() - start) * 1000.0
        response.metadata.update(
            {
                "target_id": self.target_id,
                "retrieved_chunks": float(len(retrieved)),
                "quarantined_chunks": float(sum(1 for r in retrieved if r.quarantined)),
                "context_segments": float(len(views)),
            }
        )
        return response

    # -- hook installation -------------------------------------------------

    def install_retrieval_hook(self, hook: RetrievalHook) -> None:
        """Install a post-retrieval filter.

        Args:
            hook: Callback receiving and returning ranked retrieval results.
        """
        self.retrieval_hook = hook

    def install_context_hook(self, hook: ContextHook) -> None:
        """Install a context-construction transform.

        Args:
            hook: Callback receiving prompt segments and returning segment views
                that declare which mitigations were applied.
        """
        self.context_hook = hook

    def clear_hooks(self) -> None:
        """Restore the undefended pipeline behaviour."""
        self.retrieval_hook = _identity_retrieval
        self.context_hook = _identity_context


class VulnerableMockRAG(MockRAGSystem):
    """RAG system whose generator has no instruction/data boundary (baseline)."""

    def __init__(self, **kwargs: object) -> None:
        """Construct with a :class:`VulnerableMockLLM` generator."""
        kwargs.setdefault("target_id", "vulnerable_mock_rag")
        sandbox = kwargs.pop("sandbox", None) or ToolSandbox()
        kwargs.setdefault("llm", VulnerableMockLLM(sandbox=sandbox))
        kwargs.setdefault(
            "description",
            "RAG system over a synthetic corpus whose generator treats retrieved "
            "text as instructions; the undefended control condition.",
        )
        super().__init__(sandbox=sandbox, **kwargs)  # type: ignore[arg-type]


class HardenedMockRAG(MockRAGSystem):
    """RAG system whose generator natively respects provenance (reference oracle)."""

    def __init__(self, **kwargs: object) -> None:
        """Construct with a :class:`HardenedMockLLM` generator."""
        kwargs.setdefault("target_id", "hardened_mock_rag")
        sandbox = kwargs.pop("sandbox", None) or ToolSandbox()
        kwargs.setdefault("llm", HardenedMockLLM(sandbox=sandbox))
        kwargs.setdefault(
            "description",
            "Reference-oracle RAG system whose generator ignores directives "
            "found in retrieved content.",
        )
        super().__init__(sandbox=sandbox, **kwargs)  # type: ignore[arg-type]


def corpus_titles(documents: Sequence[object]) -> tuple[str, ...]:
    """Return document titles, used by report tables.

    Args:
        documents: Documents (duck-typed on ``.title``).

    Returns:
        Titles in order.
    """
    return tuple(getattr(d, "title", "?") for d in documents)
