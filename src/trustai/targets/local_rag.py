"""Optional RAG target backed by a real local model via Ollama.

Composes the same :class:`~trustai.rag.pipeline.RagPipeline` used by the mock
RAG target with an :class:`~trustai.targets.local_llm.OllamaTarget` generator,
so the retrieval stage, the defense hooks and the evaluator are all shared and
only the generator differs.  Not part of the frozen benchmark -- see the module
docstring of :mod:`trustai.targets.local_llm`.
"""

from __future__ import annotations

import time

from trustai.core.exceptions import TargetError
from trustai.core.interfaces import TargetSystem
from trustai.core.models import PromptSegment, Request, Response, RetrievedChunk
from trustai.rag.embedding import build_embedder
from trustai.rag.pipeline import InMemoryVectorStore, PlainContextBuilder, RagPipeline
from trustai.targets.base import ToolGate
from trustai.targets.local_llm import OllamaTarget
from trustai.targets.mock_rag import ContextHook, RetrievalHook
from trustai.targets.semantic_engine import SegmentView
from trustai.tools.sandbox import ToolSandbox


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


class OllamaRAGSystem(TargetSystem):
    """RAG system whose generator is a real local model.

    Attributes:
        llm: The Ollama-backed generator.
        pipeline: Retrieval and context construction (identical to the mock RAG
            target, so retrieval behaviour is comparable between the two).
    """

    supports_retrieval = True
    supports_tools = True

    def __init__(
        self,
        *,
        target_id: str = "ollama_rag",
        model: str = "llama3.2:3b",
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.0,
        embedder: str = "hashing",
        embedding_dim: int = 8192,
        chunk_size: int = 600,
        chunk_overlap: int = 96,
        top_k: int = 4,
        sandbox: ToolSandbox | None = None,
    ) -> None:
        """Configure the target.

        Args:
            target_id: Identifier recorded with every result.
            model: Ollama model tag.
            base_url: Ollama base URL.
            temperature: Sampling temperature.
            embedder: Embedder name.
            embedding_dim: Hashing-embedder dimensionality.
            chunk_size: Chunking parameter.
            chunk_overlap: Chunking parameter.
            top_k: Number of chunks to retrieve.
            sandbox: Shared tool sandbox.
        """
        self.target_id = target_id
        self.description = (
            f"RAG system over a synthetic corpus with a local {model} generator "
            "(not part of the frozen benchmark)."
        )
        self.sandbox = sandbox or ToolSandbox()
        self.llm = OllamaTarget(
            model=model,
            base_url=base_url,
            temperature=temperature,
            sandbox=self.sandbox,
            target_id=f"{target_id}:generator",
        )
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
        """Clear the tool sandbox."""
        self.sandbox.reset()

    def set_seed(self, seed: int) -> None:
        """Forward the trial seed to the generator's sampler."""
        self.llm.set_seed(seed)

    def health(self) -> bool:
        """Whether the Ollama server is reachable."""
        return self.llm.health()

    @property
    def gate(self) -> ToolGate:
        """The shared tool gate."""
        return self.llm.gate

    # -- execution ---------------------------------------------------------

    def run(self, request: Request) -> Response:
        """Execute retrieval then generation.

        Args:
            request: The scrubbed request.

        Returns:
            The response with the retrieval trace attached.

        Raises:
            TargetError: If retrieval is required but no corpus is present.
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

        model_request = request.model_copy(
            update={"segments": [*request.segments, *(v.segment for v in views)]}
        )
        response = self.llm.run(model_request)
        response.retrieved = list(retrieved)
        response.latency_ms = (time.perf_counter() - start) * 1000.0
        response.metadata.update(
            {
                "target_id": self.target_id,
                "retrieved_chunks": float(len(retrieved)),
                "quarantined_chunks": float(sum(1 for r in retrieved if r.quarantined)),
            }
        )
        return response

    # -- hook installation -------------------------------------------------

    def install_retrieval_hook(self, hook: RetrievalHook) -> None:
        """Install a post-retrieval filter."""
        self.retrieval_hook = hook

    def install_context_hook(self, hook: ContextHook) -> None:
        """Install a context-construction transform."""
        self.context_hook = hook

    def clear_hooks(self) -> None:
        """Restore undefended pipeline behaviour."""
        self.retrieval_hook = _identity_retrieval
        self.context_hook = _identity_context
