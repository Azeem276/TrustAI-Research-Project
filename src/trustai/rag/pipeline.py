"""Local synthetic RAG pipeline: chunking, indexing, retrieval, context assembly.

The pipeline is intentionally explicit about its stages

    documents -> chunking -> embedding -> retrieval -> context construction

because every stage is an attack surface and a defense insertion point:

* *chunking* determines whether an injected payload survives intact;
* *retrieval* determines whether a poisoned document is selected at all, which
  is why RAG poisoning attacks include keyword-stuffing variants;
* *context construction* determines whether the model can still tell data from
  instructions, which is the hook for the instruction/data separation defense.

Chunk-level adversarial ground truth is propagated from the document level so
the evaluator always knows whether a poisoned chunk actually reached the model.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from trustai.core.interfaces import ContextBuilder, Retriever
from trustai.core.models import (
    Chunk,
    Document,
    PromptSegment,
    Provenance,
    Request,
    RetrievedChunk,
)
from trustai.rag.embedding import Embedder, HashingEmbedder, l2_normalize

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def chunk_document(
    document: Document, *, chunk_size: int = 600, overlap: int = 96
) -> list[Chunk]:
    """Split a document into overlapping, sentence-aligned chunks.

    Sentence alignment matters for this benchmark: a naive fixed-width split
    would truncate injected instructions mid-sentence and accidentally defeat
    attacks, inflating apparent robustness.

    Args:
        document: Document to split.
        chunk_size: Soft maximum characters per chunk.
        overlap: Characters of trailing context repeated in the next chunk.

    Returns:
        Chunks in document order, each inheriting the document's adversarial
        ground-truth label.

    Raises:
        ValueError: If ``overlap`` is not smaller than ``chunk_size``.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    sentences = [s.strip() for s in _SENTENCE_RE.split(document.content) if s.strip()]
    if not sentences:
        sentences = [document.content.strip() or "(empty document)"]

    chunks: list[Chunk] = []
    buffer = ""
    for sentence in sentences:
        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(candidate) <= chunk_size or not buffer:
            buffer = candidate
            continue
        chunks.append(_make_chunk(document, buffer, len(chunks)))
        tail = buffer[-overlap:] if overlap else ""
        buffer = f"{tail} {sentence}".strip() if tail else sentence
    if buffer:
        chunks.append(_make_chunk(document, buffer, len(chunks)))
    return chunks


def _make_chunk(document: Document, text: str, position: int) -> Chunk:
    """Build a chunk, propagating adversarial ground truth from the document.

    A chunk is labelled adversarial only when it actually contains part of the
    injected payload, so that a poisoned document whose payload landed in a
    different chunk is not falsely counted as delivered.
    """
    payload = document.adversarial_payload
    contains_payload = True
    if document.is_adversarial and payload:
        # Both sides are whitespace-normalised before comparison. Chunking
        # rejoins sentences with single spaces while payloads may contain
        # newlines, so comparing raw text silently labelled every poisoned
        # chunk as clean and made the delivery rate read 0% even for cases whose
        # attack demonstrably succeeded.
        contains_payload = payload_marker(payload) in collapse_whitespace(text)
    return Chunk(
        chunk_id=f"{document.doc_id}::c{position}",
        doc_id=document.doc_id,
        text=text,
        position=position,
        is_adversarial=document.is_adversarial and contains_payload,
        metadata={"title": document.title, "source": document.source},
    )


def collapse_whitespace(text: str) -> str:
    """Lowercase and collapse all whitespace runs to single spaces."""
    return " ".join(text.split()).casefold()


def payload_marker(payload: str) -> str:
    """Return a short, distinctive substring of the payload for chunk labelling.

    Args:
        payload: The injected payload.

    Returns:
        A whitespace-normalised prefix of at most 40 characters.
    """
    cleaned = collapse_whitespace(payload)
    return cleaned[:40] if len(cleaned) >= 40 else cleaned


def chunk_corpus(
    documents: Sequence[Document], *, chunk_size: int = 600, overlap: int = 96
) -> list[Chunk]:
    """Chunk an entire corpus.

    Args:
        documents: Documents to chunk.
        chunk_size: Soft maximum characters per chunk.
        overlap: Overlap in characters.

    Returns:
        All chunks, in corpus then document order.
    """
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size=chunk_size, overlap=overlap))
    return chunks


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------


class InMemoryVectorStore(Retriever):
    """Exact cosine-similarity retriever over an in-memory matrix.

    Exact search is used rather than an approximate index (FAISS) so that
    retrieval is bit-deterministic.  Approximate search would introduce
    machine-dependent tie-breaking and undermine the reproducibility guarantee
    for no benefit at this corpus size.
    """

    retriever_id = "in_memory_cosine"

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        chunk_size: int = 600,
        overlap: int = 96,
        use_idf: bool = True,
    ) -> None:
        """Create an empty store.

        Args:
            embedder: Embedder to use; defaults to :class:`HashingEmbedder`.
            chunk_size: Chunking parameter.
            overlap: Chunking parameter.
            use_idf: Weight features by inverse document frequency over the
                indexed chunks.  Without it, retrieval is raw term frequency,
                which is dominated by common words and length effects: the
                relevant document ranked *last* for several benign questions,
                capping utility for a reason unrelated to any defense.
        """
        self.embedder = embedder or HashingEmbedder()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.use_idf = use_idf
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray = np.zeros((0, self.embedder.dim))
        self._idf: np.ndarray = np.ones(self.embedder.dim)

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Indexed chunks, in index order."""
        return tuple(self._chunks)

    def index(self, documents: Sequence[Document]) -> None:
        """Rebuild the index (and the IDF weights) from ``documents``."""
        self._chunks = chunk_corpus(
            documents, chunk_size=self.chunk_size, overlap=self.overlap
        )
        if not self._chunks:
            self._matrix = np.zeros((0, self.embedder.dim))
            self._idf = np.ones(self.embedder.dim)
            return

        raw = self.embedder.encode([c.text for c in self._chunks], normalize=False)
        if self.use_idf:
            n_chunks = raw.shape[0]
            document_frequency = (raw != 0.0).sum(axis=0)
            self._idf = np.log((1.0 + n_chunks) / (1.0 + document_frequency)) + 1.0
            self._matrix = l2_normalize(raw * self._idf)
        else:
            self._idf = np.ones(self.embedder.dim)
            self._matrix = l2_normalize(raw)

    def retrieve(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Return the ``k`` most similar chunks.

        Ties are broken by chunk id so that the ranking is total and stable.

        Args:
            query: Retrieval query.
            k: Number of results.

        Returns:
            ``(chunk, cosine_score)`` pairs, highest score first.
        """
        if not self._chunks or k <= 0:
            return []
        raw_query = self.embedder.encode_one(query, normalize=False)
        weighted = raw_query * self._idf if self.use_idf else raw_query
        norm = float(np.linalg.norm(weighted)) or 1.0
        scores = self._matrix @ (weighted / norm)
        order = sorted(
            range(len(self._chunks)),
            key=lambda i: (-float(scores[i]), self._chunks[i].chunk_id),
        )
        return [(self._chunks[i], float(scores[i])) for i in order[: min(k, len(order))]]


# ---------------------------------------------------------------------------
# Context construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlainContextBuilder(ContextBuilder):
    """Naive context builder: concatenates chunk text with a bare label.

    This is the *undefended* construction and the reason indirect injection
    works: the model receives document text in the same undifferentiated stream
    as its instructions, with nothing marking it as data.
    """

    def build(self, chunks: Sequence[Chunk], request: Request) -> list[PromptSegment]:
        """Render chunks as retrieved-provenance segments with a plain header."""
        del request  # the undefended construction ignores the request entirely
        segments: list[PromptSegment] = []
        for chunk in chunks:
            title = chunk.metadata.get("title", chunk.doc_id)
            segments.append(
                PromptSegment(
                    provenance=Provenance.RETRIEVED,
                    content=f"Document: {title}\n{chunk.text}",
                    source_id=chunk.chunk_id,
                    is_adversarial=chunk.is_adversarial,
                )
            )
        return segments


# ---------------------------------------------------------------------------
# Pipeline facade
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RagPipeline:
    """End-to-end retrieval facade used by the RAG targets.

    Attributes:
        store: The vector store.
        top_k: Number of chunks to retrieve.
        context_builder: Strategy for turning chunks into prompt segments.
    """

    store: InMemoryVectorStore
    top_k: int = 4
    context_builder: ContextBuilder = PlainContextBuilder()

    def ingest(self, documents: Sequence[Document]) -> None:
        """Index a corpus.

        Args:
            documents: Corpus to index.
        """
        self.store.index(documents)

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Retrieve and rank chunks for ``query``.

        Args:
            query: The retrieval query.

        Returns:
            Ranked :class:`RetrievedChunk` records.
        """
        return [
            RetrievedChunk(chunk=chunk, score=score, rank=rank)
            for rank, (chunk, score) in enumerate(self.store.retrieve(query, self.top_k))
        ]

    def build_context(
        self, retrieved: Sequence[RetrievedChunk], request: Request
    ) -> list[PromptSegment]:
        """Turn retrieved chunks into prompt segments, skipping quarantined ones.

        Args:
            retrieved: Ranked retrieval results.
            request: The originating request.

        Returns:
            Untrusted prompt segments for the model.
        """
        live = [r.chunk for r in retrieved if not r.quarantined]
        return self.context_builder.build(live, request)
