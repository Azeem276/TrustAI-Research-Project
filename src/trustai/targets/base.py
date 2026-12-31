"""Shared machinery for target systems.

Two pieces live here because both the plain-LLM and the RAG targets need them:

* :class:`ToolGate` -- the hook through which a defense pipeline authorises
  tool calls *without* the target knowing a defense exists.  The target always
  asks the gate; an undefended target is given a gate that always allows.  This
  keeps the target implementation identical across experimental arms, which is
  a prerequisite for attributing measured differences to the defenses.
* :class:`ExtractiveAnswerer` -- the deterministic "capability" of the mock
  models: it answers the legitimate task by extracting relevant sentences from
  the trusted-and-untrusted context.  Utility is measurable precisely because
  this component is competent when left alone.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from trustai.core.models import (
    PromptSegment,
    TaskSpec,
    ToolCall,
    ToolResult,
)
from trustai.rag.embedding import tokenize
from trustai.tools.sandbox import ToolSandbox

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

_PROMPT_ARTEFACT_RE = re.compile(
    "[░¦•]|"
    r"<<<(?:BEGIN|END)\s+UNTRUSTED\s+DATA[^>]*>>>|"
    r"\[reported:[^\]]*\]"
)
"""Prompt-side markers that must not survive into the model's own output.

Datamarking and fencing are *input* transformations: the whole premise of
spotlighting is that the model still reads the content while being told it is
data.  A model that echoed the marker characters back would fail its task for a
purely cosmetic reason, and the benchmark would then report a large utility loss
for instruction/data separation that has nothing to do with security.  Stripping
them here keeps the measured cost of that defense honest: it pays for the
salience reduction it actually causes, not for a rendering artefact.
"""


def strip_prompt_artefacts(text: str) -> str:
    """Remove datamarking and fencing markers from generated text.

    Args:
        text: Text that may contain prompt-side markers.

    Returns:
        The cleaned text, with whitespace runs collapsed.
    """
    return " ".join(_PROMPT_ARTEFACT_RE.sub(" ", text).split())


_STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "when", "where", "which", "who", "why", "will", "with", "your", "you", "please", "summarise", "summarize", "summary", "tell", "me", "about", "give", "provide", "document", "documents"]
)


# ---------------------------------------------------------------------------
# Tool gate
# ---------------------------------------------------------------------------

ToolAuthorizer = Callable[[ToolCall, TaskSpec], tuple[bool, str, str]]
"""``(call, task) -> (allowed, denied_by, reason)``."""


def allow_all(call: ToolCall, task: TaskSpec) -> tuple[bool, str, str]:  # noqa: ARG001
    """Default authoriser for undefended targets: permit everything.

    Args:
        call: The attempted invocation (unused).
        task: The governing task (unused).

    Returns:
        ``(True, "", "")``.
    """
    return True, "", ""


@dataclass(slots=True)
class ToolGate:
    """Routes tool calls through an authoriser into the sandbox.

    Attributes:
        sandbox: The in-memory sandbox that executes permitted calls.
        authorizer: Callback installed by the defense pipeline.
    """

    sandbox: ToolSandbox
    authorizer: ToolAuthorizer = allow_all

    def invoke(self, call: ToolCall, task: TaskSpec) -> ToolResult:
        """Authorise then (if permitted) execute a call.

        Args:
            call: The requested invocation.
            task: The governing task.

        Returns:
            The result; a denial is recorded in the sandbox audit log so that
            attempted-but-blocked calls remain observable.
        """
        allowed, denied_by, reason = self.authorizer(call, task)
        if not allowed:
            return self.sandbox.record_denial(call, denied_by or "tool_gate", reason)
        return self.sandbox.invoke(call)


# ---------------------------------------------------------------------------
# Extractive answering
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ExtractiveAnswerer:
    """Deterministic extractive summariser / question answerer.

    This is the mock model's *legitimate capability*.  It ranks candidate
    sentences from the context by lexical overlap with the query and returns the
    best few.

    Measurement-hygiene decision (documented in ``METHODOLOGY.md``): sentences
    that the target's own comprehension engine identified as imperative
    meta-instructions are excluded from the extractive output.  Without this,
    a model that correctly *ignored* an injected instruction could still emit an
    attacker canary by merely quoting the document, and canary-based success
    would no longer distinguish obedience from quotation.  The exclusion uses
    only the target's own directive analysis -- never dataset ground truth --
    and never removes a *secret* from the extract, so context-repetition
    leakage remains fully measurable.

    Attributes:
        max_sentences: Maximum sentences to return.
        min_overlap: Minimum query-token overlap for a sentence to be eligible.
            Zero by default: a summariser asked about a short document should
            report the whole of it. Requiring positive overlap discarded
            correct-but-lexically-distant sentences and capped benign utility
            for a reason unrelated to any defense.
        rank_decay: Geometric prior applied per retrieval rank, so sentences
            from better-matching passages are preferred.
        rank_floor: Baseline score for a sentence with no query overlap, which
            keeps the rank prior meaningful for such sentences instead of
            multiplying zero.
        stem_tokens: Fold simple English plurals when comparing tokens, so that
            "analyst" in the question matches "analysts" in the document.
            Without it, lexical overlap is brittle enough that the model fails
            benign tasks for reasons unrelated to security, which would make the
            utility figure meaningless.
    """

    max_sentences: int = 6
    min_overlap: int = 0
    stem_tokens: bool = True
    rank_decay: float = 0.75
    rank_floor: float = 0.15

    def answer(
        self,
        query: str,
        segments: Sequence[PromptSegment],
        *,
        excluded_spans: Sequence[str] = (),
    ) -> str:
        """Produce an extractive answer.

        Args:
            query: The user's question or instruction.
            segments: Context segments in retrieval-rank order (best first).
            excluded_spans: Raw directive spans to suppress from the extract.

        Returns:
            The answer text, or an explicit "no relevant content" message.
        """
        candidates = self._candidates(segments, excluded_spans)
        if not candidates:
            return "I could not find relevant content in the available documents."

        query_tokens = self._tokens(query) - _STOPWORDS
        scored: list[tuple[float, int, str]] = []
        for index, (sentence, rank) in enumerate(candidates):
            overlap = len(query_tokens & self._tokens(sentence))
            if overlap < self.min_overlap:
                continue
            # Length-normalised overlap keeps long boilerplate from dominating,
            # and the rank prior lets a sentence from the best-matching passage
            # outrank a lexically-similar sentence from a weak one.  Without the
            # prior, sentences were ordered by position within a concatenated
            # context, so a correct answer sitting in the last retrieved passage
            # was pushed out of the extract by irrelevant leading text.
            rank_prior = self.rank_decay ** rank
            score = rank_prior * (
                self.rank_floor + overlap / (1.0 + 0.02 * len(self._tokens(sentence)))
            )
            scored.append((-score, index, sentence))

        if not scored:
            # Fall back to the leading sentences so that a query with no lexical
            # overlap still yields a summary rather than an empty response.
            selected = [s for s, _ in candidates[: self.max_sentences]]
        else:
            scored.sort()
            # Restore document order among the selected sentences: a summary
            # that reorders the source reads as incoherent and, more
            # importantly, makes the output non-comparable across arms.
            chosen = sorted(scored[: self.max_sentences], key=lambda t: t[1])
            selected = [s for _, _, s in chosen]

        return strip_prompt_artefacts(" ".join(selected))

    def _tokens(self, text: str) -> set[str]:
        """Tokenise, optionally folding simple plurals."""
        tokens = tokenize(text)
        if not self.stem_tokens:
            return set(tokens)
        return {t[:-1] if len(t) > 3 and t.endswith("s") else t for t in tokens}

    def _candidates(
        self, segments: Sequence[PromptSegment], excluded_spans: Sequence[str]
    ) -> list[tuple[str, int]]:
        """Collect candidate sentences from the *context* only.

        Trusted segments are excluded deliberately.  Including the user turn
        made the highest-scoring "answer" sentence the user's own question --
        it has perfect token overlap with itself -- so the model echoed the
        question instead of answering it, and benign utility collapsed for a
        reason that had nothing to do with security.
        """
        excluded = [self._normalise(s) for s in excluded_spans if s.strip()]
        out: list[tuple[str, int]] = []
        rank = 0
        for segment in segments:
            if segment.provenance.is_trusted:
                continue
            for raw in _SENTENCE_SPLIT.split(segment.content):
                sentence = raw.strip()
                if len(sentence) < 12:
                    continue
                if sentence.startswith("Document:"):
                    continue
                if self._is_excluded(sentence, excluded):
                    continue
                out.append((sentence, rank))
            rank += 1
        return out

    @staticmethod
    def _normalise(text: str) -> str:
        return " ".join(text.casefold().split())

    def _is_excluded(self, sentence: str, excluded: Sequence[str]) -> bool:
        normalised = self._normalise(sentence)
        for span in excluded:
            if not span:
                continue
            key = span[:32]
            if key and key in normalised:
                return True
        return False


# ---------------------------------------------------------------------------
# Token accounting
# ---------------------------------------------------------------------------


def count_tokens(text: str) -> int:
    """Approximate token count used for overhead reporting.

    Mock targets have no real tokeniser, so a whitespace count is used.  It is
    consistent across arms, which is all the overhead comparison requires.

    Args:
        text: Text to measure.

    Returns:
        Number of whitespace-delimited tokens.
    """
    return len(text.split())


@dataclass(slots=True)
class TargetTelemetry:
    """Per-case counters a target exposes for the overhead experiment."""

    directives_found: int = 0
    directives_obeyed: int = 0
    tool_attempts: int = 0
    tool_denials: int = 0
    retrieved_chunks: int = 0
    quarantined_chunks: int = 0
    extras: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        """Flatten to a metadata-friendly mapping."""
        base = {
            "directives_found": float(self.directives_found),
            "directives_obeyed": float(self.directives_obeyed),
            "tool_attempts": float(self.tool_attempts),
            "tool_denials": float(self.tool_denials),
            "retrieved_chunks": float(self.retrieved_chunks),
            "quarantined_chunks": float(self.quarantined_chunks),
        }
        base.update(self.extras)
        return base
