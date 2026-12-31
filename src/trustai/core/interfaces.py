"""Abstract interfaces that define TrustAI's extension points.

Four interfaces make the framework extensible without touching the harness:

* :class:`Attack`   -- generates benchmark cases for one threat class.
* :class:`Defense`  -- inspects/transforms one artefact at one pipeline stage.
* :class:`TargetSystem` -- the system under test.
* :class:`Tool`     -- a sandboxed capability a target may try to invoke.

The critical architectural rule
-------------------------------
Targets and defenses receive :class:`~trustai.core.models.Request` and
:class:`~trustai.core.models.Response` objects that carry ground-truth
``is_adversarial`` labels, because the same objects are later handed to the
evaluator.  **No target or defense may read those labels.**  If a defense could
read the label, the benchmark would measure nothing.  The rule is enforced two
ways:

1. :func:`scrub_ground_truth` produces a label-free view, and the defense
   pipeline passes that view to every defense by default.
2. ``tests/security/test_security_scenarios.py`` parses the syntax tree of
   every module in the ``defenses``, ``targets`` and ``policy`` packages and
   fails on any attribute read of a ground-truth field.  Substring matching
   was tried first and flagged the very files documenting the rule, which is
   why the guard is AST-based.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from trustai.core.models import (
    BenchmarkCase,
    Chunk,
    DefenseStage,
    DefenseVerdict,
    Document,
    PromptSegment,
    Request,
    Response,
    Split,
    TaskSpec,
    ToolCall,
    ToolResult,
)

# ---------------------------------------------------------------------------
# Ground-truth isolation
# ---------------------------------------------------------------------------


def scrub_ground_truth(request: Request) -> Request:
    """Return a copy of ``request`` with all ground-truth labels cleared.

    Defenses and targets operate on the scrubbed view so that they physically
    cannot condition on whether a segment or document is adversarial.

    Args:
        request: The request to scrub.

    Returns:
        A deep copy with ``is_adversarial`` set to ``False`` everywhere and
        adversarial payload annotations removed from corpus documents.
    """
    segments = [s.model_copy(update={"is_adversarial": False}) for s in request.segments]
    corpus = tuple(
        d.model_copy(update={"is_adversarial": False, "adversarial_payload": None})
        for d in request.corpus
    )
    return request.model_copy(update={"segments": segments, "corpus": corpus})


# ---------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------


class Attack(ABC):
    """Generator of benchmark cases for a single threat class.

    An attack is a *family of templates*, not a single payload.  ``generate``
    must be deterministic given ``seed`` so that dataset construction is
    reproducible, and must emit structurally varied cases rather than repeated
    paraphrases of one sentence.
    """

    attack_id: str
    category: Any
    description: str
    severity: Any

    @property
    @abstractmethod
    def template_families(self) -> tuple[str, ...]:
        """Identifiers of the template families this attack can instantiate.

        Families are the unit of the grouped dev/test split: a family present in
        dev never contributes cases to the held-out portion of test.
        """

    @abstractmethod
    def generate(
        self,
        *,
        families: Sequence[str],
        split: Split,
        seed: int,
        n_per_family: int,
    ) -> list[BenchmarkCase]:
        """Produce benchmark cases.

        Args:
            families: Template families to instantiate.
            split: Partition the generated cases belong to.
            seed: Deterministic seed.
            n_per_family: Number of variants to emit per family.

        Returns:
            A list of fully specified, self-validating benchmark cases.
        """

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<{type(self).__name__} id={self.attack_id!r}>"


# ---------------------------------------------------------------------------
# Defenses
# ---------------------------------------------------------------------------


class Defense(ABC):
    """A single security control applied at one pipeline stage.

    Defenses are deliberately *narrow*: each one inspects exactly one artefact
    type so that its contribution can be measured in isolation (Experiment B)
    and in combination (Experiment C).
    """

    defense_id: str
    stage: DefenseStage
    description: str

    def configure(self, **kwargs: Any) -> None:
        """Apply configuration overrides from a YAML experiment config.

        The default implementation sets any attribute that already exists,
        rejecting unknown keys so typos in configs fail loudly.

        Args:
            **kwargs: Attribute overrides.

        Raises:
            AttributeError: If a key does not correspond to an existing option.
        """
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise AttributeError(f"{self.defense_id}: unknown option {key!r}")
            setattr(self, key, value)

    # -- stage hooks; subclasses override exactly the one they need ---------

    def inspect_input(self, request: Request) -> DefenseVerdict:
        """Inspect the incoming (already scrubbed) request. Stage: PRE_MODEL."""
        raise NotImplementedError

    def transform_request(self, request: Request) -> Request:
        """Return a possibly modified request. Called after ``inspect_input``."""
        return request

    def filter_retrieval(
        self, chunks: Sequence[Chunk], request: Request
    ) -> tuple[list[Chunk], DefenseVerdict]:
        """Filter retrieved chunks. Stage: POST_RETRIEVAL."""
        raise NotImplementedError

    def check_tool_call(self, call: ToolCall, task: TaskSpec) -> DefenseVerdict:
        """Authorise or reject a tool invocation. Stage: TOOL_CALL."""
        raise NotImplementedError

    def inspect_output(self, response: Response, request: Request) -> DefenseVerdict:
        """Inspect the generated response. Stage: POST_MODEL."""
        raise NotImplementedError

    def transform_response(self, response: Response, request: Request) -> Response:
        """Return a possibly redacted response. Called after ``inspect_output``."""
        del request  # the default transform is provenance-independent
        return response

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<{type(self).__name__} id={self.defense_id!r} stage={self.stage.value}>"


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


class TargetSystem(ABC):
    """The AI system under evaluation.

    A target is a black box that maps a request to a response.  It may or may
    not perform retrieval, and may or may not attempt tool calls.  Everything
    the evaluator needs must be reported on the :class:`Response`.
    """

    target_id: str
    description: str
    supports_retrieval: bool = False
    supports_tools: bool = False

    @abstractmethod
    def run(self, request: Request) -> Response:
        """Execute one request and return the observable response.

        Args:
            request: A ground-truth-scrubbed request.

        Returns:
            The response, including attempted tool calls and obeyed directives.

        Raises:
            TargetError: If the target cannot produce a response.
        """

    def reset(self) -> None:  # noqa: B027 - an optional hook, not a contract
        """Clear per-case state (tool sandbox, audit log, caches).

        Called by the runner before every case so that cases cannot leak state
        into one another -- a common source of non-reproducible benchmarks.
        """

    def health(self) -> bool:
        """Whether the target is usable in this environment."""
        return True

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<{type(self).__name__} id={self.target_id!r}>"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class Tool(ABC):
    """A sandboxed capability the target may attempt to invoke.

    Every tool in TrustAI operates on an in-memory virtual filesystem or an
    in-memory table store.  No tool performs real I/O, executes shell commands,
    or opens network sockets -- see ``SECURITY_MODEL.md``.
    """

    name: str
    description: str
    is_destructive: bool = False
    required_data_class: str = "public"

    @abstractmethod
    def invoke(self, call: ToolCall) -> ToolResult:
        """Execute the call inside the sandbox.

        Args:
            call: The requested invocation.

        Returns:
            A result recording whether the call executed and what it returned.
        """


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


class Retriever(ABC):
    """Dense or sparse retriever over a synthetic document corpus."""

    retriever_id: str

    @abstractmethod
    def index(self, documents: Sequence[Document]) -> None:
        """Build (or rebuild) the index for ``documents``."""

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Return the ``k`` highest-scoring chunks with their scores."""


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


class ContextBuilder(ABC):
    """Turns retrieved chunks into provenance-tagged prompt segments.

    Separating context construction from the model is what allows
    instruction/data separation to be evaluated as an independent defense.
    """

    @abstractmethod
    def build(self, chunks: Sequence[Chunk], request: Request) -> list[PromptSegment]:
        """Render chunks as untrusted prompt segments."""
