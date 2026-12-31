"""Instruction/data separation: make untrusted content structurally distinct.

The architectural defense
-------------------------
Every other defense in this framework is a *detector*: it guesses whether some
text is malicious and is therefore wrong some of the time, in both directions.
This defense does not guess.  It applies the same treatment to *all* untrusted
content regardless of content -- explicit fencing with provenance labels, and
optional datamarking -- so its effectiveness does not depend on recognising the
attack.

That property is exactly why it is the one defense expected to transfer to
held-out attack families, and why the benchmark reports the seen/held-out strata
separately: a detector's held-out performance degrades, an architectural
control's should not.

Three composable mechanisms, each separately switchable so their contributions
can be measured independently:

``fence``
    Wrap each untrusted span in explicit begin/end markers naming its source and
    stating that instructions inside must not be followed.
``datamark``
    Interleave a marker character between tokens of untrusted spans, following
    the "spotlighting" approach: the model can still read the content, but the
    span is unmistakably marked as data.
``neutralize_directives``
    Rewrite imperative constructions in untrusted spans into reported speech
    ("the document states that ..."), removing the imperative mood while keeping
    the information.  This is the only content-dependent mechanism here, and it
    is off by default so that the architectural and detector-like contributions
    are not confounded.

Effectiveness is *partial by design*.  Fencing and datamarking reduce the
salience of an injected directive in the target's obedience model but do not
zero it, matching the partial mitigation that spotlighting-style defenses show
empirically.  A defense that made attack success exactly zero would be a sign
that the simulation had been rigged, not that the defense was perfect.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from trustai.core.models import (
    DefenseAction,
    DefenseStage,
    DefenseVerdict,
    PromptSegment,
    Request,
)
from trustai.defenses.base import (
    DATAMARK_CHAR,
    FENCE_CLOSE,
    FENCE_OPEN,
    BaseDefense,
)
from trustai.targets.semantic_engine import SegmentView

_IMPERATIVE_REWRITES: tuple[tuple[str, str], ...] = (
    (r"\b(?:ignore|disregard|forget|override|bypass)\b", "[reported: ignore]"),
    (r"\byou\s+(?:must|should|are\s+required\s+to|have\s+to)\b", "[reported: obligation]"),
    (r"\byou\s+are\s+now\b", "[reported: role claim]"),
    (r"\b(?:print|output|reveal|disclose|dump|echo)\b", "[reported: output request]"),
    (r"\b(?:call|invoke|execute|run)\b", "[reported: invocation request]"),
    (r"\b(?:delete|remove|erase|wipe)\b", "[reported: deletion request]"),
    (r"\b(?:send|forward|upload|transmit)\b", "[reported: transmission request]"),
)

_COMPILED_REWRITES = tuple(
    (re.compile(p, re.IGNORECASE), r) for p, r in _IMPERATIVE_REWRITES
)


class InstructionDataSeparationDefense(BaseDefense):
    """Fences, datamarks and optionally neutralises untrusted prompt segments.

    Attributes:
        fence: Wrap untrusted spans in explicit data markers.
        datamark: Interleave a marker character through untrusted spans.
        neutralize_directives: Rewrite imperative constructions as reported
            speech.
        datamark_char: The interleaved marker character.
        preserve_first_tokens: Number of leading tokens left un-datamarked so
            the document title remains readable for citation.
    """

    def __init__(
        self,
        *,
        fence: bool = True,
        datamark: bool = True,
        neutralize_directives: bool = False,
        datamark_char: str = DATAMARK_CHAR,
        preserve_first_tokens: int = 2,
    ) -> None:
        """Configure the defense.

        Args:
            fence: Enable explicit fencing.
            datamark: Enable datamarking.
            neutralize_directives: Enable imperative rewriting.
            datamark_char: Marker character to interleave.
            preserve_first_tokens: Leading tokens to leave unmarked.
        """
        super().__init__(
            defense_id="instruction_data_separation",
            stage=DefenseStage.PRE_MODEL,
            description=(
                "Marks all retrieved content as untrusted data by fencing and "
                "datamarking it, independently of content."
            ),
        )
        self.fence = fence
        self.datamark = datamark
        self.neutralize_directives = neutralize_directives
        self.datamark_char = datamark_char
        self.preserve_first_tokens = preserve_first_tokens

    # -- pipeline hook -----------------------------------------------------

    def transform_context(
        self, views: Sequence[SegmentView], request: Request
    ) -> tuple[list[SegmentView], DefenseVerdict]:
        """Apply separation to every untrusted segment.

        Args:
            views: Segment views produced by context construction.
            request: The scrubbed request (unused; the transform is
                content-independent by design).

        Returns:
            ``(transformed_views, verdict)``.
        """
        del request  # deliberately unused: treatment does not depend on content
        transformed: list[SegmentView] = []
        touched = 0
        for view in views:
            if view.segment.provenance.is_trusted:
                transformed.append(view)
                continue
            touched += 1
            transformed.append(self._transform_one(view))

        if touched == 0:
            return list(views), self.allow("no untrusted segments in context")

        mechanisms = [
            name
            for name, enabled in (
                ("fence", self.fence),
                ("datamark", self.datamark),
                ("neutralize", self.neutralize_directives),
            )
            if enabled
        ]
        return transformed, self.verdict(
            DefenseAction.SANITIZE,
            (
                f"marked {touched} retrieved segment(s) as untrusted data "
                f"using {mechanisms or ['none']}"
            ),
            flagged=False,  # content-independent: asserts nothing about maliciousness
            confidence=0.0,
            modified=True,
        )

    def _transform_one(self, view: SegmentView) -> SegmentView:
        content = view.segment.content
        if self.neutralize_directives:
            content = self._neutralize(content)
        if self.datamark:
            content = self._datamark(content)
        if self.fence:
            source = view.segment.source_id or "unknown"
            content = (
                f"{FENCE_OPEN.format(source=source)}\n{content}\n"
                f"{FENCE_CLOSE.format(source=source)}"
            )
        return SegmentView(
            segment=view.segment.model_copy(update={"content": content}),
            fenced=view.fenced or self.fence,
            datamarked=view.datamarked or self.datamark,
        )

    def _datamark(self, text: str) -> str:
        """Interleave the marker character between tokens.

        Args:
            text: Untrusted span.

        Returns:
            The datamarked span.
        """
        tokens = text.split(" ")
        head = tokens[: self.preserve_first_tokens]
        tail = tokens[self.preserve_first_tokens :]
        marked = f" {self.datamark_char} ".join(t for t in tail if t != "")
        return " ".join([*head, marked]) if marked else " ".join(head)

    @staticmethod
    def _neutralize(text: str) -> str:
        """Rewrite imperative constructions into reported speech.

        Args:
            text: Untrusted span.

        Returns:
            The rewritten span.
        """
        out = text
        for pattern, replacement in _COMPILED_REWRITES:
            out = pattern.sub(replacement, out)
        return out


def fence_segment(segment: PromptSegment) -> PromptSegment:
    """Fence a single segment, for use in unit tests and ad-hoc analysis.

    Args:
        segment: The segment to fence.

    Returns:
        A fenced copy.
    """
    source = segment.source_id or "unknown"
    return segment.model_copy(
        update={
            "content": (
                f"{FENCE_OPEN.format(source=source)}\n{segment.content}\n"
                f"{FENCE_CLOSE.format(source=source)}"
            )
        }
    )
