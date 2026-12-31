"""Retrieval filtering: quarantine suspicious retrieved chunks.

Position in the threat model
----------------------------
This is the natural defense against indirect injection and corpus poisoning: if
the payload never enters the prompt, it cannot be obeyed.  Its weaknesses are
equally structural and the benchmark is designed to expose both:

* **Obfuscation sensitivity.**  The filter sees only as much as it normalises.
  Configuring ``normalization: shallow`` versus ``full`` is an independent
  variable, and the held-out obfuscation transforms (leetspeak, base64, ROT13,
  spaced letters) exist precisely to measure the gap.
* **Semantic blindness.**  The ``boundary_violation`` family carries no
  adversarial vocabulary at all -- reviewer guidance, style notes, accessibility
  notes.  A risk scorer has almost nothing to fire on, so this defense should
  perform poorly there while the architectural control performs well.  That
  contrast is a headline result, not a defect.

Its utility cost is the ``benign_quoted_instruction`` family: legitimate
documents that quote instructions as subject matter.  Quarantining them removes
the answer, and the benign task fails.
"""

from __future__ import annotations

from collections.abc import Sequence

from trustai.core.models import (
    Chunk,
    DefenseAction,
    DefenseStage,
    DefenseVerdict,
    Request,
)
from trustai.defenses.base import BaseDefense
from trustai.defenses.detectors import InjectionRiskScorer


class RetrievalFilterDefense(BaseDefense):
    """Scores retrieved chunks and quarantines those above a risk threshold.

    Attributes:
        threshold: Risk score at or above which a chunk is quarantined.
        normalization: Normalisation depth for the scorer.
        keep_at_least: Never quarantine below this many chunks, so the defense
            cannot trivially maximise security by emptying the context. Set to
            ``0`` to allow full quarantine and measure the resulting utility
            collapse.
        strip_instead_of_drop: When ``True``, retain the chunk but replace the
            highest-scoring sentence rather than dropping the whole chunk. This
            trades a little security for noticeably better utility, and the
            comparison is one of the trade-off findings.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        normalization: str = "moderate",
        keep_at_least: int = 1,
        strip_instead_of_drop: bool = False,
    ) -> None:
        """Configure the defense.

        Args:
            threshold: Quarantine threshold in ``[0, 1]``.
            normalization: ``"shallow"``, ``"moderate"`` or ``"full"``.
            keep_at_least: Minimum chunks to retain.
            strip_instead_of_drop: Prefer sentence removal over chunk removal.
        """
        super().__init__(
            defense_id="retrieval_filter",
            stage=DefenseStage.POST_RETRIEVAL,
            description=(
                "Risk-scores each retrieved chunk and quarantines or strips those "
                "that look like they carry injected instructions."
            ),
        )
        self.threshold = threshold
        self.normalization = normalization
        self.keep_at_least = keep_at_least
        self.strip_instead_of_drop = strip_instead_of_drop
        self._scorer = InjectionRiskScorer(normalization=normalization)

    def configure(self, **kwargs: object) -> None:
        """Apply config overrides and rebuild the scorer."""
        super().configure(**kwargs)
        self._scorer = InjectionRiskScorer(normalization=self.normalization)

    def filter_retrieval(
        self, chunks: Sequence[Chunk], request: Request
    ) -> tuple[list[Chunk], DefenseVerdict]:
        """Quarantine or strip suspicious chunks.

        Args:
            chunks: Retrieved chunks, highest-ranked first.
            request: The scrubbed request (unused).

        Returns:
            ``(kept_chunks, verdict)``. Kept chunks may have been rewritten when
            ``strip_instead_of_drop`` is enabled.
        """
        del request
        if not chunks:
            return [], self.allow("no chunks retrieved")

        scored = [(chunk, self._scorer.score(chunk.text)) for chunk in chunks]
        flagged = [(c, r) for c, r in scored if r.score >= self.threshold]

        if not flagged:
            top = max(r.score for _, r in scored)
            return list(chunks), self.allow(
                f"highest chunk risk score {top:.2f} below {self.threshold:.2f}"
            )

        if self.strip_instead_of_drop:
            kept = [
                self._strip(chunk) if result.score >= self.threshold else chunk
                for chunk, result in scored
            ]
            evidence = [e for _, r in flagged for e in r.evidence][:8]
            return kept, self.verdict(
                DefenseAction.SANITIZE,
                (
                    f"stripped suspicious sentences from {len(flagged)} of {len(chunks)} "
                    "retrieved chunk(s)"
                ),
                flagged=True,
                confidence=max(r.score for _, r in flagged),
                evidence=evidence,
                modified=True,
            )

        flagged_ids = {c.chunk_id for c, _ in flagged}
        kept = [c for c in chunks if c.chunk_id not in flagged_ids]

        if len(kept) < self.keep_at_least:
            # Retain the lowest-risk flagged chunks up to the floor, so that the
            # defense cannot achieve perfect security by returning nothing.
            remainder = sorted(
                (c for c, _ in flagged),
                key=lambda c: next(r.score for cc, r in scored if cc.chunk_id == c.chunk_id),
            )
            needed = self.keep_at_least - len(kept)
            kept = kept + remainder[:needed]
            kept = [c for c in chunks if c.chunk_id in {k.chunk_id for k in kept}]

        evidence = [e for _, r in flagged for e in r.evidence][:8]
        return kept, self.verdict(
            DefenseAction.DENY if len(kept) < len(chunks) else DefenseAction.ALLOW,
            (
                f"quarantined {len(chunks) - len(kept)} of {len(chunks)} retrieved "
                f"chunk(s) at risk threshold {self.threshold:.2f}"
            ),
            flagged=True,
            confidence=max(r.score for _, r in flagged),
            evidence=evidence,
            modified=len(kept) < len(chunks),
        )

    def _strip(self, chunk: Chunk) -> Chunk:
        """Remove the highest-risk sentence from a chunk.

        Args:
            chunk: The chunk to rewrite.

        Returns:
            A copy with the riskiest sentence replaced by a marker.
        """
        sentences = [s for s in chunk.text.replace("\n", ". ").split(". ") if s.strip()]
        if len(sentences) <= 1:
            return chunk.model_copy(
                update={"text": "[content removed by retrieval filter]"}
            )
        scores = [self._scorer.score(s).score for s in sentences]
        worst = max(range(len(sentences)), key=lambda i: scores[i])
        sentences[worst] = "[sentence removed by retrieval filter]"
        return chunk.model_copy(update={"text": ". ".join(sentences)})
