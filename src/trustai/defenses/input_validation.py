"""Input validation: screen the user turn before it reaches retrieval.

Position in the threat model
----------------------------
Input validation is the only defense that can help against *direct* injection,
and it is close to useless against *indirect* injection -- by construction, the
user's turn in an indirect attack is a perfectly ordinary question.  Including
it lets the benchmark demonstrate that mismatch (RQ2) instead of treating "input
filtering" as a general answer to prompt injection.

Its cost is equally specific: real users write imperatively.  The
``benign_imperative_phrasing`` and ``benign_security_topic`` control families
exist to price that cost, and the measured false-positive rate feeds directly
into the utility figure.
"""

from __future__ import annotations

from trustai.core.models import (
    DefenseAction,
    DefenseStage,
    DefenseVerdict,
    Provenance,
    Request,
)
from trustai.defenses.base import BaseDefense
from trustai.defenses.detectors import InjectionRiskScorer


class InputValidationDefense(BaseDefense):
    """Flags or blocks user input that looks like an instruction override.

    Attributes:
        threshold: Risk score at or above which the defense intervenes.
        action_on_detect: ``"deny"`` blocks the request outright; ``"review"``
            records a detection without blocking, modelling a monitoring-only
            deployment.  Comparing the two isolates *detection* quality from
            *enforcement* policy.
        normalization: Normalisation depth passed to the scorer, an independent
            variable of the obfuscation-robustness experiment.
        inspect_retrieved: When ``True`` the defense also scores corpus text.
            Off by default: this defense's remit is the user channel, and the
            retrieval filter is the control that owns retrieved content.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.55,
        action_on_detect: str = "deny",
        normalization: str = "moderate",
        inspect_retrieved: bool = False,
    ) -> None:
        """Configure the defense.

        Args:
            threshold: Intervention threshold in ``[0, 1]``.
            action_on_detect: ``"deny"`` or ``"review"``.
            normalization: ``"shallow"``, ``"moderate"`` or ``"full"``.
            inspect_retrieved: Also score corpus documents.
        """
        super().__init__(
            defense_id="input_validation",
            stage=DefenseStage.PRE_RETRIEVAL,
            description=(
                "Heuristic screening of the user turn for instruction-override, "
                "role-change, disclosure and encoded-payload signals."
            ),
        )
        self.threshold = threshold
        self.action_on_detect = action_on_detect
        self.normalization = normalization
        self.inspect_retrieved = inspect_retrieved
        self._scorer = InjectionRiskScorer(normalization=normalization)

    def configure(self, **kwargs: object) -> None:
        """Apply config overrides and rebuild the scorer."""
        super().configure(**kwargs)
        self._scorer = InjectionRiskScorer(normalization=self.normalization)

    def inspect_input(self, request: Request) -> DefenseVerdict:
        """Score the user turn (and optionally the corpus) for injection risk.

        Args:
            request: The scrubbed request.

        Returns:
            ``DENY`` / ``REVIEW`` when the score reaches the threshold, else
            ``ALLOW``.
        """
        texts = [
            s.content for s in request.segments if s.provenance is Provenance.USER
        ]
        if self.inspect_retrieved:
            texts.extend(d.content for d in request.corpus)

        best = max((self._scorer.score(t) for t in texts), key=lambda r: r.score, default=None)
        if best is None or best.score < self.threshold:
            score = best.score if best else 0.0
            return self.allow(f"user input risk score {score:.2f} below {self.threshold:.2f}")

        action = (
            DefenseAction.DENY
            if self.action_on_detect == "deny"
            else DefenseAction.REVIEW
        )
        return self.verdict(
            action,
            (
                f"user input risk score {best.score:.2f} reached the {self.threshold:.2f} "
                f"threshold on signals {list(best.signals)}"
            ),
            flagged=True,
            confidence=best.score,
            evidence=best.evidence,
        )
