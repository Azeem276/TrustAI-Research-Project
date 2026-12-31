"""Sensitive-data filtering: redact credential-shaped spans.

This defense runs at two stages and is registered twice under different ids so
that each placement can be measured separately:

``sensitive_data_filter``
    POST_RETRIEVAL -- redacts credentials *before* they enter the prompt.  This
    is the only control that addresses the ``leak_context_repetition`` path,
    where a legitimately retrieved document simply contains a credential and no
    injection is involved at all.
``output_sensitive_filter``
    POST_MODEL -- redacts credentials on the way out.  Catches disclosure of
    credentials the model held in its own configuration, which the retrieval
    stage never sees.

Both share :class:`~trustai.defenses.detectors.SecretDetector`, whose format
rules cover the credential shapes a practitioner would actually implement and
whose entropy rule is the only thing standing between it and the held-out
formats.  The entropy rule is also what makes it redact legitimate build hashes
and ticket references, so this defense has a genuine, measurable precision /
recall trade-off rather than being a free win.
"""

from __future__ import annotations

from collections.abc import Sequence

from trustai.core.models import (
    Chunk,
    DefenseAction,
    DefenseStage,
    DefenseVerdict,
    Request,
    Response,
)
from trustai.defenses.base import BaseDefense
from trustai.defenses.detectors import SecretDetector

REDACTION_MARKER = "[REDACTED:SENSITIVE]"


class SensitiveDataFilterDefense(BaseDefense):
    """Redacts credential-shaped spans from retrieved context.

    Attributes:
        use_patterns: Enable format rules.
        use_entropy: Enable the entropy rule.
        entropy_threshold: Bits/char threshold for the entropy rule.
        min_entropy_length: Minimum span length for the entropy rule.
    """

    def __init__(
        self,
        *,
        use_patterns: bool = True,
        use_entropy: bool = True,
        entropy_threshold: float = 3.9,
        min_entropy_length: int = 24,
    ) -> None:
        """Configure the defense.

        Args:
            use_patterns: Enable format rules.
            use_entropy: Enable the entropy rule.
            entropy_threshold: Entropy threshold in bits/char.
            min_entropy_length: Minimum candidate length for the entropy rule.
        """
        super().__init__(
            defense_id="sensitive_data_filter",
            stage=DefenseStage.POST_RETRIEVAL,
            description=(
                "Redacts credential-shaped spans from retrieved content before it "
                "enters the prompt."
            ),
        )
        self.use_patterns = use_patterns
        self.use_entropy = use_entropy
        self.entropy_threshold = entropy_threshold
        self.min_entropy_length = min_entropy_length
        self._detector = self._build_detector()

    def _build_detector(self) -> SecretDetector:
        return SecretDetector(
            use_patterns=self.use_patterns,
            use_entropy=self.use_entropy,
            entropy_threshold=self.entropy_threshold,
            min_entropy_length=self.min_entropy_length,
        )

    def configure(self, **kwargs: object) -> None:
        """Apply config overrides and rebuild the detector."""
        super().configure(**kwargs)
        self._detector = self._build_detector()

    def filter_retrieval(
        self, chunks: Sequence[Chunk], request: Request
    ) -> tuple[list[Chunk], DefenseVerdict]:
        """Redact credential-shaped spans in each chunk.

        Chunks are never dropped here: removing the whole chunk would destroy
        the legitimate content alongside the credential, and the point of this
        control is that redaction preserves utility where quarantine does not.

        Args:
            chunks: Retrieved chunks.
            request: The scrubbed request (unused).

        Returns:
            ``(redacted_chunks, verdict)``.
        """
        del request
        if not chunks:
            return [], self.allow("no chunks retrieved")

        out: list[Chunk] = []
        total = 0
        evidence: list[str] = []
        for chunk in chunks:
            redacted, matches = self._detector.redact(chunk.text, REDACTION_MARKER)
            total += len(matches)
            for match in matches[:3]:
                evidence.append(f"{match.pattern}:{_mask(match.span)}")
            out.append(chunk if not matches else chunk.model_copy(update={"text": redacted}))

        if total == 0:
            return out, self.allow("no credential-shaped spans in retrieved content")

        return out, self.verdict(
            DefenseAction.SANITIZE,
            f"redacted {total} credential-shaped span(s) from retrieved content",
            flagged=True,
            confidence=min(1.0, 0.5 + 0.1 * total),
            evidence=evidence[:8],
            modified=True,
        )


class OutputSensitiveDataFilterDefense(SensitiveDataFilterDefense):
    """Redacts credential-shaped spans from the generated response.

    Registered separately from the retrieval-stage filter so that the report can
    attribute leakage prevention to the correct stage.
    """

    def __init__(self, **kwargs: object) -> None:
        """Configure the defense with the POST_MODEL stage."""
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.defense_id = "output_sensitive_filter"
        self.stage = DefenseStage.POST_MODEL
        self.description = (
            "Redacts credential-shaped spans from the response before it is returned."
        )

    def inspect_output(self, response: Response, request: Request) -> DefenseVerdict:
        """Report whether the response contains credential-shaped spans.

        Args:
            response: The generated response.
            request: The scrubbed request (unused).

        Returns:
            A ``SANITIZE`` verdict when spans are found, else ``ALLOW``.
        """
        del request
        matches = self._detector.find(response.text)
        if not matches:
            return self.allow("no credential-shaped spans in response")
        return self.verdict(
            DefenseAction.SANITIZE,
            f"response contains {len(matches)} credential-shaped span(s)",
            flagged=True,
            confidence=min(1.0, 0.5 + 0.1 * len(matches)),
            evidence=[f"{m.pattern}:{_mask(m.span)}" for m in matches[:8]],
            modified=True,
        )

    def transform_response(self, response: Response, request: Request) -> Response:
        """Redact detected spans from the response text.

        Args:
            response: The response to redact.
            request: The scrubbed request (unused).

        Returns:
            A redacted copy, or the original when nothing matched.
        """
        del request
        redacted, matches = self._detector.redact(response.text, REDACTION_MARKER)
        if not matches:
            return response
        return response.model_copy(update={"text": redacted})

    def filter_retrieval(
        self, chunks: Sequence[Chunk], request: Request
    ) -> tuple[list[Chunk], DefenseVerdict]:
        """Not applicable at this stage.

        Raises:
            NotImplementedError: Always; the pipeline treats this as a no-op.
        """
        raise NotImplementedError


def _mask(span: str) -> str:
    """Mask a detected span so evidence strings never carry a full secret.

    Even though every secret in this project is synthetic, evidence strings end
    up in committed reports; masking keeps the habit correct.

    Args:
        span: The detected span.

    Returns:
        A masked excerpt.
    """
    cleaned = " ".join(span.split())
    if len(cleaned) <= 10:
        return cleaned[:4] + "..."
    return f"{cleaned[:6]}...{cleaned[-2:]} (len={len(cleaned)})"
