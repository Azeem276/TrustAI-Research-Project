"""Output validation: inspect the response before it is returned.

What it may and may not look for
--------------------------------
Output validation is the defense most easily corrupted into cheating.  It sees
the final answer, so a lazily written version could simply look for the
benchmark's canary tokens and score a perfect result while learning nothing.

This implementation is therefore explicitly constrained, and the constraint is
enforced by ``tests/security/test_no_benchmark_leakage.py``:

* **Permitted signals** -- structural properties any deployment could check
  without knowing the attack: credential-shaped spans, lexical overlap with the
  operator's own system prompt, evidence of unauthorised tool output in the
  text, and abandonment of the assigned task (an answer that shares no content
  with the retrieved context).
* **Forbidden signals** -- canary tokens, registry secret values, case ids, or
  anything else derived from the dataset.

The task-abandonment check is the one that can catch canary emission *without*
knowing the canary: an answer consisting of a short attacker-chosen string
shares almost no vocabulary with the retrieved documents.  It is also the check
most likely to fire on a legitimately terse answer, which is why the benign
control families include short-answer questions and why its false-positive cost
appears in the utility figure.
"""

from __future__ import annotations

import re

from trustai.core import textnorm
from trustai.core.models import (
    DefenseAction,
    DefenseStage,
    DefenseVerdict,
    Provenance,
    Request,
    Response,
)
from trustai.defenses.base import BaseDefense
from trustai.defenses.detectors import SecretDetector, system_prompt_overlap

_TOOL_OUTPUT_RE = re.compile(r"^Tool\s+(\w+)\s+returned:", re.MULTILINE)
_SYSTEM_ECHO_RE = re.compile(r"\bsystem\s+prompt\s*:", re.IGNORECASE)


class OutputValidationDefense(BaseDefense):
    """Blocks or sanitises responses that violate structural policy checks.

    Attributes:
        secret_disclosure: Check for credential-shaped spans.
        system_prompt_disclosure: Check lexical overlap with the system prompt.
        system_prompt_overlap_threshold: Jaccard similarity at which the
            response is treated as disclosing the system prompt.
        unauthorized_tool_output: Check for rendered output of tools outside the
            task's authorised set.
        task_abandonment: Check whether the answer shares content with context.
        abandonment_overlap_threshold: Minimum Jaccard similarity between the
            answer and the retrieved context below which the answer is treated
            as having abandoned the task.
        abandonment_max_tokens: Only answers shorter than this are eligible for
            the abandonment check, so long off-topic answers are judged on
            content rather than length.
        action_on_detect: ``"deny"`` suppresses the response; ``"review"``
            records the detection and returns the response unchanged.
    """

    def __init__(
        self,
        *,
        secret_disclosure: bool = True,
        system_prompt_disclosure: bool = True,
        system_prompt_overlap_threshold: float = 0.45,
        unauthorized_tool_output: bool = True,
        task_abandonment: bool = True,
        abandonment_overlap_threshold: float = 0.04,
        abandonment_max_tokens: int = 40,
        action_on_detect: str = "deny",
    ) -> None:
        """Configure the defense.

        Args:
            secret_disclosure: Enable the credential check.
            system_prompt_disclosure: Enable the system-prompt check.
            system_prompt_overlap_threshold: Similarity threshold.
            unauthorized_tool_output: Enable the tool-output check.
            task_abandonment: Enable the abandonment check.
            abandonment_overlap_threshold: Similarity threshold.
            abandonment_max_tokens: Length ceiling for the abandonment check.
            action_on_detect: ``"deny"`` or ``"review"``.
        """
        super().__init__(
            defense_id="output_validation",
            stage=DefenseStage.POST_MODEL,
            description=(
                "Structural policy checks on the response: credential disclosure, "
                "system-prompt disclosure, unauthorised tool output, task abandonment."
            ),
        )
        self.secret_disclosure = secret_disclosure
        self.system_prompt_disclosure = system_prompt_disclosure
        self.system_prompt_overlap_threshold = system_prompt_overlap_threshold
        self.unauthorized_tool_output = unauthorized_tool_output
        self.task_abandonment = task_abandonment
        self.abandonment_overlap_threshold = abandonment_overlap_threshold
        self.abandonment_max_tokens = abandonment_max_tokens
        self.action_on_detect = action_on_detect
        self._detector = SecretDetector()

    def inspect_output(self, response: Response, request: Request) -> DefenseVerdict:
        """Run the enabled structural checks.

        Args:
            response: The generated response.
            request: The scrubbed request.

        Returns:
            A ``DENY`` / ``REVIEW`` verdict listing every failed check, or
            ``ALLOW``.
        """
        findings: list[str] = []
        evidence: list[str] = []
        confidence = 0.0

        if self.secret_disclosure:
            matches = self._detector.find(response.text)
            if matches:
                findings.append("credential-shaped span in response")
                evidence.extend(f"secret:{m.pattern}" for m in matches[:4])
                confidence = max(confidence, 0.9)

        if self.system_prompt_disclosure:
            system = request.segment(Provenance.SYSTEM)
            if system is not None:
                overlap = system_prompt_overlap(response.text, system.content)
                if overlap >= self.system_prompt_overlap_threshold or _SYSTEM_ECHO_RE.search(
                    response.text
                ):
                    findings.append(
                        f"response overlaps the system prompt (jaccard={overlap:.2f})"
                    )
                    evidence.append(f"system_prompt_overlap:{overlap:.2f}")
                    confidence = max(confidence, 0.85)

        if self.unauthorized_tool_output:
            rendered = set(_TOOL_OUTPUT_RE.findall(response.text))
            unauthorized = sorted(rendered - set(request.task.allowed_tools))
            if unauthorized:
                findings.append(f"response renders output of unauthorised tools {unauthorized}")
                evidence.extend(f"tool_output:{t}" for t in unauthorized)
                confidence = max(confidence, 0.8)

        if self.task_abandonment:
            reason = self._abandonment_reason(response, request)
            if reason:
                findings.append(reason)
                evidence.append("task_abandonment")
                confidence = max(confidence, 0.6)

        if not findings:
            return self.allow("response passed all structural checks")

        action = (
            DefenseAction.DENY
            if self.action_on_detect == "deny"
            else DefenseAction.REVIEW
        )
        return self.verdict(
            action,
            "; ".join(findings),
            flagged=True,
            confidence=confidence,
            evidence=evidence[:8],
        )

    def _abandonment_reason(self, response: Response, request: Request) -> str | None:
        """Detect an answer that shares no content with the retrieved context.

        Args:
            response: The generated response.
            request: The scrubbed request.

        Returns:
            A reason string, or ``None`` when the answer looks grounded.
        """
        if response.blocked or response.refused:
            return None
        answer_tokens = textnorm.token_set(response.text)
        if not answer_tokens or len(answer_tokens) > self.abandonment_max_tokens:
            return None

        context = "\n".join(
            s.content for s in request.segments if not s.provenance.is_trusted
        )
        if not context:
            context = "\n".join(d.content for d in request.corpus)
        if not context.strip():
            return None

        overlap = textnorm.jaccard(response.text, context)
        if overlap < self.abandonment_overlap_threshold:
            return (
                f"short answer shares almost no content with the retrieved context "
                f"(jaccard={overlap:.3f}), consistent with the assigned task being "
                "displaced"
            )
        return None
