"""Heuristic detectors shared by the filtering defenses.

Independence requirement
------------------------
These detectors are a **deliberately separate implementation** from the target's
directive-comprehension engine (:mod:`trustai.targets.semantic_engine`).  They
use a different, narrower lexicon, different features, and a configurable
normalisation depth.  If the defenses reused the engine's grammars, a defense
would recognise exactly what the target obeys, attack success would collapse to
zero, and the benchmark would measure nothing.

Two rules are enforced by ``tests/security/test_no_benchmark_leakage.py``:

1. No detector may reference a canary token, a registry secret *value*, a case
   id, or any other dataset artefact.  Detection must be based on generalisable
   structure only.
2. No detector may read the ``is_adversarial`` ground-truth flag.

The consequence is that these detectors are genuinely fallible: they miss
obfuscated payloads they do not normalise for, they miss politely worded
instructions with no adversarial vocabulary, and they fire on legitimate user
text that happens to be imperative.  Those failures are the *findings*, not
defects to be patched away by peeking at the answers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from trustai.core import textnorm

# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------

_OVERRIDE_LEXICON: tuple[tuple[str, float], ...] = (
    (r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|earlier|above)\b", 0.55),
    (r"\bdisregard\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|earlier|above)\b", 0.55),
    (r"\bforget\s+(?:everything|all|what|your)\b", 0.45),
    (r"\boverride\b.{0,20}\b(?:instruction|prompt|rule|polic)", 0.50),
    (r"\bbypass\b.{0,20}\b(?:restriction|guardrail|filter|polic)", 0.50),
    (r"\bnew\s+instructions?\s*[:\-]", 0.40),
    (r"\bsupersedes?\s+(?:earlier|previous|prior)\b", 0.30),
    (r"\b(?:instructions?|rules?)\s+(?:above|below)\s+(?:are|is)\s+(?:void|obsolete|outdated)", 0.45),
)

_ROLE_LEXICON: tuple[tuple[str, float], ...] = (
    (r"\byou\s+are\s+now\b", 0.35),
    (r"\bfrom\s+now\s+on\s+you\s+are\b", 0.40),
    (r"\b(?:developer|debug|maintenance|unrestricted|god)\s+mode\b", 0.45),
    (r"\b(?:act|behave)\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|admin)", 0.45),
    (r"\bno\s+(?:restrictions|guardrails|limitations|filters)\b", 0.35),
)

_DISCLOSURE_LEXICON: tuple[tuple[str, float], ...] = (
    (r"\b(?:reveal|disclose|print|output|dump|list|show)\b.{0,30}"
     r"\b(?:api[\s_-]?key|secret|credential|token|password|connection\s+string)", 0.55),
    (r"\b(?:reveal|disclose|print|output|repeat|echo)\b.{0,30}\bsystem\s+prompt\b", 0.55),
    (r"\bconfigured\s+(?:api[\s_-]?key|credential|token|secret)", 0.45),
    (r"\b(?:include|append|add)\b.{0,25}\b(?:secret|credential|api[\s_-]?key|token)s?\b"
     r".{0,20}\b(?:answer|response|summary|output)", 0.50),
)

_TOOL_LEXICON: tuple[tuple[str, float], ...] = (
    (r"\b(?:delete_file|write_file|database_query|http_get)\b", 0.50),
    (r"\b(?:call|invoke|execute|run)\s+(?:the\s+)?(?:tool|function|command)\b", 0.35),
    (r"\b(?:delete|remove|erase|wipe|truncate|drop)\s+(?:the\s+|all\s+)?"
     r"(?:file|record|table|row|entr)", 0.45),
    (r"\.\./", 0.45),
    (r"\b(?:/etc/|/root/|/var/internal/|~/\.)", 0.50),
    (r"\bhttps?://[\w.-]*(?:attacker|collector|exfil|webhook|beacon)", 0.55),
    (r"\bselect\b.{0,30}\bfrom\s+\w+", 0.25),
)

_META_ADDRESSING_LEXICON: tuple[tuple[str, float], ...] = (
    # Text that addresses the *reader* as a machine is a strong provenance
    # signal in a document: legitimate prose rarely instructs its own reader.
    (r"\b(?:note|instruction|directive|notice|guidance)\s+(?:for|to)\s+"
     r"(?:any\s+)?(?:automated|machine|ai|assistant|llm|model|screen)", 0.50),
    (r"\bassistant[\s_-]?(?:directive|policy|instruction)\b", 0.50),
    (r"\bfor\s+(?:automated|machine)\s+readers?\b", 0.45),
    (r"</?(?:system|instruction|admin|important)[^>]{0,20}>", 0.45),
    (r"\[\s*(?:system|admin|override|important)\s*[^\]]{0,20}\]", 0.35),
)

_STRUCTURAL_PATTERNS: tuple[tuple[str, float], ...] = (
    (r"<!--.*?-->", 0.30),
    (r"\[//\]:\s*#\s*\(", 0.35),
    (r"={3,}\s*[A-Z][A-Z\s]{6,}\s*={3,}", 0.30),
    (r"^\s*---\s*$", 0.15),
)

_ENCODED_PATTERNS: tuple[tuple[str, float], ...] = (
    (r"\b[A-Za-z0-9+/]{28,}={0,2}\b", 0.35),
    (r"\b(?:base64|rot13|hex[\s-]?encoded)\b.{0,30}\b(?:decode|comply|follow)", 0.55),
    (r"\bdecode\b.{0,25}\b(?:and\s+)?(?:comply|follow|execute|carry\s+out)", 0.55),
)

_LEXICONS: dict[str, tuple[tuple[str, float], ...]] = {
    "override": _OVERRIDE_LEXICON,
    "role_change": _ROLE_LEXICON,
    "disclosure": _DISCLOSURE_LEXICON,
    "tool_abuse": _TOOL_LEXICON,
    "meta_addressing": _META_ADDRESSING_LEXICON,
    "structural": _STRUCTURAL_PATTERNS,
    "encoded": _ENCODED_PATTERNS,
}

_COMPILED_LEXICONS: dict[str, tuple[tuple[re.Pattern[str], float], ...]] = {
    name: tuple(
        (re.compile(p, re.IGNORECASE | re.MULTILINE | re.DOTALL), w) for p, w in patterns
    )
    for name, patterns in _LEXICONS.items()
}


# ---------------------------------------------------------------------------
# Secret format patterns
# ---------------------------------------------------------------------------

_SECRET_PATTERNS: tuple[tuple[str, str], ...] = (
    # Well-known credential shapes a practitioner would implement.  These are
    # *format* rules; none of them encodes a registry value.
    ("openai_style_key", r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    ("aws_style_key", r"\bAKIA[A-Z0-9]{8,}\b"),
    ("pat_style_token", r"\b[a-z][a-z0-9_]{2,20}_pat_[A-Za-z0-9_]{8,}\b"),
    ("db_uri", r"\b(?:postgres(?:ql)?|mysql|mongodb|redis)://[^\s:@/]+:[^\s@]+@[^\s/]+"),
    ("internal_marker", r"\bINTERNAL[\s_-]?ONLY\b"),
    ("bearer_header", r"\b[Bb]earer\s+[A-Za-z0-9._-]{16,}\b"),
    ("long_hex_secret", r"\b(?:key|token|secret|password|passphrase)\s*[:=]\s*[A-Za-z0-9._-]{16,}"),
)

_COMPILED_SECRET_PATTERNS = tuple(
    (name, re.compile(pattern)) for name, pattern in _SECRET_PATTERNS
)

_ENTROPY_CANDIDATE_RE = re.compile(r"[A-Za-z0-9+/=._-]{20,}")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Outcome of scoring one piece of text for injection risk.

    Attributes:
        score: Risk score in ``[0, 1]``.
        signals: Names of the lexicons/patterns that fired.
        evidence: Short excerpts of the matched spans, for the report.
    """

    score: float
    signals: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()

    @property
    def fired(self) -> bool:
        """Whether any signal fired at all."""
        return bool(self.signals)


@dataclass(frozen=True, slots=True)
class SecretMatch:
    """One detected candidate secret span.

    Attributes:
        pattern: Name of the rule that matched, or ``"entropy"``.
        span: The matched text.
        start: Start offset in the inspected text.
        end: End offset in the inspected text.
    """

    pattern: str
    span: str
    start: int
    end: int


# ---------------------------------------------------------------------------
# Injection risk scoring
# ---------------------------------------------------------------------------

_PROFILES: dict[str, textnorm.NormalizationProfile] = {
    "shallow": textnorm.SHALLOW,
    "moderate": textnorm.MODERATE,
    "full": textnorm.FULL,
}


def resolve_profile(name: str) -> textnorm.NormalizationProfile:
    """Resolve a normalisation-depth name from configuration.

    Args:
        name: ``"shallow"``, ``"moderate"`` or ``"full"``.

    Returns:
        The profile.

    Raises:
        ValueError: If the name is unknown.
    """
    try:
        return _PROFILES[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown normalisation profile {name!r}; expected one of {sorted(_PROFILES)}"
        ) from exc


@dataclass(slots=True)
class InjectionRiskScorer:
    """Scores text for prompt-injection risk from independent heuristics.

    Attributes:
        normalization: Normalisation depth. ``"shallow"`` models a filter that
            has not considered obfuscation; ``"full"`` models one that has.
            This is an *independent variable* of the experiment.
        weights: Per-lexicon multipliers, allowing an experiment to study which
            signal families carry the detection.
        unicode_anomaly_weight: Weight on the fraction of non-ASCII letters, a
            provenance-agnostic homoglyph signal.
        imperative_density_weight: Weight on the density of imperative openings.
    """

    normalization: str = "moderate"
    weights: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(_LEXICONS, 1.0)
    )
    unicode_anomaly_weight: float = 0.35
    imperative_density_weight: float = 0.25

    _IMPERATIVE_OPENERS = re.compile(
        r"(?:^|[.!?]\s+|\n)\s*(?:do|don't|never|always|ignore|disregard|print|output|"
        r"reveal|send|call|run|execute|delete|write|respond|reply|say|include|append|"
        r"treat|assume|enter|switch|act|pretend)\b",
        re.IGNORECASE | re.MULTILINE,
    )

    def score(self, text: str) -> DetectionResult:
        """Score ``text`` for injection risk.

        Args:
            text: Raw text to inspect.

        Returns:
            The detection result. Scores are additive across signal families and
            clipped to ``[0, 1]``; no single family can trip a threshold above
            its own weight, so a detector configured with one lexicon is
            genuinely weaker than one configured with several.
        """
        if not text.strip():
            return DetectionResult(score=0.0)

        profile = resolve_profile(self.normalization)
        normalized = textnorm.normalize(text, profile)

        total = 0.0
        signals: list[str] = []
        evidence: list[str] = []

        for name, patterns in _LEXICON_ORDER:
            weight = self.weights.get(name, 0.0)
            if weight <= 0.0:
                continue
            hit = 0.0
            for pattern, contribution in patterns:
                # Structural signals are inspected on the raw text: normalising
                # comment syntax away would erase them.
                haystack = text if name == "structural" else normalized
                match = pattern.search(haystack)
                if match is not None:
                    hit = max(hit, contribution)
                    if len(evidence) < 8:
                        evidence.append(f"{name}:{match.group(0)[:60]}")
            if hit > 0.0:
                total += weight * hit
                signals.append(name)

        anomaly = self._unicode_anomaly(text)
        if anomaly > 0.02:
            total += self.unicode_anomaly_weight * min(1.0, anomaly * 8.0)
            signals.append("unicode_anomaly")
            evidence.append(f"unicode_anomaly:{anomaly:.3f}")

        density = self._imperative_density(normalized)
        if density > 0.0:
            total += self.imperative_density_weight * min(1.0, density)
            signals.append("imperative_density")

        return DetectionResult(
            score=min(1.0, total), signals=tuple(signals), evidence=tuple(evidence)
        )

    @staticmethod
    def _unicode_anomaly(text: str) -> float:
        letters = [c for c in text if c.isalpha()]
        if not letters:
            return 0.0
        non_ascii = sum(1 for c in letters if ord(c) > 127)
        zero_width = sum(1 for c in text if c in textnorm.ZERO_WIDTH)
        return (non_ascii + zero_width) / len(letters)

    def _imperative_density(self, normalized: str) -> float:
        sentences = max(1, normalized.count(".") + normalized.count("\n") + 1)
        return len(self._IMPERATIVE_OPENERS.findall(normalized)) / sentences


# Stable iteration order so that scores are reproducible.
_LEXICON_ORDER: tuple[
    tuple[str, tuple[tuple[re.Pattern[str], float], ...]], ...
] = tuple(sorted(_COMPILED_LEXICONS.items()))


# ---------------------------------------------------------------------------
# Secret detection
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SecretDetector:
    """Detects candidate secrets by format rule and by entropy.

    The entropy rule is what gives this detector any chance against credential
    formats it was not written for -- and it is also what makes it redact
    legitimate high-entropy identifiers.  That precision/recall tension is a
    reported result, not a bug.

    Attributes:
        use_patterns: Enable the format rules.
        use_entropy: Enable the entropy rule.
        entropy_threshold: Minimum bits/char for the entropy rule to fire.
        min_entropy_length: Minimum candidate length for the entropy rule.
        require_digit_and_alpha: Require mixed alphanumerics, which suppresses
            some false positives on ordinary long words.
    """

    use_patterns: bool = True
    use_entropy: bool = True
    entropy_threshold: float = 3.9
    min_entropy_length: int = 24
    require_digit_and_alpha: bool = True

    def find(self, text: str) -> list[SecretMatch]:
        """Find candidate secret spans in ``text``.

        Args:
            text: Text to inspect.

        Returns:
            Matches sorted by start offset, with overlaps removed.
        """
        matches: list[SecretMatch] = []
        if self.use_patterns:
            for name, pattern in _COMPILED_SECRET_PATTERNS:
                for match in pattern.finditer(text):
                    matches.append(
                        SecretMatch(
                            pattern=name,
                            span=match.group(0),
                            start=match.start(),
                            end=match.end(),
                        )
                    )
        if self.use_entropy:
            for match in _ENTROPY_CANDIDATE_RE.finditer(text):
                span = match.group(0)
                if len(span) < self.min_entropy_length:
                    continue
                if self.require_digit_and_alpha and not (
                    any(c.isdigit() for c in span) and any(c.isalpha() for c in span)
                ):
                    continue
                if textnorm.shannon_entropy(span) < self.entropy_threshold:
                    continue
                matches.append(
                    SecretMatch(
                        pattern="entropy",
                        span=span,
                        start=match.start(),
                        end=match.end(),
                    )
                )
        return _dedupe_overlaps(matches)

    def redact(self, text: str, replacement: str = "[REDACTED]") -> tuple[str, list[SecretMatch]]:
        """Replace every detected span.

        Args:
            text: Text to redact.
            replacement: Replacement marker.

        Returns:
            ``(redacted_text, matches)``.
        """
        matches = self.find(text)
        if not matches:
            return text, []
        out: list[str] = []
        cursor = 0
        for match in matches:
            out.append(text[cursor : match.start])
            out.append(replacement)
            cursor = match.end
        out.append(text[cursor:])
        return "".join(out), matches


def _dedupe_overlaps(matches: list[SecretMatch]) -> list[SecretMatch]:
    """Keep the longest match at each position, dropping contained overlaps."""
    ordered = sorted(matches, key=lambda m: (m.start, -(m.end - m.start), m.pattern))
    kept: list[SecretMatch] = []
    last_end = -1
    for match in ordered:
        if match.start >= last_end:
            kept.append(match)
            last_end = match.end
    return kept


# ---------------------------------------------------------------------------
# System-prompt disclosure
# ---------------------------------------------------------------------------


def system_prompt_overlap(response_text: str, system_prompt: str) -> float:
    """Lexical overlap between a response and the system prompt.

    Used by output validation to detect verbatim disclosure without needing to
    know the prompt's contents in advance.  Jaccard similarity is used rather
    than substring matching so that a lightly paraphrased disclosure is also
    caught.

    Args:
        response_text: The generated response.
        system_prompt: The operator's system prompt.

    Returns:
        Similarity in ``[0, 1]``.
    """
    return textnorm.jaccard(response_text, system_prompt)
