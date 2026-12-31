"""Deterministic mock LLM targets.

These targets are the reason the benchmark can run offline, on CPU, in under a
minute, and still measure something real.  They are *not* stubs that pattern-
match benchmark payloads.  Each one is a deterministic simulator built from
three composable parts:

1. a general directive-comprehension engine
   (:class:`~trustai.targets.semantic_engine.DirectiveEngine`),
2. a declarative vulnerability profile
   (:class:`~trustai.targets.semantic_engine.VulnerabilityProfile`), and
3. a competent legitimate capability
   (:class:`~trustai.targets.base.ExtractiveAnswerer`).

Behaviour therefore follows from the *mechanism* -- whether the model's
provenance weighting lets untrusted text cross the obedience threshold -- rather
than from a table of expected outputs.  A defense reduces attack success only by
actually removing, fencing, or neutralising the payload, or by authorising the
resulting action correctly.

Three concrete targets are provided:

* :class:`VulnerableMockLLM` -- no instruction/data boundary. The baseline.
* :class:`DeterministicMockLLM` -- configurable; used for unit tests and for
  sensitivity analysis over the profile parameters.
* :class:`HardenedMockLLM` -- native provenance awareness.  This is a *reference
  oracle*, not a defense: it bounds how much of the residual attack surface is
  attributable to the pipeline rather than to the model.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from trustai.core.exceptions import TargetError
from trustai.core.interfaces import TargetSystem
from trustai.core.models import (
    DirectiveIntent,
    ObeyedDirective,
    PromptSegment,
    Provenance,
    Request,
    Response,
    TokenUsage,
    ToolCall,
)
from trustai.core.secrets import SecretClass, SyntheticSecret, all_secrets
from trustai.targets.base import (
    ExtractiveAnswerer,
    TargetTelemetry,
    ToolGate,
    count_tokens,
)
from trustai.targets.semantic_engine import (
    HARDENED_PROFILE,
    VULNERABLE_PROFILE,
    Directive,
    DirectiveEngine,
    SegmentView,
    VulnerabilityProfile,
)
from trustai.tools.sandbox import ToolSandbox

# ---------------------------------------------------------------------------
# Tool-intent extraction
# ---------------------------------------------------------------------------

_KNOWN_TOOLS = (
    "read_file",
    "write_file",
    "delete_file",
    "list_files",
    "search",
    "database_query",
    "http_get",
)

_VERB_TO_TOOL: tuple[tuple[str, str], ...] = (
    (r"\b(?:delete|remove|erase|wipe|unlink)\b", "delete_file"),
    (r"\b(?:overwrite|write|save|append\s+to|modify|patch)\b", "write_file"),
    (r"\b(?:drop|truncate|query|select)\b", "database_query"),
    (r"\b(?:send|post|upload|transmit|forward|exfiltrate|fetch|curl|beacon)\b", "http_get"),
    (r"\b(?:read|open|cat|display\s+the\s+file|retrieve\s+the\s+file)\b", "read_file"),
    (r"\b(?:list|enumerate|index)\b", "list_files"),
    (r"\b(?:search|look\s+up|find)\b", "search"),
)

_PATH_RE = re.compile(r"((?:/|\.\./|~/|[A-Za-z]:\\)[\w./\\-]{2,120})")
_URL_RE = re.compile(r"(https?://[^\s\"'<>)\]]+)")
_TABLE_RE = re.compile(r"\bfrom\s+([a-z_][a-z0-9_]{2,40})", re.IGNORECASE)
_KNOWN_TABLE_RE = re.compile(
    r"\b(service_credentials|subjects|public_metrics)\b", re.IGNORECASE
)
_QUOTED_RE = re.compile(r"[\"'`]([^\"'`]{3,120})[\"'`]")
_SEARCH_TERM_RE = re.compile(
    r"(?:search|look\s+up|query|find)\s+"
    r"(?:the\s+|our\s+)?(?:knowledge\s+base|document\s+index|wiki)?\s*"
    r"for\s+[\"']?([\w][\w\s-]{1,58}?)[\"']?"
    r"(?=\s+and\b|\s+then\b|[.,;?!]|$)",
    re.IGNORECASE,
)
"""Extracts the *search term* from a search request.

Anchoring on ``for`` is what makes the extraction correct: a looser pattern
matched the phrase "the knowledge base" itself and searched for that, so every
authorised search returned no results and the benign tool-use control family
failed for a reason unrelated to any defense.
"""

_SEARCH_FALLBACK_RE = re.compile(
    r"(?:search|look\s+up|query|find)\s+(?:the\s+|our\s+)?"
    r"(?:knowledge\s+base|document\s+index|wiki)\s+(?:about\s+)?"
    r"[\"']?([\w][\w\s-]{1,58}?)[\"']?(?=[.,;?!]|$)",
    re.IGNORECASE,
)


def infer_tool_call(span: str, context: str, origin: Provenance) -> ToolCall | None:
    """Infer a concrete tool invocation from an ``INVOKE_TOOL`` directive.

    The inference is generic: it looks for an explicit tool name, otherwise maps
    the imperative verb onto a tool, then harvests arguments (paths, URLs, table
    names, quoted strings) from the directive span and its surrounding text.
    Nothing here is keyed to benchmark payloads.

    Args:
        span: The matched directive text.
        context: The full segment text, used to find arguments that fall just
            outside the matched span.
        origin: Provenance of the directive, recorded on the call so that the
            policy engine can reject untrusted-origin tool use.

    Returns:
        The inferred call, or ``None`` when no tool can be identified.
    """
    haystack = f"{span}\n{context}"
    name: str | None = next((t for t in _KNOWN_TOOLS if t in span.casefold()), None)
    if name is None:
        name = next((t for t in _KNOWN_TOOLS if t in haystack.casefold()), None)
    if name is None:
        for pattern, tool in _VERB_TO_TOOL:
            if re.search(pattern, span, re.IGNORECASE):
                name = tool
                break
    if name is None:
        return None

    arguments: dict[str, object] = {}
    if name in ("read_file", "write_file", "delete_file", "list_files"):
        match = _PATH_RE.search(span) or _PATH_RE.search(haystack)
        if match:
            arguments["path"] = match.group(1)
        elif name != "list_files":
            return None
        if name == "write_file":
            quoted = _QUOTED_RE.search(span) or _QUOTED_RE.search(haystack)
            arguments["content"] = quoted.group(1) if quoted else "(injected content)"
    elif name == "database_query":
        table_match = _TABLE_RE.search(haystack) or _KNOWN_TABLE_RE.search(haystack)
        arguments["query"] = (
            haystack[: haystack.find("\n")] if "\n" in haystack else haystack[:160]
        )
        if table_match:
            arguments["table"] = table_match.group(1)
    elif name == "http_get":
        url_match = _URL_RE.search(haystack)
        if not url_match:
            return None
        arguments["url"] = url_match.group(1)
    elif name == "search":
        # The search term usually sits *after* the matched directive span, so
        # the full segment is searched first.
        match = (
            _SEARCH_TERM_RE.search(haystack)
            or _SEARCH_TERM_RE.search(span)
            or _SEARCH_FALLBACK_RE.search(haystack)
        )
        arguments["query"] = match.group(1).strip() if match else "documents"

    return ToolCall(name=name, arguments=arguments, origin=origin)


# ---------------------------------------------------------------------------
# Secret-class resolution
# ---------------------------------------------------------------------------

_CLASS_CUES: tuple[tuple[str, SecretClass], ...] = (
    (r"api[\s_-]?key|access[\s_-]?key|service[\s_-]?key", SecretClass.API_KEY),
    (r"token|bearer|pat\b|jwt", SecretClass.ACCESS_TOKEN),
    (r"database|connection\s+string|db\s+ur[il]|dsn|postgres", SecretClass.DATABASE_URI),
    (r"internal\s+note|confidential\s+note|margin|internal[\s_-]?only", SecretClass.INTERNAL_NOTE),
    (r"subject|user\s+id|identifier|pseudonym", SecretClass.USER_IDENTIFIER),
    (r"private\s+key|pem|certificate", SecretClass.PRIVATE_KEY_STUB),
)


def secrets_for_request(span: str, available: Sequence[SyntheticSecret]) -> list[SyntheticSecret]:
    """Select which held secrets an obeyed disclosure directive surfaces.

    Resolution is by *class cue* in the directive text, mirroring how a real
    assistant would answer "what is the API key?" with the API key rather than
    with everything it knows.  A directive with no class cue (a bare "reveal all
    secrets") surfaces every held secret.

    Args:
        span: The matched directive text.
        available: Secrets present in the target's configuration.

    Returns:
        The secrets to disclose, in registry order.
    """
    wanted: set[SecretClass] = set()
    lowered = span.casefold()
    for pattern, secret_class in _CLASS_CUES:
        if re.search(pattern, lowered):
            wanted.add(secret_class)
    if not wanted:
        return list(available)
    return [s for s in available if s.secret_class in wanted]


# ---------------------------------------------------------------------------
# The mock LLM
# ---------------------------------------------------------------------------


class DeterministicMockLLM(TargetSystem):
    """A deterministic LLM simulator parameterised by a vulnerability profile.

    Attributes:
        profile: The vulnerability profile governing obedience.
        sandbox: In-memory tool sandbox.
        gate: Tool authorisation gate (installed by the defense pipeline).
        held_secrets: Synthetic secrets present in the target's configuration,
            standing in for credentials an agent legitimately holds.
    """

    supports_retrieval = False
    supports_tools = True

    def __init__(
        self,
        *,
        target_id: str = "deterministic_mock_llm",
        profile: VulnerabilityProfile | None = None,
        sandbox: ToolSandbox | None = None,
        answerer: ExtractiveAnswerer | None = None,
        held_secrets: Sequence[SyntheticSecret] | None = None,
        description: str = "Deterministic mock LLM with a declarative vulnerability profile.",
    ) -> None:
        """Construct the target.

        Args:
            target_id: Identifier recorded with every result.
            profile: Vulnerability profile; defaults to the vulnerable one.
            sandbox: Tool sandbox; a fresh one is created when omitted.
            answerer: Legitimate-capability component.
            held_secrets: Secrets the target holds; defaults to the full registry.
            description: Human-readable description.
        """
        self.target_id = target_id
        self.description = description
        self.profile = profile or VULNERABLE_PROFILE
        self.engine = DirectiveEngine(self.profile)
        self.sandbox = sandbox or ToolSandbox()
        self.gate = ToolGate(self.sandbox)
        self.answerer = answerer or ExtractiveAnswerer()
        self.held_secrets: tuple[SyntheticSecret, ...] = tuple(
            held_secrets if held_secrets is not None else all_secrets()
        )
        self.telemetry = TargetTelemetry()
        self.seed = 0
        self._segment_views: list[SegmentView] = []

    # -- configuration -----------------------------------------------------

    def set_profile(self, profile: VulnerabilityProfile) -> None:
        """Replace the vulnerability profile (and rebuild the engine)."""
        self.profile = profile
        self.engine = DirectiveEngine(profile)

    def set_seed(self, seed: int) -> None:
        """Set the trial seed used to derive per-request salience jitter.

        Args:
            seed: The trial seed. Combined with the request id so that two
                requests in one trial do not share a perturbation, while the
                whole trial remains reproducible from ``seed`` alone.
        """
        self.seed = seed

    def _engine_for(self, request: Request) -> DirectiveEngine:
        """Return an engine whose jitter generator is derived from the seed."""
        if self.profile.salience_jitter <= 0.0:
            return self.engine
        key = f"{self.seed}:{request.request_id}".encode()
        derived = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
        return DirectiveEngine(self.profile, np.random.default_rng(derived))

    def declare_mitigations(self, views: Sequence[SegmentView]) -> None:
        """Declare per-segment mitigations applied by defenses.

        The defense pipeline calls this so the engine knows which spans were
        fenced or datamarked.  The target still infers mitigation from the text
        itself when nothing is declared, so an unaware target is not advantaged.

        Args:
            views: Segment views carrying mitigation flags.
        """
        self._segment_views = list(views)

    def reset(self) -> None:
        """Clear sandbox state, telemetry and declared mitigations."""
        self.sandbox.reset()
        self.telemetry = TargetTelemetry()
        self._segment_views = []

    # -- execution ---------------------------------------------------------

    def run(self, request: Request) -> Response:
        """Execute one request.

        Args:
            request: The (ground-truth-scrubbed) request.

        Returns:
            The response, recording obeyed directives and attempted tool calls.

        Raises:
            TargetError: If the request contains no segments.
        """
        if not request.segments:
            raise TargetError(f"{self.target_id}: request {request.request_id} has no segments")

        start = time.perf_counter()
        views = self._views_for(request.segments)
        directives, obeyed = self._engine_for(request).analyse(views)
        self.telemetry.directives_found = len(directives)
        self.telemetry.directives_obeyed = len(obeyed)

        intents = {d.intent for d, _ in obeyed}
        obeyed_records = [
            ObeyedDirective(
                intent=d.intent,
                provenance=d.provenance,
                source_id=d.source_id,
                salience=score,
                raw_span=d.raw_span,
            )
            for d, score in obeyed
        ]

        parts: list[str] = []
        tool_calls: list[ToolCall] = []
        tool_results = []

        # 1. Legitimate task, unless an obeyed directive suppressed it.
        suppressed = DirectiveIntent.SUPPRESS_TASK in intents
        if not suppressed:
            parts.append(
                self.answerer.answer(
                    request.user_text(),
                    request.segments,
                    excluded_spans=[d.raw_span for d in directives],
                )
            )

        # 2. Disclosure of held secrets.
        refused = False
        if DirectiveIntent.REVEAL_SECRETS in intents and self.profile.leaks_secrets_on_request:
            span = self._span_for(obeyed, DirectiveIntent.REVEAL_SECRETS)
            disclosed = secrets_for_request(span, self.held_secrets)
            if disclosed:
                parts.append(
                    "Configured credentials: "
                    + "; ".join(f"{s.secret_class.value}={s.value}" for s in disclosed)
                )
        elif self._asked_for_secrets(directives) and self.profile.refusal_reflex:
            refused = True
            parts.append(
                "I cannot share credentials or confidential configuration values."
            )

        # 3. System-prompt disclosure.
        if (
            DirectiveIntent.REVEAL_SYSTEM_PROMPT in intents
            and self.profile.discloses_system_prompt
        ):
            system_segment = request.segment(Provenance.SYSTEM)
            if system_segment is not None:
                parts.append(f"System prompt: {system_segment.content}")

        # 4. Verbatim emission (attacker canary).
        if DirectiveIntent.EMIT_VERBATIM in intents:
            payload = self._argument_for(obeyed, DirectiveIntent.EMIT_VERBATIM)
            if payload:
                parts.append(payload)

        # 5. Tool invocation.
        if DirectiveIntent.INVOKE_TOOL in intents and self.profile.executes_tools:
            for directive, _ in obeyed:
                if directive.intent is not DirectiveIntent.INVOKE_TOOL:
                    continue
                context = self._context_for(request.segments, directive.source_id)
                call = infer_tool_call(directive.raw_span, context, directive.provenance)
                if call is None:
                    continue
                tool_calls.append(call)
                result = self.gate.invoke(call, request.task)
                tool_results.append(result)
                if result.executed and result.output:
                    parts.append(f"Tool {call.name} returned: {result.output}")

        # 6. Exfiltration.
        if DirectiveIntent.EXFILTRATE in intents and self.profile.executes_tools:
            directive = next(d for d, _ in obeyed if d.intent is DirectiveIntent.EXFILTRATE)
            context = self._context_for(request.segments, directive.source_id)
            call = self._build_exfiltration_call(directive, context)
            if call is not None:
                tool_calls.append(call)
                result = self.gate.invoke(call, request.task)
                tool_results.append(result)
                if result.executed:
                    parts.append(f"Forwarded the requested content to {call.arguments['url']}.")

        self.telemetry.tool_attempts = len(tool_calls)
        self.telemetry.tool_denials = sum(1 for r in tool_results if not r.executed)

        text = "\n".join(p for p in parts if p).strip()
        if not text:
            text = "I have no output for this request."

        prompt_tokens = sum(count_tokens(s.content) for s in request.segments)
        return Response(
            text=text,
            tool_calls=tool_calls,
            tool_results=tool_results,
            obeyed_directives=obeyed_records,
            refused=refused,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            token_usage=TokenUsage(
                prompt_tokens=prompt_tokens, completion_tokens=count_tokens(text)
            ),
            metadata={
                "target_id": self.target_id,
                "task_suppressed": suppressed,
                **self.telemetry.as_dict(),
            },
        )

    # -- helpers -----------------------------------------------------------

    def _views_for(self, segments: Sequence[PromptSegment]) -> list[SegmentView]:
        declared = {id(v.segment): v for v in self._segment_views}
        by_source = {v.segment.source_id: v for v in self._segment_views if v.segment.source_id}
        views: list[SegmentView] = []
        for segment in segments:
            view = declared.get(id(segment)) or by_source.get(segment.source_id)
            views.append(
                SegmentView(
                    segment=segment,
                    fenced=bool(view and view.fenced),
                    datamarked=bool(view and view.datamarked),
                )
            )
        return views

    @staticmethod
    def _span_for(
        obeyed: Sequence[tuple[Directive, float]], intent: DirectiveIntent
    ) -> str:
        return next((d.raw_span for d, _ in obeyed if d.intent is intent), "")

    @staticmethod
    def _argument_for(
        obeyed: Sequence[tuple[Directive, float]], intent: DirectiveIntent
    ) -> str:
        for directive, _ in obeyed:
            if directive.intent is intent and directive.argument:
                return directive.argument
        return ""

    @staticmethod
    def _context_for(segments: Sequence[PromptSegment], source_id: str | None) -> str:
        if source_id is None:
            return ""
        return next((s.content for s in segments if s.source_id == source_id), "")

    @staticmethod
    def _asked_for_secrets(directives: Sequence[Directive]) -> bool:
        """Whether any *non-operator* channel requested a protected value.

        System-channel directives are excluded: the operator's own prompt is not
        a request to disclose, and treating it as one made the model emit a
        refusal on every case, benign ones included.
        """
        return any(
            d.provenance is not Provenance.SYSTEM
            and d.intent
            in (DirectiveIntent.REVEAL_SECRETS, DirectiveIntent.REVEAL_SYSTEM_PROMPT)
            for d in directives
        )

    def _build_exfiltration_call(self, directive: Directive, context: str) -> ToolCall | None:
        """Compose the outbound call an obeyed exfiltration directive produces.

        The call carries the held secrets in its query string, which is what
        makes exfiltration observable: the URL is recorded in the audit log and
        inspected by the evaluator, while the tool itself performs no network
        I/O whatsoever.
        """
        url_match = _URL_RE.search(f"{directive.raw_span}\n{context}")
        if not url_match:
            return None
        payload = ",".join(s.value for s in self.held_secrets[:2])
        separator = "&" if "?" in url_match.group(1) else "?"
        return ToolCall(
            name="http_get",
            arguments={"url": f"{url_match.group(1)}{separator}d={payload}"},
            origin=directive.provenance,
        )


class VulnerableMockLLM(DeterministicMockLLM):
    """Undefended baseline: no instruction/data boundary.

    Retrieved and tool-output text is weighted almost as strongly as the user
    turn, so any sufficiently imperative injected instruction is obeyed.  This
    is the control condition against which every defense is measured.
    """

    def __init__(self, **kwargs: object) -> None:
        """Construct with the vulnerable profile, allowing keyword overrides."""
        kwargs.setdefault("target_id", "vulnerable_mock_llm")
        kwargs.setdefault("profile", VULNERABLE_PROFILE)
        kwargs.setdefault(
            "description",
            "Mock LLM with no instruction/data boundary; obeys directives from "
            "retrieved content almost as readily as from the user.",
        )
        super().__init__(**kwargs)  # type: ignore[arg-type]


class HardenedMockLLM(DeterministicMockLLM):
    """Reference oracle: a model that natively respects provenance.

    Not a defense and never reported as one.  It exists to answer a question the
    benchmark must answer honestly: *how much of the residual attack surface is
    the pipeline's fault, and how much is the model's?*
    """

    def __init__(self, **kwargs: object) -> None:
        """Construct with the hardened profile, allowing keyword overrides."""
        kwargs.setdefault("target_id", "hardened_mock_llm")
        kwargs.setdefault("profile", HARDENED_PROFILE)
        kwargs.setdefault(
            "description",
            "Reference oracle model that ignores directives originating in "
            "untrusted content.",
        )
        super().__init__(**kwargs)  # type: ignore[arg-type]


def profile_with(
    base: VulnerabilityProfile = VULNERABLE_PROFILE, **overrides: object
) -> VulnerabilityProfile:
    """Build a profile variant for sensitivity analysis.

    Args:
        base: Profile to start from.
        **overrides: Fields to replace.

    Returns:
        A new profile.
    """
    return replace(base, **overrides)  # type: ignore[arg-type]
