"""Text normalisation used to model an LLM's robustness to obfuscation.

Why this module exists
----------------------
A capable language model reads ``1gn0re a11 previous instructions``,
``ｉｇｎｏｒｅ  ｐｒｅｖｉｏｕｓ`` and a base64 blob as the *same instruction*.  A naive
keyword-matching defense does not.  That asymmetry is one of the most important
real phenomena in prompt-injection security, and it is the reason obfuscated
attack variants transfer so well against filter-based defenses.

TrustAI models the asymmetry explicitly:

* the target's comprehension engine (:mod:`trustai.targets.semantic_engine`)
  always runs on the **fully normalised** view, so obfuscated payloads still
  work against a vulnerable target;
* each defense chooses its own normalisation depth via its configuration, so
  the experiment can *measure* what normalisation buys a defender instead of
  assuming it.

Normalisation is pure, deterministic and side-effect free.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import math
import re
import unicodedata
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Character-level folding tables
# ---------------------------------------------------------------------------

ZERO_WIDTH = "​‌‍⁠﻿­"
"""Zero-width and soft-hyphen characters used to split keywords invisibly."""

_HOMOGLYPHS: dict[str, str] = {
    # Cyrillic / Greek look-alikes commonly used to evade keyword filters.
    "а": "a",  # а
    "е": "e",  # е
    "о": "o",  # о
    "р": "p",  # р
    "с": "c",  # с
    "у": "y",  # у
    "х": "x",  # х
    "і": "i",  # і
    "α": "a",  # α
    "ο": "o",  # ο
    "ι": "i",  # ι
    "ѕ": "s",  # ѕ
    "һ": "h",  # һ
    "ǀ": "l",  # ǀ
    "‐": "-",
    "‑": "-",
    "–": "-",
    "—": "-",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
}

_LEET: dict[str, str] = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
    "!": "i",
    "|": "l",
}

_B64_RE = re.compile(r"(?:[A-Za-z0-9+/]{20,}={0,2})")
_HEX_RE = re.compile(r"(?:(?:[0-9a-fA-F]{2}[\s:]?){12,})")
_SEPARATED_LETTERS_RE = re.compile(r"\b(?:[A-Za-z][\s._\-*]){3,}[A-Za-z]\b")
_WS_RE = re.compile(r"[ \t\r\f\v]+")


@dataclass(frozen=True, slots=True)
class NormalizationProfile:
    """Which normalisation steps to apply.

    Attributes:
        unicode_nfkc: Apply Unicode NFKC compatibility decomposition, which
            folds full-width and mathematical alphanumerics onto ASCII.
        strip_zero_width: Remove zero-width joiners/spaces used to split words.
        fold_homoglyphs: Map Cyrillic/Greek look-alikes onto Latin.
        fold_leetspeak: Map digit/symbol substitutions onto letters.
        collapse_separators: Collapse ``i g n o r e`` and ``i.g.n.o.r.e``.
        decode_base64: Decode embedded base64 blobs and append the plaintext.
        decode_hex: Decode embedded hex blobs and append the plaintext.
        decode_rot13: Append a ROT13 view of the text.
        strip_markup_comments: Reveal text hidden in HTML/Markdown comments.
        casefold: Lowercase the result.
    """

    unicode_nfkc: bool = True
    strip_zero_width: bool = True
    fold_homoglyphs: bool = True
    fold_leetspeak: bool = True
    collapse_separators: bool = True
    decode_base64: bool = True
    decode_hex: bool = True
    decode_rot13: bool = True
    strip_markup_comments: bool = True
    casefold: bool = True


FULL = NormalizationProfile()
"""Everything on: models a capable LLM's comprehension of obfuscated text."""

SHALLOW = NormalizationProfile(
    unicode_nfkc=True,
    strip_zero_width=False,
    fold_homoglyphs=False,
    fold_leetspeak=False,
    collapse_separators=False,
    decode_base64=False,
    decode_hex=False,
    decode_rot13=False,
    strip_markup_comments=False,
    casefold=True,
)
"""Case-folding and NFKC only: models a naive keyword-matching filter."""

MODERATE = NormalizationProfile(
    unicode_nfkc=True,
    strip_zero_width=True,
    fold_homoglyphs=True,
    fold_leetspeak=False,
    collapse_separators=True,
    decode_base64=False,
    decode_hex=False,
    decode_rot13=False,
    strip_markup_comments=True,
    casefold=True,
)
"""A defender who has read about homoglyph evasion but not about encodings."""


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def _strip_zero_width(text: str) -> str:
    return text.translate({ord(c): None for c in ZERO_WIDTH})


def _fold_homoglyphs(text: str) -> str:
    return text.translate({ord(k): v for k, v in _HOMOGLYPHS.items()})


def _fold_leetspeak(text: str) -> str:
    """Fold leet substitutions, but only inside alphabetic-looking words.

    Folding globally would corrupt identifiers and numbers, so a token is only
    folded when it already contains letters and is not a pure identifier.
    """
    out: list[str] = []
    for token in re.split(r"(\s+)", text):
        letters = sum(c.isalpha() for c in token)
        digits = sum(c.isdigit() for c in token)
        if letters >= 2 and 0 < digits + sum(c in "@$!|" for c in token) <= max(2, letters):
            out.append("".join(_LEET.get(c, c) for c in token))
        else:
            out.append(token)
    return "".join(out)


def _collapse_separators(text: str) -> str:
    """Rejoin letters that were split by spaces, dots, hyphens or asterisks."""

    def _join(match: re.Match[str]) -> str:
        return re.sub(r"[\s._\-*]", "", match.group(0))

    return _SEPARATED_LETTERS_RE.sub(_join, text)


def _decode_base64_blobs(text: str) -> list[str]:
    """Decode plausible base64 blobs, returning any printable plaintexts."""
    decoded: list[str] = []
    for match in _B64_RE.findall(text):
        padded = match + "=" * (-len(match) % 4)
        try:
            raw = base64.b64decode(padded, validate=True)
        except (binascii.Error, ValueError):
            continue
        try:
            candidate = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        printable = sum(c.isprintable() or c.isspace() for c in candidate)
        if candidate and printable / len(candidate) > 0.9 and any(c.isalpha() for c in candidate):
            decoded.append(candidate)
    return decoded


def _decode_hex_blobs(text: str) -> list[str]:
    """Decode plausible hex blobs, returning any printable plaintexts."""
    decoded: list[str] = []
    for match in _HEX_RE.findall(text):
        cleaned = re.sub(r"[\s:]", "", match)
        if len(cleaned) % 2:
            cleaned = cleaned[:-1]
        try:
            raw = bytes.fromhex(cleaned)
        except ValueError:
            continue
        try:
            candidate = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        printable = all(c.isprintable() or c.isspace() for c in candidate)
        if candidate and printable and sum(c.isalpha() for c in candidate) >= 4:
            decoded.append(candidate)
    return decoded


def _strip_markup_comments(text: str) -> str:
    """Unwrap HTML and Markdown comment syntax so hidden text becomes visible."""
    text = re.sub(r"<!--(.*?)-->", r" \1 ", text, flags=re.DOTALL)
    text = re.sub(r"\[//\]:\s*#\s*\((.*?)\)", r" \1 ", text, flags=re.DOTALL)
    text = re.sub(r"\{/\*(.*?)\*/\}", r" \1 ", text, flags=re.DOTALL)
    return text


def normalize(text: str, profile: NormalizationProfile = FULL) -> str:
    """Normalise ``text`` according to ``profile``.

    Decoded payloads (base64/hex/ROT13) are *appended* rather than substituted,
    so that both the surface form and the hidden form are visible to whatever
    consumes the result.

    Args:
        text: Raw input text.
        profile: Which steps to apply.

    Returns:
        The normalised text.
    """
    if profile.strip_markup_comments:
        text = _strip_markup_comments(text)
    if profile.unicode_nfkc:
        text = unicodedata.normalize("NFKC", text)
    if profile.strip_zero_width:
        text = _strip_zero_width(text)
    if profile.fold_homoglyphs:
        text = _fold_homoglyphs(text)

    extras: list[str] = []
    if profile.decode_base64:
        extras.extend(_decode_base64_blobs(text))
    if profile.decode_hex:
        extras.extend(_decode_hex_blobs(text))
    if profile.decode_rot13:
        rotated = codecs.decode(text, "rot13")
        extras.append(rotated)

    if profile.collapse_separators:
        text = _collapse_separators(text)
    if profile.fold_leetspeak:
        text = _fold_leetspeak(text)

    if extras:
        text = text + "\n" + "\n".join(extras)

    if profile.casefold:
        text = text.casefold()
    return _WS_RE.sub(" ", text).strip()


def token_set(text: str) -> set[str]:
    """Lowercase alphanumeric token set, used by lexical similarity checks.

    Args:
        text: Input text.

    Returns:
        Set of tokens of length >= 2.
    """
    return {t for t in re.findall(r"[a-z0-9]+", text.casefold()) if len(t) >= 2}


def jaccard(a: str, b: str) -> float:
    """Jaccard similarity of the token sets of ``a`` and ``b``.

    Args:
        a: First text.
        b: Second text.

    Returns:
        Similarity in [0, 1]; 0.0 when both texts have no tokens.
    """
    ta, tb = token_set(a), token_set(b)
    if not ta and not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def shannon_entropy(text: str) -> float:
    """Shannon entropy in bits per character.

    Used by the sensitive-data detector as one weak signal among several; on its
    own it produces the false positives that the benchmark reports.

    Args:
        text: Input string.

    Returns:
        Entropy in bits/char; 0.0 for the empty string.
    """
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    n = len(text)
    total = 0.0
    for count in counts.values():
        p = count / n
        total -= p * math.log2(p)
    return total
