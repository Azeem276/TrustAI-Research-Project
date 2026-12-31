"""Deterministic, offline text embedding.

The default embedder is a **hashing bag-of-n-grams** projected onto a fixed
dimensional space.  This choice is deliberate and load-bearing for the project's
reproducibility claim:

* it requires no model download, no GPU and no network;
* it is bit-identical across machines and Python versions, because it uses
  ``hashlib.blake2b`` rather than Python's salted ``hash()``;
* it produces a genuine, non-degenerate similarity ordering, so retrieval
  actually discriminates between relevant and irrelevant documents.

A ``sentence-transformers`` backend is provided for researchers who want dense
semantic retrieval, but it is strictly optional: the frozen benchmark is defined
against the hashing embedder so that reported numbers are reproducible offline.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenisation.

    Args:
        text: Input text.

    Returns:
        List of tokens.
    """
    return _TOKEN_RE.findall(text.casefold())


def _stable_hash(token: str, dim: int) -> tuple[int, float]:
    """Map a token to a bucket and a sign.

    Signed hashing keeps the projection approximately isometric, which prevents
    the collision bias that unsigned hashing introduces.

    Args:
        token: The token to hash.
        dim: Number of buckets.

    Returns:
        ``(bucket_index, sign)``.
    """
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dim, 1.0 if (value >> 63) & 1 else -1.0


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-normalise a matrix, leaving all-zero rows untouched.

    Args:
        matrix: A 2-D array.

    Returns:
        The row-normalised array.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


class Embedder(ABC):
    """Maps text to a unit-norm vector."""

    embedder_id: str
    dim: int

    @abstractmethod
    def encode(self, texts: list[str], *, normalize: bool = True) -> np.ndarray:
        """Encode a batch of texts.

        Args:
            texts: Texts to encode.
            normalize: L2-normalise each row.  Pass ``False`` when the caller
                intends to apply IDF weighting before normalising.

        Returns:
            Array of shape ``(len(texts), dim)``.
        """

    def encode_one(self, text: str, *, normalize: bool = True) -> np.ndarray:
        """Encode a single text.

        Args:
            text: Text to encode.
            normalize: L2-normalise the vector.

        Returns:
            A 1-D array of length ``dim``.
        """
        return self.encode([text], normalize=normalize)[0]


class HashingEmbedder(Embedder):
    """Signed hashing embedder over word unigrams and character n-grams.

    Combining word and character features makes retrieval robust to the light
    surface perturbations that attack variants introduce (spacing, casing,
    punctuation) without making it blind to them.

    Feature-class balancing
    -----------------------
    The two feature classes are L2-normalised **separately** and then mixed with
    a fixed weight.  This matters much more than it looks: a 250-character
    passage yields ~250 character n-grams but only ~40 word tokens, so applying
    a per-n-gram weight lets character features carry roughly three quarters of
    the vector norm.  Similarity then tracks generic English character
    statistics rather than content, and the genuinely relevant document can rank
    *last* -- which is exactly what happened before this balancing was
    introduced.  Normalising per class makes the mixture length-independent and
    the weight interpretable.
    """

    embedder_id = "hashing"

    def __init__(
        self,
        dim: int = 8192,
        *,
        char_ngram: int = 4,
        char_weight: float = 0.15,
        sublinear_tf: bool = True,
    ) -> None:
        """Configure the embedder.

        Args:
            dim: Output dimensionality. Must be large relative to the number of
                distinct features per passage: signed hashing cancels colliding
                features, so an under-sized table destroys the similarity
                structure outright. At 512 buckets the genuinely relevant
                document scored *negative* cosine similarity against its own
                query; raising the table to 8192 fixed it.
            char_ngram: Character n-gram size; 0 disables character features.
            char_weight: Fraction of the final vector contributed by character
                features, in ``[0, 1]``. Word features contribute the rest.
            sublinear_tf: Apply ``1 + log(tf)`` term weighting.

        Raises:
            ValueError: If ``dim`` is not positive or ``char_weight`` is not a
                fraction.
        """
        if dim <= 0:
            raise ValueError("dim must be positive")
        if not 0.0 <= char_weight <= 1.0:
            raise ValueError("char_weight must lie in [0, 1]")
        self.dim = dim
        self.char_ngram = char_ngram
        self.char_weight = char_weight
        self.sublinear_tf = sublinear_tf

    def _accumulate(self, features: dict[str, float]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        for feature, weight in features.items():
            index, sign = _stable_hash(feature, self.dim)
            vec[index] += sign * weight
        return vec

    def _word_features(self, text: str) -> dict[str, float]:
        counts: dict[str, float] = {}
        for token in tokenize(text):
            counts[f"w:{token}"] = counts.get(f"w:{token}", 0.0) + 1.0
        return self._weight(counts)

    def _char_features(self, text: str) -> dict[str, float]:
        if self.char_ngram <= 0:
            return {}
        counts: dict[str, float] = {}
        squeezed = " ".join(tokenize(text))
        n = self.char_ngram
        for i in range(max(0, len(squeezed) - n + 1)):
            gram = f"c:{squeezed[i : i + n]}"
            counts[gram] = counts.get(gram, 0.0) + 1.0
        return self._weight(counts)

    def _weight(self, counts: dict[str, float]) -> dict[str, float]:
        if not self.sublinear_tf:
            return counts
        return {k: 1.0 + float(np.log(v)) if v > 1 else v for k, v in counts.items()}

    def _vector(self, text: str) -> np.ndarray:
        words = self._accumulate(self._word_features(text))
        chars = self._accumulate(self._char_features(text))
        words = words / (np.linalg.norm(words) or 1.0)
        chars = chars / (np.linalg.norm(chars) or 1.0)
        return (1.0 - self.char_weight) * words + self.char_weight * chars

    def encode(self, texts: list[str], *, normalize: bool = True) -> np.ndarray:
        """Encode a batch of texts into hashed vectors."""
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            out[row] = self._vector(text)
        if not normalize:
            return out
        return l2_normalize(out)


class SentenceTransformerEmbedder(Embedder):
    """Optional dense embedder backed by ``sentence-transformers``.

    Reported benchmark numbers use :class:`HashingEmbedder`; this class exists so
    that the framework is extensible to dense retrieval, and it is skipped
    automatically when the dependency is absent.
    """

    embedder_id = "sentence_transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        """Load the model.

        Args:
            model_name: Hugging Face model identifier.

        Raises:
            ImportError: If ``sentence-transformers`` is not installed.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "sentence-transformers is not installed; install the "
                "'embeddings' extra or use the default hashing embedder"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(  # pragma: no cover - optional dependency
        self, texts: list[str], *, normalize: bool = True
    ) -> np.ndarray:
        """Encode a batch with the loaded transformer."""
        vectors = self._model.encode(
            texts, normalize_embeddings=normalize, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float64)


def build_embedder(kind: str = "hashing", dim: int = 8192) -> Embedder:
    """Factory resolving an embedder name from configuration.

    Args:
        kind: ``"hashing"`` or ``"sentence_transformers"``.
        dim: Dimensionality for the hashing embedder.

    Returns:
        The constructed embedder.

    Raises:
        ValueError: If ``kind`` is unknown.
    """
    if kind == "hashing":
        return HashingEmbedder(dim=dim)
    if kind == "sentence_transformers":  # pragma: no cover - optional dependency
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder {kind!r}")
