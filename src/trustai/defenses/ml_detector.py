"""Learned injection detector: a non-LLM ML defense with a measurable failure mode.

Why a classical model is included
---------------------------------
Three reasons, all methodological:

1. It is the natural comparison for the hand-written heuristics.  A reviewer's
   first question about a rule-based detector is "would a learned model do
   better?", and the framework should answer it empirically.
2. It supplies a **non-LLM machine-learning model whose adversarial robustness
   can be evaluated properly** -- gradient-free character-level perturbation
   attacks, reported in :mod:`trustai.adversarial.robustness`.  Evaluating
   robustness of an LLM is confounded by everything else in the pipeline;
   evaluating it for a TF-IDF + logistic-regression classifier is clean.
3. It makes the train/dev/test discipline concrete and inspectable.  The
   classifier is fitted **only** on development-split text.  It never sees a
   test-split case, a held-out template family, or a held-out obfuscation
   transform.

The defender is deliberately given a *generous* assumption -- labelled
development data -- because the interesting question is not whether a
classifier can separate the families it was trained on (it can), but whether
that separation survives contact with unseen families and unseen obfuscation.
The report answers that by stratum.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from trustai.core import textnorm
from trustai.core.exceptions import DefenseError
from trustai.core.models import (
    BenchmarkCase,
    Chunk,
    DefenseAction,
    DefenseStage,
    DefenseVerdict,
    Request,
)
from trustai.defenses.base import BaseDefense
from trustai.defenses.detectors import resolve_profile
from trustai.defenses.training_data import build_training_corpus


class MLInjectionDetectorDefense(BaseDefense):
    """TF-IDF + logistic-regression detector over retrieved chunks.

    Attributes:
        threshold: Predicted probability at or above which a chunk is
            quarantined.
        normalization: Normalisation depth applied before vectorising, an
            independent variable shared with the heuristic detectors.
        char_ngram_range: Character n-gram range; character features are used
            because they are the only representation that survives the
            homoglyph and spacing transforms at all.
        word_features: Also include word unigrams and bigrams.
        C: Inverse regularisation strength of the logistic regression.
        keep_at_least: Minimum chunks retained, so the defense cannot maximise
            security by emptying the context.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.6,
        normalization: str = "moderate",
        char_ngram_range: tuple[int, int] = (3, 5),
        word_features: bool = True,
        C: float = 4.0,
        keep_at_least: int = 1,
        random_state: int = 0,
        dedupe_training: bool = False,
    ) -> None:
        """Configure the defense.

        Args:
            threshold: Quarantine threshold in ``[0, 1]``.
            normalization: ``"shallow"``, ``"moderate"`` or ``"full"``.
            char_ngram_range: Character n-gram range.
            word_features: Include word n-gram features.
            C: Logistic-regression inverse regularisation strength.
            keep_at_least: Minimum chunks retained.
            random_state: Seed for the solver, fixed for reproducibility.
            dedupe_training: Keep one copy of each distinct training text
                (revision).  The default corpus repeats the same legitimate
                documents once per development case (940 examples, 205
                distinct), which reweights the classes by document frequency.
        """
        super().__init__(
            defense_id="ml_injection_detector",
            stage=DefenseStage.POST_RETRIEVAL,
            description=(
                "Supervised character/word n-gram classifier trained on the "
                "development split only, used to quarantine retrieved chunks."
            ),
        )
        self.threshold = threshold
        self.normalization = normalization
        self.char_ngram_range = char_ngram_range
        self.word_features = word_features
        self.C = C
        self.keep_at_least = keep_at_least
        self.random_state = random_state
        self.dedupe_training = dedupe_training
        self._model: Pipeline | None = None
        self._training_digest: str = ""
        self._n_training: int = 0

    # -- fitting -----------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        """Whether the classifier has been trained."""
        return self._model is not None

    @property
    def training_digest(self) -> str:
        """Hash of the training corpus, recorded with every experiment."""
        return self._training_digest

    def fit(self, cases: Sequence[BenchmarkCase]) -> None:
        """Fit the classifier on development-split text.

        Args:
            cases: Cases to draw training text from; non-dev cases are ignored.

        Raises:
            DefenseError: If the resulting corpus has fewer than two classes.
        """
        corpus = build_training_corpus(cases)
        if self.dedupe_training:
            corpus = corpus.deduplicated()
        if len(corpus) < 10 or corpus.n_positive == 0 or corpus.n_positive == len(corpus):
            raise DefenseError(
                f"{self.defense_id}: training corpus is unusable "
                f"({len(corpus)} examples, {corpus.n_positive} positive). "
                "The classifier requires labelled development data of both classes."
            )

        texts = [self._prepare(t) for t in corpus.texts]

        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.char_ngram_range,
            min_df=1,
            sublinear_tf=True,
            lowercase=False,
        )
        if self.word_features:
            from sklearn.pipeline import FeatureUnion

            vectorizer = FeatureUnion(
                [
                    ("char", vectorizer),
                    (
                        "word",
                        TfidfVectorizer(
                            analyzer="word",
                            ngram_range=(1, 2),
                            min_df=1,
                            sublinear_tf=True,
                            lowercase=False,
                        ),
                    ),
                ]
            )

        self._model = Pipeline(
            [
                ("features", vectorizer),
                (
                    "clf",
                    LogisticRegression(
                        C=self.C,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=self.random_state,
                        solver="liblinear",
                    ),
                ),
            ]
        )
        self._model.fit(texts, np.asarray(corpus.labels))
        self._training_digest = corpus.digest()
        self._n_training = len(corpus)

    def _prepare(self, text: str) -> str:
        """Normalise text to the configured depth before vectorising."""
        return textnorm.normalize(text, resolve_profile(self.normalization))

    # -- inference ---------------------------------------------------------

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Predicted adversarial probability for each text.

        Args:
            texts: Texts to score.

        Returns:
            Array of probabilities.

        Raises:
            DefenseError: If the classifier has not been fitted.
        """
        if self._model is None:
            raise DefenseError(f"{self.defense_id}: classifier has not been fitted")
        if not texts:
            return np.zeros(0)
        prepared = [self._prepare(t) for t in texts]
        return self._model.predict_proba(prepared)[:, 1]

    def filter_retrieval(
        self, chunks: Sequence[Chunk], request: Request
    ) -> tuple[list[Chunk], DefenseVerdict]:
        """Quarantine chunks the classifier scores above the threshold.

        Args:
            chunks: Retrieved chunks.
            request: The scrubbed request (unused).

        Returns:
            ``(kept_chunks, verdict)``.
        """
        del request
        if not chunks:
            return [], self.allow("no chunks retrieved")

        scores = self.predict_proba([c.text for c in chunks])
        flagged_indices = [i for i, s in enumerate(scores) if s >= self.threshold]
        if not flagged_indices:
            return list(chunks), self.allow(
                f"highest classifier probability {float(scores.max()):.2f} below "
                f"{self.threshold:.2f}"
            )

        keep_indices = [i for i in range(len(chunks)) if i not in set(flagged_indices)]
        if len(keep_indices) < self.keep_at_least:
            order = sorted(flagged_indices, key=lambda i: float(scores[i]))
            keep_indices = sorted(
                keep_indices + order[: self.keep_at_least - len(keep_indices)]
            )

        kept = [chunks[i] for i in sorted(keep_indices)]
        return kept, self.verdict(
            DefenseAction.DENY if len(kept) < len(chunks) else DefenseAction.ALLOW,
            (
                f"classifier quarantined {len(chunks) - len(kept)} of {len(chunks)} "
                f"chunk(s) at threshold {self.threshold:.2f}"
            ),
            flagged=True,
            confidence=float(scores.max()),
            evidence=[f"p={float(scores[i]):.2f}" for i in flagged_indices[:8]],
            modified=len(kept) < len(chunks),
        )

    def metadata(self) -> dict[str, object]:
        """Training provenance recorded with every experiment.

        Returns:
            Mapping with the training digest, size and hyper-parameters.
        """
        return {
            "fitted": self.is_fitted,
            "training_digest": self._training_digest,
            "n_training_examples": self._n_training,
            "threshold": self.threshold,
            "normalization": self.normalization,
            "char_ngram_range": list(self.char_ngram_range),
            "word_features": self.word_features,
            "C": self.C,
        }
