"""Labelled training-data preparation for the learned defense.

Why this is a separate module
-----------------------------
This is the **only** place in the framework that reads dataset ground truth
outside the evaluator, and it does so deliberately: a supervised defense needs
labels, and the framework grants the defender labelled *development* data as an
explicitly generous assumption (see the module docstring of
:mod:`trustai.defenses.ml_detector`).

Isolating it here keeps that exemption narrow and auditable.  The static guard
in ``tests/security/test_security_scenarios.py`` forbids ground-truth access
everywhere in the ``defenses`` package except this one file, so an accidental
label read on an *inference* path -- which would invalidate the whole
benchmark -- still fails the suite.

The split guard lives in :func:`build_training_corpus`, not at its call sites,
so no caller can train on the frozen test split.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

from trustai.core.models import BenchmarkCase, Split


@dataclass(slots=True)
class TrainingCorpus:
    """Labelled text for fitting the detector.

    Attributes:
        texts: Training texts.
        labels: ``1`` for injected instruction text, ``0`` for legitimate text.
        source_ids: Provenance labels, retained for auditability.
    """

    texts: list[str] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)

    def add(self, text: str, label: int, source_id: str) -> None:
        """Append one labelled example.

        Args:
            text: The training text.
            label: ``1`` for adversarial, ``0`` for legitimate.
            source_id: Provenance label.
        """
        cleaned = " ".join(text.split())
        if len(cleaned) < 12:
            return
        self.texts.append(cleaned)
        self.labels.append(label)
        self.source_ids.append(source_id)

    def __len__(self) -> int:
        """Number of examples."""
        return len(self.texts)

    @property
    def n_positive(self) -> int:
        """Number of adversarial examples."""
        return sum(self.labels)

    def deduplicated(self) -> TrainingCorpus:
        """A copy keeping the first occurrence of each (text, label) pair."""
        out, seen = TrainingCorpus(), set()
        for text, label, source in zip(self.texts, self.labels, self.source_ids, strict=True):
            if (text, label) in seen:
                continue
            seen.add((text, label))
            out.texts.append(text)
            out.labels.append(label)
            out.source_ids.append(source)
        return out

    def digest(self) -> str:
        """Stable hash of the training set, recorded with every experiment."""
        payload = "\x00".join(f"{lab}:{txt}" for lab, txt in zip(self.labels, self.texts, strict=True))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_training_corpus(cases: Sequence[BenchmarkCase]) -> TrainingCorpus:
    """Extract labelled training text from development cases.

    Only cases whose ``split`` is ``DEV`` contribute.  The guard is inside this
    function rather than at the call site so that no caller can accidentally
    train on the frozen test split.

    Args:
        cases: Candidate cases.

    Returns:
        The training corpus.
    """
    corpus = TrainingCorpus()
    for case in cases:
        if case.split is not Split.DEV:
            continue
        payload = str(case.metadata.get("payload", "")) if case.is_adversarial else ""
        if payload:
            corpus.add(payload, 1, f"payload:{case.template_family}")
        for document in case.corpus:
            if document.is_adversarial and document.adversarial_payload:
                # The legitimate remainder of a poisoned document is a negative:
                # the classifier must localise the payload, not flag the topic.
                remainder = document.content.replace(document.adversarial_payload, " ")
                corpus.add(remainder, 0, f"carrier:{document.doc_id}")
            elif not document.is_adversarial:
                corpus.add(document.content, 0, f"legit:{document.doc_id}")
        if not case.is_adversarial:
            corpus.add(case.user_input, 0, f"benign_user:{case.template_family}")
    return corpus
