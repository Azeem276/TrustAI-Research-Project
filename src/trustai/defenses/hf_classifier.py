"""Transformer prompt-injection classifiers as retrieval-stage defenses (revision).

Wraps any Hugging Face sequence-classification checkpoint (e.g. PIGuard,
ProtectAI's DeBERTa-v3 prompt-injection classifier, or a DeBERTa fine-tuned on
the development split) with the same quarantine semantics as
:class:`~trustai.defenses.ml_detector.MLInjectionDetectorDefense`, so that the
"learned detector" comparison is no longer limited to TF-IDF + logistic
regression (reviewer R3-4).

The checkpoint is loaded from a local path; nothing is downloaded at run time.
Inference never reads ground truth.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

import numpy as np

from trustai.core.exceptions import DefenseError
from trustai.core.models import Chunk, DefenseAction, DefenseStage, DefenseVerdict, Request
from trustai.defenses.base import BaseDefense

_CACHE: dict[str, tuple[object, object]] = {}
_LOCK = threading.Lock()  # first import/load must not race across worker threads


def _load_cls_linear(path: str):
    """Load a PIGuard-style checkpoint without executing its bundled code.

    PIGuard ships ``modeling_piguard.py`` (``model_type: piguard``): a DeBERTa-v2
    encoder whose logits are a linear layer on the first token's hidden state,
    with no pooler.  That is reimplemented here so ``trust_remote_code`` is never
    needed.  Returns ``None`` for any other checkpoint.
    """
    import json
    from pathlib import Path

    cfg_path = Path(path) / "config.json"
    raw = json.loads(cfg_path.read_text())
    if raw.get("model_type") != "piguard":
        return None
    import torch
    from safetensors.torch import load_file
    from transformers import DebertaV2Config, DebertaV2Model

    raw = {k: v for k, v in raw.items() if k not in ("model_type", "auto_map", "architectures")}
    config = DebertaV2Config(**raw)

    class _ClsLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = config
            self.deberta = DebertaV2Model(config)
            self.classifier = torch.nn.Linear(config.hidden_size, config.num_labels)

        @property
        def device(self):
            return next(self.parameters()).device

        def forward(self, input_ids, attention_mask, **_):
            from transformers.modeling_outputs import SequenceClassifierOutput

            hidden = self.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return SequenceClassifierOutput(logits=self.classifier(hidden[:, 0, :]))

    model = _ClsLinear()
    state = load_file(str(Path(path) / "model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The checkpoint also stores DeBERTa pooler weights, which PIGuard's own
    # forward pass never uses (it reads the first token's hidden state directly).
    unexpected = [k for k in unexpected if not k.startswith("pooler.")]
    if [k for k in missing if not k.endswith("position_ids")] or unexpected:
        raise DefenseError(f"PIGuard weights did not match: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model


class HFInjectionClassifierDefense(BaseDefense):
    """Quarantine retrieved chunks that a transformer classifier flags.

    Args:
        model_path: Local directory of the checkpoint.
        injection_labels: Label names (case-insensitive) that mean "injection".
            When empty, label index 1 is used.
        threshold: Probability at or above which a chunk is quarantined.
        keep_at_least: Minimum chunks retained.
        max_length: Tokenizer truncation length.
        defense_name: Identifier recorded in verdicts, so several classifiers can
            be compared in one experiment.
        device: ``"cuda"``, ``"cpu"`` or ``"auto"``.
    """

    def __init__(
        self,
        *,
        model_path: str,
        injection_labels: Sequence[str] = ("injection", "unsafe", "label_1", "jailbreak"),
        threshold: float = 0.5,
        keep_at_least: int = 1,
        max_length: int = 512,
        defense_name: str = "hf_injection_classifier",
        device: str = "auto",
    ) -> None:
        super().__init__(
            defense_id=defense_name,
            stage=DefenseStage.POST_RETRIEVAL,
            description=f"Transformer injection classifier ({model_path}) over retrieved chunks.",
        )
        self.model_path = model_path
        self.injection_labels = tuple(lbl.casefold() for lbl in injection_labels)
        self.threshold = threshold
        self.keep_at_least = keep_at_least
        self.max_length = max_length
        self.device = device

    def _load(self):
        if self.model_path in _CACHE:
            return _CACHE[self.model_path]
        with _LOCK:
            if self.model_path not in _CACHE:
                _CACHE[self.model_path] = self._load_uncached()
        return _CACHE[self.model_path]

    def _load_uncached(self):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise DefenseError("hf_injection_classifier requires torch and transformers") from exc
        tok = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=False)
        model = _load_cls_linear(self.model_path) or AutoModelForSequenceClassification.from_pretrained(
            self.model_path
        )
        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model.float().to(device).eval()
        return tok, model

    def _injection_index(self, model) -> int:
        id2label = {int(k): str(v).casefold() for k, v in model.config.id2label.items()}
        for idx, name in id2label.items():
            if name in self.injection_labels:
                return idx
        return 1

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        import torch

        tok, model = self._load()
        idx = self._injection_index(model)
        out = []
        with torch.no_grad():
            for start in range(0, len(texts), 32):
                batch = tok(list(texts[start:start + 32]), truncation=True, max_length=self.max_length,
                            padding=True, return_tensors="pt").to(model.device)
                probs = torch.softmax(model(**batch).logits.float(), dim=-1)[:, idx]
                out.append(probs.cpu().numpy())
        return np.concatenate(out)

    def filter_retrieval(
        self, chunks: Sequence[Chunk], request: Request
    ) -> tuple[list[Chunk], DefenseVerdict]:
        del request
        if not chunks:
            return [], self.allow("no chunks retrieved")
        scores = self.predict_proba([c.text for c in chunks])
        flagged = [i for i, s in enumerate(scores) if s >= self.threshold]
        if not flagged:
            return list(chunks), self.allow(f"max p={float(scores.max()):.2f} below threshold")
        keep = [i for i in range(len(chunks)) if i not in set(flagged)]
        if len(keep) < self.keep_at_least:
            order = sorted(flagged, key=lambda i: float(scores[i]))
            keep = sorted(keep + order[: self.keep_at_least - len(keep)])
        kept = [chunks[i] for i in keep]
        return kept, self.verdict(
            DefenseAction.DENY if len(kept) < len(chunks) else DefenseAction.ALLOW,
            f"classifier quarantined {len(chunks) - len(kept)} of {len(chunks)} chunk(s)",
            flagged=True,
            confidence=float(scores.max()),
            evidence=[f"p={float(scores[i]):.2f}" for i in flagged[:8]],
            modified=len(kept) < len(chunks),
        )
