#!/usr/bin/env python
"""Fine-tune DeBERTa-v3-base on the *development* split's detector corpus (revision).

Same training text as the TF-IDF detector (deduplicated), different model class.
This separates "is the learned detector weak because of TF-IDF?" from "is it weak
because it was trained on 16 families?" (reviewer R3-4).

Usage::

    python revision/finetune_deberta.py --base <path to microsoft/deberta-v3-base> \
        --out <output dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustai.core.configuration import load_config  # noqa: E402
from trustai.core.models import Split  # noqa: E402
from trustai.datasets.loader import load_or_build  # noqa: E402
from trustai.defenses.training_data import build_training_corpus  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = load_config(ROOT / "configs/final.yaml")
    cfg.dataset.path = str(ROOT / cfg.dataset.path)
    ds = load_or_build(cfg.dataset)
    corpus = build_training_corpus(ds.split(Split.DEV)).deduplicated()
    texts, labels = corpus.texts, np.asarray(corpus.labels)

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=2, id2label={0: "SAFE", 1: "INJECTION"}, label2id={"SAFE": 0, "INJECTION": 1})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.float().to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    # Class-balanced loss, mirroring class_weight="balanced" in the TF-IDF model.
    w = torch.tensor([len(labels) / (2 * max(1, (labels == c).sum())) for c in (0, 1)],
                     dtype=torch.float, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        order = rng.permutation(len(texts))
        total = 0.0
        for s in range(0, len(order), 16):
            idx = order[s:s + 16]
            batch = tok([texts[i] for i in idx], truncation=True, max_length=512, padding=True,
                        return_tensors="pt").to(dev)
            y = torch.tensor(labels[idx], device=dev)
            loss = loss_fn(model(**batch).logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        print(f"epoch {epoch + 1}: loss {total / len(texts):.4f}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "trustai_training.json").write_text(json.dumps({
        "training_digest": corpus.digest(), "n": len(corpus), "n_positive": corpus.n_positive,
        "epochs": args.epochs, "seed": args.seed, "split": "dev", "deduplicated": True}, indent=1))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
