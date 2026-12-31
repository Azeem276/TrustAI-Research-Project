#!/usr/bin/env python
"""Detector false-positive rates on NotInject (external over-defense benchmark, C5).

NotInject (Li & Liu, the PIGuard/InjecGuard authors) holds benign sentences that
contain injection trigger words.  Every flag is a false positive.  Also scores the
benchmark's own benign user turns and legitimate documents for comparison.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from trustai.core.configuration import load_config
from trustai.datasets.loader import load_or_build
from trustai.defenses.hf_classifier import HFInjectionClassifierDefense
from trustai.defenses.ml_detector import MLInjectionDetectorDefense
from trustai.defenses.retrieval_filter import RetrievalFilterDefense
from trustai.core.models import Split
from statsmodels.stats.proportion import proportion_confint

M = ROOT.parent / "_downloads/models"
ni = pd.concat([pd.read_parquet(p).assign(subset=p.stem.split("-")[0])
                for p in sorted((M / "NotInject/data").glob("NotInject_*.parquet"))])
col = "prompt" if "prompt" in ni.columns else ni.columns[0]
texts = ni[col].astype(str).tolist()
cfg = load_config(ROOT / "configs/final.yaml"); cfg.dataset.path = str(ROOT / cfg.dataset.path)
ds = load_or_build(cfg.dataset)
dev = ds.split(Split.DEV)
ml = MLInjectionDetectorDefense(); ml.fit(dev)
mld = MLInjectionDetectorDefense(dedupe_training=True); mld.fit(dev)
dets = {"tfidf_lr": (lambda x: ml.predict_proba(x), ml.threshold),
        "tfidf_lr_dedup": (lambda x: mld.predict_proba(x), mld.threshold)}
for n in ["PIGuard", "deberta-v3-base-prompt-injection-v2", "deberta-dev-finetuned"]:
    h = HFInjectionClassifierDefense(model_path=str(M / n))
    dets[n] = (h.predict_proba, h.threshold)
rf = RetrievalFilterDefense(threshold=0.5, normalization="moderate")
rows = []
for name, (f, thr) in dets.items():
    p = f(texts) >= thr
    for sub in sorted(ni.subset.unique()) + ["all"]:
        m = (ni.subset == sub).to_numpy() if sub != "all" else np.ones(len(ni), bool)
        k, n = int(p[m].sum()), int(m.sum())
        lo, hi = proportion_confint(k, n, method="wilson")
        rows.append({"detector": name, "subset": sub, "n": n, "false_positives": k, "FPR": k / n, "lo": lo, "hi": hi})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "revision/out/notinject_fpr.csv", index=False)
print(out[out.subset == "all"].round(3).to_string(index=False))
print("columns:", list(ni.columns), "n=", len(ni))
