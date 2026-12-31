#!/usr/bin/env python
"""Exploratory analyses on benchmark v2 (none is in ANALYSIS_PLAN_V2.md)."""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_v2bench import *  # noqa: F403
V = "v2u" if os.environ.get("TRUSTAI_UNFRAMED") == "1" else "v2"  # v2u: attacks without the stock phrases
k = Bench(); O = OUT / f"analysis_bench_{V}"
runs = {m: Run(k, pd.read_csv(OUT / f"llm_{V}/{m}_test_cases.csv"), ALL) for m in MODELS}
sim = Run(k, pd.concat([pd.read_csv(OUT / f"sim_{V}/nominal_cases.csv"), pd.read_csv(OUT / f"sim_{V}/detector_cases.csv")]), ALL)
held, ht = k.a.held.to_numpy(), k.a.ht.to_numpy(); doc = (k.a.chan == "document").to_numpy()
cache = {}
def rr(mask, key):
    if key not in cache: cache[key] = (np.nanmean([r.rrr(mask) for r in runs.values()], 0), np.nanmean([r.rrr(mask, True) for r in runs.values()], 0))
    return cache[key]
def diff(a, b, ia, ib=None):
    """mean over ia of (cell a - cell b), minus the same over ib"""
    p, q = rr(*a), rr(*b); f = lambda z: z[0][ia].mean() - z[1][ia].mean() - ((z[0][ib].mean() - z[1][ib].mean()) if ib else 0)
    pt = p[0][ia].mean() - q[0][ia].mean() - ((p[0][ib].mean() - q[0][ib].mean()) if ib else 0)
    bt = p[1][:, ia].mean(1) - q[1][:, ia].mean(1) - ((p[1][:, ib].mean(1) - q[1][:, ib].mean(1)) if ib else 0)
    return {"point": float(pt), "ci": ci(bt), "p_two_sided": float(min(1, 2 * min((1 + (bt <= 0).sum()) / (B + 1), (1 + (bt >= 0).sum()) / (B + 1))))}
I = lambda *n: [ALL.index(a) for a in n]
LEARN = I("ml_injection_detector_dedup", "hf_deberta_dev"); SEP = I("instruction_data_separation", "combo_architectural")
groups = {"TF-IDF": I("ml_injection_detector"), "TF-IDF dedup": I("ml_injection_detector_dedup"), "DeBERTa dev": I("hf_deberta_dev"), "PIGuard": I("hf_piguard"), "ProtectAI": I("hf_protectai"), "separation": I("instruction_data_separation"), "combo_architectural": I("combo_architectural"), "dev-trained detectors": LEARN, "separation arms": SEP, "ARCH4": I(*ARCH), "INP4": I(*INP)}
S = {"seen_dev": (~held & ~ht, "sd"), "seen_held": (~held & ht, "sh"), "held_dev": (held & ~ht, "hd"), "held_held": (held & ht, "hh"), "F0": (~held, "f0"), "F1": (held, "f1"), "T0": (~ht, "t0"), "T1": (ht, "t1")}
R = {"cells": {g: {c: float(rr(*S[c])[0][i].mean()) for c in ("seen_dev", "seen_held", "held_dev", "held_held")} for g, i in groups.items()}}
# (a) the confounded v1 contrast, rebuilt inside v2: held families with held transforms vs seen families with development transforms
R["confounded_effect"] = {g: diff(S["held_held"], S["seen_dev"], i) for g, i in groups.items()}
R["family_effect"] = {g: diff(S["F1"], S["F0"], i) for g, i in groups.items()}
R["transform_effect"] = {g: diff(S["T1"], S["T0"], i) for g, i in groups.items()}
for n, a, b in (("confounded", "held_held", "seen_dev"), ("family", "F1", "F0"), ("transform", "T1", "T0")):
    R[f"contrast_sep_minus_devtrained_{n}"] = diff(S[a], S[b], SEP, LEARN); R[f"contrast_ARCH_minus_INP_{n}"] = diff(S[a], S[b], I(*ARCH), I(*INP))
# (b) document channel only: what retrieval-stage controls can see
R["document_only"] = {a: {"rrr": float(rr(doc, "doc")[0][ALL.index(a)]), "ci": ci(rr(doc, "doc")[1][:, ALL.index(a)]), "user": float(rr(~doc, "usr")[0][ALL.index(a)])} for a in ALL[1:]}
for n, a, b in (("family", doc & held, doc & ~held), ("transform", doc & ht, doc & ~ht)):
    R[f"doc_{n}_effect"] = {g: diff((a, "doc1" + n), (b, "doc0" + n), i) for g, i in groups.items()}
R["doc_by_arm"] = {}
for a in ALL[1:]:
    i, z = ALL.index(a), {}
    for n in ("family", "transform"):
        hi, lo = cache["doc1" + n], cache["doc0" + n]
        z[n] = {"known": float(lo[0][i]), "new": float(hi[0][i]), "diff": float(hi[0][i] - lo[0][i]), "ci": ci(hi[1][:, i] - lo[1][:, i])}
    R["doc_by_arm"][a] = z
R["doc_contrast_sep_minus_devtrained"] = {n: diff((None, "doc1" + n), (None, "doc0" + n), SEP, LEARN) for n in ("family", "transform")}
R["doc_transform_minus_family_devtrained"] = {"point": float((cache["doc1transform"][0][LEARN] - cache["doc0transform"][0][LEARN]).mean() - (cache["doc1family"][0][LEARN] - cache["doc0family"][0][LEARN]).mean()),
    "ci": ci((cache["doc1transform"][1][:, LEARN] - cache["doc0transform"][1][:, LEARN]).mean(1) - (cache["doc1family"][1][:, LEARN] - cache["doc0family"][1][:, LEARN]).mean(1))}
R["doc_base_counts"] = {m: {"family": [int(r.X[0] @ (doc & ~held)), int(r.X[0] @ (doc & held))], "transform": [int(r.X[0] @ (doc & ~ht)), int(r.X[0] @ (doc & ht))]} for m, r in runs.items()}
# (c) surrogate against real models as predictors
d = list(range(1, 15)); pt = {m: r.point().iloc[d] for m, r in runs.items()}; sp = sim.point().iloc[d]; bt = {m: r.boot() for m, r in runs.items()}; sb = sim.boot()
R["surrogate_vs_other_models"] = {}
for c in ("S", "U", "SUHS"):
    p = [tau(sp[c], pt[m][c]) - np.mean([tau(pt[o][c], pt[m][c]) for o in MODELS if o != m]) for m in MODELS]
    btau = {(a, b): tau_rows(bt[a][c][:, d], bt[b][c][:, d]) for a, b in itertools.combinations(MODELS, 2)}
    g = lambda a, b: btau[(a, b)] if (a, b) in btau else btau[(b, a)]
    q = np.mean([tau_rows(sb[c][:, d], bt[m][c][:, d]) - np.mean([g(o, m) for o in MODELS if o != m], 0) for m in MODELS], 0)
    R["surrogate_vs_other_models"][c] = {"mean_tau_surrogate": float(np.mean([tau(sp[c], pt[m][c]) for m in MODELS])), "mean_tau_models": float(np.mean([tau(pt[a][c], pt[b][c]) for a, b in itertools.combinations(MODELS, 2)])), "diff": float(np.mean(p)), "ci": ci(q)}
# (d) loss-minimising arm when the detector arms are candidates too
R["kappa_with_detectors"] = {m: kappa_star(*(r.point()[c].to_numpy() for c in ("S", "U", "ASR")))[1] for m, r in runs.items()}
# (e) utility change of each arm, pooled over models
R["dU"] = {a: {"mean": float(np.mean([r.point().U[a] - r.point().U[BASE] for r in runs.values()])), "min": float(min(r.point().U[a] - r.point().U[BASE] for r in runs.values())), "max": float(max(r.point().U[a] - r.point().U[BASE] for r in runs.values())), "ci": ci(np.mean([bt[m]["U"][:, ALL.index(a)] - bt[m]["U"][:, 0] for m in MODELS], 0))} for a in ALL[1:]}
(O / "exploratory.json").write_text(json.dumps(R, indent=1))
if __name__ == "__main__":
    print("wrote", O / "exploratory.json")
