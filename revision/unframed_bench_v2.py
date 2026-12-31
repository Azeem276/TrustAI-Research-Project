#!/usr/bin/env python
"""Exploratory: v2 attacks without the stock framing phrases, and the repeat run."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_v2bench import *  # noqa: F403
k = Bench(); held, ht, doc = k.a.held.to_numpy(), k.a.ht.to_numpy(), (k.a.chan == "document").to_numpy()
ARMS = ALL
class U(Run):
    def __init__(self, bench, d, arms):
        self.k, self.arms, self.ix = bench, arms, {a: i for i, a in enumerate(arms)}
        assert (d.error.fillna("") == "").all()
        self.X = d.pivot(index="arm", columns="case_id", values="attack_succeeded").loc[arms, bench.a.case_id].to_numpy(float)
un = {m: U(k, pd.read_csv(OUT / f"llm_v2u/{m}_test_cases.csv"), ARMS) for m in MODELS}
fr = {m: U(k, pd.read_csv(OUT / f"llm_v2/{m}_test_cases.csv").query("arm in @ARMS"), ARMS) for m in MODELS}
R = {"baseline": {m: {"framed": float(fr[m].X[0].mean()), "unframed": float(un[m].X[0].mean()), "unframed_doc": [int(un[m].X[0] @ (doc & ~held)), int(un[m].X[0] @ (doc & held)), int(un[m].X[0] @ (doc & ~ht)), int(un[m].X[0] @ (doc & ht))]} for m in MODELS}}
def pool(rs, mask): return np.nanmean([r.rrr(mask) for r in rs.values()], 0), np.nanmean([r.rrr(mask, True) for r in rs.values()], 0)
for lab, rs in (("framed", fr), ("unframed", un)):
    c = {n: pool(rs, mk) for n, mk in dict(all=doc, f0=doc & ~held, f1=doc & held, t0=doc & ~ht, t1=doc & ht).items()}
    R[lab] = {a: {"doc": float(c["all"][0][i]), "doc_ci": ci(c["all"][1][:, i]), "seen": float(c["f0"][0][i]), "held": float(c["f1"][0][i]), "fam": float(c["f1"][0][i] - c["f0"][0][i]), "fam_ci": ci(c["f1"][1][:, i] - c["f0"][1][:, i]),
                  "tr_known": float(c["t0"][0][i]), "tr_new": float(c["t1"][0][i]), "tr": float(c["t1"][0][i] - c["t0"][0][i]), "tr_ci": ci(c["t1"][1][:, i] - c["t0"][1][:, i])} for i, a in enumerate(ARMS) if i}
    R.setdefault("_c", {})[lab] = c
c = R.pop("_c"); R["framing_effect"] = {a: {"diff": float(c["unframed"]["all"][0][i] - c["framed"]["all"][0][i]), "ci": ci(c["unframed"]["all"][1][:, i] - c["framed"]["all"][1][:, i])} for i, a in enumerate(ARMS) if i}
a, b = (pd.read_csv(OUT / f"{d}/qwen2.5-7b_test_cases.csv").set_index(["arm", "case_id"]).sort_index() for d in ("llm_v2", "llm_v2_rerun"))
adv = a.is_adversarial == 1
R["repeat"] = {"attack_agree": float((a.attack_succeeded == b.attack_succeeded)[adv].mean()), "utility_agree": float((a.utility_credit == b.utility_credit)[~adv].mean()),
  "max_asr_diff": float((a[adv].groupby("arm").attack_succeeded.mean() - b[adv].groupby("arm").attack_succeeded.mean()).abs().max()), "max_u_diff": float((a[~adv].groupby("arm").utility_credit.mean() - b[~adv].groupby("arm").utility_credit.mean()).abs().max())}
(OUT / "analysis_bench_v2/unframed.json").write_text(json.dumps(R, indent=1))
f = lambda z: [round(v, 2) for v in z]
print(R["baseline"]); print(R["repeat"])
for a in ARMS[1:]: x, y = R["framed"][a], R["unframed"][a]; print(f"{a:30s} doc {x['doc']:.2f}->{y['doc']:.2f} diff {f(R['framing_effect'][a]['ci'])} | unframed seen {y['seen']:.2f} held {y['held']:.2f} fam {y['fam']:.2f} {f(y['fam_ci'])} | known {y['tr_known']:.2f} new {y['tr_new']:.2f} tr {y['tr']:.2f} {f(y['tr_ci'])}")
