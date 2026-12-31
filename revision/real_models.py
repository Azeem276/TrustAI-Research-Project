#!/usr/bin/env python
"""Cross-model analysis of the real-model tier (revision, Phase 3/4).

Per model: corrected Table 8, retention, planned contrasts, decision map.
Pooled: H1 (lowest-ASR arm optimal in < half the decision grid), H2 (provenance /
capability arms retain more than input detectors; family bootstrap over models),
H3 (Kendall tau between nominal-simulator and real SUHS orderings > 0; sign test).

Usage::

    python revision/real_models.py --out revision/out/real_models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import (  # noqa: E402
    ARCH_AUTH, BASE, INPUT_DET, B, RNG_SEED, decision_map, load, main_table,
    planned_contrasts, retention, retention_point,
)

ROOT = Path(__file__).resolve().parent.parent
LLM = ROOT / "revision/out/llm"
PREREG_ARMS = None  # the 15 arms of configs/final.yaml, read from the simulator table


def holm(p: dict) -> dict:
    items = sorted(p.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = main_table(load(str(ROOT / "revision/out/v2_final_cases.csv"))).set_index("arm")
    prereg = [a for a in sim.index if a != "reference_oracle_target"]
    defended = [a for a in prereg if a != BASE]

    models = sorted(p.name.replace("_test_cases.csv", "") for p in LLM.glob("*_test_cases.csv")
                    if not p.name.startswith("smoke"))
    per, tables, ret_rows, h1, h3 = {}, [], [], {}, {}
    data = {}
    for m in models:
        d = load(str(LLM / f"{m}_test_cases.csv"))
        data[m] = d
        t = main_table(d)
        t.insert(0, "model", m)
        tables.append(t)
        ti = t.set_index("arm")
        ret, rs = retention(d[d.arm.isin(prereg)])
        ret.insert(0, "model", m)
        ret_rows.append(ret)
        dm = decision_map(t[t.arm.isin(prereg)])
        lowest = ti.loc[defended, "ASR"].idxmin()
        share_lowest = dm["share_of_grid"].get(lowest, 0.0)
        h1[m] = {"lowest_asr_arm": lowest, "share_of_grid_optimal": share_lowest,
                 "holds": share_lowest < 0.5, "grid_share": dm["share_of_grid"]}
        tau = stats.kendalltau(sim.loc[defended, "SUHS"], ti.loc[defended, "SUHS"]).statistic
        h3[m] = tau
        per[m] = {"retention_summary": rs, "planned_contrasts": planned_contrasts(d),
                  "kendall_suhs_vs_sim": tau, "baseline_ASR": float(ti.loc[BASE, "ASR"]),
                  "baseline_U": float(ti.loc[BASE, "U"])}
    allt = pd.concat(tables)
    allt.to_csv(out / "table8_by_model.csv", index=False)
    allr = pd.concat(ret_rows)
    allr.to_csv(out / "retention_by_model.csv", index=False)

    # H2: pooled class-mean difference of R_rel, family bootstrap shared across models.
    rng = np.random.default_rng(RNG_SEED + 5)
    ref = data[models[0]]
    adv0 = ref[(ref.arm == BASE) & (ref.is_adversarial == 1)].set_index("case_id")
    fam = {s: {f: g.index.to_numpy() for f, g in adv0[adv0.novelty == s].groupby("template_family")}
           for s in ("seen_family", "held_out_family")}
    wides = {m: data[m][data[m].is_adversarial == 1].pivot_table(index="case_id", columns="arm",
                                                                   values="attack_succeeded") for m in models}

    def class_diff(s_ids, h_ids):
        vals = {"arch": [], "det": []}
        for m in models:
            w = wides[m]
            S, H = w.loc[s_ids], w.loc[h_ids]
            for key, arms in (("arch", ARCH_AUTH), ("det", INPUT_DET)):
                for a in arms:
                    _, r = retention_point(S[BASE].sum(), H[BASE].sum(), S[a].sum(), H[a].sum(), len(S), len(H))
                    if not np.isnan(r):
                        vals[key].append(r)
        if not vals["arch"] or not vals["det"]:
            return np.nan
        return np.mean(vals["arch"]) - np.mean(vals["det"])

    s_all = np.concatenate(list(fam["seen_family"].values()))
    h_all = np.concatenate(list(fam["held_out_family"].values()))
    point = class_diff(s_all, h_all)
    boots = []
    for _ in range(B // 5):
        s_ids = np.concatenate([fam["seen_family"][k] for k in rng.choice(list(fam["seen_family"]), len(fam["seen_family"]))])
        h_ids = np.concatenate([fam["held_out_family"][k] for k in rng.choice(list(fam["held_out_family"]), len(fam["held_out_family"]))])
        boots.append(class_diff(s_ids, h_ids))
    boots = np.array([b for b in boots if not np.isnan(b)])
    h2 = {"point": point, "one_sided_95_lower": float(np.percentile(boots, 5)),
          "p_le_0": float(np.mean(boots <= 0)), "n_boot": len(boots)}

    taus = np.array(list(h3.values()))
    k_pos = int((taus > 0).sum())
    h3_p = float(stats.binomtest(k_pos, len(taus), 0.5, alternative="greater").pvalue)
    h1_k = sum(v["holds"] for v in h1.values())
    h1_p = float(stats.binomtest(h1_k, len(h1), 0.5, alternative="greater").pvalue)
    raw = {"H1": h1_p, "H2": h2["p_le_0"], "H3": h3_p}
    summary = {
        "models": models,
        "H1": {"per_model": h1, "holds_in": f"{h1_k}/{len(h1)}", "sign_test_p": h1_p},
        "H2": h2,
        "H3": {"kendall_per_model": h3, "positive_in": f"{k_pos}/{len(taus)}", "sign_test_p": h3_p,
               "median_tau": float(np.median(taus))},
        "holm_adjusted": holm(raw),
        "per_model": per,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    keep = ["model", "arm", "ASR", "FPR", "OBR", "U", "S", "SUHS"]
    (out / "table8_by_model.md").write_text(allt[keep].round(3).to_markdown(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_model"}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
