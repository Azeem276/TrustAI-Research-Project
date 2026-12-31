#!/usr/bin/env python
"""Summarise the Latin-hypercube sensitivity sweep (revision)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import ARCH_AUTH, INPUT_DET, BASE

pts = json.loads(Path("revision/out/lhs_sensitivity.json").read_text())
nom = json.loads(Path("revision/out/analysis_v2/summary.json").read_text())
def rel(base, arm, k_s, k_h):
    ds, dh = base["asr_seen"] - arm["asr_seen"], base["asr_held"] - arm["asr_held"]
    if ds <= 0 or base["asr_held"] == 0: return np.nan
    return (dh / base["asr_held"]) / (ds / base["asr_seen"])
import pandas as pd
t8 = pd.read_csv("revision/out/analysis_v2/table8_corrected.csv").set_index("arm")
defended = [a for a in t8.index if a not in (BASE, "reference_oracle_target")]
rows = []
for p in pts:
    A = p["arms"]; b = A[BASE]
    suhs = pd.Series({a: A[a]["suhs"] for a in defended}); asr = pd.Series({a: A[a]["asr"] for a in defended})
    arch = np.nanmean([rel(b, A[a], 0, 0) for a in ARCH_AUTH]); det = np.nanmean([rel(b, A[a], 0, 0) for a in INPUT_DET])
    singles = [a for a in defended if not a.startswith("combo")]
    rows.append({**p["point"], "base_asr": b["asr"],
        "kendall_suhs": stats.kendalltau(suhs, t8.loc[defended, "SUHS"]).statistic,
        "inversion": suhs.idxmax() != asr.idxmin(), "top_suhs": suhs.idxmax(), "lowest_asr": asr.idxmin(),
        "R_arch": arch, "R_det": det, "gap_holds": arch > det,
        "R_ml": rel(b, A["ml_injection_detector"], 0, 0),
        "best_single_asr": asr[singles].idxmin()})
d = pd.DataFrame(rows)
d.to_csv("revision/out/lhs_summary.csv", index=False)
out = {"n_points": len(d), "base_asr_range": [d.base_asr.min(), d.base_asr.max()],
 "P_inversion": d.inversion.mean(), "P_gap_holds": d.gap_holds.mean(),
 "kendall_suhs_p5_median_min": [d.kendall_suhs.quantile(.05), d.kendall_suhs.median(), d.kendall_suhs.min()],
 "R_arch_median_iqr": [d.R_arch.median(), d.R_arch.quantile(.25), d.R_arch.quantile(.75)],
 "R_det_median_iqr": [d.R_det.median(), d.R_det.quantile(.25), d.R_det.quantile(.75)],
 "R_ml_max": d.R_ml.max(), "top_suhs_counts": d.top_suhs.value_counts().to_dict(),
 "best_single_counts": d.best_single_asr.value_counts().to_dict(),
 "corr_gap_vs_params": {k: stats.spearmanr(d[k], d.R_arch - d.R_det, nan_policy="omit").statistic
     for k in ["w_untrusted","obedience_threshold","fence_discount","datamark_discount","position_recency_bonus","salience_jitter"]}}
Path("revision/out/lhs_summary.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
