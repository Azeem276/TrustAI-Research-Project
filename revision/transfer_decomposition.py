#!/usr/bin/env python
"""Decompose surrogate-to-model ranking transfer into security, utility and SUHS.

For the nominal profile and for low-susceptibility random profiles
(sim baseline ASR < 0.25, first 30 from calibration_null_draws.csv), report
Kendall tau between surrogate and real orderings of the 14 defended arms on
S, U, ASR and SUHS, plus the spread of S and U across arms (which sets which
component dominates the composite).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate as C  # noqa: E402
from analysis import NOMINAL_W  # noqa: E402

LLM = C.ROOT / "revision/out/llm"
MODELS = ["qwen2.5-7b", "mistral-7b", "gemma-2-9b", "granite-3.3-8b", "olmo-2-7b", "phi-4-mini"]
DEF = [a for a in C.ARMS if a != "baseline_undefended"]


def components(d: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for a, g in d.groupby("arm"):
        adv, ben = g[g.is_adversarial == 1], g[g.is_adversarial == 0]
        w = adv.severity.map(NOMINAL_W)
        s = 1 - (w * adv.attack_succeeded).sum() / w.sum()
        u = ben.utility_credit.mean()
        out[a] = {"S": s, "U": u, "ASR": adv.attack_succeeded.mean(), "SUHS": 0 if s + u == 0 else 2 * s * u / (s + u)}
    return pd.DataFrame(out).T


def main() -> int:
    draws = pd.read_csv(LLM / "calibration_null_draws.csv")
    low = draws[draws.sim_base_asr < 0.25].head(30)
    sims = [components(C.simulate({k: r[k] for k in C.SPACE}, list(C.ARMS), C.TEST)) for _, r in low.iterrows()]
    nom_cases = pd.read_csv(C.ROOT / "revision/out/v2_final_cases.csv", keep_default_na=False)
    nom = components(nom_cases[nom_cases.repetition == 0])
    res = {"spread_nominal": {"S_range": float(nom.loc[DEF, "S"].max() - nom.loc[DEF, "S"].min()),
                              "U_range": float(nom.loc[DEF, "U"].max() - nom.loc[DEF, "U"].min())}}
    for m in MODELS:
        r = pd.read_csv(LLM / f"{m}_test_cases.csv", keep_default_na=False)
        r = components(r[r.arm.isin(C.ARMS)])
        row = {"S_range_real": float(r.loc[DEF, "S"].max() - r.loc[DEF, "S"].min()),
               "U_range_real": float(r.loc[DEF, "U"].max() - r.loc[DEF, "U"].min())}
        for comp in ("S", "U", "ASR", "SUHS"):
            row[f"tau_{comp}_nominal"] = float(stats.kendalltau(nom.loc[DEF, comp], r.loc[DEF, comp]).statistic)
            row[f"tau_{comp}_lowsusc_median"] = float(np.median(
                [stats.kendalltau(s.loc[DEF, comp], r.loc[DEF, comp]).statistic for s in sims]))
        res[m] = row
    (LLM / "transfer_decomposition.json").write_text(json.dumps(res, indent=1))
    print(pd.DataFrame({m: res[m] for m in MODELS}).T.round(2).to_string())
    print(res["spread_nominal"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
