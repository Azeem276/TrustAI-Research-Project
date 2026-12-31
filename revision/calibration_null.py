#!/usr/bin/env python
"""Is calibration model-specific, or does any low-susceptibility profile transfer?

Simulates N random profiles from the calibration box once (dev: 2 calibration
arms; test: all 15 arms). For each real model it reports:
  * the distribution of test-split Kendall tau over random profiles;
  * the percentile of the fitted profile in that distribution;
  * Spearman correlation between dev-split agreement and test-split tau
    across profiles (does a better dev fit predict better transfer?);
  * tau of the single profile that maximises *pooled* dev agreement over the
    other five models (leave-one-model-out).
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate as C  # noqa: E402

LLM = C.ROOT / "revision/out/llm"
MODELS = ["qwen2.5-7b", "mistral-7b", "gemma-2-9b", "granite-3.3-8b", "olmo-2-7b", "phi-4-mini"]


def run_profile(p):
    dev = C.simulate(p, C.CAL_ARMS, C.DEV)
    test = C.simulate(p, list(C.ARMS), C.TEST)
    return p, dev, test


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    rng = np.random.default_rng(2027)
    points = [{k: float(rng.uniform(*v)) for k, v in C.SPACE.items()} for _ in range(n)]
    with ProcessPoolExecutor(max_workers=14) as ex:
        sims = list(ex.map(run_profile, points, chunksize=2))
    defended = [a for a in C.ARMS if a != "baseline_undefended"]
    reals = {}
    for m in MODELS:
        dv = pd.read_csv(LLM / f"{m}_dev_cases.csv", keep_default_na=False)
        ts = pd.read_csv(LLM / f"{m}_test_cases.csv", keep_default_na=False)
        reals[m] = (dv[(dv.error == "") & (dv.repetition == 0)], ts[(ts.error == "") & (ts.repetition == 0)])
    dev_score = {m: [C.agreement(d, reals[m][0]) for _, d, _ in sims] for m in MODELS}
    tau = {}
    for m in MODELS:
        r = C.suhs_by_arm(reals[m][1][reals[m][1].arm.isin(C.ARMS)])[defended]
        tau[m] = [stats.kendalltau(C.suhs_by_arm(t)[defended], r).statistic for _, _, t in sims]
    out = {}
    for m in MODELS:
        fit = json.loads((LLM / f"{m}_calibration.json").read_text())["kendall_suhs_fitted_vs_real"]
        t = np.array(tau[m]); d = np.array(dev_score[m])
        others = [o for o in MODELS if o != m]
        pooled = np.mean([dev_score[o] for o in others], axis=0)
        loo = t[int(np.argmax(pooled))]
        out[m] = {"tau_random_median": float(np.nanmedian(t)), "tau_random_p90": float(np.nanpercentile(t, 90)),
                  "tau_fitted": fit, "fitted_percentile": float(np.mean(t <= fit)),
                  "spearman_devfit_vs_testtau": float(stats.spearmanr(d, t, nan_policy="omit").statistic),
                  "tau_leave_one_model_out": float(loo), "tau_own_best_in_sample": float(t[int(np.argmax(d))]),
                  "frac_random_tau_positive": float(np.nanmean(t > 0)),
                  "tau_random_p10": float(np.nanpercentile(t, 10)),
                  "tau_nominal": json.loads((LLM / f"{m}_calibration.json").read_text())["kendall_suhs_nominal_vs_real"],
                  "frac_random_beating_nominal": float(np.nanmean(t > json.loads((LLM / f"{m}_calibration.json").read_text())["kendall_suhs_nominal_vs_real"]))}
    (LLM / "calibration_null.json").write_text(json.dumps(out, indent=1))
    base_asr = [float(t[(t.arm == "baseline_undefended") & (t.is_adversarial == 1)].attack_succeeded.mean()) for _, _, t in sims]
    draws = pd.DataFrame({m: tau[m] for m in MODELS}).assign(**{f"dev_{m}": dev_score[m] for m in MODELS})
    draws["sim_base_asr"] = base_asr
    for k in C.SPACE:
        draws[k] = [p[k] for p, _, _ in sims]
    draws.to_csv(LLM / "calibration_null_draws.csv", index=False)
    print("Spearman(sim baseline ASR, tau):", {m: round(float(stats.spearmanr(base_asr, tau[m], nan_policy="omit").statistic), 2) for m in MODELS})
    for lo, hi in ((0, 0.1), (0.1, 0.25), (0.25, 0.4), (0.4, 0.6)):
        sel = [(lo <= b < hi) for b in base_asr]
        if sum(sel):
            print(f"sim base ASR in [{lo},{hi}): n={sum(sel)}", {m: round(float(np.nanmedian(np.array(tau[m])[sel])), 2) for m in MODELS})
    print(pd.DataFrame(out).T.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
