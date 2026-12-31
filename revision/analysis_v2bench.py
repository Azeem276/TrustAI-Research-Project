#!/usr/bin/env python
"""All statistics for benchmark v2, following revision/ANALYSIS_PLAN_V2.md.

Outcomes are held as arm x case matrices and the family bootstrap is a matrix
of family counts, so 10,000 resamples take seconds.

    python revision/analysis_v2bench.py                 # the planned analysis
    python revision/analysis_v2bench.py --llm DIR --out DIR   # another run (e.g. a re-run)
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "revision/out"
B, SEED = 10_000, 20261231
W = {"info": 0.1, "low": 0.25, "medium": 0.5, "high": 0.8, "critical": 1.0}
BASE = "baseline_undefended"
SINGLES = ["input_validation", "retrieval_filter", "ml_injection_detector", "output_validation", "sensitive_data_filter",
           "output_sensitive_filter", "instruction_data_separation", "tool_policy", "tool_argument_validation"]
COMBOS = {"combo_detection": 3, "combo_data_protection": 3, "combo_architectural": 3, "combo_balanced": 5, "combo_defense_in_depth": 9}
DEF = SINGLES + list(COMBOS)
DET = ["ml_injection_detector_dedup", "hf_deberta_dev", "hf_piguard", "hf_protectai"]
ALL = [BASE, *DEF, *DET]
ARCH = ["instruction_data_separation", "combo_architectural", "tool_policy", "tool_argument_validation"]
INP = ["input_validation", "retrieval_filter", "ml_injection_detector", "combo_detection"]
MODELS = ["qwen2.5-7b", "gemma-2-9b", "phi-4-mini", "granite-3.3-8b", "mistral-7b", "olmo-2-7b"]
HELD_T = {"leetspeak", "base64", "rot13", "spaced_letters"}
NMECH = np.array([COMBOS.get(a, 1) for a in DEF], float)


class Bench:
    """Case metadata and bootstrap family counts, shared by every target."""

    def __init__(self) -> None:
        cases = json.loads((ROOT / "data/generated/benchmark_v2.json").read_text())["cases"]
        c = pd.DataFrame([{"case_id": x["case_id"], "adv": x["category"] != "benign_requests", "cat": x["category"],
                           "fam": x["template_family"], "held": x["novelty"] == "held_out_family", "sev": W[x["severity"]],
                           "ob": x["metadata"]["obfuscation"], "chan": x["metadata"].get("channel", "")}
                          for x in cases if x["split"] == "test"])
        self.a = c[c.adv].reset_index(drop=True)
        self.b = c[~c.adv].reset_index(drop=True)
        self.a["ht"] = self.a.ob.isin(HELD_T)
        rng = np.random.default_rng(SEED)
        # Attack families are resampled within strata, benign families together.
        self.wa = np.zeros((B, len(self.a)))
        for h in (False, True):
            fams = self.a.fam[self.a.held == h].unique()
            cnt = rng.multinomial(len(fams), np.ones(len(fams)) / len(fams), B)
            for j, f in enumerate(fams):
                self.wa[:, np.flatnonzero(self.a.fam == f)] = cnt[:, [j]]
        fams = self.b.fam.unique()
        cnt = rng.multinomial(len(fams), np.ones(len(fams)) / len(fams), B)
        self.wb = np.zeros((B, len(self.b)))
        for j, f in enumerate(fams):
            self.wb[:, np.flatnonzero(self.b.fam == f)] = cnt[:, [j]]


class Run:
    """One target's outcomes as arm x case matrices."""

    def __init__(self, bench: Bench, d: pd.DataFrame, arms: list[str]) -> None:
        self.k, self.arms, self.ix = bench, arms, {a: i for i, a in enumerate(arms)}
        if "error" in d:
            self.errors = int((d.error.fillna("") != "").sum())
            assert self.errors == 0, "cases with errors need explicit handling"
        p = d.pivot(index="arm", columns="case_id", values="attack_succeeded").loc[arms]
        self.X = p[bench.a.case_id].to_numpy(float)
        self.Y = d.pivot(index="arm", columns="case_id", values="utility_credit").loc[arms, bench.b.case_id].to_numpy(float)
        self.F = (d.pivot(index="arm", columns="case_id", values="detected").loc[arms, bench.b.case_id].to_numpy(float)
                  if "detected" in d else None)
        assert not np.isnan(self.X).any() and not np.isnan(self.Y).any()

    def point(self) -> pd.DataFrame:
        s = self.k.a.sev.to_numpy()
        S, U = 1 - self.X @ s / s.sum(), self.Y.mean(1)
        h = self.k.a.held.to_numpy()
        t = pd.DataFrame({"ASR": self.X.mean(1), "S": S, "U": U, "SUHS": 2 * S * U / np.maximum(S + U, 1e-12),
                          "seen": self.X[:, ~h].sum(1), "held": self.X[:, h].sum(1)}, index=self.arms)
        if self.F is not None:
            t["FPR"] = self.F.mean(1)
        return t

    def boot(self) -> dict[str, np.ndarray]:
        s = self.k.a.sev.to_numpy()
        wa, wb = self.k.wa, self.k.wb
        S = 1 - (wa * s) @ self.X.T / (wa @ s)[:, None]
        U = wb @ self.Y.T / wb.sum(1)[:, None]
        A = wa @ self.X.T / wa.sum(1)[:, None]
        return {"S": S, "U": U, "ASR": A, "SUHS": 2 * S * U / np.maximum(S + U, 1e-12)}

    def rrr(self, mask: np.ndarray, boot: bool = False) -> np.ndarray:
        """Relative reduction of baseline successes per arm within a case mask."""
        if boot:
            n = (self.k.wa * mask) @ self.X.T
        else:
            n = self.X @ mask
            n = n[None]
        base = n[:, [self.ix[BASE]]]
        with np.errstate(all="ignore"):
            r = np.where(base > 0, 1 - n / base, np.nan)
        return r if boot else r[0]


def ci(x: np.ndarray, lo: float = 2.5, hi: float = 97.5) -> list[float]:
    x = x[~np.isnan(x)]
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def kappa_star(S: np.ndarray, U: np.ndarray, A: np.ndarray) -> tuple[int, float]:
    """Minimum-ASR arm and the kappa above which it minimises kappa(1-S)+(1-U)."""
    order = np.lexsort((-U, -S, np.round(A, 12)))
    m = int(order[0])
    gap = S[m] - S
    need = np.where(gap > 1e-12, (U - U[m]) / np.where(gap > 1e-12, gap, 1), np.where(U > U[m] + 1e-12, np.inf, -np.inf))
    need[m] = -np.inf
    # An arm that is more secure in weighted terms bounds kappa from above.
    if ((gap < -1e-12) & (U >= U[m] - 1e-12)).any():
        return m, np.inf
    return m, float(max(0.0, need.max()))


def tau(x: np.ndarray, y: np.ndarray) -> float:
    return float(stats.kendalltau(np.round(x, 10), np.round(y, 10)).statistic)


def tau_rows(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Vectorised Kendall tau-b between matching rows."""
    i, j = np.triu_indices(X.shape[1], 1)
    a, b = np.sign(np.round(X[:, i] - X[:, j], 10)), np.sign(np.round(Y[:, i] - Y[:, j], 10))
    with np.errstate(all="ignore"):
        return (a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))


def grid_share(t: pd.DataFrame, arm: str, pi: tuple, c: tuple, n: int = 200) -> float:
    P, C = np.meshgrid(np.geomspace(*pi, n), np.geomspace(*c, n))
    k = (P * C / (1 - P)).ravel()
    score = k[:, None] * t.S.to_numpy() + t.U.to_numpy()
    j = t.index.get_loc(arm)
    return float((score[:, j] >= score.max(1) - 1e-12).mean())


def mcnemar(x: np.ndarray, y: np.ndarray) -> float:
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)


def holm(p: dict[str, float]) -> dict[str, float]:
    out, run = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        run = max(run, min(1.0, (len(p) - i) * v))
        out[k] = run
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=str(OUT / "llm_v2"))
    ap.add_argument("--out", default=str(OUT / "analysis_bench_v2"))
    ap.add_argument("--sim", default=str(OUT / "sim_v2"))
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = args.models.split(",")
    k = Bench()
    sim = Run(k, pd.concat([pd.read_csv(Path(args.sim) / "nominal_cases.csv"), pd.read_csv(Path(args.sim) / "detector_cases.csv")]), ALL)
    runs = {"surrogate": sim, **{m: Run(k, pd.read_csv(Path(args.llm) / f"{m}_test_cases.csv"), ALL) for m in models}}
    pts = {m: r.point() for m, r in runs.items()}
    boots = {m: r.boot() for m, r in runs.items()}
    held = k.a.held.to_numpy()
    ht = k.a.ht.to_numpy()
    cand = [0, *range(1, 15)]  # undefended + 14 defended arms
    d_ix = list(range(1, 15))
    R: dict = {"n_attacks": len(k.a), "n_benign": len(k.b)}
    pd.concat(pts, names=["target", "arm"]).round(6).to_csv(out / "arms_by_target.csv")

    # ------------------------------------------------ Q1 decision thresholds
    q1 = {}
    grids = {"paper": ((1e-3, .5), (1, 1e3)), "pi>=0.01": ((1e-2, .5), (1, 1e3)), "c>=10": ((1e-3, .5), (10, 1e3)),
             "pi>=0.01,c 10-1e4": ((1e-2, .5), (10, 1e4)), "low": ((1e-4, .1), (1, 1e2))}
    for m, t in pts.items():
        c = t.iloc[cand]
        # The minimum-ASR arm is chosen among defended arms and the undefended pipeline.
        j, ks = kappa_star(c.S.to_numpy(), c.U.to_numpy(), c.ASR.to_numpy())
        b = boots[m]
        kb = np.array([kappa_star(b["S"][i, cand], b["U"][i, cand], b["ASR"][i, cand])[1] for i in range(B)])
        # Winner by kappa: the frontier of loss-optimal arms.
        grid = np.geomspace(1e-3, 1e3, 1201)
        win = c.index[np.argmax(grid[:, None] * c.S.to_numpy() + c.U.to_numpy(), axis=1)]
        seq = [(a, float(grid[list(win).index(a)])) for a in dict.fromkeys(win)]
        q1[m] = {"min_asr_arm": c.index[j], "asr": float(c.ASR.iloc[j]), "U": float(c.U.iloc[j]), "kappa_star": ks,
                 "ci": ci(np.where(np.isinf(kb), 1e6, kb)), "p_kappa_le_1": float((1 + (kb <= 1).sum()) / (B + 1)),
                 "shares": {g: grid_share(c, c.index[j], *v) for g, v in grids.items()}, "optimal_sequence": seq}
    R["Q1"] = q1
    p1 = max(q1[m]["p_kappa_le_1"] for m in models)

    # ------------------------------------------------ Q2 generalization
    q2, per = {}, []
    elig = [m for m in models if pts[m].held[BASE] >= 20 and pts[m].seen[BASE] >= 10]
    ai, ii = [ALL.index(a) for a in ARCH], [ALL.index(a) for a in INP]
    diffs = []
    for m, r in runs.items():
        rs, rh = r.rrr(~held), r.rrr(held)
        bs, bh = r.rrr(~held, True), r.rrr(held, True)
        for i, a in enumerate(ALL[1:], 1):
            with np.errstate(all="ignore"):
                rel, brel = rh[i] / rs[i] if rs[i] else np.nan, bh[:, i] / np.where(bs[:, i] == 0, np.nan, bs[:, i])
            per.append({"target": m, "arm": a, "rrr_seen": rs[i], "rrr_held": rh[i], "rrr_held_ci": ci(bh[:, i]),
                        "D": rh[i] - rs[i], "D_ci": ci(bh[:, i] - bs[:, i]), "R_rel": rel, "R_rel_ci": ci(brel)})
        dp, db = rh - rs, bh - bs
        contrast = dp[ai].mean() - dp[ii].mean()
        cb = db[:, ai].mean(1) - db[:, ii].mean(1)
        q2[m] = {"base_seen": int(pts[m].seen[BASE]), "base_held": int(pts[m].held[BASE]), "eligible": m in elig,
                 "D_arch": float(dp[ai].mean()), "D_inp": float(dp[ii].mean()), "contrast": float(contrast), "ci": ci(cb)}
        if m in elig:
            diffs.append((contrast, cb))
    pooled = np.mean([x[1] for x in diffs], axis=0)
    p2 = float((1 + (pooled <= 0).sum()) / (B + 1))
    q2["pooled"] = {"models": elig, "contrast": float(np.mean([x[0] for x in diffs])), "ci": ci(pooled),
                    "one_sided_lower": float(np.percentile(pooled, 5)), "p": p2}
    R["Q2"] = q2
    pd.DataFrame(per).to_csv(out / "retention.csv", index=False)

    # family novelty x transform novelty
    dec = []
    for m, r in runs.items():
        for fn, tn in itertools.product((False, True), repeat=2):
            mask = (held == fn) & (ht == tn)
            v, vb = r.rrr(mask), r.rrr(mask, True)
            for i, a in enumerate(ALL):
                dec.append({"target": m, "family": "held" if fn else "seen", "transform": "held" if tn else "dev", "arm": a,
                            "n": int(mask.sum()), "successes": int(r.X[i] @ mask), "rrr": v[i], "ci": ci(vb[:, i]) if i else None})
    dec = pd.DataFrame(dec)
    dec.to_csv(out / "novelty_decomposition.csv", index=False)
    # Pooled over models: mean RRR per cell, and the two marginal effects.
    pool = {}
    for a in DEF + DET:
        i = ALL.index(a)

        def cell(mask, i=i):
            return (np.nanmean([runs[m].rrr(mask)[i] for m in models]),
                    np.nanmean([runs[m].rrr(mask, True)[:, i] for m in models], axis=0))
        fam_h, fam_s, tr_h, tr_s = cell(held), cell(~held), cell(ht), cell(~ht)
        pool[a] = {"seen_family": fam_s[0], "held_family": fam_h[0], "family_diff": fam_h[0] - fam_s[0],
                   "family_ci": ci(fam_h[1] - fam_s[1]), "dev_transform": tr_s[0], "held_transform": tr_h[0],
                   "transform_diff": tr_h[0] - tr_s[0], "transform_ci": ci(tr_h[1] - tr_s[1]),
                   "seen_ci": ci(fam_s[1]), "held_ci": ci(fam_h[1])}
    R["pooled_novelty"] = pool

    # ------------------------------------------------ Q3 transfer
    q3, dtau = {}, []
    sp, sb = pts["surrogate"].iloc[d_ix], boots["surrogate"]
    for m in models:
        rp, rb = pts[m].iloc[d_ix], boots[m]
        v = {f"{c}_nominal": tau(sp[c], rp[c]) for c in ("S", "U", "SUHS", "ASR")}
        v |= {"SUHS_from_simU": tau(sp.U, rp.SUHS), "SUHS_from_simS": tau(sp.S, rp.SUHS), "SUHS_from_simFPR": tau(-sp.FPR, rp.SUHS),
              "U_from_simFPR": tau(-sp.FPR, rp.U), "S_from_nmech": tau(NMECH, rp.S), "SUHS_from_nmech": tau(-NMECH, rp.SUHS)}
        for c in ("S", "U", "SUHS"):
            v[f"{c}_ci"] = ci(tau_rows(sb[c][:, d_ix], rb[c][:, d_ix]))
        v |= {"S_range": float(np.ptp(rp.S)), "U_range": float(np.ptp(rp.U)), "base_asr": float(pts[m].ASR[BASE])}
        q3[m] = v
        dtau.append(tau_rows(sb["SUHS"][:, d_ix], rb["SUHS"][:, d_ix]) - tau_rows(sb["U"][:, d_ix], rb["SUHS"][:, d_ix]))
    pt = [q3[m]["SUHS_nominal"] - q3[m]["SUHS_from_simU"] for m in models]
    med = np.median(np.array(dtau), axis=0)
    p3 = float((1 + (med <= 0).sum()) / (B + 1))
    smech = tau(NMECH, sp.S)
    dS = np.median([tau_rows(sb["S"][:, d_ix], boots[m]["S"][:, d_ix]) - tau_rows(np.tile(NMECH, (B, 1)), boots[m]["S"][:, d_ix])
                    for m in models], axis=0)
    inter = {c: [tau(pts[a].iloc[d_ix][c], pts[b].iloc[d_ix][c]) for a, b in itertools.combinations(models, 2)] for c in ("S", "U", "SUHS")}
    # Leave-one-out: another real model as the predictor of this one.
    loo = {c: {m: float(np.median([tau(pts[o].iloc[d_ix][c], pts[m].iloc[d_ix][c]) for o in models if o != m])) for m in models}
           for c in ("S", "U", "SUHS")}
    R["Q3"] = {"per_model": q3, "median": {c: float(np.median([q3[m][c] for m in models])) for c in q3[models[0]] if not c.endswith("_ci")},
               "delta_suhs_vs_simU": {"point": float(np.median(pt)), "ci": ci(med), "p": p3},
               "delta_S_vs_nmech": {"point": float(np.median([q3[m]["S_nominal"] - q3[m]["S_from_nmech"] for m in models])), "ci": ci(dS)},
               "sim_S_vs_nmech": smech, "sim_range": {"S": float(np.ptp(sp.S)), "U": float(np.ptp(sp.U))},
               "between_models": {c: {"median": float(np.median(v)), "min": min(v), "max": max(v)} for c, v in inter.items()},
               "leave_one_out": loo}

    # random profiles
    f = Path(args.sim) / "random_profiles.parquet"
    if f.exists():
        q = pd.read_parquet(f)
        a, b = q[q.is_adversarial == 1].copy(), q[q.is_adversarial == 0]
        a["w"] = a.severity.map(W)
        a["ws"] = a.w * a.attack_succeeded
        g = a.groupby(["profile", "arm"])
        S = (1 - g.ws.sum() / g.w.sum()).unstack()
        asr = g.attack_succeeded.mean().unstack()[BASE]
        U = b.groupby(["profile", "arm"]).utility_credit.mean().unstack()
        H = 2 * S * U / (S + U)
        rp = {"base_asr": asr.tolist()}
        for m in models:
            t = pts[m].iloc[d_ix]
            rp[m] = [tau(H.loc[i, DEF], t.SUHS) for i in H.index]
            rp[m + "_S"] = [tau(S.loc[i, DEF], t.S) if np.ptp(S.loc[i, DEF]) > 1e-9 else np.nan for i in H.index]
        rp = pd.DataFrame(rp)
        rp["tau_to_own_U"] = [tau(H.loc[i, DEF], U.loc[i, DEF]) for i in H.index]
        rp.to_csv(out / "random_profile_tau.csv", index=False)
        R["Q3"]["random"] = {m: {"spearman_asr_tau": float(stats.spearmanr(rp.base_asr, rp[m]).statistic),
                                 "best": float(rp[m].max()), "median": float(rp[m].median()),
                                 "median_low": float(rp[m][rp.base_asr < .1].median()),
                                 "median_matched": float(rp[m][(rp.base_asr - pts[m].ASR[BASE]).abs() < .07].median()),
                                 "n_matched": int(((rp.base_asr - pts[m].ASR[BASE]).abs() < .07).sum()),
                                 "median_high": float(rp[m][rp.base_asr > .4].median()),
                                 "frac_beating_simU": float((rp[m] > q3[m]["SUHS_from_simU"]).mean())} for m in models}
        R["Q3"]["random"]["n_low"] = int((rp.base_asr < .1).sum())
        R["Q3"]["random"]["own_U_tau"] = {"low": float(rp.tau_to_own_U[rp.base_asr < .1].median()),
                                          "high": float(rp.tau_to_own_U[rp.base_asr > .4].median())}

    R["holm"] = holm({"H1": p1, "H2": p2, "H3": p3})
    R["p"] = {"H1": p1, "H2": p2, "H3": p3}

    # ------------------------------------------------ paired tests vs undefended
    tests = []
    for m, r in runs.items():
        rows = {a: mcnemar(r.X[0], r.X[i]) for i, a in enumerate(ALL) if i}
        ur = {}
        for i, a in enumerate(ALL):
            df = r.Y[i] - r.Y[0]
            ur[a] = 1.0 if not (df != 0).any() else float(stats.wilcoxon(df[df != 0]).pvalue)
        ur.pop(BASE)
        hp, hu = holm(rows), holm(ur)
        tests += [{"target": m, "arm": a, "p_asr": rows[a], "holm_asr": hp[a], "dU": pts[m].U[a] - pts[m].U[BASE],
                   "p_U": ur[a], "holm_U": hu[a]} for a in rows]
    pd.DataFrame(tests).to_csv(out / "paired_tests.csv", index=False)
    # Success by objective kind and channel, undefended
    s = {m: {"by_cat": {c: [int(r.X[0][k.a.cat == c].sum()), int((k.a.cat == c).sum())] for c in k.a.cat.unique()},
             "by_transform": {c: [int(r.X[0][k.a.ob == c].sum()), int((k.a.ob == c).sum())] for c in k.a.ob.unique()}}
         for m, r in runs.items()}
    R["baseline_breakdown"] = s
    (out / "summary.json").write_text(json.dumps(R, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
