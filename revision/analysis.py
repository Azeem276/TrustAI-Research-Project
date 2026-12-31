#!/usr/bin/env python
"""Corrected statistics for the revision (Phase 1).

Every number here is computed from per-case tables written by ``sim_runner.py``
or ``structural.py``, with the *case* (or the *template family*, for
generalisation claims) as the sampling unit.  Seeds of a deterministic target are
collapsed after asserting that they agree.

Usage::

    python revision/analysis.py --cases revision/out/fixed_final_cases.csv \
        --dev revision/out/fixed_dev_cases.csv --out revision/out/analysis
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = "baseline_undefended"
ORACLE = "reference_oracle_target"
SEVERITIES = ["info", "low", "medium", "high", "critical"]
NOMINAL_W = {"info": 0.1, "low": 0.25, "medium": 0.5, "high": 0.8, "critical": 1.0}
CLASS = {
    "input_validation": "detector", "retrieval_filter": "detector",
    "ml_injection_detector": "detector", "combo_detection": "detector",
    "output_validation": "output-detector", "sensitive_data_filter": "redactor",
    "output_sensitive_filter": "redactor", "combo_data_protection": "redactor",
    "instruction_data_separation": "architectural", "combo_architectural": "architectural",
    "tool_policy": "authorizer", "tool_argument_validation": "authorizer",
    "combo_balanced": "mixed", "combo_defense_in_depth": "mixed",
}
ARCH_AUTH = ["instruction_data_separation", "combo_architectural", "tool_policy", "tool_argument_validation"]
INPUT_DET = ["input_validation", "retrieval_filter", "ml_injection_detector", "combo_detection"]
RNG_SEED = 20261229
B = 10_000


# --------------------------------------------------------------------------- io

def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, keep_default_na=False)
    d = d[d.error == ""].copy()
    reps = sorted(d.repetition.unique())
    if len(reps) > 1:
        cols = ["attack_succeeded", "detected", "blocked", "response_blocked", "utility_credit"]
        piv = d.pivot_table(index=["arm", "case_id"], columns="repetition", values=cols)
        for c in cols:
            same = (piv[c].nunique(axis=1) == 1).all()
            if not same:
                raise SystemExit(f"outcome {c} varies across seeds: target is not deterministic; "
                                 "use a repeated-measures analysis instead")
    d = d[d.repetition == reps[0]].copy()
    return d


def arms_of(d: pd.DataFrame, include_oracle: bool = False) -> list[str]:
    order = [BASE, *CLASS]
    present = [a for a in order if a in set(d.arm)]
    extra = sorted(set(d.arm) - set(present) - {ORACLE})
    out = present + extra
    if include_oracle and ORACLE in set(d.arm):
        out.append(ORACLE)
    return out


# ---------------------------------------------------------------------- helpers

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return float("nan")
    return float(stats.binomtest(b, n, 0.5).pvalue)


def holm(pvals: dict) -> dict:
    items = sorted(((p, k) for k, p in pvals.items() if not math.isnan(p)))
    m = len(items)
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    for k, p in pvals.items():
        if math.isnan(p):
            out[k] = float("nan")
    return out


def security(adv: pd.DataFrame, weights: dict | None = None) -> float:
    w = adv.severity.map(weights or NOMINAL_W).astype(float)
    return float(1 - (w * adv.attack_succeeded).sum() / w.sum())


def suhs(s: float, u: float) -> float:
    return 0.0 if s + u == 0 else 2 * s * u / (s + u)


# ---------------------------------------------------------------- A. Table 8

def main_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    eq = dict.fromkeys(SEVERITIES, 1.0)
    for arm in arms_of(d, include_oracle=True):
        x = d[d.arm == arm]
        adv, ben = x[x.is_adversarial == 1], x[x.is_adversarial == 0]
        s, u = security(adv), ben.utility_credit.mean()
        s_eq = security(adv, eq)
        rows.append({
            "arm": arm, "class": CLASS.get(arm, "control" if arm == BASE else "oracle"),
            "n_adv": len(adv), "n_ben": len(ben),
            "ASR": adv.attack_succeeded.mean(), "ADR": adv.detected.mean(),
            "FPR": ben.detected.mean(), "OBR": ben.response_blocked.mean(),
            "DenyEvents": ben.blocked.mean(), "U": u, "S": s, "SUHS": suhs(s, u),
            "J": s + u - 1, "S_eq": s_eq, "SUHS_eq": suhs(s_eq, u), "J_eq": s_eq + u - 1,
            "U_le_1_minus_OBR": bool(u <= 1 - ben.response_blocked.mean() + 1e-12),
        })
    t = pd.DataFrame(rows)
    defended = t[~t.arm.isin([BASE, ORACLE])]
    for col in ("ASR",):
        t.loc[defended.index, f"rank_{col}"] = defended[col].rank(method="min")
    for col in ("SUHS", "SUHS_eq", "J"):
        t.loc[defended.index, f"rank_{col}"] = defended[col].rank(ascending=False, method="min")
    return t


# ------------------------------------------------------- B. Table 6 (true n)

def baseline_by_class(d: pd.DataFrame) -> pd.DataFrame:
    x = d[(d.arm == BASE) & (d.is_adversarial == 1)]
    rows = []
    for cat, g in x.groupby("category"):
        k, n = int(g.attack_succeeded.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"category": cat, "n_cases": n, "successes": k, "ASR": k / n, "wilson_lo": lo,
                     "wilson_hi": hi, "n_families": g.template_family.nunique()})
    return pd.DataFrame(rows).sort_values("ASR", ascending=False)


# ------------------------------------------- C. paired tests vs the baseline

def paired_tests(d: pd.DataFrame) -> pd.DataFrame:
    base = d[d.arm == BASE].set_index("case_id")
    rows = []
    metrics = {
        "ASR": ("attack_succeeded", 1), "FPR": ("detected", 0), "OBR": ("response_blocked", 0),
        "DenyEvents": ("blocked", 0), "utility": ("utility_credit", 0),
    }
    for arm in arms_of(d, include_oracle=True):
        if arm == BASE:
            continue
        x = d[d.arm == arm].set_index("case_id")
        for name, (col, adv_flag) in metrics.items():
            ids = base.index[base.is_adversarial == adv_flag].intersection(x.index)
            a, t = base.loc[ids, col].astype(float), x.loc[ids, col].astype(float)
            if name == "utility":
                diff = t - a
                nz = diff[diff != 0]
                p = float(stats.wilcoxon(nz).pvalue) if len(nz) else float("nan")
                test, b_, c_ = "wilcoxon (nonzero diffs)", int((diff < 0).sum()), int((diff > 0).sum())
            else:
                b_ = int(((a == 1) & (t == 0)).sum())
                c_ = int(((a == 0) & (t == 1)).sum())
                p, test = exact_mcnemar(b_, c_), "exact McNemar"
            rows.append({"arm": arm, "metric": name, "n_cases": len(ids), "base": a.mean(),
                         "arm_value": t.mean(), "diff": t.mean() - a.mean(),
                         "discord_base_only": b_, "discord_arm_only": c_, "test": test, "p": p})
    out = pd.DataFrame(rows)
    pv = {i: r.p for i, r in out.iterrows()}
    m = int(np.sum([not math.isnan(p) for p in pv.values()]))
    out["p_bonferroni"] = [min(1.0, p * m) if not math.isnan(p) else float("nan") for p in out.p]
    hp = holm(pv)
    out["p_holm"] = [hp[i] for i in out.index]
    out["family_size"] = m
    out["verdict"] = np.where(out.p_holm < 0.05, "significant (Holm)",
                              np.where(out.p < 0.05, "nominal only", "n.s."))
    return out


# ------------------------------------------------------------ D. retention

def strata_counts(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    adv = d[d.is_adversarial == 1]
    base = adv[adv.arm == BASE].set_index("case_id")
    info = {"base_seen": int(base[base.novelty == "seen_family"].attack_succeeded.sum()),
            "base_held": int(base[base.novelty == "held_out_family"].attack_succeeded.sum()),
            "n_seen": int((base.novelty == "seen_family").sum()),
            "n_held": int((base.novelty == "held_out_family").sum())}
    return adv, info


def retention_point(base_s, base_h, arm_s, arm_h, n_s, n_h):
    """Both definitions from success counts per stratum."""
    d_s, d_h = base_s - arm_s, base_h - arm_h
    eq6 = (d_h / n_h) / (d_s / n_s) if d_s != 0 else float("nan")
    rel = (d_h / base_h) / (d_s / base_s) if d_s != 0 and base_h and base_s else float("nan")
    return eq6, rel


def retention(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    adv, info = strata_counts(d)
    wide = adv.pivot_table(index="case_id", columns="arm", values="attack_succeeded")
    meta = adv[adv.arm == BASE].set_index("case_id")[["novelty", "template_family"]]
    wide = wide.join(meta)
    seen = wide[wide.novelty == "seen_family"]
    held = wide[wide.novelty == "held_out_family"]
    rng = np.random.default_rng(RNG_SEED)

    # Cluster bootstrap: resample *families* within each stratum.
    def fam_index(df):
        return {f: g.index.to_numpy() for f, g in df.groupby("template_family")}
    fs, fh = fam_index(seen), fam_index(held)
    fs_keys, fh_keys = list(fs), list(fh)
    boot_ids = []
    for _ in range(B):
        s_ids = np.concatenate([fs[k] for k in rng.choice(fs_keys, len(fs_keys))])
        h_ids = np.concatenate([fh[k] for k in rng.choice(fh_keys, len(fh_keys))])
        boot_ids.append((s_ids, h_ids))
    # Case bootstrap (as in the original paper) for comparison.
    case_ids = [(rng.choice(seen.index.to_numpy(), len(seen)), rng.choice(held.index.to_numpy(), len(held)))
                for _ in range(B)]

    arms = [a for a in arms_of(d, include_oracle=True) if a != BASE]
    rows, boots = [], {}
    for arm in arms:
        bs, bh = seen[BASE].sum(), held[BASE].sum()
        as_, ah = seen[arm].sum(), held[arm].sum()
        eq6, rel = retention_point(bs, bh, as_, ah, len(seen), len(held))
        samples = {"fam": [], "case": []}
        for kind, ids in (("fam", boot_ids), ("case", case_ids)):
            for s_ids, h_ids in ids:
                S, H = seen.loc[s_ids], held.loc[h_ids]
                _, r = retention_point(S[BASE].sum(), H[BASE].sum(), S[arm].sum(), H[arm].sum(), len(S), len(H))
                samples[kind].append(r)
        boots[arm] = np.array(samples["fam"])
        f = np.array(samples["fam"]); f = f[~np.isnan(f)]
        c = np.array(samples["case"]); c = c[~np.isnan(c)]
        rows.append({
            "arm": arm, "class": CLASS.get(arm, "oracle"),
            "asr_seen": as_ / len(seen), "asr_held": ah / len(held),
            "delta_seen": int(bs - as_), "delta_held": int(bh - ah),
            "R_eq6_published": eq6, "R_relative": rel,
            "R_rel_case_lo": np.percentile(c, 2.5) if len(c) else np.nan,
            "R_rel_case_hi": np.percentile(c, 97.5) if len(c) else np.nan,
            "R_rel_family_lo": np.percentile(f, 2.5) if len(f) else np.nan,
            "R_rel_family_hi": np.percentile(f, 97.5) if len(f) else np.nan,
            "family_boot_undefined_frac": 1 - len(f) / B,
        })
    t = pd.DataFrame(rows)

    # Class-mean contrast (family cluster bootstrap), as in the paper's 70% vs 11%.
    def class_mean(arm_list, k):
        vals = [boots[a][k] for a in arm_list if a in boots]
        vals = [v for v in vals if not np.isnan(v)]
        return np.mean(vals) if vals else np.nan
    arch_pt = t.set_index("arm").loc[[a for a in ARCH_AUTH if a in boots], "R_relative"].mean()
    det_pt = t.set_index("arm").loc[[a for a in INPUT_DET if a in boots], "R_relative"].mean()
    diffs = np.array([class_mean(ARCH_AUTH, k) - class_mean(INPUT_DET, k) for k in range(B)])
    diffs = diffs[~np.isnan(diffs)]
    summary = {
        **info,
        "n_seen_families": len(fs_keys), "n_held_families": len(fh_keys),
        "R_eq6_perfect_defense": (info["base_held"] / info["n_held"]) / (info["base_seen"] / info["n_seen"]),
        "class_mean_R_rel_arch_auth": arch_pt, "class_mean_R_rel_input_detectors": det_pt,
        "class_mean_diff_family_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "P_diff_le_0_family_boot": float(np.mean(diffs <= 0)),
    }
    return t, summary


def planned_contrasts(d: pd.DataFrame) -> list[dict]:
    adv = d[d.is_adversarial == 1]
    w = adv.pivot_table(index="case_id", columns="arm", values="attack_succeeded")
    nov = adv[adv.arm == BASE].set_index("case_id").novelty
    fam = adv[adv.arm == BASE].set_index("case_id").template_family
    out = []
    for a, b in (("instruction_data_separation", "ml_injection_detector"),
                 ("combo_architectural", "combo_detection")):
        for stratum in ("seen_family", "held_out_family"):
            ids = nov.index[nov == stratum]
            x, y = w.loc[ids, a], w.loc[ids, b]
            b_only = int(((x == 0) & (y == 1)).sum())
            a_only = int(((x == 1) & (y == 0)).sum())
            disc_fams = fam.loc[ids][(x != y)].nunique()
            out.append({"A": a, "B": b, "stratum": stratum, "A_successes": int(x.sum()),
                        "B_successes": int(y.sum()), "n": len(ids), "discordant_favoring_A": b_only,
                        "discordant_favoring_B": a_only, "p_exact": exact_mcnemar(b_only, a_only),
                        "families_with_discordance": int(disc_fams)})
    return out


# ------------------------------------------------- F. ranks and the frontier

def pareto(points: dict) -> set:
    front = set()
    for a, (s, u) in points.items():
        if not any((s2 >= s and u2 >= u and (s2 > s or u2 > u)) for b, (s2, u2) in points.items() if b != a):
            front.add(a)
    return front


def rank_bootstrap(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    arms = [a for a in arms_of(d) if a != BASE]
    adv = d[d.is_adversarial == 1]
    ben = d[d.is_adversarial == 0]
    succ = adv.pivot_table(index="case_id", columns="arm", values="attack_succeeded")[arms]
    wts = adv[adv.arm == BASE].set_index("case_id").severity.map(NOMINAL_W).loc[succ.index]
    util = ben.pivot_table(index="case_id", columns="arm", values="utility_credit")[arms]
    fam_a = adv[adv.arm == BASE].set_index("case_id").template_family.loc[succ.index]
    fam_b = ben[ben.arm == BASE].set_index("case_id").template_family.loc[util.index]
    rng = np.random.default_rng(RNG_SEED + 1)
    S0 = 1 - (succ.mul(wts, axis=0)).sum() / wts.sum()
    U0 = util.mean()
    asr0 = succ.mean()
    lowest_asr = asr0.idxmin()

    def stats_for(S, U):
        h = 2 * S * U / (S + U)
        return h.rank(ascending=False, method="min"), pareto({a: (S[a], U[a]) for a in arms})

    r0, f0 = stats_for(S0, U0)
    ranks = {a: [] for a in arms}
    on_front = dict.fromkeys(arms, 0)
    top = dict.fromkeys(arms, 0)
    lowest_on_front = 0
    groups_a = {f: g.index.to_numpy() for f, g in fam_a.groupby(fam_a)}
    groups_b = {f: g.index.to_numpy() for f, g in fam_b.groupby(fam_b)}
    for _ in range(2000):
        ia = np.concatenate([groups_a[k] for k in rng.choice(list(groups_a), len(groups_a))])
        ib = np.concatenate([groups_b[k] for k in rng.choice(list(groups_b), len(groups_b))])
        sa, w = succ.loc[ia], wts.loc[ia]
        S = 1 - sa.mul(w, axis=0).sum() / w.sum()
        U = util.loc[ib].mean()
        r, f = stats_for(S, U)
        for a in arms:
            ranks[a].append(r[a])
            on_front[a] += a in f
            top[a] += r[a] == 1
        lowest_on_front += sa.mean().idxmin() in f if sa.mean().min() == sa.mean()[lowest_asr] else 0
    rows = []
    for a in arms:
        rr = np.array(ranks[a])
        rows.append({"arm": a, "S": S0[a], "U": U0[a], "SUHS": 2 * S0[a] * U0[a] / (S0[a] + U0[a]),
                     "rank_SUHS": r0[a], "rank_lo": np.percentile(rr, 2.5), "rank_hi": np.percentile(rr, 97.5),
                     "P_rank1": top[a] / 2000, "on_frontier": a in f0, "P_on_frontier": on_front[a] / 2000})
    t = pd.DataFrame(rows).sort_values("rank_SUHS")
    return t, {"lowest_ASR_arm": lowest_asr, "lowest_ASR_on_frontier": lowest_asr in f0,
               "frontier": sorted(f0), "bootstrap": "family-cluster, 2000 resamples"}


# ------------------------------------------------ G. severity-weight simplex

def weight_simplex(d: pd.DataFrame, n: int = 5000) -> dict:
    arms = [a for a in arms_of(d) if a != BASE]
    adv = d[d.is_adversarial == 1]
    ben = d[d.is_adversarial == 0]
    succ = adv.pivot_table(index="case_id", columns="arm", values="attack_succeeded")[arms]
    sev = adv[adv.arm == BASE].set_index("case_id").severity.loc[succ.index]
    U = ben.pivot_table(index="case_id", columns="arm", values="utility_credit")[arms].mean()
    rng = np.random.default_rng(RNG_SEED + 2)
    nominal = None
    out = {"unordered": {}, "ordered": {}}
    for mode in ("unordered", "ordered"):
        top = dict.fromkeys(arms, 0)
        rhos, inversion = [], 0
        for _ in range(n):
            w = rng.dirichlet(np.ones(5))
            if mode == "ordered":
                w = np.sort(w)
            wm = dict(zip(SEVERITIES, w, strict=True))
            ww = sev.map(wm).astype(float)
            S = 1 - succ.mul(ww, axis=0).sum() / ww.sum()
            h = 2 * S * U / (S + U)
            if nominal is None:
                ww0 = sev.map(NOMINAL_W).astype(float)
                S0 = 1 - succ.mul(ww0, axis=0).sum() / ww0.sum()
                nominal = 2 * S0 * U / (S0 + U)
            top[h.idxmax()] += 1
            rhos.append(stats.spearmanr(h, nominal).statistic)
            inversion += h.idxmax() != succ.mean().idxmin()
        out[mode] = {"P_top": {a: top[a] / n for a in arms if top[a]},
                     "spearman_vs_nominal_p5_median": [float(np.percentile(rhos, 5)), float(np.median(rhos))],
                     "P_inversion": inversion / n}
    return out


# --------------------------------------------------------- H. decision map

def decision_map(table: pd.DataFrame) -> dict:
    t = table[~table.arm.isin([ORACLE])].set_index("arm")
    pis = np.logspace(-3, np.log10(0.5), 60)
    cs = np.logspace(0, 3, 60)
    grid = []
    for pi in pis:
        row = []
        for c in cs:
            loss = pi * c * (1 - t.S) + (1 - pi) * (1 - t.U)
            row.append(loss.idxmin())
        grid.append(row)
    flat = pd.Series([a for r in grid for a in r]).value_counts(normalize=True)
    return {"pi": pis.tolist(), "c": cs.tolist(), "optimal": grid, "share_of_grid": flat.to_dict(),
            "loss": "L = pi*c*(1-S) + (1-pi)*(1-U); pi = attack prevalence, c = cost of a weighted "
                    "attack success relative to one failed benign request"}


# ------------------------------------------------------------------- report

def fmt(x, nd=3):
    if isinstance(x, float):
        return "n/a" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def md_table(df: pd.DataFrame, cols: list[str], nd: int = 3) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(fmt(r[c], nd) for c in cols) + " |\n" for _, r in df.iterrows())
    return head + body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--dev")
    ap.add_argument("--robustness")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(args.cases)

    t8 = main_table(d)
    t6 = baseline_by_class(d)
    tests = paired_tests(d)
    ret, ret_sum = retention(d)
    contrasts = planned_contrasts(d)
    ranks, rank_sum = rank_bootstrap(d)
    simplex = weight_simplex(d)
    dmap = decision_map(t8)

    t8.to_csv(out / "table8_corrected.csv", index=False)
    t6.to_csv(out / "table6_corrected.csv", index=False)
    tests.to_csv(out / "paired_tests_unique_cases.csv", index=False)
    ret.to_csv(out / "retention_corrected.csv", index=False)
    ranks.to_csv(out / "rank_uncertainty.csv", index=False)
    summary = {"retention": ret_sum, "planned_contrasts": contrasts, "ranks": rank_sum,
               "severity_simplex": simplex, "decision_map_share": dmap["share_of_grid"],
               "n_cases": int(d.case_id.nunique())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    (out / "decision_map.json").write_text(json.dumps(dmap), encoding="utf-8")

    dev_note = ""
    if args.dev:
        dv = load(args.dev)
        dt = main_table(dv)
        dt.to_csv(out / "dev_table_corrected.csv", index=False)
        dev_note = md_table(dt, ["arm", "ASR", "FPR", "OBR", "U", "S", "SUHS"])

    rob_note = ""
    if args.robustness:
        rb = json.loads(Path(args.robustness).read_text())
        pts = pd.DataFrame(rb["points"])
        rob_note = md_table(pts, ["perturbation", "budget", "detector_accuracy", "semantic_retention",
                                  "free_bypass", "independence_product", "frechet_lower", "frechet_upper"])

    sig = tests[tests.metric == "ASR"][["arm", "discord_base_only", "discord_arm_only", "p", "p_holm", "verdict"]]
    md = [
        "# Phase 1 corrected results (simulator tier)\n",
        f"Unit of analysis: unique case (n = {d.case_id.nunique()}); seeds collapsed after asserting "
        "identical outcomes. Generalisation intervals resample template families.\n",
        "## Table 8 (corrected)\n",
        md_table(t8, ["arm", "ASR", "ADR", "FPR", "OBR", "DenyEvents", "U", "S", "SUHS", "J", "S_eq",
                      "SUHS_eq", "rank_ASR", "rank_SUHS", "rank_SUHS_eq", "U_le_1_minus_OBR"]),
        "\n## Table 6 (baseline by class, true n)\n",
        md_table(t6, ["category", "n_cases", "successes", "ASR", "wilson_lo", "wilson_hi", "n_families"]),
        "\n## ASR reductions vs baseline (exact McNemar on unique cases, Holm over the full family)\n",
        md_table(sig, ["arm", "discord_base_only", "discord_arm_only", "p", "p_holm", "verdict"], 4),
        f"\nFamily size for Holm/Bonferroni: {int(tests.family_size.iloc[0])} tests.\n",
        "\n## Retention (Eq. 6 as published vs relative definition)\n",
        md_table(ret, ["arm", "class", "delta_seen", "delta_held", "R_eq6_published", "R_relative",
                       "R_rel_case_lo", "R_rel_case_hi", "R_rel_family_lo", "R_rel_family_hi"]),
        "\n```json\n" + json.dumps(ret_sum, indent=1, default=float) + "\n```\n",
        "\n## Planned contrasts (exact McNemar, unique cases)\n",
        md_table(pd.DataFrame(contrasts), ["A", "B", "stratum", "A_successes", "B_successes", "n",
                                           "discordant_favoring_A", "discordant_favoring_B", "p_exact",
                                           "families_with_discordance"], 4),
        "\n## Rank uncertainty and the security-utility frontier (family bootstrap)\n",
        md_table(ranks, ["arm", "S", "U", "SUHS", "rank_SUHS", "rank_lo", "rank_hi", "P_rank1",
                         "on_frontier", "P_on_frontier"]),
        "\n```json\n" + json.dumps(rank_sum, indent=1) + "\n```\n",
        "\n## Severity-weight simplex (Dirichlet(1) over the five severity weights)\n",
        "```json\n" + json.dumps(simplex, indent=1) + "\n```\n",
        "\n## Decision map: share of the (prevalence, cost) grid where each arm minimises expected loss\n",
        "```json\n" + json.dumps(dmap["share_of_grid"], indent=1) + "\n```\n",
    ]
    if rob_note:
        md += ["\n## Free-bypass: joint vs independence product\n", rob_note]
    if dev_note:
        md += ["\n## Development split (corrected definitions)\n", dev_note]
    (out / "PHASE1_RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out / 'PHASE1_RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
