#!/usr/bin/env python
"""Figures for the revised manuscript (vector PDF + PNG preview)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "revision/out/figures"
OUT.mkdir(parents=True, exist_ok=True)
A = ROOT / "revision/out/analysis_v2"
# Okabe-Ito, colour-blind safe; one colour per control class.
CLS = {"detector": "#D55E00", "output-detector": "#E69F00", "redactor": "#009E73",
       "architectural": "#0072B2", "authorizer": "#56B4E9", "mixed": "#CC79A7", "oracle": "#999999"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def retention_forest(path=A / "retention_corrected.csv", name="fig_retention_forest", title=None):
    r = pd.read_csv(path)
    r = r.sort_values("R_relative")
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    y = np.arange(len(r))
    for i, row in enumerate(r.itertuples()):
        c = CLS.get(row._2 if hasattr(row, "_2") else row[2], "#333")
    for i, (_, row) in enumerate(r.iterrows()):
        c = CLS.get(row["class"], "#333")
        lo, hi = row["R_rel_family_lo"], min(row["R_rel_family_hi"], 3.2)
        ax.plot([lo, hi], [i, i], color=c, lw=1.4)
        ax.plot(row["R_relative"], i, "o", color=c, ms=4)
        if row["R_rel_family_hi"] > 3.2:
            ax.annotate("", xy=(3.3, i), xytext=(3.15, i), arrowprops=dict(arrowstyle="->", color=c, lw=1))
    ax.axvline(1, ls="--", color="k", lw=0.8)
    ax.axvline(0, color="k", lw=0.4)
    ax.set_yticks(y, [a.replace("_", " ") for a in r.arm])
    ax.set_xlim(-0.2, 3.35)
    ax.set_xlabel("Relative retention $R_{rel}$ (1 = full retention)\n95% family-cluster bootstrap")
    if title:
        ax.set_title(title)
    handles = [plt.Line2D([], [], color=v, marker="o", lw=1.4, label=k) for k, v in CLS.items()
               if k in set(r["class"])]
    ax.legend(handles=handles, fontsize=6, frameon=False, loc="lower right")
    save(fig, name)


def decision_map(path=A / "decision_map.json", name="fig_decision_map"):
    d = json.loads(Path(path).read_text())
    arms = sorted({a for row in d["optimal"] for a in row})
    idx = {a: i for i, a in enumerate(arms)}
    grid = np.array([[idx[a] for a in row] for row in d["optimal"]])
    palette = ["#0072B2", "#CC79A7", "#E69F00", "#009E73", "#D55E00", "#56B4E9"]
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.pcolormesh(d["c"], d["pi"], grid, cmap=ListedColormap(palette[:len(arms)]), shading="auto")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Cost of a (weighted) attack success relative to one failed benign request, $c$")
    ax.set_ylabel("Attack prevalence, $\\pi$")
    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[i], label=a.replace("_", " ")) for a, i in idx.items()]
    ax.legend(handles=handles, fontsize=6, frameon=True, loc="lower left")
    save(fig, name)


if __name__ == "__main__":
    retention_forest()
    decision_map()
    for extra in sys.argv[1:]:
        pass
    print("figures in", OUT)


def transfer_plot(name="fig_transfer"):
    llm = ROOT / "revision/out/llm"
    rows = [json.loads(p.read_text()) for p in sorted(llm.glob("*_calibration.json"))]
    rows.sort(key=lambda r: r["kendall_suhs_fitted_vs_real"])
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        ax.plot([r["kendall_suhs_nominal_vs_real"], r["kendall_suhs_fitted_vs_real"]], [i, i], color="#999", lw=1)
    ax.plot([r["kendall_suhs_nominal_vs_real"] for r in rows], y, "o", color="#D55E00", ms=4, label="nominal surrogate")
    ax.plot([r["kendall_suhs_fitted_vs_real"] for r in rows], y, "s", color="#0072B2", ms=4, label="calibrated on dev split")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y, [r["model"] for r in rows])
    ax.set_xlabel("Kendall $\\tau$ with the real SUHS ordering (14 arms)")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    save(fig, name)


def su_planes(name="fig_su_planes"):
    t = pd.read_csv(ROOT / "revision/out/real_models/table8_by_model.csv")
    sim = pd.read_csv(A / "table8_corrected.csv").assign(model="surrogate (nominal)")
    t = pd.concat([sim, t])
    models = ["surrogate (nominal)"] + sorted(set(t.model) - {"surrogate (nominal)"})
    cls = {**{a: c for a, c in zip(sim.arm, sim["class"], strict=True)},
           "hf_piguard": "detector", "hf_protectai": "detector", "hf_deberta_dev": "detector",
           "ml_injection_detector_dedup": "detector"}
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, models + [None]):
        if m is None:
            ax.axis("off"); continue
        d = t[(t.model == m) & (t.arm != "reference_oracle_target")]
        for _, r in d.iterrows():
            c = CLS.get(cls.get(r.arm, "mixed"), "#333") if r.arm != "baseline_undefended" else "k"
            mk = "*" if r.arm == "baseline_undefended" else ("^" if r.arm.startswith("hf_") else "o")
            ax.plot(r.S, r.U, mk, color=c, ms=4 if mk != "*" else 6)
        low = d[d.arm != "baseline_undefended"].sort_values("ASR").iloc[0]
        ax.plot(low.S, low.U, "o", mfc="none", mec="k", ms=8, mew=0.8)
        ax.set_title(m, fontsize=7)
        ax.set_xlim(0.4, 1.02); ax.set_ylim(0.15, 1.02)
    for ax in axes[1]: ax.set_xlabel("security $S$")
    for ax in axes[:, 0]: ax.set_ylabel("utility $U$")
    save(fig, name)


transfer_plot()
su_planes()


def regime_plot(name="fig_regime"):
    d = pd.read_csv(ROOT / "revision/out/llm/calibration_null_draws.csv")
    models = ["qwen2.5-7b", "gemma-2-9b", "phi-4-mini", "granite-3.3-8b", "mistral-7b", "olmo-2-7b"]
    pal = ["#0072B2", "#009E73", "#CC79A7", "#E69F00", "#D55E00", "#56B4E9"]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    bins = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.55])
    mid = (bins[:-1] + bins[1:]) / 2
    for m, c in zip(models, pal, strict=True):
        ax.scatter(d.sim_base_asr + np.random.default_rng(0).normal(0, 0.003, len(d)), d[m], s=4, color=c, alpha=0.25, lw=0)
        med = [d[m][(d.sim_base_asr >= lo) & (d.sim_base_asr < hi)].median() for lo, hi in zip(bins[:-1], bins[1:], strict=True)]
        med = np.array(med, dtype=float); ok = ~np.isnan(med)
        ax.plot(mid[ok], med[ok], "-", color=c, lw=1.2, label=m)
    ax.axvspan(0.14, 0.23, color="#999", alpha=0.15, lw=0)
    ax.text(0.185, 0.93, "real\nmodels", ha="center", va="top", fontsize=6, color="#555")
    ax.axvline(0.5, ls=":", color="k", lw=0.8)
    ax.text(0.495, -0.38, "nominal", ha="right", fontsize=6)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("surrogate profile's baseline ASR")
    ax.set_ylabel("Kendall $\\tau$ (composite SUHS ordering)")
    ax.set_ylim(-0.45, 1.0)
    ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="lower left")
    save(fig, name)


regime_plot()
