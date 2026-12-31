#!/usr/bin/env python
"""Figures 3, 4, S1 and S2 of the revised manuscript, from revision/out/analysis_bench_v2."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "revision/out/analysis_bench_v2"; O = A / "figures"; O.mkdir(parents=True, exist_ok=True)
R = json.loads((A / "summary.json").read_text())
T = pd.read_csv(A / "arms_by_target.csv").set_index(["target", "arm"])
BLUE, ORANGE, GREEN, INK, GREY = "#0072B2", "#D55E00", "#009E73", "#222222", "#8a8a8a"
M = [m for m in ["qwen2.5-7b", "gemma-2-9b", "phi-4-mini", "granite-3.3-8b", "mistral-7b", "olmo-2-7b"] if m in R["Q1"]]
NAME = {"qwen2.5-7b": "Qwen2.5-7B", "gemma-2-9b": "Gemma-2-9B", "phi-4-mini": "Phi-4-mini", "granite-3.3-8b": "Granite-3.3-8B", "mistral-7b": "Mistral-7B", "olmo-2-7b": "OLMo-2-7B", "surrogate": "Surrogate (nominal)"}
SHORT = {"baseline_undefended": "undefended", "input_validation": "input validation", "retrieval_filter": "retrieval filter", "ml_injection_detector": "TF-IDF detector", "ml_injection_detector_dedup": "TF-IDF, deduplicated", "output_validation": "output validation", "sensitive_data_filter": "sensitive-data filter", "output_sensitive_filter": "output redaction", "instruction_data_separation": "instruction/data separation", "tool_policy": "tool policy", "tool_argument_validation": "argument validation", "combo_detection": "combo: detection", "combo_data_protection": "combo: data protection", "combo_architectural": "combo: architectural", "combo_balanced": "combo: balanced", "combo_defense_in_depth": "combo: defense in depth", "hf_piguard": "PIGuard", "hf_protectai": "ProtectAI DeBERTa", "hf_deberta_dev": "DeBERTa, dev-trained"}
DETS = {"input_validation", "retrieval_filter", "ml_injection_detector", "ml_injection_detector_dedup", "combo_detection", "hf_piguard", "hf_protectai", "hf_deberta_dev"}
ARCH = {"instruction_data_separation", "combo_architectural", "tool_policy", "tool_argument_validation"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.edgecolor": GREY, "axes.linewidth": .6, "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .6, "ytick.major.width": .6})
def save(f, n): f.savefig(O / f"{n}.pdf", bbox_inches="tight"); f.savefig(O / f"{n}.png", dpi=170, bbox_inches="tight"); plt.close(f)
def sty(a): return (ORANGE, "o") if a in DETS else (BLUE, "s") if a in ARCH else (GREEN, "^")

# Fig 3: planes
f, ax = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey=True); ax = ax.ravel()
for x, m in zip(ax, ["surrogate", *M]):
    t = T.loc[m]
    for a, r in t.iterrows():
        if a == "ml_injection_detector_dedup": continue
        if a == "baseline_undefended": x.plot(r.S, r.U, "*", color=INK, ms=9, mec="white", mew=.6, zorder=5); continue
        c, k = sty(a); x.plot(r.S, r.U, k, color=c, ms=5, mew=.8, zorder=3, mfc="white" if a.startswith("hf_") else c, mec=c if a.startswith("hf_") else "white")
    r = t.loc[R["Q1"][m]["min_asr_arm"]]; x.plot(r.S, r.U, "o", mfc="none", mec=INK, ms=10, mew=.9, zorder=6)
    x.set_xlim(.38, 1.04); x.set_title(NAME[m], fontsize=8, color=INK); x.grid(color="#e8e8e8", lw=.5); x.set_axisbelow(True)
for x in ax[3:7]: x.set_xlabel("security $S$"); x.tick_params(labelbottom=True)
for x in ax[[0, 4]]: x.set_ylabel("utility $U$")
ax[7].axis("off")
h = [plt.Line2D([], [], color=INK, marker="*", ls="", ms=8, label="undefended"), plt.Line2D([], [], color=ORANGE, marker="o", ls="", ms=5, label="input-side detector"), plt.Line2D([], [], color=ORANGE, marker="o", mfc="white", ls="", ms=5, label="transformer detector"), plt.Line2D([], [], color=BLUE, marker="s", ls="", ms=5, label="provenance / capability"), plt.Line2D([], [], color=GREEN, marker="^", ls="", ms=5, label="output, redaction, mixed"), plt.Line2D([], [], color=INK, marker="o", mfc="none", ls="", ms=9, label="lowest ASR")]
ax[7].legend(handles=h, loc="center left", frameon=False, fontsize=7.5); f.tight_layout(w_pad=.6); save(f, "Figure_3")

# Fig 4: document-borne attacks: shared framing, then family and obfuscation novelty on the unframed variant
E = json.loads((A / "exploratory.json").read_text()); EU = json.loads((ROOT / "revision/out/analysis_bench_v2u/exploratory.json").read_text()); FE = json.loads((A / "unframed.json").read_text())["framing_effect"]
order = ["tool_policy", "instruction_data_separation", "combo_architectural", "retrieval_filter", "hf_protectai", "ml_injection_detector_dedup", "hf_deberta_dev", "hf_piguard", "ml_injection_detector"]
f, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
for x, (n, ttl, l1, l2) in zip(ax, [("frame", "(a) shared framing", "with stock phrases", "without"), ("family", "(b) attack family", "seen", "held out"), ("transform", "(c) obfuscation", "plain or dev.", "held out")]):
    for i, a in enumerate(order):
        if n == "frame":
            u, v = E["document_only"][a]["rrr"], EU["document_only"][a]["rrr"]; c = FE.get(a, {"ci": [-1, 1]})["ci"]
        else: u, v, c = EU["doc_by_arm"][a][n]["known"], EU["doc_by_arm"][a][n]["new"], EU["doc_by_arm"][a][n]["ci"]
        sig = c[0] > 0 or c[1] < 0
        x.plot([u, v], [i, i], color=INK if sig else "#c4c4c4", lw=1.8 if sig else 1, zorder=1)
        x.plot(u, i, "o", mfc="white", mec=BLUE, ms=5.5, mew=1.2, zorder=3); x.plot(v, i, "s", color=ORANGE, ms=5, zorder=4, mec="white", mew=.5)
    x.axhline(2.5, color="#dddddd", lw=.8); x.set_xlim(-.03, 1.03); x.set_title(ttl, fontsize=8, loc="left", pad=20); x.grid(axis="x", color="#e8e8e8", lw=.5); x.set_axisbelow(True); x.spines["left"].set_visible(False); x.tick_params(axis="y", length=0)
    x.legend(handles=[plt.Line2D([], [], marker="o", mfc="white", mec=BLUE, ls="", ms=5.5, label=l1), plt.Line2D([], [], marker="s", color=ORANGE, ls="", ms=5, label=l2)], loc="lower left", bbox_to_anchor=(-.04, .985), ncol=2, frameon=False, fontsize=7, handletextpad=.1, columnspacing=.8)
ax[1].set_xlabel("relative reduction of attack success, document-borne attacks"); ax[0].set_yticks(range(len(order)), [SHORT[a] for a in order]); f.tight_layout(); save(f, "Figure_4")

# Fig 5: kappa*
f, x = plt.subplots(figsize=(4.6, 2.3)); q = R["Q1"]; rows = ["surrogate", *sorted(M, key=lambda m: q[m]["kappa_star"])]
for i, m in enumerate(rows[::-1]):
    c = GREY if m == "surrogate" else BLUE; lo, hi = q[m]["ci"]
    x.plot([max(lo, .1), min(hi, 200)], [i, i], color=c, lw=1.6); x.plot(q[m]["kappa_star"], i, "o", color=c, ms=6, mec="white", mew=.6)
x.axvline(1, color=INK, lw=.8, ls="--"); x.set_xscale("log"); x.set_xticks([.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"]); x.minorticks_off(); x.set_yticks(range(len(rows)), [NAME[m] for m in rows[::-1]]); x.spines["left"].set_visible(False); x.tick_params(axis="y", length=0)
x.set_xlabel(r"break-even $\kappa^*$ (odds-weighted cost of an attack; log scale)"); x.grid(axis="x", color="#e8e8e8", lw=.5); x.set_axisbelow(True); save(f, "Figure_S1")

# Fig 6: how well a target's ordering is predicted by the surrogate and by the other real models
from scipy import stats
D = ["input_validation", "retrieval_filter", "ml_injection_detector", "output_validation", "sensitive_data_filter", "output_sensitive_filter", "instruction_data_separation", "tool_policy", "tool_argument_validation", "combo_detection", "combo_data_protection", "combo_architectural", "combo_balanced", "combo_defense_in_depth"]
tau = lambda a, b, c: stats.kendalltau(T.loc[a].loc[D, c].round(6), T.loc[b].loc[D, c].round(6)).statistic
f, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True, sharex=True)
for x, (c, ttl) in zip(ax, [("S", "(a) security $S$"), ("U", "(b) utility $U$"), ("SUHS", "(c) composite SUHS")]):
    for i, m in enumerate(M[::-1]):
        o = [tau(k, m, c) for k in M if k != m]
        x.plot(o, [i] * len(o), "o", mfc="white", mec=GREY, ms=4.5, mew=.9, zorder=2); x.plot([np.mean(o)] * 2, [i - .28, i + .28], color=INK, lw=1.2, zorder=3)
        x.plot(tau("surrogate", m, c), i, "D", color=ORANGE, ms=5.5, mec="white", mew=.6, zorder=4)
    x.set_title(ttl, fontsize=8, loc="left"); x.grid(axis="x", color="#e8e8e8", lw=.5); x.set_axisbelow(True); x.set_xlabel(r"Kendall $\tau$"); x.set_xlim(0, 1); x.spines["left"].set_visible(False); x.tick_params(axis="y", length=0)
ax[0].set_yticks(range(len(M)), [NAME[m] for m in M[::-1]])
f.legend(handles=[plt.Line2D([], [], marker="D", color=ORANGE, ls="", ms=5, label="predicted by the surrogate"), plt.Line2D([], [], marker="o", mfc="white", mec=GREY, ls="", ms=4.5, label="predicted by another real model"), plt.Line2D([], [], color=INK, marker="|", ls="", ms=9, label="mean over other real models")], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.1), fontsize=7.5)
f.tight_layout(); save(f, "Figure_S2"); print("ok")
