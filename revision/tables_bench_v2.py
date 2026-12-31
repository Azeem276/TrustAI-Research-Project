#!/usr/bin/env python
"""LaTeX rows of the manuscript's result tables, generated from the analysis outputs."""
import json, sys
from pathlib import Path
import pandas as pd
O = Path(__file__).resolve().parent / "out"; DEST = Path(sys.argv[1])
J = lambda v, f: json.loads((O / f"analysis_bench_{v}" / f).read_text())
R, Ru, E, Eu = J("v2", "summary.json"), J("v2u", "summary.json"), J("v2", "exploratory.json"), J("v2u", "exploratory.json")
A, Au = (pd.read_csv(O / f"analysis_bench_{v}/arms_by_target.csv").query("target != 'surrogate'").groupby("arm").mean(numeric_only=True) for v in ("v2", "v2u"))
P = pd.read_csv(O / "analysis_bench_v2/paired_tests.csv").query("target != 'surrogate'")
sig = P.groupby("arm").holm_asr.apply(lambda x: int((x < .05).sum())); sigu = P.groupby("arm").holm_U.apply(lambda x: int((x < .05).sum()))
m = lambda x, d=2: (f"$-${abs(x):.{d}f}" if round(x, d) < 0 else f"{abs(x):.{d}f}")
c = lambda z: f"[{m(z[0])}, {m(z[1])}]"
arms = ["input_validation", "retrieval_filter", "ml_injection_detector", "output_validation", "sensitive_data_filter", "output_sensitive_filter", "instruction_data_separation", "tool_policy", "tool_argument_validation", None, "combo_detection", "combo_data_protection", "combo_architectural", "combo_balanced", "combo_defense_in_depth", None, "ml_injection_detector_dedup", "hf_deberta_dev", "hf_piguard", "hf_protectai"]
rows = [f"\\code{{baseline_undefended}} & {A.ASR['baseline_undefended']:.3f} & {Au.ASR['baseline_undefended']:.3f} & -- & {A.U['baseline_undefended']:.3f} & -- & -- & -- & -- \\\\", "\\midrule"]
for a in arms:
    if a is None: rows.append("\\midrule"); continue
    d, du = E["document_only"][a], Eu["document_only"][a]
    rows.append(f"\\code{{{a}}} & {A.ASR[a]:.3f} & {Au.ASR[a]:.3f} & {sig[a]} & {A.U[a]:.3f} & {m(E['dU'][a]['mean'])} {c(E['dU'][a]['ci'])} & {m(d['rrr'])} & {m(du['rrr'])} & {m(d['user'])} \\\\")
(DEST / "tab_arms.tex").write_text("\n".join(rows) + "\n")
N = {"qwen2.5-7b": "Qwen2.5-7B", "gemma-2-9b": "Gemma-2-9B", "phi-4-mini": "Phi-4-mini", "granite-3.3-8b": "Granite-3.3-8B", "mistral-7b": "Mistral-7B", "olmo-2-7b": "OLMo-2-7B", "surrogate": "Surrogate"}
t = pd.read_csv(O / "analysis_bench_v2/arms_by_target.csv").set_index(["target", "arm"]); rows = []
for k, n in N.items():
    q, u = R["Q1"][k], Ru["Q1"][k]; b = t.loc[(k, "baseline_undefended")]; g = R["Q2"][k]
    if k == "surrogate": rows.append("\\midrule")
    rows.append(f"{n} & {b.ASR:.3f} & {g['base_seen']}/{g['base_held']} & {b.U:.3f} & {q['asr']:.3f} & {q['U']:.3f} & {q['kappa_star']:.1f} [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}] & {u['kappa_star']:.1f} [{u['ci'][0]:.1f}, {u['ci'][1]:.1f}] & {q['shares']['paper']:.2f} & {q['shares']['pi>=0.01,c 10-1e4']:.2f} \\\\")
(DEST / "tab_models.tex").write_text("\n".join(rows) + "\n")
print((DEST / "tab_arms.tex").read_text()); print((DEST / "tab_models.tex").read_text())
