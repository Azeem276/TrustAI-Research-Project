#!/usr/bin/env python
"""Check the numbers quoted in the manuscript's prose against the analysis outputs."""
import json, re, sys
from pathlib import Path
import pandas as pd
O = Path(__file__).resolve().parent / "out"; tex = Path(sys.argv[1]).read_text()
J = lambda v, f: json.loads((O / f"analysis_bench_{v}" / f).read_text())
R, Ru, E, Eu, U = J("v2", "summary.json"), J("v2u", "summary.json"), J("v2", "exploratory.json"), J("v2u", "exploratory.json"), J("v2", "unframed.json")
f = lambda x, d=2: ("-" if round(x, d) < 0 else "") + f"{abs(x):.{d}f}"
c = lambda z, d=2: f"[{f(z[0], d)}, {f(z[1], d)}]"
q = R["Q3"]; so = E["surrogate_vs_other_models"]; sou = Eu["surrogate_vs_other_models"]; fe = U["framing_effect"]; du = Eu["doc_by_arm"]; d, dn = E["document_only"], Eu["document_only"]
kap = [x["kappa_star"] for m, x in R["Q1"].items() if m != "surrogate"]; kapu = [x["kappa_star"] for m, x in Ru["Q1"].items() if m != "surrogate"]
rnd = [v["spearman_asr_tau"] for k, v in q["random"].items() if isinstance(v, dict) and "spearman_asr_tau" in v]
n, un = "ml_injection_detector", "ml_injection_detector_dedup"
want = [f"between {min(kap):.1f} and {max(kap):.1f}", f"between {min(kapu):.1f} and {max(kapu):.1f}", f"p={f(R['p']['H1'],3)}", f"p={f(Ru['p']['H1'],3)}", f"{f(R['Q2']['pooled']['contrast'])} {c(R['Q2']['pooled']['ci'])}", f"p={f(R['p']['H2'])}", f"adjusted {f(R['holm']['H2'])}", f"{f(Ru['Q2']['pooled']['contrast'])} {c(Ru['Q2']['pooled']['ci'])}", f"p={f(Ru['p']['H2'])}", f"adjusted {f(R['holm']['H1'])}",
  f"{f(q['delta_suhs_vs_simU']['point'])} {c(q['delta_suhs_vs_simU']['ci'])}", f"p={f(R['p']['H3'])}", f"{f(q['delta_S_vs_nmech']['point'])} {c(q['delta_S_vs_nmech']['ci'])}", f"{f(Ru['Q3']['delta_S_vs_nmech']['point'])} {c(Ru['Q3']['delta_S_vs_nmech']['ci'])}", f"{f(q['median']['S_from_nmech'])} against {f(q['median']['S_nominal'])}",
  *[f"{f(so[k]['diff'])} {c(so[k]['ci'])}" for k in ("S", "U", "SUHS")], f"are {f(sou['S']['mean_tau_surrogate'])} and {f(sou['S']['mean_tau_models'])}", f"they are {f(so['U']['mean_tau_surrogate'])} and {f(so['U']['mean_tau_models'])}", f"{f(so['SUHS']['mean_tau_surrogate'])} against {f(so['SUHS']['mean_tau_models'])}", f"from {f(min(rnd))} to +{f(max(rnd))}",
  *[f"{f(d[a]['rrr'])} to {f(dn[a]['rrr'])}" for a in (n, un, "hf_deberta_dev", "hf_piguard", "hf_protectai")], *[f"{f(fe[a]['diff'])} {c(fe[a]['ci'])}" for a in (n, un, "hf_deberta_dev", "hf_piguard", "instruction_data_separation", "combo_architectural")],
  *[f"{f(du[a]['family']['diff'])} {c(du[a]['family']['ci'])}" for a in (n, un, "retrieval_filter", "instruction_data_separation", "hf_deberta_dev")], *[f"{f(du[a]['transform']['diff'])} {c(du[a]['transform']['ci'])}" for a in (n, "hf_piguard", "hf_protectai", "instruction_data_separation")], f"{f(E['doc_by_arm'][n]['family']['diff'])} {c(E['doc_by_arm'][n]['family']['ci'])}",
  f"TF-IDF ({f(du[n]['family']['new'])}) and PIGuard ({f(du['hf_piguard']['family']['new'])})", f"separation alone ({f(du['instruction_data_separation']['family']['new'])})", f"{f(E['dU']['combo_balanced']['mean'])} {c(E['dU']['combo_balanced']['ci'])}", f"{f(E['dU']['tool_policy']['mean'])} {c(E['dU']['tool_policy']['ci'])}"]
norm = lambda s: re.sub(r"\s+", " ", s.replace("$", "").replace("\\", "").replace("−", "-"))
t = norm(tex).replace("-0.00", "0.00").replace("+", ""); bad = [w for w in map(lambda w: norm(w).replace("-0.00", "0.00").replace("+", ""), want) if w not in t]
print(f"{len(want) - len(bad)}/{len(want)} quoted values found"); [print("  MISSING", b) for b in bad]
