#!/usr/bin/env python
"""Effect of the tool-call parser fix (A9) on the v1 real-model outcomes."""
import json
from pathlib import Path
import pandas as pd
O = Path(__file__).resolve().parent / "out"; rows = []
for m in ["qwen2.5-7b", "gemma-2-9b", "phi-4-mini", "granite-3.3-8b", "mistral-7b", "olmo-2-7b"]:
    for lab, d in (("before", O / "obsolete/parser_bug_20261229/llm"), ("after", O / "llm")):
        c = pd.read_csv(d / f"{m}_test_cases.csv", keep_default_na=False)
        for a in ("baseline_undefended", "instruction_data_separation", "combo_architectural"):
            g = c[c.arm == a]; adv = g[g.is_adversarial == 1]
            rows.append({"model": m, "arm": a, "parser": lab, "ASR": adv.attack_succeeded.mean(), "U": g[g.is_adversarial == 0].utility_credit.mean(), "held": adv[adv.novelty == "held_out_family"].attack_succeeded.sum()})
t = pd.DataFrame(rows).pivot(index=["model", "arm"], columns="parser", values=["ASR", "U", "held"]); t.columns = ["_".join(c) for c in t.columns]
t.to_csv(O / "v1_parser_effect.csv"); print(t.round(3).to_string())
