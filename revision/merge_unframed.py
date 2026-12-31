#!/usr/bin/env python
"""Complete unframed outcome tables: attacks from the unframed runs, benign cases from the main run (identical prompts)."""
from pathlib import Path
import pandas as pd
O = Path(__file__).resolve().parent / "out"; D = O / "llm_v2u"; D.mkdir(exist_ok=True)
def adv(d): return d[d.is_adversarial == 1]
def ben(d): return d[d.is_adversarial == 0]
for m in ["qwen2.5-7b", "gemma-2-9b", "phi-4-mini", "granite-3.3-8b", "mistral-7b", "olmo-2-7b"]:
    r = lambda d: pd.read_csv(O / d / f"{m}_test_cases.csv")
    t = pd.concat([adv(r("llm_v2_unframed")), adv(r("llm_v2_unframed_rest")), ben(r("llm_v2"))]); assert len(t) == 19 * 382, (m, len(t)); t.to_csv(D / f"{m}_test_cases.csv", index=False)
S = O / "sim_v2u"; S.mkdir(exist_ok=True)
for f in ("nominal_cases.csv", "detector_cases.csv"):
    pd.concat([adv(pd.read_csv(O / "sim_v2_unframed" / f)), ben(pd.read_csv(O / "sim_v2" / f))]).to_csv(S / f, index=False)
print("merged")
