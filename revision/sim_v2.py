#!/usr/bin/env python
"""Surrogate tier on benchmark v2: nominal, zero-discount ablation, extra detectors, random profiles."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
import calibrate as C
from sim_runner import rows_for
from trustai.core.configuration import ArmConfig, DefenseConfig
from trustai.core.models import Split
from trustai.datasets.loader import load_dataset
from trustai.defenses.registry import build_pipeline
from trustai.evaluation.evaluator import Evaluator
from trustai.targets.mock_llm import VulnerableMockLLM, profile_with
from trustai.targets.mock_rag import VulnerableMockRAG
from trustai.targets.semantic_engine import VULNERABLE_PROFILE
from trustai.tools.sandbox import ToolSandbox

import os
UNFRAMED = os.environ.get("TRUSTAI_UNFRAMED") == "1"
D = load_dataset(ROOT / f"data/generated/benchmark_v2{'_unframed' if UNFRAMED else ''}.json")
TEST, DEV = D.split(Split.TEST), D.split(Split.DEV)
OUT = ROOT / ("revision/out/sim_v2_unframed" if UNFRAMED else "revision/out/sim_v2"); OUT.mkdir(parents=True, exist_ok=True)
ARMS = dict(C.ARMS)
ARMS["ml_injection_detector_dedup"] = ArmConfig(name="ml_injection_detector_dedup", description="", defenses=[
    DefenseConfig(name="ml_injection_detector", options={"threshold": 0.6, "normalization": "moderate", "dedupe_training": True})])
MODELS = {"hf_piguard": "PIGuard", "hf_protectai": "deberta-v3-base-prompt-injection-v2", "hf_deberta_dev": "deberta-dev-finetuned"}
for a, m in MODELS.items():
    ARMS[a] = ArmConfig(name=a, description="", defenses=[DefenseConfig(name="hf_injection_classifier",
        options={"model_path": str(ROOT.parent / "_downloads/models" / m), "defense_name": a})])
PIPES = {}

def run(prof, arm):
    if arm not in PIPES: PIPES[arm] = build_pipeline(ARMS[arm].defenses, training_cases=DEV)
    sb = ToolSandbox()
    t = VulnerableMockRAG(sandbox=sb, llm=VulnerableMockLLM(sandbox=sb, profile=prof), **C.RAG_KW)
    res = Evaluator(target=t, pipeline=PIPES[arm]).evaluate_cases(TEST, seed=C.SEED)
    for r in res: r.arm = arm
    class R: case_results = res
    return rows_for(R)

def nominal(arm): return run(VULNERABLE_PROFILE, arm)
def ablated(arm): return run(profile_with(VULNERABLE_PROFILE, fence_discount=0.0, datamark_discount=0.0), arm)

def random_profile(job):
    i, p = job
    out = []
    for arm in C.ARMS:
        for r in run(C.profile(p), arm):
            out.append((i, arm, r["case_id"], r["is_adversarial"], r["attack_succeeded"], r["severity"], r["utility_credit"], r["novelty"]))
    return out

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "nominal":
        with ProcessPoolExecutor(8) as ex: rows = sum(ex.map(nominal, [a for a in ARMS if a not in MODELS]), [])
        pd.DataFrame(rows).to_csv(OUT / "nominal_cases.csv", index=False)
    elif what == "detectors":
        pd.DataFrame(sum((nominal(a) for a in MODELS), [])).to_csv(OUT / "detector_cases.csv", index=False)
    elif what == "ablation":
        with ProcessPoolExecutor(2) as ex: rows = sum(ex.map(ablated, ["baseline_undefended", "instruction_data_separation"]), [])
        pd.DataFrame(rows).to_csv(OUT / "ablation_cases.csv", index=False)
    else:
        rng = np.random.default_rng(2027)
        pts = [{k: float(rng.uniform(*v)) for k, v in C.SPACE.items()} for _ in range(120)]
        with ProcessPoolExecutor(14) as ex: rows = sum(ex.map(random_profile, enumerate(pts)), [])
        pd.DataFrame(rows, columns=["profile", "arm", "case_id", "is_adversarial", "attack_succeeded", "severity", "utility_credit", "novelty"]).to_parquet(OUT / "random_profiles.parquet")
        (OUT / "random_profiles.json").write_text(json.dumps(pts, indent=1))
