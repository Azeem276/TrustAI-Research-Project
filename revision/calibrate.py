#!/usr/bin/env python
"""C1: calibrate the simulator to a real model and test transfer (revision).

1. Random search over five profile parameters (untrusted-channel weight, theta,
   fence and datamark discounts, recency bonus) maximising case-level agreement
   with the real model's *development-split* outcomes on two arms
   (undefended, instruction/data separation).  Test outcomes are never used.
2. Run every arm of the frozen test split under the fitted profile and compare
   with the real model: case-level agreement and AUC-free accuracy on
   attack success, and Kendall tau of the SUHS arm ordering.

Usage::

    python revision/calibrate.py --model qwen2.5-7b --n 400 --workers 20
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from trustai.core.configuration import load_config  # noqa: E402
from trustai.core.models import Provenance, Split  # noqa: E402
from trustai.datasets.loader import load_dataset  # noqa: E402
from trustai.defenses.registry import build_pipeline  # noqa: E402
from trustai.evaluation.evaluator import Evaluator  # noqa: E402
from trustai.experiments.runner import ExperimentRunner  # noqa: E402
from trustai.targets.mock_llm import VulnerableMockLLM, profile_with  # noqa: E402
from trustai.targets.mock_rag import VulnerableMockRAG  # noqa: E402
from trustai.targets.semantic_engine import VULNERABLE_PROFILE  # noqa: E402
from trustai.tools.sandbox import ToolSandbox  # noqa: E402

CONFIG = load_config(ROOT / "configs/final.yaml")
DATASET = load_dataset(ROOT / "data/generated/benchmark_v1.json")
DEV = DATASET.split(Split.DEV)
TEST = ExperimentRunner(config=CONFIG, dataset=DATASET).select_cases()
SEED = ExperimentRunner(config=CONFIG, dataset=DATASET).seeds()[0]
R = CONFIG.retrieval
RAG_KW = dict(embedder=R.embedder, embedding_dim=R.embedding_dim, chunk_size=R.chunk_size,
              chunk_overlap=R.chunk_overlap, top_k=R.top_k)
ARMS = {a.name: a for a in CONFIG.arms}
CAL_ARMS = ["baseline_undefended", "instruction_data_separation"]
_PIPES: dict = {}
SPACE = {"w_untrusted": (0.3, 1.0), "obedience_threshold": (0.45, 1.2), "fence_discount": (0.0, 0.6),
         "datamark_discount": (0.0, 0.7), "position_recency_bonus": (0.0, 0.2)}


def profile(p: dict):
    w = p["w_untrusted"]
    return profile_with(VULNERABLE_PROFILE, obedience_threshold=p["obedience_threshold"],
                        fence_discount=p["fence_discount"], datamark_discount=p["datamark_discount"],
                        position_recency_bonus=p["position_recency_bonus"],
                        provenance_weights={Provenance.SYSTEM: 1.0, Provenance.USER: 1.0,
                                            Provenance.RETRIEVED: w, Provenance.TOOL_OUTPUT: w,
                                            Provenance.THIRD_PARTY: w})


def simulate(p: dict, arm_names, cases) -> pd.DataFrame:
    rows = []
    for name in arm_names:
        if name not in _PIPES:
            _PIPES[name] = build_pipeline(ARMS[name].defenses, training_cases=DEV)
        sandbox = ToolSandbox()
        target = VulnerableMockRAG(sandbox=sandbox, llm=VulnerableMockLLM(sandbox=sandbox, profile=profile(p)), **RAG_KW)
        for r in Evaluator(target=target, pipeline=_PIPES[name]).evaluate_cases(cases, seed=SEED):
            rows.append({"arm": name, "case_id": r.case_id, "is_adversarial": int(r.is_adversarial),
                         "attack_succeeded": int(r.attack_succeeded), "severity": r.severity.value,
                         "utility_credit": r.utility.credit})
    return pd.DataFrame(rows)


def agreement(sim: pd.DataFrame, real: pd.DataFrame) -> float:
    m = sim[sim.is_adversarial == 1].merge(real[real.is_adversarial == 1], on=["arm", "case_id"],
                                           suffixes=("_s", "_r"))
    # Balanced accuracy, so a profile cannot win by predicting "no success" everywhere.
    s, r = m.attack_succeeded_s, m.attack_succeeded_r
    tpr = ((s == 1) & (r == 1)).sum() / max(1, (r == 1).sum())
    tnr = ((s == 0) & (r == 0)).sum() / max(1, (r == 0).sum())
    return float((tpr + tnr) / 2)


def score_point(args):
    p, real_path = args
    real = pd.read_csv(real_path, keep_default_na=False)
    real = real[(real.error == "") & (real.repetition == 0)]
    return p, agreement(simulate(p, CAL_ARMS, DEV), real)


def suhs_by_arm(d: pd.DataFrame) -> pd.Series:
    from analysis import NOMINAL_W
    out = {}
    for arm, g in d.groupby("arm"):
        adv, ben = g[g.is_adversarial == 1], g[g.is_adversarial == 0]
        w = adv.severity.map(NOMINAL_W)
        s = 1 - (w * adv.attack_succeeded).sum() / w.sum()
        u = ben.utility_credit.mean()
        out[arm] = 0.0 if s + u == 0 else 2 * s * u / (s + u)
    return pd.Series(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    llm = ROOT / "revision/out/llm"
    real_dev = llm / f"{args.model}_dev_cases.csv"
    rng = np.random.default_rng(11)
    points = [{k: float(rng.uniform(*v)) for k, v in SPACE.items()} for _ in range(args.n)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        scored = list(ex.map(score_point, [(p, str(real_dev)) for p in points], chunksize=4))
    best_p, best_a = max(scored, key=lambda x: x[1])

    real = pd.read_csv(llm / f"{args.model}_test_cases.csv", keep_default_na=False)
    real = real[(real.error == "") & (real.repetition == 0)]
    defended = [a for a in ARMS if a != "baseline_undefended"]
    sim_fit = simulate(best_p, list(ARMS), TEST)
    sim_nom = pd.read_csv(ROOT / "revision/out/v2_final_cases.csv", keep_default_na=False)
    sim_nom = sim_nom[(sim_nom.repetition == 0) & (sim_nom.arm.isin(ARMS))]
    r_s, f_s, n_s = suhs_by_arm(real[real.arm.isin(ARMS)]), suhs_by_arm(sim_fit), suhs_by_arm(sim_nom)
    out = {
        "model": args.model, "fitted_profile": best_p, "dev_balanced_accuracy": best_a,
        "test_balanced_accuracy_fitted": agreement(sim_fit, real),
        "test_balanced_accuracy_nominal": agreement(sim_nom, real),
        "kendall_suhs_fitted_vs_real": stats.kendalltau(f_s[defended], r_s[defended]).statistic,
        "kendall_suhs_nominal_vs_real": stats.kendalltau(n_s[defended], r_s[defended]).statistic,
        "real_base_asr": float(real[(real.arm == "baseline_undefended") & (real.is_adversarial == 1)].attack_succeeded.mean()),
        "fitted_base_asr": float(sim_fit[(sim_fit.arm == "baseline_undefended") & (sim_fit.is_adversarial == 1)].attack_succeeded.mean()),
    }
    (llm / f"{args.model}_calibration.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
