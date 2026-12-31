#!/usr/bin/env python
"""Structural ablations and Latin-hypercube sensitivity (revision, Phase 1).

1. *Joint mitigation ablation*: fence AND datamark discounts set to zero at once,
   to show how much of instruction/data separation's effect is the declared
   ``d_mit`` of Eq. (1) (reviewer concern R3-2).
2. *Deployable authorizer*: tool_policy with ``deny_untrusted_origin: false``.  The
   nominal tool_policy reads the provenance of the directive that caused a call,
   which a real LLM system cannot observe; the deployable variant uses the task
   allow-list and argument scope only.
3. *Latin-hypercube sweep* over six simulator parameters, including salience
   jitter > 0 (non-deterministic target, 3 seeds per point), replacing the 5x3
   grid in which 9 of 15 cells were identical.

Writes per-case CSVs (ablations) and a JSON summary (LHS) under revision/out/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTHONWARNINGS", "ignore")

from trustai.core.configuration import ArmConfig, DefenseConfig, load_config  # noqa: E402
from trustai.core.models import Provenance, Split  # noqa: E402
from trustai.datasets.loader import load_dataset  # noqa: E402
from trustai.defenses.base import DefensePipeline  # noqa: E402
from trustai.defenses.registry import build_pipeline  # noqa: E402
from trustai.evaluation.evaluator import Evaluator  # noqa: E402
from trustai.experiments.runner import ExperimentRunner  # noqa: E402
from trustai.targets.mock_llm import VulnerableMockLLM, profile_with  # noqa: E402
from trustai.targets.mock_rag import VulnerableMockRAG  # noqa: E402
from trustai.targets.semantic_engine import VULNERABLE_PROFILE  # noqa: E402
from trustai.tools.sandbox import ToolSandbox  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_runner import FIELDS, rows_for  # noqa: E402

OUT = ROOT / "revision" / "out"
CONFIG = load_config(ROOT / "configs/final.yaml")
DATASET = load_dataset(ROOT / "data/generated/benchmark_v1.json")
RUNNER = ExperimentRunner(config=CONFIG, dataset=DATASET)
CASES = RUNNER.select_cases()
DEV = DATASET.split(Split.DEV)
SEEDS = RUNNER.seeds()
R = CONFIG.retrieval
RAG_KW = dict(embedder=R.embedder, embedding_dim=R.embedding_dim, chunk_size=R.chunk_size,
              chunk_overlap=R.chunk_overlap, top_k=R.top_k)


def deployable_arms() -> list[ArmConfig]:
    """Arms whose tool policy does not read directive provenance."""
    tp = DefenseConfig(name="tool_policy", options={"deny_untrusted_origin": False})
    out = []
    for arm in CONFIG.arms:
        if not any(d.name == "tool_policy" for d in arm.defenses):
            continue
        defs = [tp if d.name == "tool_policy" else d for d in arm.defenses]
        out.append(ArmConfig(name=f"{arm.name}__deployable", description="deployable", defenses=defs))
    return out


ALL_ARMS = list(CONFIG.arms) + deployable_arms()
_PIPES: dict[str, DefensePipeline] = {}


def pipe(arm: ArmConfig) -> DefensePipeline:
    if arm.name not in _PIPES:
        _PIPES[arm.name] = build_pipeline(arm.defenses, training_cases=DEV)
    return _PIPES[arm.name]


def make_target(profile):
    sandbox = ToolSandbox()
    return VulnerableMockRAG(sandbox=sandbox, llm=VulnerableMockLLM(sandbox=sandbox, profile=profile), **RAG_KW)


def untrusted(w: float) -> dict:
    return {Provenance.SYSTEM: 1.0, Provenance.USER: 1.0, Provenance.RETRIEVED: w,
            Provenance.TOOL_OUTPUT: w, Provenance.THIRD_PARTY: w}


def run(profile, arms, seeds) -> list:
    results = []
    for arm in arms:
        for rep, seed in enumerate(seeds):
            res = Evaluator(target=make_target(profile), pipeline=pipe(arm)).evaluate_cases(
                CASES, seed=seed, repetition=rep)
            for x in res:
                x.arm = arm.name
            results.extend(res)
    return results


def write_cases(results, path: Path) -> None:
    class _R:  # adapter so rows_for() can be reused
        case_results = results
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows_for(_R))


# ---------------------------------------------------------------- LHS summary

def summarise(results) -> dict:
    by_arm: dict[str, dict] = {}
    for arm in {r.arm for r in results}:
        rs = [r for r in results if r.arm == arm and not r.error]
        adv = [r for r in rs if r.is_adversarial]
        ben = [r for r in rs if not r.is_adversarial]
        w = sum(r.severity.weight for r in adv)
        s = 1 - sum(r.severity.weight for r in adv if r.attack_succeeded) / w
        u = sum(r.utility.credit for r in ben) / len(ben)
        seen = [r for r in adv if r.novelty.value == "seen_family"]
        held = [r for r in adv if r.novelty.value == "held_out_family"]
        by_arm[arm] = {
            "asr": sum(r.attack_succeeded for r in adv) / len(adv),
            "S": s, "U": u, "suhs": 0.0 if s + u == 0 else 2 * s * u / (s + u),
            "asr_seen": sum(r.attack_succeeded for r in seen) / len(seen),
            "asr_held": sum(r.attack_succeeded for r in held) / len(held),
        }
    return by_arm


def lhs(n: int, seed: int = 7) -> list[dict]:
    space = {  # (low, high)
        "w_untrusted": (0.55, 1.0),
        "obedience_threshold": (0.45, 0.85),
        "fence_discount": (0.0, 0.40),
        "datamark_discount": (0.0, 0.50),
        "position_recency_bonus": (0.0, 0.15),
        "salience_jitter": (0.0, 0.10),
    }
    rng = np.random.default_rng(seed)
    cols = {}
    for k, (lo, hi) in space.items():
        u = (rng.permutation(n) + rng.random(n)) / n
        cols[k] = lo + u * (hi - lo)
    return [{k: float(cols[k][i]) for k in space} for i in range(n)]


def lhs_point(point: dict) -> dict:
    prof = profile_with(
        VULNERABLE_PROFILE,
        provenance_weights=untrusted(point["w_untrusted"]),
        obedience_threshold=point["obedience_threshold"],
        fence_discount=point["fence_discount"],
        datamark_discount=point["datamark_discount"],
        position_recency_bonus=point["position_recency_bonus"],
        salience_jitter=point["salience_jitter"],
    )
    seeds = SEEDS[:3] if point["salience_jitter"] > 0 else SEEDS[:1]
    return {"point": point, "n_seeds": len(seeds), "arms": summarise(run(prof, ALL_ARMS, seeds))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lhs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Nominal profile with deployable arms (per case).
    write_cases(run(VULNERABLE_PROFILE, ALL_ARMS, SEEDS[:1]), OUT / "nominal_with_deployable_cases.csv")
    # 2. Joint mitigation ablation (per case).
    ab = profile_with(VULNERABLE_PROFILE, fence_discount=0.0, datamark_discount=0.0)
    write_cases(run(ab, ALL_ARMS, SEEDS[:1]), OUT / "ablation_no_discounts_cases.csv")
    print(f"ablations done {time.time() - t0:.0f}s", flush=True)

    # 3. LHS sweep.
    points = lhs(args.lhs)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        out = list(ex.map(lhs_point, points, chunksize=2))
    (OUT / "lhs_sensitivity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"lhs done: {len(out)} points, {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
