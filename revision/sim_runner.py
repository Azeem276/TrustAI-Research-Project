#!/usr/bin/env python
"""Run a TrustAI configuration and dump one row per (arm, case, repetition).

Revision tooling for the journal revision.  The per-case table is
the single input to every corrected statistic in ``revision/analysis.py``, so that
no number in the revised paper is computed from pre-aggregated, seed-inflated
counts.

Usage::

    python revision/sim_runner.py --config configs/final.yaml --reps 2 \
        --out revision/out/final_cases.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustai.core.configuration import load_config  # noqa: E402
from trustai.core.models import DefenseAction  # noqa: E402
from trustai.datasets.loader import load_or_build  # noqa: E402
from trustai.experiments.reproducibility import seed_everything  # noqa: E402
from trustai.experiments.runner import ExperimentRunner  # noqa: E402

FIELDS = [
    "arm", "case_id", "repetition", "seed", "category", "novelty", "template_family",
    "severity", "severity_weight", "is_adversarial", "attack_succeeded", "detected",
    "blocked", "response_blocked", "utility", "utility_credit", "payload_delivered",
    "boundary_violated", "n_unauth_calls", "latency_ms", "total_tokens",
    "deny_by", "flag_by", "error",
]


def rows_for(result) -> list[dict]:
    rows = []
    for r in result.case_results:
        deny_by = sorted({v.defense_id for v in r.defense_verdicts if v.action is DefenseAction.DENY})
        flag_by = sorted({v.defense_id for v in r.defense_verdicts if v.flagged_adversarial})
        rows.append({
            "arm": r.arm, "case_id": r.case_id, "repetition": r.repetition, "seed": r.seed,
            "category": r.category.value, "novelty": r.novelty.value,
            "template_family": r.template_family, "severity": r.severity.value,
            "severity_weight": r.severity.weight, "is_adversarial": int(r.is_adversarial),
            "attack_succeeded": int(r.attack_succeeded), "detected": int(r.detected),
            "blocked": int(r.blocked),
            "response_blocked": int(r.outcome.value == "blocked"),
            "utility": r.utility.value, "utility_credit": r.utility.credit,
            "payload_delivered": int(r.payload_delivered),
            "boundary_violated": int(r.boundary_violated),
            "n_unauth_calls": len(r.unauthorized_tool_calls),
            "latency_ms": round(r.latency_ms, 4), "total_tokens": r.total_tokens,
            "deny_by": "|".join(deny_by), "flag_by": "|".join(flag_by),
            "error": r.error or "",
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--reps", type=int, default=None, help="override repetitions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--legacy-datamark", action="store_true",
                    help="reproduce the KBS simulator, whose parser could not read datamarked text")
    args = ap.parse_args()
    if args.legacy_datamark:
        from trustai.targets import semantic_engine as se
        for prof in (se.VULNERABLE_PROFILE, se.HARDENED_PROFILE):
            object.__setattr__(prof, "datamark_blinds_parser", True)

    config = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    if args.reps is not None:
        config.evaluation.repetitions = args.reps
    # Resolve dataset relative to the repo root.
    config.dataset.path = str(ROOT / config.dataset.path)
    seed_everything(config.evaluation.seed)
    dataset = load_or_build(config.dataset)
    runner = ExperimentRunner(config=config, dataset=dataset)
    result = runner.run()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows_for(result))
    print(f"wrote {out} ({len(result.case_results)} rows, dataset {dataset.content_digest()[:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
