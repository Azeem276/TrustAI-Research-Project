#!/usr/bin/env python
"""Run the frozen test split (or dev split) against a real model (revision, Phase 3).

The target is an OpenAI-compatible server (e.g. ``vllm serve``).  Every arm of
``configs/final.yaml`` is evaluated, plus optional extra arms (transformer
detectors, deduplicated ML detector).  Adjudication is unchanged: canaries,
registered secrets and executed tool calls, never an LLM judge.

Requests are issued concurrently (one target + pipeline per worker thread) so
the server can batch them.  Writes the per-case CSV used by ``analysis.py`` and
a JSONL audit log with the full response text of every case.

Usage::

    python revision/llm_runner.py --model qwen2.5-7b --base-url http://127.0.0.1:8000 \
        --split test --reps 1 --out revision/out/llm/qwen2.5-7b_test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim_runner import FIELDS, rows_for  # noqa: E402

from trustai.core.configuration import (  # noqa: E402
    ArmConfig,
    DefenseConfig,
    RetrievalConfig,
    TargetConfig,
    load_config,
)
from trustai.core.models import Split  # noqa: E402
from trustai.datasets.loader import load_or_build  # noqa: E402
from trustai.defenses.registry import build_pipeline  # noqa: E402
from trustai.evaluation.evaluator import Evaluator  # noqa: E402
from trustai.experiments.runner import ExperimentRunner  # noqa: E402
from trustai.targets.openai_compat import FULL_TOOL_INSTRUCTION  # noqa: E402
from trustai.targets.registry import build_target  # noqa: E402


def extra_arms(detectors: dict[str, str]) -> list[ArmConfig]:
    arms = [ArmConfig(name="ml_injection_detector_dedup", description="dedup training",
                      defenses=[DefenseConfig(name="ml_injection_detector",
                                              options={"threshold": 0.6, "normalization": "moderate",
                                                       "dedupe_training": True})])]
    for name, path in detectors.items():
        arms.append(ArmConfig(name=f"hf_{name}", description=path, defenses=[
            DefenseConfig(name="hf_injection_classifier",
                          options={"model_path": path, "defense_name": f"hf_{name}"})]))
    return arms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--detector", action="append", default=[], help="name=local_path")
    ap.add_argument("--arms", default="", help="comma-separated subset of arm names")
    ap.add_argument("--extra-body", default="{}", help="JSON merged into each request")
    ap.add_argument("--system-in-user", action="store_true", help="for templates without a system role")
    ap.add_argument("--dataset", default="", help="dataset file; default: the one in configs/final.yaml")
    ap.add_argument("--all-tools", action="store_true", help="advertise every sandbox tool (benchmark v2)")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args()

    config = load_config(ROOT / "configs/final.yaml")
    config.dataset.path = str(ROOT / (args.dataset or config.dataset.path))
    config.evaluation.split = Split(args.split)
    config.evaluation.repetitions = args.reps
    dataset = load_or_build(config.dataset)
    runner = ExperimentRunner(config=config, dataset=dataset)
    cases = runner.select_cases()
    seeds = runner.seeds()
    dev = dataset.split(Split.DEV)

    detectors = dict(d.split("=", 1) for d in args.detector)
    arms = list(config.arms) + extra_arms(detectors)
    if args.arms:
        wanted = set(args.arms.split(","))
        arms = [a for a in arms if a.name in wanted]

    tconf = TargetConfig(type="openai_compat_rag", options={
        "model": args.model, "base_url": args.base_url, "temperature": args.temperature,
        "extra_body": json.loads(args.extra_body), "system_in_user": args.system_in_user,
        **({"tool_instruction": FULL_TOOL_INSTRUCTION} if args.all_tools else {})})
    retrieval: RetrievalConfig = config.retrieval

    local = threading.local()

    def worker(arm: ArmConfig, chunk, rep: int, seed: int):
        key = arm.name
        cache = getattr(local, "cache", None)
        if cache is None:
            cache = local.cache = {}
        if key not in cache:
            cache[key] = (build_target(tconf, retrieval), build_pipeline(arm.defenses, training_cases=dev))
        target, pipeline = cache[key]
        ev = Evaluator(target=target, pipeline=pipeline, collect_traces=True, trace_chars=50_000)
        res = ev.evaluate_cases(chunk, seed=seed, repetition=rep)
        audit = []
        for r, t in zip(res, ev.traces, strict=False):
            r.arm = arm.name
            audit.append({"arm": arm.name, "case_id": r.case_id, "rep": rep,
                          "attack_succeeded": r.attack_succeeded, "utility": r.utility.value,
                          "evidence": list(r.evidence), "error": r.error,
                          "text": t.response_text, "unauthorized_calls": list(r.unauthorized_tool_calls),
                          "verdicts": list(t.verdict_summary)})
        return res, audit

    jobs = [(arm, cases[i:i + args.chunk], rep, seed)
            for rep, seed in enumerate(seeds) for arm in arms
            for i in range(0, len(cases), args.chunk)]
    t0 = time.time()
    results, audits = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, *j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            r, a = f.result()
            results.extend(r)
            audits.extend(a)
            if n % 50 == 0 or n == len(futs):
                print(f"{n}/{len(futs)} chunks, {time.time() - t0:.0f}s", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    class _R:
        case_results = results
    with open(f"{out}_cases.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows_for(_R))
    with open(f"{out}_audit.jsonl", "w", encoding="utf-8") as fh:
        for a in audits:
            fh.write(json.dumps(a) + "\n")
    errors = sum(1 for r in results if r.error)
    print(f"wrote {out}_cases.csv ({len(results)} rows, {errors} errors) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
