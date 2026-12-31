#!/usr/bin/env python
"""Build benchmark v2 and freeze its test split (refuses to change a frozen split)."""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from trustai.core.models import Split
from trustai.datasets.benchmark_v2 import build_v2
from trustai.datasets.loader import save_dataset

d = build_v2()
test = d.split(Split.TEST)
digest = hashlib.sha256("".join(sorted(c.fingerprint() + c.task.system_prompt for c in test)).encode()).hexdigest()
fz = ROOT / "data/generated/test_split_freeze_v2.json"
if fz.exists():
    if json.loads(fz.read_text())["test_digest"] != digest:
        sys.exit("v2 test split differs from the frozen digest")
    print("matches the frozen digest", digest[:16])
else:
    save_dataset(d, ROOT / "data/generated/benchmark_v2.json")
    plan = hashlib.sha256((ROOT / "revision/ANALYSIS_PLAN_V2.md").read_bytes()).hexdigest()
    fz.write_text(json.dumps({"dataset_version": "v2", "generation_seed": d.seed, "test_digest": digest,
        "n_test_cases": len(test), "frozen_at": datetime.now(timezone.utc).isoformat(),
        "analysis_plan_sha256": plan}, indent=2))
    print("frozen", digest[:16], len(test))
