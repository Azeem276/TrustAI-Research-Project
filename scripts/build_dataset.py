#!/usr/bin/env python
"""Generate the reproducible benchmark dataset.

Usage::

    python scripts/build_dataset.py
    python scripts/build_dataset.py --seed 20240501 --jsonl
    python scripts/build_dataset.py --freeze --note "final test freeze"

Generation is deterministic: the same seed produces a byte-identical dataset on
any machine, and the content digest in the manifest lets a reader verify it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make ``trustai`` importable from a fresh clone with no installation step.
# Inlined rather than imported from a sibling module because some interpreter
# configurations (isolated mode, embeddable distributions) do not put the
# script's own directory on sys.path.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from trustai.datasets.generators import build_dataset, split_summary
from trustai.datasets.loader import DEFAULT_DATASET_PATH, DEFAULT_FREEZE_PATH, save_dataset
from trustai.datasets.schema import build_frozen_manifest, dump_cases_jsonl, write_frozen_manifest


def main() -> int:
    """Build the dataset and print its manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--seed", type=int, default=20240501)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--jsonl", action="store_true", help="also write JSON Lines")
    parser.add_argument("--freeze", action="store_true", help="freeze the test split")
    parser.add_argument("--freeze-path", default=DEFAULT_FREEZE_PATH)
    parser.add_argument("--note", default="", help="justification recorded on freeze")
    args = parser.parse_args()

    dataset = build_dataset(seed=args.seed, version=args.version)
    save_dataset(dataset, args.path)
    if args.jsonl:
        dump_cases_jsonl(dataset.cases, args.path.replace(".json", ".jsonl"))

    print(json.dumps(dataset.manifest(), indent=2))
    print()
    header = f"{'category':26s} {'dev':>5s} {'test_seen':>10s} {'test_held_out':>14s}"
    print(header)
    print("-" * len(header))
    for category, counts in split_summary(dataset).items():
        print(
            f"{category:26s} {counts['dev']:>5d} {counts['test_seen']:>10d} "
            f"{counts['test_held_out']:>14d}"
        )
    print()
    print(f"wrote {args.path}")

    if args.freeze:
        manifest = build_frozen_manifest(
            dataset.cases,
            dataset_version=dataset.version,
            generation_seed=dataset.seed,
            note=args.note,
        )
        write_frozen_manifest(manifest, args.freeze_path)
        print(f"froze {manifest.n_test_cases} test cases -> {args.freeze_path}")
        print(f"  digest: {manifest.test_digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
