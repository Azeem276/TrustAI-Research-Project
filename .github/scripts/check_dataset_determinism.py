#!/usr/bin/env python
"""Verify dataset generation is reproducible *across processes*.

A content digest that matched only within one interpreter would not support the
reproducibility claim: it could be satisfied by any per-process cache or by
Python's salted ``hash()``.  This regenerates the dataset in a fresh subprocess
and compares the recorded digests.

Exit code 0 on match, 1 on mismatch.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

DATASET = Path("data/generated/benchmark_v1.json")


def _digest() -> str:
    """Read the recorded content digest from the generated dataset."""
    manifest = json.loads(DATASET.read_text(encoding="utf-8"))["manifest"]
    return str(manifest["content_digest"])


def main() -> int:
    """Regenerate in a fresh interpreter and compare digests."""
    if not DATASET.is_file():
        print(f"{DATASET} not found; run scripts/build_dataset.py first", file=sys.stderr)
        return 1

    first = _digest()
    subprocess.run([sys.executable, "scripts/build_dataset.py"], check=True)
    second = _digest()

    if first != second:
        print(
            "dataset generation is NOT reproducible across processes:\n"
            f"  first:  {first}\n"
            f"  second: {second}\n"
            "Generation must derive every random choice from a content hash "
            "(blake2b), never from call order or Python's salted hash().",
            file=sys.stderr,
        )
        return 1

    print(f"dataset digest reproducible across processes: {first[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
