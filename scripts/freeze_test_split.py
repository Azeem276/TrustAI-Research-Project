#!/usr/bin/env python
"""Freeze the held-out test split and record its digest.

Usage::

    python scripts/freeze_test_split.py --note "dev iteration complete"

After freezing, ``scripts/run_benchmark.py --config configs/final.yaml``
verifies the digest before evaluating, so any later edit to the test split is
detected rather than silently absorbed into the results.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make ``trustai`` importable from a fresh clone with no installation step.
# Inlined rather than imported from a sibling module because some interpreter
# configurations (isolated mode, embeddable distributions) do not put the
# script's own directory on sys.path.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from trustai.cli import main as cli_main


def main() -> int:
    """Delegate to ``trustai dataset freeze``."""
    return cli_main(["dataset", "freeze", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
