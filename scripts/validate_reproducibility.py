#!/usr/bin/env python
"""Verify that a configuration produces identical results across two runs.

Usage::

    python scripts/validate_reproducibility.py --config configs/development.yaml

Exit code 0 means the outcome-bearing fields of every case result were
identical. Measured latency is excluded: it is wall-clock and varies between
runs by construction, so comparing it would make this check a coin flip.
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
    """Delegate to ``trustai reproduce``."""
    return cli_main(["reproduce", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
