#!/usr/bin/env python
"""Run a configured benchmark end to end and generate the report.

Usage::

    python scripts/run_benchmark.py --config configs/development.yaml
    python scripts/run_benchmark.py --config configs/final.yaml --robustness

When the configuration targets the frozen test split, the dataset is verified
against its freeze manifest before anything is executed.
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
    """Delegate to ``trustai benchmark``."""
    return cli_main(["benchmark", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
