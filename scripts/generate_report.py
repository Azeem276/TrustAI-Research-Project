#!/usr/bin/env python
"""Generate the experiment report from the most recent stored result.

Usage::

    python scripts/generate_report.py
    python scripts/generate_report.py --result experiments/results/exp-abc123.json
    python scripts/generate_report.py --robustness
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
    """Delegate to ``trustai report``."""
    return cli_main(["report", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
