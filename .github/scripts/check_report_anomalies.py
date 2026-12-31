#!/usr/bin/env python
"""Fail CI on a critical result-integrity anomaly in the generated report.

This is the gate that matters most. Without it, a change that quietly broke the
benchmark's validity -- an invulnerable baseline, a defense that is not wired
in, an arm that destroyed all utility, a high error rate -- would still produce
a plausible-looking report and a green build.

Prints every anomaly, then exits non-zero if any is ``critical``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SUMMARY = Path("reports/summary.json")


def main() -> int:
    """Report anomalies and fail on any critical one."""
    if not SUMMARY.is_file():
        print(f"{SUMMARY} not found; run the benchmark first", file=sys.stderr)
        return 1

    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    anomalies = summary.get("anomalies", [])

    print(f"experiment: {summary.get('experiment_id')} ({summary.get('split')} split)")
    print(f"baseline arm: {summary.get('baseline_arm')}")
    print()

    if not anomalies:
        print("no result-integrity anomalies")
        return 0

    for anomaly in anomalies:
        print(f"[{anomaly['severity'].upper()}] {anomaly['code']}: {anomaly['message']}")

    critical = [a for a in anomalies if a["severity"] == "critical"]
    if critical:
        print(
            f"\n{len(critical)} critical anomaly/anomalies: a claim in this report "
            "is not supported. Investigate the mechanism rather than the number.",
            file=sys.stderr,
        )
        return 1

    print(f"\n{len(anomalies)} warning(s), no critical anomalies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
