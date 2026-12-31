# Example outputs

Committed so that the repository shows what a run produces without requiring
one. The live artefacts under `reports/` are gitignored because they are fully
regenerable, and a stale committed report is worse than no report.

| File | What it is |
|------|-----------|
| `example_report_excerpt.md` | The sections of the generated report a reader should see first: integrity checks, per-arm results, per-category baseline, generalisation, conclusions |
| `example_summary.json` | The machine-readable summary, verbatim — per-arm metrics, anomalies, paired comparisons, derived conclusions, robustness sweep |
| `security_utility_tradeoff.png` | Security against utility, both axes fixed to [0, 1], with iso-SUHS contours |
| `generalisation_by_stratum.png` | Attack success on seen versus held-out attack families, per arm |

These came from the frozen test split: 99 cases, 5 seeds, dataset digest
`50bf89bc406a37a0…`, config hash `6b9d02c4d744eed6`.

## Regenerating them

```bash
python scripts/build_dataset.py
python scripts/run_benchmark.py --config configs/final.yaml --robustness
```

## A note on reading `example_summary.json`

Undefined metrics appear as `null`, not as a non-standard `NaN` literal, so the
file parses with any strict JSON reader. `null` means the metric is undefined
for that sample — an attack-success rate over a set with no adversarial cases,
for instance — and is deliberately *not* zero: reporting zero for an undefined
rate would be a fabrication.

`anomalies` is empty for this run. When it is not, each entry carries a
severity, a stable code and an explanation of what looks wrong and why it
matters. A `critical` entry means a claim elsewhere in the report is not
supported, and CI fails the build on one.
