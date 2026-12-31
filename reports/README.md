# Reports

Generated artefacts land here. They are **not** committed (see `.gitignore`)
because they are fully regenerable, and a stale committed report is worse than
no report.

| Artefact | Produced by |
|----------|-------------|
| `trustai_experiment_report.md` | `scripts/run_benchmark.py` or `scripts/generate_report.py` |
| `trustai_experiment_report.html` | the same, when `report.make_html` is true |
| `summary.json` | the same — machine-readable metrics, anomalies and conclusions |
| `robustness.json` | `scripts/run_robustness.py --output reports/robustness.json` |
| `figures/*.png` | the same run that produced the report |

## Regenerating everything

```bash
python scripts/build_dataset.py
python scripts/run_benchmark.py --config configs/development.yaml --robustness
```

## Reading the report

Start with **§1 Result-integrity checks**. It runs before any conclusion and
flags results that warrant scrutiny whether or not they are favourable. A
`critical` anomaly means a claim elsewhere in the report is not supported.

Then §4 (results by arm) and §8 (security and utility together). Every security
number appears on the same row as its utility, false-positive and over-blocking
cost, because a security figure quoted alone from this project inverts its
central argument.

`summary.json` is the machine-readable form, with undefined metrics as `null`
rather than a non-standard `NaN` literal.
