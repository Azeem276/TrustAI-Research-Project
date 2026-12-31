# CI

`ci.yml` runs the project's real quality gates on Python 3.11 and 3.12:

1. lint (`ruff`)
2. dataset generation, plus a **cross-process** determinism check
   (`.github/scripts/check_dataset_determinism.py`) — a digest that matched
   only within one interpreter would not support the reproducibility claim
3. unit, integration, security and regression tests, with coverage
4. benchmark acceptance tests
5. the full development benchmark
6. the reproducibility check
7. the adversarial-robustness evaluation of the learned detector
8. a hard failure on any `critical` result-integrity anomaly in the report
   (`.github/scripts/check_report_anomalies.py`)

Step 8 is the important one. It means a pull request that quietly breaks the
benchmark's validity — an invulnerable baseline, a defense that is not wired in,
an arm that destroyed all utility — fails CI rather than producing a
plausible-looking report and a green build.

The whole pipeline runs offline on CPU in a few minutes, which is why CI can
execute the actual benchmark instead of a reduced stand-in.
