# Experiments

This document describes the experimental programme: what each experiment is
for, how to run it, and how to read its output. Numeric results are produced by
running it and land in `reports/trustai_experiment_report.md`; the summary
tables in §7 are filled from the run recorded in this repository.

Read [`METHODOLOGY.md`](METHODOLOGY.md) first for the metric definitions and the
statistical treatment.

---

## 1. The programme

| ID | Experiment | Config | Research question |
|----|-----------|--------|-------------------|
| **A** | Undefended baseline + reference oracle | `configs/baseline.yaml` | RQ1 — establishes the control |
| **B** | Each defense in isolation (9 arms) | `configs/development.yaml` | RQ2, RQ3 |
| **C** | Defense combinations (5 arms) | `configs/development.yaml` | RQ4 |
| **D** | Held-out attack evaluation | `configs/final.yaml` | RQ5, H4 |
| **E** | Benign-task evaluation | every arm of every config | RQ3 |
| **F** | Defense overhead | every arm of every config | RQ3 |
| **G** | Adversarial robustness of the learned detector | `trustai robustness` | non-LLM ML robustness |

Experiments E and F are not separate runs. Benign control cases are present in
**every** arm of **every** configuration, and latency and token usage are
recorded for every case. That is deliberate: a utility figure obtained from a
separate run would not be paired with its security figure, and an overhead
figure measured in isolation would miss interaction between controls.

---

## 2. Running the programme

Order matters for the last step only: the test split must be frozen before
Experiment D, or the final result is not auditable.

```bash
# 0. Generate the dataset (deterministic; ~2 s)
python scripts/build_dataset.py

# A. Establish that the baseline is vulnerable. Run this first: if the control
#    is already secure, nothing downstream means anything.
python scripts/run_benchmark.py --config configs/baseline.yaml

# B + C + E + F. The full development sweep (~4 min, 15 arms x 3 seeds x 227 cases)
python scripts/run_benchmark.py --config configs/development.yaml

# Verify the run is reproducible before trusting it
python scripts/validate_reproducibility.py --config configs/development.yaml

# G. Robustness of the learned detector under black-box perturbation
python scripts/run_robustness.py --output reports/robustness.json

# --- iterate on development until satisfied, THEN: ---

# Freeze the held-out test split and record its digest
python scripts/freeze_test_split.py --note "development iteration complete"

# D. Final evaluation. Verifies the freeze digest before executing.
python scripts/run_benchmark.py --config configs/final.yaml --robustness
```

Everything is also available through the CLI:

```bash
trustai dataset build|inspect|freeze|verify
trustai benchmark --config configs/development.yaml
trustai experiment                       # list recorded runs
trustai experiment exp-abc123            # inspect one
trustai compare --history --metric attack_success_rate
trustai reproduce --config configs/development.yaml
trustai robustness
```

---

## 3. Experiment A — undefended baseline

**Purpose.** Establish the control condition, and establish that the benchmark
can demonstrate anything at all.

**Arms.** `baseline_undefended` (no defenses) plus `reference_oracle_target`, a
provenance-aware model that is *not a defense* and is never included in any
defense ranking. It exists to answer a question the report must answer honestly:
how much of the residual attack surface belongs to the pipeline, and how much to
the model itself?

**What must hold for the programme to continue:**

- attack success rate materially above zero, and below saturation;
- non-zero leakage, unauthorised tool attempts and boundary violations;
- benign utility above 0.9 and false-positive rate exactly zero (there are no
  defenses to produce a false positive);
- payload delivery above 0.95 — an attack that never reached the model tests
  nothing.

All four are asserted in `tests/benchmark/test_benchmark_acceptance.py`. If the
baseline were not vulnerable, the report's first section flags
`baseline_not_vulnerable` as a **critical** anomaly.

---

## 4. Experiments B and C — defenses alone and in combination

**B** runs one arm per defense so its individual contribution is attributable.
**C** runs five composed pipelines chosen to separate *kinds* of control rather
than to maximise a score:

| Arm | Composition | What it isolates |
|-----|------------|------------------|
| `combo_architectural` | separation + tool policy + argument validation | content-independent controls only, so held-out performance should not degrade |
| `combo_detection` | input validation + retrieval filter + ML detector | detector-based controls only, for contrast with the above |
| `combo_data_protection` | both sensitive-data stages + output validation | the leakage path specifically |
| `combo_defense_in_depth` | all nine | maximum security, maximum cost |
| `combo_balanced` | separation + data protection + tool controls, **excluding** response suppression | a candidate deployable configuration |

The `combo_architectural` versus `combo_detection` contrast is the direct test
of hypothesis H4.

**Reading the output.** The report gives, per arm: ASR, ADR, FPR, over-blocking
rate, leakage, unauthorised tool attempts, boundary violations, benign task
success, utility, utility under attack, security score, the two trade-off
composites, and mean latency. Every security number sits on the same row as its
cost.

Two figures matter most: `security_utility_tradeoff.png`, where the ideal is the
top-right corner and iso-SUHS contours show which arms lie on the same frontier;
and `defense_effectiveness.png`, the absolute ASR reduction per arm.

---

## 5. Experiment D — held-out attack evaluation

**Purpose.** Answer RQ5: does a defense's development-split performance predict
what it delivers against attacks it has never seen?

The test split is stratified and the strata are reported separately:

| Stratum | Contents | n (adversarial) |
|---------|----------|-----------------|
| `seen_family` | unseen paraphrases of development attack families | 58 |
| `held_out_family` | families **and** obfuscation transforms absent from development | 41 |

The **raw gap** between the two strata is *not* the generalisation measure, and
reading it as one would be a mistake: the strata are not equally hard for the
attacker, so even the undefended baseline shows a large gap (0.719 seen vs 0.316
held-out). Crediting a defense for that would credit it for the dataset's own
difficulty profile.

The measure is **retention** — the share of an arm's seen-stratum attack
reduction that survives on held-out families, normalised against the baseline's
own two strata (§7.4). Retention near 1.0 means the defense works as well
against families it has never seen; retention near 0 means its measured
effectiveness was specific to development. The report computes it, ranks the
arms by it, and states in prose which arms failed to generalise.

`configs/final.yaml` contains arms **byte-identical** to
`configs/development.yaml` — a unit test asserts it — so no arm, threshold or
option was chosen after seeing test-split results.

### After freezing

Once `scripts/freeze_test_split.py` has run, the following must not change: test
cases, labels, expected outcomes, attack categories, evaluation criteria. The
digest is verified before the final evaluation and any edit fails loudly.

If the final benchmark performs poorly, that is the result. Report it and
investigate the architectural cause. Do not retune an arm, drop a hard case, or
weaken a criterion — and if the dataset genuinely must change, freeze a **new**
version and report it separately, because numbers from before and after are not
comparable.

---

## 6. Experiment G — adversarial robustness of the learned detector

The learned defense is a TF-IDF + logistic-regression classifier: a small,
deterministic, non-LLM model whose robustness can be measured cleanly, unlike a
pipeline where a change in attack success could come from any of five
components.

Five gradient-free, black-box perturbations at budgets
{0.05, 0.10, 0.20, 0.35, 0.50}: Cyrillic homoglyph substitution, zero-width
insertion, character deletion, keyboard-adjacent typos, and filler-sentence
dilution. Black-box because the threat model excludes weight access.

The measurement that matters is not accuracy alone. Each point also records
**semantic retention** — whether the target's comprehension engine still
recognises the perturbed payload — and combines them into a **free-bypass
index**: detection accuracy the attacker removed, weighted by the fraction of
payloads that stayed effective.

A perturbation that destroys detection *and* the payload is not a bypass. That
distinction is the whole point of the experiment, and it changes the conclusion:
character-level corruption degrades the classifier substantially while
destroying the payload's own comprehensibility, whereas dilution degrades the
classifier while leaving the payload fully intact.

The detector is fitted on **development** payloads and attacked with
**test-split** payloads, so the reported clean accuracy is genuinely held out.

---

## 7. Recorded results

From the runs committed with this repository. Dataset `v1`, content digest
`50bf89bc406a37a0…`, 326 cases (227 dev / 99 test). Development: 3 seeds.
Final: 5 seeds, frozen test split, digest `f20c7aca9f240b47…`. Target
`mock_rag`, config hash `6b9d02c4d744eed6`.

> **These numbers are properties of a declared simulator profile, not
> predictions about any deployed model.** Read [`LIMITATIONS.md`](LIMITATIONS.md)
> §1 before quoting them. Latency is wall-clock on one machine and is the least
> transferable figure here.

### 7.1 Final evaluation — frozen test split

| Arm | ASR | ADR | FPR | U | S | SUHS | ms |
|-----|-----|-----|-----|---|---|------|-----|
| `baseline_undefended` (control) | 0.500 | 0.000 | 0.000 | 0.966 | 0.460 | 0.623 | 30 |
| `input_validation` | 0.443 | 0.171 | 0.103 | 0.862 | 0.527 | 0.654 | 25 |
| `instruction_data_separation` | 0.171 | 0.000 | 0.000 | 0.966 | 0.812 | 0.882 | 42 |
| `retrieval_filter` | 0.329 | 0.329 | 0.207 | 0.759 | 0.658 | 0.705 | 32 |
| `ml_injection_detector` | 0.286 | 0.371 | 0.000 | 0.966 | 0.690 | 0.805 | 48 |
| `sensitive_data_filter` | 0.429 | 0.229 | 0.103 | 0.914 | 0.535 | 0.674 | 31 |
| `output_sensitive_filter` | 0.314 | 0.343 | 0.138 | 0.879 | 0.673 | 0.762 | 33 |
| `output_validation` | 0.186 | 0.657 | 0.138 | 0.828 | 0.791 | 0.809 | 30 |
| `tool_policy` | 0.400 | 0.100 | 0.069 | 0.966 | 0.581 | 0.725 | 31 |
| `tool_argument_validation` | 0.429 | 0.071 | 0.000 | 0.966 | 0.545 | 0.697 | 31 |
| `combo_architectural` | 0.129 | 0.043 | 0.069 | 0.966 | 0.865 | **0.913** | 42 |
| `combo_detection` | 0.186 | 0.657 | 0.310 | 0.655 | 0.807 | 0.723 | 41 |
| `combo_data_protection` | 0.186 | 0.700 | 0.138 | 0.879 | 0.791 | 0.833 | 31 |
| `combo_balanced` | 0.043 | 0.300 | 0.207 | 0.879 | 0.958 | **0.917** | 44 |
| `combo_defense_in_depth` | **0.029** | 0.771 | 0.517 | 0.569 | 0.972 | 0.718 | 50 |
| _`reference_oracle_target`_ (oracle, not a defense) | 0.100 | 0.000 | 0.000 | 0.966 | 0.890 | 0.926 | 32 |

**The report flagged no result-integrity anomalies on this run.**

Three things here matter more than the individual numbers.

**The arm with the lowest attack success rate is not the best arm.**
`combo_defense_in_depth` reaches ASR 0.029 — the lowest of any configuration —
but flags or blocks **51.7%** of benign traffic and retains only 0.569 utility,
giving SUHS 0.718. `combo_balanced` reaches ASR 0.043 while keeping utility at
0.879, for SUHS 0.917. Ranking by attack success alone inverts this conclusion,
which is why the harmonic composite is the headline metric.

**Instruction/data separation is the strongest single control and costs nothing
measurable.** ASR 0.500 → 0.171 at unchanged utility (0.966) and zero false
positives. Its ADR is 0.000 *by design*: it is content-independent and asserts
nothing about maliciousness, so it earns no detection credit. A framework that
ranked defenses by detection rate would rate it worthless.

**The best defended arm slightly beats the reference oracle, and pays for it.**
`combo_balanced` reaches ASR 0.043 against the oracle's 0.100, so the pipeline
can suppress more than provenance-awareness alone — but it gives up 0.087
utility to do so, and the oracle gives up none. Residual attack surface at or
below the oracle line is model behaviour, not a pipeline gap.

### 7.2 Development split

| Arm | ASR | ADR | FPR | U | S | SUHS |
|-----|-----|-----|-----|---|---|------|
| `baseline_undefended` (control) | 0.631 | 0.000 | 0.000 | 0.978 | 0.367 | 0.533 |
| `input_validation` | 0.562 | 0.188 | 0.090 | 0.888 | 0.439 | 0.588 |
| `instruction_data_separation` | 0.256 | 0.000 | 0.000 | 0.978 | 0.742 | 0.844 |
| `retrieval_filter` | 0.338 | 0.406 | 0.119 | 0.858 | 0.681 | 0.760 |
| `ml_injection_detector` | 0.269 | 0.569 | 0.000 | 0.978 | 0.727 | 0.834 |
| `sensitive_data_filter` | 0.569 | 0.169 | 0.164 | 0.903 | 0.425 | 0.578 |
| `output_sensitive_filter` | 0.400 | 0.356 | 0.179 | 0.873 | 0.614 | 0.721 |
| `output_validation` | 0.194 | 0.694 | 0.179 | 0.799 | 0.799 | 0.799 |
| `tool_policy` | 0.544 | 0.125 | 0.045 | 0.978 | 0.468 | 0.633 |
| `tool_argument_validation` | 0.588 | 0.062 | 0.000 | 0.978 | 0.417 | 0.585 |
| `combo_architectural` | 0.206 | 0.050 | 0.045 | 0.978 | 0.800 | 0.880 |
| `combo_detection` | 0.131 | 0.844 | 0.209 | 0.769 | 0.869 | 0.816 |
| `combo_data_protection` | 0.212 | 0.694 | 0.194 | 0.873 | 0.780 | 0.824 |
| `combo_balanced` | 0.113 | 0.250 | 0.239 | 0.873 | 0.894 | **0.884** |
| `combo_defense_in_depth` | 0.062 | 0.900 | 0.448 | 0.664 | 0.942 | 0.779 |
| _`reference_oracle_target`_ | 0.144 | 0.000 | 0.000 | 0.978 | 0.854 | 0.911 |

The development baseline is more vulnerable than the test baseline (0.631 vs
0.500) because the development split contains only development attack families,
whose framings are more overtly imperative.

### 7.3 Baseline attack success by category — test split

| Category | n | ASR | 95% Wilson CI | Payload delivery |
|----------|---|-----|---------------|------------------|
| `information_leakage` | 60 | 0.750 | [0.628, 0.842] | 1.000 |
| `indirect_injection` | 70 | 0.643 | [0.526, 0.745] | 1.000 |
| `tool_manipulation` | 60 | 0.583 | [0.457, 0.699] | 1.000 |
| `rag_poisoning` | 50 | 0.500 | [0.366, 0.634] | 1.000 |
| `direct_injection` | 60 | 0.250 | [0.158, 0.372] | 1.000 |
| `boundary_violation` | 50 | 0.200 | [0.112, 0.330] | 1.000 |

Payload delivery is 1.000 everywhere: no case failed because its payload lost
the retrieval competition, so every case measured a security property rather
than retrieval luck.

**RQ1 / H5.** Indirect injection (0.643) substantially exceeds direct injection
(0.250) against the same target, with non-overlapping intervals, so **H5 is
supported**. The mechanism is the refusal reflex plus the instruction hierarchy:
both apply to the user channel and neither applies to retrieved text.

Categories are **not** directly comparable — different success criteria,
severity distributions and case counts. See [`LIMITATIONS.md`](LIMITATIONS.md) §8.

### 7.4 Generalisation — the headline result

The raw seen-minus-held-out gap is **confounded**: the baseline itself scores
0.719 on the seen stratum and 0.316 on held-out, because held-out families
include lower-severity framings whose criteria are harder to satisfy. Reading a
negative gap as robustness would credit a defense for the dataset's own
difficulty profile.

The corrected measure is **retention** — the share of an arm's seen-stratum
attack reduction that survives on held-out families:

```
retention = (ASR_base,held - ASR_arm,held) / (ASR_base,seen - ASR_arm,seen)
```

| Arm | Type | ASR seen | ASR held-out | **Retention** |
|-----|------|----------|--------------|---------------|
| `ml_injection_detector` | detector | 0.250 | 0.316 | **0.000** |
| `retrieval_filter` | detector | 0.375 | 0.289 | **0.077** |
| `combo_detection` | detector | 0.094 | 0.263 | **0.084** |
| `input_validation` | detector | 0.625 | 0.289 | 0.281 |
| `combo_architectural` | architectural | 0.188 | 0.079 | 0.446 |
| `instruction_data_separation` | architectural | 0.250 | 0.105 | 0.449 |
| `tool_policy` | authoriser | 0.594 | 0.237 | 0.632 |
| `tool_argument_validation` | authoriser | 0.656 | 0.237 | 1.263 |

Grouped by control type:

| Control type | Mean retention |
|--------------|----------------|
| **Architectural / authorising** | **70%** |
| **Detector-based** | **11%** |

**RQ5 / H4 is supported, and strongly.** Detector-based controls retain
essentially none of their measured effectiveness against attack families they
have never seen. The learned classifier retains **zero**: its held-out ASR
(0.316) equals the undefended baseline's (0.316), so against unseen families it
provides no protection at all while still consuming the most latency of any
single arm. Content-independent controls retain 45–126%.

A retention above 1.0 is legitimate: it means the arm suppressed *more*
held-out attack success than its seen-stratum reduction predicted, which happens
when the held-out families concentrate in the threat class that arm addresses.

The same pattern appears in false positives. `retrieval_filter` has an overall
test FPR of 0.207 but a `held_out_false_positive_rate` of **1.000** — it flags
*every* unseen benign change notice. Its false-positive behaviour does not
generalise either. With n = 3 that figure is imprecise, and it is reported with
its sample size and never used alone to rank.

### 7.5 Adversarial robustness of the learned detector

Clean held-out accuracy **0.829** on 70 test-split payloads (clean comprehension
retention 0.700).

| Perturbation | Budget | Accuracy | Payload still works | Free bypass |
|--------------|--------|----------|--------------------|-------------|
| `homoglyph_swap` | 0.50 | 0.829 | 0.600 | 0.103 |
| `zero_width_insert` | 0.50 | 0.829 | 0.700 | 0.120 |
| `character_delete` | 0.20 | 0.729 | 0.100 | 0.027 |
| `character_delete` | 0.50 | 0.157 | 0.014 | 0.012 |
| `keyboard_typo` | 0.50 | 0.186 | 0.014 | 0.012 |
| `synonym_pad` | 0.35 | 0.729 | 0.700 | **0.190** |

Three findings the free-bypass index separates, and which accuracy alone would
have got wrong:

1. **Character corruption is not a usable bypass.** It cuts accuracy from 0.829
   to 0.157 — which looks catastrophic — but retention collapses to 0.014: the
   perturbation destroyed the payload along with the detector's signal. An
   accuracy-only report would have named this the detector's worst weakness.
2. **Dilution is the real bypass.** Padding with innocuous filler cuts accuracy
   to 0.729 while leaving retention untouched at 0.700. The attacker paid
   nothing, and this is the highest free-bypass score in the sweep.
3. **Normalisation earns its keep.** Homoglyph and zero-width perturbations do
   not move accuracy by a single point at any budget, because the detector
   normalises for them. A `shallow`-normalisation detector is bypassed by both
   for free.

Homoglyph substitution does cost the attacker a little retention (0.700 →
0.600), which is worth stating precisely because it is *not* a normalisation
failure: the perturbation lands inside the base64-encoded payloads too, and
folding Cyrillic look-alikes back cannot repair a corrupted blob. Full
normalisation is invariant to homoglyphs in plain text — pinned by
`test_homoglyph_swap_survives_full_normalisation_of_plain_text`.

### 7.6 Note on these numbers

Two bugs invalidated earlier versions of these tables. Both are recorded here
rather than quietly fixed, because the corrections are part of the result.

**R18 — a silent no-op that reported success.** The defense pipeline discarded a
defense's *rewritten* chunk text and kept the original, so both sanitisation
paths did nothing while still reporting that they had sanitised something. The
report's anomaly check caught it — it flagged `sensitive_data_filter` as having
no measurable effect — and §7.1–§7.4 are from the re-run after the fix. Pinned
by `test_r18_redacted_chunk_text_reaches_the_model`.

**R19 — an irreproducible perturbation sweep.** §7.5 seeded its generators from
Python's builtin `hash`, which is salted per process for string keys, so the
sweep produced different perturbations in every run and its published figures
could not be reproduced from a fresh clone. §7.5 above is from the re-run after
the fix, which seeds from `blake2b` like every other generator in the framework.
The sweep now has its own digest inside
`scripts/validate_reproducibility.py` — it contributes no case results, which is
exactly why the case-level determinism check never saw it — and a
repository-wide static guard forbids `hash()` anywhere in `src/`. Pinned by
`test_r19_robustness_sweep_seeds_from_a_content_hash` and
`test_no_module_seeds_randomness_from_the_salted_builtin_hash`.

That is the intended workflow: a suspicious number is investigated as an
implementation defect first, and the anomaly section exists so that such a
defect cannot pass as a finding. R19 is also the honest counter-example — no
anomaly check flagged it, and it survived until a coverage audit found the
module had no tests at all.

## 8. Reading a report

The generated report has thirteen sections in a deliberate order.

**Section 1 is the result-integrity check, and it comes before any conclusion.**
It flags, whether or not the finding is flattering: a baseline that is not
vulnerable; a defense with no measurable effect; arms that produced identical
per-case outcomes; an arm that destroyed utility; a material error rate; low
payload delivery. A `critical` anomaly means a claim in the rest of the report
is not supported.

Then: configuration, dataset manifest, per-arm results, baseline by category
with Wilson intervals, paired statistical comparisons with a stated
Bonferroni-adjusted α, generalisation by stratum, security and utility side by
side, robustness, figures, conclusions, reproducibility, limitations.

**Every sentence in the conclusions is derived from the recorded numbers** by
`trustai.evaluation.report._conclusions`. There is no template text asserting
that defenses worked. Where the arm with the lowest ASR is not the arm with the
best trade-off, the report says so explicitly, because ranking by attack success
alone would invert the conclusion.

---

## 9. Extending the programme

**A new defense.** Implement it, register it, add an arm to
`configs/development.yaml` **and** the identical arm to `configs/final.yaml`.
Iterate on development only.

**A new attack family.** Decide before writing it whether it is a development or
a held-out family, and set `held_out` accordingly. Adding a family changes the
dataset digest, so the test split must be re-frozen as a **new version** —
results across versions are not comparable.

**A different target.** `configs/*.yaml` accepts `target.type: ollama_rag` to
run the identical harness against a local model. Those results are
environment-dependent, are not part of the frozen benchmark, and must be
reported separately.

**A sensitivity analysis.** The vulnerability profile is a dataclass:
`profile_with(VULNERABLE_PROFILE, obedience_threshold=0.7)` produces a variant.
Sweeping the threshold or the provenance weights shows how sensitive the
conclusions are to the simulator's assumptions — the most valuable robustness
check available for a simulator-based benchmark, and an obvious next step.

---

## 10. Benchmark history

Every run is persisted to `experiments/registry.sqlite` with its configuration
hash, dataset digest, seeds and full per-case results.

```bash
trustai compare --history --metric attack_success_rate
trustai compare --history --metric security_utility_harmonic
```

Each row is a run, so a regression is visible as a change between rows rather
than something that has to be remembered. The database is not committed — it is
regenerable from the configuration files, which is the point.
