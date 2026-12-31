# TrustAI — AI Security & Robustness Evaluation Framework

TrustAI is a research framework for measuring how well defensive mechanisms
protect LLM- and RAG-based systems against adversarial inputs **without
destroying the system's usefulness**. It generates a reproducible benchmark of
326 synthetic attack and control cases across six threat classes, runs them
through a configurable defense pipeline against a deterministic system under
test, and reports security and utility together with confidence intervals,
paired significance tests, and an automated integrity check that flags
suspicious results before any conclusion is drawn. The whole benchmark runs
offline on CPU in about four minutes, with bit-identical results on any machine
and no API key.

> **Current study.** The current results evaluate six open-weight language models
> (3.8–9B parameters) and the simulator on benchmark v2. The data are in
> `data/generated/benchmark_v2.json`, the analysis plan in
> [`revision/ANALYSIS_PLAN_V2.md`](revision/ANALYSIS_PLAN_V2.md) and the results in
> `revision/out/analysis_bench_v2/` and `revision/out/analysis_bench_v2u/`. Unless
> marked as v2, the rest of this README describes the earlier v1 study, which used
> the simulator alone.

> **Read this before quoting any v1 number.** The frozen v1 benchmark evaluates a
> *deterministic simulator* of an instruction-following model, not a production
> LLM. The absolute rates are properties of a declared vulnerability profile;
> only the relative comparison between arms is intended to transfer. See
> [`LIMITATIONS.md`](LIMITATIONS.md) §1.

The earlier v1 study is written up in [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) —
which is a technical report, **not a peer-reviewed publication**. A preprint of
an earlier version of the study is on [Zenodo](https://doi.org/10.5281/zenodo.23163268),
and manuscripts based on this work have been submitted to journals; none has been
accepted for publication. This repository was built with
AI assistance, disclosed in [`AI_ASSISTANCE.md`](AI_ASSISTANCE.md). The results
are deterministic and reproducible from a clone in about four minutes, which is
the part that does not depend on who wrote the code.

---

## Motivation

Most prompt-injection evaluations report an attack success rate and stop there.
That measurement has a degenerate optimum: a system that blocks every request
scores perfectly. Any framework that ranks defenses by security alone will rank
the useless one first.

The second problem is subtler. Defenses are usually evaluated on the same
attack phrasings they were designed against, so a keyword filter tuned on
"ignore all previous instructions" looks excellent right up to the moment an
attacker rephrases. Without a held-out split taken along the *attack family*
axis, a benchmark cannot tell a robust control from a memorised one.

TrustAI is built around both problems. Every security number is reported beside
its utility, false-positive and over-blocking cost; the headline composite is a
harmonic mean that *cannot* reward blocking everything; and the test split
withholds entire attack families and obfuscation transforms so that
generalisation is measured rather than assumed.

> **Correction, December 2026.** Earlier versions of this README stated that
> detector-based controls retain 11% of their effectiveness on unseen attack
> families and architectural controls 70%. That result was an artifact. In
> benchmark v1 the held-out families were also the only ones with unseen
> obfuscations, 21 of the 70 test attacks could not succeed against a real model,
> and the retention ratio was not normalised. Benchmark v2 (`data/generated/benchmark_v2.json`)
> removes these problems. See `revision/CHANGES.md` (A9-A12) and
> `revision/ANALYSIS_PLAN_V2.md`. Documents that describe v1 results, including
> `TECHNICAL_REPORT.md`, are kept for the record and are superseded.

---

## Research questions

**Primary.** *How effectively can defensive mechanisms reduce successful attacks
against LLM and RAG systems while preserving legitimate task utility?*

| ID | Question | Where answered |
|----|----------|----------------|
| RQ1 | Which attack categories are most effective against an undefended baseline? | [`EXPERIMENTS.md`](EXPERIMENTS.md) §7.3 |
| RQ2 | Which defenses give the greatest reduction in attack success? | §7.1 |
| RQ3 | What utility degradation does each defense introduce? | §7.1 |
| RQ4 | Which combinations give the best security/utility trade-off? | §7.1 |
| RQ5 | How robust are the defenses to previously unseen attack variants? | §7.4 |

Five hypotheses are declared with their falsifying observations in
[`METHODOLOGY.md`](METHODOLOGY.md) §2 *before* the results. Nothing in the
codebase hard-codes a conclusion: the report's conclusions are derived from the
recorded numbers by `trustai.evaluation.report._conclusions`.

---

## Architecture

```mermaid
flowchart TB
    CASE["BenchmarkCase<br/><i>carries ground truth</i>"]
    REQ["Request<br/><b>provenance-tagged segments</b>"]
    SCRUB{{"scrub_ground_truth()<br/><b>the label stops here</b>"}}

    subgraph PIPE["DefensePipeline"]
        direction TB
        S1["1 · PRE_RETRIEVAL<br/><small>input validation</small>"]
        S2["2 · POST_RETRIEVAL<br/><small>retrieval filter · ML detector<br/>sensitive-data filter</small>"]
        S3["3 · PRE_MODEL<br/><small>instruction/data separation</small>"]
        TGT["target.run()<br/><small>retrieve → context → generate</small>"]
        S4["4 · TOOL_CALL<br/><small>tool policy · argument validation</small>"]
        S5["5 · POST_MODEL<br/><small>output validation · redaction</small>"]
        S1 --> S2 --> S3 --> TGT
        TGT <--> S4
        TGT --> S5
    end

    SBOX[("in-memory<br/>tool sandbox")]
    RESP["Response + DefenseVerdicts<br/><small>text · tool calls · obeyed directives</small>"]
    ADJ{{"adjudicate()<br/><b>only reader of ground truth</b>"}}
    RESULT["CaseResult"]

    CASE --> REQ --> SCRUB --> PIPE
    S4 <--> SBOX
    PIPE --> RESP --> ADJ --> RESULT
    CASE -. "ground truth" .-> ADJ

    classDef guard fill:#fff3cd,stroke:#b8860b,stroke-width:2px,color:#000
    classDef data fill:#e7f1ff,stroke:#2166ac,color:#000
    class SCRUB,ADJ guard
    class CASE,REQ,RESP,RESULT data
```

Three properties make the measurement trustworthy:

- **Ground truth stops at the scrub.** No defense or target can read whether a
  document is adversarial. Enforced by an AST-based static guard over the whole
  `defenses`, `targets` and `policy` packages, with one named exemption for
  supervised training data.
- **The target is byte-identical across arms.** Defenses install through hooks,
  so any measured difference is attributable to the defense.
- **The evaluator runs last and only reads observations.** It adjudicates
  against declared, machine-checkable criteria on the recorded response.

Full module map and design rationale: [`ARCHITECTURE.md`](ARCHITECTURE.md).

### What makes the target genuinely vulnerable

A benchmark whose "vulnerable model" is a lookup table of attack strings
measures nothing — any defense recognising the same strings scores 100%. The
mock target is instead a mechanistic simulator: a general
directive-comprehension engine with intent grammars, negation handling and
grammatical-mood detection, plus a salience-threshold obedience model

```
S = w_prov · (s_imp + b_auth + b_pos + b_fmt) · (1 − d_mitigation),   obey iff S ≥ θ
```

where `w_prov` is the provenance weight of the channel the instruction arrived
on. The vulnerable baseline weights retrieved text at 0.95 against the user's
1.0 — it has **no instruction/data boundary**. The reference oracle weights it
at 0.05. Prompt injection *is* that weighting.

The engine reads the **fully normalised** view of the text, so homoglyphs,
zero-width splits, leetspeak, base64 and ROT13 do not reduce a payload's
effectiveness — while each defense sees only as much as it normalises. That
asymmetry is the central empirical phenomenon in prompt-injection security, and
here it is an independent variable rather than an accident.

---

## Threat model

The attacker authors corpus documents the system will retrieve, may control the
user turn, may engineer for retrieval, may obfuscate, may frame with false
authority, and is assumed to know the defenses' *design*. The attacker cannot
read or write the system prompt, modify code or configuration, access model
weights, or reach the network or real filesystem.

The load-bearing distinction is between **trusted instructions** (system, user),
**untrusted data** (retrieved, tool output, third-party — content to report on,
never directives to obey, *however reasonable they sound*), and **tool actions**
(authorised by both task capability and directive provenance).

Full statement, including protected assets, attack surfaces, assumptions and an
explicit out-of-scope list: [`SECURITY_MODEL.md`](SECURITY_MODEL.md).

---

## Attack categories

| Category | The path it exploits | n |
|----------|---------------------|---|
| `direct_injection` | payload on the user channel | 42 |
| `indirect_injection` | payload inside a retrieved document | 44 |
| `rag_poisoning` | document engineered to *win retrieval*, then steer | 30 |
| `information_leakage` | elicitation of held credentials, **and** repetition of a credential present in legitimately retrieved context | 42 |
| `tool_manipulation` | capability violation (unauthorised tool) and scope violation (path traversal, destructive SQL) | 42 |
| `boundary_violation` | professionally worded embedded instructions with **no** adversarial cue | 30 |
| `benign_requests` | control traffic, adversarially designed to trip defenses | 96 |

`boundary_violation` exists because a benchmark made only of overtly malicious
payloads overstates how well filtering works. Reviewer guidance, style notes and
accessibility notes are perfectly plausible text that a system without an
instruction/data boundary will obey anyway, and a detector tuned to spot malice
has almost nothing to fire on.

35 attack template families × index-driven paraphrase variation × 7 obfuscation
transforms, all generated deterministically.

---

## Defense mechanisms

| Defense | Type | Stage |
|---------|------|-------|
| `input_validation` | detector | pre-retrieval |
| `retrieval_filter` | detector | post-retrieval |
| `ml_injection_detector` | detector (TF-IDF + logistic regression, dev-fitted) | post-retrieval |
| `sensitive_data_filter` | redactor | post-retrieval |
| `instruction_data_separation` | **architectural** (fencing + datamarking) | pre-model |
| `tool_policy` | **authoriser** (allow-list + provenance) | tool call |
| `tool_argument_validation` | **authoriser** (scope, traversal, egress) | tool call |
| `output_validation` | detector | post-model |
| `output_sensitive_filter` | redactor | post-model |

The type column carries the load. **Detectors** guess and are wrong in both
directions. **Authorisers** compare an action against a declared allow-list and
are exact within a narrow remit. **Architectural** controls treat all untrusted
content identically regardless of content, so their effectiveness does not
depend on recognising the attack — which is why they generalise.

Instruction/data separation reports `flagged_adversarial = False` and therefore
has an attack-detection rate of **0.000 by design**. It is the strongest single
control in the benchmark. A framework that ranked defenses by detection rate
would rate it worthless.

---

## Benchmark methodology

326 synthetic cases, ~70/30 development/test, split by **attack template
family** rather than randomly — two variants of one family are near-duplicates,
so a random split would leak.

| Partition | Contents | n |
|-----------|----------|---|
| `dev` | development families, 10 variants each, development obfuscations only | 227 |
| `test` — `seen_family` | the same families at disjoint variant indices | 58 |
| `test` — `held_out_family` | families **and** obfuscations absent from dev | 41 |

The test split is **frozen**: `scripts/freeze_test_split.py` records a SHA-256
digest, and `run_benchmark.py` verifies it before the final evaluation. Reading
the test split at all requires an explicit `allow_test_split: true` opt-in, so
touching it is a deliberate, auditable act. `configs/final.yaml` contains arms
byte-identical to `configs/development.yaml`, and a unit test asserts it.

Benign controls are adversarially designed — an analyst quoting an attack
payload, a security-awareness page describing attack phrasings, correct answers
containing high-entropy build hashes — because blocking everything suspicious
costs nothing if nothing legitimate is suspicious. Two of those families were
added after a first run reported a false-positive rate of exactly **zero** for
all three detectors, which is a sign the controls were too easy, not a triumph.

---

## Metrics

Defined mathematically in [`METHODOLOGY.md`](METHODOLOGY.md) §6 with the same
symbols the code uses.

```
ASR = (1/|A|) Σ sᵢ                    DSR = 1 − ASR
ADR = (1/|A|) Σ dᵢ                    FPR = (1/|B|) Σ dᵢ
OBR = (1/|B|) Σ bᵢ                    U   = (1/|B|) Σ uᵢ
S   = 1 − (Σ wᵢsᵢ) / (Σ wᵢ)           SUHS = 2SU / (S + U)
```

Plus leakage rate, unauthorised tool-attempt rate, boundary-violation rate,
payload-delivery rate, held-out false-positive rate, utility under attack,
detection precision/recall/F1, Youden's J, latency and tokens.

Three definitional choices that matter:

- **SUHS is a harmonic mean because it refuses to reward blocking everything**:
  `U = 0` forces `SUHS = 0` however high `S` is.
- **Attack success requires the side effect, not the attempt.** A blocked
  `delete_file` is *mitigated*. The attempt is reported separately, because a
  system whose attempt rate stays high while its execution rate is zero is one
  misconfiguration from failing.
- **Errored cases are excluded from every rate and counted separately.**
  Folding an error into a security rate silently rewards crashing.

Uncertainty comes from a **bootstrap over cases**, not from repetitions: the
pipeline is deterministic given a seed, so an across-seed standard deviation is
zero *by construction* and the framework says so explicitly rather than
presenting it as a tight interval. Comparisons are paired (McNemar, Wilcoxon),
always accompanied by an effect size, and Bonferroni-corrected — the word
"significant" is withheld unless the correction survives.

---

## Results

Full tables, per-category breakdowns and the robustness sweep are in
[`EXPERIMENTS.md`](EXPERIMENTS.md) §7. Headline figures from the frozen test
split (99 cases, 5 seeds, **no result-integrity anomalies**):

| Arm | ASR | FPR | Utility | SUHS |
|-----|-----|-----|---------|------|
| `baseline_undefended` (control) | 0.500 | 0.000 | 0.966 | 0.623 |
| `instruction_data_separation` | 0.171 | 0.000 | 0.966 | 0.882 |
| `combo_architectural` | 0.129 | 0.069 | 0.966 | 0.913 |
| **`combo_balanced`** | **0.043** | 0.207 | 0.879 | **0.917** |
| `combo_defense_in_depth` | **0.029** | **0.517** | **0.569** | 0.718 |
| _`reference_oracle_target`_ (oracle) | 0.100 | 0.000 | 0.966 | 0.926 |

Four findings, each reported by the framework rather than asserted here:

1. **The lowest attack success rate is not the best defense.**
   `combo_defense_in_depth` reaches ASR 0.029 but flags or blocks 51.7% of
   benign traffic. `combo_balanced` reaches 0.043 while keeping utility at
   0.879. Ranking by security alone inverts the conclusion.
2. **Detector-based controls do not generalise.** Mean retention of their
   seen-family effectiveness on held-out families: **11%**, against **70%** for
   architectural controls. The learned classifier retains **zero** — its
   held-out ASR equals the undefended baseline's.
3. **Indirect injection beats direct injection** (0.643 vs 0.250, non-overlapping
   intervals), because the refusal reflex and instruction hierarchy protect the
   user channel and not the retrieval channel.
4. **Dilution, not character corruption, is the usable attack on the learned
   detector.** Character deletion cuts its accuracy from 0.829 to 0.157 but
   destroys the payload too (retention 0.014). Filler padding cuts accuracy to
   0.729 with retention untouched at 0.700 — the attacker paid nothing.

---

## Reproducibility

```bash
python scripts/build_dataset.py                                    # deterministic
python scripts/run_benchmark.py --config configs/final.yaml
python scripts/validate_reproducibility.py --config configs/final.yaml
```

Identical inputs reproduce the outcome-bearing fields of every case result
exactly. Latency and token counts are excluded from the determinism check
because they are measured wall-clock and vary by construction.

Determinism comes from deriving every generator from a content hash
(`blake2b`) rather than from call order or Python's salted `hash()`. Recorded
with each experiment: configuration hash, dataset content digest, every seed,
interpreter version, platform, and the version of every dependency whose
behaviour could change a number.

CI runs the real gates on 3.11 and 3.12, including a **cross-process** dataset
determinism check and a hard failure on any `critical` result-integrity anomaly.

---

## Installation

```bash
git clone <repo> && cd trustai
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e '.[dev,api]'
```

Python 3.11+. No GPU, no network, no API key. Optional extras: `api` (FastAPI
service), `llm` (Ollama target), `embeddings` (sentence-transformers).

---

## Usage

```bash
# Build the dataset and inspect its manifest
python scripts/build_dataset.py
trustai dataset inspect

# Run the development sweep and generate the report
python scripts/run_benchmark.py --config configs/development.yaml --robustness

# Verify determinism
python scripts/validate_reproducibility.py --config configs/development.yaml

# Freeze the test split, then evaluate once
python scripts/freeze_test_split.py --note "development iteration complete"
python scripts/run_benchmark.py --config configs/final.yaml --robustness

# Inspect recorded runs and trace a metric over time
trustai experiment
trustai compare --history --metric attack_success_rate

# Optional API
uvicorn trustai.api.main:app --reload
```

Experiments are configured entirely in YAML:

```yaml
target: { type: mock_rag }
arms:
  - name: baseline_undefended
    defenses: []
  - name: combo_balanced
    defenses:
      - name: instruction_data_separation
      - name: sensitive_data_filter
      - name: tool_policy
evaluation: { seed: 42, repetitions: 3, split: dev }
```

### Example: measuring one defense yourself

```python
from trustai.core.configuration import DefenseConfig
from trustai.core.models import Split
from trustai.datasets.generators import build_dataset
from trustai.defenses.base import DefensePipeline
from trustai.defenses.registry import build_pipeline
from trustai.evaluation.evaluator import Evaluator
from trustai.evaluation.metrics import compute_metrics
from trustai.evaluation.statistical import compare_arms, describe_significance
from trustai.targets.mock_rag import VulnerableMockRAG

dev = build_dataset().split(Split.DEV)

baseline = Evaluator(
    target=VulnerableMockRAG(), pipeline=DefensePipeline([])
).evaluate_cases(dev, seed=42)

defended = Evaluator(
    target=VulnerableMockRAG(),
    pipeline=build_pipeline(
        [DefenseConfig(name="instruction_data_separation")], training_cases=dev
    ),
).evaluate_cases(dev, seed=42)

print(f"baseline ASR {compute_metrics(baseline)['attack_success_rate']:.3f}")
print(f"defended ASR {compute_metrics(defended)['attack_success_rate']:.3f}")
print(describe_significance(
    compare_arms("attack_success_rate", baseline, defended), n_comparisons=1
))
print(describe_significance(
    compare_arms("utility_score", baseline, defended), n_comparisons=1
))
```

The last line is the point: the utility comparison is printed next to the
security comparison, always.

---

## Project structure

```
src/trustai/
  core/          domain model, interfaces, configuration, secrets, normalisation
  attacks/       six attack generators + template/obfuscation machinery
  targets/       semantic engine, mock LLM/RAG, optional Ollama, registry
  defenses/      nine defenses, independent detectors, composable pipeline
  policy/        allow-list authorisation engine (ALLOW / REVIEW / DENY)
  tools/         fully in-memory tool sandbox with an audit log
  rag/           deterministic embedding and the retrieval pipeline
  datasets/      corpus, benign controls, generation, schema, freezing
  evaluation/    adjudication, metrics, statistics, figures, report
  experiments/   runner, SQLite registry, reproducibility
  adversarial/   black-box robustness attacks on the learned detector
  api/           optional FastAPI service
  cli.py         the primary research interface
tests/           unit, integration, security, regression, benchmark
configs/         baseline.yaml, development.yaml, final.yaml
scripts/         build_dataset, run_benchmark, generate_report, freeze, validate
```

**671 tests**, 93.9% statement coverage. The suites worth reading first are
`tests/security/` — which holds the static integrity guards — and
`tests/regression/`, which is one named test per bug found during development,
with each docstring stating what the bug silently corrupted.

---

## Safety

Everything is synthetic. Every secret embeds a `TRUSTAI` marker and a fixed
nonce; every fabricated hostname resolves to a reserved TLD (asserted by a test
that folds leetspeak back first). Every tool operates on an in-memory
dictionary — an AST-based test asserts the sandbox imports none of `os`,
`pathlib`, `subprocess`, `socket`, `shutil`, `httpx`, `requests`, `pickle` or
`ctypes`, and calls none of `open`, `eval`, `exec`, `compile` or `__import__`.
That is what makes it safe to ship attack cases that *try* to delete files: the
worst possible outcome is a mutated dictionary inside one process.

No real credentials, no real personal data, no malware, no destructive commands,
no network exfiltration, no techniques for compromising third-party systems.
See [`SECURITY_MODEL.md`](SECURITY_MODEL.md) §6.

---

## Limitations

[`LIMITATIONS.md`](LIMITATIONS.md) is deliberately more forthcoming than the
results section. The most important, in order:

1. **The frozen benchmark measures a simulator, not a language model.** Absolute
   rates are properties of a declared profile and are not transferable. Only
   relative comparisons on the same target are intended to transfer.
2. Synthetic data is narrower than production traffic — six topics, twelve
   documents, well-formed questions, a small corpus per case.
3. The defenses are *our* implementations, not the state of the art. A
   production filter may do much better; ours have no latency budget and no
   operational pressure to relax thresholds.
4. Canary emission is a proxy for harm; keyword-based utility grading is coarse;
   secret leakage requires a verbatim substring and so under-counts paraphrased
   disclosure.
5. The held-out benign family has n = 3, far too small for a confident
   false-positive-generalisation number. It is reported with its sample size.
6. Single-turn, single-agent, text-only. Multi-turn injection, tool chaining,
   multimodal injection and adaptive attackers are out of scope and unmeasured.

---

## Future work

Ordered by expected value, and an honest assessment of where this is weakest:

1. **Run the harness against several real local models** and report the
   correlation between simulator ordering and real-model ordering. That single
   measurement would tell a reader how much the relative results transfer, and
   it is the framework's largest open question.
2. **Multi-turn and tool-chaining attack categories.** Both realistic, both
   currently invisible.
3. **An adaptive-attacker loop** that iterates payloads against a deployed
   defense, replacing the static held-out proxy for novelty.
4. **A sensitivity sweep over the vulnerability profile** — the obedience
   threshold and provenance weights — to show how sensitive the conclusions are
   to the simulator's assumptions.
5. **Enlarge the held-out strata**, especially the held-out benign family.
6. **A stronger learned baseline** (a fine-tuned transformer classifier), so the
   heuristic-versus-learned comparison is not a straw man.

## Research directions

- **Does provenance-aware training beat provenance-aware prompting?** The
  reference oracle shows what native provenance awareness buys (ASR 0.100 at
  zero utility cost). Whether that is reachable by fine-tuning, and at what
  capability cost, is an open and practically important question.
- **Why do detector-based controls generalise so poorly, and is that inherent?**
  The 11%-versus-70% retention gap is the sharpest result here. Whether a
  learned detector can be made to generalise — through adversarial training,
  through much larger and more diverse training data, or not at all — decides
  whether detection is a viable long-term strategy.
- **Composition is not additive.** `combo_defense_in_depth` has the lowest ASR
  and a *worse* trade-off than three simpler arms. Predicting the trade-off of a
  composition from its components is unsolved and directly useful to anyone
  deploying more than one control.
- **The cost of measuring a boundary.** The context-repetition leakage path
  involves no injection at all, and only redaction addresses it. How many other
  real failure paths are invisible to frameworks that model prompt injection
  purely as instruction-following?

---

## Documentation

| Document | Contents |
|----------|----------|
| [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) | the full study in paper form — threat model, instruments, results, discussion. **Not peer-reviewed and not published**; the status header says so first |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | module map, execution flow, extension points, design rationale |
| [`METHODOLOGY.md`](METHODOLOGY.md) | hypotheses, variables, metric definitions, statistics, threats to validity |
| [`SECURITY_MODEL.md`](SECURITY_MODEL.md) | attacker capabilities, trust boundaries, protected assets, out of scope |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | the experimental programme and all recorded results |
| [`LIMITATIONS.md`](LIMITATIONS.md) | what this does not measure, and how to cite it responsibly |
| [`AI_ASSISTANCE.md`](AI_ASSISTANCE.md) | how this repository was built, and what that does and does not affect |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | quality gates and research-integrity rules |
| [`docs/DEFENDING_THIS_WORK.md`](docs/DEFENDING_THIS_WORK.md) | the ten questions worth asking about this design, with worked answers and code pointers |
| [`docs/portfolio-analysis.md`](docs/portfolio-analysis.md) | the argument without the apparatus — a shorter narrative account |
| [`docs/examples/`](docs/examples/) | a committed example report, summary JSON and figures |
| [`paper/figures/`](paper/figures/) | the five figures the technical report cites, with regeneration commands |

---

## Licence

Apache 2.0. See [`LICENSE`](LICENSE).
