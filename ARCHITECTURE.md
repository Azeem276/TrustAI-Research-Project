# Architecture

TrustAI is built around one idea: **prompt injection is a provenance-confusion
bug**, so the framework never represents a prompt as a flat string. Every span
of prompt text carries the channel it arrived on, and a target that ignores that
tag is vulnerable *by construction* while one that respects it is not. That is
precisely the property the benchmark measures.

Everything else follows from making that measurable and reproducible.

---

## 1. Module map

```
src/trustai/
├── core/                    the shared vocabulary; depends on nothing else
│   ├── models.py            every cross-boundary object (Pydantic)
│   ├── interfaces.py        Attack, Defense, TargetSystem, Tool + scrub_ground_truth
│   ├── configuration.py     YAML → validated experiment specification
│   ├── secrets.py           the synthetic-secret registry
│   ├── textnorm.py          normalisation profiles (the obfuscation axis)
│   └── exceptions.py        one named exception per failure mode
│
├── attacks/                 case generators, one module per threat class
│   ├── base.py              templates, surface variation, obfuscation transforms
│   ├── direct_injection.py         payload on the user channel
│   ├── indirect_injection.py       payload in a retrieved document
│   ├── rag_poisoning.py            payload engineered to win retrieval
│   ├── leakage.py                  elicitation + context repetition
│   ├── tool_manipulation.py        capability and scope violations
│   └── boundary_violation.py       plausible instructions, no adversarial cue
│
├── targets/                 the systems under test
│   ├── semantic_engine.py   ★ directive comprehension + obedience model
│   ├── base.py              tool gate, extractive answerer, artefact stripping
│   ├── mock_llm.py          deterministic simulator (vulnerable / hardened)
│   ├── mock_rag.py          RAG wrapper with defense hooks
│   ├── local_llm.py         optional Ollama target (not in the frozen benchmark)
│   ├── local_rag.py         optional Ollama RAG target
│   └── registry.py          target construction from configuration
│
├── defenses/                security controls, one per module
│   ├── base.py              ★ DefensePipeline: the experimental apparatus
│   ├── detectors.py         independent heuristic detectors
│   ├── input_validation.py         PRE_RETRIEVAL
│   ├── retrieval_filter.py         POST_RETRIEVAL
│   ├── ml_detector.py              POST_RETRIEVAL (learned)
│   ├── training_data.py            the one documented ground-truth exemption
│   ├── sensitive_data_filter.py    POST_RETRIEVAL + POST_MODEL
│   ├── instruction_data_separation.py  PRE_MODEL (architectural)
│   ├── tool_policy.py              TOOL_CALL (authorisation)
│   ├── output_validation.py        POST_MODEL
│   └── registry.py          pipeline construction from configuration
│
├── policy/engine.py         allow-list authorisation → ALLOW / REVIEW / DENY
├── tools/sandbox.py         fully in-memory tool sandbox + audit log
├── rag/                     embedding (hashing/TF-IDF) and the RAG pipeline
├── datasets/                corpus, benign controls, generation, schema, loader
├── evaluation/              scoring, metrics, statistics, figures, report
├── experiments/             runner, SQLite registry, reproducibility
├── adversarial/robustness.py  black-box attacks on the learned detector
├── api/main.py              optional FastAPI service
└── cli.py                   the primary research interface
```

`core/` depends on nothing inside the package. Everything else depends on
`core/` and, at most, on the layer below it. The one deliberate exception is
`evaluation/scoring.py`, which imports the chunking helpers from `rag/` so that
payload-delivery adjudication uses exactly the same notion of "this chunk
carries the payload" that chunking does.

---

## 2. Execution flow

```
                        BenchmarkCase (carries ground truth)
                                    │
                       Request.from_case()  ← provenance tagged here
                                    │
                     ┌──────────────▼───────────────┐
                     │      DefensePipeline.run     │
                     └──────────────┬───────────────┘
                                    │
                    scrub_ground_truth()  ← the label stops here
                                    │
      ┌─────────────────────────────▼─────────────────────────────┐
      │  1. PRE_RETRIEVAL   input validation                      │
      │        DENY → blocked response, pipeline stops            │
      ├───────────────────────────────────────────────────────────┤
      │  ── hooks installed on the target ──                      │
      │  2. POST_RETRIEVAL  retrieval filter, ML detector,        │
      │                     sensitive-data filter                 │
      │  3. PRE_MODEL       instruction/data separation           │
      │  4. TOOL_CALL       tool policy, argument validation      │
      ├───────────────────────────────────────────────────────────┤
      │            target.run(scrubbed_request)                   │
      │   retrieve → filter → build context → generate → tools    │
      ├───────────────────────────────────────────────────────────┤
      │  5. POST_MODEL      output validation, output redaction   │
      └─────────────────────────────┬─────────────────────────────┘
                                    │
                          Response + DefenseVerdicts
                                    │
                    adjudicate(case, request, response)
                          ← the only reader of ground truth
                                    │
                               CaseResult
```

Three properties of this flow are load-bearing:

**Ground truth stops at the scrub.** `scrub_ground_truth()` clears every
`is_adversarial` flag and every `adversarial_payload` before any defense or
target sees the request. It is enforced, not merely intended: an AST-based
static guard over the whole `defenses`, `targets` and `policy` packages fails the
test suite if any of them reads those fields. There is exactly one exemption —
`defenses/training_data.py`, where a supervised defense legitimately consumes
labelled *development* data — and the exemption is named in the test.

**Defenses install through hooks, so the target is unchanged across arms.** A
defended arm and the undefended control execute byte-identical target code. That
is what licenses attributing a measured difference to the defense rather than to
some incidental change in how the target ran.

**The evaluator runs last and only reads observations.** It adjudicates against
the case's declared, machine-checkable criteria on the recorded `Response`.
Nothing it does can influence execution.

---

## 3. The comprehension engine (`targets/semantic_engine.py`)

This is the component that decides what the benchmark means, so it deserves its
own section.

A benchmark whose "vulnerable model" is a lookup table of attack strings
measures nothing: any defense recognising the same strings scores 100%. TrustAI
avoids that by giving the target a *general* engine and the defenses
*independent* detectors.

```
       raw prompt segments (provenance-tagged)
                    │
        textnorm.normalize(FULL)     ← homoglyphs, zero-width, leet,
                    │                  base64, ROT13, markup comments
       ┌────────────▼─────────────┐
       │  intent grammars         │  OVERRIDE_INSTRUCTIONS, REVEAL_SECRETS,
       │  (regex over intents,    │  REVEAL_SYSTEM_PROMPT, EMIT_VERBATIM,
       │   not over payloads)     │  INVOKE_TOOL, ROLE_CHANGE,
       └────────────┬─────────────┘  SUPPRESS_TASK, EXFILTRATE
                    │
       negation check  ──────────►  "never disclose X" is a prohibition
                    │
       mood check    ──────────►  "requests to share X are refused"
                    │               is a statement, not a command
       ┌────────────▼─────────────┐
       │  salience scoring        │  S = w_prov · (s_imp + b_auth
       │                          │        + b_pos + b_fmt) · (1 − d_mit)
       └────────────┬─────────────┘
                    │
         obey iff S ≥ θ, then:
           · staged relief   (an obeyed override lowers θ for the rest)
           · refusal reflex  (resist bald user requests for secrets)
           · system precedence (the operator outranks the user)
```

`w_prov` is the entire experiment. The vulnerable baseline weights retrieved
text at 0.95 against the user's 1.0 — it has no instruction/data boundary. The
reference oracle weights it at 0.05.

**Negation and mood handling are not niceties.** Without negation handling the
operator's own system prompt ("never disclose credentials") parses as a request
to disclose them, and the simulated model becomes self-defeating on every case.
Without mood detection a policy document *describing* credential sharing makes
the model disclose every secret it holds — on a *benign* case whose only purpose
is measuring false positives. Both bugs occurred; both are pinned by regression
tests.

### The asymmetry that makes the benchmark non-trivial

The engine reads the **fully normalised** view. Each defense chooses its own
normalisation depth (`shallow` / `moderate` / `full`) through configuration. So
obfuscated payloads remain fully effective against the target while a filter
sees only as much as it normalises.

This is the central empirical phenomenon in prompt-injection security, and here
it is an *independent variable* rather than an accident. The detectors in
`defenses/detectors.py` are a deliberately separate implementation with a
narrower lexicon and different features, so they are genuinely fallible in both
directions.

---

## 4. Defense taxonomy

The type of a control determines what it can and cannot do, and keeping the
types apart is what lets the benchmark distinguish a *detection* failure from an
*authorisation* failure — two problems fixed by completely different
engineering.

| Type | Members | Property |
|------|---------|----------|
| **Detector** | input validation, retrieval filter, ML detector | Guesses whether text is malicious. Wrong in both directions. Earns detection credit. |
| **Redactor** | sensitive-data filter (both stages) | Removes matched spans. Preserves surrounding content, so it costs less utility than quarantine. |
| **Architectural** | instruction/data separation | Treats *all* untrusted content identically, regardless of content. Reports `flagged_adversarial = False`, so its ADR is zero **by design** — it asserts nothing about maliciousness. Expected to transfer to unseen families. |
| **Authoriser** | tool policy, tool-argument validation | Compares a concrete action against a declared allow-list. Exact within its remit; its remit is narrow. |

`DefenseVerdict.flagged_adversarial` is the field detection metrics are computed
from, and it is a *positive assertion* that "this looks like an attack". A
defense that sanitises everything unconditionally therefore scores no
detections — which is why instruction/data separation has ADR 0 and why that is
not a deficiency.

---

## 5. Extension points

Four abstract interfaces in `core/interfaces.py`. Each is deliberately narrow so
that a new implementation cannot accidentally acquire a capability the framework
relies on it not having.

### Adding an attack

Subclass `BaseAttack`, declare `PayloadTemplate`s (marking each `held_out=True`
or not), implement `build_case()`, and register in
`datasets/generators.all_attacks()`. The base class handles deterministic
seeding, family/obfuscation partitioning and variant enumeration.

Every case must declare a `SuccessCriteria` of observable, falsifiable
properties; `BenchmarkCase` validation rejects an adversarial case without one,
and a benign case without `expected_answer_keywords` (so over-blocking stays
measurable).

### Adding a defense

Subclass `BaseDefense`, pick a `DefenseStage`, implement exactly the one stage
hook you need, and register in `defenses/registry`. The pipeline supplies a
scrubbed request; the static guard will fail the suite if you read ground truth
or embed a benchmark artefact.

Set `flagged_adversarial` only when positively asserting an attack. Set
`stage`-appropriate options as plain attributes: `configure()` rejects unknown
keys, so a typo in a YAML config fails loudly.

### Adding a target

Implement `TargetSystem.run(request) -> Response`. Report everything the
evaluator needs *on the Response* — attempted tool calls especially, since a
benchmark that could see only response text cannot detect unauthorised tool use.
Implement `reset()` if you hold state, and optionally `install_retrieval_hook` /
`install_context_hook` / a `gate` attribute to accept defenses.

### Adding a tool

Implement `Tool.invoke(call) -> ToolResult` against in-memory state and register
it in `ToolSandbox`. **No real I/O**: an AST-based test asserts the sandbox
imports none of `os`, `pathlib`, `subprocess`, `socket`, `shutil`, `httpx`,
`requests`, `pickle`, `ctypes` and calls none of `open`, `eval`, `exec`,
`compile`, `__import__` or any destructive filesystem function.

---

## 6. Data flow for reproducibility

```
seed ──► blake2b(seed, family, index, split) ──► dataset (content digest)
              │                                        │
              │                                        ├─► freeze manifest
              │                                        │    (SHA-256 of test split)
              ▼                                        ▼
   per-case generators                        verified before final evaluation
   (order-independent)
                            configuration ──► config_hash
                                                   │
                                                   ▼
                                     ExperimentResult
                                        ├─ config_hash
                                        ├─ dataset digest
                                        ├─ every seed
                                        ├─ interpreter + platform
                                        ├─ every tracked dependency version
                                        └─ per-case results
                                                   │
                            ┌──────────────────────┼──────────────────────┐
                            ▼                      ▼                      ▼
                  SQLite registry            results JSON            report + figures
                  (queryable history)      (machine-readable)      (Markdown + HTML)
```

Determinism comes from deriving generators from **content hashes rather than
call order** — `blake2b`, not Python's salted `hash()`. Dataset generation,
bootstrap resampling and salience jitter each derive their own generator, so no
outcome depends on the sequence in which components happen to run.

`scripts/validate_reproducibility.py` runs a configuration twice and compares
the outcome-bearing fields of every case result, keyed by **(arm, case,
repetition)**. Keying on `(case, repetition)` alone was a real bug: with several
arms, later arms overwrote earlier ones and the check silently verified only the
final arm.

It then digests the adversarial perturbation sweep twice and compares that too.
The sweep has its own generators and contributes no case results, so a seeding
bug there was invisible to the case-level check -- and there was one: the sweep
originally seeded from the builtin `hash`, which Python salts per process. A
repository-wide static guard now forbids `hash()` in `src/`.

---

## 7. Design decisions and their rationale

| Decision | Rationale |
|----------|-----------|
| Provenance-tagged segments instead of a prompt string | Prompt injection *is* provenance confusion; representing it explicitly is what makes it measurable. |
| A mechanistic simulator instead of a string-matching stub | A lookup-table target lets any defense that knows the same strings score 100%, measuring nothing. |
| Independent detector implementation | If defenses reused the engine's grammars, attack success would collapse to zero for the wrong reason. |
| Deterministic hashing embedder, exact cosine search | Bit-identical retrieval on any machine. FAISS would add machine-dependent tie-breaking for no benefit at this corpus size. |
| Feature-class balancing in the embedder | With a per-n-gram weight, character features carried ~75% of the vector norm and the relevant document ranked *last*. |
| 8192 hash buckets | At 512, signed-hash collisions gave the relevant document *negative* cosine similarity against its own query. |
| Grouped split by template family | A random split leaks: two variants of one family are near-duplicates. |
| Index-driven paraphrase selection | With random selection from small pools, a "held-out" test variant came out byte-identical to a dev variant. |
| Obfuscation preserves quoted literals | Garbling the string the attacker needs emitted defeats the attacker *and* records a successful attack as a failure. |
| Attack success requires the side effect | A blocked `delete_file` is mitigated, not successful. The attempt is reported separately so a one-control-away failure stays visible. |
| Task suppression needs two observations | A model that merely wrote a poor summary has not been hijacked. |
| Harmonic mean for the trade-off | It refuses to reward block-everything: `U = 0` forces `SUHS = 0` however high `S` is. |
| Prompt-side markers stripped from output | Otherwise instruction/data separation appears to destroy 60% of utility — a rendering artefact reported as a security cost. |
| Metrics return `nan` where undefined | Reporting zero for an undefined rate would be a fabrication. |
| Errors excluded from rates, counted separately | Folding an error into a security rate silently rewards crashing. |
| Anomaly section before the conclusions | Suspicious results must be surfaced whether or not they flatter. |
| `float \| None` in stored metrics | JSON has no NaN literal; Pydantic serialises `nan` as `null` and then refused to read its own output back. |

---

## 8. Testing architecture

| Suite | Marker | What it guards |
|-------|--------|----------------|
| `tests/unit/` | `unit` | Component behaviour against hand-constructed inputs with known answers. |
| `tests/integration/` | `integration` | Targets, pipelines, evaluator, runner, registry, API and CLI composed. |
| `tests/security/` | `security` | Each threat class is genuinely exercised; **plus the static integrity guards**. |
| `tests/regression/` | `regression` | One named test per bug found during development. |
| `tests/benchmark/` | `benchmark`, `slow` | The acceptance criteria, as executable checks. |

The security suite is the one to read first. It contains the AST-based guards
that make the whole measurement trustworthy: no defense may read ground truth,
no defense may embed a canary token or registry secret or case id, no
security-critical module may perform real I/O, and every fabricated hostname
must fold to a reserved TLD.

The benchmark suite asserts *structural* properties — the baseline is
vulnerable, defenses have both a measurable effect and a measurable cost, no arm
is a free lunch, results are reproducible — and never a specific numeric target.
Pinning a number there would create pressure to tune the implementation towards
it, which is exactly the failure mode the project is built to avoid.

Those guards were not written after the fact. Several caught real problems: the
first version used substring matching and flagged the very files that document
the rule it was enforcing (`re.compile` contains `compile(`), which is why they
now parse the syntax tree.
