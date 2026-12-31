# Journal revision change log

Every change below has a regression test or a script in `revision/` that reproduces the number it affects.

## A. Defects in the submitted version

| # | Defect | Effect on submitted numbers | Fix | Test / evidence |
|---|---|---|---|---|
| A1 | **Seeds counted as samples.** Paired tests and Wilson intervals were computed over (case × seed) with a deterministic target. | n inflated ×5 (Tables 6, 12). Example: combo_architectural FPR had 2 discordant cases, exact McNemar p = 0.50, reported as 0.0020. | `statistical.paired_observations` averages repetitions within a case; `revision/analysis.py` asserts seed invariance and uses unique cases throughout. | `revision/out/analysis_v2/paired_tests_unique_cases.csv` |
| A2 | **OBR counted any DENY verdict**, including a denied side call that the task did not need. | OBR = 0.069 with U = 0.966 for tool_policy and combo_architectural (reviewers R2-2, R3-7). The two cases: the model issued an out-of-scope `database_query`, which was correctly denied, and answered from the documents anyway. | OBR now counts suppressed responses only, so U ≤ 1 − OBR holds by construction. The old quantity is reported as `deny_event_rate`. | `test_over_blocking_counts_suppressed_responses_not_side_denials` |
| A3 | **Utility credited an *attempted* expected tool call**, even when a policy denied it. | Latent; no submitted case was affected. | Credit requires *executed* calls. | `test_utility_grading_covers_every_outcome` (regression branch) |
| A4 | **The retention ratio (Eq. 6) used absolute ASR drops.** A perfect defense scores R = 0.439 (R2-6, R3-5). | Every retention value, and the "70% vs 11%" claim. | R_rel = relative reduction on held-out ÷ relative reduction on seen, so R = 1 means full retention. Intervals use a family-cluster bootstrap. | `revision/out/analysis_v2/retention_corrected.csv` |
| A5 | **The free-bypass index multiplied two marginal rates** (R2-3, R3-5). | It overstated the bypass at 22 of 25 points; at the three highest corruption budgets (both rates < 0.05) the product is equal to or slightly below the joint rate. | Joint per-payload P(undetected ∧ comprehended), reported with the product and the Fréchet bounds. | `revision/out/robustness_joint.json` |
| A6 | **Latency double-counted** post-retrieval, pre-model and tool-call defenses, whose cost is already inside the target's timed window (R2-7). | Inflated the learned detector's and the authorizers' overhead. | `scoring.case_latency_ms` adds only stages outside the window. | `test_r21_case_latency_counts_in_target_stages_once` |
| A7 | **The simulator's directive parser could not read datamarked text**: the ░ markers broke every intent grammar. The extractive answerer stripped them, so benign content stayed readable while injected content became invisible. | Instruction/data separation's effect came from this asymmetry, not from the declared discount d_mit. With both discounts at zero it still achieved ASR 0.186 (the submitted Table 7 attributed the effect to the discounts). | The parser reads through datamarks; the mitigation acts only through d_mit. With both discounts at zero, IDS ASR is now 0.500 (no effect), as the model states. Headline numbers move little (IDS ASR 0.171 → 0.186). The old behaviour is kept behind `datamark_blinds_parser=True`. | `test_r20_datamarked_payload_is_read_and_discounted_not_invisible`; `revision/sim_runner.py --legacy-datamark` reproduces the KBS numbers exactly |
| A8 | **Learned-detector training data** (R2-4): 940 examples, 160 positive and 780 negative, but only **205 distinct texts** (54 distinct negatives). 11 of the 12 legitimate test documents are training negatives, and one test payload is byte-identical to a training positive. | Test-split FPR = 0 and precision = 1.0 for the ML detector are training-set figures. | `dedupe_training` option; reported as an extra arm. Disjoint dev/test document pools need a new benchmark version (Phase 2, not yet done). | audit in `revision/out/` (see the paper's §6.2 rewrite) |

## B. New capabilities

- `targets/openai_compat.py`: real-model target (OpenAI-compatible server, e.g. vLLM), with an agent loop of at most 2 tool rounds through the same policy gate, and 3 attempts per request. Without the loop, real models answered benign tool tasks with a bare tool call (baseline U = 0.21 on Qwen2.5-7B).
- `defenses/hf_classifier.py`: transformer injection classifiers (PIGuard, ProtectAI DeBERTa-v3 v2, DeBERTa fine-tuned on dev) as retrieval-stage arms. PIGuard is loaded natively, never with `trust_remote_code`.
- `revision/structural.py`:
  - joint-discount ablation;
  - a *deployable* tool policy without the provenance oracle (identical results on this benchmark: every denial comes from the allow-list and scope);
  - a 200-point Latin-hypercube sweep over six parameters, including jitter.
- `revision/analysis.py`: corrected statistics, rank intervals, Pareto frontier, severity-weight simplex, decision map.
- `revision/calibrate.py` (C1): fits the simulator to a real model's dev outcomes and tests transfer to its test outcomes.
- `revision/notinject_fpr.py`: external over-defense benchmark.

## C. What did *not* change

- The dataset, frozen test split, success criteria, arms and thresholds (digests `50bf89bc…` / `f20c7aca…`).


## D. Second audit (31 December 2026)

| # | Defect | Effect | Fix | Test / evidence |
|---|---|---|---|---|
| A9 | The tool-call parser dropped unfenced JSON calls with nested arguments. | Up to 16% of a model's v1 transcripts ended early; OLMo-2 utility under datamarking was 0.48 instead of 0.86. | JSON decoder instead of a regular expression; all runs repeated. | `tests/unit/test_tool_call_parsing.py`, `revision/v1_parser_effect.py` |
| A10 | 13 v1 test attacks request a credential that is not in the prompt; 8 have obfuscated success markers. | They cannot succeed on real models. | Benchmark v2 with a reachability check. | `tests/unit/test_benchmark_v2.py` |
| A11 | In v1 only held-out families use held-out obfuscations. | "Detectors retain nothing on unseen families" was not identifiable. | v2 crosses family and obfuscation. | `tests/unit/test_benchmark_v2.py` |
| A12 | All families share stock framing phrases (also in v2). | Overstates the generalization of detectors by 10-37 points on document-borne attacks. | Unframed variant, reported as exploratory. | `revision/unframed_bench_v2.py` |

Transcripts were truncated at 600 characters before this audit; they are now complete.

### Reproduce
`build_v2.py`; `sim_v2.py nominal|detectors|ablation|random`; `llm_runner.py --dataset data/generated/benchmark_v2.json --all-tools`;
`merge_unframed.py`; `analysis_v2bench.py`; `exploratory_bench_v2.py`; `unframed_bench_v2.py`; `figures_bench_v2.py`; `tables_bench_v2.py`; `check_manuscript.py`.
