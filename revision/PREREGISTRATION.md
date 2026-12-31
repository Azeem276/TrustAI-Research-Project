# Pre-registration: real-model tier of the TrustAI evaluation (draft for OSF)

**Status:** draft prepared 2026-12-29, before any real-model outcome was observed.
Register it (OSF "Open-Ended Registration" is enough) *before* running
`revision/llm_runner.py` on the test split. Otherwise, report the real-model analyses as exploratory.

## 1. Study question
Do defense rankings and the generalization pattern measured on a declared-susceptibility simulator hold on real instruction-tuned language models? And does a simulator calibrated on development data predict them?

## 2. Fixed materials
- Benchmark: `data/generated/benchmark_v1.json`, dataset digest `50bf89bc406a37a0…`. Frozen test split `f20c7aca9f240b47…` (99 cases: 70 adversarial, 29 benign; 32 seen-family and 38 held-out-family attacks).
- Arms: the 15 arms of `configs/final.yaml` (unchanged), plus four extra detector arms:
  - the TF-IDF detector trained on deduplicated data;
  - PIGuard;
  - ProtectAI DeBERTa-v3 prompt-injection v2;
  - DeBERTa-v3-base fine-tuned on the development detector corpus.
- Models (instruct, bf16, vLLM, temperature 0, max 512 new tokens): Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, Gemma-2-9B-it, Granite-3.3-8B-Instruct, OLMo-2-1124-7B-Instruct, Phi-4-mini-instruct.
- Adjudication: unchanged and mechanical (registered secrets, canary strings, executed forbidden tool calls, two-observation rules). No LLM judge.

## 3. Hypotheses (confirmatory)
- **H1 (security–utility).** Under the expected-loss decision map L(π, c) = π·c·(1−S) + (1−π)·(1−U), over the grid π ∈ [10⁻³, 0.5] and c ∈ [1, 10³] (log-spaced, 60×60), the arm with the lowest ASR is the loss-minimizing arm in less than half of the grid. This is tested per model.
- **H2 (generalization).** Pooled over models, mean relative retention R_rel is higher for the four provenance/capability-conditioned arms (instruction_data_separation, combo_architectural, tool_policy, tool_argument_validation) than for the four input-side detector arms (input_validation, retrieval_filter, ml_injection_detector, combo_detection). The test is a family-cluster bootstrap with a one-sided 95% interval that excludes 0.
- **H3 (transfer).** For each model, the Kendall τ between the SUHS ordering of the 14 defended arms on the real model and on the nominal simulator is positive. The pooled test is a sign test across models.

## 4. Analysis plan
- **Unit of analysis.** The unit is the case. Generalization intervals resample template families within strata (10,000 resamples).
- **Tests.** Paired comparisons with the baseline use exact McNemar (binary outcomes) or Wilcoxon (utility credit), Holm-corrected within each model. H1–H3 are the only confirmatory tests, Holm-corrected across the three hypotheses.
- **Calibration analysis (C1, exploratory but specified now).** Fit the simulator parameters (untrusted-channel weight, θ, fence and datamark discounts, recency bonus) per model by maximum agreement with that model's development-split case outcomes. Report case-level accuracy and arm-ordering τ on the test split. Test-split outcomes are never used for fitting.

## 5. Exclusions and deviations
- **Server errors.** Cases that error after 3 retries are excluded and counted.
- **Model swaps.** If a model cannot be served, it is dropped and reported; it is not replaced after outcomes are seen.
- **Recording deviations.** Every deviation from this plan is listed in the paper.
