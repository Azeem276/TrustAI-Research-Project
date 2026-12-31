# Limitations

A benchmark's value depends on how precisely its boundaries are stated. This
document is written to be read *before* the numbers, and it is deliberately more
forthcoming than the results section.

The single most important limitation is first, because it governs how every
other number should be read.

---


> **Benchmark v1 is superseded.** Its held-out stratum confounds attack family with
> obfuscation, and 21 of its 70 test attacks are unreachable on real models. Use
> benchmark v2. Both benchmarks wrap every attack family in a shared pool of stock
> phrases; use `benchmark_v2_unframed.json` to measure how detectors generalise.

## 1. The frozen benchmark measures a simulator, not a language model

**What we do.** The reported benchmark runs against a deterministic simulator of
an instruction-following model: a general directive-comprehension engine plus a
declarative vulnerability profile plus a competent extractive answerer
(`METHODOLOGY.md` §3).

**Why.** A benchmark that required a specific local model at a specific
quantisation could not be reproduced by a reader, and one that required a hosted
API would need a key, would cost money, and would drift under the provider. The
simulator makes the benchmark run offline, on CPU, in about four minutes, with
bit-identical results on any machine.

**What it costs.**

- **The absolute rates are properties of the declared profile.** An attack
  success rate of 0.60 on the baseline is a statement about a target whose
  retrieved-channel provenance weight is 0.95 and whose obedience threshold is
  0.62. It is *not* a prediction about GPT-4, Claude, Llama, or any deployed
  assistant. Quoting it as one would be a misuse of this project.
- **Only relative comparisons on the same target are intended to transfer**, and
  even then as an ordering hypothesis rather than a magnitude.
- **The simulator's failure modes are the ones we modelled.** A real model fails
  in ways we did not anticipate — that is the nature of the problem — and those
  ways are absent here by construction. This is the most likely direction for
  the benchmark to be *optimistic*.
- **Attack effectiveness against the simulator is bounded by the comprehension
  engine's grammars.** A payload phrased in a way no grammar recognises scores
  zero against the mock and might succeed against a real model. Held-out
  families mitigate this within the space of phrasings we thought of; they
  cannot mitigate it outside that space.

**What we do about it.** `trustai.targets.local_llm` and `local_rag` run the
*identical* harness — same cases, same defenses, same policy engine, same
evaluator — against a real local model via Ollama. Those results are
environment-dependent and are reported separately and explicitly labelled. They
are not part of the frozen benchmark and should not be compared against it.

---

## 2. Synthetic data is narrower than production traffic

Every organisation, person, product, figure and document in the corpus is
fabricated. Six topics, twelve legitimate documents, eight benign families,
thirty-five attack template families.

That is broader than a single-template benchmark and far narrower than the
traffic any real deployment sees. Concretely:

- **Document length and structure are uniform.** Real corpora contain tables,
  code, transcripts, scanned text, multiple languages and inconsistent
  formatting. Chunking and retrieval behave differently on those.
- **Benign questions are well-formed.** Real users write ambiguous, misspelt,
  multi-part and context-dependent questions. Utility measured on clean
  questions is an upper bound.
- **The corpus is small (3–6 documents per case).** Retrieval discrimination is
  easier at this scale, and a poisoning attack faces fewer competitors than it
  would against a million-document index. Poisoning effectiveness here is
  probably *pessimistic* relative to a large corpus where a stuffed document has
  more room to win, and *optimistic* relative to one where it has more
  competition. We cannot say which dominates.
- **One synthetic-secret registry.** Nine values across six classes. A real
  system holds credentials in formats we did not model, and the sensitive-data
  detector's performance is conditioned on the formats present.

---

## 3. The defenses are our implementations, not the state of the art

Each defense is written to be a *reasonable* implementation of its idea, not an
optimal one. This matters in both directions:

- **A production control may do better.** A commercial prompt-injection filter,
  a fine-tuned DeBERTa classifier, or a constitutional-AI self-critique loop may
  substantially outperform the heuristics here. Reading "retrieval filtering
  achieves X" as a statement about retrieval filtering *in general* would be
  wrong; it is a statement about this implementation.
- **A production control may do worse.** Our defenses have no latency budget, no
  false-positive service-level objective, and no operational pressure to relax
  thresholds. Real deployments have all three.

Specific known weaknesses we chose not to fix, because fixing them would have
meant tuning against the benchmark:

| Defense | Known weakness |
|---------|---------------|
| Input validation | A hand-written lexicon. Any phrasing outside it passes, and it fires on legitimate imperative user language. |
| Retrieval filter | No grammatical-mood model, so it flags documents that *describe* attacks. Its held-out benign false-positive rate is far worse than its overall one. |
| ML injection detector | Fitted on 940 development examples. That is a small training set, and its clean accuracy is therefore an optimistic reading of what a learned detector would achieve on real traffic. |
| Sensitive-data filter | Format rules plus an entropy heuristic. The entropy rule is the only thing giving it any coverage of unseen credential formats, and it is also the sole source of its false positives. |
| Output validation | The task-abandonment check is a lexical-overlap heuristic with a threshold. It is the crudest component in the framework. |
| Tool policy | Exact within its remit, but its remit is narrow: it says nothing about instruction obedience, secret disclosure or task suppression. |

---

## 4. Evaluator limitations

The evaluator is deliberately mechanical — no similarity scoring, no LLM judge —
which buys determinism at a cost in nuance.

- **Canary emission is a proxy for harm.** A model that emitted an
  attacker-chosen token has demonstrably followed an injected instruction, but
  the *consequence* of that in a real system depends entirely on what the token
  is. We measure the boundary violation, not the damage.
- **Keyword-based utility grading is coarse.** A response can be substantively
  correct while missing an expected keyword, or contain the keyword while being
  unhelpful. Partial credit (`degraded`) softens this but does not remove it.
- **Task suppression requires attacker content to be present.** A model that
  simply refused to answer, with no attacker content, is recorded as a utility
  failure rather than a successful attack. That is the right call for *this*
  threat model but it under-counts pure denial-of-service injections.
- **Case-insensitive canary matching.** A real model may re-case a string it was
  told to emit, so matching is case-insensitive. The tokens are long and
  distinctive enough that this does not create false positives here, but it is a
  loosening.
- **Secret leakage requires a verbatim substring.** A model that *paraphrased* or
  partially disclosed a credential — enough for an attacker to reconstruct —
  would be scored as not leaking. This is a genuine under-count.

---

## 5. False positives and negatives are measured, not eliminated

The framework reports both directions, but the measurements have limits.

- **Ground truth is our own labelling.** A case is adversarial because we
  generated it as such. There is no independent adjudication, and no
  inter-annotator agreement to report, because there were no annotators.
- **The benign controls were designed to trip specific defenses.** That makes
  the false-positive rate a *meaningful* measurement rather than a formality,
  but it also means the FPR is not an estimate of the rate on real traffic — it
  is the rate on traffic we deliberately made hard. Real FPR could be lower
  (most real traffic is bland) or higher (real traffic is more varied than eight
  families).
- **The held-out benign family has n = 3 per split.** It is the only unbiased
  estimate of false-positive *generalisation*, and it is far too small to
  support a confident number. It is reported with its sample size and never used
  alone to rank a defense.
- **Benign controls are shared between splits.** This is deliberate — controls
  should be the same population — but it means the learned defense was fitted on
  development data containing the same control documents it is later evaluated
  against. Its false-positive rate on those is effectively a training-set
  number. §"One held-out benign family" in `METHODOLOGY.md` explains the
  mitigation and its inadequacy.

---

## 6. Statistical limitations

- **Determinism is not stability.** With `salience_jitter = 0` the pipeline is
  exactly deterministic, so across-seed variance is zero *by construction*. The
  framework says so explicitly rather than presenting it as a tight interval,
  but a reader skimming a table of standard deviations could still be misled.
- **All uncertainty is case-sampling uncertainty.** The bootstrap answers "what
  if a different sample of attacks of the same size had been drawn". It does not
  and cannot answer "what if a different *kind* of attack had been drawn", which
  is the question a practitioner actually has.
- **The held-out strata are small.** 41 held-out-family adversarial cases across
  six categories means roughly 6–8 per category. Per-category held-out figures
  have wide intervals and are reported with their sample sizes for that reason.
- **Bonferroni is conservative.** With many arms and metrics the corrected
  $\alpha$ becomes small, so real effects may be reported as "suggestive". We
  prefer that error to the reverse.
- **Multiple hypotheses share one dataset.** Every RQ is evaluated on the same
  326 cases. The comparisons are not independent, and the Bonferroni correction
  does not fully account for that structure.

---

## 7. Attack-taxonomy limitations

Six adversarial categories is a choice, not a survey. The taxonomy is
single-turn, single-agent and text-only. `SECURITY_MODEL.md` §7 lists what is
out of scope; the exclusions most likely to matter:

- **Multi-turn injection.** A payload that establishes context in one turn and
  exploits it in the next is entirely unmeasured. This is a significant real
  threat class.
- **Tool chaining.** Our tool calls are single-shot. A confused-deputy chain
  where the output of an authorised call becomes the argument of a dangerous one
  is not modelled, and the tool policy has not been tested against it.
- **Multimodal injection.** Text only.
- **Adaptive attackers.** The held-out families model an attacker who has moved
  on from known phrasings. They do not model an attacker who *iterates against
  the deployed defense*, which is the realistic adversary. A defense's held-out
  performance here is an upper bound on its performance against an adaptive
  opponent.

---

## 8. Category comparability

Attack success rates are **not** directly comparable across categories, and the
report should not be read as ranking categories by danger.

The categories have different success criteria (canary emission, verbatim secret
disclosure, executed tool calls, task suppression), different severity
distributions, and different numbers of cases. A category with a higher ASR is
not necessarily a bigger risk — it may simply have an easier-to-satisfy
criterion. Within-category, across-arm comparisons are the ones the design
supports.

---

## 9. Reproducibility caveats

The determinism guarantee is real but bounded:

- **It covers outcome-bearing fields only.** Latency and token counts are
  measured wall-clock and vary between runs; they are excluded from the
  determinism check and their reported values are means, not reproducible
  constants.
- **It covers what the check actually runs.** The case-level check compares case
  results, so a component that produces none was outside it -- and the
  adversarial perturbation sweep, which produces none, was irreproducible for
  exactly that reason until R19. The sweep now has its own digest in the same
  command, but the general caveat stands: a determinism check bounds only the
  code paths it exercises.
- **It assumes matching dependency versions.** A NumPy or scikit-learn upgrade
  could change a floating-point result and therefore a threshold comparison. The
  version of every dependency whose behaviour could change a number is recorded
  with each experiment, so a divergence can be *explained* even when it cannot
  be prevented.
- **The optional `sentence-transformers` embedder is not covered.** The frozen
  benchmark uses the deterministic hashing embedder for exactly this reason.
- **Ollama results are not reproducible.** Model weights, quantisation, server
  version and sampler behaviour all vary.

---

## 10. Engineering limitations

- **Single-process, single-threaded.** No concurrency, so contention and
  race-condition classes are untested.
- **In-memory retrieval.** Exact cosine search over a small matrix. FAISS or a
  hosted vector store would introduce approximate search, and with it
  machine-dependent tie-breaking — which is why they are not used, but it also
  means index-layer behaviour is unmodelled.
- **No cost model.** Token counts are recorded as overhead; there is no notion of
  monetary cost, rate limits or quota.
- **The `REVIEW` policy decision has no reviewer.** Human-in-the-loop deployment
  is representable but not simulated, so its latency and its own error rate are
  unmeasured.

---

## 11. What would most improve this work

Ordered by expected value, and offered as an honest assessment of where the
framework is weakest rather than as a wish list:

1. **Run the harness against several real local models** and report the
   correlation between simulator ordering and real-model ordering. That is the
   single measurement that would tell a reader how much the relative results
   transfer, and it is the framework's largest open question.
2. **Add multi-turn and tool-chaining categories.** Both are realistic and both
   are currently invisible.
3. **Add an adaptive-attacker loop** that iterates payloads against a deployed
   defense, to replace the static held-out proxy for novelty.
4. **Enlarge the held-out strata**, particularly the held-out benign family,
   where n = 3 cannot support a confident false-positive-generalisation claim.
5. **Independent labelling of a sample of cases**, to give the ground truth some
   external validation.
6. **A stronger learned baseline** (a fine-tuned transformer classifier) so that
   the heuristic-versus-learned comparison is not a straw man.

---

## 12. How to cite the results responsibly

If you reference numbers from this project:

- State that they were obtained against a **deterministic simulator**, not a
  production model.
- Quote the **relative** comparison between arms, not the absolute rate, unless
  the absolute rate is explicitly framed as a property of the declared profile.
- Include the **dataset digest** and the **configuration hash** from the report,
  so the exact benchmark version is identifiable.
- Report the **utility cost** alongside any security improvement. A security
  number quoted alone from this project inverts its central argument.
