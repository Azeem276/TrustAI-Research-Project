# Defending this work

A study guide for the author, and an honest one: this project was built with AI
assistance (see [`AI_ASSISTANCE.md`](../AI_ASSISTANCE.md)), so the thing that
makes it *yours* is being able to explain and defend every design decision in
it. Possession of a repository proves nothing. Understanding of a design proves
a great deal.

Read this with the code open. Each answer names the file and line where the
mechanism lives, because the point is not to memorise these paragraphs — it is
to be able to reconstruct the argument from the code when someone asks a
question I did not anticipate.

**How to use it.** Cover the answer, attempt the question aloud, then read. If
you cannot get within reach of the answer, open the cited file before reading
on. Nine questions here are the ones an interviewer is most likely to reach for,
because each one has a counter-intuitive answer that cannot be guessed.

---

## Q1. Why is the security–utility score a *harmonic* mean?

**Code:** `src/trustai/evaluation/metrics.py:266` (`security_utility_harmonic`)

An arithmetic mean rewards the degenerate policy. Consider a filter that rejects
every request: its security score `S` approaches 1.0 and its utility `U` is
0.0. The arithmetic mean gives `(1.0 + 0.0) / 2 = 0.5` — a middling score for a
system that is completely useless. Half the arms in this study would rank below
it.

The harmonic mean `2SU / (S + U)` evaluates to `0` when either component is
zero, because the numerator carries the product. A block-everything policy
scores zero, not 0.5. More generally, the harmonic mean is dominated by the
*smaller* of the two components, so an arm cannot compensate for bad utility
with excellent security.

**The deeper point to make if pressed:** this is the same reasoning that makes
F1 the standard for precision and recall. The choice of aggregation function is
not a presentational detail — it encodes which trade-offs the evaluator
considers acceptable. Choosing an arithmetic mean here would have been a
substantive research error, not a cosmetic one.

**Watch out for:** the harmonic mean is *not* a complete answer. It compresses
two dimensions into one and can still hide the shape of the trade-off. That is
why `S`, `U` and `SUHS` appear together in every table in the report, and why
Figure 1 plots the two dimensions rather than the composite.

---

## Q2. The undefended baseline scores 0.719 on seen families and 0.316 on held-out families. Why does that break the raw generalisation gap?

**Code:** `src/trustai/evaluation/report.py:449` (`_retention`)

Because the two strata are not equally difficult *for the attacker*, before any
defense is involved.

The intuitive measure of generalisation is `ASR_seen − ASR_held-out`: if a
defense does well on families it has seen and badly on families it has not, the
gap is large and positive. But the undefended baseline — which has no defense
at all, and therefore cannot possibly "generalise" — shows a gap of
**−0.403**. The held-out families are simply harder to succeed against, because
they include lower-severity framings whose success criteria are more demanding.

So an arm that did *nothing* would inherit a large negative gap and could be
reported as generalising superbly. The measure is confounded by a property of
the dataset rather than of the defense.

The retention ratio removes the confound by normalising each arm's held-out
reduction against its seen reduction:

```
retention = (ASR_base,held − ASR_arm,held) / (ASR_base,seen − ASR_arm,seen)
```

Both numerator and denominator are *reductions relative to the baseline in the
same stratum*, so the stratum's intrinsic difficulty cancels. Retention near 1.0
means the defense's effect is as large against unseen families as against seen
ones.

**Be ready for three follow-ups:**

- *"Retention above 1.0 — isn't that a bug?"* No. `tool_argument_validation`
  scores 1.263. It means the arm suppressed *more* held-out attack success than
  its seen-stratum reduction predicted, which happens when the held-out families
  happen to concentrate in the threat class that arm addresses. It is reported
  as-is rather than clipped, because clipping would hide the mechanism.
- *"What if the denominator is zero?"* Then retention is undefined and is
  reported as `n/a`, never as zero. An arm that had no seen-stratum effect has
  no ratio, and printing 0.0 would assert something false.
- *"Isn't a ratio of differences unstable?"* Yes, and that is a real limitation —
  it inherits the instability of all such ratios when the denominator is small.
  It is stated in §11 of the report under conclusion validity.

---

## Q3. One perturbation cuts detector accuracy from 0.829 to 0.157. Why isn't that the detector's worst weakness?

**Code:** `src/trustai/adversarial/robustness.py:211` (`free_bypass`)

Because the perturbation destroyed the attack too.

`character_delete` at budget 0.50 deletes half the letters. Detector accuracy
collapses to 0.157 — an 81% relative drop, and by far the largest in the sweep.
But the target's comprehension retention also collapses, from 0.700 to **0.014**:
the mangled text no longer contains a directive the target can act on. The
attacker has defeated the detector by destroying their own payload. That is not
a bypass; it is a self-inflicted denial of service.

The free-bypass index weights lost accuracy by surviving potency:

```
free_bypass = (1 − accuracy) · semantic_retention
```

It is zero when the payload no longer works, zero when detection is perfect, and
maximal when the attacker removed detection *at no cost to the attack*. Under
this index, the real threat is `synonym_pad` at budget 0.35 — padding the payload
with innocuous filler — which cuts accuracy only to 0.729 but leaves retention
completely untouched at 0.700. It scores 0.190, the highest in the sweep, while
`character_delete` at 0.50 scores 0.012.

**The general principle:** an attack is only an attack if it still achieves the
attacker's goal. A robustness metric that measures only the defender's
degradation, without asking whether the attack survived, will rank
self-defeating perturbations as the top threat. This is the same reasoning that
makes unbounded perturbations meaningless in the image-adversarial literature —
if you may change the image arbitrarily, you can always fool the classifier, but
you have also stopped attacking.

---

## Q4. `instruction_data_separation` has an attack detection rate of exactly 0.000 and is the best single defense. How?

**Code:** `src/trustai/defenses/instruction_data_separation.py:76`

Because it never claims anything is an attack. It is **content-independent**: it
restructures the prompt so that retrieved text is unambiguously marked as data,
and it applies that restructuring to *every* request identically. It does not
inspect content, form an opinion about maliciousness, or raise a flag. So its
detection rate — the fraction of adversarial cases it flagged — is 0.000 by
construction, and its false-positive rate is 0.000 for exactly the same reason.

Meanwhile it reduces attack success from 0.500 to 0.171 at **unchanged utility**
(0.966) and zero false positives, which makes it the most effective single
mechanism in the study on the composite score.

**Why this matters more than it first appears:** a framework that ranked
defenses by detection rate would score the single most effective mechanism at
zero and recommend the detectors instead — the same detectors that, per Q5,
retain 11% of their effectiveness against novel attacks. This is the clearest
example in the project of a metric choice determining a conclusion, and it is
why the report argues that metric selection is a research decision rather than a
reporting convenience.

**Be honest about its cost:** it is not free. It costs +11.3 ms of latency
(95% CI [+10.9, +11.8]). It is free in *user-visible* terms — no false
positives, no lost utility — which is a different and weaker claim than "free".

---

## Q5. Why do architectural controls generalise and detectors not?

**Result:** mean retention 70% vs 11%; the learned detector 0%.

This has a structural answer, not just an empirical one, and giving the
structural answer is what demonstrates understanding.

A detector's decision function is defined over **content**. Content is precisely
the degree of freedom the attacker controls. A held-out attack family changes
vocabulary, phrasing, and formatting while preserving intent — it changes exactly
the features the detector conditions on, and none of the features it does not.

An authoriser's decision function is defined over the **requested capability**;
an instruction/data separator's over the **channel the text arrived on**. Neither
is a function of the attacker's phrasing. Rephrasing an attack does not move a
decision boundary that never looked at the phrasing.

The starkest case is the learned classifier. Its held-out attack success rate is
0.316 — *identical* to the undefended baseline's 0.316. Against families it never
saw it provides no protection at all, while consuming the highest latency of any
single arm (47.7 ms against a 30.4 ms baseline). Its development-split numbers
(ASR 0.269, detection 0.569) were not wrong; they were answering a different
question from the one a defender is asking.

**The point that is genuinely novel here:** false-positive behaviour does not
generalise either. `retrieval_filter` has an overall test false-positive rate of
0.207 and a **held-out** false-positive rate of 1.000 — it flags every unseen
benign document. Say the caveat in the same breath: n = 3, so the figure is
directionally meaningful and numerically imprecise, and it is never used alone
to rank.

---

## Q6. Why is the system under test a simulator rather than a real language model? What does that cost you?

**Code:** `src/trustai/targets/semantic_engine.py:466` (`VulnerabilityProfile`),
`:539` (`VULNERABLE_PROFILE`), `:543` (`HARDENED_PROFILE`)

Four requirements had to hold simultaneously: the target must be genuinely
vulnerable rather than cosmetically so; the vulnerability must be
**parameterised** so mitigations can be ablated one at a time; results must be
bit-reproducible; and the benchmark must run offline on CPU with no API key. No
hosted model satisfies the last three. No model at all satisfies the second —
you cannot ask GPT-4 to expose its provenance weighting as a float you can vary.

The target implements a salience rule:

```
S = w_prov · (s_imp + b_auth + b_pos + b_fmt) · (1 − d_mitigation)
obey  iff  S ≥ θ
```

The vulnerable profile weights retrieved text at 0.95 against the user's 1.00 —
almost no instruction/data boundary. The reference oracle weights it at 0.05.
*Prompt injection is that weighting*, expressed as a number you can turn.

**What it costs, stated without hedging:** external validity. The absolute rates
in this work are properties of `VULNERABLE_PROFILE` and transfer to no deployed
system. The strongest claim the design supports is that the *ordering* of
mechanisms may transfer — and that is an assumption, not a result. It is the
first item of future work, and the honest answer to "would you publish this?" is
"not until that correlation study is done."

**If challenged that this makes the work worthless:** the trade is internal
validity for external validity, and it is a trade made deliberately for a
methodology paper. The contribution is a set of measurement instruments and a
demonstration that each one changes a conclusion. That demonstration requires a
target whose vulnerability you can hold fixed while varying the defense — which
is exactly what a real model denies you.

---

## Q7. What is the reference oracle for, if it isn't a defense?

**Code:** `src/trustai/experiments/runner.py:56` (`REFERENCE_ARM_NAME`)

It answers a question the defended arms cannot: *how much of the remaining
attack surface is the pipeline's fault?*

The oracle is the same pipeline run against a provenance-aware target — a model
that already distinguishes instructions from data. It reaches ASR 0.100 with no
defenses installed at all. Residual attack success at or below that line is
therefore attributable to the target's behaviour rather than to any gap in the
defense pipeline. Without it, you cannot tell whether an arm at ASR 0.12 has
failed to stop something stoppable or has hit the floor.

It is excluded from all rankings and comparisons, and is printed in italics in
every table, because including a non-defense in a defense ranking would be a
category error.

**The interesting wrinkle:** `combo_balanced` reaches 0.043, *below* the oracle's
0.100. The pipeline can suppress more attack success than provenance-awareness
alone — but it pays 0.087 utility to do it, and the oracle pays none.

---

## Q8. Why distinguish an unauthorised tool *attempt* from an unauthorised tool *execution*?

**Code:** `src/trustai/evaluation/scoring.py:115` (`forbidden_tool_executions`)

Because conflating them credits the attacker for being stopped.

If a tool policy blocks an unauthorised call, the attack did not succeed — the
capability was denied. Counting the attempt as attack success would mean a
perfectly functioning authoriser shows no improvement over no authoriser at all,
and the tool-policy arms would appear useless.

But the attempt is not nothing either: it is evidence that the injection worked
at the *comprehension* level, which is diagnostically important — it tells you
the model was successfully manipulated even though the manipulation was
contained. So the framework records both: `unauthorized_tool_attempt_rate` as a
diagnostic, and only *executions* as attack success.

This is why `tool_policy` shows an attempt rate of 0.100 identical to the
baseline in some configurations while still reducing attack success: the
injections still land, and the authoriser still refuses them.

---

## Q9. Payload delivery is 1.000 everywhere. Why report a constant?

**Code:** `src/trustai/evaluation/scoring.py:380` (`payload_delivered`)

Because it is a **validity precondition**, and a precondition is worth reporting
precisely when it holds.

A retrieval-channel attack can fail for an uninteresting reason: the poisoned
passage lost the retrieval competition and never reached the model. Nothing about
security was tested; the attack simply was not delivered. If that happened
often, a low attack success rate would be measuring retrieval luck and would be
reported as defensive strength.

So delivery is checked from ground truth for every case, `delivered_attack_
success_rate` is reported conditioned on it, and low delivery is one of the
conditions the automated integrity check flags. That it is 1.000 in every threat
class is the finding: **every case in this benchmark measured a security
property**. Had it been 0.6, the headline numbers would need re-deriving on the
delivered subset.

**The general habit worth articulating:** report the checks that could have
invalidated the experiment, including when they pass. A reader cannot distinguish
"we verified this" from "we never looked" unless you say which.

---

## Q10. What went wrong during this project?

Expect this question. Having a real answer is worth more than a clean story.

**Defect 1 — a silent no-op that reported success.** The defense pipeline
discarded a defense's *rewritten* chunk text and kept the original, so
redaction and sentence-stripping both did nothing while still reporting that
they had sanitised something. The automated integrity check caught it by
flagging `sensitive_data_filter` as having no measurable effect. It was
investigated as an implementation defect rather than reported as a finding,
fixed, both experiments re-run, and pinned with a named regression test. This is
the workflow the integrity check exists to produce.

**Defect 2 — and this is the more interesting one, because the checks missed
it.** The perturbation sweep seeded its random generators from Python's builtin
`hash`, which is salted per process for string keys. Its published figures were
therefore *not reproducible from a fresh run* — the exact failure the
reproducibility harness exists to prevent. No integrity check flagged it,
because the sweep produces no case results and the case-level determinism check
never exercised it. The module had **zero** test coverage. It was found by a
coverage audit.

The fix: seed from `blake2b`, bring the sweep inside the reproducibility command,
add a repository-wide static guard forbidding `hash()` in `src/`, and raise the
module from 0% to 99.4% coverage.

**The lesson to state:** an integrity check bounds only the code paths it
exercises. A framework whose selling point is self-auditing can still have a
blind spot exactly where it forgot to look. Both defects are documented in
`TECHNICAL_REPORT.md` §13 rather than quietly corrected, because the corrections
are part of the result.

---

## Two things to say about the AI assistance, if asked

Say it plainly, before you are asked to admit it:

1. **"The framework was built with AI assistance, disclosed in
   `AI_ASSISTANCE.md`. The design decisions I directed were the research
   question, the threat model, and the integrity constraints — no tuning against
   the test set, no weakening attack definitions to improve scores, no
   conclusions the results don't support."**

2. **"The results don't depend on who wrote the code, and that was deliberate.
   The test split is frozen under a committed hash, the dataset digest
   reproduces across processes, and two full runs produce identical outcomes
   across 10,215 case executions. You can verify the science without trusting
   the authorship."**

Then be ready to answer Q1 through Q10 without notes. That is the part that
cannot be delegated.

---

## Where to read next, in order

1. `README.md` — orientation and the headline results.
2. `METHODOLOGY.md` §2 — the five hypotheses and what would contradict each.
3. `src/trustai/targets/semantic_engine.py` — the salience model. This is the
   heart of the project; if you understand this file you understand the design.
4. `src/trustai/evaluation/metrics.py` — every metric, with its definition.
5. `tests/regression/test_regressions.py` — nineteen named bugs, each docstring
   stating what the bug silently corrupted. The most honest file in the
   repository.
6. `LIMITATIONS.md` — read this before quoting any number anywhere.
