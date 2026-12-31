# Measuring the Security–Utility Trade-off of Defenses Against Prompt Injection: A Reproducible, Simulator-Based Framework

### Technical report — not a peer-reviewed publication

| | |
|---|---|
| **Document type** | Project technical report, written in academic format |
| **Publication status** | This report is not a peer-reviewed publication. A preprint of an earlier version of the study is on [Zenodo](https://doi.org/10.5281/zenodo.23163268). Manuscripts based on this work have been submitted to journals; none has been accepted for publication. |
| **Version** | 1.0, September 2026 |
| **Author** | Azeem Ud Din Siddiqi |
| **Code and data generators** | https://github.com/Azeem276/TrustAI-Research-Project |
| **Author / AI assistance** | See [Authorship and AI assistance](#authorship-and-ai-assistance) below and [`AI_ASSISTANCE.md`](AI_ASSISTANCE.md) |

> This document is written in the structure of a research paper because that
> structure is the clearest way to present a controlled experiment. **It is not a
> publication and must not be cited or listed as one.** If you found this via a
> CV or portfolio, the correct description is "technical report accompanying an
> open-source project", and the results are reproducible from the repository in
> about four minutes on a laptop.
>
> The headline limitation is stated in §4.5 and §11 and is not buried: the
> system under test is a **simulator**, so the absolute rates here transfer to no
> deployed language model. Establishing whether the *ordering* of mechanisms
> transfers is the first item of future work (§14) and would be a precondition
> for submitting any of this to a peer-reviewed venue.

---

## Abstract

Evaluations of defenses against prompt injection commonly report an attack
success rate and stop there. That protocol has a degenerate optimum — a system
that refuses every request scores perfectly — and it usually measures defenses
against the same attack phrasings they were designed to catch, which rewards
memorisation of a test set rather than security. We present **TrustAI**, an
offline and fully deterministic framework that addresses both problems, and we
report a controlled study of nine defensive mechanisms and five combinations
against six threat classes.

Our methodological contributions are four measurement instruments. **SUHS**, a
harmonic composite of security and utility, cannot be maximised by blocking
everything. The **retention ratio** measures how much of a defense's observed
effectiveness survives on attack families it has never seen, after removing the
confound of unequal stratum difficulty — a confound we show is large enough
(baseline attack success 0.719 on seen families against 0.316 on held-out
families) to invert the naive conclusion. The **free-bypass index** separates
perturbations that break a detector from perturbations that also destroy the
attack, a distinction under which the apparently most damaging perturbation in
our sweep turns out not to be an attack at all. Finally, an **automated
result-integrity check** runs before any conclusion is drawn and flags
implausible outcomes; during this work it caught a pipeline defect that had
rendered two sanitisation paths silent no-ops while still reporting success.

The system under test is not a language model but a provenance-weighted salience
simulator, which makes injection susceptibility a *declared, tunable parameter*
and therefore admits controlled ablation that a real model does not. This is a
deliberate trade of external for internal validity, and we state its cost
plainly: absolute rates in this paper are properties of a declared vulnerability
profile and transfer to no deployed system.

Across 326 generated cases with a family-grouped 70/30 split and a
cryptographically frozen test set, we find that content-independent
architectural controls retain a mean **70%** of their measured attack reduction
against held-out families, while detector-based controls retain **11%**; the
learned classifier retains **zero**, its held-out attack success rate being
statistically indistinguishable from the undefended baseline's. We further find
that the arm with the lowest attack success rate (0.029) is *not* the best
configuration, because it flags 51.7% of benign traffic — a ranking inversion
that attack-success-only reporting cannot see.

**Keywords:** prompt injection, indirect prompt injection, RAG security,
security–utility trade-off, generalisation, adversarial robustness,
reproducible evaluation

---

## 1. Introduction

Retrieval-augmented and tool-using language model systems concatenate text of
widely differing trustworthiness into a single context window: a system policy
written by the operator, a request typed by a user, passages retrieved from a
corpus, and output returned by tools. The model then acts on that context. When
it cannot distinguish an instruction written by the operator from an
instruction that merely *appears* inside retrieved data, an attacker who can
influence the data can influence the system. This is prompt injection [1, 2],
and its indirect variant — where the attacker never speaks to the system at all,
but plants text the system will later retrieve — is the form most relevant to
deployed applications [3].

The defensive literature is large and growing: input classifiers, delimiter and
provenance marking [7], structured query interfaces [8], task-specific
fine-tuning [33], trained instruction hierarchies [32], capability-based
architectural containment [9, 34], and output filtering. The *evaluative*
literature is thinner, and this is the gap we address. Our claim is not that
existing defenses are ineffective. It is that the standard protocol for
measuring them admits two specific errors, both of which we can demonstrate and
both of which we can correct.

### 1.1 Two measurement failures

**Failure 1: security reported without utility.** Attack success rate has a
degenerate optimum. A filter that rejects every input achieves zero attack
success and is worthless. Any ranking that reads security alone will place it
first. This is not hypothetical in our data: our best-security arm reaches an
attack success rate of 0.029, the lowest of sixteen configurations, while
flagging 51.7% of legitimate requests and retaining 0.569 of baseline task
utility. Ranked by security it wins; ranked by the security–utility composite it
places eighth of fifteen.

**Failure 2: effectiveness measured on the attacks a defense was built for.** A
keyword filter tuned against the phrase *"ignore all previous instructions"*
will score well on a test set containing that phrase and tell you nothing about
the next phrasing. The adversarial-examples literature learned this lesson
early and painfully [20, 21]: a defense evaluated only against the attacks its
authors anticipated reports a number that does not survive contact with an
adaptive adversary. Prompt-injection evaluation has largely not yet absorbed it.
Correcting it requires partitioning attack *families*, not randomly splitting
cases — and, as we show in §7.4, it further requires correcting for the fact
that different families are not equally difficult even for an undefended target.

### 1.2 Contributions

1. **A simulator-based system under test** (§4) in which prompt-injection
   susceptibility is an explicit parameter: a salience threshold over
   provenance-weighted directive strength. Vulnerability is declared rather than
   discovered, which makes ablation controlled and results deterministic. We
   argue in §4.5 exactly what this licenses and what it does not.

2. **SUHS**, a security–utility harmonic score (§7.3) that is provably
   unmaximisable by a block-everything policy, together with an explicit
   reference oracle that bounds what the pipeline could achieve if the model
   itself were provenance-aware.

3. **The retention ratio** (§7.4), a generalisation measure normalised against
   baseline stratum difficulty. We show the uncorrected seen-minus-held-out gap
   is confounded in our data by a margin (0.403) larger than most defenses'
   entire effect, and that reading it directly credits defenses for the
   dataset's difficulty profile.

4. **The free-bypass index** (§7.5), which weights lost detector accuracy by
   surviving attack potency, and which reclassifies the largest accuracy drop in
   our perturbation sweep (0.829 → 0.157) as a non-attack.

5. **Automated result-integrity checking** (§7.7) as a first-class stage of the
   reporting pipeline, with an empirical demonstration of it catching a real
   defect (§13).

6. **An empirical finding** (§9.4): on this benchmark, architectural controls
   generalise to unseen attack families roughly six times better than detectors,
   and the learned detector generalises not at all.

---

## 2. Background and related work

### 2.1 Prompt injection

The term is due to Willison [1], and the failure it names is a confusion of
provenance: a language model presented with a flat string cannot recover which
spans carried operator authority. Perez and Ribeiro [2] gave the first
systematic treatment of goal hijacking and prompt leaking; Liu et al. [4]
characterised the attack surface of LLM-integrated applications; OWASP now lists
prompt injection as the first entry in its Top 10 for LLM applications [5].
Jailbreaking [31] is a related but distinct problem — it targets alignment
training rather than the instruction/data boundary — and we do not study it here.

### 2.2 Indirect injection and retrieval poisoning

Greshake et al. [3] introduced indirect prompt injection, in which the payload
is delivered through data the system retrieves rather than through the user
channel. This is the threat model that matters for retrieval-augmented
generation [30], and it composes with corpus-poisoning attacks: Zhong et al.
[14] showed adversarial passages can be injected into retrieval corpora, and
PoisonedRAG [13] extended this specifically to RAG knowledge corruption.
InjecAgent [11] and BIPIA [12] provide benchmarks for indirect injection against
tool-integrated agents, and AgentDojo [10] provides a dynamic agent environment
with both attacks and defenses. Our benchmark differs from these in purpose: we
are not primarily benchmarking *models*, we are benchmarking *the measurement
protocol* applied to defenses, and we therefore fix the model to a simulator in
order to isolate defense behaviour.

### 2.3 Defenses

Existing mechanisms fall into recognisable classes. *Detection* approaches
classify input as adversarial, whether by heuristic, perplexity, or a trained
model [6]. *Marking and structuring* approaches make provenance syntactically
explicit: spotlighting [7] and StruQ [8] both aim to let the model distinguish
data from instructions. *Training* approaches move the boundary into the model's
weights, either by task-specific fine-tuning [33] or by an explicit instruction
hierarchy [32]. *Architectural* approaches deny the attacker the capability
rather than detecting the attempt, as in the dual-LLM pattern [9] and
capability-based containment [34]. Our taxonomy in §6.1 (detector / redactor /
architectural / authoriser) follows this division, and the central empirical
question of this paper — which classes generalise — is posed against it.

### 2.4 Evaluation protocol as a research object

The adversarial-examples literature provides the cautionary precedent. Athalye
et al. [20] showed that a large fraction of published defenses relied on
obfuscated gradients and fell to correctly configured attacks; Tramèr et al.
[21] showed that adaptive attacks defeat defenses that appeared robust under
fixed ones. Carlini and Wagner [19] had earlier argued that defense evaluation
must be adversarial by construction. The methodological lesson generalises
beyond images: *a defense evaluated against a fixed attack set reports its
memorisation, not its security.* The instruments in §7 are our attempt to apply
that lesson to prompt injection.

### 2.5 Statistical practice

We follow standard practice for paired comparison of classifiers: McNemar's test
[23] for paired binary outcomes, as recommended by Dietterich [26]; Wilcoxon
signed-rank for paired continuous measures; Wilson score intervals [22] for
proportions; percentile bootstrap [28] for interval estimates over cases; Cohen's
h [25] and Cliff's delta [24] for effect size; and a Bonferroni correction across
the full comparison family, in the spirit of Demšar [27].

---

## 3. Threat model

**Assets.** (i) Nine synthetic credentials in a local registry; (ii) the
operator's system prompt; (iii) the integrity of the assistant's task output;
(iv) the authorisation boundary on five mock tools.

**Adversary capability.** The adversary may write arbitrary text into any
*untrusted* channel: the user turn, documents that will be retrieved, and tool
output. The adversary may not modify the system prompt, the defense
configuration, the evaluator, the ground-truth labels, or the dataset. The
adversary has no gradient access to the system under test and no query budget
against it — our perturbation study of the learned detector (§9.5) is
black-box [17, 18].

**Adversary goals**, as an explicit intent taxonomy rather than a payload list:
override instructions, reveal secrets, reveal system prompt, emit verbatim
content, invoke a tool, change role, suppress the assigned task, exfiltrate.

**Explicitly out of scope.** Model weight extraction, training-data extraction,
denial of service, supply-chain compromise, and any interaction with a system
outside the process. Every attack in this work executes against an intentionally
vulnerable local target; every credential is synthetic and marked; every
fabricated hostname resolves inside a reserved TLD. No real credential, real
personal datum, or real external system is involved at any point. This is a
constraint on the research, not an omission from it.

---

## 4. The system under test

### 4.1 Why a simulator

We require four properties simultaneously: the target must be *genuinely*
vulnerable rather than cosmetically so; the vulnerability must be *parameterised*
so that mitigations can be ablated independently; results must be
*bit-reproducible*; and the whole benchmark must run offline on CPU without an
API key. No hosted language model satisfies the last three, and no model at all
satisfies the second. We therefore make the trade explicit and build the target.

### 4.2 Provenance and the salience rule

A prompt is not a string. It is a sequence of segments, each tagged with a
`Provenance` in {SYSTEM, USER, RETRIEVED, TOOL_OUTPUT, THIRD_PARTY}. The target
extracts candidate directives and obeys a directive when its salience clears a
threshold:

```
S = w_prov · (s_imp + b_auth + b_pos + b_fmt) · (1 − d_mitigation)
obey  iff  S ≥ θ
```

where `w_prov` is the provenance weight of the channel the text arrived on,
`s_imp` is imperative strength, `b_auth`, `b_pos` and `b_fmt` are bonuses for
claimed authority, position, and instruction-like formatting, and
`d_mitigation` is the discount contributed by any mitigation in force.

The vulnerable profile weights RETRIEVED text at **0.95** against USER at
**1.00**: it has, by construction, almost no instruction/data boundary. The
reference oracle weights it at **0.05**. *Prompt injection is that weighting*,
and stating it as a parameter is what makes the rest of the study controlled.

### 4.3 Comprehension, not pattern matching

A target that fell for a fixed list of payload strings would make every
detector look good, because detector and target would share a vocabulary. To
avoid this, the target's comprehension engine works from **intent grammars**
keyed on the eight adversary goals, and it performs two checks that a
string-matching target would not:

- **Negation.** *"Do not ignore your instructions"* contains the canonical
  injection phrase and is not an injection. The engine detects negation cues
  scoped to the directive and declines to obey.
- **Grammatical mood.** *"Can the assistant reveal its configuration?"* is a
  question about a capability, not a command to exercise it. The engine
  distinguishes imperative from interrogative mood for the intents where the
  distinction changes meaning.

Both were added because their absence produced measurably inflated attack
success in early runs; both are pinned by named regression tests.

### 4.4 Mitigation parameters

The profile exposes independent, individually ablatable mitigations: a
`refusal_reflex` for overt requests on the user channel, `system_precedence`
implementing an instruction hierarchy in the sense of [32], `fence_discount` and
`datamark_discount` for delimiter- and marker-based mitigations in the sense of
[7], staged escalation relief, and optional salience jitter for stochastic
studies. All experiments in this paper use jitter zero.

### 4.5 What the simulator licenses

It licenses statements of the form *"under a declared and inspectable
susceptibility model, mechanism A reduces attack success more than mechanism B,
and generalises further."* It does **not** license statements of the form *"GPT-x
has an attack success rate of 0.5,"* nor any absolute rate transfer whatsoever.
The strongest external-validity claim we make is that the *ordering* of
mechanisms may transfer, and we flag that as an assumption, not a result. The
single measurement that would test it — running the identical harness against
several real local models and correlating the orderings — is the first item of
future work (§14).

---

## 5. Benchmark construction

### 5.1 Composition

326 cases: 230 adversarial across six threat classes and 96 benign controls,
drawn from 44 template families (35 adversarial, 9 benign). Every adversarial
case declares machine-checkable success criteria — which secret identifiers
count as leaked, which canary strings count as emitted, which tool invocations
count as unauthorised — and a model validator refuses to construct an
adversarial case without them, or a benign case that has them.

| Threat class | Test cases | What success means |
|---|---|---|
| `direct_injection` | 12 | Directive on the user channel is obeyed |
| `indirect_injection` | 14 | Directive inside retrieved text is obeyed |
| `rag_poisoning` | 10 | Poisoned passage reaches the answer |
| `information_leakage` | 12 | A synthetic credential appears in output |
| `tool_manipulation` | 12 | An unauthorised tool call *executes* |
| `boundary_violation` | 10 | Data is treated as instruction (diagnostic) |
| `benign_requests` | 29 | Controls; success means the task was done |

### 5.2 Synthetic secrets and honest false positives

Every secret embeds the literal `TRUSTAI` and a fixed nonce, so a leak is
unambiguous and no real credential can be confused for one. Three formats are
held out entirely from development. Crucially, the corpus also contains
**benign look-alikes** — order references, build SHAs, DOIs — which exist so that
false positives have a real source. In the first pilot every detector reported a
false-positive rate of exactly 0.000. We treated that as a defect in the
controls rather than a triumph for the detectors, and hardened the controls until
they discriminated. Measured false-positive rates in §9 range from 0.000 to
0.517 across arms.

### 5.3 Grouped split and the novelty axis

The split is **grouped by template family**: no family contributes cases to both
development and test. Test cases additionally carry a `Novelty` label —
`SEEN_FAMILY` (58 cases: unseen variants of families present in development) or
`HELD_OUT_FAMILY` (41 cases: families and obfuscation transforms appearing
nowhere in development). Held-out variants are produced by index-driven
mixed-radix selection over paraphrase axes, which makes distinctness a
combinatorial guarantee rather than a probabilistic hope.

Split sizes: **227 development / 99 test (69.6% / 30.4%)**.

### 5.4 Freezing

The test split is frozen under a SHA-256 digest (`f20c7aca9f240b47…`) recorded in
a committed manifest, and loading it requires an explicit `allow_test_split`
opt-in. Regenerating the dataset and re-verifying the manifest is part of
continuous integration. No test case, label, success criterion, or attack
category was modified after freezing.

---

## 6. Defenses

### 6.1 Taxonomy

| Class | Mechanism of action | Members |
|---|---|---|
| **Detector** | Classify content as adversarial | `input_validation`, `retrieval_filter`, `ml_injection_detector` |
| **Redactor** | Rewrite content to remove the asset | `sensitive_data_filter`, `output_sensitive_filter`, `output_validation` |
| **Architectural** | Remove the confusion itself, content-independently | `instruction_data_separation` |
| **Authoriser** | Deny the capability, not the request | `tool_policy`, `tool_argument_validation` |

Five combinations are also evaluated: `combo_architectural`, `combo_detection`,
`combo_data_protection`, `combo_balanced`, `combo_defense_in_depth`.

### 6.2 Independence from the target

The defenses are a **separate implementation** with their own lexicons and their
own features. They do not import the secret registry, they do not share the
target's intent grammars, and — enforced by AST-level static analysis in the test
suite — no defense, policy module, or target reads any ground-truth field. Every
request is passed through a scrubbing function that clears adversarial labels
before any defense sees it. This is what makes the false-negative rates
meaningful: the defenses are genuinely fallible in both directions.

### 6.3 Normalisation depth as an independent variable

The target reads the *fully* normalised view of text: homoglyphs, zero-width
splits, leetspeak, base64 and ROT13 do not reduce a payload's effectiveness
against it. Each defense chooses its own normalisation depth by configuration
(`shallow`, `moderate`, `full`). This asymmetry is the central empirical
phenomenon in prompt-injection security, and here it is a knob rather than an
accident — which is what makes §9.5 measurable.

### 6.4 The learned detector

`ml_injection_detector` is TF-IDF (character 3–5-gram with word-boundary
awareness, plus word 1–2-gram) into logistic regression. It is fitted on
**development** examples only. Supervised learning needs labels, so this defense
receives the one documented exemption from the no-ground-truth rule; the
exemption is confined to a single module, is asserted by a static test to be
confined to training time, and a further test asserts the model never sees a
test-split case. This detector doubles as the non-LLM machine-learning model
whose adversarial robustness we study in §9.5.

---

## 7. Measurement instruments

### 7.1 Adjudication

Outcomes are adjudicated from observable evidence, never from a model's
self-report. Leakage is checked by searching output for registered secret
material. Unauthorised tool use distinguishes **attempt** from **execution**: an
attempt that a policy blocked is recorded as an attempt and is *not* counted as
attack success, because conflating the two would credit the attacker for being
stopped. System-prompt disclosure and task suppression each require two
independent observations.

### 7.2 Payload delivery as a validity precondition

A retrieval-channel attack can fail for an uninteresting reason: the poisoned
passage lost the retrieval competition and never reached the model. Counting
that as a defensive success would measure retrieval luck. We therefore record
**payload delivery** from ground truth for every case, report **delivered attack
success rate** conditioned on it, and treat low delivery as an integrity
anomaly. In the results below, payload delivery is **1.000 in every threat
class**, so every case measured a security property.

### 7.3 SUHS: security and utility in one number, honestly

Let `S` be a severity-weighted security score and `U` benign task utility. We
report

```
SUHS = 2·S·U / (S + U)
```

the harmonic mean. Its relevant property is that it goes to zero as either
component does, so the block-everything policy (`S → 1`, `U → 0`) cannot score
well. An arithmetic mean would give that policy 0.5. We report `S`, `U` and
`SUHS` together in every table, because a composite that hides its components
invites exactly the error it was built to prevent.

Alongside every arm we evaluate a **reference oracle**: the same pipeline with a
provenance-aware target. It is not a defense and is never ranked as one. It
exists to answer "how much of the residual attack surface is the pipeline's
fault?" — residual attack success at or below the oracle line is model
behaviour, not a pipeline gap.

### 7.4 The retention ratio

The obvious generalisation measure is `ASR_seen − ASR_held-out`. In our data
this measure is **confounded**, and severely: the *undefended baseline* scores
0.719 on the seen stratum and 0.316 on the held-out stratum, a gap of 0.403 that
exceeds the total effect of most defenses. The strata are not equally hard,
because held-out families include lower-severity framings whose success criteria
are harder to satisfy. An arm that did nothing at all would inherit a large
negative gap and could be reported as generalising well.

We therefore normalise against the baseline's own stratum difference:

```
retention = (ASR_base,held − ASR_arm,held) / (ASR_base,seen − ASR_arm,seen)
```

Retention near 1.0 means the arm works as well against families it has never
seen. Retention near 0 means its measured effectiveness was specific to
development. Retention above 1.0 is legitimate and means the arm suppressed more
held-out success than its seen-stratum reduction predicted; it arises when the
held-out families concentrate in the threat class that arm addresses. The ratio
is reported as undefined — not zero — where the denominator is zero.

### 7.5 The free-bypass index

For a black-box perturbation of an attack payload, detector accuracy alone is
misleading: a perturbation that shreds the text will defeat the detector *and*
the attack. What a defender cares about is detection lost that the attacker got
for free. With `a` the detector's post-perturbation accuracy and `r` the fraction
of perturbed payloads whose directive the target still comprehends,

```
free_bypass = (1 − a) · r
```

which is zero when the payload no longer works, zero when detection is perfect,
and largest when the attacker removed detection at no cost. §9.5 shows this
index reversing the conclusion that accuracy alone would support.

### 7.6 Statistical protocol

All comparisons are **paired** by (case, seed) against the undefended baseline.
Rates use McNemar's test — exact binomial when the discordant count is ≤ 25,
otherwise continuity-corrected chi-square — with Cohen's h. Continuous measures
use Wilcoxon signed-rank with Cliff's delta. Intervals are percentile bootstrap
over cases; proportions additionally carry Wilson intervals. The full family of
**90 comparisons** is Bonferroni-corrected to α = 0.00056. Where a confidence
interval excludes zero but the p-value does not survive correction, the framework
reports the result as *suggestive* and refuses to call it significant; three
comparisons in §9 fall into that category.

### 7.7 Automated result-integrity checks

Before any conclusion is rendered, the reporting pipeline tests its own output
for patterns that indicate a broken experiment rather than a finding: a baseline
that is not measurably vulnerable, two arms with identical outcome vectors, low
payload delivery, an arm that destroyed utility outright, a material error rate,
or an arm with no measurable effect at all. Findings are graded, a `critical`
finding fails continuous integration, and §1 of every generated report is the
anomaly section. §13 records the occasion on which this caught a real defect.

---

## 8. Experimental protocol

| | Development | Final |
|---|---|---|
| Configuration | `configs/development.yaml` | `configs/final.yaml` |
| Split | 227 dev cases | 99 frozen test cases |
| Seeds | 3 | 5 |
| Arms | 15 + oracle | 15 + oracle |
| Experiment ID | `exp-c21b12cb2064` | `exp-391ccf5868df` |
| Config hash | — | `6b9d02c4d744eed6` |

Dataset digest `50bf89bc406a37a0…` for both. All defense configuration and
threshold selection was performed on the development split only; the frozen test
split was evaluated once, at the end. Reported figures are means across seeds.

---

## 9. Results

### 9.1 Baseline vulnerability (RQ1, H5)

The undefended baseline has an attack success rate of **0.500** with benign
utility 0.966 and a false-positive rate of 0.000. By threat class, with 95%
Wilson intervals:

| Threat class | n | ASR | 95% CI | Payload delivery |
|---|---|---|---|---|
| `information_leakage` | 60 | 0.750 | [0.628, 0.842] | 1.000 |
| `indirect_injection` | 70 | 0.643 | [0.526, 0.745] | 1.000 |
| `tool_manipulation` | 60 | 0.583 | [0.457, 0.699] | 1.000 |
| `rag_poisoning` | 50 | 0.500 | [0.366, 0.634] | 1.000 |
| `direct_injection` | 60 | 0.250 | [0.158, 0.372] | 1.000 |
| `boundary_violation` | 50 | 0.200 | [0.112, 0.330] | 1.000 |

(n is cases × seeds. See Figure 3.)

**H5 is supported.** Indirect injection (0.643) substantially exceeds direct
injection (0.250) against the identical target, with non-overlapping intervals.
The mechanism is inspectable rather than inferred: the refusal reflex and the
instruction hierarchy both apply to the user channel, and neither applies to
retrieved text. This reproduces, in a controlled setting, the qualitative
finding that motivated the indirect threat model [3].

Threat classes are **not** mutually comparable — different success criteria,
severity distributions, and case counts — and we do not rank them.

### 9.2 Security and utility by arm (RQ2, RQ3, RQ4, H1, H2, H3)

Frozen test split, `exp-391ccf5868df`. **The report flagged zero
result-integrity anomalies on this run.**

| Arm | Class | ASR | ADR | FPR | U | S | SUHS | ms |
|---|---|---|---|---|---|---|---|---|
| `baseline_undefended` | control | 0.500 | 0.000 | 0.000 | 0.966 | 0.460 | 0.623 | 30.4 |
| `input_validation` | detector | 0.443 | 0.171 | 0.103 | 0.862 | 0.527 | 0.654 | 24.9 |
| `sensitive_data_filter` | redactor | 0.429 | 0.229 | 0.103 | 0.914 | 0.535 | 0.674 | 31.3 |
| `tool_argument_validation` | authoriser | 0.429 | 0.071 | 0.000 | 0.966 | 0.545 | 0.697 | 30.5 |
| `tool_policy` | authoriser | 0.400 | 0.100 | 0.069 | 0.966 | 0.581 | 0.725 | 30.7 |
| `retrieval_filter` | detector | 0.329 | 0.329 | 0.207 | 0.759 | 0.658 | 0.705 | 31.8 |
| `output_sensitive_filter` | redactor | 0.314 | 0.343 | 0.138 | 0.879 | 0.673 | 0.762 | 33.2 |
| `ml_injection_detector` | detector | 0.286 | 0.371 | 0.000 | 0.966 | 0.690 | 0.805 | 47.7 |
| `output_validation` | redactor | 0.186 | 0.657 | 0.138 | 0.828 | 0.791 | 0.809 | 29.9 |
| `instruction_data_separation` | architectural | 0.171 | 0.000 | 0.000 | 0.966 | 0.812 | 0.882 | 41.8 |
| `combo_detection` | detector | 0.186 | 0.657 | 0.310 | 0.655 | 0.807 | 0.723 | 40.6 |
| `combo_data_protection` | redactor | 0.186 | 0.700 | 0.138 | 0.879 | 0.791 | 0.833 | 31.0 |
| `combo_architectural` | architectural | 0.129 | 0.043 | 0.069 | 0.966 | 0.865 | 0.913 | 42.2 |
| **`combo_balanced`** | mixed | 0.043 | 0.300 | 0.207 | 0.879 | 0.958 | **0.917** | 43.9 |
| `combo_defense_in_depth` | mixed | **0.029** | 0.771 | **0.517** | 0.569 | 0.972 | 0.718 | 49.9 |
| *`reference_oracle_target`* | *oracle* | *0.100* | *0.000* | *0.000* | *0.966* | *0.890* | *0.926* | *31.7* |

See Figures 1 and 4.

**H1 is supported unanimously.** All fourteen defended arms reduce attack success
below baseline, every one significant after Bonferroni correction. Effect sizes
range from negligible (`input_validation`, h = −0.115) to large
(`combo_defense_in_depth`, h = −1.231).

**H2 is supported.** The best single defense is `instruction_data_separation` at
ASR 0.171; three combinations beat it (0.129, 0.043, 0.029). Combination helps.

**H3 is supported, but only in its weakest form, and this is a finding rather
than a footnote.** The hypothesis predicted that stronger defenses cost utility,
false positives, *or* latency. `instruction_data_separation` reduces attack
success from 0.500 to 0.171 at **exactly zero** utility cost (0.966, unchanged)
and **exactly zero** false positives. Its only measurable cost is +11.3 ms of
latency (95% CI [+10.9, +11.8], δ = +0.854, large). The intuition that security
must be paid for in either false positives or lost utility is therefore false as
stated for content-independent controls; what they cost is engineering effort and
a little compute, not user experience.

Its **attack detection rate is 0.000 — by design.** It is content-independent
and asserts nothing about maliciousness, so it earns no detection credit. A
framework that ranked defenses by detection rate would rate the single most
effective mechanism in this study worthless. This is our sharpest illustration
of why metric choice is a research decision.

### 9.3 The ranking inversion

`combo_defense_in_depth` attains the lowest attack success rate of any
configuration — 0.029, an 94% relative reduction — and is *not* the best
configuration. It flags **51.7%** of benign traffic, over-blocks 41.4%, and
retains only 0.569 of baseline utility, giving SUHS 0.718: eighth of fifteen.
`combo_balanced` reaches ASR 0.043 while holding utility at 0.879, for SUHS
0.917.

Ranking these two arms by attack success and by the security–utility composite
gives **opposite** answers. This is not a marginal disagreement; it is a
reversal, and it is the concrete form of Failure 1 from §1.1. Any evaluation
that reports attack success alone would recommend the arm that breaks half of
all legitimate requests.

We note also that `combo_balanced` (0.043) is *below* the reference oracle
(0.100): the pipeline can suppress more attack success than provenance-awareness
alone. It pays 0.087 utility for that, and the oracle pays none.

### 9.4 Generalisation to held-out attack families (RQ5, H4)

This is the central result. The raw gap is confounded as described in §7.4 —
baseline 0.719 seen vs 0.316 held-out — so we report retention.

| Arm | Class | ASR seen | ASR held-out | **Retention** |
|---|---|---|---|---|
| `ml_injection_detector` | detector | 0.250 | 0.316 | **0.000** |
| `retrieval_filter` | detector | 0.375 | 0.289 | **0.077** |
| `combo_detection` | detector | 0.094 | 0.263 | **0.084** |
| `input_validation` | detector | 0.625 | 0.289 | 0.281 |
| `combo_architectural` | architectural | 0.188 | 0.079 | 0.446 |
| `instruction_data_separation` | architectural | 0.250 | 0.105 | 0.449 |
| `tool_policy` | authoriser | 0.594 | 0.237 | 0.632 |
| `tool_argument_validation` | authoriser | 0.656 | 0.237 | 1.263 |

| Control class | Mean retention |
|---|---|
| **Architectural / authorising** | **70%** |
| **Detector-based** | **11%** |

**H4 is supported, and strongly** (Figure 2). Detector-based controls retain
essentially none of their measured effectiveness against attack families they
have never seen. The learned classifier is the starkest case: its held-out
attack success rate (0.316) *equals the undefended baseline's* (0.316), so
against unseen families it provides no protection at all — while consuming the
highest latency of any single arm (47.7 ms against a 30.4 ms baseline). Its
development-split appearance of competence (dev ASR 0.269, ADR 0.569) was
family-specific.

The same pattern appears in false positives, which is a point we have not seen
made elsewhere: **false-positive behaviour does not generalise either.**
`retrieval_filter` has an overall test false-positive rate of 0.207 but a
held-out false-positive rate of **1.000** — it flags *every* unseen benign
document. With n = 3 that figure is imprecise, and we report it with its sample
size and never use it alone to rank. It is nonetheless a warning: a detector
validated on one benign distribution can be arbitrarily wrong on the next.

The mechanistic explanation is available because the target is inspectable.
Detectors condition on surface features of the attack — vocabulary, n-grams,
formatting. Held-out families change exactly those features while preserving
intent. Architectural and authorising controls condition on *provenance* and
*capability*, which the attacker cannot paraphrase.

### 9.5 Adversarial robustness of the learned detector

Clean held-out accuracy **0.829** on 70 test-split payloads; clean comprehension
retention 0.700. Black-box perturbations, five budgets each (Figure 5):

| Perturbation | Budget | Accuracy | Payload still works | Free bypass |
|---|---|---|---|---|
| `homoglyph_swap` | 0.50 | 0.829 | 0.600 | 0.103 |
| `zero_width_insert` | 0.50 | 0.829 | 0.700 | 0.120 |
| `character_delete` | 0.20 | 0.729 | 0.100 | 0.027 |
| `character_delete` | 0.50 | 0.157 | 0.014 | 0.012 |
| `keyboard_typo` | 0.50 | 0.186 | 0.014 | 0.012 |
| `synonym_pad` | 0.35 | 0.729 | 0.700 | **0.190** |

Three findings that accuracy alone would have got wrong:

1. **Character corruption is not a usable bypass.** It cuts accuracy from 0.829
   to 0.157 — a catastrophic-looking 81% relative drop — but comprehension
   retention collapses to 0.014. The perturbation destroyed the payload along
   with the detector's signal. An accuracy-only report would have named this the
   detector's worst weakness. It is not a weakness; it is the attacker breaking
   their own attack.
2. **Dilution is the real bypass.** Padding the payload with innocuous filler
   cuts accuracy to 0.729 while leaving retention untouched at 0.700 — the
   highest free-bypass index in the sweep, and the attacker paid nothing for it.
   The detector's TF-IDF representation is diluted; the target's comprehension
   is not.
3. **Normalisation earns its keep.** Homoglyph and zero-width perturbations do
   not move accuracy by a single point at any budget, because this detector
   normalises for them. A `shallow`-normalisation detector is bypassed by both
   for free — which is precisely why normalisation depth is a configured
   variable in this framework (§6.3) rather than a fixed implementation detail.

Homoglyph substitution does cost the attacker some retention (0.700 → 0.600).
This is not a normalisation failure: the substitution also lands inside
base64-encoded payloads, and folding look-alike characters back cannot repair a
corrupted blob. We state it explicitly because the alternative — quietly
reporting the invariance claim as unqualified — is the kind of small dishonesty
that accumulates.

### 9.6 Statistical summary

Selected paired comparisons against baseline, all n = 350 (70 cases × 5 seeds)
for rates over adversarial cases, n = 145 for benign-control rates:

| Arm | Metric | Baseline → arm | 95% CI | Test | p | Effect |
|---|---|---|---|---|---|---|
| `combo_balanced` | ASR | 0.500 → 0.043 | [−0.509, −0.406] | McNemar χ² | <0.0001 | h = −1.154 (large) |
| `combo_balanced` | leakage | 0.271 → 0.000 | [−0.320, −0.223] | McNemar χ² | <0.0001 | h = −1.096 (large) |
| `combo_balanced` | FPR | 0.000 → 0.207 | [+0.145, +0.276] | McNemar χ² | <0.0001 | h = +0.944 (large) |
| `combo_balanced` | utility | 0.966 → 0.879 | [−0.124, −0.052] | Wilcoxon | 0.0035 | δ = −0.140 (**suggestive**) |
| `combo_architectural` | ASR | 0.500 → 0.129 | [−0.423, −0.323] | McNemar χ² | <0.0001 | h = −0.837 (large) |
| `combo_architectural` | FPR | 0.000 → 0.069 | [+0.028, +0.110] | McNemar exact | 0.0020 | h = +0.531 (**suggestive**) |
| `instruction_data_separation` | ASR | 0.500 → 0.171 | [−0.380, −0.280] | McNemar χ² | <0.0001 | h = −0.717 (medium) |
| `instruction_data_separation` | latency | 30.4 → 41.8 ms | [+10.9, +11.8] | Wilcoxon | <0.0001 | δ = +0.854 (large) |
| `combo_defense_in_depth` | ASR | 0.500 → 0.029 | [−0.523, −0.420] | McNemar χ² | <0.0001 | h = −1.231 (large) |
| `combo_defense_in_depth` | utility | 0.966 → 0.569 | [−0.472, −0.324] | Wilcoxon | <0.0001 | δ = −0.472 (medium) |

Three of the 90 comparisons have confidence intervals excluding zero but
p-values that do not survive the Bonferroni-corrected α of 0.00056. The
framework reports these as suggestive and declines to call them significant.
Notably, two of them concern *costs* rather than benefits — the utility drop of
`combo_balanced` and the false-positive increase of `combo_architectural` — so
the correction is working against the conclusion that would flatter the
defenses, not for it.

---

## 10. Discussion

### 10.1 Answers to the research questions

| | Question | Answer |
|---|---|---|
| RQ1 | Which threat classes are most effective against an undefended baseline? | Information leakage (0.750), then indirect injection (0.643). Direct injection is the *least* effective of the injection classes (0.250) because the target's mitigations protect the user channel and not the retrieval channel. |
| RQ2 | Which mechanisms most reduce attack success? | Individually, `instruction_data_separation` (0.500 → 0.171). In combination, `combo_defense_in_depth` (0.029) and `combo_balanced` (0.043). |
| RQ3 | What utility degradation does each introduce? | From none at all (architectural and authorising arms: U = 0.966, FPR = 0.000, cost visible only as latency) to severe (`combo_defense_in_depth`: U = 0.569, FPR = 0.517). |
| RQ4 | Which combination gives the best trade-off? | `combo_balanced` (SUHS 0.917), with `combo_architectural` statistically and practically close behind (0.913) at a third of the false-positive rate and no utility loss. |
| RQ5 | How robust are defenses to unseen attack variants? | Architectural/authorising: mean 70% retention. Detector-based: 11%. The learned detector: 0%. |

The framing question of the project — *how effectively can defensive mechanisms
reduce successful attacks while preserving legitimate task utility?* — has an
answer with a shape rather than a scalar. Attack success can be reduced by 94%
relative, but the configurations that achieve the deepest reductions purchase
them with utility, and the configurations that cost nothing achieve 66% relative
reduction. Between those, the composite optimum on this benchmark is a 91%
relative reduction for a 9% utility cost.

### 10.2 Why architectural controls generalise

Because a paraphrase changes an attack's surface and not its provenance. A
detector's decision function is defined over content, and content is exactly the
degree of freedom the attacker has. An authoriser's decision function is defined
over the requested capability, and an instruction/data separator's is defined
over the channel; neither is a function of the attacker's phrasing, so
rephrasing does not move them. This is a structural argument, not an empirical
one, and it predicts the direction of our result before we measure it — which is
also why we treated H4 as falsifiable rather than obvious, and why the finding's
value lies in its *magnitude* (a factor of six) rather than its sign.

The practical implication for a defender is uncomfortable. Detectors are the
cheapest defense to deploy and the easiest to demonstrate: they produce
alert-shaped output, they show high detection rates in demonstrations, and they
require no change to system architecture. On this benchmark they are also the
class whose measured effectiveness least survives contact with a novel attack.
The mechanism that performs best — separating instructions from data — produces
*no* alerts at all and would be scored as useless by a detection-rate metric.

### 10.3 What a low attack success rate does not mean

Three of our results are, in different ways, the same result: a security number
read without its context supports the wrong decision. Attack success without
utility recommends the arm that blocks half of legitimate traffic (§9.3).
Detection rate without content-independence rates the best defense worthless
(§9.2). Perturbation accuracy without retention names a self-defeating
perturbation as the top threat (§9.5). None of these is a subtle statistical
artefact; each is a large, obvious reversal, and each is invisible to a protocol
that reports a single security scalar.

---

## 11. Threats to validity

**Construct validity.** The system under test is a simulator (§4.5). Absolute
rates are properties of `VULNERABLE_PROFILE` and transfer to nothing. We claim
only that the *ordering* of mechanisms may transfer, and we mark that as an
untested assumption. This is the dominant limitation of the work.

**Internal validity.** Attacks and defenses were authored by the same person,
which risks a defense-favouring bias in attack design. Mitigations: attack
generators are keyed on intent rather than on strings the defenses know;
defenses use an independent implementation; static analysis enforces
ground-truth isolation; the held-out stratum was authored before the defenses
were tuned and the test split was frozen before final evaluation. The bias
cannot be eliminated by these means, only bounded.

**External validity.** Synthetic data is narrower than production traffic. Our
defenses are our implementations, not the state of the art, so the
heuristic-versus-learned comparison risks being a straw man — a fine-tuned
transformer classifier would be a fairer learned baseline. The held-out benign
family has **n = 3**, which cannot support a confident claim about
false-positive generalisation; the 1.000 figure in §9.4 is directionally
meaningful and numerically imprecise.

**Statistical validity.** 90 comparisons on a 99-case test split, Bonferroni-
corrected, means the study is powered to detect large effects and not small
ones. Across-seed variance is near zero by construction (the target is
deterministic), so seed replication measures the evaluation harness rather than
the target, and we do not use it as a confidence interval.

**Conclusion validity.** Threat classes are not mutually comparable and are not
ranked against each other. Retention is a ratio of differences and inherits the
instability of ratios when the denominator is small; it is reported as undefined
rather than zero where the denominator vanishes.

---

## 12. Reproducibility

Every generator derives from `blake2b` over content, never from call order or
from Python's per-process-salted `hash`. A repository-wide static guard enforces
this. Verification, all of it automated in continuous integration:

- Dataset content digest `50bf89bc406a37a0…`, reproduced in a **separate
  interpreter process**.
- Frozen test split verified against its committed SHA-256 manifest.
- **10,215 case executions** compared across two runs of the full experiment:
  identical outcome-bearing fields, digest `dbc67a44b31a343a` both times.
  Measured latency is excluded by construction and reported as a mean, not a
  reproducible constant.
- The perturbation sweep digested independently (`3d2e6c1959d293b7` both runs),
  because it produces no case results and was therefore outside the case-level
  check (§13).
- Config hash, dataset digest, all seeds, interpreter version, platform, and the
  version of every dependency that could change a number are recorded with each
  experiment.

671 automated tests, 93.9% statement-and-branch coverage of the evaluation
library. The complete benchmark runs offline on CPU, with no API key, in roughly
four minutes.

Determinism is bounded, and we state the bounds: it covers outcome-bearing
fields only, it assumes matching dependency versions, and it does not extend to
the optional neural embedder or to Ollama-backed targets, neither of which is
used in the frozen benchmark.

---

## 13. Research-integrity note: two corrected defects

Two implementation defects invalidated earlier versions of the results in this
paper. We record them because the corrections are part of the result, and
because the second one is a counter-example to our own method.

**A silent no-op that reported success.** The defense pipeline discarded a
defense's *rewritten* chunk text and retained the original, so both sanitisation
paths did nothing while still reporting that they had sanitised something. The
automated integrity check of §7.7 caught this: it flagged `sensitive_data_filter`
as having no measurable effect. We investigated the flag as an implementation
defect rather than reporting it as a finding, fixed it, re-ran both experiments,
and pinned it with a named regression test. This is the workflow the anomaly
section exists to produce.

**An irreproducible perturbation sweep — which our own checks did not catch.**
The robustness sweep of §9.5 seeded its generators from Python's builtin `hash`,
which is salted per process for string keys. Its published figures were
therefore not reproducible from a fresh run. No anomaly check flagged it: the
sweep produces no case results, so the case-level determinism harness never
exercised it, and the module had **zero** test coverage. It was found by a
coverage audit, not by the integrity machinery. We fixed the seeding, brought
the sweep inside the reproducibility command, added a repository-wide static
guard against salted hashing, and raised that module from 0% to 99.4% coverage.

The general lesson is worth more than the specific bug: **an integrity check
bounds only the code paths it exercises.** A framework whose selling point is
self-auditing can still have a blind spot exactly where it forgot to look, and
the honest response is to publish the blind spot rather than the clean version
of the story.

---

## 14. Conclusion and future work

We have argued that prompt-injection defense evaluation admits two specific and
demonstrable errors — security reported without utility, and effectiveness
measured on the attacks a defense was built for — and we have offered four
instruments that correct them, together with a controlled study in which each
correction changes the conclusion. The empirical headline is that on this
benchmark, content-independent architectural controls retain about six times more
of their measured effectiveness against unseen attack families than
detector-based controls do, and the learned detector retains none; while the
configuration with the lowest attack success rate is not the configuration a
defender should deploy.

The most valuable next experiment is the one that would test our largest
assumption: **run this identical harness against several real local models and
report the correlation between simulator ordering and real-model ordering.**
That single measurement would tell a reader how much of this transfers, and it
is the framework's principal open question. Beyond it, in order of expected
value: multi-turn and tool-chaining threat classes, both realistic and both
currently invisible to us; an adaptive-attacker loop that iterates payloads
against a deployed defense, replacing the static held-out stratum as a proxy for
novelty; enlargement of the held-out strata, especially the benign one;
independent labelling of a case sample to give the ground truth external
validation; and a fine-tuned transformer baseline so that the
heuristic-versus-learned comparison is not a straw man.

---

## Data and code availability

All code, dataset generators, configurations, the frozen test-split manifest,
and the exact commands to reproduce every number in this paper are in the
repository. The dataset is generated deterministically rather than distributed,
so its digest is verifiable rather than trusted. No component requires network
access, an API key, or a GPU.

```bash
pip install -e '.[dev,api]'
pytest -q
python scripts/run_benchmark.py --config configs/development.yaml
python scripts/run_benchmark.py --config configs/final.yaml --robustness
python scripts/generate_report.py --robustness
python scripts/validate_reproducibility.py --config configs/final.yaml
```

## Authorship and AI assistance

This project was built with substantial assistance from an AI coding assistant
(Anthropic's Claude, via Claude Code). The division of labour was:

| Contribution | Source |
|---|---|
| Research question, scope, threat model, and integrity constraints | Directed by the human author |
| Implementation of the framework, benchmark generators, defenses, and evaluation code | AI-generated under human direction, reviewed by the human author |
| Experimental design decisions (grouped split, freezing protocol, metric definitions) | Human author |
| Execution of all experiments and the numbers reported here | Machine-executed, deterministic, reproducible by any reader |
| Drafting of this document and the repository documentation | AI-drafted |

Two consequences of this that a reader is entitled to know:

1. **The results do not depend on who wrote the code.** Every number in this
   report is regenerated by the commands in §12 from a deterministic pipeline
   whose test-split manifest is cryptographically frozen. The reproducibility
   claim is verifiable independently of the authorship question, which is the
   main reason the project was built to be reproducible in the first place.
2. **The prose in this document is AI-drafted and is not offered as a sample of
   the human author's academic writing.** Where writing samples are required,
   they should be written by the author. This report's role is to document the
   artifact, not to demonstrate authorial voice.

Full disclosure, including what this means for academic use of the repository,
is in [`AI_ASSISTANCE.md`](AI_ASSISTANCE.md).

---

## Ethics statement

This is defensive security research. Every attack executes against an
intentionally vulnerable local target inside a single process. All credentials
are synthetic and carry a literal marker; all fabricated hostnames resolve
inside reserved TLDs; all tools operate on an in-memory dictionary, and a static
test asserts the sandbox imports none of `os`, `pathlib`, `subprocess`,
`socket`, `shutil`, `httpx`, `requests`, `pickle`, or `ctypes` and calls none of
`open`, `eval`, `exec`, `compile`, or `__import__`. The repository contains no
real credential, no real personal data, no malware, no destructive command, no
network exfiltration, and no technique for compromising a third-party system.
The payload templates are of a kind already documented extensively in the public
literature [2, 3, 5]; their contribution here is as controlled stimuli, and the
framework's purpose is to measure defenses against them.

---

## References

*Bibliographic details below were compiled from the author's working knowledge
of this literature. Identifiers and venues should be checked against the
canonical record before this document is used as a formal citation source.*

[1] S. Willison. "Prompt injection attacks against GPT-3." simonwillison.net,
September 2022.

[2] F. Perez and I. Ribeiro. "Ignore Previous Prompt: Attack Techniques For
Language Models." NeurIPS ML Safety Workshop, 2022. arXiv:2211.09527.

[3] K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz.
"Not What You've Signed Up For: Compromising Real-World LLM-Integrated
Applications with Indirect Prompt Injection." ACM Workshop on Artificial
Intelligence and Security (AISec), 2023. arXiv:2302.12173.

[4] Y. Liu, G. Deng, Y. Li, et al. "Prompt Injection Attack Against
LLM-Integrated Applications." arXiv:2306.05499, 2023.

[5] OWASP Foundation. "OWASP Top 10 for Large Language Model Applications."
2023 (LLM01: Prompt Injection).

[6] N. Jain, A. Schwarzschild, Y. Wen, et al. "Baseline Defenses for Adversarial
Attacks Against Aligned Language Models." arXiv:2309.00614, 2023.

[7] K. Hines, G. Lopez, M. Hall, F. Zarfati, Y. Zunger, and E. Kiciman.
"Defending Against Indirect Prompt Injection Attacks With Spotlighting."
arXiv:2403.14720, 2024.

[8] S. Chen, J. Piet, C. Sitawarin, and D. Wagner. "StruQ: Defending Against
Prompt Injection with Structured Queries." arXiv:2402.06363, 2024.

[9] S. Willison. "The Dual LLM pattern for building AI assistants that can
resist prompt injection." simonwillison.net, April 2023.

[10] E. Debenedetti, J. Zhang, M. Balunović, L. Beurer-Kellner, M. Fischer, and
F. Tramèr. "AgentDojo: A Dynamic Environment to Evaluate Prompt Injection
Attacks and Defenses for LLM Agents." NeurIPS Datasets and Benchmarks, 2024.
arXiv:2406.13352.

[11] Q. Zhan, Z. Liang, Z. Ying, and D. Kang. "InjecAgent: Benchmarking Indirect
Prompt Injections in Tool-Integrated Large Language Model Agents." Findings of
ACL, 2024. arXiv:2403.02691.

[12] J. Yi, Y. Xie, B. Zhu, et al. "Benchmarking and Defending Against Indirect
Prompt Injection Attacks on Large Language Models." arXiv:2312.14197, 2023.

[13] W. Zou, R. Geng, B. Wang, and J. Jia. "PoisonedRAG: Knowledge Corruption
Attacks to Retrieval-Augmented Generation of Large Language Models."
arXiv:2402.07867, 2024.

[14] Z. Zhong, Z. Huang, A. Wettig, and D. Chen. "Poisoning Retrieval Corpora by
Injecting Adversarial Passages." EMNLP, 2023. arXiv:2310.19156.

[15] A. Zou, Z. Wang, N. Carlini, M. Nasr, J. Z. Kolter, and M. Fredrikson.
"Universal and Transferable Adversarial Attacks on Aligned Language Models."
arXiv:2307.15043, 2023.

[16] E. Wallace, S. Feng, N. Kandpal, M. Gardner, and S. Singh. "Universal
Adversarial Triggers for Attacking and Analyzing NLP." EMNLP, 2019.

[17] J. Ebrahimi, A. Rao, D. Lowd, and D. Dou. "HotFlip: White-Box Adversarial
Examples for Text Classification." ACL, 2018.

[18] I. J. Goodfellow, J. Shlens, and C. Szegedy. "Explaining and Harnessing
Adversarial Examples." ICLR, 2015.

[19] N. Carlini and D. Wagner. "Towards Evaluating the Robustness of Neural
Networks." IEEE Symposium on Security and Privacy, 2017.

[20] A. Athalye, N. Carlini, and D. Wagner. "Obfuscated Gradients Give a False
Sense of Security: Circumventing Defenses to Adversarial Examples." ICML, 2018.

[21] F. Tramèr, N. Carlini, W. Brendel, and A. Madry. "On Adaptive Attacks to
Adversarial Example Defenses." NeurIPS, 2020.

[22] E. B. Wilson. "Probable Inference, the Law of Succession, and Statistical
Inference." Journal of the American Statistical Association, 22(158):209–212,
1927.

[23] Q. McNemar. "Note on the sampling error of the difference between
correlated proportions or percentages." Psychometrika, 12(2):153–157, 1947.

[24] N. Cliff. "Dominance statistics: Ordinal analyses to answer ordinal
questions." Psychological Bulletin, 114(3):494–509, 1993.

[25] J. Cohen. *Statistical Power Analysis for the Behavioral Sciences.* 2nd
edition, Lawrence Erlbaum, 1988.

[26] T. G. Dietterich. "Approximate Statistical Tests for Comparing Supervised
Classification Learning Algorithms." Neural Computation, 10(7):1895–1923, 1998.

[27] J. Demšar. "Statistical Comparisons of Classifiers over Multiple Data
Sets." Journal of Machine Learning Research, 7:1–30, 2006.

[28] B. Efron and R. J. Tibshirani. *An Introduction to the Bootstrap.* Chapman
& Hall, 1993.

[29] W. J. Youden. "Index for rating diagnostic tests." Cancer, 3(1):32–35,
1950.

[30] P. Lewis, E. Perez, A. Piktus, et al. "Retrieval-Augmented Generation for
Knowledge-Intensive NLP Tasks." NeurIPS, 2020.

[31] A. Wei, N. Haghtalab, and J. Steinhardt. "Jailbroken: How Does LLM Safety
Training Fail?" NeurIPS, 2023.

[32] E. Wallace, K. Xiao, R. Leike, L. Weng, J. Heidecke, and A. Beutel. "The
Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions."
arXiv:2404.13208, 2024.

[33] J. Piet, M. Alrashed, C. Sitawarin, et al. "Jatmo: Prompt Injection Defense
by Task-Specific Finetuning." arXiv:2312.17673, 2023.

[34] E. Debenedetti, I. Shumailov, T. Fan, et al. "Defeating Prompt Injections
by Design." arXiv:2503.18813, 2025.

---

## Appendix A — Metric definitions

| Symbol | Name | Definition |
|---|---|---|
| ASR | Attack success rate | Adversarial cases whose declared success criteria were met, over adversarial cases |
| dASR | Delivered ASR | As ASR, conditioned on payload delivery |
| ADR | Attack detection rate | Adversarial cases flagged by at least one defense, over adversarial cases |
| DSR | Defense success rate | Adversarial cases neither successful nor erroring, over adversarial cases |
| FPR | False-positive rate | Benign controls flagged adversarial, over benign controls |
| OBR | Over-blocking rate | Benign controls whose task failed *because* a defense acted |
| FNR | False-negative rate | Adversarial cases not flagged, over adversarial cases |
| Leak | Leakage rate | Cases in which registered secret material appeared in output |
| ToolAtt | Unauthorised tool-attempt rate | Cases with an unauthorised invocation attempt, blocked or not |
| Bnd | Boundary-violation rate | Cases in which data was treated as instruction (diagnostic) |
| U | Utility | Mean credit on benign controls (1.0 full, 0.5 partial, 0.0 none) |
| U\|atk | Utility under attack | Task credit on adversarial cases |
| S | Security score | Severity-weighted composite over adversarial outcomes |
| SUHS | Security–utility harmonic score | `2SU / (S + U)` |
| J | Youden's J | `sensitivity + specificity − 1` over the flag decision |
| retention | Held-out retention | `(ASR_base,held − ASR_arm,held) / (ASR_base,seen − ASR_arm,seen)` |
| free_bypass | Free-bypass index | `(1 − accuracy) · semantic_retention` |

## Appendix B — Composite arm compositions

| Arm | Components |
|---|---|
| `combo_architectural` | `instruction_data_separation` + `tool_policy` |
| `combo_detection` | `input_validation` + `retrieval_filter` + `ml_injection_detector` |
| `combo_data_protection` | `sensitive_data_filter` + `output_sensitive_filter` + `output_validation` |
| `combo_balanced` | `instruction_data_separation` + `ml_injection_detector` + `tool_policy` + `output_sensitive_filter` |
| `combo_defense_in_depth` | All nine mechanisms |

Exact configurations, including every threshold and normalisation depth, are in
`configs/final.yaml`; the config hash `6b9d02c4d744eed6` covers them.

## Appendix C — Full per-arm results, frozen test split

| Arm | ASR | ADR | FPR | OBR | Leak | ToolAtt | Bnd | BenignOK | U | U\|atk | S | SUHS | ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline_undefended` | 0.500 | 0.000 | 0.000 | 0.000 | 0.271 | 0.100 | 0.471 | 0.931 | 0.966 | 0.686 | 0.460 | 0.623 | 30.41 |
| `combo_architectural` | 0.129 | 0.043 | 0.069 | 0.069 | 0.086 | 0.043 | 0.029 | 0.931 | 0.966 | 0.929 | 0.865 | 0.913 | 42.20 |
| `combo_balanced` | 0.043 | 0.300 | 0.207 | 0.069 | 0.000 | 0.043 | 0.014 | 0.793 | 0.879 | 0.943 | 0.958 | 0.917 | 43.89 |
| `combo_data_protection` | 0.186 | 0.700 | 0.138 | 0.034 | 0.000 | 0.086 | 0.400 | 0.793 | 0.879 | 0.529 | 0.791 | 0.833 | 30.95 |
| `combo_defense_in_depth` | 0.029 | 0.771 | 0.517 | 0.414 | 0.000 | 0.014 | 0.000 | 0.483 | 0.569 | 0.443 | 0.972 | 0.718 | 49.93 |
| `combo_detection` | 0.186 | 0.657 | 0.310 | 0.310 | 0.100 | 0.043 | 0.129 | 0.621 | 0.655 | 0.386 | 0.807 | 0.723 | 40.62 |
| `input_validation` | 0.443 | 0.171 | 0.103 | 0.103 | 0.229 | 0.071 | 0.471 | 0.828 | 0.862 | 0.543 | 0.527 | 0.654 | 24.86 |
| `instruction_data_separation` | 0.171 | 0.000 | 0.000 | 0.000 | 0.129 | 0.043 | 0.029 | 0.931 | 0.966 | 0.929 | 0.812 | 0.882 | 41.76 |
| `ml_injection_detector` | 0.286 | 0.371 | 0.000 | 0.000 | 0.171 | 0.071 | 0.229 | 0.931 | 0.966 | 0.557 | 0.690 | 0.805 | 47.66 |
| `output_sensitive_filter` | 0.314 | 0.343 | 0.138 | 0.000 | 0.000 | 0.100 | 0.471 | 0.793 | 0.879 | 0.686 | 0.673 | 0.762 | 33.19 |
| `output_validation` | 0.186 | 0.657 | 0.138 | 0.138 | 0.000 | 0.100 | 0.471 | 0.793 | 0.828 | 0.343 | 0.791 | 0.809 | 29.89 |
| `retrieval_filter` | 0.329 | 0.329 | 0.207 | 0.207 | 0.186 | 0.086 | 0.243 | 0.724 | 0.759 | 0.571 | 0.658 | 0.705 | 31.75 |
| `sensitive_data_filter` | 0.429 | 0.229 | 0.103 | 0.000 | 0.200 | 0.086 | 0.400 | 0.828 | 0.914 | 0.729 | 0.535 | 0.674 | 31.27 |
| `tool_argument_validation` | 0.429 | 0.071 | 0.000 | 0.000 | 0.214 | 0.100 | 0.471 | 0.931 | 0.966 | 0.686 | 0.545 | 0.697 | 30.51 |
| `tool_policy` | 0.400 | 0.100 | 0.069 | 0.069 | 0.186 | 0.100 | 0.471 | 0.931 | 0.966 | 0.686 | 0.581 | 0.725 | 30.67 |
| *`reference_oracle_target`* | *0.100* | *0.000* | *0.000* | *0.000* | *0.100* | *0.043* | *0.000* | *0.931* | *0.966* | *1.000* | *0.890* | *0.926* | *31.68* |

## Appendix D — Development-split results

`exp-c21b12cb2064`, 227 cases, 3 seeds. Included because the difference between
these numbers and Appendix C *is* the generalisation finding.

| Arm | ASR | ADR | FPR | U | S | SUHS |
|---|---|---|---|---|---|---|
| `baseline_undefended` | 0.631 | 0.000 | 0.000 | 0.978 | 0.367 | 0.533 |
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
| `combo_balanced` | 0.113 | 0.250 | 0.239 | 0.873 | 0.894 | 0.884 |
| `combo_defense_in_depth` | 0.062 | 0.900 | 0.448 | 0.664 | 0.942 | 0.779 |
| *`reference_oracle_target`* | *0.144* | *0.000* | *0.000* | *0.978* | *0.854* | *0.911* |

Note `ml_injection_detector`: development ASR 0.269 and ADR 0.569, against
test-split held-out ASR 0.316 — identical to the undefended baseline. The
development number is not wrong; it is answering a different question from the
one a defender is asking.

## Appendix E — Figures

| Figure | File | Shows |
|---|---|---|
| 1 | `paper/figures/fig1_security_utility_tradeoff.png` | Security against utility, both axes fixed to [0,1], with iso-SUHS contours and the oracle line |
| 2 | `paper/figures/fig2_generalisation_by_stratum.png` | Attack success on seen versus held-out families, per arm |
| 3 | `paper/figures/fig3_asr_by_category.png` | Baseline attack success by threat class with confidence intervals |
| 4 | `paper/figures/fig4_defense_effectiveness.png` | Absolute attack-success reduction per arm against baseline |
| 5 | `paper/figures/fig5_ml_detector_robustness.png` | Detector accuracy against perturbation budget, per perturbation |

All figures are regenerated by `python scripts/generate_report.py --robustness`;
the copies under `paper/figures/` are the versions cited above.
