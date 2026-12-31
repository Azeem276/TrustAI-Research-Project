# AI assistance disclosure

This repository was built with substantial assistance from an AI coding
assistant (Anthropic's Claude, used through Claude Code). This file states what
that means, in enough detail to be useful rather than merely compliant.

Publishing this disclosure is a deliberate choice. A reviewer who discovers
undisclosed AI assistance discounts everything; a reviewer who is told up front
can evaluate the artifact on its merits.

---

## Author's declaration

> The author independently conceived the core idea, designed the research, and
> directed all aspects of the work. Claude (Anthropic) was used as an assisting
> tool for code implementation, benchmark development, experimental validation,
> data analysis, and manuscript drafting and refinement. All research decisions,
> intellectual contributions, and interpretations are the author's own. The
> author carefully reviewed and verified all AI-assisted outputs and takes full
> responsibility for the accuracy, integrity, and final content of the published
> article.

## What was AI-generated

- The Python implementation: framework, benchmark generators, attack and defense
  modules, evaluation and statistics code, tests, and scripts.
- The repository documentation, including `README.md`, `METHODOLOGY.md`,
  `ARCHITECTURE.md`, `EXPERIMENTS.md`, `SECURITY_MODEL.md`, `LIMITATIONS.md`,
  `CONTRIBUTING.md`, and `TECHNICAL_REPORT.md`.

## What was human-directed

- The research question, the scope, the threat model, and the priority ordering
  (scientific validity before features).
- The experimental design: the grouped family split, the freezing protocol, and
  the definitions of the composite metrics.
- The research-integrity constraints the work had to satisfy: no tuning against
  the test set, no weakening of attack definitions to improve scores, no
  hard-coded expected outputs, no conclusions unsupported by results.
- The ethical boundaries: synthetic data only, local targets only, no real
  credentials, no real personal data, no exploitation of external systems.
- Review and acceptance of the work.

## What was neither

The **results**. Every number in this repository was produced by executing the
pipeline. No result was written by hand, estimated, or adjusted. This is
checkable rather than merely assertable:

```bash
python scripts/build_dataset.py                                           # digest 50bf89bc406a37a0…
python scripts/run_benchmark.py --config configs/final.yaml --robustness
python scripts/generate_report.py --robustness
python scripts/validate_reproducibility.py --config configs/final.yaml
```

The test split is frozen under a committed SHA-256 manifest, the dataset digest
reproduces in a separate interpreter process, and two full runs of the
experiment produce byte-identical outcome fields across 10,215 case executions.
A reader who distrusts the authorship can verify the science directly, which is
the point.

Two defects that invalidated earlier results are documented in
`TECHNICAL_REPORT.md` §13 rather than quietly corrected — including one that the
project's own integrity checks failed to catch.

---

## If you are evaluating this for an academic application

**Do not treat this as a peer-reviewed publication.** A preprint of an earlier
version is on [Zenodo](https://doi.org/10.5281/zenodo.23163268), and manuscripts
based on this work have been submitted to journals, but none has been accepted
for publication. The correct description is "technical report accompanying an open-source research project".

**Do treat the reproducibility as real.** That is the part of this work that
does not depend on who typed it.

**Ask the author to explain it.** The author's understanding of the design is
the thing worth assessing, and it is assessable directly. Questions that
distinguish understanding from possession:

1. Why is the security–utility score a *harmonic* mean rather than an arithmetic
   one? What specific failure does that prevent? *(§7.3)*
2. The undefended baseline scores 0.719 on seen attack families and 0.316 on
   held-out families. Why does that make the raw generalisation gap unusable,
   and what does the retention ratio do about it? *(§7.4)*
3. One perturbation cuts detector accuracy from 0.829 to 0.157. Why is that
   *not* reported as the detector's worst weakness? *(§7.5, §9.5)*
4. `instruction_data_separation` has an attack detection rate of exactly 0.000
   and is the most effective single defense in the study. How are both true at
   once? *(§9.2)*
5. Why is the system under test a simulator instead of a real language model,
   and what claim does that choice forfeit? *(§4.1, §4.5)*
6. What is the reference oracle for, given that it is not a defense? *(§7.3)*
7. Why does the framework distinguish an unauthorised tool *attempt* from an
   unauthorised tool *execution*? *(§7.1)*
8. Payload delivery is 1.000 everywhere. Why is that reported at all, and what
   would a low value have meant? *(§7.2)*

`docs/DEFENDING_THIS_WORK.md` contains these questions with worked answers and
the code that implements each mechanism, so that the author can study the design
rather than memorise the prose.

---

## For anyone reusing this code

The Apache 2.0 licence applies as normal. The AI assistance is disclosed here
for academic honesty, not as a limitation on reuse.
