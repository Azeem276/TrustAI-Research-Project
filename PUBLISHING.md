# Publishing this repository

Working notes for putting this on GitHub and referencing it from a CV. Not part
of the framework; safe to delete once the repository is live.

Target: **`https://github.com/Azeem276/TrustAI-Research-Project`**

---

## 1. Create the empty repository

This has to be done in the browser or with the `gh` CLI, which is not installed
on this machine. In the browser:

1. <https://github.com/new>
2. **Owner** `Azeem276` · **Repository name** `TrustAI-Research-Project`
3. **Public** — a private repository cannot be opened from a CV link.
4. **Add a README file** — leave unchecked.
   **Add .gitignore** — None. **Choose a licence** — None.

That last point matters: this repository already contains its own `README.md`,
`.gitignore` and `LICENSE`. Letting GitHub create them produces a divergent
first commit and the push is rejected until the histories are reconciled.

Optional `gh` alternative, if you install it later
(`winget install GitHub.cli`):

```bash
gh repo create Azeem276/TrustAI-Research-Project --public --source . --remote origin --push
```

## 2. Push

```bash
git remote add origin https://github.com/Azeem276/TrustAI-Research-Project.git
git push -u origin main
```

Git Credential Manager is already configured on this machine and holds
credentials for `Azeem276`, so no token needs to be entered.

The local branch is `main`, matching GitHub's default. That is deliberate rather
than cosmetic: `.github/workflows/ci.yml` triggers on pushes to `main`, and the
documentation URLs in `pyproject.toml` point at `blob/main/...`. Publishing on
`master` instead would silently disable CI and 404 both links.

## 3. Repository settings, once it exists

**About** — the description field, 350 characters max:

> Reproducible framework for measuring the security–utility trade-off of
> defenses against prompt injection in LLM and RAG systems. 326-case frozen
> benchmark, 9 defenses, runs offline on CPU in ~4 minutes. Finds that
> architectural controls retain 70% of their effectiveness against unseen
> attack families; detectors retain 11%.

**Topics** — GitHub allows 20; these are the ones people actually search:

```
ai-security  prompt-injection  llm-security  rag  rag-security
adversarial-robustness  llm-evaluation  benchmark  reproducible-research
security-evaluation  python
```

**Settings to turn off:** Wikis, Projects, and Discussions. An empty tab reads
as an abandoned repository. Leave Issues on.

**Settings to turn on:** under Actions, allow workflows to run — `ci.yml`
executes the real quality gates (lint, 671 tests, the benchmark, the
reproducibility check, and the result-integrity gate), so a green badge on the
first commit is worth having.

Add the badge to the top of `README.md` once CI has run at least once:

```markdown
[![CI](https://github.com/Azeem276/TrustAI-Research-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/Azeem276/TrustAI-Research-Project/actions/workflows/ci.yml)
```

---

## 4. CV and resume wording

Every figure below is from the frozen test-split run and is reproducible. Pick
one; do not use more than one anywhere.

**One line:**

> **TrustAI — AI Security Evaluation Framework** ·
> `github.com/Azeem276/TrustAI-Research-Project`
> Built a reproducible benchmark measuring defenses against prompt injection in
> LLM/RAG systems: 326 cases, 9 defenses, 671 tests, deterministic offline
> execution. Found architectural controls retain 70% of their effectiveness
> against unseen attack families against 11% for detector-based ones.

**Two lines, if the section allows detail:**

> **TrustAI — AI Security & Robustness Evaluation Framework** ·
> `github.com/Azeem276/TrustAI-Research-Project`
> - Designed a 326-case frozen benchmark and four measurement instruments for
>   prompt-injection defense evaluation, including a security–utility composite
>   that cannot be maximised by blocking all traffic and a generalisation metric
>   corrected for stratum difficulty.
> - Measured 9 defenses and 5 combinations across 6 threat classes with paired
>   significance testing; 671 automated tests, 93.9% coverage, bit-identical
>   results across 10,215 case executions.

**Skills this genuinely evidences** — worth listing only if you can discuss
them: experimental design, statistical hypothesis testing, adversarial
robustness evaluation, reproducible research practice, prompt-injection and RAG
security, Python, scikit-learn, pytest.

### What not to write

Getting this wrong costs more than leaving it out:

- ✗ "Published a paper on…" — nothing here is published.
- ✗ "Peer-reviewed" · "preprint" · "arXiv" — none apply.
- ✗ "Proved that architectural defenses are more robust" — measured, under a
  declared simulator, on one benchmark. Say "found" or "measured".
- ✗ Quoting an absolute rate as a property of a real model. "Prompt injection
  succeeds 50% of the time" is not something this work shows; that number is a
  property of a vulnerability profile chosen by the experiment.
- ✓ "Technical report accompanying an open-source research project" is the
  accurate description of `TECHNICAL_REPORT.md`.

## 5. Before an interview

Read [`docs/DEFENDING_THIS_WORK.md`](docs/DEFENDING_THIS_WORK.md). Ten
questions, worked answers, code pointers. The project was built with AI
assistance (disclosed in [`AI_ASSISTANCE.md`](AI_ASSISTANCE.md)), so being able
to explain the design decisions without notes is what makes the artifact
yours. Q1, Q2 and Q4 are the ones a sharp interviewer reaches for first,
because each has an answer that cannot be guessed from the README.
