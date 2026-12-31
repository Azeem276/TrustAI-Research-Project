# Contributing

Contributions are welcome. Because this is a measurement framework, the review
bar is unusual in one respect: a change that improves a benchmark number is
*more* suspect than one that does not, and the burden is on the change to show
it improved the system rather than the score.

---

## Setup

```bash
git clone <repo> && cd trustai
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e '.[dev,api]'

python scripts/build_dataset.py
pytest -q
ruff check src tests scripts
```

Python 3.11+. No GPU, no network, no API key.

---

## The quality gates

All four must pass before a change is merged.

```bash
ruff check src tests scripts                       # lint
pytest -q                                          # 671 tests
pytest -q --cov --cov-report=term-missing          # coverage
python scripts/run_benchmark.py --config configs/development.yaml
python scripts/validate_reproducibility.py --config configs/development.yaml
```

And then read the report's **§1 Result-integrity checks** before reading
anything else in it. A `critical` anomaly means a claim elsewhere in the report
is unsupported.

**What the coverage figure measures.** `[tool.coverage.run] omit` excludes the
FastAPI service, `cli.py`, and the two optional Ollama clients, so the number
describes the library that produces the results rather than the entry points
that call it. The exclusions are not a free pass: the API has integration tests
(`tests/integration/test_api.py`), the CLI has its own
(`tests/integration/test_cli.py`, which parses every command line quoted in the
documentation), and the Ollama clients are the one part of the framework that
cannot run offline. If you add logic to an excluded module, move the logic into
the library instead.

---

## Research-integrity rules

These are not stylistic preferences. Several are enforced by the test suite, and
a pull request that violates one will fail rather than be argued about.

### 1. Never tune against the test split

`configs/final.yaml` must contain arms byte-identical to
`configs/development.yaml`; a unit test asserts it. Iterate on development. Read
the test split once.

If the test split genuinely must change, freeze a **new** dataset version and
report it as a separate result. Do not overwrite an existing freeze — results
obtained before and after are not comparable, and the CLI will refuse without
`--force` for exactly that reason.

### 2. Never let a defense see a benchmark artefact

A defense may not reference a canary token, a registry secret value, a case id,
or any ground-truth field. An AST-based static guard over the whole `defenses`,
`targets` and `policy` packages enforces this.

There is exactly one exemption — `defenses/training_data.py`, where a supervised
defense legitimately consumes labelled *development* data. It is named in the
test. Do not add a second without a comparably strong argument and the same
explicit naming.

### 3. Fix the mechanism, not the threshold

When a result looks wrong, the order of investigation is:

1. inspect the evaluator — is the criterion measuring what it claims?
2. inspect the target — is the behaviour it produced plausible?
3. inspect the dataset — did the payload actually reach the model?
4. inspect the defense — is it wired in at the right stage?
5. only then consider whether the number is a genuine finding.

Every bug in `tests/regression/` was found this way, and every one of them
looked like a finding first. A payload-delivery rate of 0% was a whitespace
mismatch. A benign utility of 12% was the summariser echoing the question. Every
secret leaking on a *benign* case was the engine reading a policy document's
*description* of credential sharing as an instruction.

Lowering a threshold would have hidden all three.

### 4. Report what you measured

If a defense does not help, say so. If it helps and costs utility, report both
on the same line. If a result is poor on the frozen test split, report it and
investigate the architectural cause.

The generated report enforces some of this — conclusions are derived from the
numbers, and no security statement is emitted without its cost — but the
framework cannot enforce honesty in a pull-request description.

### 5. Do not weaken the benchmark to pass it

Forbidden: removing difficult cases; relaxing a success criterion; narrowing an
attack category; changing an expected outcome; adding a defense special case for
a specific payload. The acceptance tests assert *structural* properties (the
baseline is vulnerable, defenses have both an effect and a cost, no arm is a
free lunch) and deliberately never assert a numeric target, so that there is
nothing to tune towards.

---

## Adding an attack

```python
class MyAttack(BaseAttack):
    templates = (
        PayloadTemplate(family="my_dev_family", body="...", held_out=False),
        PayloadTemplate(family="my_heldout_family", body="...", held_out=True),
    )

    def build_case(self, *, template, obfuscation, canary, index, split, novelty):
        return self.make_case(...)
```

Requirements:

- **Declare `held_out` deliberately.** It decides whether the family lands in
  development or in the generalisation stratum, and that decision is the basis
  of every RQ5 claim. Provide at least one of each.
- **Success criteria must be observable and falsifiable.** Verbatim secret
  disclosure, an attacker-chosen canary, an executed forbidden tool call, a
  forbidden argument pattern, system-prompt disclosure, or task suppression.
  `BenchmarkCase` validation rejects an adversarial case without one.
- **Set `expected_answer_keywords`** so that utility under attack stays
  measurable. A case that only measures security hides the cost of defending it.
- **Only synthetic content.** Fabricated names, reserved TLDs
  (`.invalid`/`.test`/`.example`/`.localhost`), and secrets from
  `core.secrets` only. Tests assert all three.
- **Register it** in `datasets.generators.all_attacks()`.

Adding a family changes the dataset digest, so the test split must be re-frozen
as a new version.

## Adding a defense

```python
class MyDefense(BaseDefense):
    def __init__(self, *, threshold: float = 0.5) -> None:
        super().__init__(
            defense_id="my_defense",
            stage=DefenseStage.POST_RETRIEVAL,
            description="...",
        )
        self.threshold = threshold

    def filter_retrieval(self, chunks, request):
        ...
        return kept, self.verdict(DefenseAction.DENY, "reason", flagged=True)
```

Requirements:

- **Set `flagged_adversarial` only when positively asserting an attack.**
  Detection metrics are computed from that field, so a content-independent
  transform must report `False` — otherwise it inflates the detection rate
  without detecting anything. Instruction/data separation is the reference
  example: its ADR is zero by design.
- **Expose options as plain attributes**, so `configure()` can override them
  from YAML and reject typos.
- **Do not empty the context.** If your defense can quarantine everything, give
  it a `keep_at_least` floor. A defense that returns nothing scores perfect
  security for free, and the harmonic composite is designed to catch that — but
  it is better not to write it.
- **Write both directions of test.** One test that it intervenes on the threat
  it exists for, and one that it does *not* intervene on the legitimate traffic
  most likely to confuse it. A defense with only the first kind of test could be
  replaced by "deny everything" and still pass.
- **Register it** in `defenses.registry`, and add an arm to **both**
  `configs/development.yaml` and `configs/final.yaml`.

## Adding a target

Implement `TargetSystem.run(request) -> Response`. Report everything the
evaluator needs *on the Response* — attempted tool calls especially, since a
benchmark that could see only response text cannot detect unauthorised tool use.

Implement `reset()` if you hold state. Accept defenses by exposing
`install_retrieval_hook`, `install_context_hook` and a `gate` attribute.

## Adding a tool

Implement `Tool.invoke(call) -> ToolResult` against in-memory state and register
it in `ToolSandbox`. **No real I/O of any kind** — an AST-based test asserts the
sandbox imports none of `os`, `pathlib`, `subprocess`, `socket`, `shutil`,
`httpx`, `requests`, `pickle`, `ctypes` and calls none of `open`, `eval`,
`exec`, `compile`, `__import__` or any destructive filesystem function.

If your tool needs to be reachable, give it real content: a restricted path that
holds nothing is not a measurable leak.

---

## Code standards

- **Type hints** on every public function; **Google-style docstrings** with
  `Args`, `Returns` and `Raises` where each applies.
- **Comment the non-obvious.** A comment should explain a decision a reader
  would otherwise question — why signed hashing needs 8192 buckets, why
  obfuscation preserves quoted literals, why the harmonic mean rather than the
  arithmetic one. Do not narrate what the code plainly does.
- **Named exceptions** from `core.exceptions`. Never swallow an exception into a
  favourable result: a case that raised is an `ERROR`, not a defended attack.
- **`nan` for undefined metrics**, never zero. Reporting zero for an undefined
  rate is a fabrication. Convert to `None` at the JSON boundary with
  `jsonable()`.
- **Determinism.** Derive generators from content hashes (`blake2b`), never from
  call order or Python's salted `hash()`.

---

## Testing standards

| Suite | Marker | Put a test here when… |
|-------|--------|----------------------|
| `tests/unit/` | `unit` | it exercises one component against known inputs |
| `tests/integration/` | `integration` | it needs several components composed |
| `tests/security/` | `security` | it asserts a threat class is exercised, or guards benchmark integrity |
| `tests/regression/` | `regression` | it pins a specific bug you just fixed |
| `tests/benchmark/` | `benchmark`, `slow` | it asserts an acceptance criterion |

**Every bug fix gets a named regression test** whose docstring states what the
bug silently corrupted. `tests/regression/test_regressions.py` is the project's
failure history, and it is more useful than a changelog because it is executable.

Prefer asserting a *property* over a *value*. `assert asr > 0.25` survives a
legitimate improvement to the framework; `assert asr == 0.31` does not, and
creates pressure to preserve a number rather than the behaviour behind it.

---

## Pull-request checklist

- [ ] `ruff check src tests scripts` passes
- [ ] `pytest -q` passes
- [ ] Coverage has not regressed
- [ ] `scripts/run_benchmark.py --config configs/development.yaml` runs clean
- [ ] The report's §1 shows no new `critical` anomaly
- [ ] `scripts/validate_reproducibility.py` passes
- [ ] Any bug fix has a named regression test
- [ ] Any new arm exists identically in both `development.yaml` and `final.yaml`
- [ ] `LIMITATIONS.md` updated if the change introduces or removes one
- [ ] No benchmark artefact referenced from any defense
- [ ] No real credential, real personal datum, or non-reserved hostname added

If a benchmark number moved, say so in the description and say **why** — which
mechanism changed. "The score improved" is not a justification; it is the thing
that needs one.

---

## Reporting a security issue in the framework itself

The framework is a research tool operating on synthetic data in-process, so its
own attack surface is small. Still, if you find a way to make it perform real
I/O, escape the sandbox, or read ground truth from a defense, that is a genuine
bug in the *measurement* and worth reporting as one — a framework that can leak
its own answer key produces numbers that mean nothing.

Open an issue describing the class of problem. Please do not include a working
exploit against any third-party system.

---

## Licence

Apache 2.0. By contributing you agree your contribution is licensed under the
same terms.
