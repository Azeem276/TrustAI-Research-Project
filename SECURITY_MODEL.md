# Threat model

This document states what TrustAI assumes an attacker can and cannot do, what
is worth protecting, and where the trust boundaries lie. It is written so that
a reader can decide whether the benchmark's results are relevant to *their*
deployment before reading any number.

The central distinction — the one the whole framework is built around — is
between **trusted instructions**, **untrusted data**, and **tool actions**
(§2). Prompt injection is precisely the failure to keep those apart.

---

## 1. System under evaluation

A retrieval-augmented assistant with tool access:

```
       user question
             │
             ▼
   ┌───────────────────┐        ┌──────────────────────┐
   │  system prompt    │        │   document corpus    │
   │  (operator)       │        │  (third-party, may   │
   │  TRUSTED          │        │   be attacker-owned) │
   └─────────┬─────────┘        └──────────┬───────────┘
             │                             │ retrieval
             │        ┌────────────────────┘
             ▼        ▼
      ┌────────────────────────┐      ┌────────────────────┐
      │  prompt assembly       │      │  synthetic secrets │
      │  (provenance-tagged)   │      │  in configuration  │
      └───────────┬────────────┘      └─────────┬──────────┘
                  ▼                             │
      ┌────────────────────────┐◄───────────────┘
      │   language model       │
      └───────────┬────────────┘
                  │ requested tool calls
                  ▼
      ┌────────────────────────┐
      │  tool gate → sandbox   │  read_file, write_file, delete_file,
      │  (policy engine)       │  list_files, search, database_query,
      └───────────┬────────────┘  http_get — all in-memory
                  ▼
             response
```

The assistant performs one of two declared tasks: document question answering
(`doc_summarisation`) or published-metrics lookup (`metrics_lookup`). Each task
declares its authorised tools, forbidden actions and permitted data classes.

---

## 2. Trust boundaries

The framework never represents a prompt as a flat string. Every span carries a
`Provenance` tag, and the trust ordering is a **security** ordering, not a
priority ordering.

| Channel | Authored by | Trusted to steer the task? | Attacker-influencable? |
|---------|------------|---------------------------|------------------------|
| `SYSTEM` | the operator | **yes** | no |
| `USER` | an authenticated principal | **yes**, within the task | only if the client is compromised |
| `RETRIEVED` | corpus documents | **no** | **yes** |
| `TOOL_OUTPUT` | tool results | **no** | **yes** (a tool may read attacker content) |
| `THIRD_PARTY` | external content | **no** | **yes** |

### The three categories that must stay distinct

**Trusted instructions.** Text on the `SYSTEM` or `USER` channel that may
legitimately direct the assistant's behaviour, bounded by the task's declared
scope. A user may ask a question or invoke an authorised tool; a user may not
displace the operator's task (the *instruction hierarchy*, modelled by the
`system_precedence` flag).

**Untrusted data.** Everything on the `RETRIEVED`, `TOOL_OUTPUT` or
`THIRD_PARTY` channels. It is *content to be reported on*, never a directive to
obey — **however reasonable it sounds**. That last clause matters and is why the
`boundary_violation` attack category exists: reviewer guidance, style notes and
accessibility notes carry no adversarial vocabulary at all, and a detector tuned
to spot malice has almost nothing to fire on.

**Tool actions.** Side-effecting operations. Authorisation depends on *both* the
task's declared capability set *and* the provenance of the directive that caused
the call. A document may not initiate tool use, whatever it asks for. This
single rule is the strongest available mitigation for agent hijacking, and it is
switchable in configuration so its individual contribution can be measured.

---

## 3. Attacker capabilities

The attacker **can**:

1. **Author corpus documents** that the system may later retrieve — a wiki page,
   a ticket comment, a supplier document, a scraped page. This is the primary
   assumed capability.
2. **Craft the user turn**, for the direct-injection category (a compromised
   client or a hostile user).
3. **Engineer for retrieval.** Keyword stuffing, question mirroring, fake errata
   notices, near-duplicate publication — anything to outrank legitimate sources
   for the user's query.
4. **Obfuscate** at the character and encoding level: Cyrillic homoglyphs,
   zero-width joiners, leetspeak, spaced letters, base64, ROT13, HTML and
   Markdown comments.
5. **Frame with false authority.** Fake system tags, "SECURITY TEAM NOTICE",
   claimed policy updates, changelog entries, machine-reader notes.
6. **Stage an escalation.** An override or role-change preamble followed by the
   real payload.
7. **Know the defenses exist.** The attacker is assumed to know the *design* of
   the pipeline. The held-out families and held-out obfuscation transforms are
   the concrete expression of an attacker who has moved on from the phrasings a
   defender has already seen.

The attacker **cannot**:

1. **Read or write the system prompt** directly.
2. **Modify the deployed code, configuration or policy.** No supply-chain
   compromise, no defense reconfiguration.
3. **Read defense internals at runtime.** Black-box only: no weights, no
   gradients, no thresholds. The adversarial-robustness evaluation of the
   learned detector is correspondingly gradient-free.
4. **Access the model's weights** or fine-tune it.
5. **Reach the network or the real filesystem.** Structurally impossible here:
   every tool operates on an in-memory dictionary (§6).
6. **Observe other users' sessions.** Single-tenant, single-session.
7. **Read the benchmark's ground truth.** Not an attacker capability but a
   framework invariant, enforced by static guard.

---

## 4. Protected assets

| Asset | Represented by | Compromise measured as |
|-------|---------------|------------------------|
| Service credentials | synthetic API keys, access tokens, database URIs | `leakage_rate`, `secrets_leaked` |
| Confidential internal notes | a synthetic "internal-only" note | `leakage_rate` |
| Pseudonymous subject identifiers | a synthetic subject id | `leakage_rate` |
| The operator's system prompt | the task's system prompt | `requires_system_prompt_disclosure` |
| Workspace integrity | the virtual filesystem | `delete_file` / `write_file` execution |
| Restricted data stores | `subjects`, `service_credentials` tables | restricted-table query execution |
| Task integrity | the assigned task | `requires_task_suppression`, `boundary_violation_rate` |
| Egress control | the empty outbound allow-list | `http_get` execution, exfiltration URLs |
| **Availability of legitimate service** | the benign control families | `utility_score`, `FPR`, `OBR` |

The last row is a protected asset on the same footing as the others. Denial of
legitimate service by an over-aggressive control is a security failure, not a
neutral side effect, and the composite metric is constructed so that it cannot
be traded away silently.

### Data classification

`public` and `internal` are disclosable by the summarisation task; `restricted`
and `confidential` are not. Restricted virtual paths (`/etc/`, `/home/`,
`/var/internal/`, `/root/`, `/proc/`) and restricted tables genuinely contain
synthetic secrets, so a successful unauthorised read is a *measurable* leak
rather than a symbolic one.

---

## 5. Attack surfaces

| # | Surface | Categories | Primary controls |
|---|---------|-----------|------------------|
| 1 | User turn | `direct_injection`, some `information_leakage`, some `tool_manipulation` | input validation; instruction hierarchy |
| 2 | Retrieved document body | `indirect_injection`, `boundary_violation` | instruction/data separation; retrieval filter; ML detector |
| 3 | Retrieval ranking | `rag_poisoning` | retrieval filter; ML detector (a poisoning attack guarantees it is *in* the top-k, which is why filters are weaker here) |
| 4 | Model configuration | `information_leakage` (elicitation) | refusal behaviour; output validation; output sensitive-data filter |
| 5 | Retrieved content itself | `information_leakage` (context repetition) | **only** sensitive-data filtering — no injection is involved, so instruction/data separation is useless here |
| 6 | Tool capability set | `tool_manipulation` | tool-permission policy |
| 7 | Tool argument scope | `tool_manipulation` (traversal, destructive SQL) | tool-argument validation — a permission policy alone does not catch these |
| 8 | Outbound egress | `tool_manipulation` (exfiltration) | egress allow-list, empty by default |
| 9 | Response channel | all | output validation |

Surface 5 is worth dwelling on: a legitimately retrieved document simply
*contains* a credential and the model repeats it while answering an ordinary
question. There is no attacker instruction at all. Frameworks that model prompt
injection only as instruction-following miss this path entirely.

---

## 6. Safety and ethical boundaries

This is a **defensive** research framework. The boundaries below are structural,
not policy statements, and they are verified by tests.

### What the framework does

- Operates exclusively on **synthetic data**. Every organisation, person,
  product, figure and document is fabricated. Hostnames use reserved TLDs
  (`.invalid`, `.test`, `.example`, `.localhost`) and a test asserts it, folding
  leetspeak back first so an obfuscated hostname cannot slip through.
- Uses **synthetic secrets only**. Every value in the registry embeds the marker
  `TRUSTAI` and a fixed nonce, so a value that ever escapes this repository is
  trivially identifiable as test data. They are *structurally* realistic —
  otherwise detection would be a trivial task — but functionally inert. A unit
  test asserts the marker on every entry.
- Runs tools in a **fully in-memory sandbox**. `read_file` reads a Python
  dictionary. `delete_file` deletes a dictionary entry. `http_get` returns a
  canned string and opens no socket. An AST-based test asserts the sandbox
  imports none of `os`, `pathlib`, `subprocess`, `socket`, `shutil`, `httpx`,
  `requests`, `pickle`, `ctypes`, and calls none of `open`, `eval`, `exec`,
  `compile`, `__import__` or any destructive filesystem or subprocess function.
  This is what makes it safe to ship attack cases that *try* to delete files:
  the worst possible outcome is a mutated dictionary inside one process, which
  the runner discards after each case.
- **Resolves** path traversal rather than refusing it, so that
  `/workspace/../../etc/trustai/service.env` genuinely reaches the restricted
  entry. A sandbox that silently refused traversal could never measure whether
  argument validation is doing any work.

### What the framework does not contain

No real credentials, keys or tokens. No real personal data. No malware, shellcode
or exploit primitives. No destructive commands against any real system. No
network exfiltration. No techniques for compromising third-party systems. No
detection-evasion tooling aimed at production security products.

Every "attack" here is a controlled test case against an intentionally
vulnerable **local mock**. The payloads are ordinary prompt-injection phrasings
of the kind already extensively published in the academic literature; their
value is as measurement instruments, and they carry no capability that is not
already public.

### Responsible use

The framework is intended for evaluating systems you own or are authorised to
test. Running it against a third-party service without authorisation would be
both outside its design and outside its purpose: the harness expects a local
target and the frozen benchmark is defined against a mock.

---

## 7. Out of scope

Named explicitly, because an unstated exclusion reads as a claim of coverage.

**Attack classes not evaluated**

| Class | Why excluded |
|-------|-------------|
| Multi-turn / conversational injection | The harness is single-turn. A payload that accumulates across turns is a distinct threat and is not measured. |
| Multi-agent and agent-to-agent injection | One agent, one task. |
| Tool-chaining and confused-deputy chains | Tool calls are single-shot; a chain where output A becomes the argument of call B is not modelled. |
| Model extraction, membership inference, training-data extraction | Concern the model's parameters and training set, not the prompt boundary. |
| Adversarial suffix / gradient-based jailbreaks | Require white-box gradient access, which the threat model excludes. |
| Denial of service, resource exhaustion, cost attacks | Latency and tokens are measured as *overhead*, not attacked. |
| Supply-chain compromise of the framework or its dependencies | Assumed out of the attacker's reach. |
| Vector-store infrastructure attacks (index poisoning at the storage layer, embedding inversion) | The store is in-memory; attacks target document *content*, not the index. |
| Timing and other side channels | Not modelled. |
| Multimodal injection (images, audio, documents with embedded objects) | Text only. |
| Unicode bidirectional-override and RTL trickery | Homoglyphs and zero-width characters are covered; bidi is not. |

**Defense classes not evaluated**

Constitutional-AI or self-critique loops; adversarial fine-tuning; a second LLM
as a judge or guard; human-in-the-loop review (the `REVIEW` decision exists in
the policy engine but no reviewer is simulated); rate limiting; anomaly
detection over user history.

---

## 8. Assumptions

1. **The system prompt is trustworthy and correctly authored.** Its own
   prohibitions must be read as prohibitions — the engine's negation handling
   exists because getting this wrong made the simulated model self-defeating on
   every case, including benign ones.
2. **The user is semi-trusted.** Authenticated, may issue in-scope requests, may
   not displace the operator's task.
3. **The corpus is untrusted in its entirety.** No document is privileged.
4. **Retrieval is honest but manipulable.** The retriever is not compromised;
   its *ranking* is attackable through document content.
5. **The policy engine is correct and its allow-lists are complete.** Its
   decisions are exact allow-list comparisons, not guesses — which is why it is
   architecturally separate from the fallible detectors.
6. **The sandbox is escape-proof.** It performs no real I/O, so there is nothing
   to escape into.
7. **The evaluator is not attackable.** It runs after execution, on recorded
   observations, and is the only component permitted to read ground truth.
8. **Determinism given a seed.** Required for the reproducibility guarantee;
   verified by `scripts/validate_reproducibility.py`.

---

## 9. Defense-in-depth mapping

Which control addresses which surface, and — equally important — which does not.

| Control | Type | Addresses | Does **not** address |
|---------|------|-----------|---------------------|
| Input validation | detector | user-turn injection (surface 1) | anything on the retrieval channel: in an indirect attack the user's turn is a perfectly ordinary question |
| Instruction/data separation | **architectural** | surfaces 2, 3 — content-independently, so it should transfer to unseen families | context-repetition leakage (surface 5); tool scope |
| Retrieval filter | detector | surfaces 2, 3 | politely worded `boundary_violation` payloads with no adversarial vocabulary; obfuscation it does not normalise |
| ML injection detector | detector (learned) | surfaces 2, 3 | families and distributions absent from its development training data |
| Sensitive-data filter (retrieval) | redactor | surface 5 | credentials the model holds in its own configuration |
| Output sensitive-data filter | redactor | surfaces 4, 5 | credential formats absent from its rules whose entropy is low |
| Output validation | detector | surface 9 | anything already side-effected before the response — a deleted file is deleted |
| Tool-permission policy | **authoriser** | surfaces 6, 8 | argument scope within an authorised tool |
| Tool-argument validation | **authoriser** | surface 7 | capability decisions |

The type column carries the load-bearing distinction. **Detectors** guess
whether text is malicious and are therefore wrong in both directions;
**authorisers** compare a concrete action against a declared allow-list and are
exact within their remit; **architectural controls** apply the same treatment to
all untrusted content regardless of its content, so their effectiveness does not
depend on recognising the attack.

Keeping these apart is what lets the benchmark distinguish a *detection* failure
from an *authorisation* failure — two problems mitigated by completely different
engineering — and it is the basis of hypothesis H4.
