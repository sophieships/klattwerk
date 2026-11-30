# CONTRIBUTING

klattwerk's contribution is *measurable conformance*, not waveform generation. Almost
every rule below exists to protect one property: that a passing test result means what it
claims to mean. A renderer that sounds right and a validator that agrees with it are
worthless if the same person, the same code, or the same misreading produced both.

Read this before your first change. Read `docs/SPEC.md` and `specs/model-v1.md` before
touching synthesis code, and `PROVENANCE.md` before implementing any equation.

---

## 1. The verification commands

Canonical, from `AGENTS.md`. Use `uv`; never bare `python`, `pytest`, or `ruff`.

```bash
uv run pytest -q -n auto          # full suite, parallel — the canonical run
uv run pytest -q                  # serial, when a parallel run obscures a failure
make check                        # ruff check, ruff format --check, mypy; must be clean
```

`make check` is the static-check target CI runs; `make sync` installs the dependencies and
enables the `.githooks/pre-commit` hook, which runs it before each commit. `make format`
applies the formatter.

The suite and `make check` must be green before a branch is offered for merge. "Tests pass"
without the exact commands, the test counts, and the paths to generated evidence is not a
result — see §7.

Working commands for the lab: `make serve` (control room, <http://127.0.0.1:8641>) and
`make demo` (listening suite, writes gitignored `demos/`).

Commits are small and scoped: `feat(...)`, `fix(...)`, `test(...)`, `docs(...)`.

---

## 2. Clean-room discipline

This is the centrepiece. Everything else in this document is ordinary engineering hygiene;
this section is the part that makes the project's claim defensible.

### 2.1 The workflow: read, then write, then implement

Implementation does not begin at a source file. It begins at a reading packet.

1. **Read** the approved literature, public manuals, standards, and published equations.
   Approved locations, per source, are in `specs/reading-packet-v1.md`. That packet also
   states, per source, what you must **not** infer from it — read that column; it is the
   part that prevents silent overreach.
2. **Write a brief.** Extract the equations and constraints into a project-owned
   implementation brief with your own derivations. Anything you cannot derive or cite
   becomes an ambiguity item, not a guess. If you find yourself picking an interpretation
   because it seems reasonable, stop and raise it — spec §9 Gate 0 lists this as a stop
   condition for a reason.
3. **Record provenance.** Every algorithm, equation, test vector, and parameter convention
   is classified in `PROVENANCE.md` as `[CITED]` with a pinpoint, `[DERIVED]` as a
   project-owned derivation, or `[CONVENTION]` as a choice this project made. If your
   change introduces something that fits none of those, you are not ready to implement it.
4. **Implement** from the brief and the cited papers.
5. **Test against an independent formula.** A test that calls the production function to
   compute its own expectation verifies nothing but self-consistency. Analytic tests
   recompute from the published equation directly.

### 2.2 The prohibition

**Core implementers MUST NOT inspect the source code of Praat, KlattGrid, eSpeak NG, the
eSpeak NG Klatt lineage, KLSYN, KLSYN88, DECtalk, `chdh/klatt-syn`, the UCLA voice
synthesizer, or any other Klatt-family implementation, before the first model version and
its tests are frozen.**

Scope, precisely:

| | Permitted | Not permitted |
|---|---|---|
| Papers and standards | yes | — |
| Praat, KlattGrid, and eSpeak NG **manuals and documentation** | yes | — |
| Running a released prior-art binary through its documented interface | yes, oracle role only | — |
| Reading prior-art **implementation source** | — | **no**, until the freeze |
| Copying, transcribing, paraphrasing from source, or machine-translating prior-art code | — | **no**, ever, into this project |

The manual/source distinction is not a technicality. `Voice_2__Jitter.html` is the
normative source for our public local-jitter formula (`PROVENANCE.md` §7); `Sound.cpp` is
off limits. Read the definition, not the implementation of the definition.

After the first clean-room release, source comparison may be permitted for interoperability
or historical adapters, under a separate documented workstream with its own provenance
record. It is never permitted inside the core renderer or analyzer.

If you have previously read Klatt-family implementation source: say so before you take a
core subsystem. It is not disqualifying and it is not a moral matter. It changes who
should review your work and how independently a reviewer needs to verify the equations,
and a reviewer cannot make that call without knowing.

This is engineering discipline for controlling correlated defects and documenting
independent authorship. **It is not a legal opinion and the project does not present it as
one.**

### 2.3 Prior art in the repository

Prior implementations appear in exactly two roles: **positioning** (what exists, what we
add) and **future external oracles** (a pinned Praat/KlattGrid build run as a binary at
Gate 8, compared at the metric level). Praat is not a runtime dependency. Neither role
licenses reading source.

---

## 3. The analyzer blindness boundary

The analyzer's job is to be capable of disagreeing with the renderer. Every rule here
serves that.

**During estimation the analyzer receives:** the rendered WAV, the sample rate, and a
generic analysis profile. Nothing else.

**The analyzer MUST NOT:**

- import renderer code, renderer filter helpers, renderer event schedules, or
  renderer-generated stems — `klattwerk-analysis` never depends on `klattwerk`, and this
  is enforced by a failing-if-violated import-boundary test, not by convention;
- use renderer poles or cycle boundaries to initialize its estimates;
- select analysis settings by proximity to the target. It may optimize self-consistency
  and confidence; it may not choose the ceiling or order whose answer is closest to the
  requested formants. This is the most effective available way to manufacture a false pass
  and it is a Gate 4 stop condition;
- fabricate an estimate where it should return `inconclusive` (spec §2.7).

Shared code is limited to serialization schemas, report types, and unit labels. Comparison
against the target happens in the validator, **after** estimation has finished.

**Privileged data** — diagnostic stems, cycle-event JSON, parameter traces — is available
to white-box tests only. It is stored separately from blind-analysis inputs and labeled.
Blind-analysis CI fails if its input directory contains or references diagnostic data.

**Authorship.** Renderer and analyzer are not written by the same contributor in the same
gate, and analyzer contributors do not read `src/klattwerk/model/`. Both stacks are Python
(ADR-001), so language separation is unavailable; structural separation is what remains,
and it only works if it is actually observed.

**Leakage is P0.** Target leakage, evidence corruption, and anything that invalidates
scientific independence are integrity stops under spec §8.6: stop dependent work, notify
the coordinator and red team, preserve evidence, add a regression test, and repeat every
affected gate after the fix. No release branch may carry an open P0.

---

## 4. Branches, ownership, and merge rules

- **One owner per subsystem, one owner per branch.** Branches are `pr/NN-slug`, cut from
  `main`. Ownership is assigned by the coordinator and is non-overlapping by file. If you
  need something outside your ownership block, report it — do not reach for it.
- **Implementation agents do not run git.** The coordinator stages, splits into the planned
  commits, reviews, and merges `--no-ff`.
- **Shared schema changes land through a coordinator-owned branch first.** Downstream work
  must not require editing a schema to proceed.
- **Renderer and analyzer changes are not co-developed in one pull request.**
- **Nothing is pushed to `origin` without an explicit request.**
- **Contributions are accepted under this repository's MIT license.**

### 4.1 Golden files

**A golden file and the implementation change that alters it MUST NOT land in the same
commit** unless an independent reviewer — not the author — verifies the reason for every
changed artifact, one by one, and records that verification in the pull request.

The failure this prevents is mundane and fatal: regenerate goldens, tests go green, the
defect is now the reference. Per ADR-007, golden hashes and manifests are committed and
golden WAVs are regenerated from checked-in specifications, which makes the diff a list of
changed hashes. Every changed hash needs a stated cause.

### 4.2 Tolerance files

**Changing a tolerance, a validation profile, a metric definition, the safe domain, or the
interpretation of a public parameter requires two approvals: the coordinator, plus either
the red team or the scientific-specification owner.**

No specialist may independently weaken a tolerance or shrink the safe domain. Tolerances
come from Gate 5 sweep distributions, never from anecdote and never from error figures
published in the literature (`DECISIONS.md` D-027). A tolerance change also requires an
ADR and regenerated calibration maps.

### 4.3 Failing tests

**A failing test may be reclassified only by ADR. It may never be deleted, skipped,
`xfail`-ed, or loosened silently.**

The ADR states what the test asserted, why the assertion was wrong or has moved to a
boundary regime, what replaces its coverage, and what the failure would have caught if it
had been a real defect. A test removed without that record destroys the evidence that the
project's whole claim rests on.

Failures are not "fixed" by corrupting a lower layer. Do not move a resonator pole away
from its requested frequency to compensate for an LPC bias; the pole is right and the
estimator is biased, and the biased estimator is the thing the calibration maps exist to
document.

### 4.4 Severity

Every defect, scientific concern, and review finding carries a severity before a gate
review: **P0** integrity stop, **P1** release blocker, **P2** bounded defect, **P3** minor
(spec §8.6). When severity is disputed, use the higher one until the coordinator and red
team agree on a written rationale. A result that can falsely pass is never below P1;
target leakage or evidence corruption is P0.

---

## 5. Evidence

A merge requires evidence, not only code. For each merge-gate item, point at the test or
artifact that demonstrates it. Generated reports are attached to integration reviews and
regenerated from source in CI. Sweep sizes actually executed are recorded in each report
header — **a reduced sweep is never described as a full one.**

---

## 6. Task packet

Every delegated task states, in full (spec §8.3):

```text
Task ID:
Owner:
Gate:
Inputs and frozen interfaces:
Files/directories owned:
Files/directories read-only:
Scientific references:
Required implementation:
Required tests:
Required evidence artifacts:
Known risks:
Explicit non-goals:
Exit criteria:
Escalation conditions:
```

`Files/directories owned` is a hard boundary, not a suggestion — concurrent contributors
work in the same tree. `Explicit non-goals` and `Escalation conditions` are the fields
most often left blank and the two that most often prevent wasted work: they tell the owner
what to refuse and when to stop rather than improvise.

---

## 7. Return report

Every completed task returns, in full (spec §8.3):

```text
Commit or patch identity:
Changed files:
Tests executed and exact commands:
Result summary:
Generated evidence paths:
Assumptions made:
Deviations from spec:
Unresolved failures:
Potential correlated-bug risks:
Recommended next action:
```

**"Tests pass" is not a report.** Give the exact commands, the pass/fail counts, and the
paths to generated evidence.

Three fields carry most of the value and are the ones under pressure to leave empty:

- **Assumptions made** — every place you resolved an ambiguity yourself. If the answer was
  not in the spec, the brief, or `PROVENANCE.md`, it is an assumption, and it needs to be
  visible before it becomes load-bearing.
- **Deviations from spec** — every departure, with its reason. A deviation reported is a
  decision; a deviation discovered later is a defect.
- **Potential correlated-bug risks** — where your work could have made the same mistake as
  something it is checked against. You are better positioned to see this than any reviewer
  is. Say it even when it makes your result look weaker; especially then.

Unresolved failures are reported, never quietly dropped or reclassified.
