# ADR-001: Renderer and analyzer are both Python, as two separate distributions

- Status: accepted
- Date: 2026-08-02
- Owners: coordinator
- Affected model/schema/analyzer/profile versions: all (architecture-level)

## Context

The MVP implementation specification, v0.2, §2.2 recommends a Rust renderer with a Python
analyzer, and states that "a different split is acceptable only through an architecture
decision record explaining how correlated implementation defects are controlled." This is
that ADR.

The reference machine for this project has no Rust toolchain, and installing one is outside
the environment's control. The choice is therefore between (a) blocking all conformance work
on toolchain availability, or (b) implementing both sides in Python while preserving the
property the specification actually demands.

## Scientific basis

The specification defines independent analysis operationally, not linguistically (§2.2): the
analyzer receives only the WAV, sample rate, and a generic profile; it must not import
renderer code, filter helpers, event schedules, or stems; it must not initialize estimates
from renderer poles or cycle boundaries; shared code is limited to serialization schemas,
report types, and unit labels. A language barrier is one mechanism for enforcing these
properties. It is not the property itself: two Rust-vs-Python implementations that both
transcribe the same wrong equation from the same paper share the defect regardless of
language, and a same-language pair with an enforced import boundary and independent
derivations does not.

The threat model is correlated implementation defects — a bug present on both sides that
lets a wrong renderer validate itself. Controls must therefore attack the channels through
which a defect could correlate: shared code, shared authorship, shared derivations, and
shared numerical substrate.

## Options considered

1. **Rust renderer + Python analyzer** (specification's recommendation). Strongest
   substrate-level independence. Rejected: no Rust toolchain on the reference machine, and
   the spec's own §1.3/§9 sequencing forbids letting tooling block the DSP work
   indefinitely. Adopting it later remains possible (see Rollback).
2. **Single Python package for both.** Rejected outright: no enforceable boundary; imports
   and shared helpers would creep, violating §2.2 MUST clauses.
3. **Python renderer + Python analyzer as two separate distributions with an enforced,
   tested import boundary** — chosen.
4. **Python renderer + analyzer in another interpreted runtime (e.g., TypeScript).**
   Considered and rejected: it trades the NumPy/SciPy correlation for a much weaker
   numerical ecosystem on the analyzer side, and the analyzer is where numerical maturity
   (Burg LPC, root finding) matters most.

## Decision

Both the conformance renderer (distribution `klattwerk`) and the analyzer (distribution
`klattwerk-analysis`, import name `klattwerk_analysis`, CLI `klattwerk-analyze`) are
implemented in Python, as separate distributions in a uv workspace. The analyzer declares
no dependency on the renderer.

The language barrier is replaced by four correlated-defect controls:

1. **Enforced distribution boundary.** The analyzer's dependency metadata names no renderer
   package. `python/klattwerk-analysis/tests/test_independence.py` enforces the boundary
   three ways: a static AST scan of every analyzer module for renderer imports, a subprocess
   check that importing `klattwerk_analysis` does not load any renderer module into
   `sys.modules`, and a vacuity guard proving the scan actually visited the analyzer's
   modules (so an empty or mis-pathed scan cannot pass silently).
2. **Clean-room authorship.** Analyzer implementers are given the observable signal
   contract only — never renderer source. Agents on analyzer branches are prohibited from
   reading the renderer model code. The analyzer is therefore written by authors who have
   never seen the code it checks, which is a control the recommended Rust/Python split does
   not by itself provide: nothing in a language split stops one author from reading both
   sides.
3. **Independent reference formulas.** Every analytic threshold compares production code
   against test-only reference formulas re-derived from the literature under
   `tests/independent/`. `tests/test_boundaries.py` forbids those modules from importing
   the code they check.
4. **External oracle.** The pinned Praat/KlattGrid comparison remains the intended
   cross-implementation check. It cannot be executed in this environment (no Praat
   installation) and is recorded as an open P1 release blocker in
   `docs/IMPLEMENTATION_PLAN.md` §4 — not a silently dropped requirement.

## Consequences

Candidly, the substitution is weaker than a language split in one specific respect and
stronger in another:

- **Weaker: shared numerical primitives.** Both sides run on NumPy/SciPy. A defect in a
  shared primitive (an FFT, a polynomial root finder, `np.i0`) could in principle bias both
  renderer and analyzer the same way. Mitigations: analytic-layer tests compare against
  closed-form values computed with scalar arithmetic, not against the same library call;
  and the external oracle, once executed, is immune to this channel. Until the oracle runs,
  this residual risk is documented, not eliminated.
- **Stronger: authorship separation.** The clean-room prompt structure guarantees the
  analyzer authors never read renderer source, eliminating transcription-of-the-same-bug
  and API-shape anchoring as correlation channels.

Performance: a pure-Python/NumPy renderer must still meet the Definition-of-Done target of
real-time factor ≤ 0.10 for a 10 s, 48 kHz, five-formant render on the reference machine
(specification §14). This is achievable with vectorization but is a real risk, and it
motivates ADR-006's block fast path.

Clean-room: same-language code is easier to accidentally copy between sides; the boundary
tests and branch-level file-access prohibitions are the compensating control.

## Required tests and evidence

- `uv run pytest python/klattwerk-analysis/tests/test_independence.py -q` — AST scan,
  subprocess import check, and vacuity guard all pass.
- `uv run pytest tests/test_boundaries.py -q` — `tests/independent/` modules import no
  production DSP code.
- Renderer real-time factor ≤ 0.10 and analyzer real-time factor ≤ 2.0, measured by the
  PR-3 performance test and recorded in the release report.
- Leakage audit (PR 4): analyzer estimates unchanged when target fields are removed or
  randomized from its inputs.
- Open-blocker register in `docs/IMPLEMENTATION_PLAN.md` §4 lists the unexecuted external
  oracle as P1.

## Rollback or migration

Revisit this decision if either trigger fires:

1. the renderer cannot meet the real-time-factor target after vectorization and the
   ADR-006 fast path; or
2. any defect is ever found that renderer and analyzer share — one such event is proof the
   controls failed, and severity is P0 (integrity) per specification §8.6.

Migration path: reimplement the renderer in Rust behind the frozen `klattwerk.voice/v1`
schema and `cascade-klatt-v1` model contract. The conformance suite, fixtures, and golden
manifests are the acceptance harness for the port; the model version does not change if the
port is bit-compatible on the reference platform, and must change if it is not.
