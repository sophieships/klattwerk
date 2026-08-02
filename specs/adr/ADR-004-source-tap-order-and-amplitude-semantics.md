# ADR-004: Frozen source tap order and unitless-dB amplitude semantics

- Status: accepted
- Date: 2026-08-02
- Owners: coordinator
- Affected model/schema/analyzer/profile versions: `cascade-klatt-v1`, `klattwerk.voice/v1`

## Context

Specification §4.7 requires that "the exact tap order MUST be frozen in the model version."
The periodic source path applies several gains and filters whose order is audible in the
time-varying case and whose ambiguity would make golden hashes and stem-level validation
meaningless. Separately, §2.4 requires explicit modern units rather than historical Klatt
control tables. Both freezes belong in one record because they jointly define what an
amplitude parameter *means*.

## Scientific basis

For static parameters the linear stages commute and the order is unobservable. It stops
being unobservable exactly where validation lives:

- shimmer is a per-cycle multiplier latched at cycle start (§4.10); applying it before
  versus after a time-varying gain trajectory yields different waveforms;
- the tilt filter is stateful; placing the voicing gain before it means a gain trajectory
  modulates the filter's input, not its output;
- decimation last on the periodic path means every upstream stage operates at the
  oversampled rate, which is what makes the radiation normalization `g_r = 1/(2 sin(π·1000/fs_os))`
  exact at 1 kHz (§4.5).

On units: Klatt 1980 / KLSYN88 `AV`, `AH`, and `TL` values are implementation-specific dB
tables with undocumented reference points [KLA80; KK90]; §2.4 forbids exposing them as if
portable.

## Options considered

1. **Freeze the order below — chosen.** It matches the KLSYN88-derived chain in
   specification §4.1 and keeps every semantically loaded stage (shimmer latch, tilt state)
   at the point where its published definition applies.
2. **Voicing gain after tilt.** Numerically equivalent for constant gain; rejected because
   §4.7 explicitly places voicing gain before the source-tilt filter, and deviating from
   the specification's stated order for zero benefit invites transcription defects.
3. **Historical Klatt `AV`/`AH` amplitude tables.** Rejected per §2.4: ambiguous reference
   levels, false portability. A compatibility adapter remains possible as a separate
   artifact (see Consequences).

## Decision

The `cascade-klatt-v1` periodic source tap order, normative in `specs/model-v1.md` and
frozen here, is:

```text
normalized KLGLOTT88 pulse (unit peak, per §4.4)
  → per-cycle shimmer multiplier (latched at cycle start, mean exactly 1)
  → radiation filter g_r · (1 − z⁻¹), applied exactly once, unity at 1 kHz
  → voicing gain 10^(voicing_gain_db/20)
  → source-tilt one-pole low-pass (bypassed exactly when tilt_db_at_3khz = 0)
  → decimation to final rate
```

The aspiration path is: named-stream unit-variance noise at final rate
→ `10^(aspiration_gain_db/20)`. The two stems mix immediately before the base-rate
five-formant cascade; `output_gain_db` applies after the cascade.

Amplitude semantics: **all amplitude parameters (`voicing_gain_db`, `aspiration_gain_db`,
`output_gain_db`) are unitless digital gains in dB, `g = 10^(dB/20)`, applied to signals
whose reference levels are defined by construction** (unit-peak pulse; unit-variance
noise). No parameter is, or maps by table to, a historical Klatt `AV`/`AH`/`TL` value, and
no such equivalence may be documented as exact.

## Consequences

- Any later reordering of taps — however innocuous for static renders — changes waveforms
  in the time-varying case and therefore requires a new `model_version`. There is no
  "harmless" reorder inside `cascade-klatt-v1`.
- A historical-compatibility adapter (Klatt table values → this schema) is permitted
  post-MVP, but it is a **separate, separately versioned and separately tested artifact**
  (§2.4, §12.17). Its existence never redefines the meaning of the modern fields.
- Validation gets a fixed factor graph: diagnostic stems (`periodic_pretract`,
  `aspiration_pretract`, post-tract counterparts) have exact definitions, and the stem-sum
  superposition test is well-posed.
- Shimmer before voicing gain means shimmer multiplies the *normalized* pulse, so the
  mean-one multiplier constraint (§4.10) preserves the requested mean voicing gain exactly.

## Required tests and evidence

- Radiation normalization: magnitude at 1 kHz within 1e-12 of unity at every supported
  `fs_os` (specification §11.1), and a single-application audit — the pretract periodic
  stem's spectral slope must show one, not two, +6 dB/octave differentiations (§4.5
  double-radiation failure mode).
- Tilt: transfer attenuation at 3 kHz within 1e-6 dB of target; exact bypass at 0 dB.
- Gain conversion: relative amplitude error ≤ 1e-12 (§11.1); doubling `voicing_gain_db` by
  +6.0206 dB doubles the periodic stem within tolerance.
- Shimmer placement: mean shimmer multiplier within 1e-12 of 1, and periodic-stem RMS
  invariant (within analytic tolerance) under shimmer on/off at fixed voicing gain.
- Stem superposition: separately filtered stems sum to the combined render within
  floating-point tolerance (PR 3 merge gate; §4.13).
- Run via `uv run pytest` on the source-path test modules (PR 2, commit 2.7; PR 3, commit
  3.5).

## Rollback or migration

Reordering taps, changing a reference level, or admitting table-based amplitudes requires a
new `model_version` (and, for new fields, a schema revision). Old specifications continue
to render under `cascade-klatt-v1` semantics; a migration command may translate documents
forward explicitly, but loading never silently reinterprets an amplitude (§5.3).
