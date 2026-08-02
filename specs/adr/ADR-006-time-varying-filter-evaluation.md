# ADR-006: Per-sample reference plus a bounded-error 16-sample block fast path

- Status: accepted
- Date: 2026-08-02
- Owners: coordinator
- Affected model/schema/analyzer/profile versions: `cascade-klatt-v1`;
  `mvp-dynamic-safe-v1`

## Context

Specification §4.12 requires the cascade to "calculate coefficients at each output sample
for time-varying trajectories, unless an equivalent bounded-error block method is justified
by ADR and tests." In a Python renderer (ADR-001) a per-sample scalar loop over five
resonators is the dominant cost after the RNG, and the Definition-of-Done real-time factor
of ≤ 0.10 is at risk without a block-evaluated path. This is the ADR §4.12 asks for.

## Scientific basis

Coefficient staleness within a block is bounded by the parameter slope times the block
duration. The `mvp-dynamic-safe-v1` profile (specification §11.6) caps slopes at
100 Hz/s (F0-side, not a filter parameter), 500 Hz/s for formant frequency, 200 Hz/s for
bandwidth. Over a 16-sample block at 48 kHz (0.333 ms; 0.363 ms at 44.1 kHz) the worst-case
within-block parameter error is:

```text
formant frequency: 500 Hz/s × 16/48000 s ≈ 0.167 Hz
bandwidth:         200 Hz/s × 16/48000 s ≈ 0.067 Hz
```

— three to four orders of magnitude below the acoustic trajectory tolerances
(`max(30 Hz, 3%)` RMSE for F1–F3) and far below what any estimator resolves. Because the
resonator state (`y[n-1]`, `y[n-2]`) is carried across block boundaries and coefficients
change by only ~1e-5 in relative terms between blocks, boundary transients are
correspondingly tiny; the click test below verifies this empirically rather than assuming
it. For time-invariant parameters the block path evaluates the same coefficients at every
boundary, so the recursion is *identical* to the per-sample path, not merely close.

## Options considered

1. **Per-sample evaluation only** (the specification's default). Correct by construction;
   rejected as the sole path because it is the projected real-time-factor bottleneck in
   Python. It is retained permanently as the reference (see Decision).
2. **Larger blocks (64–256 samples) or 5 ms control frames** (Klatt's historical update
   rate [KLA80]). More speed, but worst-case staleness grows proportionally
   (5 ms → 2.5 Hz formant staleness) and audible zipper risk grows with it; §4.2 was
   written specifically to avoid mandatory frame quantization. Rejected.
3. **Per-sample coefficient interpolation between block-boundary evaluations.** Closer to
   the reference but reintroduces per-sample work, defeating the purpose. Rejected.
4. **16-sample block fast path with state continuity, plus a permanent per-sample
   reference — chosen.**

## Decision

- The repository keeps a **per-sample scalar reference implementation permanently**. It is
  never deleted, never bypassed in tests, and is the ground truth the fast path is measured
  against. It remains available as an explicit execution option.
- The production rendering path evaluates cascade coefficients at **block boundaries with a
  frozen block length of 16 samples** (0.333 ms at 48 kHz), holds them for the block, and
  **carries filter state across blocks** (no resets, per §4.2). Trajectory values are
  evaluated at the block's first sample time; a knot landing mid-block takes effect at the
  next boundary, a latency of at most 15 samples (0.31 ms).
- The block path is the default and defines the reference-platform golden hashes for
  `cascade-klatt-v1`; the block length 16 is therefore part of the model's normative
  definition. The per-sample path is a validation instrument and its output is not
  hash-normative.
- For time-invariant parameters the two paths execute the same recursion and must agree
  **bit-exactly**.

This is a performance-motivated deviation from §4.12's default, taken with a measured error
budget — not a free lunch. The budget is bought with the dynamic-safe slope caps; inputs
beyond those caps get no block-path accuracy claim from this ADR.

## Consequences

- Correctness inside `mvp-dynamic-safe-v1` is demonstrated, not assumed: the frozen error
  threshold below becomes part of the analytic suite and cannot be loosened without a new
  ADR (tolerance governance, specification §11.10).
- The 15-sample worst-case knot latency is absorbed by the analyzer-lag allowance (≤ 10 ms
  residual, §11.6) and is documented rather than compensated.
- Changing the block length, the boundary evaluation convention, or the default path
  changes rendered samples and requires a new `model_version`.
- Stress-domain inputs (slopes beyond §11.6) may show larger fast-path error; reports for
  such inputs must not cite this ADR as an accuracy guarantee.

## Required tests and evidence

All run via `uv run pytest` on the cascade test modules (PR 1, commits 1.2/1.5; PR 6,
commit 6.2):

- **Static bit-identity:** on every static fixture, block path output is bit-identical to
  the per-sample reference.
- **Dynamic error budget:** on every dynamic fixture, including fixtures constructed at the
  §11.6 maximum slopes (500 Hz/s formant, 200 Hz/s bandwidth, simultaneous multi-parameter
  ramps), the block path's error against the per-sample reference satisfies the frozen
  threshold: normalized relative RMS difference ≤ −80 dB over the fixture, and maximum
  absolute sample difference ≤ 1e-3 of the reference's peak amplitude.
- **Transient click test (specification §11.6):** after subtracting the per-sample
  reference, no isolated sample or 1 ms window exceeds the profile's robust local RMS by
  more than 30 dB at any knot or block boundary, absent an explicit gain discontinuity.
- **State continuity:** rendering a trajectory in one call versus split at arbitrary block
  and knot positions yields identical output; no resonator state reset at any boundary.
- **Stability:** zero NaN/Inf across the randomized valid-section suite with the block path
  enabled.

## Rollback or migration

Two directions, neither silent:

- **Fast path fails its budget:** the block path is disabled and the per-sample reference
  becomes the production path. Because goldens were recorded from the block path, this is a
  hash-visible change handled as either a documented correctness-defect fix (§5.3) or a new
  `model_version` — the coordinator must classify it, and ADR-007 forbids bulk-blessing the
  new hashes.
- **A faster equivalent is found** (e.g. vectorized per-sample coefficients): it may
  replace the block path only under a new ADR with the same evidence structure, and only
  bit-identically or under a new `model_version`.
