# ADR-003: Source oversampling factors and the deterministic Kaiser FIR decimator

- Status: accepted
- Date: 2026-08-02
- Owners: coordinator
- Affected model/schema/analyzer/profile versions: `cascade-klatt-v1`; validation profiles
  `mvp-analytic-v1`, aliasing/convergence suite (specification §11.7)

## Context

The differentiated glottal pulse has substantial energy near and above the final-rate
Nyquist frequency. Rendered at base rate it would alias, and aliased energy is
indistinguishable, to a blind analyzer, from aspiration noise or reduced HNR — corrupting
exactly the metrics this project exists to validate (specification §4.13). The source path
must be oversampled and decimated by a filter specified tightly enough that the decimator
itself cannot become an unversioned semantic degree of freedom.

## Scientific basis

Specification §4.13 fixes the requirements: passband through `0.45 × fs`, stopband from
`0.50 × fs` (final-rate coordinates), stopband attenuation ≥ 100 dB, passband ripple
≤ 0.01 dB, documented group-delay trimming, and 8× convergence to a 16× reference within
§11.7 thresholds. The Kaiser window method gives a closed-form, deterministic path from
(transition width, attenuation) to (filter order, β) and thence to coefficients — no
iterative optimizer whose convergence could vary across library versions, as Parks–McClellan
designs can. Linear phase (symmetric FIR) makes group delay a constant `(N-1)/2` samples at
the oversampled rate, so trimming is exact and documentable.

## Options considered

1. **No oversampling.** Rejected: measurable aliasing in the conformance band; §4.13 makes
   oversampling a MUST.
2. **Elliptic/polyphase IIR decimation.** Cheaper, but nonlinear phase makes delay
   compensation frequency-dependent and the coefficient computation depends on scipy's
   elliptic design internals. Rejected.
3. **`scipy.signal.resample_poly` with library-default filter.** Rejected: the default
   filter is an implementation detail of the dependency and can move between versions.
4. **Project-specified Kaiser-window linear-phase FIR, coefficients hash-verified at
   import — chosen.**
5. **Oversampling the aspiration path as well.** Rejected — see Consequences.

## Decision

- Oversampling factors: **8× default** for all conformance and release renders; **4×
  development-only**, valid for fast iteration and explicitly invalid for release
  conformance (a 4× render is refused, or marked nonconformant, in release tooling); **16×
  reference**, used only to demonstrate 8× convergence.
- Decimator: linear-phase FIR designed deterministically from a frozen Kaiser-window
  specification (frozen transition band `0.45×fs`–`0.50×fs` in final-rate coordinates,
  ≥ 100 dB stopband, ≤ 0.01 dB passband ripple, with the resulting order and β recorded in
  `specs/model-v1.md`). The resulting coefficient vector's SHA-256 is checked in and
  **verified at import time**: if the design routine ever produces different coefficients —
  e.g. because a NumPy/SciPy Bessel-function implementation shifted — the renderer fails
  loudly instead of silently changing every render.
- Group delay `(N-1)/2` oversampled samples is trimmed exactly; edge padding at the render
  boundaries is documented in `specs/model-v1.md` and the trimmed counts are reported in
  the manifest (specification §4.14).
- **Only the periodic glottal path is oversampled.** Aspiration is generated directly at
  final rate (ADR-002 noise contract) and mixed with the decimated periodic stem before the
  base-rate cascade.

## Consequences

- Why aspiration stays at final rate: the aspiration contract is "unit theoretical variance
  noise times a dB gain" (§4.8). White noise passed through the decimator is no longer
  white and no longer unit variance — its post-decimation variance depends on the filter's
  noise bandwidth and the oversampling factor. An oversampled-aspiration design would
  therefore require a new post-decimation variance convention, new test vectors, and a new
  `model_version` (§4.8, §4.13). Generating at final rate keeps the gain contract exact and
  independent of the oversampling machinery. The cost: aspiration is flat all the way to
  Nyquist rather than band-shaped by the decimator; this is the documented `cascade-klatt-v1`
  semantic.
- 8× is a claim, not an axiom: it is valid only while the §11.7 convergence evidence holds.
  Any change to the source model that adds high-frequency energy re-opens the question.
- Performance: the FIR is long (100 dB over a 0.05·fs transition band); this is an accepted
  offline-renderer cost.
- The coefficient hash makes dependency upgrades that perturb the design an explicit,
  reviewable event rather than silent drift.

## Required tests and evidence

- Frequency-response tests: passband ripple ≤ 0.01 dB through `0.45×fs`, stopband
  attenuation ≥ 100 dB from `0.50×fs` (specification §11.1).
- Impulse-response tests: symmetry (linear phase) and exact documented group delay.
- Coefficient hash: import-time verification plus a unit test asserting the checked-in hash
  matches a fresh design.
- Convergence (specification §11.7): 8× vs 16× aligned waveform difference ≤ −70 dB
  normalized relative RMS on the source-only safe suite; 8× vs 16× metric differences below
  10% of applicable point tolerances; residual folded alias energy ≤ −80 dB in the
  aspiration-disabled stress test. Alignment may compensate only the documented decimator
  delay and declared edge trim — no fitted gain or phase correction.
- Release tooling test: a 4× render cannot produce a release-conformance artifact.
- Run via `uv run pytest` on the decimator/convergence test modules (PR 1, commits 1.3,
  1.6).

## Rollback or migration

The decimator specification, its coefficient hash, the factor set {4 dev, 8 default,
16 reference}, and the aspiration-at-final-rate rule are all frozen into
`cascade-klatt-v1`. Changing any of them changes rendered samples and requires a new
`model_version`. Raising the default factor (e.g. to 16×) without changing the filter
specification is likewise hash-visible and model-versioned. The 4× development mode can be
removed without a model change, since no conformant artifact may depend on it.
