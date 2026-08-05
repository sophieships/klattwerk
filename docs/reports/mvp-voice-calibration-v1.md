# MVP voice calibration v1 — reduced reference-platform run

This is the first Gate 5 calibration run for `mvp-voice-safe-v1`. It is a reduced run,
not the planned 300-condition release corpus.

- Sweep: `mvp-voice-calibration-v1-reduced-reference-platform`
- Executed: 18 / 18 Cartesian conditions
- Axes: sample rate (44.1/48 kHz), F0 (75/120/210 Hz), open quotient (0.35/0.55/0.75)
- Tract pattern: V-A, 700/1100/2500/3500/4500 Hz
- Analyzer profile: one generic 50–500 Hz / five-formant profile for every condition
- Thread policy: single-thread pinned BLAS/FFT

## Observed error map

| Metric | Pass | Fail | Inconclusive | Median absolute error | P95 absolute error | Frozen role |
|---|---:|---:|---:|---:|---:|---|
| F0 | 18 | 0 | 0 | 0.00041 Hz | 0.00150 Hz | strict |
| F1 | 18 | 0 | 0 | 12.71 Hz | 58.19 Hz | strict |
| F2 | 16 | 0 | 2 | 20.37 Hz | 58.47 Hz | strict below documented high-F0 ambiguity |
| F3 | 18 | 0 | 0 | 15.78 Hz | 31.84 Hz | strict |
| F4 | 12 | 0 | 6 | 5.29 Hz | 8.04 Hz | diagnostic |
| F5 | 0 | 0 | 18 | — | — | diagnostic |
| residual tilt | 17 | 1 | 0 | 14.36 dB | 19.16 dB | conditional |

## Freeze and limitation

The frozen tolerances round outward from these distributions; they are not copied from
published literature. F4 and F5 are explicitly diagnostic in the first profile. The F2
inconclusives occur in the sparse-harmonic high-F0 region and remain visible rather than
being converted into numbers or hidden by a tolerance. Consequently, the reference
platform's strict all-formant safe-domain floor is not yet met at the 210–220 Hz edge.

This shortfall is a release blocker for the strongest five-formant acoustic claim, but not
for the renderer's analytic pole-placement claim. The full release corpus must preserve
these cases and either demonstrate an analyzer improvement or retain the limitation.
