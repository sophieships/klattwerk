# MVP voice calibration v1 — full 300-condition release run

This is the Gate 8 release-scale execution of `mvp-voice-calibration-v1-release-300` on
the pinned macOS reference environment. The complete per-case WAVs, manifests, blind
analysis, validation JSON, and summaries are retained in GitHub Actions
[run 30986320669](https://github.com/sophieships/klattwerk/actions/runs/30986320669).

- Executed: **300 / 300** Cartesian conditions
- Axes: sample rate (44.1/48 kHz), F0 (75/100/120/160/210 Hz), open quotient
  (0.35/0.45/0.55/0.65/0.75), source tilt (0/6/12 dB), aspiration gain (−90/−60 dB)
- Analyzer profile: one generic `mvp-voice-safe-v1` profile for every condition
- Full fuzz in the same run: 10,000 valid accepted, 10,000 invalid rejected, 300/300
  valid cases rendered, zero harness failures
- Case-level conformance: 186 pass, 114 retain at least one strict fail/inconclusive

## Observed error map

| Metric | Pass | Fail | Inconclusive | Median absolute error | P95 absolute error | Frozen role |
|---|---:|---:|---:|---:|---:|---|
| F0 | 300 | 0 | 0 | 0.00013 Hz | 0.00149 Hz | strict |
| F1 | 296 | 4 | 0 | 9.51 Hz | 51.35 Hz | strict |
| F2 | 232 | 0 | 68 | 12.86 Hz | 52.25 Hz | strict below documented ambiguity |
| F3 | 300 | 0 | 0 | 16.12 Hz | 39.88 Hz | strict |
| F4 | 237 | 0 | 63 | 11.19 Hz | 17.58 Hz | diagnostic |
| F5 | 0 | 0 | 300 | — | — | diagnostic |
| residual tilt | 237 | 29 | 34 | 13.84 dB | 26.91 dB | conditional |

## Interpretation

The larger run confirms the reduced pilot's central result rather than erasing it: F0 and
F3 are robust, F1 is mostly within profile but has four misses, F2 loses identifiability in
68 sparse-harmonic/interaction conditions, and F5 remains unobservable in every condition.
Residual tilt is conditional and degrades under some source/tract combinations.

These failed and inconclusive cases remain in the archived map. The workflow's success
means that the full corpus executed and evidence was retained; it does **not** convert the
114 non-passing cases into conformance. RB-007 remains P1 and the public release remains
blocked on the safe-domain acoustic claim.
