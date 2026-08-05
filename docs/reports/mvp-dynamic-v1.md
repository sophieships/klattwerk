# MVP dynamic and perturbation evidence v1

Reference fixture: `v-a-to-v-u-trajectories-48k`, analyzed from its exported float32 WAV
with fixed target-blind windows and the generic `mvp-dynamic-safe-v1` profile.

## Trajectory recovery

| Track | Best fixed lag | RMSE | Accepted observations |
|---|---:|---:|---:|
| F0 | +10 ms | 0.10 Hz | 197 |
| F1 | +105 ms | 19.00 Hz | 17 |
| F2 | −5 ms | 14.89 Hz | 16 |
| F3 | −170 ms | 6.96 Hz | 16 |
| F4 | +65 ms | 5.76 Hz | 18 |
| F5 | — | inconclusive | 0 |

Reported identity swaps: **0**. Knot-local waveform differences remain below the frozen
click-outlier bound. F5 remains diagnostic for the same observability reason recorded by
the Gate 5 static calibration.

## Perturbation interaction

The interaction suite renders baseline, jitter-only, shimmer-only, flutter-only, and
combined cases. Jitter and shimmer remain distinguishable from their baseline floors in
both isolation and combination. Flutter is measured from the blind F0 track at 4.7, 7.1,
and 12.7 Hz after a target-independent quadratic detrend; every line remains above its
baseline counterpart in the isolated and combined renders. Privileged source-event checks
continue to hit 0.5% local jitter and 3.0% local shimmer within 1e-6 percentage points.

## Performance

The dynamic block path was measured three warm runs on the reference platform at RTF
0.212, 0.208, and 0.209 after eliminating per-block SciPy call overhead. The previous
implementation measured about 0.33 in the same run. All analytic, golden-render, and
rate-equivalence tests remain unchanged and green.

The documented ≤0.10 target is **not met**. This remains a P1 release blocker for that
performance claim; no numerical threshold or dynamic-safe slope was weakened.
