# `klattwerk.voice/v1` parameter glossary

This is a usage summary. The JSON Schema is the serialization authority and
`specs/model-v1.md` is the DSP-semantics authority. Unknown fields are rejected.

Most physical controls accept either a bare constant or `{interpolation: linear, points:
[[time_s, value], ...]}`. Knot times must be finite, unique, and strictly increasing.

## Render

| Field | Meaning | Accepted MVP envelope / default |
|---|---|---|
| `sample_rate_hz` | output rate | 44,100 or 48,000 Hz; default 48,000 |
| `duration_s` | logical duration and perturbation realization interval | 0.05–60 s; required |
| `source_oversample_factor` | periodic-source oversampling | 8 default; 16 reference; 4 development-only |
| `seed` | unsigned seed for named stochastic streams | 0–2⁶⁴−1; required |
| `output_gain_db` | gain after the formant cascade | −120 to +24 dB; default 0 |
| `headroom_policy` | action when `abs(sample) > 1` | `error` default, `warn`, or `allow`; never changes samples |

## Source

| Field | Meaning | Accepted MVP envelope / default |
|---|---|---|
| `f0_hz` | baseline fundamental frequency before perturbation | 50–500 Hz; required |
| `open_quotient` | fraction of each cycle's baseline open phase | 0.20–0.90; required; latched at cycle start |
| `tilt_db_at_3khz` | one-pole attenuation at 3 kHz relative to DC | 0–40 dB; default 0 (exact bypass) |
| `voicing_gain_db` | periodic-source digital gain | −120 to +24 dB; default 0 |
| `aspiration_gain_db` | gain on unit-theoretical-variance noise | −120 to +24 dB; default −120; not a target HNR |
| `jitter.target_pct` | Praat local period perturbation | 0–5%; default 0 |
| `jitter.max_period_deviation_pct` | bound used by the exact finite-sequence solve | 0 to less than 100%; default 5 |
| `shimmer.target_pct` | Praat local cycle-amplitude perturbation | 0–20%; default 0 |
| `shimmer.max_amplitude_deviation_pct` | bound used by the exact mean-one solve | 0–100%; default 20 |
| `flutter.amount_pct` | deterministic Klatt three-sine F0 modulation | 0–100%; default 0 |

Jitter and shimmer are exact controlled source-event quantities over the realized cycle
sequence. Their blind waveform estimates are separate, estimator-dependent observations.
Flutter is deterministic at 4.7, 7.1, and 12.7 Hz and uses no PRNG stream.

## Vocal tract

`tract.topology` is always `cascade`. `tract.oral_formants` contains exactly five sections
in ascending F1–F5 order at every resolved time.

| Field | Meaning | Accepted MVP envelope |
|---|---|---|
| `frequency_hz` | second-order resonator pole frequency | 50 Hz to `0.45 × sample_rate_hz` |
| `bandwidth_hz` | resonator pole bandwidth | 10–1,500 Hz |

A legal pole is not necessarily recoverable as a unique LPC peak. F4/F5 and closely spaced
or sparsely sampled formants may be diagnostic or inconclusive in blind analysis.

## Analysis request

`analysis_request` is optional. `profile` names a versioned generic analysis profile and
`expected_voice_range` names a broad search range. Neither may encode exact target values;
the validator pins one profile hash per corpus to prevent target leakage.
