# Fixture corpus

Example `klattwerk.voice/v1` specifications: ten that must load and canonicalize, twenty
that must be rejected for a named reason. Together they are the Gate 0 evidence that the
specification layer accepts what the model claims to support and refuses what it does
not.

`tests/spec/test_fixtures.py` is parametrized over the files in these directories, not
over a list in the test module, so a fixture added here is exercised immediately and a
fixture deleted here fails the corpus-count assertions.

| Directory | Contents |
|---|---|
| `voices/` | 10 valid specifications |
| `invalid/` | 20 invalid specifications, one per failure mode |
| `probes/` | broadband and impulse probe fixtures (Gate 1) |
| `golden/` | frozen reference renders and hashes (Gate 3+) |

## Header convention

Every fixture opens with a comment block. A line of the exact form `# key: value` — one
space after `#`, a lowercase hyphenated key, one space after the colon — declares a
machine-readable field whose value is that one line. Continuation lines are indented
further (`#   …`) and are prose. The test parses only the first form, which is why the
indentation difference is load-bearing.

### `voices/*.yaml`

| Key | Meaning |
|---|---|
| `fixture` | Identity; equals the filename stem. Later gates cite this string. |
| `pattern` | Formant pattern from Appendix A.4 of the source specification. |
| `profile` | Validation/analysis profile. Must equal `analysis_request.profile` when the document carries one. |
| `suite` | Which conformance suite the condition belongs to. |
| `safe-domain` | Begins with `inside` or `OUTSIDE`. An `OUTSIDE` fixture names the clause it leaves and why. |
| `exercises` | What the fixture is for. |

Optional keys (`floor-check`, `feasibility`, `caveat`) carry the arithmetic behind a claim.

### `invalid/*.yaml`

| Key | Meaning |
|---|---|
| `expected-error` | The `SpecErrorCode` the document must be rejected with. Also the filename prefix before `__`, so the listing and the header check each other. |
| `location` | The exact JSON pointer the rejection must carry. |
| `validation-mode` | `default`, or `strict-knot-window` for the opt-in `reject_knots_outside_render` lint. |

Each invalid fixture also carries a `# why a human writes this:` block. A failure mode
nobody would plausibly author does not earn a fixture; the corpus is a description of how
this schema actually gets misused.

## Valid corpus

All at 48 kHz except where noted. Every fixture states its position on the section 11.2
minimum safe-domain floor.

| File | Pattern | Profile / suite | Pins |
|---|---|---|---|
| `v-a-minimal-constant-48k.yaml` | V-A | `mvp-voice-safe-v1`, safe-domain grid | Smallest accepted document; every default resolved by canonicalization; no `analysis_request` |
| `v-i-low-f0-75hz-48k.yaml` | V-I | `mvp-voice-safe-v1`, safe-domain grid | Low end of the safe F0 band (75 Hz) |
| `v-a-high-f0-210hz-48k.yaml` | V-A | `mvp-voice-safe-v1`, safe-domain grid | High end of the safe F0 band (210 Hz), sparse harmonic sampling |
| `v-u-low-oq-035-48k.yaml` | V-U | `mvp-voice-safe-v1`, safe-domain grid | Low open quotient (0.35): narrow pulse, steep closure |
| `v-close12-high-oq-075-48k.yaml` | V-CLOSE12 | `mvp-voice-safe-v1`, boundary | High open quotient (0.75) on the close-F1/F2 pattern |
| `v-broad-tilt-bypass-48k.yaml` | V-BROAD | `mvp-voice-safe-v1`, boundary | `tilt_db_at_3khz = 0` must bypass the tilt filter exactly |
| `v-close23-tilt-12db-44k1.yaml` | V-CLOSE23 | `mvp-voice-safe-v1`, boundary | **44.1 kHz**; moderate tilt (12 dB) re-solved at the oversampled rate |
| `v-u-breathy-aspiration-48k.yaml` | V-U | `mvp-voice-safe-v1`, HNR metric | Loud aspiration, high OQ, strong tilt: gain is not a target HNR |
| `v-i-perturbations-safe-48k.yaml` | V-I | `mvp-perturbation-safe-v1` | Jitter 0.5%, shimmer 3%, flutter 5% together, 3 s |
| `v-a-to-v-u-trajectories-48k.yaml` | V-A → V-U | `mvp-dynamic-safe-v1` | Three-knot F0 with a turning point, moving formants and bandwidths, mixed scalar/trajectory forms |

Four of the ten sit outside the section 11.2 floor deliberately, each on a stated clause:
the three A.4 boundary patterns (`V-CLOSE12` and `V-CLOSE23` on adjacent-formant
separation, `V-BROAD` on the B1–B3 ceiling and separation) and the breathy fixture on the
reference-HNR clause. They exist because a corpus of only comfortable conditions cannot
show where estimation stops working — but their results are boundary evidence, not
safe-domain conformance evidence.

## Invalid corpus

| File | Code | Pointer |
|---|---|---|
| `unknown_field__misspelled_tilt_field.yaml` | `unknown_field` | `/source/tilt_db_at_3kHz` |
| `missing_required_field__source_open_quotient.yaml` | `missing_required_field` | `/source/open_quotient` |
| `value_out_of_range__f0_below_envelope.yaml` | `value_out_of_range` | `/source/f0_hz` |
| `value_out_of_range__f0_above_envelope.yaml` | `value_out_of_range` | `/source/f0_hz` |
| `value_out_of_range__open_quotient_above_envelope.yaml` | `value_out_of_range` | `/source/open_quotient` |
| `value_out_of_range__duration_above_envelope.yaml` | `value_out_of_range` | `/render/duration_s` |
| `value_out_of_range__jitter_above_envelope.yaml` | `value_out_of_range` | `/source/jitter/target_pct` |
| `nonpositive_bandwidth__negative_b2.yaml` | `nonpositive_bandwidth` | `/tract/oral_formants/1/bandwidth_hz` |
| `formant_ordering_violation__f2_below_f1.yaml` | `formant_ordering_violation` | `/tract/oral_formants/1/frequency_hz` |
| `formant_above_nyquist__f5_above_ceiling_at_44k1.yaml` | `formant_above_nyquist` | `/tract/oral_formants/4/frequency_hz` |
| `unsupported_sample_rate__22050.yaml` | `unsupported_sample_rate` | `/render/sample_rate_hz` |
| `unsupported_schema_version__voice_v2.yaml` | `unsupported_schema_version` | `/schema_version` |
| `unsupported_model_version__cascade_klatt_v2.yaml` | `unsupported_model_version` | `/model_version` |
| `unsupported_interpolation_mode__step.yaml` | `unsupported_interpolation_mode` | `/source/f0_hz/interpolation` |
| `trajectory_times_not_increasing__f0_knots_out_of_order.yaml` | `trajectory_times_not_increasing` | `/source/f0_hz/points/2/0` |
| `trajectory_times_not_increasing__duplicate_knot_time.yaml` | `trajectory_times_not_increasing` | `/source/f0_hz/points/2/0` |
| `trajectory_time_outside_render__knot_after_duration.yaml` | `trajectory_time_outside_render` | `/source/f0_hz/points/1/0` |
| `empty_trajectory__f0_no_points.yaml` | `empty_trajectory` | `/source/f0_hz/points` |
| `nonfinite_value__nan_f0_knot.yaml` | `nonfinite_value` | `/source/f0_hz/points/0/1` |
| `infeasible_perturbation_target__shimmer_beyond_max_deviation.yaml` | `infeasible_perturbation_target` | `/source/shimmer/target_pct` |

Two `SpecErrorCode` values have no fixture and are listed with their reasons in
`_UNCOVERED_CODES` in the test: `malformed_document` (not a YAML document at all) and
`wrong_type` (a field of the wrong JSON type). Both are document-shape failures rather
than voice files, and both are covered by crafted documents in `tests/spec/test_schema.py`.
Adding a new `SpecErrorCode` fails `test_every_error_code_has_a_fixture` until it gains a
fixture or an entry there.

## Three things a reader should know before using this corpus

**`formant_above_nyquist` is reachable only at 44.1 kHz.** The listed failure modes "a
formant at or above Nyquist" and "a formant above the `0.45 × fs` limit" share one fixture
because the schema cannot separate them. The static schema maximum for a formant frequency
is 21600 Hz — that is `0.45 × 48000`, the largest legal value at any supported rate — so a
value at or above Nyquist (≥ 22050 Hz at 44.1 kHz, ≥ 24000 Hz at 48 kHz) is rejected
earlier, as `value_out_of_range`. The rate-dependent semantic ceiling only fires in the
window `(0.45 × fs, 21600 Hz]`, which is empty at 48 kHz and is `(19845, 21600]` at
44.1 kHz. The fixture therefore uses 44.1 kHz with `F5 = 21000 Hz`. This is a property of
the schema, not a defect: every value the semantic check would catch at 48 kHz is already
outside the static bound.

**One invalid fixture is valid `klattwerk.voice/v1`.** `trajectory_time_outside_render` is
not part of ordinary validation — model-v1 §4.1 rule 7 makes knots outside `[0, duration_s]`
legal, and the trajectory is simply evaluated over the render window. That fixture declares
`validation-mode: strict-knot-window` and is rejected only by the opt-in lint
`validate_voice_document(..., reject_knots_outside_render=True)`. The test asserts both
halves: accepted by default, rejected by the lint.

**The boundary suite has no frozen profile identifier.** Section 11 names
`mvp-analytic-v1`, `mvp-probe-safe-v1`, `mvp-voice-safe-v1`, `mvp-perturbation-safe-v1`,
and `mvp-dynamic-safe-v1`. There is no identifier for the boundary/stress conditions of
§2.7, where an accurate `inconclusive` can be the expected outcome. The three out-of-floor
voiced fixtures therefore request `mvp-voice-safe-v1` — the analyzer settings are the same
— and declare their suite membership in the `suite:` header instead. If a boundary profile
identifier is minted later, those three `analysis_request.profile` values and `suite:`
lines should move to it.

## Adding a fixture

1. Write the file with a complete header block; the filename of an invalid fixture must
   begin with the error code it triggers, followed by `__` and a slug.
2. Update `EXPECTED_VALID_COUNT` or `EXPECTED_INVALID_COUNT` in
   `tests/spec/test_fixtures.py` — the count is deliberately a decision, not a `len()`.
3. Run `uv run pytest tests/spec/test_fixtures.py -q`.

If a fixture you believe should be rejected is accepted, do not weaken the fixture. The
validator and the fixture disagree, and exactly one of them is wrong; say which in the
pull request.
