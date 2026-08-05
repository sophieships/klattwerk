# MVP limitations and claim boundary

klattwerk's strongest supported claim is:

> The renderer is analytically verified at the DSP and source-event levels, and its
> observable acoustic output is quantitatively validated within versioned measurement
> tolerances.

It does not claim that a black-box analyzer can uniquely recover every requested parameter
from every valid waveform. An input can be valid for rendering but outside a published
acoustic safe profile.

## Scientific limitations

- F0 and F1–F3 are the first profile's strict acoustic metrics. F4 is often recoverable but
  remains diagnostic; F5 was inconclusive in all 18 reduced calibration conditions.
- F2 becomes ambiguous at the high-F0 edge in some cases because sparse harmonics do not
  uniquely expose each spectral resonance.
- Residual spectral tilt is conditional and interacts with the tract, open quotient, F0,
  and estimator. It is not a direct readout of the source control.
- Source-domain jitter and shimmer hit their finite-sequence targets exactly. Blind
  waveform estimates depend on cycle extraction and have a nonzero baseline floor.
- Dynamic comparisons allow a documented, bounded analysis latency correction. This does
  not alter the audio or target trajectory.
- External Praat results are metric comparisons only. No sample-exact compatibility with
  Praat, KlattGrid, KLSYN, DECtalk, or eSpeak NG is claimed.

## Product limitations

The MVP renders parametric sonorant voices. It does not include text normalization,
grapheme-to-phoneme conversion, prosody prediction, frication or stop branches, nasal or
tracheal poles/zeros, an LF source, natural-recording inversion, real-time plugins, mobile
SDKs, or clinical assessment.

The separate audible lab offers presets, glides, morphs, and a control room, but those
convenience interfaces are not themselves the conformance renderer.

## Current release blockers

The machine-readable authority is `release/blockers-v1.json`. At the reference-platform
candidate stage, known P1 blockers include:

- no repository licence selected by the owner, so a public distribution is prohibited;
- the pinned Praat script exists but has not been executed against release artifacts;
- the dynamic render path measures about 0.21 real-time factor, missing the ≤0.10 target;
- the five-formant blind acoustic claim is not supported because F5 is not identifiable;
- a non-author reproduction must be run.

The full release-scale fuzz and 300-condition calibration corpus has now run and is
retained. It confirms the observability limitation rather than closing it: 114/300 cases
have at least one strict fail or inconclusive result, chiefly F2 ambiguity plus four F1
misses; F5 remains inconclusive in 300/300 cases. See the
[full calibration report](reports/mvp-voice-calibration-release-v1.md).

Linux, macOS, and Windows now pass the full suite and deterministic repeat workflow for the
release branch. Exact hashes remain a designated-reference-build claim; the other platforms
prove within-build bit repeatability plus metric equivalence as required by ADR-007.

These blockers do not invalidate the renderer's analytic pole/source evidence. They do
prevent describing the repository as a released MVP or claiming stronger black-box
observability than the measurements support.

## Safety and usage

Output is synthetic audio and measurements are engineering diagnostics. klattwerk is not a
medical device, does not diagnose voice conditions, and provides no normative or pathology
score. Listening output should be monitored at a safe level; headroom metadata is digital
signal evidence, not a guarantee about downstream playback volume.
