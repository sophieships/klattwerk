# klattwerk — Project charter (`charter-v1`)

**Status:** FROZEN at Gate 0.
**Normative language:** **MUST**, **MUST NOT**, **SHOULD**, and **MAY** carry their usual
requirements meaning (RFC 2119 sense).
**Change control:** any edit that alters a requirement in this document needs coordinator
approval and a new charter version. Any change that alters audible or DSP semantics
additionally requires a new `model_version` (see `specs/model-v1.md`).

This charter fixes what the project is, what it may claim, how it measures itself, and
which failures block a gate. Every later specification, schema, tolerance file, and test
is subordinate to it.

---

## 1. Executive directive

Build a modern, clean-room, open-source implementation of a Klatt-style parametric voice
synthesizer whose primary contribution is **measurable conformance**, not merely waveform
generation.

The system accepts a versioned voice specification (`klattwerk.voice/v1`) containing:

- fundamental frequency (`F0`);
- five oral formant frequencies and bandwidths;
- open quotient;
- source spectral tilt;
- aspiration level;
- local jitter;
- local shimmer;
- Klatt-style low-rate flutter;
- time-varying trajectories for the above where the parameter is meaningful over time.

It produces:

1. rendered audio;
2. an immutable render manifest containing the resolved parameters, seed, build identity,
   and hashes;
3. optional diagnostic stems and source-event data that are unavailable to the blind
   analyzer;
4. an independent acoustic analysis of the rendered WAV;
5. a machine-readable conformance report with `pass`, `fail`, or `inconclusive` for every
   claimed metric;
6. calibration sweeps and conformance maps showing where recovery is reliable and where
   the inverse measurement problem becomes ill-conditioned.

The project is not novel because it uses formant synthesis. Klatt's cascade/parallel
design, KLSYN88, the integrated UCLA voice-analysis/synthesis system, Praat KlattGrid,
eSpeak NG's Klatt path, and several smaller implementations already cover substantial
parts of that territory [KLA80; KK90; KAG10; WEE09; PRAAT-KG; ESPEAK-KLATT]. The distinct
product is a **versioned reference renderer plus an estimator-aware validation framework**.

The pre-existing `klattwerk` audible lab (presets, morphing, control room, demo suite in
`src/klattwerk/`) is **not** the conformance renderer and makes no conformance claims.
The conformance stack specified here is additive and lives beside it.

### 1.1 Single-sentence MVP acceptance rule

The MVP is complete only when a clean checkout can render a versioned five-formant voice
specification, analyze the resulting WAV without access to synthesizer internals, pass a
frozen safe-domain conformance suite on all supported platforms, publish the complete
calibration maps and known failure regions, and reproduce those results from documented
commands.

### 1.2 Claim boundary

The project MAY claim:

> The renderer is analytically verified at the DSP and source-event levels, and its
> observable acoustic output is quantitatively validated within versioned measurement
> tolerances.

It MUST NOT claim:

> The black-box analyzer proves that every input parameter is uniquely present in the
> final waveform.

That stronger claim is false in general. Formant estimates depend on `F0`, harmonic
sampling, LPC order, pre-emphasis, windowing, formant spacing, and peak-selection rules.
Open quotient, source tilt, aspiration, jitter, and shimmer also interact with the
vocal-tract filter and with the estimator used to recover them [KLA80; VT02; SNW16;
CWS19; PT90; TIT94].

### 1.3 Scope discipline

The MVP is a **parametric sonorant-voice renderer and conformance harness**, not a
complete text-to-speech engine and not a DECtalk clone. Do not begin with fricatives,
phoneme rules, lexical stress, text normalization, or a cascade-parallel consonant model.
Those features create a large surface area while doing little to establish the core
scientific contribution.

---

## 2. Prior art and the distinct contribution

### 2.1 What already exists

| System or source | What it establishes | Why it does not eliminate this project |
|---|---|---|
| Klatt 1980 [KLA80] | Detailed cascade/parallel synthesizer architecture, resonator equations, parameter tables, 5 ms control updates, and analysis-by-synthesis practice. | It is a historical design and code description, not a modern independent conformance framework. |
| Klatt & Klatt 1990 / KLSYN88 [KK90] | More flexible glottal source, open quotient, tilt, aspiration, flutter, tracheal coupling, and source/tract interactions. | It documents a richer model but does not provide contemporary reproducible software validation. |
| UCLA voice synthesizer [KAG10] | Integrated inverse filtering, formant synthesis, acoustic analysis, and analysis-by-synthesis matching for normal and pathological voice quality. | This is the closest methodological prior art, but it is not framed as a target-blind renderer-conformance harness with a versioned numerical contract, independently owned estimators, calibration maps, and reusable pass/fail/inconclusive profiles. |
| Praat KlattGrid [WEE09; PRAAT-KG] | A maintained, time-based Klatt-family synthesizer integrated with substantial analysis tooling. | Synthesis and analysis live in the same large environment; KlattGrid is not organized as a renderer-conformance benchmark with explicit independence and estimator failure maps. |
| eSpeak NG / Klatt [ESPEAK; ESPEAK-KLATT] | Production-used open-source formant TTS and a maintained C lineage of the Klatt code. | It is primarily a TTS system and its Klatt code descends from historical implementation code; it is not a clean-room scientific reference or validation harness. |
| `chdh/klatt-syn` [KLATT-SYN] | A modern TypeScript redevelopment suitable for browsers and Node. | It is another renderer; validation is not the central contract. |

### 2.2 The defensible contribution

The project becomes nontrivial when it supplies all of the following as one coherent
artifact:

- a clean specification of parameter semantics and units;
- a renderer implemented from the literature and project-owned derivations;
- exact tests of filter poles, source events, gains, and modulation processes;
- a separately implemented analyzer that receives only audio and generic analysis
  settings;
- calibrated tolerances rather than hand-picked examples;
- explicit `inconclusive` states for non-identifiable or low-confidence measurements;
- external differential checks against an independently maintained tool;
- reusable conformance fixtures that can later test other renderers and analyzers.

### 2.3 Naming (resolved)

The public name is **`klattwerk`**, frozen at Gate 0 by ADR-005; the pre-Gate-0 working
codename is retired and MUST NOT appear in schemas, namespaces, code, or documentation.
Frozen public identifiers:

| Identifier | Value |
|---|---|
| Renderer package and lab CLI | `klattwerk` |
| Conformance renderer CLI | `klattwerk-render` |
| Analyzer distribution / import / CLI | `klattwerk-analysis` / `klattwerk_analysis` / `klattwerk-analyze` |
| Validation CLI | `klattwerk-validate` |
| Voice schema identifier | `klattwerk.voice/v1` |
| Model identifier | `cascade-klatt-v1` |
| PRNG domain-separation string | `klattwerk-rng-stream-v1` |

Package-registry collision, repository/executable-name, trademark, and audience review
remain release-gate duties of the coordinator before any public registry publication.

---

## 3. Operating principles

### 3.1 Use several kinds of truth

No single measurement layer is sufficient. The validation stack MUST separate:

1. **Specification validity** — units, ranges, ordering, trajectories, and invariants are
   valid.
2. **Analytic DSP truth** — coefficients, poles, transfer functions, interpolation,
   stability, and superposition are correct.
3. **Source-event truth** — generated periods, amplitudes, open phases, flutter, noise
   gain, and source tilt have the requested properties.
4. **Blind acoustic observability** — an analyzer can recover `F0`, formants, selected
   bandwidths, HNR, perturbation measures, and residual-source tilt from the final
   waveform within stated tolerances.
5. **External agreement** — selected cases agree with Praat or another independent oracle
   at the metric level.

A failure at a higher layer MUST NOT be "fixed" by corrupting a lower layer. For example,
do not move a resonator pole away from its requested frequency merely to compensate for
an LPC bias.

### 3.2 Independent analysis means operational independence

The analyzer MUST satisfy all of the following:

- It receives the rendered WAV, the sample rate, and a generic analysis profile. It does
  not receive exact target values during estimation.
- It MUST NOT import renderer code, renderer filter helpers, renderer event schedules, or
  renderer-generated stems.
- It MUST NOT use renderer poles or cycle boundaries to initialize its estimates.
- It MUST be maintained in a separate package (`klattwerk-analysis`).
- Shared code is limited to serialization schemas, report types, and unit labels.
- The validator may compare completed estimates with the target specification only after
  analysis has finished.
- Diagnostic stems and event schedules may be used by white-box tests, but they MUST be
  stored separately from blind-analysis inputs and labeled as privileged data.

The source specification recommended a two-language split as the default control on
correlated implementation defects and allowed a different split only through an
architecture decision record explaining how those defects are controlled. **ADR-001 is
that record**: both renderer and analyzer are Python, in separate distributions with an
import boundary enforced by a failing-if-violated test, and the clean-room fleet rule
that renderer and analyzer are written by agents that have never seen each other's code.
Estimators in `klattwerk_analysis` MUST be implemented from published algorithms
[YIN02; BOE93; MAK75], never delegated to or copied from the renderer.

### 3.3 Measurements are contracts, not labels

Terms such as "jitter," "shimmer," "HNR," and "spectral tilt" are not self-defining. The
schema and reports MUST include the exact metric, units, window, band, detrending rule,
and estimator version. Perturbation measures are particularly sensitive to definitions
and extraction methods [PT90; TIT94; BKG96].

### 3.4 Prefer explicit modern semantics over undocumented historical compatibility

The first stable schema MUST use explicit SI or digital-signal units. Historical Klatt
control values often use implementation-specific dB tables and conventions [KLA80; KK90].
Do not expose an ambiguous `AH=60` or `AV=60` and imply portability.

A later compatibility adapter MAY translate historical tables into the modern schema.
That adapter must be versioned and tested separately.

### 3.5 Never normalize silently

Automatic peak normalization can hide unstable filters, gain mistakes, source-amplitude
errors, and clipping. The renderer MUST:

- apply only the requested gains;
- report peak and RMS levels;
- obey a declared headroom policy (`error`, `warn`, or `allow`);
- never normalize or compress unless a named post-process is requested and recorded.

The default MVP policy is `error` when `abs(sample) > 1.0` for floating-point WAV export
or when integer export would clip.

### 3.6 Reproducibility is part of correctness

Every stochastic render MUST record:

- user seed;
- PRNG algorithm, version, named-stream identifiers, and initial derived states;
- resolved trajectory knots;
- renderer version and commit;
- interpreter version and build, platform identity, dependency-lock hash, and threading
  policy;
- sample rate, oversampling factor, and anti-alias filter identity (coefficient hash,
  ADR-003);
- input-spec SHA-256;
- WAV SHA-256;
- analyzer version, dependency lock identity, settings, and deterministic-threading
  policy.

The designated reference renderer build MUST pin the interpreter and numeric-dependency
versions through the checked-in lock file, avoid nondeterministic parallel reductions,
pin BLAS/FFT thread counts where dependencies can vary their reduction order, and use
checked-in or bit-exactly generated filter coefficients (ADR-003, ADR-007). These
controls belong in build scripts and CI, not in undocumented developer setup.

Exact sample hashes are required on the designated reference build. Other supported
platforms must meet metric-level equivalence and SHOULD be bit-identical where practical.
Cross-platform hash differences are acceptable only when the metric-equivalence suite
passes and the manifest identifies the differing toolchain/CPU policy.

### 3.7 `inconclusive` is a first-class result

The analyzer MUST return `inconclusive`, rather than a fabricated estimate, when any of
the following applies:

- insufficient voiced cycles;
- octave ambiguity;
- unresolved or crossing formants;
- insufficient harmonic support around a resonance;
- estimated pole outside the analysis ceiling;
- source noise too high for perturbation analysis;
- confidence below the metric's frozen threshold;
- the requested parameter is not identifiable from the final waveform under the selected
  method.

The release gate MUST count unexpected `inconclusive` results as failures in the safe
suite. In boundary and stress suites, an accurate `inconclusive` classification can be
the expected outcome.

### 3.8 Parameter-to-measurement contract matrix

**This matrix is normative.** It prevents an implementation agent from substituting an
estimator's output for the parameter that the renderer actually controls.

| Public control | Strict renderer target | Privileged validation | Blind acoustic observation | MVP claim status |
|---|---|---|---|---|
| `F0` | Continuous cycle-event timing after baseline, jitter, and flutter are resolved | Event periods and instantaneous phase/frequency schedule | YIN frame estimates and accepted cycle periods | Strict in analytic/source tests; strict within the frozen safe profile acoustically |
| `F1..F5` | Angle of each requested resonator pole | Coefficient reconstruction, pole roots, and transfer-function probes | Burg-LPC roots and tracked formant candidates | Strict analytically and in probes; strict acoustically only within the safe profile |
| `B1..B5` | Radius of each requested resonator pole | Pole reconstruction and isolated/full-cascade probes | Bandwidth inferred from accepted LPC roots | Strict analytically and in probes; B1–B3 conditional in voiced audio; B4–B5 diagnostic in MVP |
| `open_quotient` | Fraction of the baseline cycle occupied by the nonzero polynomial flow pulse | Source event schedule and direct source waveform | Residual-source measures such as H1–H2, reported only as proxies | Exact source-domain target; no final-waveform equality claim |
| `tilt_db_at_3khz` | Attenuation of the named source-tilt filter at 3 kHz relative to DC | Direct transfer response and periodic-source before/after ratio | Inverse-filtered residual spectral estimate | Exact filter target; conditional acoustic recovery |
| `aspiration_gain_db` | Digital gain applied to the specified unit-variance deterministic noise source | PRNG test vectors, variance tests, and separated aspiration stem | Band-limited lag-domain HNR | Exact gain target; HNR is an outcome, not the same quantity |
| `jitter_local_pct` | Local period perturbation of the finite intended event sequence under the named detrending rule | Intended and realized cycle-event periods | Accepted-cycle local jitter estimate | Exact source/event target; conditional acoustic recovery |
| `shimmer_local_pct` | Local cycle-amplitude perturbation of a mean-one finite multiplier sequence | Intended cycle multipliers and source pulse amplitudes | Waveform-matched cycle-amplitude estimate | Exact source target; conditional acoustic recovery |
| `flutter_amount_pct` | Published three-sine deterministic `F0` modulation | Direct formula comparison and event-derived modulation | Detrended `F0` modulation lines at 4.7, 7.1, and 12.7 Hz | Strict source target and strict safe-profile observation |

A report MUST carry both the controlled quantity and the observed metric when they
differ. It MUST NOT present a low HNR estimate as a direct measurement of aspiration
gain, a residual H1–H2 value as exact OQ, or an LPC spectral peak as the renderer's pole
frequency.

---

## 4. MVP scope

### 4.1 Included in MVP

The MVP MUST implement:

- mono offline rendering at 44.1 kHz and 48 kHz, with 48 kHz as the default;
- a deterministic oversampled glottal/source path and deterministic decimation;
- a KLGLOTT88-inspired open-phase polynomial pulse with continuous phase timing;
- open quotient control;
- a radiation characteristic folded into the periodic source;
- a one-pole source-tilt control specified as additional attenuation at 3 kHz;
- independent periodic and aspiration sources;
- local jitter, local shimmer, and Klatt's three-sine flutter as distinct controls;
- five second-order cascade formants, each with frequency and bandwidth trajectories;
- linear time trajectories with unambiguous boundary semantics;
- a Python renderer library and the `klattwerk-render` CLI (ADR-001);
- an independently owned Python analysis package (`klattwerk_analysis`) and the
  `klattwerk-analyze` CLI;
- blind estimation of `F0`, formant frequencies, selected formant bandwidths, HNR, local
  jitter, local shimmer, and residual-source tilt;
- exact source-domain measurement of open quotient, local jitter, local shimmer, flutter,
  and source-tilt transfer function;
- diagnostic impulse and broadband-noise probe modes available only to tests and
  experiments;
- JSON voice schema (`klattwerk.voice/v1`), JSON report schema, YAML authoring support,
  and schema migration policy;
- Markdown or HTML validation reports plus machine-readable JSON;
- a versioned conformance corpus and parameter sweeps;
- a release-time external comparison with a pinned Praat/KlattGrid version; Praat is not
  a runtime dependency;
- Linux, macOS, and Windows CI.

### 4.2 Explicitly outside MVP

The MVP MUST NOT be blocked on:

- text normalization, grapheme-to-phoneme conversion, phoneme duration models, or prosody
  prediction;
- a DECtalk voice or Stephen Hawking imitation;
- sample-exact compatibility with DECtalk, KLSYN, KLSYN88, Praat, or eSpeak NG;
- the parallel frication branch;
- stop bursts, fricatives, or complete consonant synthesis;
- nasal or tracheal poles and zeros;
- pitch-synchronous first-formant bandwidth modulation (`DF1`/`DB1`);
- diplophonia;
- an LF glottal-source implementation;
- real-time plugins, mobile SDKs, WebAudio, or WASM;
- automatic inversion or optimization from natural recordings;
- clinical diagnosis, pathology scoring, or normative voice assessment;
- subjective naturalness claims.

### 4.3 Minimum supported parameter envelope

The parser MUST accept the full valid envelope below. Accuracy guarantees apply only to
published validation profiles.

| Parameter | Accepted MVP envelope | Notes |
|---|---:|---|
| Duration | 0.05–60 s | Short renders may be unmeasurable and return `inconclusive`. |
| Sample rate | 44,100 or 48,000 Hz | Other rates are post-MVP unless added by ADR. |
| `F0` | 50–500 Hz | Safe-domain guarantees are narrower. |
| Open quotient | 0.20–0.90 | Fraction of each cycle's baseline open phase. |
| Tilt at 3 kHz | 0–40 dB | Additional attenuation relative to DC of the tilt filter. |
| Voicing gain | −120 to +24 dB | Unitless digital gain. |
| Aspiration gain | −120 to +24 dB | Applied to a specified unit-variance noise source. |
| Local jitter target | 0–5% | Strict validation initially limited to stationary `F0`. |
| Local shimmer target | 0–20% | Strict validation initially limited to stationary voicing. |
| Flutter amount | 0–100% | Historical control form; safe suite uses a smaller range. |
| Formant frequency | 50 Hz to `0.45 × fs` | Five formants must be strictly ordered at every resolved time. |
| Formant bandwidth | 10–1,500 Hz | Values can be valid but acoustically unresolvable. |

The schema validator MUST reject formants at or above Nyquist, nonpositive bandwidths,
invalid ordering, impossible trajectory times, nonfinite values, and any parameter
combination that makes the selected model undefined.

---

## 5. Issue severity and gate blocking

Every defect, scientific concern, and review finding MUST receive one severity before a
gate review.

| Severity | Definition | Required action |
|---|---|---|
| **P0 — integrity stop** | A defect that invalidates scientific independence or provenance, causes target leakage, corrupts or loses release evidence, creates an undisclosed security hazard, or can produce a confident false conformance result across broad conditions. | Stop all dependent work, notify the coordinator and red team, preserve evidence, add a regression test, and repeat every affected gate after the fix. No release branch may contain an open P0. |
| **P1 — release blocker** | A mandatory threshold, Definition-of-Done item, supported-platform requirement, deterministic-build requirement, or documented parameter contract is not met. It also includes crashes or nonfinite output on valid safe-domain inputs. | Block the current gate and release. Fix the defect or make an explicit model/profile change that admits the previous MVP requirement was not met; then rerun affected suites. |
| **P2 — bounded defect** | A failure confined to a declared boundary/stress region, a usability defect with a documented workaround, or missing nonmandatory evidence that does not create a false pass. | May be deferred only with an owner, reproduction case, affected-domain annotation, and release-note entry. It must not be silently reclassified as expected behavior. |
| **P3 — minor** | Cosmetic, editorial, low-risk performance, or maintainability issue with no effect on numerical results, provenance, reproducibility, or supported workflows. | Track normally. It does not block a gate unless the gate owner judges the accumulated debt to be operationally material. |

When severity is disputed, use the higher severity until the coordinator and red team
agree on a written rationale. A result that can falsely pass is never lower than P1;
target leakage or evidence corruption is P0.

---

## 6. Provenance and references

This charter adapts sections 0, 1, 2, 3, and 8.6 of the source MVP implementation
specification (v0.2, 2026-08-01), whose pre-Gate-0 working codename was retired by
ADR-005, with the standing decisions ADR-001 through ADR-007 applied. `PROVENANCE.md`
records algorithm- and equation-level provenance; `specs/model-v1.md` is the normative
signal model.

**[KLA80]** D. H. Klatt, "Software for a cascade/parallel formant synthesizer," *JASA* 67(3), 971–995, 1980. https://doi.org/10.1121/1.383940
**[KK90]** D. H. Klatt and L. C. Klatt, "Analysis, synthesis, and perception of voice quality variations among female and male talkers," *JASA* 87(2), 820–857, 1990. https://doi.org/10.1121/1.398894
**[KAG10]** J. Kreiman, N. Antoñanzas-Barroso, and B. R. Gerratt, "Integrated software for analysis and synthesis of voice quality," *Behavior Research Methods* 42(4), 1030–1041, 2010. https://doi.org/10.3758/BRM.42.4.1030
**[MAK75]** J. Makhoul, "Linear prediction: A tutorial review," *Proc. IEEE* 63(4), 561–580, 1975. https://doi.org/10.1109/PROC.1975.9792
**[YIN02]** A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for speech and music," *JASA* 111(4), 1917–1930, 2002. https://doi.org/10.1121/1.1458024
**[BOE93]** P. Boersma, "Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound," *Proc. Institute of Phonetic Sciences* 17, 97–110, 1993.
**[PT90]** N. B. Pinto and I. R. Titze, "Unification of perturbation measures in speech signals," *JASA* 87(3), 1278–1289, 1990. https://doi.org/10.1121/1.398803
**[TIT94]** I. R. Titze, "Toward standards in acoustic analysis of voice," *Journal of Voice* 8(1), 1–7, 1994. https://doi.org/10.1016/S0892-1997(05)80313-3
**[BKG96]** S. Bielamowicz et al., "Comparison of voice analysis systems for perturbation measurement," *JSHR* 39(1), 126–134, 1996. https://doi.org/10.1044/jshr.3901.126
**[VT02]** G. K. Vallabha and B. Tuller, "Systematic errors in the formant analysis of steady-state vowels," *Speech Communication* 38(1–2), 141–160, 2002. https://doi.org/10.1016/S0167-6393(01)00049-8
**[SNW16]** C. H. Shadle, H. Nam, and D. H. Whalen, "Comparing measurement errors for formants in synthetic and natural vowels," *JASA* 139(2), 713–727, 2016. https://doi.org/10.1121/1.4940665
**[CWS19]** W.-R. Chen, D. H. Whalen, and C. H. Shadle, "F0-induced formant measurement errors result in biased variabilities," *JASA* 145(5), EL360–EL366, 2019. https://doi.org/10.1121/1.5103195
**[WEE09]** D. Weenink, "The KlattGrid speech synthesizer," *Proc. Interspeech 2009*, 2059–2062. https://doi.org/10.21437/Interspeech.2009-591
**[PRAAT-KG]** P. Boersma and D. Weenink, "KlattGrid," *Praat Manual* (accessed 2026-08-01).
**[ESPEAK]** eSpeak NG contributors, https://github.com/espeak-ng/espeak-ng (accessed 2026-08-01).
**[ESPEAK-KLATT]** eSpeak NG contributors, "Klatt Cascade-Parallel Formant Synthesizer," https://github.com/espeak-ng/klatt (accessed 2026-08-01).
**[KLATT-SYN]** C. d'Heureuse, "KlattSyn — Klatt Formant Synthesizer," https://github.com/chdh/klatt-syn (accessed 2026-08-01).
