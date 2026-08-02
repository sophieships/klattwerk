# Reading packet v1

**Status:** Gate 0 artifact. Frozen with `cascade-klatt-v1`.
**Derived from:** §17 and §17.1 of the source implementation specification (v0.2).
**Companion documents:** `PROVENANCE.md` (where each equation ended up), `CONTRIBUTING.md`
§2 (the clean-room rules this packet operates under).

---

## 0. How to use this packet

This is the reading map for implementation. Before writing code for a subsystem, read the
entries whose **Feeds** column names it.

Each entry has three fields, and the third is the one that matters:

- **Pinpoint** — where to look. Sections, pages, equations, figures.
- **Extract** — what you are there to get.
- **Do not infer** — what the source does *not* establish, however tempting. Most defects
  this packet can prevent are overreach, not misreading: taking a paper's incidental
  numbers as tolerances, taking an estimator's output as ground truth, taking a historical
  control table as a modern unit.

Rules of use:

1. **Summarize; never transcribe.** Neither this packet nor any brief derived from it
   reproduces long passages from the cited works. Equations that the project uses as
   published are restated in `PROVENANCE.md` in project notation, with the pinpoint.
2. **Manuals are not source.** Praat manual pages are approved reading and are normative
   for two public metric definitions. Praat's source code is not readable by core
   implementers before the first model version and its tests are frozen
   (`CONTRIBUTING.md` §2.2).
3. **Anything you cannot cite or derive is an ambiguity item**, logged and escalated —
   not an interpretation you choose quietly.
4. **Verify sign and index conventions yourself** before coding any difference equation.
   Conventions differ between sources and between editions of the same source.
5. Page numbers below are from the journal pagination given in `PROVENANCE.md` §10.
   Edition-specific offsets are open item **O-005** in `DECISIONS.md`; confirm against the
   copy you actually hold and record any discrepancy rather than adjusting silently.

---

## 1. Klatt 1980 [KLA80] — resonators and historical architecture

### 1.1 Resonator equations

**Pinpoint.** pp. 973–974, especially Eqs. (1)–(3).

**Extract.** The second-order resonator difference equation and its coefficient
definitions in terms of formant frequency, bandwidth, and sample period; the cascade
organization of second-order sections; the DC-normalization coefficient.

**Do not infer.**

- Do not adopt the historical amplitude tables. `AV = 60` and `AH = 60` are
  implementation-specific dB conventions; the project uses explicit unitless digital gains
  (`voicing_gain_db`, `aspiration_gain_db`) and does not claim portability with them.
- Do not adopt integer-sample period timing. The project uses continuous phase precisely
  because quantized periods stair-step slow `F0` changes — a point [KLA80] itself notes.
- Do not adopt the 5 ms control-frame cadence as a requirement. The project keeps the
  line-segment contour model and evaluates it without mandatory frame quantization.
- Do not treat the paper's sign convention as verified. Re-derive from the pole form
  (`r = exp(−πB/fs)`, `θ = 2πF/fs`) before trusting the coefficient signs, and make the
  analytic test compute its expectation by that independent route.

**Feeds.** PR 1.1, 1.2, 1.5 — resonator, cascade, coefficient updates, analytic suite.

### 1.2 Linear-prediction checks

**Pinpoint.** p. 985, discussion of spectral and linear-prediction checks on synthesized
output.

**Extract.** That analysis of a synthesized signal can produce extra or missing
quasi-formants relative to the poles that generated it — from a source that had every
reason to report otherwise.

**Do not infer.**

- Do not treat a recovered peak or an LPC root as pole ground truth. `F1..F5` correctness
  is defined as pole *angle*, never as FFT peak location or LPC root position.
- Do not treat this passage as a licence to adjust poles so the analyzer agrees. That is
  the Gate 3 stop condition "formants altered to make an analyzer report the requested
  values."

**Feeds.** The whole validation model: the parameter-to-measurement contract matrix,
identifiability labels, and the existence of `inconclusive`.

---

## 2. Klatt & Klatt 1990 [KK90] — source model

### 2.1 Pulse, taps, and flutter

**Pinpoint.** pp. 838–839, Figs. 10–11 and Eq. (1).

**Extract.**

- The KLGLOTT88 open-phase polynomial flow pulse: the cubic family and the open-phase /
  closed-phase structure over a period.
- The source-tap organization: where radiation, tilt, and gains sit relative to the pulse,
  and that radiation is folded into the sources rather than applied at the output.
- The meaning of the public parameters `OQ`, `TL`, aspiration, and `FL`.
- The three-sine flutter formula, exactly, including the 12.7 / 7.1 / 4.7 Hz components
  and the `FL/50` and `F0/100` scalings.

**Do not infer.**

- Do not transcribe the pulse in its `a t² − b t³` absolute-time form. In that form the
  coefficients carry amplitude, period, and open quotient at once, which is exactly the
  coupling the project removes. Use the project-owned unit-peak normalization
  `u(x) = (27/4)(x² − x³)` and its derivation in `PROVENANCE.md` §3. The 27/4 is derived
  here, not read there.
- Do not infer the project's tap *order* from the figures. The order is frozen by ADR-004
  and is the project's decision.
- Do not infer a radiation normalization constant. [KK90] establishes that radiation is
  folded into the source and that the differentiated periodic source falls at roughly
  6 dB/octave. The unit-magnitude-at-1-kHz normalization is a project convention
  (`PROVENANCE.md` §4) and is **not** a historical compatibility claim.
- Do not infer a shimmer model. KLSYN88 modeled flutter and did **not** model shimmer.
  The project's shimmer is a modern extension with its own definition.
- Do not treat flutter as jitter. It is deterministic modulation, consumes no PRNG stream,
  and is validated against the formula and its modulation lines.

**Feeds.** PR 2.3, 2.4, 2.5 — pulse, radiation, tilt, voicing gain, flutter.

### 2.2 Operational interpretation of OQ, tilt, and aspiration

**Pinpoint.** pp. 844–846.

**Extract.**

- That `TL` is *additional spectral attenuation in dB at 3 kHz*, not an unconstrained
  dB/octave slope. This is the single most-often-corrupted control in Klatt-derived
  implementations and the reason the public parameter is named `tilt_db_at_3khz`.
- The acoustic role of open quotient, and its relation to low-harmonic balance.
- How aspiration behaves in matching work, and the confounds between source and tract that
  appear when parameters are recovered from output.

**Do not infer.**

- Do not infer the realizing filter for tilt. The unity-DC one-pole low-pass and the
  closed-form solution for its coefficient are the project's (`PROVENANCE.md` §5).
  `tilt_db_at_3khz = 0` bypassing the filter exactly is likewise the project's rule.
- Do not infer that open quotient is recoverable from the output waveform. [KK90] is
  explicit about the difficulty of determining it directly. `H1−H2` and similar harmonic
  measures are **proxies**, labeled as such, and no blind OQ equality claim is made.
- Do not infer a relation between aspiration gain and output HNR. Aspiration gain is a
  source gain; HNR is an outcome that depends on source shape, tilt, `F0`, the cascade,
  the analysis band, and the estimator. Calibrating aspiration against an HNR estimator is
  a Gate 2 stop condition.
- Capture the source/tract confounds described here in the validation notes rather than
  resolving them by choosing an interpretation.

**Feeds.** PR 2.4 (tilt, aspiration), PR 4.7 (residual tilt estimator), the identifiability
labels in the report schema, and the limitations section of the release report.

---

## 3. Makhoul 1975 [MAK75] — linear prediction

**Pinpoint.** Sections II–IV and VI.

**Extract.** The all-pole model and its speech-production motivation; the prediction-error
formulation; the interpretation of predictor roots as poles, with frequency and bandwidth
read from angle and radius; stability conditions; the model-order cautions in VI —
specifically what too low and too high an order each do to the recovered poles.

**Do not infer.**

- Do not infer a production-ready formant *tracker*. [MAK75] gives the model, not a
  candidate-filtering policy, not a ceiling-selection rule, and not a time-continuity
  scheme. Those are the project's, and their parameters are versioned
  (`PROVENANCE.md` §9.3).
- Do not infer that root bandwidth from an LPC fit is the renderer's pole bandwidth. They
  are distinct quantities and the analyzer keeps four such quantities separate.
- Do not infer a single correct model order. The project fits a candidate grid of orders
  and selects target-blind.

**Feeds.** PR 4.6 — Burg LPC, root extraction, candidate filtering, DP tracker.

---

## 4. de Cheveigné & Kawahara 2002 [YIN02] — `F0`

**Pinpoint.** The sections defining the difference function, the cumulative mean normalized
difference function, absolute-threshold candidate selection, and parabolic interpolation
of the lag minimum.

**Extract.** Each stage as a separate computation, in order, with its purpose: why the
cumulative mean normalization exists, what the absolute threshold does to the candidate
set, and what parabolic interpolation buys in lag resolution.

**Implementation obligation from this entry.** Implement each stage separately and fixture
its **intermediate arrays**. A YIN implementation that is only tested end-to-end tells you
that `F0` is wrong but not which stage broke, and the stages fail in characteristically
different ways.

**Do not infer.**

- Do not infer jitter or shimmer definitions. [YIN02] defines neither.
- Do not infer accuracy on pathological, strongly aperiodic, or very short signals.
  Octave behavior is a project test obligation with its own stress fixtures, not an
  inherited property.
- Do not infer the continuity pass, the secondary-estimator disagreement check, or the
  confidence model. Those are the project's (`PROVENANCE.md` §9.1).
- Do not infer the frame length, hop, or search range. Those come from the profile and are
  never target-specific.

**Feeds.** PR 4.2 — YIN `F0` with continuity pass and per-frame confidence.

---

## 5. Boersma 1993 [BOE93] — periodicity and HNR

**Pinpoint.** p. 98, Eqs. (2)–(4); p. 104, algorithm and window guidance.

**Extract.** The normalized-autocorrelation periodicity measure and the correction that
makes it comparable across frames; the conversion from the normalized value `R0` at the
selected pitch lag to a harmonics-to-noise ratio; and — from p. 104 — the consequences of
window length for what the measure can resolve.

**Do not infer.**

- Do not infer an edge policy. What happens as `R0 → 1`, at `R0 ≤ 0`, and for `R0 > 1` by
  more than floating-point tolerance is specified by the project (`PROVENANCE.md` §9.2),
  and it is where a careless implementation fabricates numbers. `R0 ≤ 0` is
  low-confidence or `inconclusive`, never a very-low finite HNR.
- Do not infer that HNR is settings-independent. It depends on frame, hop, band or
  prefilter, lag selection, unvoiced-frame treatment, and aggregation. All of these are
  reported.
- Do not compare a broadband stem-energy ratio against a band-limited blind estimate. The
  white-box reference HNR matches band, window, and interval to the blind report, or it
  measures something else.

**Feeds.** PR 4.5 — Boersma lag-domain HNR with explicit edge policy.

---

## 6. Pinto & Titze 1990 [PT90] — perturbation definitions

**Pinpoint.** The definitions and the unification framework for period and amplitude
perturbation.

**Extract.** That "jitter" and "shimmer" name families of measures, not single quantities;
how the members differ in their baseline and trend removal; and therefore that a
perturbation number without a stated metric, window, and detrending rule is not
interpretable.

**Obligation from this entry.** Freeze, before any comparison is made, exactly which local
metric is public and exactly what baseline or trend is removed before comparison. The
project's answer: Praat's *local* jitter and *local* shimmer as the public metrics
(§9 below), evaluated over complete cycles in the declared realization region, with strict
conformance limited to stationary or explicitly detrended profiles.

**Do not infer.**

- Do not infer that two implementations of "the same" measure agree. [BKG96] is the
  evidence that they do not; it is why the report carries the estimator identity and the
  exact metric name beside every value.
- Do not infer a generation procedure. [PT90] defines measures. Producing a finite
  rendered sequence that attains a requested value exactly is a numerical problem the
  project owns (`PROVENANCE.md` §7.2).

**Related, shorter reads.** [TIT94] for acquisition and interpretation discipline — note
that clinical standards do not transfer automatically to synthetic-render conformance.
[BOE09] for why cycle boundaries are extracted by waveform matching rather than peak
picking; it is a short article and does not remove the need for the project's own cycle
tests.

**Feeds.** PR 2.6 (jitter/shimmer solvers), PR 4.3–4.4 (cycle boundaries, blind
estimators).

---

## 7. Formant measurement error: [VT02], [SNW16], [CWS19], [ALK12]

**Pinpoint.** The methods and error analyses for synthetic and steady-state vowels in each.

**Extract.** The *structure* of formant measurement error, which is the point of reading
all four:

- [VT02] — errors are systematic, not random, and depend on analysis conditions.
- [SNW16] — evidence from synthetic vowels with known formants; error grows with `F0` and
  with close formant spacing.
- [CWS19] — `F0`-induced bias does not merely add noise, it biases apparent *variability*,
  so a low-variance result can be a strongly biased one.
- [ALK12] — high-pitched vowels are a distinct regime; weighted linear prediction with
  attenuated main excitation is one response to it. This motivates the project's boundary
  profiles.

Use these to design the calibration factors and the held-out splits: sweep across `F0`,
harmonic sampling, formant spacing, bandwidth, and analysis settings, because those are
the axes along which the error is organized.

**Do not infer.**

- **Do not copy their observed error magnitudes as this project's tolerances.** This is
  the single most consequential misuse available in this packet. Tolerances come from this
  project's own Gate 5 sweeps over this project's renderer and estimators
  (`DECISIONS.md` D-027).
- Do not infer that the best-performing method in any of these papers must be the MVP
  baseline. Burg LPC is the baseline; the comparisons inform the error maps.
- Do not infer that WLP-AME is required. It is a candidate post-MVP analyzer option.
- Do not infer that all observed formant variance is measurement error [CWS19's own
  caution].

**Feeds.** Gate 5 sweep design, calibration maps, safe-domain definition, boundary
profiles.

---

## 8. Kreiman, Antoñanzas-Barroso & Gerratt 2010 [KAG10] — nearest prior art

**Pinpoint.** The system architecture and the analysis-by-synthesis workflow.

**Extract.** How an integrated system combines voice analysis, inverse filtering, formant
synthesis, and analysis-by-synthesis matching — and where its boundaries lie. This is the
closest methodological prior art and the project's positioning claim has to survive
contact with it.

**Obligation from this entry.** Record the overlap honestly, then state the difference that
is actually load-bearing: target-blind conformance, independently owned estimators,
versioned numerical contracts, published calibration evidence, and reusable fixtures. The
project's claim is an engineering contract, not a novelty claim about formant synthesis.

**Do not infer.**

- Do not infer that [KAG10] establishes a target-blind conformance benchmark, an
  independent estimator package, or the numerical release thresholds used here. It does
  not, and that gap is the project's contribution.
- Do not infer that analysis-by-synthesis matching quality is evidence of parameter
  recovery. Matching is an optimization; conformance is a measurement.

**Feeds.** README positioning, the release report's prior-art section, the claim boundary.

---

## 9. Praat manual pages — normative metric definitions

**Pinpoint.** [PRAAT-JITTER] "Voice 2. Jitter"; [PRAAT-SHIMMER] "Voice 3. Shimmer";
[PRAAT-HNR] "Sound: To Harmonicity (ac)..." and "Harmonicity"; [PRAAT-FORMANT] "Sound: To
Formant (burg)...".

**Extract.** The local jitter and local shimmer formulas, which the project adopts verbatim
as its public metrics; the practical HNR definitions and their link to [BOE93]; and, from
the Burg page, documented practical behavior — resampling to twice the ceiling,
pre-emphasis, windowing, and what a formant ceiling means.

**Do not infer.**

- Do not infer implementation from documentation. These pages define metrics; they are not
  a specification of Praat's code, and Praat's code is not readable here
  (`CONTRIBUTING.md` §2.2).
- Do not infer sample-level agreement with Praat. Praat is a metric-level oracle at
  Gate 8, not a sample-exact reference for a different model.
- Do not infer that adopting Praat's jitter formula makes our numbers interchangeable with
  Praat's jitter *output*. The formula is shared; the cycle extraction that feeds it is
  not.

**Feeds.** PR 2.6, PR 4.4, PR 4.6, and the metric names in the report schema.

---

## 10. Prior art read for positioning only

[WEE09] and [PRAAT-KG] for KlattGrid's time-based parameter control and tier organization;
[ESPEAK], [ESPEAK-KLATT], [KLATT-SYN] for what exists in the open-source landscape.

**Extract.** What each system establishes, and why it does not eliminate this project.
Nothing more.

**Do not infer.** These are **not approved clean-room implementation inputs** for the core
renderer or analyzer before the first model version and tests are frozen. Read the papers
and manuals; do not read the source. [WEE09] and [PRAAT-KG] additionally inform
external-oracle design at Gate 8 — as a description of what the oracle *is*, not of how to
build ours.

---

## 11. Out of scope for v1, listed so it is not read as a gap

[FLL85] — the LF four-parameter glottal flow model, including the finite return phase. It
is the reference for a **post-MVP** source model and is deliberately outside MVP scope. Do
not implement from it; do not let it influence the KLGLOTT88-derived pulse.

---

## 12. Reading not from §17: the PRNG

[XOSHIRO] — Blackman & Vigna, `xoshiro256**`.

**Extract.** The state-update and output-scrambling algorithm, from the published
description.

**Do not infer.** Do not transcribe the authors' reference C code, even though it is
public domain and copying it would carry no licence risk. The project publishes its own
test vectors, and vectors generated by transcribed code verify nothing. The stream
derivation, seeding, endianness, all-zero-state remapping, sample mapping, and variance
normalization are all project conventions (`PROVENANCE.md` §8) and appear in no source.

**Feeds.** PR 2.1 — named-stream PRNG with SHA-256 derivation and test vectors.

---

## 13. Coverage map

Every normative element of `cascade-klatt-v1`, and what it traces to. An element with no
reading is a project-owned derivation or convention and must be justified in
`PROVENANCE.md` rather than by citation.

| Model element | Reading | Provenance class |
|---|---|---|
| Resonator coefficients, cascade | §1.1 [KLA80] | CITED |
| Pole form used by tests | §1.1, re-derived | DERIVED |
| Peaks ≠ poles | §1.2 [KLA80] | CITED |
| Glottal pulse family, open/closed structure | §2.1 [KK90] | CITED |
| Unit-peak normalization, 27/4 | — | DERIVED |
| Radiation folded into source | §2.1 [KK90] | CITED |
| 1 kHz radiation normalization | — | CONVENTION |
| Tilt as dB at 3 kHz | §2.2 [KK90] | CITED |
| One-pole tilt filter and its closed-form coefficient | — | DERIVED / CONVENTION |
| Three-sine flutter | §2.1 [KK90] | CITED |
| Local jitter / local shimmer metrics | §9 [PRAAT-JITTER; PRAAT-SHIMMER] | CITED |
| Need for a stated baseline and detrending rule | §6 [PT90] | CITED |
| Finite-sequence exact targeting, centering, renormalization, region, fixed point | — | DERIVED / CONVENTION |
| Waveform-matched cycle extraction | §6 [BOE09] | CITED |
| PRNG algorithm | §12 [XOSHIRO] | CITED |
| Stream derivation, seeding, mapping, variance | — | CONVENTION |
| Oversampling factors, decimator design | — | CONVENTION (ADR-003) |
| Tap order | — | CONVENTION (ADR-004) |
| Trajectory semantics, per-cycle latching | — | CONVENTION |
| YIN stages | §4 [YIN02] | CITED |
| YIN continuity, confidence, settings | — | CONVENTION |
| HNR from normalized autocorrelation | §5 [BOE93] | CITED |
| HNR edge policy | — | CONVENTION |
| All-pole model, root conversion | §3 [MAK75] | CITED |
| Burg candidate grid, tracking, confidence | §9 [PRAAT-FORMANT] as practice | CONVENTION |
| Error structure motivating calibration maps | §7 [VT02; SNW16; CWS19; ALK12] | CITED |
| Numeric tolerances | — | **Gate 5 sweeps only** |

---

## 14. Open items

- **O-005** — edition-specific page offsets for [KLA80] and [KK90] confirmed against the
  copies actually used. Until closed, treat the page numbers above as journal pagination
  and verify the equation numbers before relying on them.
- No pinpoint is yet recorded for the KLSYN88 aspiration *level* conventions, because the
  project deliberately does not adopt them (§1.1, historical dB tables). If a historical
  compatibility adapter is ever built, it needs its own reading packet and its own
  provenance record — it is not covered by this one.
