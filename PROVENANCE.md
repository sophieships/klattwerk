# PROVENANCE

Where every algorithm, equation, test vector, and parameter convention in klattwerk came
from. Each entry is classified as one of:

- **[CITED]** — taken from a published source, with a pinpoint. The equation is used as
  published; the code implementing it is written from the equation, not transcribed.
- **[DERIVED]** — project-owned derivation. The constraints come from the literature; the
  closed form does not appear in the cited work in this shape and was worked out here.
- **[CONVENTION]** — a choice this project made. No source mandates it. It is frozen by
  `model_version` and may be changed only by a new model identifier.

Anything not classified here is not yet frozen. If you are implementing something and
cannot find it below, that is a Gate-0 gap — raise it, do not guess.

Reference keys ([KLA80], [KK90], …) resolve in [§10, References](#10-references).
Location pinpoints for reading are in `specs/reading-packet-v1.md`.

---

## 1. Clean-room position

**No code was copied, transcribed, paraphrased from source, or machine-translated from
Praat, KlattGrid, eSpeak NG, the eSpeak NG Klatt lineage, KLSYN, KLSYN88, DECtalk,
`chdh/klatt-syn`, the UCLA voice synthesizer, or any other Klatt-family implementation.**

The renderer is implemented from published equations, public manuals, and the
project-owned derivations recorded in this file. Prior implementations appear in this
project in exactly two roles:

1. **Prior-art positioning** — establishing what already exists and what this project adds
   ([KLA80; KK90; KAG10; WEE09; PRAAT-KG; ESPEAK; ESPEAK-KLATT; KLATT-SYN]). This is a
   literature claim, not an implementation input.
2. **Future external oracles** — a pinned Praat/KlattGrid build is run as a released
   binary through its documented interface at Gate 8, and its *metric outputs* are
   compared against ours. Praat is not a runtime dependency and its source is not read by
   core implementers.

Praat *manual pages* are a different thing from Praat *source*. The manuals are public
documentation of metric definitions and are approved reading — they are the normative
source for the public local jitter and local shimmer formulas (§5, §6). Reading
`Voice_2__Jitter.html` is approved; reading `Sound.cpp` is not, for anyone implementing
the renderer or the analyzer before the first model version and tests are frozen.

The prohibition, its scope, and the point at which it lifts are stated operationally in
`CONTRIBUTING.md` §2. This is an engineering discipline that controls correlated defects
and documents independent authorship. It is not a legal opinion and the project does not
present it as one.

**Correlated-defect control.** Both the renderer and the analyzer are Python (ADR-001), so
language separation is unavailable as an independence mechanism. Independence is enforced
structurally instead: the analyzer distribution may not import renderer code, analyzer
authors do not read `src/klattwerk/model/`, and every estimator is benchmarked against
signals the renderer did not generate. See `CONTRIBUTING.md` §3.

---

## 2. Resonator coefficient form

**[CITED]** [KLA80] pp. 973–974, Eqs. (1)–(3).

For formant frequency `F` (Hz), bandwidth `B` (Hz), and sample period `T_s = 1/fs`:

```text
C   = −exp(−2π B T_s)
B_c =  2 exp(−π B T_s) cos(2π F T_s)
A   =  1 − B_c − C

y[n] = A x[n] + B_c y[n−1] + C y[n−2]
```

What is taken from [KLA80]: the difference-equation form, the coefficient definitions, and
the cascade organization of second-order sections.

What is **not** taken from [KLA80]: the historical amplitude tables, the integer-sample
period timing, and the 5 ms control-frame quantization. Those are historical
implementation semantics and are explicitly replaced (§4.2 and §4.3 of the source
specification; see `THIRD_PARTY.md` for why historical dB tables are not exposed).

**[DERIVED]** The equivalent pole form used by tests:

```text
r = exp(−π B / fs)
θ = 2π F / fs
poles = r e^{±jθ}
```

This follows from factoring `1 − B_c z⁻¹ − C z⁻²` and is trivial, but it is written out
here because the analytic test suite computes poles by this route **without calling the
production coefficient function**. A test that reuses the implementation's own coefficient
code cannot detect a sign error in it.

**[DERIVED]** For a single section, the squared magnitude of the denominator on the unit
circle is a quadratic in `x = cos(ω)`. Factoring it using the conjugate poles gives
`(1 + r² − 2rx cos θ)² − 4r²(1 − x²) sin² θ`. The response peak minimizes that quadratic
at `x = (1 + r²) cos θ / (2r)`, clipped to `[-1, 1]`. The MVP oracle compares the measured
peak with this prediction in Hz at the endpoints and midpoint of each F1–F5 lab control
range, crossed with the endpoints and midpoint of its bandwidth range.

**[CONVENTION]** `A = 1 − B_c − C` normalizes each section to unity gain at DC for fixed
parameters. Sections are applied in ascending formant order. Neither is forced by [KLA80];
both are frozen in `cascade-klatt-v1`.

**[DERIVED]** For fixed formants, evaluate each conjugate pole pair on the unit circle
with `u = exp(−j 2π f / fs)` and `D_k(u) = (1 − p_k u)(1 − conj(p_k) u)`.
DC normalization gives `H_k = D_k(1) / D_k(u)`. The series response is
`H_cascade = ∏_k H_k`. The lab engine's first difference has response
`H_rad = 1 − u`, so the radiated cascade has response `H_rad H_cascade`.

The lab filter oracle compares these complex responses against FFTs of unit impulse
outputs for a five-formant vowel at 44.1 and 48 kHz. The complex comparison checks
complex gain across the grid from DC through Nyquist, covering the DC zero of the
first-difference radiation filter as well as formant peaks, valleys, and nonzero-bin
phase. The parallel frication branch falls outside the MVP scope
(`specs/charter-v1.md`, §4.2).

**Explicit non-inference.** A cascade magnitude peak is not guaranteed to fall at the pole
frequency of the section that produced it. [KLA80] p. 985 discusses linear-prediction
checks producing extra or missing quasi-formants. Correctness of `F1..F5` is defined as
pole angle, never as FFT peak location.

---

## 3. Normalized glottal pulse and the 27/4 factor

**[DERIVED]** — project-owned, related to but not transcribed from [KK90] pp. 838–839,
Eq. (1) and Figs. 10–11.

[KK90] describes the KLGLOTT88 open-phase flow pulse in absolute time:

```text
U_g(t) = a t² − b t³,   0 ≤ t ≤ T_o
U_g(t) = 0,             T_o < t < T
```

with period `T` and open time `T_o = OQ × T`. In that form the coefficients `a` and `b`
carry amplitude, period, and open-quotient information simultaneously. That coupling is
the problem: changing `OQ` or `F0` would silently change pulse amplitude, and the project
requires amplitude semantics (voicing gain, per-cycle shimmer) to be separable from timing
semantics.

The project therefore reparameterizes to normalized open-phase position `x = phase / OQ`
and solves for a unit-peak pulse. Let `u(x) = k(x² − x³)` on `0 ≤ x ≤ 1`.

Derivation of `k`:

```text
u'(x)  = k(2x − 3x²) = k x (2 − 3x)
u'(x)  = 0  at  x = 0  and  x = 2/3
u(2/3) = k(4/9 − 8/27) = k(12/27 − 8/27) = 4k/27
4k/27  = 1   ⟹   k = 27/4
```

giving the frozen form:

```text
u(x) = (27/4)(x² − x³),  0 ≤ x ≤ 1
u(x) = 0,                otherwise
```

Properties that the derivation fixes and that tests assert directly:

| Property | Value | Why it matters |
|---|---|---|
| `u(0)` | 0 | flow starts at zero at glottal opening |
| `u'(0)` | 0 | opening is smooth; no discontinuity at onset |
| peak location | `x = 2/3` | frozen; Gate 2 asserts peak at 2/3 of the open phase |
| peak value | exactly 1 | amplitude is carried by gain, not by shape |
| `u(1)` | 0 | flow returns to zero at closure |
| `u'(1)` | `−27/4` | closure is abrupt in slope — this discontinuity is the excitation |

The 27/4 factor is a consequence of the unit-peak constraint on this cubic, nothing more.
It is not a value read out of [KK90]. What [KK90] supplies is the *choice of polynomial
family* and the open-phase/closed-phase structure; the normalization is this project's.

**[CONVENTION]** `open_quotient` is latched at cycle start and held for that cycle. A
mid-cycle trajectory change must not be able to redefine whether the glottis is already
open. Per-cycle shimmer gain and the global voicing gain are applied to `u(x)` after
normalization, in the tap order frozen by ADR-004.

---

## 4. Radiation normalization and the 1 kHz reference

**[CITED]** [KK90] — the organizational decision to fold the radiation characteristic into
the source, so the differentiated periodic source falls at roughly 6 dB/octave while the
aspiration source stays approximately flat over the range of interest.

**[DERIVED]** The normalization constant. Applying a first difference `R(z) = g_r(1 − z⁻¹)`
to the flow pulse:

```text
|1 − e^{−jω}| = 2 sin(ω/2),   ω = 2π f / fs_os
```

Requiring unit magnitude at reference frequency `f_ref`:

```text
g_r = 1 / (2 sin(π f_ref / fs_os))
```

With `f_ref = 1000 Hz`, the discrete-time differentiator has magnitude exactly 1 at 1 kHz
at every supported oversampling rate, to floating-point error.

**[CONVENTION] — and this one needs saying plainly: the 1 kHz reference is a choice this
project made. It is not a historical compatibility claim.** No cited source specifies
1 kHz as the radiation normalization point. It was chosen because it sits inside the
band where formant energy matters, is far from both DC and Nyquist at every supported
rate, and makes the constant independent of the oversampling factor in a way an
implementer can check by hand. Any comparison against KLSYN88, Praat, or another
implementation must account for a possibly different (and possibly unstated) normalization
point before concluding that levels disagree.

**Failure mode this section exists to prevent.** The radiation filter is applied exactly
once, on the periodic path only. Applying it twice adds an unintended second
6 dB/octave rise and is a known, easy, silent error. The aspiration path never sees it.

---

## 5. Spectral tilt as attenuation at 3 kHz

**[CITED]** [KK90] pp. 838–839 and 844–846. KLSYN88's `TL` is defined as *extra spectral
attenuation in dB at 3 kHz*, not as an unconstrained dB/octave slope. The public control
`tilt_db_at_3khz` keeps that semantics.

**[CONVENTION]** The realizing filter is a unity-DC one-pole low-pass:

```text
H_tilt(z) = (1 − a) / (1 − a z⁻¹),   0 ≤ a < 1
```

[KK90] does not mandate this particular realization; the project selects it and freezes it
in `cascade-klatt-v1`. Only the periodic stem passes through it. The aspiration stem does
not.

**[DERIVED]** Solving for `a`. Let `ω₃ = 2π · 3000 / fs_os` and `g = 10^(−TL/20)`, the
required magnitude at 3 kHz. From `|H(e^{jω})|² = (1−a)² / (1 − 2a cos ω + a²)`:

```text
(1 − a)² = g² (1 − 2a cos ω₃ + a²)

a²(1 − g²) − 2a(1 − g² cos ω₃) + (1 − g²) = 0

a = [ (1 − g² cos ω₃) − sqrt( (1 − g² cos ω₃)² − (1 − g²)² ) ] / (1 − g²)
```

The minus branch is the root in `[0, 1)`; the plus branch exceeds 1 and is unstable. The
quadratic is degenerate at `g = 1` (`TL = 0`), which is exactly why:

**[CONVENTION]** `tilt_db_at_3khz = 0` MUST bypass the filter entirely rather than
evaluate the closed form at its singular point. Monotone bisection on `a` is an accepted
alternative solver; both must agree to the Section 11 analytic threshold.

**Explicit non-inference.** The transfer-function attenuation at 3 kHz is the strict
renderer target. A harmonic-envelope or inverse-filtered residual estimate of tilt from
the final waveform is a *different, estimator-dependent quantity* and is reported as
`conditional`. Never present one as a measurement of the other.

---

## 6. Klatt three-sine flutter

**[CITED]** [KK90] pp. 838–839. Used as published:

```text
Δf0(t) = (FL / 50) × (F0(t) / 100)
         × [ sin(2π · 12.7 t) + sin(2π · 7.1 t) + sin(2π · 4.7 t) ]   Hz
```

where `FL` is `flutter_amount_pct`. The three modulation frequencies (12.7, 7.1, 4.7 Hz),
the `FL/50` scaling, and the `F0/100` scaling are all from the source and are not
adjustable.

**[CONVENTION]** Flutter is deterministic and takes no PRNG stream. It is not jitter and
must not be validated as jitter: the tests assert time-domain agreement with the formula,
spectral lines at 4.7/7.1/12.7 Hz in the detrended `F0` modulation, linear scaling in both
`FL` and baseline `F0`, and invariance under changes to the jitter seed.

---

## 7. Local jitter and local shimmer

### 7.1 Metric definitions

**[CITED]** [PRAAT-JITTER] — the public local jitter metric, used verbatim:

```text
J_local = 100 × mean(|T_k − T_{k−1}|) / mean(T_k)
```

**[CITED]** [PRAAT-SHIMMER] — the public local shimmer metric, used verbatim:

```text
S_local = 100 × mean(|A_k − A_{k−1}|) / mean(A_k)
```

**[CITED]** [PT90] — the requirement that a perturbation measure is meaningless without a
stated baseline/detrending rule, and the unification framework that makes "local" one
member of a family rather than a self-evident term. [BKG96] is the evidence that different
voice-analysis systems produce materially different perturbation numbers for the same
signal; it is why the schema carries the estimator identity and the exact metric name
alongside every reported value. [BOE09] is the reason cycle boundaries are found by
waveform matching rather than peak picking.

**Explicit non-inference.** Praat's manual defines the *metric*. It does not define this
project's *generation* procedure, and none of these sources sanction any particular way of
synthesizing a sequence that attains a requested value.

### 7.2 Generation procedures

**[DERIVED]** — project-owned. The literature defines what jitter *is*; producing a finite
rendered sequence that hits a requested value exactly is a numerical problem this project
solves and owns.

Jitter, for a stationary baseline `F0`:

1. Draw a deterministic finite sequence `z_k` from the configured distribution.
2. Center the realized finite sequence: `z_k ← z_k − mean(z)`. Do not rely on the
   distribution's expectation being zero — the *rendered* sequence must have zero mean.
3. Form period multipliers `m_k = 1 + s z_k`; centering makes `mean(m_k) = 1`.
4. Reject or narrow the search interval if `s` would violate the configured maximum period
   deviation or positivity. **Individual multipliers are never clipped**: clipping changes
   the very metric being targeted, converting an exact target into a silent approximation.
5. Bisect on `s` until the finite sequence attains the requested `J_local`.
6. Apply `m_k` to the continuous-phase scheduler; record intended periods before sample
   generation.

Shimmer:

1. Draw and center `z_k` as above.
2. Form positive raw multipliers `q_raw,k = exp(s z_k)`.
3. Renormalize *at every trial* `s`: `q_k = q_raw,k / mean(q_raw)`, so the finite sequence
   is exactly mean-one and shimmer cannot shift the requested mean voicing gain.
4. Solve for `s` under the maximum amplitude deviation. No post-solve clipping.
5. Latch `q_k` at cycle start; apply to the whole normalized pulse for that cycle.

**[CONVENTION]** The realization region, the cycle-count fixed point, and the resolution
order:

- The target is evaluated over complete cycles in `perturbation_realization_region`, which
  in `klattwerk.voice/v1` is the logical post-trim interval `[0, duration_s]`. Decimator
  padding and any partial final cycle are guard material, excluded from the metric.
- The complete-cycle count `N` is found by fixed-point iteration (estimate `N` from the
  no-jitter schedule → generate/center `N` values → solve → reschedule → repeat until `N`
  is stable). Non-convergence is a structured error, never a silently reduced target.
- Jitter resolves before shimmer, because jitter determines the event count.
- Nonzero jitter or shimmer requires at least two complete target cycles.
- Exact finite-region targeting is **render-global by design**: extending `duration_s` may
  change earlier multipliers after recentering and re-solving. `cascade-klatt-v1` promises
  named-stream independence and aspiration-prefix stability; it does **not** promise
  streaming-prefix stability for jitter or shimmer.

**[CONVENTION]** Shimmer is a modern extension, not a historical control. KLSYN88 modeled
flutter but did not model shimmer [KK90]. Anyone comparing against KLSYN88 should expect
no counterpart.

**Prohibited implementation.** Jitter is never produced by resampling or shifting rendered
samples after waveform generation. That mixes timing perturbation with spectral distortion
and produces resampling artifacts that the analyzer would read as noise.

---

## 8. PRNG and named-stream derivation

**[CITED]** [XOSHIRO] — the `xoshiro256**` algorithm (Blackman & Vigna). Selected at
Gate 0 by ADR-002.

**[CONVENTION]** The implementation is written from the published algorithm description.
The authors' reference C code is in the public domain (CC0) and could have been copied
without licence risk; it was not, because the project publishes its own test vectors and a
transcribed implementation would make those vectors circular. `xoshiro256**` is also not
Klatt-family prior art, so the clean-room boundary in §1 does not reach it either way.

**[CONVENTION]** Stream derivation — project-owned, no source:

```text
state_bytes = SHA-256(
  UTF8("klattwerk-rng-stream-v1\0")
  || U64_LE(user_seed)
  || UTF8("\0")
  || UTF8(stream_name)
)
```

Frozen details, all of which change the output if changed and therefore all of which
belong to `model-v1`:

- Domain-separation string is `klattwerk-rng-stream-v1`. **The source specification wrote
  `twerk-rng-stream-v1`.** The codename was retired at Gate 0 (ADR-005) and the string was
  renamed with it. This is a deliberate, recorded deviation from the source specification:
  every derived stream state differs from what the specification's literal string would
  produce. Anyone reproducing numbers from spec v0.2 must use the new string.
- Reserved stream names: `aspiration`, `jitter`, `shimmer`. Adding a stochastic component
  requires a **new** reserved name — never reuse of an existing stream.
- The 256-bit digest is consumed directly as the 256-bit state. State-loading endianness
  is frozen in `model-v1`.
- An all-zero state (unreachable in practice, but `xoshiro256**` is absorbing there) is
  deterministically remapped by setting the least-significant state bit.

**[CONVENTION]** Sample mapping and variance: 53 random bits map to a uniform variate on
`[−1, 1)` by an exact documented integer-to-float formula, then multiply by `sqrt(3)` for
unit theoretical variance. No blockwise mean removal, no hidden RMS normalization.
Aspiration is generated **at the final output sample rate**, after the periodic path is
decimated, so its unit-variance contract is independent of oversampling factor and
decimator energy. An oversampled-aspiration variant would need a new post-decimation
variance convention, new test vectors, and a new model version.

**Test vectors are project-owned** and must be checked into the repository (PR 2,
commit 2.1). A standard-library or third-party RNG whose sequence can change with a
dependency version is not acceptable — that would make render reproducibility a function
of the lockfile.

**Explicit non-inference.** `aspiration_gain_db` is a source gain, not a target HNR.
Output HNR depends on the periodic source shape, tilt, `F0`, the cascade transfer
function, the analysis band, and the estimator [KK90; BOE93]. Calibrating aspiration
against an HNR estimator instead of against its gain contract is a Gate-2 stop condition.

---

## 9. Analyzer estimator bases

The analyzer is a separate distribution (`klattwerk-analysis`) with its own authors. These
entries record what each estimator is *grounded in*; they are not permission to import
renderer code.

### 9.1 `F0` — YIN

**[CITED]** [YIN02]. The difference function, the cumulative mean normalized difference
function, absolute-threshold candidate selection, and parabolic interpolation of the lag
minimum are used as published. Each stage is implemented separately with
intermediate-array fixtures so a defect can be localized to a stage.

**[CONVENTION]** Around that core: frame length `max(40 ms, 3.5 / f_min)` capped by the
profile; 5 ms hop; profile-defined (never target-specific) search range; a
dynamic-programming continuity pass to reject octave jumps; a secondary autocorrelation
estimate used only for disagreement detection. Frames become low-confidence when the two
estimators disagree beyond a profile threshold or when an octave-related candidate is
nearly as strong.

**Explicit non-inference.** [YIN02] does not define jitter or shimmer and does not
guarantee accuracy on pathological or strongly aperiodic signals. Octave behavior is a
project test obligation, not an inherited property.

### 9.2 HNR — Boersma normalized autocorrelation

**[CITED]** [BOE93] p. 98 Eqs. (2)–(4) and p. 104 algorithm/window guidance. With `R0` the
corrected normalized autocorrelation at the selected pitch lag:

```text
HNR_ac_db = 10 log10( R0 / (1 − R0) )
```

**[CONVENTION]** The edge policy, which [BOE93] does not specify and which determines
whether the analyzer fabricates numbers at the boundaries:

- `R0 → 1` is positive infinity internally; JSON output uses a documented finite cap plus
  an `is_capped` flag, or a structured nonfinite representation the report schema allows.
- `R0 ≤ 0` is low-confidence or `inconclusive` — **never** a fabricated very-low finite
  HNR.
- `R0 > 1` beyond documented floating-point tolerance is an estimator defect, not an
  input property.
- Roundoff-only excursions may be clamped to the valid interval and must increment a
  diagnostic counter.

**[CONVENTION]** The white-box reference HNR is an energy ratio of separately rendered
periodic and aspiration stems passed through *identical* filter schedules, with band,
window, and interval matched to the blind report. Comparing a broadband stem ratio against
a band-limited blind estimate is a category error.

### 9.3 Formants — Burg LPC

**[CITED]** [MAK75] Sections II–IV and VI — the all-pole speech model, the
prediction-error formulation, root interpretation, and the model-order cautions.
**[CITED]** [PRAAT-FORMANT] — as documentation of practical Burg-analysis behavior
(resampling to twice the ceiling, pre-emphasis, windowing, ceiling semantics). Manual, not
source.
`formants.py` also credits the lattice recursion to [BUR67], by way of [CHI78].

Root conversion, used as published:

```text
F = angle(p) × fs / (2π)
B = −fs × ln(|p|) / π
```

**[CONVENTION]** The candidate grid and selection policy, which no source prescribes:
ceilings 5.0/5.5/6.0/6.5/7.0 kHz as the sample rate permits; LPC orders 10/12/14; frame
lengths 25 and 40 ms; 5 ms hop; a small versioned set of pre-emphasis corners near 50 Hz.
Candidates are tracked through time by dynamic programming or globally optimized
assignment. Confidence is computed from persistence, spectral support, residual whiteness,
spacing, and stability across settings.

**The setting selection MUST be target-blind.** It may optimize self-consistency and
confidence. It may not select the setting whose answer is nearest the requested formants —
that is the single most effective way to manufacture a false pass in this project.

**[CITED]** [VT02; SNW16; CWS19; ALK12] — evidence that formant error is *systematic*
rather than random, structured by `F0`, harmonic sampling, formant spacing, bandwidth, and
analysis order. This is the entire reason the project publishes calibration maps instead
of one universal tolerance. **Their reported error magnitudes are not adopted as this
project's tolerances**; tolerances come from this project's own sweeps (Gate 5).

### 9.4 Bandwidth and residual tilt

**[CONVENTION]** Four distinct quantities are kept apart and separately labeled: pole
bandwidth (renderer parameter or LPC-root result), spectral-peak half-power width,
isolated-resonator bandwidth measured with a probe, and full-cascade apparent width. The
strict bandwidth test uses isolated and cascade broadband probes. Voiced-output bandwidths
are required only for lower formants in the safe profile; B4–B5 are diagnostic in MVP.

**[CONVENTION]** Residual-source tilt estimation (fit all-pole model → inverse filter →
exclude low-confidence and aspiration-dominated frames → sample harmonics or a smoothed
residual envelope → fit the same one-pole model the public parameter uses, without access
to its target) is labeled `conditional` and becomes `inconclusive` when formant confidence
is inadequate.

### 9.5 Open quotient from output

**[CITED]** [KK90] pp. 844–846 — the difficulty of determining open quotient directly, and
its acoustic effect on low-harmonic balance.

**[CONVENTION]** `open_quotient` is validated strictly from the pre-radiation source pulse
and cycle events. The blind analyzer may report corrected harmonic proxies such as
`H1−H2`, clearly labeled as proxies. **No blind OQ equality claim is made or required for
MVP acceptance.** The release report states this limitation rather than obscuring it.

---

## 10. References

Reproduced from §18 of the source specification.

### Primary scientific sources

**[KLA80]** D. H. Klatt, "Software for a cascade/parallel formant synthesizer," *JASA*,
vol. 67, no. 3, pp. 971–995, 1980. <https://doi.org/10.1121/1.383940>.
Core source for the historical synthesizer topology, digital resonators, control
parameters, and analysis/synthesis workflow.

**[KK90]** D. H. Klatt and L. C. Klatt, "Analysis, synthesis, and perception of voice
quality variations among female and male talkers," *JASA*, vol. 87, no. 2, pp. 820–857,
1990. <https://doi.org/10.1121/1.398894>.
Primary source for KLSYN88/KLGLOTT88, open quotient, additional tilt at 3 kHz, aspiration,
flutter, source/tract interactions, and the paper's voice-quality experiments.

**[MAK75]** J. Makhoul, "Linear prediction: A tutorial review," *Proc. IEEE*, vol. 63,
no. 4, pp. 561–580, 1975. <https://doi.org/10.1109/PROC.1975.9792>.
Foundational reference for all-pole speech modeling and linear prediction.

**[YIN02]** A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for
speech and music," *JASA*, vol. 111, no. 4, pp. 1917–1930, 2002.
<https://doi.org/10.1121/1.1458024>.
Primary reference for the blind `F0` estimator.

**[BOE93]** P. Boersma, "Accurate short-term analysis of the fundamental frequency and the
harmonics-to-noise ratio of a sampled sound," *Proc. Institute of Phonetic Sciences*,
vol. 17, pp. 97–110, 1993.
<https://www.fon.hum.uva.nl/paul/papers/Proceedings_1993.pdf>.
Lag-domain periodicity and HNR reference.

**[FLL85]** G. Fant, J. Liljencrants, and Q. Lin, "A four-parameter model of glottal
flow," *STL-QPSR*, vol. 26, no. 4, pp. 1–13, 1985.
<https://www.speech.kth.se/qpsr/1985/1985_26_4_001-013.pdf>.
Primary LF-model source; post-MVP source-model planning only.

**[PT90]** N. B. Pinto and I. R. Titze, "Unification of perturbation measures in speech
signals," *JASA*, vol. 87, no. 3, pp. 1278–1289, 1990.
<https://doi.org/10.1121/1.398803>.
Reference for rigorous perturbation-function and metric definitions.

**[TIT94]** I. R. Titze, "The G. Paul Moore Lecture: Toward standards in acoustic analysis
of voice," *Journal of Voice*, vol. 8, no. 1, pp. 1–7, 1994.
<https://doi.org/10.1016/S0892-1997(05)80313-3>.
Reference for standardization, acquisition, and interpretation discipline.

**[BKG96]** S. Bielamowicz, J. Kreiman, B. R. Gerratt, M. S. Dauer, and G. S. Berke,
"Comparison of voice analysis systems for perturbation measurement," *Journal of Speech
and Hearing Research*, vol. 39, no. 1, pp. 126–134, 1996.
<https://doi.org/10.1044/jshr.3901.126>.
Evidence that software systems produce materially different perturbation results.

**[BOE09]** P. Boersma, "Should jitter be measured by peak picking or by waveform
matching?" *Folia Phoniatrica et Logopaedica*, vol. 61, no. 5, pp. 305–308, 2009.
<https://doi.org/10.1159/000245159>.
Motivation for waveform-matching cycle extraction instead of naive peak picking.

**[VT02]** G. K. Vallabha and B. Tuller, "Systematic errors in the formant analysis of
steady-state vowels," *Speech Communication*, vol. 38, nos. 1–2, pp. 141–160, 2002.
<https://doi.org/10.1016/S0167-6393(01)00049-8>.
Primary evidence that formant errors are structured by source and analysis conditions.

**[SNW16]** C. H. Shadle, H. Nam, and D. H. Whalen, "Comparing measurement errors for
formants in synthetic and natural vowels," *JASA*, vol. 139, no. 2, pp. 713–727, 2016.
<https://doi.org/10.1121/1.4940665>.
Known-formant synthetic-vowel evaluation; `F0`/spacing-related measurement error.

**[CWS19]** W.-R. Chen, D. H. Whalen, and C. H. Shadle, "F0-induced formant measurement
errors result in biased variabilities," *JASA*, vol. 145, no. 5, pp. EL360–EL366, 2019.
<https://doi.org/10.1121/1.5103195>.
Harmonic-sampling-induced formant bias and its effect on apparent variability.

**[ALK12]** P. Alku, J. Pohjalainen, M. Vainio, A.-M. Laukkanen, and B. H. Story,
"Improved formant frequency estimation from high-pitched vowels by downgrading the
contribution of the glottal source with weighted linear prediction," *Proc. Interspeech
2012*, pp. 1612–1615, 2012. <https://doi.org/10.21437/Interspeech.2012-443>.
High-pitched-formant estimation and synthetic-known-ground-truth methodology.

**[KAG10]** J. Kreiman, N. Antoñanzas-Barroso, and B. R. Gerratt, "Integrated software for
analysis and synthesis of voice quality," *Behavior Research Methods*, vol. 42, no. 4,
pp. 1030–1041, 2010. <https://doi.org/10.3758/BRM.42.4.1030>.
Closest methodological prior art: the UCLA voice synthesizer integrates voice analysis,
inverse filtering, formant synthesis, and analysis-by-synthesis matching. This project
must differentiate through target-blind conformance, independent estimator ownership,
versioned numerical contracts, and calibration evidence.

**[WEE09]** D. Weenink, "The KlattGrid speech synthesizer," *Proc. Interspeech 2009*,
pp. 2059–2062, 2009. <https://doi.org/10.21437/Interspeech.2009-591>.
Primary paper for Praat's time-based KlattGrid implementation and prior-art comparison.

### Normative analysis and implementation documentation

**[PRAAT-KG]** P. Boersma and D. Weenink, "KlattGrid," *Praat Manual*.
<https://www.fon.hum.uva.nl/praat/manual/KlattGrid.html> (accessed 2026-08-01).
Official description of KlattGrid and its source/filter tier organization.

**[PRAAT-FORMANT]** P. Boersma and D. Weenink, "Sound: To Formant (burg)...," *Praat
Manual*. <https://www.fon.hum.uva.nl/praat/manual/Sound__To_Formant__burg____.html>
(accessed 2026-08-01).
Documents resampling, formant ceilings, windowing, pre-emphasis, and Burg LPC behavior.

**[PRAAT-JITTER]** P. Boersma and D. Weenink, "Voice 2. Jitter," *Praat Manual*.
<https://www.fon.hum.uva.nl/praat/manual/Voice_2__Jitter.html> (accessed 2026-08-01).
Normative source for the public local-jitter formula.

**[PRAAT-SHIMMER]** P. Boersma and D. Weenink, "Voice 3. Shimmer," *Praat Manual*.
<https://www.fon.hum.uva.nl/praat/manual/Voice_3__Shimmer.html> (accessed 2026-08-01).
Normative source for the public local-shimmer formula.

**[PRAAT-HNR]** P. Boersma and D. Weenink, "Sound: To Harmonicity (ac)..." and
"Harmonicity," *Praat Manual*.
<https://www.fon.hum.uva.nl/praat/manual/Sound__To_Harmonicity__ac____.html>,
<https://www.fon.hum.uva.nl/praat/manual/Harmonicity.html> (accessed 2026-08-01).
Practical HNR definitions and link to the Boersma autocorrelation method.

### Open-source prior art and interoperability references

These establish project positioning and external-test context. They are **not approved
clean-room implementation inputs for the core renderer or analyzer** before the first
model version and tests are frozen (see §1 and `CONTRIBUTING.md` §2).

**[ESPEAK]** eSpeak NG contributors, "eSpeak NG Text-to-Speech," GitHub.
<https://github.com/espeak-ng/espeak-ng> (accessed 2026-08-01).

**[ESPEAK-KLATT]** eSpeak NG contributors, "Klatt Cascade-Parallel Formant Synthesizer,"
GitHub. <https://github.com/espeak-ng/klatt> (accessed 2026-08-01).

**[KLATT-SYN]** C. d'Heureuse, "KlattSyn — Klatt Formant Synthesizer," GitHub.
<https://github.com/chdh/klatt-syn> (accessed 2026-08-01).

### Additional reference added by this project

**[XOSHIRO]** D. Blackman and S. Vigna, "Scrambled linear pseudorandom number generators,"
*ACM Transactions on Mathematical Software*, vol. 47, no. 4, art. 36, 2021.
<https://doi.org/10.1145/3460772>. Algorithm description page:
<https://prng.di.unimi.it/> (accessed 2026-08-01).
Source of the `xoshiro256**` algorithm selected by ADR-002. Not in §18 of the source
specification, which named the PRNG family without citing it.

### Sources cited in code

Module docstrings in `presets.py` and the analyzer's `formants.py` cite these sources,
most by author and year only. They are listed here so that each of those citations
resolves to one record.
None is in §18 of the source specification, and the entries in §2–§9 do not classify the
preset values that rest on them (see §11).

**[HIL95]** J. Hillenbrand, L. A. Getty, M. J. Clark, and K. Wheeler, "Acoustic
characteristics of American English vowels," *JASA*, vol. 97, no. 5, pp. 3099–3111, 1995.
<https://doi.org/10.1121/1.411872>.
The source `presets.py` names for its vowel formant table (Table V, men's and women's
columns).

**[PB52]** G. E. Peterson and H. L. Barney, "Control methods used in a study of the
vowels," *JASA*, vol. 24, no. 2, pp. 175–184, 1952. <https://doi.org/10.1121/1.1906875>.
The earlier vowel corpus that `presets.py` and `docs/SPEC.md` name as the alternative to
[HIL95].

**[FAN72]** G. Fant, "Vocal tract wall effects, losses, and resonance bandwidths,"
*STL-QPSR*, vol. 13, nos. 2–3, pp. 28–52, 1972.
<https://www.speech.kth.se/qpsr/1972/1972_13_2-3_028-052.pdf> (accessed 2026-12-08).
`presets.py` cites "Fant (1972)" for its bandwidth rule without a title. This report is
the presumed referent.

**[HAN97]** H. M. Hanson, "Glottal characteristics of female speakers: Acoustic
correlates," *JASA*, vol. 101, no. 1, pp. 466–481, 1997.
<https://doi.org/10.1121/1.417991>.
`presets.py` cites "Hanson 1997" for the wider first-formant bandwidth of breathy
phonation without a title. This paper is the presumed referent.

**[BUR67]** J. P. Burg, "Maximum entropy spectral analysis," paper presented at the 37th
Annual International Meeting of the Society of Exploration Geophysicists, Oklahoma City,
31 October 1967.
The origin `formants.py` names for the Burg recursion, cited there by way of [CHI78].

**[CHI78]** D. G. Childers, Ed., *Modern Spectrum Analysis*, IEEE Press Selected Reprint
Series. New York: IEEE Press, 1978. ISBN 978-0-87942-107-6.
The reprint collection through which `formants.py` cites [BUR67].

---

## 11. Gaps and open provenance items

Recorded rather than guessed. Each must be closed before the corresponding gate.

| Item | Status | Closes at |
|---|---|---|
| Core software licence | Closed — MIT, selected 2026-08-21 (D-054); see `THIRD_PARTY.md` §4 | Gate 0 |
| Reference platform, CPython build, and CPU-feature policy | Closed by `specs/reference-platform-v1.md` (D-035) | Gate 0 |
| PRNG test vectors | Closed by `fixtures/golden/rng-vectors-v1.json` | Gate 2 (PR 2.1) |
| Kaiser decimator coefficient hash and design parameters | Closed by `fixtures/golden/decimator/` | Gate 1 (PR 1.3) |
| Numeric tolerances for every metric | Initial voice tolerances frozen from the Gate 5 reduced calibration; remaining profile maps close in their owning gates | Gate 5–7 |
| Edition-specific page offsets for [KLA80] and [KK90] pinpoints | To be confirmed against the copies actually used | Gate 0 |
| Preset sources in `presets.py`: the [HIL95] Table V values, and which works "Fant (1972)" and "Hanson 1997" refer to | **Open** — compare the `presets.py` vowel table with [HIL95] Table V; confirm that [FAN72] and [HAN97] are the works the docstrings mean; classify the preset values in §2–§9 | Unassigned |
