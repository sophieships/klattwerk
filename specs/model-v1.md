# klattwerk — Normative signal model `cascade-klatt-v1` (`model-v1`)

**Status:** FROZEN at Gate 0.
**Model identifier:** `cascade-klatt-v1` (the value of `model_version` in a
`klattwerk.voice/v1` document).
**Normative language:** **MUST**, **MUST NOT**, **SHOULD**, and **MAY** carry their usual
requirements meaning.
**Governing decisions:** ADR-001 (language split), ADR-002 (PRNG), ADR-003 (oversampling
and decimator), ADR-004 (tap order and amplitude semantics), ADR-005 (public names),
ADR-006 (block filter evaluation), ADR-007 (golden artifacts). Where this document and an
ADR appear to disagree, that is a defect: report it, do not choose.

---

## 1. Scope and conformance

### 1.1 What this document is

This is the complete definition of the signal `cascade-klatt-v1` produces from a valid
voice specification. Everything audible is here. Implementing exactly what is written,
with no other information about this repository, is sufficient to produce a conforming
renderer — that sufficiency is the document's own acceptance criterion.

Anything this document leaves ambiguous is therefore a P1 defect **against this
document**, not a degree of freedom for the implementer. Report it and obtain a decision;
do not resolve it locally and move on.

### 1.2 Versioning

`cascade-klatt-v1` is frozen. Any change to a quantity defined here that can alter a
rendered sample for a valid specification — a coefficient, an evaluation cadence, a tap
position, a constant, a PRNG detail, a solver convention — requires a new
`model_version`. A patch release MUST NOT change a render for the same model, seed, and
reference platform except to fix a documented correctness defect (charter §3.6, ADR-007).

### 1.3 What "conforming" means numerically

Two levels, and they are not the same claim:

- **Reference-build bit-exactness.** On the designated reference build (pinned
  interpreter, pinned dependency lock, pinned thread policy), the renderer MUST reproduce
  the checked-in golden WAV SHA-256 values exactly. This is ADR-007's contract and it is
  the only place bit-exactness is required.
- **Independent-implementation agreement.** A second implementation written from this
  document MUST agree with the reference build to the `mvp-analytic-v1` thresholds
  (charter §5 governs failures; the thresholds live in the validation profile). It is
  **not** required to be bit-identical, because several quantities here are defined
  through transcendental functions (`sin`, `cos`, `exp`, `log`, `sqrt`, `I0`) whose
  last-place rounding is a property of the host math library, not of this model.

Every place where that distinction bites is called out in the text. The two constructs
that would otherwise silently diverge — the decimator coefficient vector and the PRNG
output stream — are pinned as exact byte-level artifacts (§15.3, §10.3) precisely so that
independent implementations agree bit-for-bit on them rather than each rounding its own
way.

All internal arithmetic on the reference path is IEEE-754 binary64 (`f64`). Reduced
precision is not a conforming option anywhere in this model.

### 1.4 Provenance marking

Each numbered construct carries one tag:

- **[T]** — transcription of a published equation, cited at the point of use.
- **[D]** — project-owned derivation from a published construct; the derivation is shown
  here in full and recorded in `PROVENANCE.md`.
- **[C]** — project convention: a choice with no external authority, frozen here because
  something had to be chosen.

A **[C]** construct MUST NOT be described anywhere in the project as historical
compatibility.

Citations of the form `src-spec §N` refer to the MVP implementation specification v0.2
(2026-08-01) that this project derives from — the document whose pre-Gate-0 codename was
retired by ADR-005. It is an input, not a controlling document: where this file and the
source specification differ, this file governs, and every such difference is either an
ADR decision or is called out in the text.

---

## 2. Signal chain and the frozen tap order

### 2.1 Diagram

```text
[periodic path — runs at fs_os = oversample_factor × fs]

  baseline F0(t) ──┐
  flutter Δf0(t) ──┼──► continuous-phase cycle scheduler ──► cycle events {t_k, m_k, q_k, OQ_k}
  jitter m_k ──────┘                                              │
                                                                  ▼
                                            normalized KLGLOTT88 pulse u(x), unit peak   (§7)
                                                                  │
                                            per-cycle shimmer multiplier q_k             (§12)
                                                                  │
                                            radiation g_r·(1 − z⁻¹), unity at 1 kHz      (§8)
                                                                  │
                                            voicing gain 10^(voicing_gain_db/20)         (§9)
                                                                  │
                                            source tilt one-pole low-pass                (§9 tap, §8.2 filter)
                                                                  │
                                            Kaiser FIR decimation to fs                  (§15)
                                                                  │
                                                        periodic stem (base rate) ──┐
                                                                                     │
[aspiration path — runs at fs from the start]                                      mix (+)
                                                                                     │
  `aspiration` PRNG stream ─► unit-variance noise ─► 10^(aspiration_gain_db/20) ─────┘
                                                                                     │
                                            five-section cascade, ascending order   (§14)
                                                                                     │
                                            output gain 10^(output_gain_db/20)      (§9)
                                                                                     │
                                            float32 WAV writer + level checks       (§16)
```

### 2.2 The tap order is frozen

**[T from ADR-004; chain organization after KK90]** The periodic-path order is exactly:

```text
pulse → shimmer → radiation → voicing gain → tilt → decimate
```

then mix with base-rate aspiration, then the cascade, then output gain.

For time-invariant parameters these linear stages commute and the order is unobservable.
It stops being unobservable in exactly the cases this project validates: shimmer is
latched per cycle, so it interacts with a time-varying gain; the tilt filter is stateful,
so a gain trajectory before it modulates its input rather than its output; and decimation
last means every upstream stage runs at `fs_os`, which is what makes the radiation
normalization of §8.1 exact at 1 kHz. There is no harmless reordering inside
`cascade-klatt-v1`.

The radiation characteristic is folded into the periodic source rather than applied to
the summed output: the differentiated periodic source falls by roughly 6 dB/octave while
the aspiration source is approximately flat over the range of interest, which is the
organization described for KLSYN88 [KK90]. A consequence that MUST be preserved: the
aspiration stem is never differentiated.

### 2.3 Stems and superposition

The renderer MUST be able to emit, under diagnostic mode only, the four stems
`periodic_pretract`, `aspiration_pretract`, `periodic_posttract`,
`aspiration_posttract`. `*_pretract` is the base-rate signal at the mix point;
`*_posttract` is that stem passed through the identical cascade schedule with independent
zero initial state.

Because everything from the mix point onward is linear, the following MUST hold to
floating-point tolerance for both static and time-varying tract schedules:

```text
cascade(periodic + aspiration) = cascade(periodic) + cascade(aspiration)
```

This identity is a load-bearing test, not a remark: it fails if filter state is reused
between stems, if the two stems get different coefficient schedules, or if any hidden
normalization exists in the path.

---

## 3. Rates, time coordinate, and evaluation cadence

### 3.1 Rates

`fs ∈ {44100, 48000}` Hz (48000 default). `oversample_factor M ∈ {4, 8, 16}` with 8 the
default; 4 is development-only and MUST NOT produce a release-conformance artifact; 16 is
the reference convergence mode (ADR-003). `fs_os = M × fs`.

### 3.2 Time coordinate **[T, KLA80 line-segment control; C for the un-quantized rule]**

Base-rate sample `n` has time `t_n = n / fs`. Oversampled sample `n` has time
`t_n = n / fs_os`. Because `fs_os = M·fs` exactly, base-rate instant `n` coincides with
oversampled instant `M·n`; nothing in this model relies on that coincidence, but it makes
diagnostic alignment exact.

Render start is `t = 0`. The number of output samples is

```text
N_out = round(duration_s × fs)          # round half to even
```

Two intervals must not be conflated. The **logical render interval** is `[0, duration_s]`,
using the specified `duration_s` exactly; it is what the perturbation realization region
of §11.2 is defined on. The **emitted sample support** is
`{0/fs, 1/fs, …, (N_out−1)/fs}`, which ends at `(N_out−1)/fs` and can differ from
`duration_s` by up to half a sample when `duration_s × fs` is not an integer. Every
region-dependent quantity in this model — the realization region above all — uses
`duration_s`, never `N_out/fs`, so that a target metric cannot shift because a duration
happened to land off the sample grid.

Klatt's implementation updated controls at 5 ms intervals and represented contours with
line segments [KLA80]. This model keeps the line-segment contour and discards the frame
quantization: no control is evaluated on a 5 ms grid, and no period is rounded to an
integer number of samples (§5.2).

### 3.3 Evaluation cadence **[C, with ADR-006 for the cascade]**

Three cadences exist, and which one applies to a quantity is part of its definition:

| Cadence | Applies to | Rule |
|---|---|---|
| Per cycle (latched) | jitter multiplier `m_k`, shimmer multiplier `q_k`, open quotient `OQ_k` | Evaluated once at the cycle-start instant `t_k` and held for the whole cycle |
| Per sample | baseline `F0`, flutter, glottal phase and pulse value, `voicing_gain_db`, `aspiration_gain_db`, `output_gain_db` | Evaluated at every sample instant at that stage's rate |
| Per block | stateful filter coefficients: the five cascade sections, and the tilt pole `a` | Evaluated at block-boundary instants and held for the block |

The block grid is defined once, in base-rate time: block `j` spans `[8j/fs, 8(j+1)/fs)`
for `j = 0, 1, 2, …` (block length `L_b = 8` samples, ADR-006). Coefficients for block `j`
are evaluated at its **midpoint sample**, index `8j + 4`, not at its leading edge. The
tilt filter runs at `fs_os` and evaluates its coefficient at **the same time instants**,
i.e. every `8M` oversampled samples, so that one block grid governs the whole render.

Midpoint evaluation is normative and is not a detail. Evaluating at the leading edge
holds every parameter at a value it last had up to a full block earlier, which delays the
entire trajectory by half a block; that systematic lag — not the staircase — dominates the
block path's departure from the per-sample reference. Measured at the dynamic-safe slope
caps, leading-edge evaluation gives −62.0 dB relative RMS and midpoint evaluation gives
−82.6 dB from the identical block schedule. The residual latency of midpoint evaluation is
at most ±4 base-rate samples (±0.083 ms at 48 kHz) and is unbiased in the mean.
*(Coordinator amendment, 2026-08-02; see ADR-006 and `DECISIONS.md` D-036.)*

The per-sample scalar reference path evaluates the same coefficients at every sample
instead. It is retained permanently, it is the ground truth the block path is measured
against, and for time-invariant parameters the two paths MUST agree bit-exactly. The
block path is the default and defines the golden hashes (ADR-006).

Memoryless gains are evaluated per sample because doing so is vectorizable and costs
nothing; blocking them would add an approximation for no benefit.

---

## 4. Trajectories

### 4.1 Representation and boundary semantics **[T, src-spec §4.2 / KLA80 line segments]**

A trajectory is an ordered set of `(time_s, value)` knots. Normative rules:

1. Knot times MUST be finite, unique, and strictly increasing. Duplicated or out-of-order
   times are a specification error, not a discontinuity request.
2. A constant MAY be encoded as a bare scalar or as a single knot at `t = 0`. The two are
   semantically identical.
3. Before the first knot time, the first value is held.
4. After the last knot time, the last value is held.
5. Between knots, interpolation is **linear in the parameter's own physical unit**
   (§4.2).
6. `interpolation: step` is not defined in `cascade-klatt-v1`. A parameter discontinuity
   is legal only when explicitly represented by a step mode, and no such mode exists here;
   a document requesting one MUST be rejected.
7. Knot times outside `[0, duration_s]` are legal; the trajectory is simply evaluated on
   the render interval under rules 3 and 4.

### 4.2 Interpolate in physical units, then convert **[C]**

This ordering is normative and observable, because the conversions are nonlinear:

| Parameter | Interpolated in | Converted after interpolation to |
|---|---|---|
| `f0_hz` | Hz | — (used directly) |
| `open_quotient` | quotient units (dimensionless) | — |
| `tilt_db_at_3khz` | dB | pole `a` (§8.2) |
| `voicing_gain_db`, `aspiration_gain_db`, `output_gain_db` | dB | linear gain `10^(dB/20)` |
| formant `frequency_hz`, `bandwidth_hz` | Hz | resonator coefficients (§14.1) |

Interpolating a gain linearly in amplitude instead of dB, or interpolating resonator
coefficients instead of `F` and `B`, produces a different and nonconforming render. In
particular, interpolating coefficients can traverse unstable intermediate states, which
is why the conversion is always last.

### 4.3 Filter state is continuous across knots **[T, src-spec §4.2]**

Changing any parameter MUST NOT reset a resonator, the tilt filter, the decimator delay
line, or the glottal phase. A knot is a change in coefficients, never a restart. A click
at a knot is evidence of a state reset and is a defect (charter §5: P1 if it occurs on
valid safe-domain input).

### 4.4 Ordering invariant

Five formants MUST be strictly ordered — `F1 < F2 < F3 < F4 < F5` — at **every resolved
time in the render**, not merely at the knots. Because interpolation is linear and
monotone between knots, checking the knots plus the render endpoints is sufficient and
MUST be performed by the schema validator, which also rejects `F ≥ fs/2`, `B ≤ 0`, and
nonfinite values.

---

## 5. Continuous phase and cycle scheduling

### 5.1 The instantaneous-frequency field **[D from KK90 flutter + src-spec §4.3]**

Let `f_base(t)` be the interpolated baseline `F0` trajectory (Hz) and `FL` the
`flutter_amount_pct`. Define the flutter shape

```text
S(t) = sin(2π · 12.7 · t) + sin(2π · 7.1 · t) + sin(2π · 4.7 · t)          (§13)
```

The instantaneous frequency driving the scheduler is

```text
f_inst(t) = f_base(t) + Δf0(t) = f_base(t) · [ 1 + (FL / 5000) · S(t) ]
```

The factored right-hand form is algebraically identical to Klatt & Klatt's
`(FL/50)·(F0/100)·S(t)` [KK90] and is preferred in implementations because it makes the
positivity guarantee visible: `|S| ≤ 3` and `FL ≤ 100` give a multiplier in
`[0.94, 1.06]`, so `f_inst(t) > 0` whenever `f_base(t) > 0`. The renderer MUST still
assert `f_inst(t) > 0` at every evaluated instant; a nonpositive value is
`E_NONPOSITIVE_INSTANTANEOUS_FREQUENCY` (§17).

### 5.2 The continuous-time cycle contract **[C]**

Let `m_k > 0` be the period multiplier of cycle `k` (§11). Cycle 0 starts at `t_0 = 0`
with phase 0. **Cycle `k` ends at the unique time `t_{k+1} > t_k` satisfying**

```text
∫_{t_k}^{t_{k+1}} f_inst(τ) dτ = m_k
```

Uniqueness follows from `f_inst > 0`, which makes the integral strictly increasing in the
upper limit. Within cycle `k`, the normalized cycle phase is

```text
φ(t) = (1 / m_k) ∫_{t_k}^{t} f_inst(τ) dτ ∈ [0, 1)
```

This is the whole timing contract. It is stated as a property of continuous time, not as
an algorithm, so that any method can be checked against it. Two consequences are
normative:

- **No integer-sample period quantization.** Cycle boundaries are real numbers; nothing
  rounds a period to a whole number of samples at any rate. Klatt noted that quantized
  period timing makes slow `F0` changes sound stair-stepped [KLA80]; here it would also
  manufacture nonzero measured jitter at a zero jitter target.
- **No phase reset.** `F0` changing does not restart a cycle; only reaching `φ = 1` does.

An implementation using a phase accumulator with retained fractional overshoot satisfies
this contract only in the limit of small steps; it is permitted for development but its
event times MUST still meet the analytic event-time threshold. The method this project
uses is root solving (§5.4).

### 5.3 Closed-form phase integral **[D]**

`cascade-klatt-v1`'s trajectory model makes the integral elementary, and the renderer
MUST use the closed form rather than numerical quadrature — quadrature would make event
times depend on an undocumented step size.

Define the absolute phase `Φ(t) = ∫_0^t f_inst(τ) dτ`. On any interval where the baseline
is a single linear segment `f_base(τ) = p + q·(τ − τ₀)`, write `σ = τ − τ₀` and
`k_f = FL/5000`. Then, with `ω_i = 2π f_i` for `f_i ∈ {12.7, 7.1, 4.7}` Hz and remembering
that the sines are functions of absolute time `τ = τ₀ + σ`:

```text
∫ (p + qσ) dσ                    = pσ + qσ²/2

∫ (p + qσ) · sin(ω_i (τ₀+σ)) dσ  = −(p + qσ)·cos(ω_i(τ₀+σ))/ω_i
                                   + q·sin(ω_i(τ₀+σ))/ω_i²
```

so that over the segment

```text
Φ(τ₀+σ) − Φ(τ₀) = pσ + qσ²/2
                  + k_f · Σ_i [ −(p+qσ)cos(ω_i(τ₀+σ))/ω_i + q sin(ω_i(τ₀+σ))/ω_i²
                                + p cos(ω_i τ₀)/ω_i        − q sin(ω_i τ₀)/ω_i² ]
```

`Φ` over the whole render is the running sum of these segment contributions across the
baseline-`F0` knots, accumulated in ascending time order. Accumulating in a different
order is a different (and nonconforming) rounding.

### 5.4 Root solving and its tolerance **[C]**

Let `Mc_k = Σ_{j<k} m_j`, so the contract of §5.2 is `Φ(t_k) = Mc_k`. Because `Φ` is
strictly increasing and cheap to evaluate, the renderer MUST solve

```text
t_k = Φ⁻¹(Mc_k)
```

by a bracketed, guaranteed-convergent method (Brent, or Newton with a bisection
fallback), starting from the bracket `[t_{k−1}, t_{k−1} + m_{k−1} / f_lo]` where `f_lo` is
a lower bound on `f_inst` over that window, expanded until it brackets. Convergence
criterion, frozen — terminate at the **first** of:

```text
|Φ(t_k) − Mc_k| ≤ 1e-13 · max(1, Mc_k)          [cycles]
the bracket has narrowed to adjacent representable binary64 values
```

with a hard cap of 200 iterations; exceeding it is `E_CYCLE_SOLVE_NONCONVERGENT`.

The residual bound is **relative to accumulated cycles**, not absolute, and that is
deliberate. `Φ(t)` grows to ~3×10⁴ cycles at the envelope's corner (60 s at 500 Hz), where
its own binary64 evaluation error is already ~3×10⁻¹² cycles; an absolute 10⁻¹² criterion
would be unreachable there and would turn a healthy solve into a spurious
`E_CYCLE_SOLVE_NONCONVERGENT`. At 10⁻¹³ relative the criterion sits ~1000× above the
evaluation noise floor and still yields a time error of ≤ 6×10⁻¹² s at that corner,
against an analytic event-time threshold of `max(1e-10 s, 1e-8 × period)` — roughly 17×
margin at the worst point and far more everywhere else. The ulp escape hatch exists
because a bracket cannot be subdivided below one ulp of `t`, which at `t = 60 s` is about
7×10⁻¹⁵ s; without it, a long render would exhaust the iteration cap while already being
as accurate as binary64 permits.

The margin matters because the event schedule is an input to the jitter metric: solver
error would show up as measured jitter at a zero jitter target.

Event times MUST be recorded in floating-point seconds (not samples) for diagnostic use.

### 5.5 Sampling the source

At oversampled index `n`, with `t_n = n / fs_os`: find the cycle `k` with
`t_k ≤ t_n < t_{k+1}` (the cycle sequence is monotone, so this is a forward scan, never a
search that could skip a cycle), compute `φ = (Φ(t_n) − Mc_k) / m_k`, and evaluate the
pulse of §7 at that `φ` with the latched `OQ_k`. Cycles with no sample instant inside them
(possible only at absurd `F0`/rate combinations outside the accepted envelope) still
consume their stream values and still count as cycles.

---

## 6. Per-cycle latched quantities

Three quantities are bound to cycle `k` at the instant `t_k` and held unchanged for the
whole cycle:

- `OQ_k = open_quotient(t_k)` — the interpolated trajectory value sampled at the
  cycle-start time. This is the only one of the three that is read from a trajectory.
- `m_k` — the jitter period multiplier for cycle index `k` (§11), taken from the resolved
  finite sequence.
- `q_k` — the shimmer amplitude multiplier for cycle index `k` (§12), likewise.

Their binding order is immaterial and no implementation may depend on one, but note the
data dependency in the other direction: `t_k` itself depends on `m_{k−1}` (§5.2), so the
multiplier sequences are resolved before the schedule is walked, not during it.

Open quotient is latched per cycle **[C]** so that a mid-cycle trajectory change cannot
redefine whether the glottis is already open or closed — a mid-cycle `OQ` jump could
otherwise close an already-closed glottis or reopen a closed one, producing a step
discontinuity in flow. This is the reason, and it is why `OQ` is latched even though
`f_base` is not.

---

## 7. Normalized glottal pulse

### 7.1 The published form **[T, KK90]**

Klatt & Klatt describe an open-phase flow pulse

```text
U_g(t) = a t² − b t³,   0 ≤ t ≤ T_o
U_g(t) = 0,             T_o < t < T
```

with period `T` and open time `T_o = OQ · T` [KK90].

### 7.2 The normalized project form **[D]**

`cascade-klatt-v1` uses a phase-normalized unit-peak pulse. During the open phase, with
`x = φ / OQ_k`:

```text
u(x) = (27/4) · (x² − x³),   0 ≤ x ≤ 1
u(x) = 0,                    otherwise (i.e. φ ≥ OQ_k)
```

**Derivation of the 27/4 factor.** The polynomial `x² − x³` is the two-parameter family
`a t² − b t³` rewritten on the normalized open interval: requiring the pulse to vanish at
open onset and at closure fixes the roots at `x = 0` (double) and `x = 1`, which
determines the shape up to one scale factor. That factor is fixed by requiring unit peak.
The extremum is where the derivative vanishes:

```text
d/dx (x² − x³) = 2x − 3x² = x(2 − 3x) = 0  ⇒  x = 2/3   (the interior root)
```

and the value there is

```text
(2/3)² − (2/3)³ = 4/9 − 8/27 = 12/27 − 8/27 = 4/27
```

so the normalizing factor is `27/4` and `u(2/3) = 1` exactly. The pulse rises from
`u(0) = 0`, peaks at `x = 2/3`, and returns to `u(1) = 0` at closure with slope
`u'(1) = (27/4)(2 − 3) = −27/4`, i.e. an abrupt closure discontinuity in the derivative —
which is precisely the high-frequency energy that §15 oversamples to keep out of the
alias band.

**Why the normalization matters.** Because the peak is fixed at 1 independently of `OQ_k`
and of the period, amplitude semantics stay separate from period and open quotient: a
change in `F0` or `OQ` changes the pulse's duration and spectral shape but not its peak
flow, so `voicing_gain_db` means the same thing at every `F0` and `OQ`, and the mean-one
shimmer multiplier (§12) provably preserves the requested mean voicing gain. Under the
un-normalized `a t² − b t³` form, `OQ` and amplitude are entangled and neither the gain
contract nor the shimmer contract can be stated exactly.

The open interval measured in the source domain is exactly `OQ_k` of the cycle's phase,
by construction: `u ≠ 0` for `φ ∈ (0, OQ_k)` and `u = 0` for `φ ∈ [OQ_k, 1)`. This is the
quantity the strict open-quotient test measures (charter §3.8: exact source-domain
target, no final-waveform equality claim).

### 7.3 Shimmer application

The pulse value at oversampled index `n` in cycle `k` is `q_k · u(φ / OQ_k)`. Shimmer
multiplies the entire normalized flow pulse for that cycle, before radiation and before
the voicing gain (§2.2).

---

## 8. Radiation and spectral tilt

### 8.1 Radiation first difference **[T for the differentiator, D for the normalization]**

Apply, exactly once, at the oversampled rate:

```text
R(z) = g_r · (1 − z⁻¹),      g_r = 1 / (2 · sin(π · 1000 Hz / fs_os))
```

**Why that constant.** For a first difference, `|1 − e^{−jω}| = 2 sin(ω/2)`. At
`f = 1000 Hz` the digital angular frequency is `ω₁ = 2π·1000/fs_os`, so
`|1 − e^{−jω₁}| = 2 sin(π·1000/fs_os)` and `g_r` makes the magnitude exactly 1 at 1 kHz at
every supported `fs_os`, to floating-point error (measured: `|1 − |R(e^{jω₁})||` ≤ 1.1e-16
at `fs_os ∈ {352800, 384000, 768000}`). The 1 kHz reference point is a project convention
**[C]**, not a historical compatibility claim; the differentiator itself is the standard
radiation characteristic folded into the source [KK90].

The filter's state is one sample of the pre-radiation pulse signal, initialized to zero at
render start and carried continuously thereafter — including across cycle boundaries and
trajectory knots.

**Apply it exactly once.** A second application adds an unintended further 6 dB/octave
rise, brightens the source, and masquerades as reduced tilt (charter §3.8 forbids
resolving such a mismatch by adjusting the tilt default). The single-application audit is
a required test: the pre-tract periodic stem's spectral slope must show one, not two,
differentiations.

### 8.2 Source spectral tilt **[T for the parameter definition, D for the solution]**

KLSYN88 defines `TL` as extra spectral attenuation in dB at 3 kHz, not as an
unconstrained "dB per octave" slope [KK90]. The public control is `tilt_db_at_3khz`, and
the filter is a unity-DC one-pole low-pass at the oversampled rate:

```text
H_tilt(z) = (1 − a) / (1 − a z⁻¹),      0 ≤ a < 1
```

`H_tilt(1) = 1` identically, so DC gain is exactly unity for every `a` — no normalization
step exists to get wrong. The pole is chosen so that, with `T = tilt_db_at_3khz` and
`ω₃ = 2π · 3000 / fs_os`:

```text
20 log₁₀ |H_tilt(e^{jω₃})| = −T
```

**Closed-form solution.** Let `c = cos ω₃`, `G² = 10^(−T/10)`, and `D = 1 − G²`. Squaring
the magnitude condition,

```text
(1 − a)² = G² (1 − 2 a c + a²)
⇒ D·a² − 2a(1 − G² c) + D = 0
⇒ a² − 2 β a + 1 = 0,      β = (1 − G² c)/D
```

The root with `|a| < 1` is `a = β − √(β² − 1)`. Two algebraic identities make this
numerically safe and MUST be used:

```text
β − 1 = (1 − c) · G² / D          (exact; avoids cancellation when T is small)
a     = 1 / ( β + √( (β−1)(β+1) ) )   (avoids cancellation when β is large)
```

`β − 1 ≥ 0` always, so the root is real and `0 < a < 1` for every `T > 0`. Compute
`D = −expm1(−T · ln10 / 10)` and `G² = exp(−T · ln10 / 10)`.

Measured residual of this form over `T ∈ [0, 40] dB` and all supported `fs_os`:
≤ 2.9e-12 dB, against an analytic requirement of 1e-6 dB. A monotone bisection on `a` is
permitted as a cross-check but MUST NOT replace the closed form on the render path,
because a bisection tolerance would become an undocumented model parameter.

**Bypass.** `T = 0` gives `a = 0` and `H_tilt(z) ≡ 1`: the bypass is exact, and it is
continuous — `a → 0` as `T → 0⁺` — so no discontinuity exists at the boundary. The
implementation MUST special-case `T == 0` to `a = 0` only to avoid evaluating `0/0` in
`β`, not to introduce a behavioural branch.

**Placement.** The periodic stem passes through this filter; the aspiration stem does not.
The transfer-function attenuation at 3 kHz is the strict target. A harmonic-envelope or
residual-spectrum estimate from the final waveform is a separate, estimator-dependent
observation and MUST be reported as such (charter §3.8).

The filter is stateful; its coefficient is updated on the block grid (§3.3) and its state
is carried across coefficient updates and across knots.

---

## 9. Gains

**[C, per ADR-004]** All three amplitude parameters are unitless digital gains:

```text
g_voice = 10^(voicing_gain_db  / 20)     applied at the oversampled rate, after
                                         pulse → shimmer → radiation, before tilt
g_asp   = 10^(aspiration_gain_db / 20)   applied at the final rate, to the unit-variance
                                         noise of §10, before the mix
g_out   = 10^(output_gain_db   / 20)     applied at the final rate, after the cascade
```

Each is evaluated per sample from its dB trajectory (§3.3, §4.2). Their reference levels
are defined by construction — unit-peak pulse, unit-variance noise — and by nothing else.
No parameter here is, or maps by table to, a historical Klatt `AV`/`AH`/`TL` value, and no
such equivalence may be documented as exact (charter §3.4).

`aspiration_gain_db` is a **source gain, not a target HNR**. Output HNR depends on the
periodic-source shape, tilt, `F0`, the formant transfer function, the analysis band, and
the HNR estimator [KK90; BOE93].

No stage in this model normalizes, compresses, or limits. The only amplitude operations
are the ones written above (charter §3.5).

---

## 10. Aspiration source and the named PRNG streams

### 10.1 Generator **[T, Blackman & Vigna's published xoshiro256\*\*; ADR-002]**

All 64-bit arithmetic is modulo 2⁶⁴; `rotl(x, k) = ((x << k) | (x >> (64 − k))) mod 2⁶⁴`.
State is four 64-bit words `s[0..3]`.

```text
next():
    result = rotl(s[1] * 5, 7) * 9
    t      = (s[1] << 17) mod 2⁶⁴
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3]  = rotl(s[3], 45)
    return result
```

No external RNG library may appear on the render path (ADR-002).

### 10.2 Named-stream derivation **[T, src-spec §4.8 with the frozen domain string]**

Each stream's initial state is a pure function of the user seed and the stream name:

```text
state_bytes = SHA-256(
    UTF8("klattwerk-rng-stream-v1")   // 23 bytes
 || 0x00                              // 1 byte
 || U64_LE(user_seed)                 // 8 bytes, little-endian
 || 0x00                              // 1 byte
 || UTF8(stream_name)                 // variable
)
```

The 32 digest bytes load directly as state, in digest order, each word little-endian:

```text
s[0] = LE64(state_bytes[ 0: 8])
s[1] = LE64(state_bytes[ 8:16])
s[2] = LE64(state_bytes[16:24])
s[3] = LE64(state_bytes[24:32])
```

If all four words are zero (probability 2⁻²⁵⁶ — but the contract must be total), set the
least-significant bit of `s[0]`: `s[0] |= 1`. No other remapping exists.

**Reserved stream names:** `aspiration`, `jitter`, `shimmer`. Adding a stochastic
component requires a new reserved name in a new model version — never reuse of an existing
stream, never a positional offset into one.

One further name, `probe`, is reserved but is **not part of the render path**. It exists so
that the broadband noise probes of §10 of the charter — diagnostic signals used to measure
the tract without glottal harmonic structure — can be deterministic without drawing from a
stream a voice render depends on. A conforming renderer never consumes the `probe` stream
while rendering a voice specification, so reserving it cannot affect the reproducibility of
any render; the reservation exists only to stop a later feature from reusing the name.
*(Coordinator amendment, 2026-08-02; recorded in `DECISIONS.md`.)*

Domain separation by hash is what makes stream independence structural rather than
incidental: each stream's state depends on nothing but `(user_seed, stream_name)`, so it
cannot be perturbed by call order, by how many values another stream consumed, or by
whether another control is enabled at all. With a fixed root seed, the aspiration samples
MUST be bit-identical whether jitter and shimmer are enabled, disabled, or reconfigured,
and extending `duration_s` MUST leave the aspiration prefix bit-identical.

### 10.3 Uniform mapping and unit variance **[C, per ADR-002]**

From each 64-bit output `w`, take the top 53 bits: `k = w >> 11`, an integer in
`[0, 2⁵³)`. Then

```text
u = k · 2⁻⁵³                 ∈ [0, 1)
z = 2u − 1                   ∈ [−1, 1)     (exactly representable: 2u − 1 = k·2⁻⁵² − 1)
noise_sample = z · √3        ∈ [−√3, √3)
```

The `√3` factor gives unit theoretical variance, since a uniform on `[−1, 1)` has variance
1/3. That is a *theoretical* variance: the realized sample variance of a finite render
fluctuates around 1, and the renderer MUST NOT correct it. No blockwise mean removal, no
hidden RMS normalization, no per-render rescaling — those would make `aspiration_gain_db`
mean something different at every duration.

`2u − 1` is exact in binary64 for every `k`, so the mapping introduces no rounding of its
own; only the `√3` multiply rounds. This is why the mapped floats are pinned as exact test
vectors: two implementations agree bit-for-bit here.

### 10.4 Aspiration signal

Base-rate output sample `j ∈ [0, N_out)` uses the `(j+1)`-th output of the `aspiration`
stream, mapped by §10.3, multiplied by `g_asp(t_j)`. The stream is consumed in order,
one value per output sample, starting at the first output; nothing else consumes it.

**Why base rate, not oversampled** (ADR-003): white noise passed through the decimator is
no longer white and no longer unit-variance — its post-decimation variance would depend on
the decimator's noise bandwidth and on `M`. Generating at the final rate makes the
unit-variance-times-dB-gain contract exact and independent of the oversampling machinery.
The documented consequence is that aspiration is flat to Nyquist rather than shaped by the
decimator. An oversampled-aspiration alternative would need a new post-decimation variance
convention, new test vectors, and a new model version.

---

## 11. Local jitter

### 11.1 Metric definition **[T, PRAAT-JITTER]**

The public control is `jitter_local_pct`. It uses Praat's local jitter definition: for a
sequence of `N` consecutive periods `T_0 … T_{N−1}`,

```text
J_local = 100 × mean_{k=1..N−1} |T_k − T_{k−1}| / mean_{k=0..N−1} T_k       [%]
```

The numerator averages `N − 1` absolute differences; the denominator averages `N` periods.
Both averages are over the same declared cycle set. `N ≥ 2` is required for the metric to
exist [PRAAT-JITTER; PT90].

### 11.2 Realization region and complete cycles **[C]**

The metric is evaluated over **complete cycles inside the realization region**, which for
`klattwerk.voice/v1` is the logical post-trim render interval `[0, duration_s]`. Decimator
padding and any partial final cycle are guard material and are excluded. A privileged
fixture API MAY override the region for tests; ordinary voice documents MAY NOT.

Cycle `k` spans `[t_k, t_{k+1})` and is *complete* iff `t_{k+1} ≤ duration_s`. Since
`t_0 = 0`, the number of complete cycles is

```text
N = max { n : t_n ≤ duration_s }
```

Cycles `0 … N−1` are the **target cycles**. Cycles `N, N+1, …` needed to fill the
oversampled generation interval (§15.2) are **guard cycles**: they consume stream values
and are rendered normally, but they are excluded from centering and from the metric.

### 11.3 Deterministic deviates **[C]**

`distribution: uniform` is the only distribution defined for jitter in
`cascade-klatt-v1`. Cycle `k` uses `z_k^raw = 2·(w_k >> 11)·2⁻⁵³ − 1 ∈ [−1, 1)`, where
`w_k` is the `(k+1)`-th output of the `jitter` stream. Note the **absence** of the `√3`
factor of §10.3: the scale `s` is solved for, so a variance convention here would only
change the reported numeric value of `s`. This asymmetry is deliberate and is the reason
it is written down.

Values are always taken as a *prefix* of the stream, indexed by absolute cycle number. A
trial with a different `N` re-reads from the stream start; it never continues from where a
previous trial stopped.

### 11.4 Exact finite-sequence centering **[T, src-spec §4.9; the reason is D]**

```text
c = mean_{k=0..N−1} z_k^raw            (the centering constant)
z_k = z_k^raw − c                      for all k ≥ 0, guards included
```

Center the **exact finite sequence**, not the distribution. A uniform distribution has zero
expectation, but a finite draw from it does not have zero sample mean, and it is the drawn
sequence that gets rendered. Centering the expectation instead leaves a residual mean that
shifts the realized mean period and therefore the metric's denominator, producing the
seed-dependent drift catalogued as a known failure mode.

The centering constant is computed from the target cycles only. Guard cycles use the same
constant.

### 11.5 Period multipliers and the constraint

```text
m_k = 1 + s · z_k,    s ≥ 0
```

With `c` from §11.4, `mean_{k=0..N−1} m_k = 1` exactly (to floating-point). The sign of
`s` is fixed nonnegative; a negative scale would produce the same metric with mirrored
deviates and is not a separate solution.

Two constraints, with deliberately different domains:

```text
|m_k − 1| ≤ max_period_deviation_pct / 100        over target cycles k = 0 … N−1
m_k > 0                                           over ALL cycles, guards included
```

The deviation bound is evaluated over the target cycles only, because those are the
cycles the declared metric covers and because their `z` values are fully known before the
scale is solved — making `s_max` a deterministic function of `N` rather than of how many
guard cycles the decimator happened to need. Positivity is absolute: a nonpositive
multiplier makes a cycle undefined wherever it occurs, and is
`E_NONPOSITIVE_PERIOD_MULTIPLIER`.

**Constraint handling MUST NOT clip individual multipliers.** Clipping alters the finite
sequence after the metric was solved for, so the realized metric silently misses the
target — and the miss is invisible unless the metric is recomputed. Instead, the feasible
scale interval is bounded:

```text
s_max = (max_period_deviation_pct / 100) / max_{k=0..N−1} |z_k|
```

and if the target cannot be reached within `[0, s_max]`, the specification is rejected
(§11.7). Reducing the target silently is forbidden.

Degenerate case: if `max_{k} |z_k| = 0` — every centered deviate identical, so no scale
produces any perturbation — then a nonzero target is `E_JITTER_TARGET_INFEASIBLE` and a
zero target is satisfied by `s = 0`. `s_max` is never evaluated as `0/0`.

### 11.6 Solving the scale **[C]**

The renderer MUST solve for `s` by monotone bisection on `[0, s_max]` against the metric
of §11.1 **evaluated on the realized period sequence**, not on a closed-form
approximation. Termination, frozen:

```text
|J_realized(s) − target| ≤ 1e-9 percentage points     OR     bracket width ≤ 1e-15 · s_max
```

with a cap of 200 iterations. The analytic release threshold is 1e-6 percentage points, so
this leaves three orders of magnitude of margin.

**Analytic cross-check [D].** For a stationary baseline `F0 = f` with no flutter, the
period of cycle `k` is exactly `T_k = m_k / f`, so `mean(T) = 1/f` and

```text
J_local(s) = 100 · s · mean_{k=1..N−1} |z_k − z_{k−1}|
```

— exactly linear in `s`. This gives a closed-form initial bracket and an independent
check on the solver, verified over 200 random sequences to a relative error below 1e-9. It
does **not** replace the solver: with a nonstationary baseline the relation is not linear,
and the solver must remain the same code path in both cases.

Apply the resolved `m_k` to the scheduler of §5, then record the resulting intended
continuous periods before any samples are generated.

### 11.7 Fixed-point resolution of the cycle count **[T, src-spec §4.9; procedure is C]**

`N` depends on the schedule, and the schedule depends on `s`, which depends on `N`.
Resolve by fixed-point iteration:

```text
N⁽⁰⁾ ← number of complete cycles in [0, duration_s] under the unperturbed schedule (all m_k = 1)
repeat for i = 0, 1, 2, …:
    draw z^raw_0 … z^raw_{N⁽ⁱ⁾−1} as the stream prefix; center them (§11.4)
    solve s on [0, s_max] (§11.5, §11.6)
    build the schedule of §5 with those m_k, extending with guard cycles as needed
    N⁽ⁱ⁺¹⁾ ← number of complete cycles in [0, duration_s] under that schedule
until N⁽ⁱ⁺¹⁾ = N⁽ⁱ⁾
```

Iteration cap: 16. Non-convergence — including a two-cycle oscillation — is
`E_JITTER_CYCLE_COUNT_UNSTABLE` (§17); it MUST NOT be resolved by picking one of the
oscillating values.

Nonzero jitter requires `N ≥ 2` target cycles; fewer is
`E_JITTER_INSUFFICIENT_CYCLES`. If the target cannot be bracketed within `[0, s_max]`,
that is `E_JITTER_TARGET_INFEASIBLE`. A structured error is always the answer; silently
reducing the target is never the answer.

**Zero target.** `jitter_local_pct = 0` sets `s = 0` and `m_k = 1` for every cycle. The
`jitter` stream is not consumed, no fixed-point iteration runs, and `N` is read directly
off the unperturbed schedule. This is stated rather than left implied because "does a
zero-target control still advance its stream?" is exactly the kind of question that
produces two divergent implementations; here the answer is no, and it is observationally
irrelevant only because the streams are independent by construction (§10.2).

Resolve **jitter before shimmer**, because jitter determines the event count that shimmer
depends on.

### 11.8 Render-global targeting is intentional **[C]**

Exact finite-region targeting makes the perturbation sequences render-global: extending
`duration_s` changes `N`, hence the centering constant and the solved scale, hence earlier
multipliers. `cascade-klatt-v1` therefore does **not** promise streaming-prefix stability
for jitter or shimmer. It does promise named-stream independence (§10.2) and
aspiration-prefix stability. Both promises are tested; do not conflate them.

### 11.9 Time-varying baseline `F0`

The renderer MAY apply the same multipliers when the baseline moves, but strict
local-jitter conformance is then measured after removing the known baseline period
trajectory. The release gate requires strict jitter validation only for stationary or
explicitly detrended profiles.

**Never** add jitter by perturbing sample indices after waveform generation. That is
resampling: it mixes timing perturbation with spectral distortion and invalidates every
downstream measurement.

### 11.10 Recorded quantities

The manifest MUST record, for jitter: `N`, the centering constant `c`, the solved scale
`s`, the achieved metric, the realization-region bounds, the guard-cycle count, and the
number of fixed-point iterations used.

---

## 12. Local shimmer

### 12.1 Metric definition **[T, PRAAT-SHIMMER]**

The public control is `shimmer_local_pct`, using Praat's local shimmer definition over
per-cycle pulse amplitudes `A_0 … A_{N−1}`:

```text
S_local = 100 × mean_{k=1..N−1} |A_k − A_{k−1}| / mean_{k=0..N−1} A_k       [%]
```

The **strict source-domain target is defined on the multiplier sequence itself**:
`A_k ≡ q_k`. The metric is scale-free, so any constant factor cancels — which is exactly
why the target can be stated on the multipliers rather than on measured pulse peaks. The
peak of the pre-radiation flow pulse of cycle `k` equals `q_k · g_voice` only while the
voicing-gain trajectory is constant; under a moving gain the two differ, and the strict
target remains the multiplier sequence. A validation layer measuring pulse peaks under a
moving gain is measuring something else and MUST say so.

KLSYN88 modelled flutter but did **not** model shimmer [KK90]. Shimmer here is a modern,
explicitly defined extension, not a transcription.

### 12.2 Deterministic deviates and centering **[T, src-spec §4.10]**

`distribution: log_uniform` is the only distribution defined for shimmer in
`cascade-klatt-v1`; the name describes the resulting *multiplier* distribution, obtained
from uniform deviates in the log domain. Cycle `k` uses the `(k+1)`-th output of the
`shimmer` stream mapped exactly as in §11.3 (no `√3`), then centered on the exact finite
target-cycle sequence exactly as in §11.4, yielding `z_k`.

### 12.3 Log-domain generation and exact mean-one renormalization

For a trial scale `s ≥ 0`:

```text
q_raw,k = exp(s · z_k)                                   for all k ≥ 0 (guards included)
Q       = mean_{k=0..N−1} q_raw,k                        (target cycles only)
q_k     = q_raw,k / Q                                    for all k ≥ 0
```

The order of operations above is normative: center first, exponentiate, then renormalize.
Centering and renormalization are algebraically redundant with each other but not
numerically identical, and the golden hashes depend on which one runs.

Renormalization happens **at every trial value of `s`**, not once after solving. This is
what makes `mean_{k=0..N−1} q_k = 1` exact at the solution, which in turn is what makes
shimmer leave the requested mean voicing gain untouched: a mean-one multiplier on a
unit-peak pulse changes cycle-to-cycle amplitude without changing mean level. The
analytic requirement is `|mean(q) − 1| ≤ 1e-12`.

Positivity is automatic — `exp` is positive — so shimmer, unlike jitter, cannot produce an
invalid cycle.

### 12.4 Constraint and solving

Constraint, over target cycles `k = 0 … N−1` for the same reason as §11.5:

```text
|q_k − 1| ≤ max_amplitude_deviation_pct / 100
```

Individual `q_k` MUST NOT be clipped after solving, for the same reason as §11.5. No
positivity constraint is needed here (§12.3).

Both the realized metric and the constraint's `max_k |q_k − 1|` are increasing in `s` for
this construction. The renderer MUST bisect on `s` over `[0, s_hi]`, where `s_hi` is the
largest scale satisfying the deviation constraint (itself found by bisection on the
constraint), with the same termination rule as §11.6: `|S_realized(s) − target| ≤ 1e-9`
percentage points, or bracket width `≤ 1e-15 · s_hi`, capped at 200 iterations. The solver
MUST verify monotonicity by checking that the metric is nondecreasing across the
bisection's evaluated points; a violation is `E_SHIMMER_METRIC_NONMONOTONE` rather than a
silently accepted root.

If the target cannot be bracketed without violating `max_amplitude_deviation_pct`, reject
with `E_SHIMMER_TARGET_INFEASIBLE`. The same degenerate case as §11.5 applies: if every
centered deviate is identical then no scale perturbs anything, so a nonzero target is
infeasible and a zero target is met by `s = 0`.

**Zero target.** `shimmer_local_pct = 0` sets `s = 0` and `q_k = 1` for every cycle, and
the `shimmer` stream is not consumed — the same rule, for the same reason, as §11.7.

### 12.5 Cycle count comes from jitter

Shimmer uses the **final** complete-cycle count `N` and realization region resolved by the
event scheduler after jitter is fixed (§11.7). Shimmer does not run its own fixed-point
iteration: amplitude does not move cycle boundaries. Nonzero shimmer requires `N ≥ 2`;
fewer is `E_SHIMMER_INSUFFICIENT_CYCLES`.

`q_k` is latched at cycle start (§6) and multiplies the entire normalized flow pulse for
that cycle (§7.3).

### 12.6 Recorded quantities and the observability caveat

The manifest MUST record the centering constant, the normalization factor `Q`, the solved
scale, the achieved metric, and the target cycle count.

The full-waveform shimmer estimate is confounded by tract ringing, formant phase, noise,
and cycle-boundary estimation. Therefore: exact conformance is required at the
source-event layer; black-box shimmer conformance is required only in the safe
perturbation profile; and difficult cases may be `inconclusive` but MUST NOT be reported
as exact (charter §3.7, §3.8).

---

## 13. Klatt three-sine flutter

**[T, KK90]** Implement the KLSYN88 flutter formula exactly:

```text
Δf0(t) = (FL / 50) × (F0(t) / 100)
         × [ sin(2π · 12.7 · t) + sin(2π · 7.1 · t) + sin(2π · 4.7 · t) ]     Hz
```

where `FL = flutter_amount_pct` and `F0(t)` is the **baseline** trajectory value at `t`
(never the jittered instantaneous value). Time origin is render start, `t = 0`. The
factored form of §5.1 is the same expression and is the preferred implementation.

**Flutter is not jitter.** It is deterministic low-rate frequency modulation with no
stochastic component and no PRNG stream. A flutter-only render MUST be bit-identical
across seeds. Conversely, measuring local jitter on a flutter-only render yields a nonzero
value unless the deterministic baseline is removed first; that is a property of the metric,
not a renderer defect, and reports MUST distinguish raw period variation from detrended
stochastic jitter.

Validation MUST cover: time-domain agreement with the formula; spectral lines at 4.7, 7.1,
and 12.7 Hz in the detrended `F0` modulation; linear scaling with `FL` and with baseline
`F0`; and independence from the jitter seed.

---

## 14. Five-section formant cascade

### 14.1 Coefficient form **[T, KLA80]**

Each formant is a second-order resonator. For frequency `F`, bandwidth `B`, and sample
period `T_s = 1/fs` (the cascade runs at the final rate):

```text
C   = −exp(−2π B T_s)
B_c =  2 exp(−π B T_s) · cos(2π F T_s)
A   =  1 − B_c − C

y[n] = A x[n] + B_c y[n−1] + C y[n−2]
```

These three lines are normative as written. Note the signs: `B_c` is a **positive**
feedback coefficient and `C` is **negative**, so the transfer function is
`A / (1 − B_c z⁻¹ − C z⁻²)`. A reader consulting [KLA80] directly must reconcile its
published convention with this one; where they appear to differ, this document governs
and §14.2 is the check that settles it.

### 14.2 Equivalent pole form **[T, KLA80]**

```text
r = exp(−π B / fs)
θ = 2π F / fs
poles = r · e^{±jθ}
```

These are the same filter: the denominator `1 − B_c z⁻¹ − C z⁻²` has roots `r e^{±jθ}`,
since the root sum `2r cos θ = B_c` and the root product `r² = −C`. Because `B > 0` gives
`r < 1` strictly, every accepted section is stable by construction — stability is a
consequence of the parameter bounds, not something to be checked and repaired.

With fixed parameters, `A` gives each section exactly unity DC gain, since
`H(1) = A/(1 − B_c − C)` and `A = 1 − B_c − C`.

### 14.3 Ordering, state, and evaluation

- The five sections are applied in **ascending formant order** (section 1 = F1 … section
  5 = F5). Cascade order is unobservable for time-invariant coefficients and observable
  for time-varying ones; it is frozen either way.
- Each section holds its own `(y[n−1], y[n−2])`, initialized to zero at render start.
- **State is preserved across coefficient updates.** Recomputing coefficients never
  touches state. This is the single most common source of clicks at knots.
- Coefficients are evaluated on the 8-sample midpoint block grid on the production path and per
  sample on the reference path (§3.3, ADR-006). For time-invariant parameters the two
  paths execute the same recursion and MUST agree bit-exactly.
- A numerically stable direct-form or transposed-direct-form structure MUST be used, in
  `f64`, with a scalar reference implementation retained permanently even if a vectorized
  path is added.

### 14.4 Rejection and failure

Reject at validation time: `F ≥ fs/2`, `F ≤ 0`, `B ≤ 0`, nonfinite `F` or `B`, nonfinite
coefficients, or formants not strictly ordered at any resolved time (§4.4). Detect NaN or
infinity in the output and fail immediately rather than writing a file — a nonfinite
sample on valid safe-domain input is a P1 defect (charter §5).

### 14.5 A cascade peak is not a pole **[T, KLA80 p. 985]**

A cascade magnitude peak is not guaranteed to occur exactly at any individual pole
frequency: overlapping resonances and the slope imposed by neighbouring sections move the
observed maximum. **The nominal formant controls are pole parameters.** Correctness is
never defined as "the FFT peak is exactly `F_i`", and the requested pole frequency MUST
NOT be biased so that a spectral maximum or an LPC root lands on the target. Klatt's own
linear-prediction tracks contained extra and missing points relative to the synthesizer's
poles [KLA80]. The same warning applies to bandwidth: the −3 dB width of a peak in the
full cascade is generally not the section's nominal `B`.

---

## 15. Oversampling and decimation

### 15.1 Factors and rationale **[T, src-spec §4.13; ADR-003]**

The glottal closure and the differentiated source contain substantial energy near and
above the final Nyquist frequency (§7.2: the pulse derivative is discontinuous at
closure). Rendered at base rate this energy aliases, and to a blind analyzer aliased
energy is indistinguishable from aspiration noise or reduced HNR — corrupting exactly the
metrics this project exists to validate. Hence: **8× default**, **4× development-only**
(refused for release conformance artifacts), **16× reference convergence mode**.

Only the periodic path is oversampled. It is decimated before the source mix (§2.1). The
aspiration stem is generated at the final rate (§10.4). Periodic and aspiration stems then
enter identical base-rate cascade schedules.

8× sufficiency is a claim backed by the 8×-versus-16× convergence evidence, not an axiom;
any change to the source model that adds high-frequency energy reopens it.

### 15.2 Decimator definition **[C, per ADR-003]**

A linear-phase (symmetric, odd-length) Kaiser-window FIR low-pass, designed once per
oversampling factor `M` in oversampled normalized frequency (cycles/sample):

```text
passband edge   f_p = 0.45 / M          (= 0.45·fs in final-rate coordinates)
stopband edge   f_s = 0.50 / M          (= 0.50·fs)
cutoff          f_c = (f_p + f_s)/2 = 0.475 / M
design attenuation  A_design = 105 dB
Kaiser parameter    β = 0.1102 · (A_design − 8.7) = 10.61226
tap count           L₀ = ceil( (A_design − 7.95) / (2.285 · 2π · (f_s − f_p)) ) + 1
                    L  = L₀ if L₀ is odd, else L₀ + 1
group delay         G = (L − 1) / 2        oversampled samples (an integer)
```

Coefficients, with `n = 0 … L−1` and `ν = n − G`:

```text
h_raw[n] = 2 f_c · sinc(2 f_c ν) · I₀( β · sqrt(1 − (ν/G)²) ) / I₀(β)
h[n]     = h_raw[n] / Σ_{n=0}^{L−1} h_raw[n]        (sum accumulated in ascending n, f64)
```

where `sinc(x) = sin(πx)/(πx)` with `sinc(0) = 1`, and `I₀` is the zeroth-order modified
Bessel function of the first kind. The final division gives unity DC gain to within a few
ulp (measured ≤ 2e-15 absolute).

`A_design = 105 dB` carries deliberate margin over the 100 dB requirement, because the
Kaiser order estimate is approximate and a design at exactly 100 dB measures 99.90 dB at
`M = 4` — i.e. it fails. Resulting constants and measured response:

| `M` | `L` (taps) | `G` (os samples) | Passband ripple | Stopband attenuation |
|---:|---:|---:|---:|---:|
| 4 | 543 | 271 | 9.28e-5 dB | 104.95 dB |
| 8 | 1083 | 541 | 9.68e-5 dB | 104.69 dB |
| 16 | 2165 | 1082 | 9.67e-5 dB | 104.64 dB |

against requirements of ≤ 0.01 dB ripple and ≥ 100 dB attenuation.

### 15.3 The coefficient vector is a pinned artifact

`I₀` and `sinc` are library functions; two implementations designing the filter
independently would agree only to within their math libraries' rounding. The coefficient
vector for each `M` is therefore checked into the repository as a `f64` little-endian
array, its SHA-256 is **verified at import time**, and the digests are recorded in the
coefficient artifact index and in every render manifest. An independent implementation
MUST load the checked-in vector rather than redesign the filter. If a fresh design ever
produces different coefficients — because a NumPy/SciPy Bessel implementation shifted, say
— the renderer fails loudly rather than silently changing every render (ADR-003).

Model-v1 fixes the *design*; the digest is produced with the artifact in PR 1 and lives
with it. Do not transcribe a digest into this document, where it would drift.

### 15.4 Decimation, delay compensation, and edges **[C]**

Let `x_os[k]` be the oversampled periodic signal after the tilt filter, with `x_os[k] = 0`
for `k < 0` (silence before render start — the source genuinely does not exist there; this
is not padding). Then

```text
periodic[n] = Σ_{i=0}^{L−1} h[i] · x_os[n·M + G − i]        for n = 0 … N_out−1
```

The `+G` shift is exact linear-phase delay compensation: the output sample at index `n`
corresponds to input time `n/fs` with no fractional residue, because `G` is an integer
number of oversampled samples. Consequently:

- the oversampled source MUST be generated for `k = 0 … (N_out−1)·M + G`, i.e. `G`
  oversampled samples beyond the last output instant. Cycles overlapping that trailing
  guard are guard cycles (§11.2);
- for the earliest outputs the taps reach to negative indices and read zeros, so the first
  output samples contain the filter's pre-ring in response to the source onset. This is
  the declared startup behaviour; it MUST NOT be masked by a fade;
- no trimming decision is left to the implementation — the formula above *is* the trim.

The manifest MUST report `L`, `G`, the initial trimmed delay (`G` oversampled samples,
equivalently `G/M` final-rate samples — generally fractional, so report the oversampled
integer as the authoritative value), and the trailing-guard generation length (`G`
oversampled samples).

### 15.5 Convergence requirement

8× output MUST converge to the 16× reference within the aliasing/convergence thresholds of
the validation profile. Alignment for that comparison may compensate only *documented,
analytic, parameter-free* delays, and the declared edge trim. It MUST NOT fit or remove a
global gain, a phase equalizer, or any spectral correction — the radiation normalization is
exact by contract (§8.1), so a gain fit would be hiding a defect.

**Which delays are documented and analytic.** Two, not one:

1. the decimator group delay `G` of §15.4, an exact integer number of oversampled samples;
2. the radiation first difference of §8.1, which runs at `fs_os` and therefore carries a
   group delay of exactly half an oversampled sample, `1/(2·fs_os)`. That value differs
   between oversampling factors — 0.651 µs between `M = 8` and `M = 16` at `fs = 48 kHz` —
   so two renders of the same voice at different factors are genuinely offset in time by a
   known constant before any resampling error is considered.

Failing to compensate (2) makes the comparison measure a time shift rather than the
resampling behaviour it is meant to bound: at 1 kHz that shift alone contributes about
−48 dB, which would swamp a −70 dB threshold and would be misread as a decimator defect.
Compensating it is legitimate precisely because it is analytic and has no free parameter,
which is the same reason `G` may be compensated. The compensation is a pure phase rotation
of `exp(+j 2π f Δt)` with the analytic `Δt`; it MUST NOT alter any magnitude.

*(Coordinator amendment, 2026-08-02, resolving a defect found during Gate 1 decimator
verification; see `DECISIONS.md` D-037.)*

---

## 16. Output, export, and the manifest

### 16.1 Output stage

After the cascade, apply `g_out` per sample (§9). Then run the headroom policy: the
default is `error` when `|sample| > 1.0` for float export, or when integer export would
clip. `warn` and `allow` exist; none of them changes a sample value. Nothing in this model
normalizes, compresses, limits, dithers, or fades.

### 16.2 Export

The reference artifact is a **32-bit floating-point mono WAV** at `fs`. Optional 16-bit or
24-bit PCM export MAY exist, but any dither or quantization is a **named, versioned
post-process** recorded in the manifest — never an implicit part of writing a file.

### 16.3 Manifest quantities

Beyond the reproducibility fields of charter §3.6, the render manifest MUST report:

**Levels and integrity**
- peak sample;
- true-peak estimate, if implemented;
- RMS over the full render and over the reported steady-state region;
- DC offset;
- count of clipped samples and count of nonfinite samples (both MUST be 0 under the
  default policy, and a nonzero nonfinite count is always a failure);
- initial trimmed delay and trailing-guard length, in oversampled samples (§15.4).

**Model identity and resolved configuration**
- `model_version`, `schema_version`, resolved trajectory knots;
- `fs`, `M`, decimator `L`, `G`, and coefficient SHA-256;
- block length (8, ADR-006 Amendment 1) and which path (block or per-sample reference)
  produced the output;
- PRNG algorithm identifier, domain string, per-stream initial states, and the number of
  values consumed from each stream.

**Perturbation resolution** (§11.10, §12.6)
- `N`, realization-region bounds, guard-cycle count, fixed-point iteration count;
- jitter: centering constant, solved scale, achieved metric;
- shimmer: centering constant, normalization factor, solved scale, achieved metric, and
  `mean(q) − 1`.

The steady-state region reported by the renderer is, by model default,
`[d, duration_s − d]` with `d = min(0.2 s, 0.2 · duration_s)`. This is a manifest
convenience only: a validation profile owns the analysis region used for conformance and
MUST state it independently, and a report MUST NOT silently substitute one for the other.

---

## 17. Structured error conditions

The renderer MUST fail with a structured, machine-readable error — never a silently
adjusted target, a clipped multiplier, or a partial file — for each condition below. The
error envelope is owned by the schema/CLI layer; the identifiers and their trigger
conditions are owned here.

The identifiers below are realized as `klattwerk.model.errors.ModelErrorCode`, which is
the canonical enum: drop the `E_` prefix and lowercase to get the member and its
serialized value. That module additionally carries the section-validity codes required by
§14.4, which have no entry in this table because their trigger conditions are stated there.
*(Coordinator amendment, 2026-08-02.)*

| Identifier | Condition |
|---|---|
| `E_JITTER_TARGET_INFEASIBLE` | Requested `jitter_local_pct` unreachable within `[0, s_max]` under `max_period_deviation_pct` (§11.5) |
| `E_JITTER_CYCLE_COUNT_UNSTABLE` | Fixed-point iteration on `N` did not converge within 16 iterations (§11.7) |
| `E_JITTER_INSUFFICIENT_CYCLES` | Nonzero jitter target with `N < 2` complete cycles (§11.7) |
| `E_SHIMMER_TARGET_INFEASIBLE` | Requested `shimmer_local_pct` unreachable under `max_amplitude_deviation_pct` (§12.4) |
| `E_SHIMMER_INSUFFICIENT_CYCLES` | Nonzero shimmer target with `N < 2` complete cycles (§12.5) |
| `E_SHIMMER_METRIC_NONMONOTONE` | Realized shimmer metric not nondecreasing across the bisection's evaluated scales (§12.4) |
| `E_CYCLE_SOLVE_NONCONVERGENT` | Cycle-boundary root solve exceeded 200 iterations without meeting the §5.4 criterion |
| `E_NONPOSITIVE_INSTANTANEOUS_FREQUENCY` | `f_inst(t) ≤ 0` at an evaluated instant (§5.1) |
| `E_NONPOSITIVE_PERIOD_MULTIPLIER` | Any `m_k ≤ 0` after solving (§11.5) |
| `E_NONFINITE_SAMPLE` | NaN or infinity detected anywhere in the render path (§14.4) |
| `E_HEADROOM_EXCEEDED` | Absolute sample value exceeds 1.0 under `headroom_policy: error` (§16.1) |
| `E_DECIMATOR_COEFFICIENT_MISMATCH` | Checked-in decimator coefficient SHA-256 did not verify at import (§15.3) |
| `E_DEV_OVERSAMPLING_IN_RELEASE` | `oversample_factor = 4` used to produce a release-conformance artifact (§15.1) |

---

## 18. Frozen constants

Every magic number in `cascade-klatt-v1`, in one place. Changing any of them requires a
new `model_version`.

| Constant | Value | Where | Tag |
|---|---|---|---|
| Pulse normalization factor | `27/4` | §7.2 | [D] |
| Pulse peak location | `x = 2/3` | §7.2 | [D] |
| Pulse closure slope | `u'(1) = −27/4` | §7.2 | [D] |
| Radiation normalization reference | 1000 Hz | §8.1 | [C] |
| Radiation gain | `g_r = 1/(2 sin(π·1000/fs_os))` | §8.1 | [D] |
| Tilt reference frequency | 3000 Hz | §8.2 | [T, KK90] |
| Tilt pole solution | `a = 1/(β + √((β−1)(β+1)))`, `β − 1 = (1−c)G²/D` | §8.2 | [D] |
| Tilt bypass | `T = 0 ⇒ a = 0`, exact identity | §8.2 | [C] |
| dB→amplitude conversion | `g = 10^(dB/20)` | §9 | [C] |
| PRNG | xoshiro256\*\* | §10.1 | [T] |
| PRNG domain string | `klattwerk-rng-stream-v1` (23 bytes) + `0x00` | §10.2 | [C] |
| Seed encoding | `U64_LE`, followed by `0x00` before the stream name | §10.2 | [C] |
| State load | 4 × LE64 in digest order into `s[0..3]` | §10.2 | [C] |
| All-zero-state remap | set the least-significant bit of `s[0]` | §10.2 | [C] |
| Reserved stream names | `aspiration`, `jitter`, `shimmer` | §10.2 | [C] |
| Uniform mapping | `k = w >> 11`, `u = k·2⁻⁵³`, `z = 2u − 1` | §10.3 | [C] |
| Noise variance factor | `√3` (aspiration only; **not** jitter/shimmer deviates) | §10.3, §11.3 | [C] |
| Flutter modulation frequencies | 12.7, 7.1, 4.7 Hz | §13 | [T, KK90] |
| Flutter scaling divisors | `FL/50 × F0/100` ≡ `F0·FL/5000` | §5.1, §13 | [T, KK90] |
| Cascade sections | 5, ascending formant order | §14.3 | [T, KLA80] |
| Block length | 8 base-rate samples; block `j` spans `[8j/fs, 8(j+1)/fs)`, coefficients evaluated at midpoint sample `8j+4` | §3.3 | [C, ADR-006] |
| Oversampling factors | 4 (dev) / 8 (default) / 16 (reference) | §15.1 | [C, ADR-003] |
| Decimator passband edge | `0.45 · fs` | §15.2 | [C] |
| Decimator stopband edge | `0.50 · fs` | §15.2 | [C] |
| Decimator cutoff | `0.475 · fs` | §15.2 | [C] |
| Decimator design attenuation | `A_design = 105 dB` | §15.2 | [C] |
| Kaiser β | `0.1102·(105 − 8.7) = 10.61226` | §15.2 | [C] |
| Decimator taps / group delay | `L = 543 / 1083 / 2165`, `G = 271 / 541 / 1082` for `M = 4 / 8 / 16` | §15.2 | [C] |
| Decimation alignment | `periodic[n] = Σ h[i]·x_os[nM + G − i]` | §15.4 | [C] |
| Cycle-solve tolerance | `1e-13 · max(1, Mc_k)` cycles, or bracket at 1 ulp; 200 iterations | §5.4 | [C] |
| Perturbation solve tolerance | `1e-9` percentage points, 200 iterations | §11.6, §12.4 | [C] |
| Cycle-count fixed-point cap | 16 iterations | §11.7 | [C] |
| Minimum cycles for a perturbation target | 2 | §11.7, §12.5 | [T, PRAAT-JITTER] |
| Realization region | `[0, duration_s]` | §11.2 | [C] |
| Output sample count | `N_out = round(duration_s × fs)`, half-to-even | §3.2 | [C] |
| Manifest steady-state region default | `[d, duration_s − d]`, `d = min(0.2 s, 0.2·duration_s)` | §16.3 | [C] |
| Reference export format | float32 mono WAV | §16.2 | [C] |
| Numeric type | IEEE-754 binary64 throughout | §1.3 | [C] |

---

## 19. Provenance summary

| Construct | Origin | Tag |
|---|---|---|
| Cascade topology, second-order resonator equations, line-segment contours | Klatt 1980 [KLA80] | [T] |
| "Cascade peak ≠ pole" caution, LP tracks with extra/missing points | Klatt 1980 [KLA80] p. 985 | [T] |
| Polynomial open-phase flow pulse `a t² − b t³` | Klatt & Klatt 1990 [KK90] | [T] |
| Unit-peak normalized form `u(x) = (27/4)(x² − x³)` and the 27/4 derivation | project derivation from [KK90] | [D] |
| Radiation folded into the periodic source; aspiration left flat | Klatt & Klatt 1990 [KK90] | [T] |
| Exact 1 kHz radiation normalization `g_r` | project derivation and convention | [D]/[C] |
| Tilt as attenuation in dB at 3 kHz | Klatt & Klatt 1990 [KK90] | [T] |
| One-pole unity-DC realization and the closed-form stable pole solution | project derivation | [D] |
| Three-sine flutter formula and its constants | Klatt & Klatt 1990 [KK90] | [T] |
| Factored flutter form `f_base·(1 + FL·S/5000)` and its positivity bound | project derivation | [D] |
| Local jitter definition | Praat manual [PRAAT-JITTER]; framework in [PT90] | [T] |
| Local shimmer definition | Praat manual [PRAAT-SHIMMER]; framework in [PT90] | [T] |
| Finite-sequence centering, scale solving, fixed-point cycle count, realization region, guard cycles | project derivation and convention | [D]/[C] |
| Shimmer as a modelled control at all (KLSYN88 did not model it) | project extension, noted in [KK90] | [C] |
| xoshiro256\*\* generator | Blackman & Vigna, published algorithm | [T] |
| SHA-256 named-stream derivation, mapping, all-zero remap | project convention (ADR-002) | [C] |
| Kaiser-window FIR design formulas (β, order estimate) | standard Kaiser window method | [T] |
| Decimator edge specification, `A_design`, alignment, guard rules | project convention (ADR-003) | [C] |
| Tap order, gain semantics | project convention (ADR-004) | [C] |
| Block evaluation cadence | project convention (ADR-006) | [C] |

`PROVENANCE.md` carries the source-by-source record; this table is the model-level index
into it.

### References

**[KLA80]** D. H. Klatt, "Software for a cascade/parallel formant synthesizer," *JASA* 67(3), 971–995, 1980. https://doi.org/10.1121/1.383940 — resonator equations pp. 973–974 (Eqs. 1–3); LP/pole caution p. 985.
**[KK90]** D. H. Klatt and L. C. Klatt, "Analysis, synthesis, and perception of voice quality variations among female and male talkers," *JASA* 87(2), 820–857, 1990. https://doi.org/10.1121/1.398894 — KLGLOTT88 pulse, source-tap organization, tilt, aspiration, flutter pp. 838–839; OQ/tilt/aspiration interpretation pp. 844–846.
**[PRAAT-JITTER]** P. Boersma and D. Weenink, "Voice 2. Jitter," *Praat Manual*. https://www.fon.hum.uva.nl/praat/manual/Voice_2__Jitter.html (accessed 2026-08-01) — normative source for the public local-jitter formula.
**[PRAAT-SHIMMER]** P. Boersma and D. Weenink, "Voice 3. Shimmer," *Praat Manual*. https://www.fon.hum.uva.nl/praat/manual/Voice_3__Shimmer.html (accessed 2026-08-01) — normative source for the public local-shimmer formula.
**[PT90]** N. B. Pinto and I. R. Titze, "Unification of perturbation measures in speech signals," *JASA* 87(3), 1278–1289, 1990. https://doi.org/10.1121/1.398803 — why the exact perturbation definition and detrending rule must be frozen before comparison.
**[BOE93]** P. Boersma, "Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound," *Proc. Institute of Phonetic Sciences* 17, 97–110, 1993 — HNR depends on settings, band, and signal assumptions; cited in §9 for why aspiration gain is not HNR.
