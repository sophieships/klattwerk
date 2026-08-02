# klattwerk — architecture & module contracts

klattwerk is a modern implementation of Dennis Klatt's cascade formant synthesizer
(Klatt 1980, JASA; Klatt & Klatt 1990), built as a clean Python library with an
analysis-by-synthesis validation loop: everything the engine renders is measured
back by an independent analysis module, so correctness is asserted, not assumed.

Target use: audible voice targets for voice training (render "your voice, with
resonance shifted"), voice-quality experimentation (breathy/creaky/pressed), and
ground-truth stimuli for acoustic measurement tools.

## Signal flow

```
ParamTrack ──sample at frames──► params (frame-rate arrays)
                                    │
                     ┌──────────────┴───────────────┐
                     ▼                              ▼
     source.generate_source()               filters.apply_cascade()
     KLGLOTT88 voiced pulses                 F1..F5 Klatt resonators
     + tilt + flutter/jitter/shimmer         (frame-varying coeffs,
     + aspiration noise                       state carried across frames)
                     │                              ▲
                     └── voiced + aspiration ───────┘
                                    │
                          filters.radiation()  (first difference)
                                    │
                            gain (dB, frame-rate)
                                    │
                                 waveform
```

`synth.synthesize()` owns this pipeline. `analyze.py` is the referee: it measures
F0, formants, tilt, and HNR from audio alone and MUST NOT import from `source`,
`filters`, or `synth` (a shared bug must not be able to validate itself). It may
use numpy/scipy freely.

## Shared conventions (already frozen in `params.py` / `util.py` — do not edit)

- `SynthConfig`: sample_rate 44100, frame_ms 5.0; `hop`, `n_samples(duration)`,
  `frame_times(duration)`.
- `ParamTrack.sample(times)` → dict of frame-rate arrays for all `PARAM_NAMES`.
- Amplitudes (`av`, `ah`, `gain`) in dB; `util.db_to_lin` maps 60 dB → 1.0 and
  gates `<= 0` to silence.
- `oq` ∈ (0,1); `tl` = extra dB attenuation of the voicing source at 3 kHz;
  `jitter`/`shimmer` in percent; `flutter` ∈ [0,1].
- Frame-rate parameter arrays are indexed by frame; helper for period-synchronous
  code: `frame_index = min(int(t * sample_rate / hop), n_frames - 1)`.
- Determinism: all stochastic behavior flows from an injected
  `np.random.Generator`; same seed → identical output.

## Module contracts

### `source.py` — glottal source (owner: Agent A; tests in `tests/test_source.py`)

```python
@dataclass
class SourceResult:
    voiced: np.ndarray       # flow-derivative pulse train, tilt applied, len n_samples
    aspiration: np.ndarray   # AH-scaled noise, len n_samples
    periods: np.ndarray      # realized period durations in seconds (diagnostics)

def generate_source(
    params: dict[str, np.ndarray],   # frame-rate arrays from ParamTrack.sample
    config: SynthConfig,
    n_samples: int,
    rng: np.random.Generator,
) -> SourceResult
```

- Voiced source: KLGLOTT88 polynomial flow model. Glottal flow over the open
  phase `t ∈ [0, OQ·T0]` is `Ug(t) = a·t² − b·t³` with `a, b` chosen so flow is 0
  at both ends of the open phase; the source signal is the flow **derivative**;
  closed phase is 0. Peak excitation scaled by `db_to_lin(av)`.
- Period-synchronous generation: walk time period by period; at each period start
  read `f0`, `oq`, `av`, perturbations from the current frame.
- Flutter (Klatt & Klatt 1990):
  `ΔF0(t) = (FL/50)·(F0/100)·[sin(2π·12.7t) + sin(2π·7.1t) + sin(2π·4.7t)]` Hz.
- Jitter: per-period Gaussian perturbation of the period, σ = jitter% of T0.
  Shimmer: per-period Gaussian perturbation of amplitude, σ = shimmer% (linear).
- Spectral tilt: filter the voiced source with a one-pole low-pass calibrated so
  attenuation at 3 kHz equals `tl` dB (tl varies at frame rate; piecewise-constant
  per frame is fine, carry filter state).
- Aspiration: Gaussian noise scaled by `db_to_lin(ah)`, mildly low-passed
  (voiceless breath spectrum), independent of voicing for the MVP.
- `av <= 0` → voiced all zeros; `ah <= 0` → aspiration all zeros.

Acceptance tests (write these): determinism by seed; period count ≈ duration·f0;
with jitter=flutter=0 realized periods are constant; OQ ordering (spectral
centroid of OQ=0.4 render > OQ=0.8); tl=20 attenuates ~20±4 dB at 3 kHz relative
to tl=0; amplitude gates work.

### `filters.py` — resonators & radiation (owner: Agent B; tests in `tests/test_filters.py`)

```python
def resonator_coeffs(f: float, bw: float, sample_rate: int) -> tuple[float, float, float]
    # Klatt difference equation y[n] = A·x[n] + B·y[n-1] + C·y[n-2]
    # C = -exp(-2π·bw·T); B = 2·exp(-π·bw·T)·cos(2π·f·T); A = 1 - B - C

def apply_cascade(
    x: np.ndarray,
    formants: np.ndarray,     # shape (n_frames, 5) — f1..f5 per frame
    bandwidths: np.ndarray,   # shape (n_frames, 5)
    config: SynthConfig,
) -> np.ndarray

def radiation(x: np.ndarray) -> np.ndarray   # first difference, same length
```

- `apply_cascade` processes the signal in frame blocks; per resonator use
  `scipy.signal.lfilter` with carried state (`zi`) so constant parameters produce
  output identical to a single continuous lfilter, and time-varying parameters
  update at frame boundaries without discontinuity artifacts.
- Resonators run in cascade (series), F1 through F5.

Acceptance tests: coefficient formulas vs literature values; impulse-response
spectrum peaks at F within FFT resolution; −3 dB width ≈ BW (loose tolerance);
cascade shows both peaks of two resonators; frame-blocked constant-parameter
output `allclose` to one-shot lfilter; a swept resonator's spectral peak follows
the sweep; radiation removes DC and emphasizes highs.

### `analyze.py` — independent referee (owner: Agent C; tests in `tests/test_analyze.py`)

```python
def measure_f0(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0) -> float
def measure_formants(x: np.ndarray, sr: int, n_formants: int = 3) -> list[float]
def alpha_ratio(x: np.ndarray, sr: int) -> float   # dB(1–5 kHz) − dB(50 Hz–1 kHz)
def hnr(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0) -> float
```

- `measure_f0`: frame-wise normalized autocorrelation, parabolic interpolation,
  robust aggregate (median of voiced frames). Return `nan` if undetectable.
- `measure_formants`: pre-emphasis, resample to ~10–11 kHz, LPC (Burg or
  autocorrelation), polynomial roots → formant candidates (positive frequencies,
  bandwidth below ~400–500 Hz), return the lowest `n_formants`, sorted.
- `hnr`: autocorrelation method (Boersma-style): `10·log10(r / (1 − r))` with r
  the normalized autocorrelation peak in the pitch range, aggregated over frames.
- MUST NOT import from `source`, `filters`, or `synth`. Build test signals inline
  (sinusoids, `scipy.signal.iirpeak`-filtered impulse trains with known
  resonances, noisy vs clean harmonic complexes).

Acceptance tests: 220 Hz complex → f0 within 1%; known resonances (e.g. 700/1200/
2600 Hz) recovered within ~5%; alpha_ratio ordering under tilt; hnr(clean) >
hnr(noisy); silence → nan.

### `presets.py` — voices & vowels (owner: Agent D; tests in `tests/test_presets.py`)

```python
PROFILES: dict[str, VoiceProfile]
# at least: "masc" (modal ~110-120 Hz), "fem" (modal ~210-220 Hz),
# "breathy_fem" (oq~0.75, tl~15-20, ah~45-50), "creaky_masc" (oq~0.35-0.4,
# jitter~2-3%, low f0), "bright_fem" or similar fifth voice

VOWELS: dict[str, dict[str, tuple[float, float, float]]]
# voice class → vowel → (F1, F2, F3); classes "masc" and "fem" with at least
# "a", "i", "u", "e", "o" (ɑ/i/u/ɛ/ɔ-like); Hillenbrand et al. 1995 or
# Peterson & Barney values; each VoiceProfile carries a `vowel_class` mapping
# via its name or an explicit helper — your choice, document it

def vowel_track(profile: VoiceProfile, vowel: str, duration: float) -> ParamTrack
def glide_track(profile: VoiceProfile, vowels: Sequence[str], duration: float) -> ParamTrack
def morph_track(a: VoiceProfile, b: VoiceProfile, vowel: str, duration: float) -> ParamTrack
```

- `vowel_track`: profile track with F1–F3 (and sensible B1–B3) overridden by the
  vowel table; keep profile F4/F5.
- `glide_track`: smooth piecewise-linear formant interpolation through the vowel
  sequence (equal time per segment, short steady portions at each target).
- `morph_track`: same vowel, parameters sweeping profile `a` → profile `b`
  linearly across the duration (use `VoiceProfile.lerp` at curve breakpoints).
- Small natural touches encouraged: a gentle f0 declination in vowel_track,
  short AV onset/offset ramps (~30–50 ms) to avoid clicks.

Acceptance tests: table sanity (F1<F2<F3; fem formants above masc for matching
vowels), profiles well-formed (oq∈(0,1), positive freqs), tracks build and
sample cleanly, morph endpoints match the two profiles.

### `synth.py` — the engine (wave 2)

```python
def synthesize(track: ParamTrack, config: SynthConfig = SynthConfig(), seed: int = 0) -> np.ndarray
```

Pipeline as diagrammed above; returns float64, not normalized (writers normalize).
Integration tests close the loop: for masc/fem × a/i/u, `measure_f0` within 3%,
F1/F2 within ~8% (12% for low-F1/high-f0 cells, a known LPC bias under glottal
rolloff), F3 within ~10%; `hnr` orders breathy < modal; output finite, non-silent.

Note on `alpha_ratio`: broadband band-energy ratios are confounded by aspiration
noise — strong `ah` fills 1–5 kHz, so a breathy preset can measure a *higher*
alpha ratio than a modal one even though its harmonic tilt is steeper (this is
why the clinical literature uses harmonic-based measures like H1−A3 for tilt in
breathy voice). The alpha-ratio ordering test therefore isolates the tilt
pathway by muting `ah` on both tracks; `hnr` carries the breathiness ordering on
the full presets.

### `cli.py` + `web/` (wave 2)

Typer CLI: `vowel`, `glide`, `morph`, `render` (track JSON), `demo`, `validate`,
`serve`. FastAPI control room: presets + sliders → rendered WAV in the browser.
Details in the wave-2 briefs.

## Working agreements for implementer agents

- Own ONLY your assigned module file + test file. Never edit `params.py`,
  `util.py`, `pyproject.toml`, `__init__.py`, other agents' files, or this spec.
- No git commands of any kind — the orchestrator reviews and commits.
- Environment is pre-synced: run `uv run pytest tests/test_<yours>.py -q` and
  `uv run ruff check src/klattwerk/<yours>.py tests/test_<yours>.py`.
- NumPy-style docstrings, full type hints, ruff-clean.
- If a contract detail seems wrong, implement your best judgment and flag it in
  your final report rather than editing shared files.
