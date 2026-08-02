# klattwerk

A modern Klatt-style parametric voice synthesizer with analysis-by-synthesis
validation.

klattwerk is a clean-room Python implementation of Dennis Klatt's cascade
formant synthesizer (Klatt 1980, *JASA*; Klatt & Klatt 1990) — the design that
became DECtalk. You describe a voice as parameters: fundamental frequency, five
formant frequencies and bandwidths, open quotient, spectral tilt, aspiration,
jitter, shimmer, flutter. klattwerk renders it as audio, and then — this is the
point — measures its own output with an independent analysis module and proves
the render hit its targets.

## Why it exists

- **Audible voice targets.** A morph track renders a sustained vowel whose
  voice identity sweeps continuously from one profile to another (masc → fem,
  creaky → breathy, anything → the androgynous middle). For voice training,
  hearing a target beats reading a number off a meter.
- **Ground-truth stimuli.** Every render comes from known parameters, so
  klattwerk doubles as a stimulus generator for testing acoustic measurement
  tools: synthetic voices with known F0, formants, tilt, and perturbation.
- **Falsifiable DSP.** `analyze.py` (NCCF pitch, LPC formants, HNR, spectral
  balance) is firewalled from the synthesis modules — it never imports them, so
  a shared bug cannot validate itself. The test suite renders the voice grid
  and asserts the measurements land.

## Quickstart

```sh
uv sync
uv run klattwerk demo          # render the listening suite into demos/
uv run klattwerk serve         # web control room at http://127.0.0.1:8641
uv run klattwerk validate      # prove the engine hits its targets
```

`klattwerk validate` renders masc/fem × /ɑ i u/ and measures the output with
the independent referee. Shipped results (0.8 s, seed 0):

| Cell   | F0 err | F1 err | F2 err | F3 err |
|--------|-------:|-------:|-------:|-------:|
| masc ɑ | +0.5%  | +3.3%  | −0.6%  | +0.4%  |
| masc i | +0.5%  | +8.8%¹ | +0.4%  | −0.9%  |
| masc u | +0.5%  | +10.0%¹| +1.4%  | +0.6%  |
| fem ɑ  | +0.5%  | −3.7%  | −0.9%  | −0.1%  |
| fem i  | +0.4%  | +0.5%  | +2.1%  | +0.9%  |
| fem u  | +0.5%  | −2.9%  | −2.3%  | +0.1%  |

¹ Known LPC bias on low-F1/high-rolloff cells (documented in `docs/SPEC.md`);
the synthesis envelope itself peaks at the target.

## CLI

```sh
uv run klattwerk vowel a --voice fem                  # one vowel, one voice
uv run klattwerk glide i a u --voice masc             # vowel-space glide
uv run klattwerk morph masc fem --vowel a             # the headline: voice morph
uv run klattwerk morph masc androgynous --vowel a     # voice-training target
uv run klattwerk render track.json                    # arbitrary ParamTrack JSON
uv run klattwerk info                                 # voices and vowel tables
```

## Python API

```python
import klattwerk as kw

x = kw.synthesize(kw.vowel_track(kw.PROFILES["fem"], "a", 0.8))
kw.write_wav("fem_a.wav", x, 44100)

morph = kw.morph_track(kw.PROFILES["masc"], kw.PROFILES["fem"], "a", 4.0)
kw.write_wav("morph.wav", kw.synthesize(morph), 44100)

print(kw.measure_f0(x, 44100), kw.measure_formants(x, 44100))
```

## Architecture

```
params.py    frozen parameter model: ParamTrack curves, VoiceProfile, SynthConfig
source.py    KLGLOTT88 glottal pulses — OQ, spectral tilt, flutter, jitter,
             shimmer, aspiration noise; deterministic per seed
filters.py   Klatt cascade resonators F1–F5 with frame-varying coefficients and
             carried state; first-difference radiation
synth.py     the pipeline: source → cascade → radiation → gain
analyze.py   the independent referee: NCCF pitch, Burg/Levinson LPC formants,
             HNR, alpha ratio — never imports the synthesis side
presets.py   five voices (masc, fem, breathy_fem, creaky_masc, androgynous),
             Hillenbrand (1995) vowel targets, vowel/glide/morph builders
cli.py       typer CLI: vowel, glide, morph, render, demo, validate, info, serve
web/         FastAPI control room: sliders, morph mode, live render + measured
             readout
```

Design details and module contracts: `docs/SPEC.md`.

## Roadmap

- **vocal-analyzer integration** — measure a real voice there, render it here
  with resonance/pitch shifted: an audible training target from your own voice.
- Parallel branch + frication source for fricatives and stops; nasal pole/zero.
- LF glottal model as an alternative source; anti-aliased pulse synthesis.
- KlattGrid (Praat) import/export for cross-checking against the reference
  implementation.
- Formant estimation upgrades in the referee (weighted LPC to kill the low-F1
  bias) and a Praat cross-validation harness.
