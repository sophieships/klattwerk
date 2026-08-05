# Tutorial: from a voice specification to evidence

This walkthrough uses the conformance stack, not the older preset-based audible lab.
Commands are run from the repository root and require `uv sync` first.

## 1. Start from a valid specification

Copy a checked-in safe fixture so the example does not depend on undocumented defaults:

```bash
mkdir -p out/tutorial
cp fixtures/voices/v-a-minimal-constant-48k.yaml out/tutorial/voice.yaml
```

A voice document has three required sections: render settings, the excitation source, and
exactly five ordered cascade formants. Bare numbers are constant controls. A time-varying
control replaces the number with linear knots:

```yaml
source:
  f0_hz:
    interpolation: linear
    points:
      - [0.0, 100.0]
      - [1.0, 140.0]
  open_quotient: 0.55
```

See `fixtures/voices/v-a-to-v-u-trajectories-48k.yaml` for a complete moving-formant
example. Knot values are interpolated in their physical unit, and the first/last values
are held outside the knot range.

## 2. Validate before rendering

```bash
uv run klattwerk-render check out/tutorial/voice.yaml
uv run klattwerk-render canonicalize out/tutorial/voice.yaml \
  --output out/tutorial/voice.canonical.json
```

`check` rejects unknown fields, unsupported rates, nonfinite values, invalid trajectories,
out-of-order formants, and other contract violations. `canonicalize` resolves defaults and
writes the exact byte representation whose SHA-256 identifies the specification.

## 3. Render an auditable artifact

```bash
uv run klattwerk-render render out/tutorial/voice.yaml \
  --output out/tutorial/voice.wav
```

This writes a mono float32 WAV and `voice.wav.manifest.json`. The manifest records the
resolved spec, seed and named PRNG streams, renderer/build identity, filter-coefficient
hash, output measurements, and WAV/spec hashes. The renderer never normalizes, compresses,
or limits samples; reduce the requested gain if the default `error` headroom policy refuses
the render.

## 4. Run target-blind conformance

```bash
uv run klattwerk-validate case out/tutorial/voice.yaml \
  --profile mvp-voice-safe-v1 --output out/tutorial/validation
```

The validator first renders the WAV, then invokes the separate analyzer with a frozen
generic profile. Only after `analysis.json` is complete are estimates compared with the
requested targets. The directory contains the WAV, render manifest, blind analysis JSON,
schema-valid validation JSON, and a Markdown report.

A metric can be:

- `pass`: a usable estimate is within the frozen tolerance;
- `fail`: a usable estimate misses the tolerance;
- `inconclusive`: the analyzer cannot support a reliable number.

Inconclusive is evidence about observability, not zero and not an automatic pass.

## 5. Run corpus-level evidence

```bash
make calibrate
uv run klattwerk-validate fuzz --valid 1000 --invalid 1000 --render 30 \
  --output out/tutorial/fuzz-summary.json
```

The calibration command runs the checked-in 18-condition reduced sweep with one analysis
profile for every condition. Fuzz counts in the output are the counts actually executed;
a reduced run is never called the full release corpus.

## 6. Optional external oracle

If the exact pinned Praat version is installed, run:

```bash
uv run python tools/praat/run_oracle.py out/tutorial/voice.wav \
  --praat /path/to/praat --output out/tutorial/praat.json
```

This is a metric-level cross-check, not a claim of waveform compatibility. Details and the
mapping are in [PRAAT_ORACLE.md](PRAAT_ORACLE.md).
