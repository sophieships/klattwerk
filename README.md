# klattwerk

klattwerk is a clean-room, deterministic Klatt-style voice renderer with an independent
analysis and conformance system. Give it a versioned description of pitch, five formants,
voice-source shape, noise, jitter, shimmer, flutter, and trajectories; it produces audio,
a provenance-rich manifest, blind acoustic measurements, and pass/fail/inconclusive
evidence.

The MVP is a **parametric sonorant-voice renderer and scientific test harness**. It is not
text-to-speech, a DECtalk clone, a naturalness model, or a clinical instrument.

## What the MVP accomplishes

```text
voice YAML/JSON -> validate -> deterministic render + manifest
                                     |
                                     v
                              exported float32 WAV
                                     |
                                     v
                       independent target-blind analyzer
                                     |
                                     v
                     JSON + Markdown conformance evidence
```

The renderer and analyzer are separate packages. The analyzer receives only the exported
WAV and one corpus-wide generic profile; it never imports renderer code or sees target
values while estimating. Exact DSP/source tests prove what was generated, while blind
analysis reports what is acoustically recoverable. Those are different claims and the
reports preserve the distinction.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync

# Validate and render a versioned conformance fixture.
uv run klattwerk-render check fixtures/voices/v-a-minimal-constant-48k.yaml
uv run klattwerk-render render fixtures/voices/v-a-minimal-constant-48k.yaml \
  --output out/voice.wav

# Render, blindly analyze, compare, and write JSON + Markdown evidence.
uv run klattwerk-validate case fixtures/voices/v-a-minimal-constant-48k.yaml \
  --profile mvp-voice-safe-v1 --output out/conformance

# Run the audible lab and its browser control room.
make demo
make serve  # http://127.0.0.1:8641
```

Version 0.2.1 is a library release for downstream consumers. It is distributed
from this repository—not PyPI—so install the immutable Git tag:

```bash
uv add "klattwerk @ git+https://github.com/sophieships/klattwerk.git@v0.2.1"
```

Choose only the capability graph you need when constructing an install:

| Selector | Includes |
|---|---|
| `klattwerk` | renderer, presets, and `klattwerk-render` |
| `klattwerk[lab]` | core plus the browser control room |
| `klattwerk[validate]` | core plus independent analysis and conformance tools |
| `klattwerk[all]` | every optional runtime surface |

Start with [the tutorial](docs/TUTORIAL.md), then use the
[parameter glossary](docs/PARAMETERS.md), [library API](docs/API.md), and
[known limitations](docs/LIMITATIONS.md).

## Reproducible validation

```bash
make conformance       # one end-to-end target-blind case
make calibrate         # checked-in 18-condition reference-platform sweep
make release-report    # canonical checks plus consolidated release evidence
```

The first frozen reduced calibration passes F0 and F1–F3 over most of its declared range.
F4/F5 remain diagnostic, high-F0 F2 has sparse-harmonic ambiguity, and the dynamic
performance target is not met. The exact results are in
[the calibration report](docs/reports/mvp-voice-calibration-v1.md) and
[the dynamic report](docs/reports/mvp-dynamic-v1.md); unresolved release blockers are not
described as passes.

## Packages and commands

| Layer | Command | Responsibility |
|---|---|---|
| audible lab | `klattwerk` | presets, glides, morphs, demo suite, control room |
| conformance renderer | `klattwerk-render` | check, canonicalize, render WAV + manifest |
| independent analyzer | `klattwerk-analyze` | estimate metrics from audio without targets |
| validator | `klattwerk-validate` | compare estimates, run suites/sweeps/fuzz, write evidence |

When running installed commands that write render manifests, set `KLATTWERK_GIT_COMMIT`
to the commit used to build the renderer and `KLATTWERK_DEPENDENCY_LOCK_SHA256` to the
SHA-256 of the lockfile used to install its dependencies. Source checkouts detect both
values directly.

The stable model contract is [specs/model-v1.md](specs/model-v1.md); architecture and
module contracts are in [docs/SPEC.md](docs/SPEC.md). Contribution rules, including the
clean-room boundary, are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Current release status

The repository is a reference-platform MVP release candidate, not the MVP release.
The `v0.2.1` tag freezes the downstream library API; it does not assert that the
renderer has met the still-open MVP conformance claims.
Release is blocked until all P1 entries in `release/blockers-v1.json` are closed, including
pinned Praat execution, dynamic performance, safe five-formant observability, and independent
reproduction. See
[known limitations](docs/LIMITATIONS.md) for the claim boundary.

## License

klattwerk and klattwerk-analysis are available under the [MIT License](LICENSE). Binary
distributions of the `soundfile` dependency bundle the dynamically linked
LGPL-2.1-or-later libsndfile; see [THIRD_PARTY.md](THIRD_PARTY.md#3-bundled-native-code-libsndfile-inside-soundfile)
for the recorded distribution obligations.
