# Python library API

klattwerk 0.2 establishes a small supported Python surface for applications that embed
the renderer. Names listed in `klattwerk.__all__` are stable public API:

- parameter types: `Curve`, `ParamTrack`, `SynthConfig`, `VoiceProfile`;
- data and builders: `PROFILES`, `VOWELS`, `glide_track`, `morph_track`, `tube_profile`,
  `vowel_track`;
- rendering and output: `synthesize`, `render_wav_bytes`, `write_wav`;
- lightweight measurements: `alpha_ratio`, `hnr`, `measure_f0`, `measure_formants`;
- package identity: `__version__`.

## Install the private Git release

The repository is private and version 0.2.0 is not published to PyPI. Authorized
consumers can pin the immutable tag using their existing GitHub credentials:

```bash
uv add "klattwerk @ git+https://github.com/sophieships/klattwerk.git@v0.2.1"
```

Do not embed a personal token in the dependency URL or commit credentials to a lockfile.

The supported conformance path is:

- `klattwerk.spec.loader.load_voice_spec` for loading a versioned voice document;
- `klattwerk.model.render.render_voice` for deterministic synthesis;
- `klattwerk.model.wav.write_float32_wav` for the reference WAV artifact.

The independent analyzer and validation harness are installed with
`klattwerk[validate]`; their supported entry points are the names in
`klattwerk_analysis.__all__` and the public names in `klattwerk.validate.__all__`.
Other low-level modules under `klattwerk.model` follow the frozen
[model-v1 contract](../specs/model-v1.md), but names not explicitly listed here or
exported by a module are implementation details.

Within the 0.x series, minor releases may add public names without breaking existing
ones. A public removal or incompatible change will be announced at least one minor
release before it takes effect.

## Claim boundary

A profile built from someone's measurements is a synthetic sketch that reproduces the
requested parameter values. It is not that person's voice, a voice identity, or an
inversion of their recording. In particular, F5 is not safely identifiable, high-F0 F2
estimates can be harmonically ambiguous, and tilt recovery is conditional on the signal
and analysis method. These APIs also do not turn text into speech or provide clinical
measurements. See [known limitations](LIMITATIONS.md) for the full scientific and product
boundary.
