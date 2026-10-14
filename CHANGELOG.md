# Changelog

All notable user-facing changes are recorded here.

## 0.2.1 — 2026-10-14

- `import klattwerk` and the render API (`synthesize`, `presets`, `render_wav_bytes`) need
  only NumPy. The resonator and tilt recursions no longer call SciPy, `render_wav_bytes`
  uses the standard-library `wave` module with the PCM16 quantization SoundFile applied,
  and the analysis helpers are imported on first use. Rendered samples agree with 0.2.0 to
  within floating-point rounding; WAV bytes were identical in the cases compared.
- Add the `klattwerk-lite` wheel (`make lite-wheel`): the render modules with a NumPy
  dependency only, for vocal-analyzer's browser build (D-056).

## 0.2.0 — 2026-08-23

- Support Python 3.11 and newer, using the platform C runtime for fused multiply-add on
  Python versions that do not expose `math.fma`.
- Keep the core renderer install independent of the web lab and analysis packages.
- Add `lab`, `validate`, and `all` optional dependency groups.
- Freeze the initial public Python API, including uniform-tube profile construction and
  in-memory WAV rendering.
- Distribute the library release from the private repository as the `v0.2.0` Git tag;
  PyPI publication and repository visibility remain owner decisions.
