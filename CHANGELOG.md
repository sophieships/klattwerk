# Changelog

All notable user-facing changes are recorded here.

## 0.2.0 — Unreleased

- Support Python 3.11 and newer, using the platform C runtime for fused multiply-add on
  Python versions that do not expose `math.fma`.
- Keep the core renderer install independent of the web lab and analysis packages.
- Add `lab`, `validate`, and `all` optional dependency groups.
- Freeze the initial public Python API, including uniform-tube profile construction and
  in-memory WAV rendering.
