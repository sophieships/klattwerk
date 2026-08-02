# klattwerk-analysis

Target-blind acoustic analyzer for `klattwerk` conformance validation.

This package receives a rendered WAV, its sample rate, and a generic analysis profile.
It never receives the target parameter values that produced the audio, and it never
imports the renderer. Both properties are enforced by `tests/test_independence.py`.

Estimators are implemented from published algorithms on top of NumPy and SciPy
primitives so that a defect in the renderer cannot be validated by a matching defect
here. See `specs/adr/ADR-001-language-split.md` in the repository root for the full
independence argument.
