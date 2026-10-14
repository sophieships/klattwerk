# klattwerk-lite

The NumPy-only part of `klattwerk`: `synthesize`, the voice profiles and vowel
builders in `presets`, and `render_wav_bytes`. It exists for runtimes where
SciPy and SoundFile are too large or unavailable, such as vocal-analyzer's
Pyodide browser build (decision D-056 in `DECISIONS.md`).

It installs the same `klattwerk` import package as the full distribution, so
install one or the other. The analysis helpers (`klattwerk.hnr`,
`klattwerk.measure_f0`, `klattwerk.measure_formants`, `klattwerk.alpha_ratio`),
the conformance engine, the CLIs and the control room are not included.

Build with `make lite-wheel`; the wheel is written to `dist/lite/`.
