# Praat metric oracle

Gate 8 pins **Praat 6.6.30** as an optional external oracle. Praat is not a runtime
dependency and its source code is not used. The checked-in script runs the released binary
through its documented command-line interface and records independently estimated metrics.

## Run it

Install the exact pinned binary from [praat.org](https://www.fon.hum.uva.nl/praat/), then:

```bash
uv run python tools/praat/run_oracle.py path/to/render.wav \
  --praat /path/to/praat --output out/oracle/result.json
```

The runner invokes the binary with `--run --no-pref-files --no-plugins --utf8`, checks
`--version` before analysis, and refuses any version other than the content of
`tools/praat/PINNED_VERSION`. This follows Praat's documented
[command-line scripting interface](https://www.fon.hum.uva.nl/praat/manual/Scripting_6_9__Calling_from_the_command_line.html).

## Metric mapping

| klattwerk claim | Praat measurement | Comparison meaning |
|---|---|---|
| `F0` trajectory or constant target | `Sound: To Pitch` mean | Agreement of two black-box pitch estimates, not source-event identity |
| F1–F5 pole trajectories | `Sound: To Formant (burg)` mean slots | Agreement of observable spectral estimates, not equality between an LPC peak and a renderer pole |
| Missing or undefined estimate | JSON `null` | Inconclusive; never coerced to zero or pass |

The script uses one generic pitch range and one formant ceiling for a corpus. Selecting
settings per case from target values would leak the answer and is nonconforming. F4/F5 are
diagnostic in the MVP profile because the in-repository blind analyzer often cannot recover
them reliably; an external estimate does not silently promote them to conformance metrics.

## Claim boundary

The oracle checks metric-level agreement only. klattwerk does not claim sample-exact
compatibility with Praat or KlattGrid, and the two systems need not share glottal-source,
filter-update, radiation, gain, or interpolation semantics. A release-evidence run must
record the Praat version, settings, input WAV hash, result JSON, and any undefined metrics.

The scripts and mapping are complete, but execution remains a P1 release blocker until an
exactly pinned Praat binary is available and the output is attached to a release report.
