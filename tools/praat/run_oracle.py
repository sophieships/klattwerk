"""Run the pinned Praat binary as an optional metric-level oracle."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINNED_VERSION_PATH = Path(__file__).with_name("PINNED_VERSION")
SCRIPT_PATH = Path(__file__).with_name("measure_voice.praat")
ROW_PREFIX = "KLATTWERK_ORACLE_V1"


@dataclass(frozen=True, slots=True)
class OracleResult:
    oracle_version: str
    wav_path: str
    f0_hz: float | None
    formant_hz: tuple[float | None, ...]
    pitch_floor_hz: float
    pitch_ceiling_hz: float
    formant_ceiling_hz: float

    def to_document(self) -> dict[str, object]:
        document = asdict(self)
        document["oracle_schema"] = "klattwerk.praat-oracle/v1"
        return document


def _parse_number(value: str) -> float | None:
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def parse_oracle_stdout(stdout: str) -> tuple[float | None, tuple[float | None, ...]]:
    """Parse the one prefixed TSV row while ignoring ordinary Praat chatter."""
    rows = [line for line in stdout.splitlines() if line.startswith(f"{ROW_PREFIX}\t")]
    if len(rows) != 1:
        raise ValueError(f"expected one {ROW_PREFIX} row, found {len(rows)}")
    fields = rows[0].split("\t")
    if len(fields) != 7:
        raise ValueError(f"expected 7 oracle fields, found {len(fields)}")
    return _parse_number(fields[1]), tuple(_parse_number(value) for value in fields[2:])


def _reported_version(executable: str) -> str:
    completed = subprocess.run(
        [executable, "--version"], check=True, capture_output=True, text=True
    )
    output = f"{completed.stdout}\n{completed.stderr}"
    for token in output.replace("Praat", " ").split():
        if token[:1].isdigit():
            return token.strip()
    raise RuntimeError(f"could not parse Praat version from: {output.strip()!r}")


def run_oracle(
    wav_path: str | Path,
    *,
    executable: str = "praat",
    pitch_floor_hz: float = 50.0,
    pitch_ceiling_hz: float = 500.0,
    formant_ceiling_hz: float = 5500.0,
) -> OracleResult:
    """Measure one WAV after enforcing the repository's exact Praat pin."""
    wav = Path(wav_path).resolve()
    if not wav.is_file():
        raise FileNotFoundError(wav)
    pinned = PINNED_VERSION_PATH.read_text(encoding="utf-8").strip()
    actual = _reported_version(executable)
    if actual != pinned:
        raise RuntimeError(f"Praat {pinned} required, found {actual}")
    completed = subprocess.run(
        [
            executable,
            "--run",
            "--no-pref-files",
            "--no-plugins",
            "--utf8",
            str(SCRIPT_PATH),
            str(wav),
            str(pitch_floor_hz),
            str(pitch_ceiling_hz),
            str(formant_ceiling_hz),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    f0_hz, formant_hz = parse_oracle_stdout(completed.stdout)
    return OracleResult(
        oracle_version=actual,
        wav_path=str(wav),
        f0_hz=f0_hz,
        formant_hz=formant_hz,
        pitch_floor_hz=pitch_floor_hz,
        pitch_ceiling_hz=pitch_ceiling_hz,
        formant_ceiling_hz=formant_ceiling_hz,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--praat", default="praat", help="Path to the pinned Praat binary")
    parser.add_argument("--pitch-floor", type=float, default=50.0)
    parser.add_argument("--pitch-ceiling", type=float, default=500.0)
    parser.add_argument("--formant-ceiling", type=float, default=5500.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_oracle(
        args.wav,
        executable=args.praat,
        pitch_floor_hz=args.pitch_floor,
        pitch_ceiling_hz=args.pitch_ceiling,
        formant_ceiling_hz=args.formant_ceiling,
    )
    rendered = json.dumps(result.to_document(), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
