"""Parameter model for the klattwerk synthesizer.

Conventions (Klatt 1980 heritage):

- times are seconds; frequencies and bandwidths are Hz
- amplitude parameters (``av``, ``ah``, ``gain``) are in dB, where values <= 0
  mean "off" and 60 dB is the comfortable operating level
  (see :func:`klattwerk.util.db_to_lin`)
- ``oq`` (open quotient) is the open fraction of the glottal period, in (0, 1)
- ``tl`` (spectral tilt) is extra dB of attenuation of the voicing source at 3 kHz
- ``jitter`` and ``shimmer`` are perturbation targets in percent
  (period perturbation / amplitude perturbation)
- ``flutter`` is Klatt's FL parameter in [0, 1]: slow quasi-random F0 drift
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import numpy as np

PARAM_NAMES: tuple[str, ...] = (
    "f0",
    "av",
    "oq",
    "tl",
    "ah",
    "flutter",
    "jitter",
    "shimmer",
    "f1",
    "b1",
    "f2",
    "b2",
    "f3",
    "b3",
    "f4",
    "b4",
    "f5",
    "b5",
    "gain",
)

DEFAULTS: dict[str, float] = {
    "f0": 120.0,
    "av": 60.0,
    "oq": 0.6,
    "tl": 0.0,
    "ah": 0.0,
    "flutter": 0.25,
    "jitter": 0.0,
    "shimmer": 0.0,
    "f1": 500.0,
    "b1": 80.0,
    "f2": 1500.0,
    "b2": 90.0,
    "f3": 2500.0,
    "b3": 120.0,
    "f4": 3300.0,
    "b4": 200.0,
    "f5": 3850.0,
    "b5": 250.0,
    "gain": 60.0,
}


@dataclass(frozen=True)
class SynthConfig:
    """Global synthesis configuration."""

    sample_rate: int = 44100
    frame_ms: float = 5.0

    @property
    def hop(self) -> int:
        """Frame length in samples."""
        return max(1, round(self.sample_rate * self.frame_ms / 1000.0))

    def n_samples(self, duration: float) -> int:
        return round(duration * self.sample_rate)

    def frame_times(self, duration: float) -> np.ndarray:
        """Start time of each synthesis frame covering ``duration`` seconds."""
        n_frames = int(np.ceil(self.n_samples(duration) / self.hop))
        return np.arange(n_frames) * (self.hop / self.sample_rate)


@dataclass(frozen=True)
class Curve:
    """Piecewise-linear control curve; values hold at the edges."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if not self.points:
            raise ValueError("Curve needs at least one point")
        if any(not math.isfinite(t) or not math.isfinite(v) for t, v in self.points):
            raise ValueError("Curve point times and values must be finite")
        times = [t for t, _ in self.points]
        if any(b < a for a, b in itertools.pairwise(times)):
            raise ValueError("Curve points must be sorted by time")

    @classmethod
    def constant(cls, value: float) -> Curve:
        return cls(((0.0, float(value)),))

    def sample(self, times: np.ndarray) -> np.ndarray:
        ts = np.array([t for t, _ in self.points])
        vs = np.array([v for _, v in self.points])
        return cast("np.ndarray", np.interp(times, ts, vs))


@dataclass
class ParamTrack:
    """A bundle of control curves describing one utterance."""

    duration: float
    curves: dict[str, Curve] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Track duration must be finite and positive")

    @classmethod
    def steady(cls, duration: float, **params: float) -> ParamTrack:
        track = cls(duration=duration)
        for name, value in params.items():
            track.set(name, value)
        return track

    def set(self, name: str, value: float | Sequence[tuple[float, float]]) -> ParamTrack:
        """Set a parameter to a constant or a [(time, value), ...] contour."""
        if name not in PARAM_NAMES:
            raise KeyError(f"Unknown parameter {name!r}; expected one of {PARAM_NAMES}")
        if isinstance(value, (int, float)):
            self.curves[name] = Curve.constant(float(value))
        else:
            self.curves[name] = Curve(tuple((float(t), float(v)) for t, v in value))
        return self

    def get(self, name: str) -> Curve:
        if name not in PARAM_NAMES:
            raise KeyError(f"Unknown parameter {name!r}; expected one of {PARAM_NAMES}")
        return self.curves.get(name, Curve.constant(DEFAULTS[name]))

    def sample(self, times: np.ndarray) -> dict[str, np.ndarray]:
        """Sample every parameter at ``times`` (typically frame starts)."""
        return {name: self.get(name).sample(times) for name in PARAM_NAMES}

    def to_json(self) -> str:
        payload = {
            "duration": self.duration,
            "params": {
                name: [[t, v] for t, v in curve.points] for name, curve in self.curves.items()
            },
        }
        return json.dumps(payload, indent=2)

    @classmethod
    def from_json(cls, text: str) -> ParamTrack:
        payload = json.loads(text)
        if not isinstance(payload, Mapping):
            raise ValueError("Track JSON must be an object")
        unknown_keys = payload.keys() - {"duration", "params"}
        if unknown_keys:
            names = ", ".join(repr(key) for key in sorted(unknown_keys))
            raise ValueError(f"Unknown track JSON keys: {names}")
        params = payload.get("params", {})
        if not isinstance(params, Mapping):
            raise ValueError('Track JSON "params" must be an object')

        track = cls(duration=float(payload["duration"]))
        for name, points in params.items():
            track.set(name, [(float(t), float(v)) for t, v in points])
        return track

    @classmethod
    def load(cls, path: str | Path) -> ParamTrack:
        return cls.from_json(Path(path).read_text())


@dataclass(frozen=True)
class VoiceProfile:
    """A steady-state voice identity: source settings plus a formant frame."""

    name: str
    f0: float
    formants: tuple[float, float, float, float, float]
    bandwidths: tuple[float, float, float, float, float]
    oq: float = 0.6
    tl: float = 0.0
    ah: float = 0.0
    flutter: float = 0.25
    jitter: float = 0.5
    shimmer: float = 3.0
    av: float = 60.0

    def params(self) -> dict[str, float]:
        """Flatten to the ParamTrack parameter namespace."""
        out: dict[str, float] = {
            "f0": self.f0,
            "av": self.av,
            "oq": self.oq,
            "tl": self.tl,
            "ah": self.ah,
            "flutter": self.flutter,
            "jitter": self.jitter,
            "shimmer": self.shimmer,
        }
        for i, (f, b) in enumerate(zip(self.formants, self.bandwidths, strict=False), start=1):
            out[f"f{i}"] = f
            out[f"b{i}"] = b
        return out

    def track(self, duration: float) -> ParamTrack:
        return ParamTrack.steady(duration, **self.params())

    @staticmethod
    def lerp(
        a: VoiceProfile, b: VoiceProfile, alpha: float, name: str | None = None
    ) -> VoiceProfile:
        """Linear interpolation between two profiles; alpha=0 is ``a``, 1 is ``b``."""

        def mix(x: float, y: float) -> float:
            return (1.0 - alpha) * x + alpha * y

        return replace(
            a,
            name=name or f"{a.name}~{b.name}@{alpha:.2f}",
            f0=mix(a.f0, b.f0),
            formants=cast(
                "tuple[float, float, float, float, float]",
                tuple(mix(x, y) for x, y in zip(a.formants, b.formants, strict=False)),
            ),
            bandwidths=cast(
                "tuple[float, float, float, float, float]",
                tuple(mix(x, y) for x, y in zip(a.bandwidths, b.bandwidths, strict=False)),
            ),
            oq=mix(a.oq, b.oq),
            tl=mix(a.tl, b.tl),
            ah=mix(a.ah, b.ah),
            flutter=mix(a.flutter, b.flutter),
            jitter=mix(a.jitter, b.jitter),
            shimmer=mix(a.shimmer, b.shimmer),
            av=mix(a.av, b.av),
        )
