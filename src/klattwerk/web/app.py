"""FastAPI control room: the klattwerk engine behind a small JSON surface.

:func:`create_app` exposes four routes:

- ``GET /`` serves the single-page control room (``static/index.html``).
- ``GET /api/presets`` describes the catalogue the page is built from: every
  shipped :class:`~klattwerk.params.VoiceProfile` (flattened parameters plus
  per-vowel formant targets), the vowel inventory with IPA labels, and
  slider metadata (name, default, min/max/step).
- ``POST /api/synthesize`` renders a request to 16-bit PCM WAV bytes.
- ``POST /api/analyze`` renders the same deterministic audio and returns what
  :mod:`klattwerk.analyze` measures from it, so the page can show measured
  values next to requested targets -- the analysis-by-synthesis loop, visible.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from klattwerk import analyze, presets
from klattwerk.params import DEFAULTS, PARAM_NAMES, ParamTrack, SynthConfig, VoiceProfile
from klattwerk.synth import synthesize

__all__ = ["create_app"]

STATIC_DIR = Path(__file__).resolve().parent / "static"
"""Directory holding the single-page control room."""

DURATION_MIN = 0.1
DURATION_MAX = 6.0
"""Bounds of the server-side clamp applied to every requested duration (s)."""

NORMALIZE_PEAK = 0.95
"""Peak level of returned WAV audio (mirrors ``util.write_wav``'s default)."""

SLIDER_RANGES: dict[str, tuple[float, float, float]] = {
    "f0": (60.0, 400.0, 1.0),
    "av": (0.0, 70.0, 1.0),
    "oq": (0.30, 0.85, 0.01),
    "tl": (0.0, 30.0, 0.5),
    "ah": (0.0, 55.0, 1.0),
    "flutter": (0.0, 1.0, 0.01),
    "jitter": (0.0, 4.0, 0.05),
    "shimmer": (0.0, 8.0, 0.1),
    "f1": (200.0, 1100.0, 5.0),
    "b1": (30.0, 250.0, 5.0),
    "f2": (500.0, 3000.0, 10.0),
    "b2": (40.0, 300.0, 5.0),
    "f3": (1500.0, 3600.0, 10.0),
    "b3": (60.0, 400.0, 5.0),
    "f4": (2500.0, 4800.0, 10.0),
    "b4": (100.0, 500.0, 10.0),
    "f5": (3000.0, 5600.0, 10.0),
    "b5": (100.0, 500.0, 10.0),
    "gain": (40.0, 70.0, 0.5),
}
"""Per-parameter ``(min, max, step)`` the browser uses to build sliders."""

_CONFIG = SynthConfig()
"""Shared synthesis configuration; ``SynthConfig`` is frozen, so this is safe."""


class MorphSpec(BaseModel):
    """Voice pair for morph mode."""

    model_config = ConfigDict(populate_by_name=True)

    from_voice: str = Field(alias="from", description="Starting voice name.")
    to: str = Field(description="Ending voice name.")


class RenderRequest(BaseModel):
    """Body of ``POST /api/synthesize`` and ``POST /api/analyze``."""

    mode: Literal["vowel", "morph"] = "vowel"
    voice: str = "masc"
    vowel: str = "a"
    duration: FiniteFloat = Field(default=0.8, gt=0)
    seed: int = Field(default=0, ge=0)
    overrides: dict[str, FiniteFloat] = Field(default_factory=dict)
    morph: MorphSpec | None = None


def _profile(name: str) -> VoiceProfile:
    """Look up a shipped voice profile or fail with a 422.

    Parameters
    ----------
    name : str
        A key of :data:`klattwerk.presets.PROFILES`.

    Returns
    -------
    VoiceProfile
        The named profile.

    Raises
    ------
    HTTPException
        With status 422 when the name is unknown.
    """
    try:
        return presets.PROFILES[name]
    except KeyError as exc:
        known = ", ".join(presets.PROFILES)
        raise HTTPException(
            status_code=422, detail=f"Unknown voice {name!r}; expected one of: {known}"
        ) from exc


def _build_track(request: RenderRequest) -> ParamTrack:
    """Turn a validated request into a parameter track.

    The duration is clamped to ``[DURATION_MIN, DURATION_MAX]``, the mode
    selects the preset builder, and overrides are applied afterwards as
    constant curves via ``ParamTrack.set``.

    Parameters
    ----------
    request : RenderRequest
        The request body.

    Returns
    -------
    ParamTrack
        A track ready for :func:`klattwerk.synth.synthesize`.

    Raises
    ------
    HTTPException
        With status 422 on an unknown voice, vowel, or override key, or when
        morph mode lacks its voice pair.
    """
    duration = min(max(float(request.duration), DURATION_MIN), DURATION_MAX)
    if request.vowel not in presets.VOWEL_NAMES:
        known = ", ".join(presets.VOWEL_NAMES)
        raise HTTPException(
            status_code=422, detail=f"Unknown vowel {request.vowel!r}; expected one of: {known}"
        )
    for name in request.overrides:
        if name not in PARAM_NAMES:
            known = ", ".join(PARAM_NAMES)
            raise HTTPException(
                status_code=422, detail=f"Unknown parameter {name!r}; expected one of: {known}"
            )
    if request.mode == "morph":
        if request.morph is None:
            raise HTTPException(
                status_code=422,
                detail='morph mode needs a "morph" object with "from" and "to" voices',
            )
        track = presets.morph_track(
            _profile(request.morph.from_voice), _profile(request.morph.to), request.vowel, duration
        )
    else:
        track = presets.vowel_track(_profile(request.voice), request.vowel, duration)
    for name, value in request.overrides.items():
        track.set(name, float(value))
    return track


def _render_audio(request: RenderRequest) -> np.ndarray:
    """Render a request to an unnormalized float64 waveform."""
    return synthesize(_build_track(request), _CONFIG, seed=request.seed)


def _wav_bytes(audio: np.ndarray) -> bytes:
    """Encode audio as 16-bit PCM WAV bytes, peak-normalized.

    Mirrors the normalization of :func:`klattwerk.util.write_wav`: scale so
    the peak sits at :data:`NORMALIZE_PEAK`, or clip if the signal is silent.

    Parameters
    ----------
    audio : np.ndarray
        Mono float waveform.

    Returns
    -------
    bytes
        A complete WAV file.
    """
    x = np.asarray(audio, dtype=np.float64)
    max_abs = float(np.max(np.abs(x))) if len(x) else 0.0
    x = x * (NORMALIZE_PEAK / max_abs) if max_abs > 0.0 else np.clip(x, -1.0, 1.0)
    buffer = io.BytesIO()
    sf.write(buffer, x, _CONFIG.sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _json_number(value: float) -> float | None:
    """Return a float suitable for strict JSON: NaN/inf become None."""
    number = float(value)
    return number if math.isfinite(number) else None


def _preset_payload() -> dict[str, object]:
    """Build the ``GET /api/presets`` response.

    Returns
    -------
    dict
        ``profiles`` (name, flattened params, per-vowel F1-F3 targets),
        ``vowels`` (key plus IPA label), ``sliders`` (metadata from
        :data:`SLIDER_RANGES` and ``DEFAULTS``), the duration clamp, and the
        sample rate.
    """
    profiles = [
        {
            "name": name,
            "params": profile.params(),
            "vowel_targets": {
                vowel: presets.vowel_formants(profile, vowel) for vowel in presets.VOWEL_NAMES
            },
        }
        for name, profile in presets.PROFILES.items()
    ]
    vowels = [{"key": vowel, "label": presets.VOWEL_IPA[vowel]} for vowel in presets.VOWEL_NAMES]
    sliders = [
        {"name": name, "default": DEFAULTS[name], "min": lo, "max": hi, "step": step}
        for name, (lo, hi, step) in SLIDER_RANGES.items()
    ]
    return {
        "profiles": profiles,
        "vowels": vowels,
        "sliders": sliders,
        "duration": {"min": DURATION_MIN, "max": DURATION_MAX},
        "sample_rate": _CONFIG.sample_rate,
    }


def create_app() -> FastAPI:
    """Build the control-room application.

    Returns
    -------
    FastAPI
        The configured application; run it with
        ``uvicorn.run(create_app(), ...)``.
    """
    app = FastAPI(title="klattwerk control room", version="0.2.1")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        """Serialize validation errors even when the rejected input contains NaN or infinity."""
        detail = jsonable_encoder(exc.errors(), custom_encoder={float: _json_number})
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Serve the single-page control room."""
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/api/presets")
    def api_presets() -> dict[str, object]:
        """Describe profiles, vowels, and slider metadata."""
        return _preset_payload()

    @app.post("/api/synthesize")
    def api_synthesize(request: RenderRequest) -> Response:
        """Render a request and return normalized 16-bit PCM WAV bytes."""
        return Response(content=_wav_bytes(_render_audio(request)), media_type="audio/wav")

    @app.post("/api/analyze")
    def api_analyze(request: RenderRequest) -> dict[str, object]:
        """Render the same deterministic audio and measure it."""
        audio = _render_audio(request)
        sr = _CONFIG.sample_rate
        return {
            "f0": _json_number(analyze.measure_f0(audio, sr)),
            "formants": [_json_number(f) for f in analyze.measure_formants(audio, sr, 3)],
            "hnr": _json_number(analyze.hnr(audio, sr)),
            "alpha_ratio": _json_number(analyze.alpha_ratio(audio, sr)),
        }

    return app
