"""Tests for the web control room (:mod:`klattwerk.web.app`)."""

from __future__ import annotations

import io
import sys
from collections.abc import Iterator

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from klattwerk.params import DEFAULTS, PARAM_NAMES
from klattwerk.presets import PROFILES, VOWEL_IPA, VOWEL_NAMES

SR = 44100
DURATION_MIN = 0.1
DURATION_MAX = 6.0


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """A test client over a fresh app.

    ``klattwerk.web`` is imported lazily and unloaded on teardown so that
    this module never leaves the web stack in ``sys.modules``, which
    ``test_cli.py`` asserts stays unimported for ``serve --help``.
    """
    from klattwerk.web.app import create_app

    with TestClient(create_app()) as test_client:
        yield test_client
    for name in [m for m in sys.modules if m.startswith("klattwerk.web")]:
        del sys.modules[name]


def _body(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "mode": "vowel",
        "voice": "masc",
        "vowel": "a",
        "duration": 0.5,
        "seed": 0,
    }
    body.update(overrides)
    return body


def _read_wav(content: bytes) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(content), dtype="float64")
    return np.asarray(data), int(sr)


# --------------------------------------------------------------------------- #
# GET / and GET /api/presets
# --------------------------------------------------------------------------- #


def test_index_serves_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "klattwerk" in response.text


def test_presets_structure(client: TestClient) -> None:
    payload = client.get("/api/presets").json()

    profiles = {p["name"]: p for p in payload["profiles"]}
    assert set(profiles) == set(PROFILES)
    assert len(profiles) == 5
    for name, entry in profiles.items():
        assert entry["params"]["f0"] == pytest.approx(PROFILES[name].f0)
        assert set(entry["vowel_targets"]) == set(VOWEL_NAMES)
        f1, f2, f3 = entry["vowel_targets"]["a"]
        assert 0 < f1 < f2 < f3

    vowels = {v["key"]: v["label"] for v in payload["vowels"]}
    assert len(vowels) == 8
    assert vowels == VOWEL_IPA

    sliders = {s["name"]: s for s in payload["sliders"]}
    assert set(sliders) <= set(PARAM_NAMES)
    for name in ("f0", "oq", "tl", "ah", "jitter", "shimmer", "flutter", "gain", "f1", "f3"):
        assert name in sliders
    for name, meta in sliders.items():
        assert meta["min"] < meta["max"]
        assert meta["step"] > 0
        assert meta["default"] == pytest.approx(DEFAULTS[name])
    assert sliders["f0"]["min"] == 60.0
    assert sliders["f0"]["max"] == 400.0
    assert sliders["oq"]["min"] == pytest.approx(0.3)
    assert sliders["oq"]["max"] == pytest.approx(0.85)


# --------------------------------------------------------------------------- #
# POST /api/synthesize
# --------------------------------------------------------------------------- #


def test_synthesize_vowel_returns_valid_wav(client: TestClient) -> None:
    response = client.post("/api/synthesize", json=_body())
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    data, sr = _read_wav(response.content)
    assert sr == SR
    assert data.ndim == 1
    assert len(data) == round(0.5 * SR)
    assert np.all(np.isfinite(data))
    assert np.max(np.abs(data)) > 0.5  # normalized toward the 0.95 peak


def test_synthesize_morph_returns_valid_wav(client: TestClient) -> None:
    body = _body(mode="morph", duration=1.0, morph={"from": "masc", "to": "fem"})
    response = client.post("/api/synthesize", json=body)
    assert response.status_code == 200
    data, sr = _read_wav(response.content)
    assert sr == SR
    assert len(data) == SR
    assert np.max(np.abs(data)) > 0.5


def test_synthesize_is_deterministic(client: TestClient) -> None:
    body = _body(seed=7)
    first = client.post("/api/synthesize", json=body)
    second = client.post("/api/synthesize", json=body)
    assert first.content == second.content


def test_different_seeds_differ(client: TestClient) -> None:
    a = client.post("/api/synthesize", json=_body(seed=0))
    b = client.post("/api/synthesize", json=_body(seed=1))
    assert a.content != b.content


def test_overrides_change_audio(client: TestClient) -> None:
    base = client.post("/api/synthesize", json=_body())
    shifted = client.post("/api/synthesize", json=_body(overrides={"f0": 180.0}))
    assert shifted.status_code == 200
    assert base.content != shifted.content


def test_unknown_override_key_is_422(client: TestClient) -> None:
    response = client.post("/api/synthesize", json=_body(overrides={"formant9": 500.0}))
    assert response.status_code == 422
    assert "formant9" in response.json()["detail"]


def test_unknown_voice_is_422(client: TestClient) -> None:
    response = client.post("/api/synthesize", json=_body(voice="baritone"))
    assert response.status_code == 422
    assert "baritone" in response.json()["detail"]


def test_unknown_vowel_is_422(client: TestClient) -> None:
    response = client.post("/api/synthesize", json=_body(vowel="y"))
    assert response.status_code == 422


def test_unknown_morph_voice_is_422(client: TestClient) -> None:
    body = _body(mode="morph", morph={"from": "masc", "to": "contralto"})
    response = client.post("/api/synthesize", json=body)
    assert response.status_code == 422
    assert "contralto" in response.json()["detail"]


def test_morph_mode_without_pair_is_422(client: TestClient) -> None:
    response = client.post("/api/synthesize", json=_body(mode="morph"))
    assert response.status_code == 422


def test_bad_mode_is_422(client: TestClient) -> None:
    response = client.post("/api/synthesize", json=_body(mode="whisper"))
    assert response.status_code == 422


@pytest.mark.parametrize("endpoint", ["/api/synthesize", "/api/analyze"])
@pytest.mark.parametrize(
    ("payload", "location"),
    [
        ('{"duration": "NaN"}', ["body", "duration"]),
        ('{"duration": 1e400}', ["body", "duration"]),
        ('{"duration": 0}', ["body", "duration"]),
        ('{"duration": -0.1}', ["body", "duration"]),
        ('{"overrides": {"gain": "NaN"}}', ["body", "overrides", "gain"]),
        ('{"overrides": {"gain": -Infinity}}', ["body", "overrides", "gain"]),
    ],
)
def test_invalid_render_numbers_are_422(
    client: TestClient, endpoint: str, payload: str, location: list[str]
) -> None:
    response = client.post(endpoint, content=payload, headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == location


def test_duration_clamped_high(client: TestClient) -> None:
    response = client.post("/api/synthesize", json=_body(duration=42.0))
    data, _ = _read_wav(response.content)
    assert len(data) == round(DURATION_MAX * SR)


def test_duration_clamped_low(client: TestClient) -> None:
    response = client.post("/api/synthesize", json=_body(duration=0.001))
    data, _ = _read_wav(response.content)
    assert len(data) == round(DURATION_MIN * SR)


# --------------------------------------------------------------------------- #
# POST /api/analyze
# --------------------------------------------------------------------------- #


def test_analyze_measures_masc_a(client: TestClient) -> None:
    response = client.post("/api/analyze", json=_body(duration=0.6))
    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"f0", "formants", "hnr", "alpha_ratio"}

    f0 = result["f0"]
    assert f0 is not None
    assert f0 == pytest.approx(PROFILES["masc"].f0, rel=0.05)

    formants = result["formants"]
    assert len(formants) == 3
    assert 600.0 < formants[0] < 950.0  # masc "a" F1 target is 768 Hz
    finite = [f for f in formants if f is not None]
    assert finite == sorted(finite)

    assert result["hnr"] is not None
    assert result["hnr"] > 5.0  # modal voice is strongly harmonic
    assert isinstance(result["alpha_ratio"], float)


def test_analyze_tracks_f0_override(client: TestClient) -> None:
    response = client.post("/api/analyze", json=_body(duration=0.6, overrides={"f0": 180.0}))
    assert response.json()["f0"] == pytest.approx(180.0, rel=0.05)


def test_analyze_silence_returns_nulls(client: TestClient) -> None:
    response = client.post("/api/analyze", json=_body(overrides={"av": 0.0, "ah": 0.0}))
    assert response.status_code == 200
    result = response.json()
    assert result["f0"] is None
    assert result["formants"] == [None, None, None]
    assert result["hnr"] is None


def test_analyze_morph_mode(client: TestClient) -> None:
    body = _body(mode="morph", duration=1.0, morph={"from": "masc", "to": "fem"})
    result = client.post("/api/analyze", json=body).json()
    f0 = result["f0"]
    assert f0 is not None
    low = min(PROFILES["masc"].f0, PROFILES["fem"].f0)
    high = max(PROFILES["masc"].f0, PROFILES["fem"].f0)
    assert low * 0.9 <= f0 <= high * 1.1
