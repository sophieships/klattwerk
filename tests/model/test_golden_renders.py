"""Gate 3 reproducibility suite: golden render and probe hashes regenerate exactly.

ADR-007 policy: hashes are committed (``fixtures/golden/renders/index.json``,
``fixtures/probes/*.yaml``), audio is regenerated and never committed. Each entry here is
re-rendered from its fixture specification on the block path and must reproduce the
frozen digests bit for bit — waveform (float64 little-endian bytes), WAV byte stream, and
canonical spec. A hash change is a model change: it requires either a defect fix recorded
in ``DECISIONS.md`` or a new ``model_version``, never a silent re-freeze.

Exact hashes are a *reference-platform* claim (``specs/reference-platform-v1.md``): the
resonator kernel already fails loudly at import on an unrecognized multiply-add rounding
profile, so a foreign platform fails there rather than producing a confusing hash diff
here. Other platforms owe metric-level equivalence, which is a Gate 5 concern.

The probe fixtures additionally pin the diagnostic-probe path: impulse and reserved-
stream noise through the V-A cascade. The probe stream is never consumed by a voice
render (model-v1 §10.2), so these hashes cannot move when source features change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from klattwerk.model.probes import impulse_probe, noise_probe
from klattwerk.model.render import render_voice
from klattwerk.model.resonator import cascade
from klattwerk.model.wav import encode_float32_wav
from klattwerk.spec.canonical import spec_sha256
from klattwerk.spec.loader import load_voice_spec

FIXTURE_ROOT = Path(__file__).resolve().parents[2] / "fixtures"
GOLDEN_INDEX = FIXTURE_ROOT / "golden" / "renders" / "index.json"
PROBE_FILES = sorted((FIXTURE_ROOT / "probes").glob("*.yaml"))

_INDEX = json.loads(GOLDEN_INDEX.read_text(encoding="utf-8"))
_ENTRIES = sorted(_INDEX["entries"].items())


def _digest(samples: np.ndarray) -> str:
    """SHA-256 of float64 samples as raw little-endian bytes (the index convention)."""
    return hashlib.sha256(np.asarray(samples).astype("<f8").tobytes()).hexdigest()


def test_golden_corpus_is_present() -> None:
    """Deleting a golden entry or probe fixture must fail the build, not shrink it."""
    assert len(_ENTRIES) == 3, [name for name, _ in _ENTRIES]
    assert len(PROBE_FILES) == 2, [path.name for path in PROBE_FILES]
    assert _INDEX["evaluation_path"] == "block"


@pytest.mark.parametrize("name,entry", _ENTRIES, ids=[name for name, _ in _ENTRIES])
def test_golden_render_obeys_platform_reproducibility_policy(
    name: str, entry: dict, reference_build: bool
) -> None:
    """Require frozen hashes on the reference build and repeatability elsewhere."""
    spec = load_voice_spec(FIXTURE_ROOT / "voices" / f"{name}.yaml")
    assert spec_sha256(spec) == entry["spec_sha256"], (
        f"{name}: the fixture specification itself changed; golden hashes freeze a"
        " document, and a changed document is a different render"
    )
    result = render_voice(spec)
    assert result.oversample_factor == entry["oversample_factor"]
    assert result.waveform.size == entry["n_samples"]
    wav = encode_float32_wav(result.waveform, entry["sample_rate_hz"])
    if reference_build:
        assert _digest(result.waveform) == entry["waveform_sha256"], (
            f"{name}: waveform hash mismatch — a model change (record it in DECISIONS.md"
            " or mint a new model_version), never a silent re-freeze"
        )
        assert hashlib.sha256(wav).hexdigest() == entry["wav_sha256"]
    else:
        repeated = render_voice(spec)
        assert np.array_equal(result.waveform, repeated.waveform)
        assert wav == encode_float32_wav(repeated.waveform, entry["sample_rate_hz"])


@pytest.mark.parametrize("path", PROBE_FILES, ids=[path.name for path in PROBE_FILES])
def test_probe_fixture_obeys_platform_reproducibility_policy(
    path: Path, reference_build: bool
) -> None:
    """Require frozen hashes on the reference build and repeatability elsewhere."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if doc["probe"] == "impulse":
        excitation = impulse_probe(
            doc["n_samples"], amplitude=doc["amplitude"], position=doc["position"]
        )
    else:
        assert doc["probe"] == "noise"
        excitation = noise_probe(doc["n_samples"], user_seed=doc["user_seed"])
    response = cascade(
        excitation,
        np.asarray(doc["tract"]["formants_hz"], dtype=np.float64),
        np.asarray(doc["tract"]["bandwidths_hz"], dtype=np.float64),
        float(doc["sample_rate_hz"]),
    )
    if reference_build:
        assert _digest(response) == doc["golden"]["response_sha256"], (
            f"{path.name}: probe response hash mismatch — the cascade or the probe path"
            " changed behaviour"
        )
    else:
        repeated = cascade(
            excitation,
            np.asarray(doc["tract"]["formants_hz"], dtype=np.float64),
            np.asarray(doc["tract"]["bandwidths_hz"], dtype=np.float64),
            float(doc["sample_rate_hz"]),
        )
        assert np.array_equal(response, repeated)
