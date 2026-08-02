"""Canonical serialization of voice specifications, for hashing.

The canonical form is part of the versioned contract: render manifests bind to the input
specification through ``spec_sha256``, so two semantically identical documents MUST
canonicalize to byte-identical text on every platform, forever within
``klattwerk.voice/v1``. The frozen rules are:

1. **Validate first.** Only documents that pass :func:`validate_voice_document` have a
   canonical form; hashing an invalid document is meaningless.
2. **Resolve scalars.** A bare scalar and a single knot at ``t = 0`` are semantically
   identical (model-v1 §4.1 rule 2); both become the explicit trajectory object
   ``{"interpolation": "linear", "points": [[0.0, value]]}``.
3. **Fill every default.** Every optional field with a schema default is materialized
   (sample rate, oversampling factor, output gain, headroom policy, tilt, voicing and
   aspiration gains, the jitter/shimmer/flutter blocks, tract topology). A document that
   spells a default out and one that omits it hash identically. ``analysis_request`` has
   no default and appears only when present.
4. **Normalize numeric types.** ``seed``, ``sample_rate_hz``, and
   ``source_oversample_factor`` are integers; every other numeric leaf is a float, so
   ``120`` and ``120.0`` serialize identically.
5. **Sort object keys** lexicographically at every level.
6. **No insignificant whitespace**: separators are ``","`` and ``":"``.
7. **Floats use Python's shortest round-trip repr** (IEEE-754 binary64), which is
   platform-independent, so the text is stable across machines. NaN and infinities are
   impossible here (validation rejects them) and serialization enforces that
   (``allow_nan=False``).
8. **UTF-8**, no BOM, no trailing newline. ``spec_sha256`` hashes exactly these bytes.

Changing any rule above changes every hash and therefore requires a new schema version.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from klattwerk.spec.model import VoiceSpec
from klattwerk.spec.schema import validate_voice_document

_RENDER_DEFAULTS: dict[str, Any] = {
    "sample_rate_hz": 48000,
    "source_oversample_factor": 8,
    "output_gain_db": 0.0,
    "headroom_policy": "error",
}

_SOURCE_DEFAULTS: dict[str, float] = {
    "tilt_db_at_3khz": 0.0,
    "voicing_gain_db": 0.0,
    "aspiration_gain_db": -120.0,
}

_JITTER_DEFAULTS: dict[str, Any] = {
    "metric": "local",
    "target_pct": 0.0,
    "distribution": "uniform",
    "max_period_deviation_pct": 5.0,
}

_SHIMMER_DEFAULTS: dict[str, Any] = {
    "metric": "local",
    "target_pct": 0.0,
    "distribution": "log_uniform",
    "max_amplitude_deviation_pct": 20.0,
}

_FLUTTER_DEFAULTS: dict[str, Any] = {
    "model": "klatt_1990_three_sine",
    "amount_pct": 0.0,
}

_TOPOLOGY_DEFAULT = "cascade"


def _resolved_trajectory(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return {
            "interpolation": str(raw.get("interpolation", "linear")),
            "points": [[float(t), float(v)] for t, v in raw["points"]],
        }
    return {"interpolation": "linear", "points": [[0.0, float(raw)]]}


def _resolved_perturbation(raw: Any, defaults: dict[str, Any]) -> dict[str, Any]:
    raw = raw or {}
    out: dict[str, Any] = {}
    for key, default in defaults.items():
        value = raw.get(key, default)
        out[key] = float(value) if isinstance(default, float) else str(value)
    return out


def resolved_document(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and resolve a voice document to its fully explicit form.

    Applies rules 1–4 of the module contract: validation, scalar-to-trajectory
    resolution, default filling, and numeric-type normalization. The result is itself a
    valid ``klattwerk.voice/v1`` document and resolves to itself (idempotence).

    Parameters
    ----------
    doc
        Parsed voice specification (plain JSON types).

    Returns
    -------
    dict
        New document; the input is not mutated.

    Raises
    ------
    SpecError
        If the document is invalid.
    """
    validate_voice_document(doc)
    render = doc["render"]
    source = doc["source"]
    tract = doc["tract"]

    out: dict[str, Any] = {
        "schema_version": str(doc["schema_version"]),
        "model_version": str(doc["model_version"]),
        "render": {
            "sample_rate_hz": int(
                render.get("sample_rate_hz", _RENDER_DEFAULTS["sample_rate_hz"])
            ),
            "duration_s": float(render["duration_s"]),
            "source_oversample_factor": int(
                render.get(
                    "source_oversample_factor",
                    _RENDER_DEFAULTS["source_oversample_factor"],
                )
            ),
            "seed": int(render["seed"]),
            "output_gain_db": _resolved_trajectory(
                render.get("output_gain_db", _RENDER_DEFAULTS["output_gain_db"])
            ),
            "headroom_policy": str(
                render.get("headroom_policy", _RENDER_DEFAULTS["headroom_policy"])
            ),
        },
        "source": {
            "f0_hz": _resolved_trajectory(source["f0_hz"]),
            "open_quotient": _resolved_trajectory(source["open_quotient"]),
            "tilt_db_at_3khz": _resolved_trajectory(
                source.get("tilt_db_at_3khz", _SOURCE_DEFAULTS["tilt_db_at_3khz"])
            ),
            "voicing_gain_db": _resolved_trajectory(
                source.get("voicing_gain_db", _SOURCE_DEFAULTS["voicing_gain_db"])
            ),
            "aspiration_gain_db": _resolved_trajectory(
                source.get("aspiration_gain_db", _SOURCE_DEFAULTS["aspiration_gain_db"])
            ),
            "jitter": _resolved_perturbation(source.get("jitter"), _JITTER_DEFAULTS),
            "shimmer": _resolved_perturbation(source.get("shimmer"), _SHIMMER_DEFAULTS),
            "flutter": _resolved_perturbation(source.get("flutter"), _FLUTTER_DEFAULTS),
        },
        "tract": {
            "topology": str(tract.get("topology", _TOPOLOGY_DEFAULT)),
            "oral_formants": [
                {
                    "frequency_hz": _resolved_trajectory(formant["frequency_hz"]),
                    "bandwidth_hz": _resolved_trajectory(formant["bandwidth_hz"]),
                }
                for formant in tract["oral_formants"]
            ],
        },
    }
    if "analysis_request" in doc:
        out["analysis_request"] = {
            key: str(value) for key, value in doc["analysis_request"].items()
        }
    return out


def canonicalize(spec: Mapping[str, Any] | VoiceSpec) -> str:
    """Serialize a voice specification to its canonical text.

    Parameters
    ----------
    spec
        A parsed voice document (plain JSON types) or a :class:`VoiceSpec`.

    Returns
    -------
    str
        Canonical serialization under the frozen module rules. Encode as UTF-8 to obtain
        the exact bytes that :func:`spec_sha256` hashes.

    Raises
    ------
    SpecError
        If the specification is invalid.
    """
    doc = spec.to_document() if isinstance(spec, VoiceSpec) else spec
    resolved = resolved_document(doc)
    return json.dumps(
        resolved,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def spec_sha256(spec: Mapping[str, Any] | VoiceSpec) -> str:
    """SHA-256 of the canonical UTF-8 serialization of a voice specification.

    This is the ``input_spec_sha256`` recorded in render manifests and validation
    reports.

    Parameters
    ----------
    spec
        A parsed voice document (plain JSON types) or a :class:`VoiceSpec`.

    Returns
    -------
    str
        64 lowercase hexadecimal characters.

    Raises
    ------
    SpecError
        If the specification is invalid.
    """
    return hashlib.sha256(canonicalize(spec).encode("utf-8")).hexdigest()
