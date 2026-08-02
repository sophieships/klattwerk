"""Loading voice specifications from YAML or JSON into validated ``VoiceSpec`` objects.

YAML is parsed with ``yaml.safe_load`` only — a voice specification is data, and data
must never be able to instantiate objects. JSON input is tried first because every JSON
document is meant to parse identically whether it arrived here or at a strict JSON
parser; anything that is not JSON falls through to YAML.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from klattwerk.spec.canonical import resolved_document
from klattwerk.spec.errors import SpecError, SpecErrorCode
from klattwerk.spec.model import (
    AnalysisRequest,
    FlutterSpec,
    FormantSpec,
    JitterSpec,
    RenderSettings,
    ShimmerSpec,
    SourceSpec,
    TractSpec,
    Trajectory,
    VoiceSpec,
)

_SPEC_SUFFIXES = {".yaml", ".yml", ".json"}


def _read_text(path_or_text: str | Path) -> str:
    if isinstance(path_or_text, Path):
        return path_or_text.read_text(encoding="utf-8")
    if "\n" not in path_or_text:
        candidate = Path(path_or_text)
        try:
            is_file = candidate.suffix.lower() in _SPEC_SUFFIXES and candidate.is_file()
        except OSError:
            is_file = False
        if is_file:
            return candidate.read_text(encoding="utf-8")
    return path_or_text


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SpecError(
            SpecErrorCode.MALFORMED_DOCUMENT,
            "",
            f"document is neither valid JSON nor valid YAML: {exc}",
            None,
        ) from exc


def _spec_from_resolved(doc: Mapping[str, Any]) -> VoiceSpec:
    render = doc["render"]
    source = doc["source"]
    tract = doc["tract"]

    analysis_request = None
    if "analysis_request" in doc:
        raw = doc["analysis_request"]
        analysis_request = AnalysisRequest(
            profile=raw.get("profile"),
            expected_voice_range=raw.get("expected_voice_range"),
        )

    return VoiceSpec(
        schema_version=doc["schema_version"],
        model_version=doc["model_version"],
        render=RenderSettings(
            sample_rate_hz=render["sample_rate_hz"],
            duration_s=render["duration_s"],
            source_oversample_factor=render["source_oversample_factor"],
            seed=render["seed"],
            output_gain_db=Trajectory.from_document(render["output_gain_db"]),
            headroom_policy=render["headroom_policy"],
        ),
        source=SourceSpec(
            f0_hz=Trajectory.from_document(source["f0_hz"]),
            open_quotient=Trajectory.from_document(source["open_quotient"]),
            tilt_db_at_3khz=Trajectory.from_document(source["tilt_db_at_3khz"]),
            voicing_gain_db=Trajectory.from_document(source["voicing_gain_db"]),
            aspiration_gain_db=Trajectory.from_document(source["aspiration_gain_db"]),
            jitter=JitterSpec(**source["jitter"]),
            shimmer=ShimmerSpec(**source["shimmer"]),
            flutter=FlutterSpec(**source["flutter"]),
        ),
        tract=TractSpec(
            topology=tract["topology"],
            oral_formants=tuple(
                FormantSpec(
                    frequency_hz=Trajectory.from_document(formant["frequency_hz"]),
                    bandwidth_hz=Trajectory.from_document(formant["bandwidth_hz"]),
                )
                for formant in tract["oral_formants"]
            ),
        ),
        analysis_request=analysis_request,
    )


def load_voice_spec(path_or_text: str | Path) -> VoiceSpec:
    """Load, validate, and resolve a voice specification.

    Accepts a filesystem path (a :class:`~pathlib.Path`, or a single-line string naming
    an existing ``.yaml``/``.yml``/``.json`` file) or the document text itself, in YAML
    or JSON. YAML is parsed with ``yaml.safe_load``.

    Parameters
    ----------
    path_or_text
        Path to a specification file, or the specification text.

    Returns
    -------
    VoiceSpec
        Fully validated and resolved specification: every default filled, every scalar
        promoted to an explicit trajectory.

    Raises
    ------
    SpecError
        With a stable code and JSON pointer for any parse or validation failure —
        rejection always names a code, never a bare exception.
    """
    doc = _parse(_read_text(path_or_text))
    if not isinstance(doc, Mapping):
        raise SpecError(
            SpecErrorCode.MALFORMED_DOCUMENT,
            "",
            "a voice specification document must be a mapping at the top level, not"
            f" {type(doc).__name__}",
            doc,
        )
    return _spec_from_resolved(resolved_document(doc))
