"""Voice specification schema, validation, canonicalization, and the render CLI."""

from klattwerk.spec.canonical import canonicalize, resolved_document, spec_sha256
from klattwerk.spec.errors import SpecError, SpecErrorCode
from klattwerk.spec.loader import load_voice_spec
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
from klattwerk.spec.schema import (
    render_manifest_schema,
    validate_render_manifest,
    validate_validation_report,
    validate_voice_document,
    validation_report_schema,
    voice_schema,
)

__all__ = [
    "AnalysisRequest",
    "FlutterSpec",
    "FormantSpec",
    "JitterSpec",
    "RenderSettings",
    "ShimmerSpec",
    "SourceSpec",
    "SpecError",
    "SpecErrorCode",
    "TractSpec",
    "Trajectory",
    "VoiceSpec",
    "canonicalize",
    "load_voice_spec",
    "render_manifest_schema",
    "resolved_document",
    "spec_sha256",
    "validate_render_manifest",
    "validate_validation_report",
    "validate_voice_document",
    "validation_report_schema",
    "voice_schema",
]
