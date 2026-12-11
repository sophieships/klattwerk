"""Gate 3 artifact suite: float32 WAV export and the render manifest.

Covers model-v1 §16.1–§16.3 for ``klattwerk.model.wav`` and ``klattwerk.model.manifest``:

- the encoded WAV is a well-formed ``WAVE_FORMAT_IEEE_FLOAT`` mono stream: the header is
  parsed independently with ``struct`` in this test, and the file round-trips through
  ``scipy.io.wavfile`` (an independent reader) to the exact float32 samples;
- export is deterministic and value-preserving: samples beyond full scale are written
  unchanged (§16.1 — policies report, never repair), and the only lossy step is the
  declared float64 → float32 conversion;
- level metrics implement the §16.3 definitions, including the frozen steady-state
  region rule and honest clipped/nonfinite counting;
- the manifest binds the render: wav and canonical-spec hashes verify against the
  artifacts, PRNG stream records reproduce the derived initial states with truthful
  consumption counts (zero-target streams report 0 and null perturbation records),
  decimator identity matches the pinned artifact, and the document validates against the
  frozen ``render-manifest-v1`` schema;
- identity fields are never guessed: explicit overrides land verbatim in the document.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np
import pytest
from scipy.io import wavfile

from klattwerk.model import constants
from klattwerk.model import manifest as manifest_module
from klattwerk.model.manifest import build_manifest, detect_renderer_identity
from klattwerk.model.render import render_voice
from klattwerk.model.resample import design_decimator
from klattwerk.model.rng import derive_stream_state
from klattwerk.model.wav import encode_float32_wav, level_metrics, write_float32_wav
from klattwerk.spec.canonical import spec_sha256
from klattwerk.spec.model import (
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
from klattwerk.spec.schema import validate_render_manifest

F0_HZ = 123.4
DURATION_S = 0.0601
SAMPLE_RATE_HZ = 44100
FACTOR = 4


def _make_spec(*, seed: int = 0, jitter_pct: float = 0.0, shimmer_pct: float = 0.0) -> VoiceSpec:
    """A small validated spec; perturbation targets exercise the manifest records."""
    render = RenderSettings(
        sample_rate_hz=SAMPLE_RATE_HZ,
        duration_s=DURATION_S,
        source_oversample_factor=FACTOR,
        seed=int(seed),
        output_gain_db=Trajectory.constant(0.0),
        headroom_policy="error",
    )
    source = SourceSpec(
        f0_hz=Trajectory.constant(F0_HZ),
        open_quotient=Trajectory.constant(0.6),
        tilt_db_at_3khz=Trajectory.constant(6.0),
        voicing_gain_db=Trajectory.constant(-6.0),
        aspiration_gain_db=Trajectory.constant(-24.0),
        jitter=JitterSpec(
            metric="local",
            target_pct=float(jitter_pct),
            distribution="uniform",
            max_period_deviation_pct=10.0,
        ),
        shimmer=ShimmerSpec(
            metric="local",
            target_pct=float(shimmer_pct),
            distribution="log_uniform",
            max_amplitude_deviation_pct=40.0,
        ),
        flutter=FlutterSpec(model="klatt_1990_three_sine", amount_pct=0.0),
    )
    tract = TractSpec(
        topology="cascade",
        oral_formants=tuple(
            FormantSpec(
                frequency_hz=Trajectory.constant(f_hz),
                bandwidth_hz=Trajectory.constant(b_hz),
            )
            for f_hz, b_hz in zip(
                (500.0, 1500.0, 2500.0, 3500.0, 4500.0),
                (60.0, 90.0, 120.0, 175.0, 250.0),
                strict=True,
            )
        ),
    )
    return VoiceSpec(
        schema_version=constants.SCHEMA_VERSION,
        model_version=constants.MODEL_VERSION,
        render=render,
        source=source,
        tract=tract,
        analysis_request=None,
    )


# --- WAV export (§16.2) --------------------------------------------------------------------


def test_wav_header_is_ieee_float_mono() -> None:
    """The RIFF layout parsed independently: fmt tag 3, mono, 32-bit, fact count."""
    rng = np.random.default_rng(3)
    samples = rng.normal(scale=0.25, size=1000)
    payload = encode_float32_wav(samples, SAMPLE_RATE_HZ)

    assert payload[:4] == b"RIFF" and payload[8:12] == b"WAVE"
    (riff_size,) = struct.unpack_from("<I", payload, 4)
    assert riff_size == len(payload) - 8

    assert payload[12:16] == b"fmt "
    tag, channels, fs, byte_rate, block_align, bits = struct.unpack_from("<HHIIHH", payload, 20)
    assert (tag, channels, fs, bits) == (0x0003, 1, SAMPLE_RATE_HZ, 32)
    assert (byte_rate, block_align) == (SAMPLE_RATE_HZ * 4, 4)

    assert payload[36:40] == b"fact"
    (fact_count,) = struct.unpack_from("<I", payload, 44)
    assert fact_count == samples.size

    assert payload[48:52] == b"data"
    (data_size,) = struct.unpack_from("<I", payload, 52)
    assert data_size == 4 * samples.size
    decoded = np.frombuffer(payload[56:], dtype="<f4")
    assert np.array_equal(decoded, samples.astype(np.float32))


def test_wav_roundtrips_through_an_independent_reader(tmp_path) -> None:
    """``scipy.io.wavfile`` reads back the exact float32 samples at the right rate."""
    rng = np.random.default_rng(11)
    samples = rng.normal(scale=0.5, size=2048)
    samples[100] = 1.5  # §16.1: over-full-scale values are written unchanged
    path = tmp_path / "render.wav"
    written = write_float32_wav(path, samples, SAMPLE_RATE_HZ)
    assert path.read_bytes() == written

    rate, decoded = wavfile.read(path)
    assert rate == SAMPLE_RATE_HZ
    assert decoded.dtype == np.float32
    assert np.array_equal(decoded, samples.astype(np.float32))
    assert decoded[100] == np.float32(1.5)


def test_wav_encoding_is_deterministic() -> None:
    """Identical samples produce byte-identical files (hashable artifacts)."""
    samples = np.sin(np.linspace(0.0, 20.0, 4321))
    assert encode_float32_wav(samples, 48000) == encode_float32_wav(samples, 48000)


# --- level metrics (§16.3) -----------------------------------------------------------------


def test_level_metrics_on_a_known_signal() -> None:
    """Peak, RMS, DC, clipped and nonfinite counts on a constructed waveform."""
    n = round(DURATION_S * SAMPLE_RATE_HZ)
    x = np.full(n, 0.5)
    x[0] = -1.5  # clipped, and the peak
    metrics = level_metrics(x, SAMPLE_RATE_HZ, DURATION_S)
    assert metrics.peak == 1.5
    assert metrics.clipped_sample_count == 1
    assert metrics.nonfinite_sample_count == 0
    assert metrics.dc_offset == pytest.approx(np.mean(x))
    assert metrics.rms_full == pytest.approx(np.sqrt(np.mean(np.square(x))))

    margin = min(0.2, 0.2 * DURATION_S)
    assert metrics.steady_state_region_s == (margin, DURATION_S - margin)
    times = np.arange(n) / SAMPLE_RATE_HZ
    inside = (times >= margin) & (times <= DURATION_S - margin)
    assert metrics.rms_steady_state == pytest.approx(np.sqrt(np.mean(np.square(x[inside]))))

    with_nan = x.copy()
    with_nan[5] = np.nan
    assert level_metrics(with_nan, SAMPLE_RATE_HZ, DURATION_S).nonfinite_sample_count == 1


# --- manifest (§16.3) ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def perturbed_manifest_bundle(tmp_path_factory):
    """One perturbed render with its WAV and manifest, shared across assertions."""
    spec = _make_spec(seed=17, jitter_pct=1.0, shimmer_pct=3.0)
    result = render_voice(spec)
    path = tmp_path_factory.mktemp("artifact") / "render.wav"
    wav_bytes = write_float32_wav(path, result.waveform, SAMPLE_RATE_HZ)
    manifest = build_manifest(spec, result, wav_bytes)
    return spec, result, path, wav_bytes, manifest


def test_manifest_validates_and_binds_the_artifacts(perturbed_manifest_bundle) -> None:
    """The document satisfies the frozen schema and its hashes verify (§16.3)."""
    spec, result, path, _, manifest = perturbed_manifest_bundle
    validate_render_manifest(manifest)
    assert manifest["hashes"]["wav_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["hashes"]["input_spec_sha256"] == spec_sha256(spec)
    assert manifest["render"]["n_output_samples"] == result.waveform.size
    assert manifest["render"]["block_length_samples"] == constants.TIME_VARYING_BLOCK_LEN
    assert manifest["render"]["evaluation_path"] == "block"
    assert manifest["levels"]["clipped_sample_count"] == result.clipped_sample_count
    assert manifest["levels"]["nonfinite_sample_count"] == 0


def test_manifest_prng_records_are_truthful(perturbed_manifest_bundle) -> None:
    """Stream states reproduce the §10.2 derivation; consumption counts are honest."""
    spec, result, _, _, manifest = perturbed_manifest_bundle
    streams = manifest["prng"]["streams"]
    for name in ("aspiration", "jitter", "shimmer"):
        expected = [format(w, "016x") for w in derive_stream_state(spec.render.seed, name)]
        assert streams[name]["initial_state"] == expected
    assert streams["aspiration"]["values_consumed"] == result.waveform.size
    assert result.source.jitter is not None and result.source.shimmer is not None
    assert streams["jitter"]["values_consumed"] == result.source.jitter.multipliers.size
    assert streams["shimmer"]["values_consumed"] == result.source.shimmer.gains.size

    perturbation = manifest["perturbation"]
    assert perturbation["jitter"]["target_pct"] == 1.0
    assert perturbation["jitter"]["achieved_pct"] == result.source.jitter.achieved_pct
    assert perturbation["shimmer"]["target_pct"] == 3.0
    assert abs(perturbation["shimmer"]["mean_multiplier_error"]) <= 1e-12
    assert perturbation["n_target_cycles"] == result.source.jitter.n_target_cycles


def test_manifest_decimator_identity_matches_the_pinned_artifact(
    perturbed_manifest_bundle,
) -> None:
    """Taps, group delay, and coefficient hash come from the verified design (§15.3)."""
    _, _, _, _, manifest = perturbed_manifest_bundle
    design = design_decimator(FACTOR)
    assert manifest["decimator"]["design"] == "kaiser-fir-105db-v1"
    assert manifest["decimator"]["taps"] == design.taps.size
    assert manifest["decimator"]["group_delay_os_samples"] == design.group_delay_samples
    assert manifest["decimator"]["coefficient_sha256"] == design.sha256
    assert manifest["levels"]["initial_trimmed_delay_os_samples"] == design.group_delay_samples
    assert manifest["levels"]["trailing_guard_os_samples"] == design.group_delay_samples


def test_zero_target_streams_report_zero_and_null_records(tmp_path) -> None:
    """Zero perturbation targets: values_consumed 0, null §11.10/§12.6 records."""
    spec = _make_spec(seed=2)
    result = render_voice(spec, cascade_mode="per_sample")
    wav_bytes = write_float32_wav(tmp_path / "r.wav", result.waveform, SAMPLE_RATE_HZ)
    manifest = build_manifest(spec, result, wav_bytes)
    assert manifest["prng"]["streams"]["jitter"]["values_consumed"] == 0
    assert manifest["prng"]["streams"]["shimmer"]["values_consumed"] == 0
    assert manifest["perturbation"]["jitter"] is None
    assert manifest["perturbation"]["shimmer"] is None
    assert manifest["render"]["evaluation_path"] == "per_sample_reference"


def test_manifest_identity_overrides_land_verbatim(tmp_path) -> None:
    """Explicit git commit and lock hash are used as given, never re-derived."""
    spec = _make_spec(seed=1)
    result = render_voice(spec)
    wav_bytes = write_float32_wav(tmp_path / "r.wav", result.waveform, SAMPLE_RATE_HZ)
    manifest = build_manifest(
        spec,
        result,
        wav_bytes,
        git_commit="abcdef0123456789abcdef0123456789abcdef01",
        dependency_lock_sha256="b" * 64,
    )
    assert manifest["renderer"]["git_commit"] == "abcdef0123456789abcdef0123456789abcdef01"
    assert manifest["environment"]["dependency_lock_sha256"] == "b" * 64

    version, commit = detect_renderer_identity()
    assert version == manifest["renderer"]["version"]
    assert commit is not None  # this test runs in the source checkout


def test_installed_manifest_records_supplied_provenance(
    perturbed_manifest_bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, result, _, wav_bytes, _ = perturbed_manifest_bundle
    monkeypatch.setattr(manifest_module, "_repo_root", lambda: None)
    monkeypatch.setenv("KLATTWERK_GIT_COMMIT", "1234abc")
    monkeypatch.setenv("KLATTWERK_DEPENDENCY_LOCK_SHA256", "a" * 64)

    manifest = build_manifest(spec, result, wav_bytes)

    assert manifest["renderer"]["git_commit"] == "1234abc"
    assert manifest["environment"]["dependency_lock_sha256"] == "a" * 64
