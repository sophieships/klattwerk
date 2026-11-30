"""Tests for WAV loading and integrity reporting in ``klattwerk_analysis.audio``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from klattwerk_analysis.audio import IntegrityReport, integrity_report, load_wav


def write_wav(
    path: Path,
    samples: np.ndarray,
    sample_rate_hz: int = 44100,
    subtype: str = "FLOAT",
) -> Path:
    sf.write(str(path), samples, sample_rate_hz, subtype=subtype)
    return path


class TestLoadWav:
    def test_float32_mono_round_trip(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(20260802)
        original = rng.uniform(-0.8, 0.8, size=4410).astype(np.float32)
        path = write_wav(tmp_path / "f32.wav", original, 44100, "FLOAT")

        audio = load_wav(path)
        assert audio.sample_rate_hz == 44100
        assert audio.samples.dtype == np.float64
        assert audio.samples.ndim == 1
        assert audio.samples.shape == (4410,)
        # FLOAT storage is exact for float32-representable values.
        np.testing.assert_array_equal(audio.samples, original.astype(np.float64))

    def test_accepts_str_path(self, tmp_path: Path) -> None:
        path = write_wav(tmp_path / "s.wav", np.zeros(100, dtype=np.float32))
        assert load_wav(str(path)).samples.size == 100

    def test_pcm16_mono_within_quantization_error(self, tmp_path: Path) -> None:
        t = np.arange(4800) / 48000.0
        original = (0.5 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float64)
        path = write_wav(tmp_path / "p16.wav", original, 48000, "PCM_16")

        audio = load_wav(path)
        assert audio.sample_rate_hz == 48000
        assert audio.samples.dtype == np.float64
        # 16-bit quantization: one LSB is 2**-15.
        np.testing.assert_allclose(audio.samples, original, atol=2.0**-15)

    def test_pcm24_mono_loads(self, tmp_path: Path) -> None:
        original = np.linspace(-0.9, 0.9, 1000).astype(np.float64)
        path = write_wav(tmp_path / "p24.wav", original, 44100, "PCM_24")
        np.testing.assert_allclose(load_wav(path).samples, original, atol=2.0**-23)

    def test_samples_beyond_unity_survive_loading(self, tmp_path: Path) -> None:
        # Absolute levels are meaningful and may legitimately exceed |1.0|;
        # float subtypes must carry them through unaltered.
        original = np.array([0.5, 1.5, -2.25, 0.0], dtype=np.float32)
        path = write_wav(tmp_path / "hot.wav", original, 44100, "FLOAT")
        np.testing.assert_array_equal(load_wav(path).samples, original.astype(np.float64))

    def test_stereo_float32_rejected(self, tmp_path: Path) -> None:
        stereo = np.zeros((1000, 2), dtype=np.float32)
        path = write_wav(tmp_path / "st_f32.wav", stereo, 44100, "FLOAT")
        with pytest.raises(ValueError, match="mono"):
            load_wav(path)

    def test_stereo_pcm16_rejected(self, tmp_path: Path) -> None:
        stereo = np.zeros((1000, 2), dtype=np.float64)
        path = write_wav(tmp_path / "st_p16.wav", stereo, 48000, "PCM_16")
        with pytest.raises(ValueError, match="2 channels"):
            load_wav(path)

    def test_unreadable_file_raises(self, tmp_path: Path) -> None:
        bogus = tmp_path / "not_audio.wav"
        bogus.write_bytes(b"this is not a wav file")
        with pytest.raises(sf.LibsndfileError):
            load_wav(bogus)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(sf.LibsndfileError):
            load_wav(tmp_path / "absent.wav")

    def test_loaded_samples_are_read_only(self, tmp_path: Path) -> None:
        path = write_wav(tmp_path / "ro.wav", np.zeros(10, dtype=np.float32))
        audio = load_wav(path)
        with pytest.raises(ValueError, match="read-only"):
            audio.samples[0] = 1.0


class TestIntegrityReportNumbers:
    def test_constant_signal_exact_statistics(self) -> None:
        report = integrity_report(np.full(441, 0.5), 44100)
        assert report.n_samples == 441
        assert report.duration_s == pytest.approx(441 / 44100)
        assert report.peak == 0.5
        assert report.rms == pytest.approx(0.5)
        assert report.dc_offset == pytest.approx(0.5)
        assert report.clipped_sample_count == 0
        assert report.nonfinite_sample_count == 0
        assert report.status == "ok"
        assert report.issues == ()

    def test_negative_constant_peak_is_absolute(self) -> None:
        report = integrity_report(np.full(100, -0.25), 48000)
        assert report.peak == 0.25
        assert report.dc_offset == pytest.approx(-0.25)
        assert report.rms == pytest.approx(0.25)

    def test_zero_mean_square_wave(self) -> None:
        samples = np.tile([0.5, -0.5], 500)
        report = integrity_report(samples, 48000)
        assert report.dc_offset == pytest.approx(0.0)
        assert report.rms == pytest.approx(0.5)
        assert report.peak == 0.5

    def test_known_clipped_count(self) -> None:
        samples = np.full(50, 0.5)
        samples[3] = 1.5
        samples[17] = -2.0
        samples[42] = 1.0000001
        report = integrity_report(samples, 44100)
        assert report.clipped_sample_count == 3
        assert report.peak == 2.0
        # Clipping-range levels are the producer's business: reported, not failed.
        assert report.status == "ok"
        assert any("|1.0|" in issue for issue in report.issues)

    def test_exactly_unity_is_not_clipped(self) -> None:
        report = integrity_report(np.array([1.0, -1.0, 0.0]), 44100)
        assert report.clipped_sample_count == 0
        assert report.status == "ok"
        assert report.issues == ()

    def test_samples_never_altered(self) -> None:
        samples = np.array([0.5, 1.5, np.nan, -3.0])
        before = samples.copy()
        integrity_report(samples, 44100)
        np.testing.assert_array_equal(samples, before, strict=True)


class TestIntegrityReportDefects:
    def test_injected_nan_fails(self) -> None:
        samples = np.full(100, 0.5)
        samples[5] = np.nan
        report = integrity_report(samples, 44100)
        assert report.nonfinite_sample_count == 1
        assert report.status == "failed"
        assert any("non-finite" in issue for issue in report.issues)
        # Statistics still describe the finite part.
        assert report.peak == 0.5
        assert report.rms == pytest.approx(0.5)
        assert report.dc_offset == pytest.approx(0.5)

    def test_infinities_count_as_nonfinite(self) -> None:
        samples = np.array([0.5, np.inf, -np.inf, np.nan, 0.5])
        report = integrity_report(samples, 48000)
        assert report.nonfinite_sample_count == 3
        assert report.status == "failed"
        # Infinite samples never contaminate peak or the clipped count.
        assert report.peak == 0.5
        assert report.clipped_sample_count == 0

    def test_empty_signal_fails(self) -> None:
        report = integrity_report(np.array([]), 44100)
        assert report.n_samples == 0
        assert report.duration_s == 0.0
        assert report.peak == 0.0
        assert report.rms == 0.0
        assert report.dc_offset == 0.0
        assert report.status == "failed"
        assert any("empty" in issue for issue in report.issues)

    def test_all_nonfinite_signal(self) -> None:
        report = integrity_report(np.full(10, np.nan), 44100)
        assert report.nonfinite_sample_count == 10
        assert report.status == "failed"
        assert report.peak == 0.0

    def test_non_1d_rejected(self) -> None:
        with pytest.raises(ValueError, match="1-D"):
            integrity_report(np.zeros((10, 2)), 44100)

    @pytest.mark.parametrize("bad_rate", [0, -44100])
    def test_nonpositive_sample_rate_rejected(self, bad_rate: int) -> None:
        with pytest.raises(ValueError, match="sample_rate"):
            integrity_report(np.zeros(10), bad_rate)


class TestIntegrityDocument:
    def test_json_round_trip(self) -> None:
        samples = np.full(50, 0.5)
        samples[0] = 1.5
        report = integrity_report(samples, 44100)
        doc = report.to_document()
        restored = json.loads(json.dumps(doc))
        assert restored == doc
        assert restored["n_samples"] == 50
        assert restored["duration_s"] == pytest.approx(50 / 44100)
        assert restored["peak"] == pytest.approx(1.5)
        assert restored["clipped_sample_count"] == 1
        assert restored["nonfinite_sample_count"] == 0
        assert restored["status"] == "ok"
        assert isinstance(restored["issues"], list)

    def test_document_types_are_plain_python(self) -> None:
        doc = integrity_report(np.full(10, 0.25), 48000).to_document()
        assert type(doc["n_samples"]) is int
        assert type(doc["clipped_sample_count"]) is int
        assert type(doc["nonfinite_sample_count"]) is int
        assert type(doc["duration_s"]) is float
        assert type(doc["peak"]) is float
        assert type(doc["rms"]) is float
        assert type(doc["dc_offset"]) is float
        assert type(doc["status"]) is str
        assert type(doc["issues"]) is list


class TestLoadThenReport:
    def test_end_to_end_on_written_file(self, tmp_path: Path) -> None:
        # A 100 Hz sine at 44100 Hz with two hot samples, written as FLOAT.
        t = np.arange(4410) / 44100.0
        samples = (0.4 * np.sin(2 * np.pi * 100.0 * t)).astype(np.float32)
        samples[100] = 1.25
        samples[200] = -1.25
        path = write_wav(tmp_path / "e2e.wav", samples, 44100, "FLOAT")

        audio = load_wav(path)
        report = integrity_report(audio.samples, audio.sample_rate_hz)
        assert isinstance(report, IntegrityReport)
        assert report.n_samples == 4410
        assert report.duration_s == pytest.approx(0.1)
        assert report.clipped_sample_count == 2
        assert report.peak == pytest.approx(1.25)
        assert report.status == "ok"
        json.dumps(report.to_document())
