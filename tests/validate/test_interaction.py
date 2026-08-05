from __future__ import annotations

import copy
import json
from pathlib import Path

from klattwerk.model.render import render_voice
from klattwerk.model.wav import write_float32_wav
from klattwerk.spec import load_voice_spec
from klattwerk.validate.interaction import flutter_line_amplitudes
from klattwerk_analysis import AnalysisProfile, analyze_wav
from klattwerk_analysis.audio import load_wav
from klattwerk_analysis.f0 import track_f0

FIXTURE = Path("fixtures/voices/v-i-perturbations-safe-48k.yaml")


def _variant(tmp_path: Path, name: str, enabled: set[str]):
    base = load_voice_spec(FIXTURE).to_document()
    document = copy.deepcopy(base)
    if "jitter" not in enabled:
        document["source"]["jitter"]["target_pct"] = 0.0
    if "shimmer" not in enabled:
        document["source"]["shimmer"]["target_pct"] = 0.0
    if "flutter" not in enabled:
        document["source"]["flutter"]["amount_pct"] = 0.0
    spec = load_voice_spec(json.dumps(document))
    rendered = render_voice(spec)
    wav = tmp_path / f"{name}.wav"
    write_float32_wav(wav, rendered.waveform, spec.render.sample_rate_hz)
    analysis = analyze_wav(wav, AnalysisProfile(profile_name="mvp-perturbation-safe-v1"))
    audio = load_wav(wav)
    f0_track = track_f0(audio.samples, audio.sample_rate_hz, f0_min_hz=50.0, f0_max_hz=500.0)
    return rendered, analysis, f0_track


def test_isolated_and_combined_perturbations_remain_observable(tmp_path: Path) -> None:
    _, baseline, baseline_f0 = _variant(tmp_path, "baseline", set())
    _, jitter, _ = _variant(tmp_path, "jitter", {"jitter"})
    _, shimmer, _ = _variant(tmp_path, "shimmer", {"shimmer"})
    _, flutter, flutter_f0 = _variant(tmp_path, "flutter", {"flutter"})
    combined_render, combined, combined_f0 = _variant(
        tmp_path,
        "combined",
        {"jitter", "shimmer", "flutter"},
    )

    assert jitter.jitter_local_pct.value is not None
    assert baseline.jitter_local_pct.value is not None
    assert jitter.jitter_local_pct.value > baseline.jitter_local_pct.value
    assert combined.jitter_local_pct.value is not None
    assert combined.jitter_local_pct.value > baseline.jitter_local_pct.value

    assert shimmer.shimmer_local_pct.value is not None
    assert baseline.shimmer_local_pct.value is not None
    assert shimmer.shimmer_local_pct.value > baseline.shimmer_local_pct.value
    assert combined.shimmer_local_pct.value is not None
    assert combined.shimmer_local_pct.value > baseline.shimmer_local_pct.value

    baseline_lines = flutter_line_amplitudes(baseline_f0)
    flutter_lines = flutter_line_amplitudes(flutter_f0)
    combined_lines = flutter_line_amplitudes(combined_f0)
    for frequency in (4.7, 7.1, 12.7):
        assert flutter_lines[frequency] > baseline_lines[frequency]
        assert combined_lines[frequency] > baseline_lines[frequency]

    assert combined_render.source.jitter is not None
    assert combined_render.source.shimmer is not None
    assert abs(combined_render.source.jitter.achieved_pct - 0.5) < 1e-6
    assert abs(combined_render.source.shimmer.achieved_pct - 3.0) < 1e-6
