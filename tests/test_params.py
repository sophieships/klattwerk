"""Validation tests for MVP control curves and parameter tracks."""

import math

import pytest

from klattwerk.params import Curve, ParamTrack


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_curve_rejects_nonfinite_times_and_values(value: float) -> None:
    with pytest.raises(ValueError, match="Curve point times and values must be finite"):
        Curve(((0.0, 60.0), (value, 70.0)))
    with pytest.raises(ValueError, match="Curve point times and values must be finite"):
        Curve(((0.0, 60.0), (0.1, value)))


@pytest.mark.parametrize("duration", [math.nan, math.inf, -math.inf, 0.0, -0.1])
def test_track_rejects_invalid_duration(duration: float) -> None:
    with pytest.raises(ValueError, match="Track duration must be finite and positive"):
        ParamTrack.steady(duration)


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ("[]", "Track JSON must be an object"),
        ('{"duration": 0.1, "param": {}}', "Unknown track JSON keys: 'param'"),
        ('{"duration": 0.1, "params": []}', 'Track JSON "params" must be an object'),
        ('{"duration": 0.1, "params": null}', 'Track JSON "params" must be an object'),
    ],
)
def test_track_json_rejects_invalid_shape(document: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        ParamTrack.from_json(document)


def test_track_json_allows_omitted_params() -> None:
    track = ParamTrack.from_json('{"duration": 0.1}')
    assert track.duration == 0.1
    assert track.get("f0").points == ((0.0, 120.0),)
