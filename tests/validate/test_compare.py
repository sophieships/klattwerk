from __future__ import annotations

from klattwerk.validate.compare import _passes


def test_tolerance_max_uses_larger_allowance() -> None:
    tolerance = {"combination": "max", "absolute_hz": 5.0, "relative_pct": 2.0}
    assert _passes(8.0, 500.0, tolerance)
    assert not _passes(11.0, 500.0, tolerance)


def test_tolerance_min_requires_both_allowances() -> None:
    tolerance = {"combination": "min", "absolute_hz": 5.0, "relative_pct": 2.0}
    assert _passes(4.0, 500.0, tolerance)
    assert not _passes(8.0, 500.0, tolerance)
