from __future__ import annotations

import json
from pathlib import Path

from klattwerk.validate.sweep import _metric_summary, _set_pointer


def test_json_pointer_mutates_nested_lists() -> None:
    document = {"source": {"f0": {"points": [[0.0, 120.0]]}}}
    _set_pointer(document, "/source/f0/points/0/1", 210.0)
    assert document["source"]["f0"]["points"][0][1] == 210.0


def test_metric_summary_retains_every_status() -> None:
    results = [
        {"status": "pass", "error": 1.0},
        {"status": "fail", "error": -3.0},
        {"status": "inconclusive", "error": None},
    ]
    summary = _metric_summary(results)
    assert summary["observations"] == 3
    assert (summary["pass"], summary["fail"], summary["inconclusive"]) == (1, 1, 1)
    assert summary["max_absolute_error"] == 3.0


def test_checked_in_sweep_has_declared_cardinality() -> None:
    path = Path("experiments/sweeps/mvp-voice-calibration-v1.json")
    definition = json.loads(path.read_text())
    planned = 1
    for values in definition["axes"].values():
        planned *= len(values)
    assert planned == 18
    assert definition["base_fixture"].endswith("v-a-high-f0-210hz-48k.yaml")
