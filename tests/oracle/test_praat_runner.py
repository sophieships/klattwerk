from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "tools" / "praat" / "run_oracle.py"
SPEC = importlib.util.spec_from_file_location("klattwerk_praat_oracle", RUNNER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_parser_extracts_prefixed_metric_row() -> None:
    f0, formants = MODULE.parse_oracle_stdout(
        "ordinary message\nKLATTWERK_ORACLE_V1\t120\t730\t1090\t2440\t3300\t4100\n"
    )
    assert f0 == 120.0
    assert formants == (730.0, 1090.0, 2440.0, 3300.0, 4100.0)


def test_parser_maps_undefined_values_to_none() -> None:
    f0, formants = MODULE.parse_oracle_stdout(
        "KLATTWERK_ORACLE_V1\tundefined\t730\t--undefined--\t2440\tnan\t4100\n"
    )
    assert f0 is None
    assert formants == (730.0, None, 2440.0, None, 4100.0)


def test_parser_rejects_missing_or_duplicate_rows() -> None:
    with pytest.raises(ValueError, match="found 0"):
        MODULE.parse_oracle_stdout("nothing useful")
    row = "KLATTWERK_ORACLE_V1\t120\t1\t2\t3\t4\t5\n"
    with pytest.raises(ValueError, match="found 2"):
        MODULE.parse_oracle_stdout(row + row)
