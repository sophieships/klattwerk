"""The Gate 0 example corpus: ten valid and twenty invalid voice specifications.

Every test here is parametrized over the files found on disk, never over a list written
in this module. Adding a fixture therefore cannot silently skip it, and the corpus-count
assertions turn a deleted fixture into a build failure rather than a quietly smaller
suite.

Header convention
-----------------
Each fixture begins with a comment block. A line of the exact form ``# key: value``
(one space after ``#``, a lowercase hyphenated key, one space after the colon) declares a
machine-readable field; the value is that single line. Continuation lines are indented
further (``#   ...``) and are prose for human readers only, which is why the key pattern
requires exactly one space after ``#``.

``fixtures/voices/*.yaml`` declare:

``fixture``
    Identity, equal to the filename stem.
``pattern``
    Formant pattern from Appendix A.4 of the source specification.
``profile``
    Validation/analysis profile. When the document carries an ``analysis_request``, its
    ``profile`` must be this same string.
``suite``
    Which conformance suite the condition belongs to.
``safe-domain``
    Starts with ``inside`` or ``OUTSIDE``: the fixture must take a position on the
    section 11.2 minimum safe-domain floor, and an outside position must say which
    clause it leaves and why.
``exercises``
    What the fixture is for.

``fixtures/invalid/*.yaml`` declare:

``expected-error``
    The :class:`SpecErrorCode` value the document must be rejected with. It is also the
    filename prefix before ``__``, so the corpus is readable as a directory listing and
    the two spellings check each other.
``location``
    The exact JSON pointer the error must carry.
``validation-mode``
    ``default`` for ordinary ``klattwerk.voice/v1`` validation, or ``strict-knot-window``
    for the opt-in ``reject_knots_outside_render`` lint. A ``strict-knot-window`` fixture
    must be *accepted* by default validation — otherwise it is testing something else.

Every invalid fixture must also carry the marker line ``# why a human writes this:``:
a failure mode nobody would plausibly author is not worth a fixture.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from klattwerk.spec import (
    SpecError,
    SpecErrorCode,
    canonicalize,
    load_voice_spec,
    resolved_document,
    spec_sha256,
    validate_voice_document,
)

FIXTURE_ROOT = Path(__file__).resolve().parents[2] / "fixtures"
VALID_DIR = FIXTURE_ROOT / "voices"
INVALID_DIR = FIXTURE_ROOT / "invalid"

#: Corpus sizes frozen by the Gate 0 charter. A deleted fixture must fail the build.
EXPECTED_VALID_COUNT = 10
EXPECTED_INVALID_COUNT = 20

VALID_FILES = sorted(VALID_DIR.glob("*.yaml"))
INVALID_FILES = sorted(INVALID_DIR.glob("*.yaml"))

_HEADER_KEY = re.compile(r"^# (?P<key>[a-z][a-z0-9-]*): (?P<value>.*)$")
_PLAUSIBILITY_MARKER = "# why a human writes this:"

_REQUIRED_VALID_KEYS = ("fixture", "pattern", "profile", "suite", "safe-domain", "exercises")
_REQUIRED_INVALID_KEYS = ("expected-error", "location", "validation-mode")

_DEFAULT_MODE = "default"
_STRICT_MODE = "strict-knot-window"
_MODES = (_DEFAULT_MODE, _STRICT_MODE)

#: Formant patterns from Appendix A.4 of the source specification.
_A4_PATTERNS = ("V-A", "V-I", "V-U", "V-CLOSE12", "V-CLOSE23", "V-BROAD")

#: Codes deliberately without a corpus fixture, with the reason. Both are shape failures
#: reachable only from documents that are not plausible authoring mistakes: a top-level
#: non-mapping or a bare parse failure (MALFORMED_DOCUMENT), and a field of the wrong
#: JSON type such as a string where a number belongs (WRONG_TYPE). Both are covered by
#: crafted documents in tests/spec/test_schema.py. Adding a new SpecErrorCode without a
#: fixture fails ``test_every_error_code_has_a_fixture`` until it is listed here or
#: exercised by a fixture.
_UNCOVERED_CODES: dict[SpecErrorCode, str] = {
    SpecErrorCode.MALFORMED_DOCUMENT: "not a YAML document at all; no voice file to write",
    SpecErrorCode.WRONG_TYPE: "wrong JSON type for a field; a shape error, not a voice",
}


def _ids(paths: list[Path]) -> list[str]:
    return [path.name for path in paths]


def _header(path: Path) -> dict[str, str]:
    """Parse the leading comment block of a fixture into its declared fields."""
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        match = _HEADER_KEY.match(line)
        if match is not None:
            fields[match.group("key")] = match.group("value").strip()
    return fields


def _header_text(path: Path) -> str:
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line)
    return "\n".join(lines)


def _document(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _mode(path: Path) -> str:
    return _header(path).get("validation-mode", _DEFAULT_MODE)


STRICT_FILES = [path for path in INVALID_FILES if _mode(path) == _STRICT_MODE]
DEFAULT_MODE_FILES = [path for path in INVALID_FILES if _mode(path) == _DEFAULT_MODE]


# ---------------------------------------------------------------------------
# corpus shape
# ---------------------------------------------------------------------------


def test_valid_corpus_count() -> None:
    assert len(VALID_FILES) == EXPECTED_VALID_COUNT, (
        f"{VALID_DIR} holds {len(VALID_FILES)} specifications, expected"
        f" {EXPECTED_VALID_COUNT}: {_ids(VALID_FILES)}"
    )


def test_invalid_corpus_count() -> None:
    assert len(INVALID_FILES) == EXPECTED_INVALID_COUNT, (
        f"{INVALID_DIR} holds {len(INVALID_FILES)} specifications, expected"
        f" {EXPECTED_INVALID_COUNT}: {_ids(INVALID_FILES)}"
    )


def test_corpus_spans_the_appendix_a4_patterns() -> None:
    """Every A.4 formant pattern is represented, so later gates can name fixtures by it."""
    declared = {_header(path)["pattern"].split()[0] for path in VALID_FILES}
    missing = [pattern for pattern in _A4_PATTERNS if pattern not in declared]
    assert not missing, f"Appendix A.4 patterns with no valid fixture: {missing}"


def test_both_supported_sample_rates_appear() -> None:
    rates = {
        int(_document(path)["render"].get("sample_rate_hz", 48000)) for path in VALID_FILES
    }
    assert rates == {44100, 48000}, f"valid corpus covers sample rates {sorted(rates)}"


def test_every_error_code_has_a_fixture() -> None:
    """Each ``SpecErrorCode`` is either exercised by a fixture or listed as uncovered."""
    covered = {_header(path)["expected-error"] for path in INVALID_FILES}
    excused = {str(code) for code in _UNCOVERED_CODES}
    assert not (covered & excused), "a code cannot be both covered and excused"
    assert covered | excused == {str(code) for code in SpecErrorCode}, (
        "every SpecErrorCode needs an invalid fixture or an entry in _UNCOVERED_CODES;"
        f" unaccounted: {sorted({str(c) for c in SpecErrorCode} - covered - excused)}"
    )


# ---------------------------------------------------------------------------
# valid corpus
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", VALID_FILES, ids=_ids(VALID_FILES))
def test_valid_fixture_header_is_complete(path: Path) -> None:
    header = _header(path)
    missing = [key for key in _REQUIRED_VALID_KEYS if key not in header]
    assert not missing, f"{path.name} header is missing {missing}"
    assert header["fixture"] == path.stem, (
        f"{path.name} declares fixture id {header['fixture']!r}, which does not match its"
        " filename; the id is what later gates cite"
    )
    assert header["pattern"].split()[0] in _A4_PATTERNS, (
        f"{path.name} declares pattern {header['pattern']!r}, which does not start with an"
        f" Appendix A.4 pattern id {_A4_PATTERNS}"
    )
    stance = header["safe-domain"].split()[0]
    assert stance in ("inside", "OUTSIDE"), (
        f"{path.name} must state whether it sits inside or OUTSIDE the section 11.2"
        f" safe-domain floor; it says {header['safe-domain']!r}"
    )


@pytest.mark.parametrize("path", VALID_FILES, ids=_ids(VALID_FILES))
def test_valid_fixture_loads_and_canonicalizes(path: Path) -> None:
    document = _document(path)
    validate_voice_document(document)

    spec = load_voice_spec(path)
    assert spec.schema_version == "klattwerk.voice/v1"
    assert spec.model_version == "cascade-klatt-v1"
    assert len(spec.tract.oral_formants) == 5

    canonical = canonicalize(document)
    assert canonicalize(spec) == canonical, (
        f"{path.name} does not round-trip: the loaded VoiceSpec canonicalizes differently"
        " from the source document"
    )
    assert canonicalize(resolved_document(document)) == canonical, (
        f"{path.name} breaks canonicalization idempotence"
    )
    digest = spec_sha256(document)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert spec_sha256(spec) == digest


@pytest.mark.parametrize("path", VALID_FILES, ids=_ids(VALID_FILES))
def test_valid_fixture_profile_matches_document(path: Path) -> None:
    """A declared profile and an ``analysis_request`` profile must not disagree."""
    request = _document(path).get("analysis_request")
    if request is None or "profile" not in request:
        pytest.skip("fixture carries no analysis_request profile")
    assert request["profile"] == _header(path)["profile"], (
        f"{path.name} header declares profile {_header(path)['profile']!r} but the"
        f" document requests {request['profile']!r}"
    )


# ---------------------------------------------------------------------------
# invalid corpus
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", INVALID_FILES, ids=_ids(INVALID_FILES))
def test_invalid_fixture_header_is_complete(path: Path) -> None:
    header = _header(path)
    missing = [key for key in _REQUIRED_INVALID_KEYS if key not in header]
    assert not missing, f"{path.name} header is missing {missing}"
    assert header["expected-error"] in {str(code) for code in SpecErrorCode}, (
        f"{path.name} declares {header['expected-error']!r}, which is not a SpecErrorCode"
    )
    assert header["validation-mode"] in _MODES
    assert header["location"].startswith("/"), (
        f"{path.name} must declare the JSON pointer the error carries; got"
        f" {header['location']!r}"
    )
    assert _PLAUSIBILITY_MARKER in _header_text(path), (
        f"{path.name} must explain why a human would plausibly write this mistake"
        f" (marker line {_PLAUSIBILITY_MARKER!r})"
    )


@pytest.mark.parametrize("path", INVALID_FILES, ids=_ids(INVALID_FILES))
def test_invalid_fixture_filename_names_its_code(path: Path) -> None:
    prefix, separator, slug = path.stem.partition("__")
    assert separator, f"{path.name} must be named <error_code>__<slug>.yaml"
    assert slug, f"{path.name} needs a slug after the error code"
    assert prefix == _header(path)["expected-error"], (
        f"{path.name} is filed under {prefix!r} but declares"
        f" {_header(path)['expected-error']!r}"
    )


@pytest.mark.parametrize("path", INVALID_FILES, ids=_ids(INVALID_FILES))
def test_invalid_fixture_rejected_with_declared_code(path: Path) -> None:
    header = _header(path)
    expected = SpecErrorCode(header["expected-error"])
    strict = header["validation-mode"] == _STRICT_MODE

    with pytest.raises(SpecError) as excinfo:
        validate_voice_document(_document(path), reject_knots_outside_render=strict)
    error = excinfo.value

    assert error.code == expected, (
        f"{path.name} was rejected as {error.code} at {error.pointer}, but declares"
        f" {expected}"
    )
    assert error.pointer == header["location"], (
        f"{path.name} declares location {header['location']!r} but the error points at"
        f" {error.pointer!r}"
    )
    # The rejection envelope must always serialize, including when the offending value is
    # itself nonfinite.
    envelope = json.loads(json.dumps(error.to_dict()))
    assert envelope["code"] == str(expected)
    assert envelope["message"]


@pytest.mark.parametrize("path", DEFAULT_MODE_FILES, ids=_ids(DEFAULT_MODE_FILES))
def test_invalid_fixture_rejected_through_the_loader(path: Path) -> None:
    """The public door refuses it too, with the same code — not only the validator."""
    expected = SpecErrorCode(_header(path)["expected-error"])
    with pytest.raises(SpecError) as excinfo:
        load_voice_spec(path)
    assert excinfo.value.code == expected


@pytest.mark.parametrize("path", STRICT_FILES, ids=_ids(STRICT_FILES))
def test_strict_mode_fixture_is_accepted_by_default(path: Path) -> None:
    """A strict-knot-window fixture must be legal ``klattwerk.voice/v1``.

    Otherwise it is testing the ordinary validator under a misleading label rather than
    the opt-in ``reject_knots_outside_render`` lint (model-v1 §4.1 rule 7 makes knots
    outside the render window legal).
    """
    validate_voice_document(_document(path))
    load_voice_spec(path)
