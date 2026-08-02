"""Canonicalization and hashing tests.

The canonical form is a versioned contract: manifests bind to specifications through
``spec_sha256``, so these tests pin the properties the contract promises — idempotence,
key-order and whitespace independence, semantic (not textual) identity, and hash
sensitivity to values only.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import yaml

from klattwerk.spec import (
    canonicalize,
    load_voice_spec,
    resolved_document,
    spec_sha256,
    validate_voice_document,
)

# The section 5.1 authoring example (also exercised in test_schema.py; duplicated here
# because the test tree is not a package).
EXAMPLE_YAML = """
schema_version: "klattwerk.voice/v1"
model_version: "cascade-klatt-v1"

render:
  sample_rate_hz: 48000
  duration_s: 1.000
  source_oversample_factor: 8
  seed: 7819304821
  output_gain_db: -12.0
  headroom_policy: error

source:
  f0_hz:
    interpolation: linear
    points:
      - [0.000, 120.0]
      - [1.000, 120.0]

  open_quotient:
    interpolation: linear
    points:
      - [0.000, 0.60]

  tilt_db_at_3khz: 12.0
  voicing_gain_db: -6.0
  aspiration_gain_db: -36.0

  jitter:
    metric: local
    target_pct: 0.40
    distribution: uniform
    max_period_deviation_pct: 3.0

  shimmer:
    metric: local
    target_pct: 2.00
    distribution: log_uniform
    max_amplitude_deviation_pct: 12.0

  flutter:
    model: klatt_1990_three_sine
    amount_pct: 5.0

tract:
  topology: cascade
  oral_formants:
    - frequency_hz: 700.0
      bandwidth_hz: 80.0
    - frequency_hz: 1220.0
      bandwidth_hz: 90.0
    - frequency_hz: 2600.0
      bandwidth_hz: 120.0
    - frequency_hz: 3500.0
      bandwidth_hz: 180.0
    - frequency_hz: 4500.0
      bandwidth_hz: 250.0

analysis_request:
  profile: "mvp-voice-safe-v1"
  expected_voice_range: "general_50_500_hz"
"""


def example_doc() -> dict[str, Any]:
    return yaml.safe_load(EXAMPLE_YAML)


def _reordered(node: Any) -> Any:
    """Deep-copy with every mapping's key insertion order reversed."""
    if isinstance(node, dict):
        return {key: _reordered(node[key]) for key in reversed(list(node))}
    if isinstance(node, list):
        return [_reordered(item) for item in node]
    return node


def test_canonicalization_is_idempotent() -> None:
    first = canonicalize(example_doc())
    second = canonicalize(json.loads(first))
    assert first == second


def test_resolved_document_resolves_to_itself() -> None:
    resolved = resolved_document(example_doc())
    assert resolved_document(resolved) == resolved


def test_canonical_form_is_key_order_independent() -> None:
    doc = example_doc()
    assert canonicalize(_reordered(doc)) == canonicalize(doc)
    assert spec_sha256(_reordered(doc)) == spec_sha256(doc)


def test_canonical_form_is_whitespace_and_format_independent() -> None:
    # The same document as authored YAML and as compact JSON must hash identically.
    from_yaml = yaml.safe_load(EXAMPLE_YAML)
    compact_json = json.dumps(from_yaml, separators=(",", ":"))
    pretty_json = json.dumps(from_yaml, indent=7)
    assert canonicalize(json.loads(compact_json)) == canonicalize(from_yaml)
    assert canonicalize(json.loads(pretty_json)) == canonicalize(from_yaml)


def test_scalar_and_single_knot_trajectory_hash_identically() -> None:
    # model-v1 §4.1 rule 2: a bare scalar and one knot at t = 0 are semantically
    # identical, so they must be textually identical after canonicalization.
    doc_scalar = example_doc()
    doc_explicit = example_doc()
    doc_explicit["source"]["tilt_db_at_3khz"] = {
        "interpolation": "linear",
        "points": [[0.0, 12.0]],
    }
    assert canonicalize(doc_scalar) == canonicalize(doc_explicit)


def test_integer_and_float_spellings_hash_identically() -> None:
    doc_int = example_doc()
    doc_float = example_doc()
    doc_int["source"]["voicing_gain_db"] = -6
    doc_float["source"]["voicing_gain_db"] = -6.0
    assert spec_sha256(doc_int) == spec_sha256(doc_float)


def test_default_omission_and_explicit_default_hash_identically() -> None:
    doc_explicit = example_doc()
    doc_omitted = example_doc()
    del doc_omitted["render"]["sample_rate_hz"]  # default 48000, spelled out above
    del doc_omitted["render"]["source_oversample_factor"]  # default 8
    del doc_omitted["render"]["headroom_policy"]  # default "error"
    assert spec_sha256(doc_omitted) == spec_sha256(doc_explicit)


def test_value_change_changes_the_hash() -> None:
    doc = example_doc()
    baseline = spec_sha256(doc)

    changed = copy.deepcopy(doc)
    changed["source"]["f0_hz"]["points"][0][1] = 121.0
    assert spec_sha256(changed) != baseline

    changed = copy.deepcopy(doc)
    changed["render"]["seed"] = 7819304822
    assert spec_sha256(changed) != baseline

    changed = copy.deepcopy(doc)
    changed["tract"]["oral_formants"][1]["bandwidth_hz"] = 91.0
    assert spec_sha256(changed) != baseline


def test_canonical_text_has_sorted_keys_and_no_insignificant_whitespace() -> None:
    text = canonicalize(example_doc())
    assert ": " not in text
    assert ", " not in text
    assert "\n" not in text

    seen_orders: list[list[str]] = []

    def record(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        seen_orders.append([key for key, _ in pairs])
        return dict(pairs)

    json.loads(text, object_pairs_hook=record)
    for keys in seen_orders:
        assert keys == sorted(keys)


def test_canonical_output_is_a_valid_voice_document() -> None:
    validate_voice_document(json.loads(canonicalize(example_doc())))


def test_canonical_numbers_use_shortest_roundtrip_repr() -> None:
    text = canonicalize(example_doc())
    # Floats keep a decimal point, integer-typed fields do not.
    assert '"duration_s":1.0' in text
    assert '"seed":7819304821' in text
    assert '"sample_rate_hz":48000' in text
    # Round-trip: parsing the canonical text recovers the exact binary64 values.
    parsed = json.loads(text)
    assert parsed["source"]["f0_hz"]["points"][0][1] == 120.0
    assert parsed["render"]["duration_s"] == 1.0


def test_spec_sha256_is_the_hash_of_the_canonical_utf8_bytes() -> None:
    doc = example_doc()
    expected = hashlib.sha256(canonicalize(doc).encode("utf-8")).hexdigest()
    assert spec_sha256(doc) == expected
    assert len(expected) == 64


def test_voice_spec_and_raw_document_canonicalize_identically() -> None:
    spec = load_voice_spec(EXAMPLE_YAML)
    assert canonicalize(spec) == canonicalize(example_doc())
    assert spec_sha256(spec) == spec_sha256(example_doc())


def test_loading_yaml_text_and_json_text_yields_the_same_spec() -> None:
    doc = example_doc()
    from_yaml = load_voice_spec(EXAMPLE_YAML)
    from_json = load_voice_spec(json.dumps(doc))
    assert from_yaml == from_json


def test_loading_from_files_matches_loading_from_text(tmp_path: Any) -> None:
    yaml_path = tmp_path / "voice.yaml"
    yaml_path.write_text(EXAMPLE_YAML, encoding="utf-8")
    json_path = tmp_path / "voice.json"
    json_path.write_text(json.dumps(example_doc()), encoding="utf-8")

    from_text = load_voice_spec(EXAMPLE_YAML)
    assert load_voice_spec(yaml_path) == from_text  # Path object
    assert load_voice_spec(str(yaml_path)) == from_text  # path as string
    assert load_voice_spec(json_path) == from_text


def test_canonicalize_does_not_mutate_its_input() -> None:
    doc = example_doc()
    snapshot = copy.deepcopy(doc)
    canonicalize(doc)
    resolved_document(doc)
    assert doc == snapshot
