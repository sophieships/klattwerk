"""Tests for the project-owned deterministic PRNG (model-v1 §10.1–§10.3, ADR-002).

The golden vectors in ``fixtures/golden/rng-vectors-v1.json`` are a frozen artifact:
they pin the derived stream states, the raw generator outputs, and the mapped
unit-variance samples bit-for-bit. `mvp-analytic-v1` requires exact match.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from klattwerk.model import constants
from klattwerk.model.errors import ModelError, ModelErrorCode
from klattwerk.model.rng import (
    Xoshiro256StarStar,
    _state_words_from_digest,
    derive_stream_state,
    open_stream,
)

_VECTORS_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "golden" / "rng-vectors-v1.json"
)
_VECTOR_SEEDS = (0, 1, 7819304821, 2**64 - 1)

with _VECTORS_PATH.open(encoding="utf-8") as fh:
    _VECTOR_DOCUMENT = json.load(fh)
_VECTORS = _VECTOR_DOCUMENT["vectors"]


# --- golden vectors ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "vector",
    _VECTORS,
    ids=[f"{v['stream_name']}-seed{v['user_seed']}" for v in _VECTORS],
)
def test_golden_vectors_reproduce_exactly(vector: dict) -> None:
    """Derived state, raw u64 outputs, and mapped samples match the frozen artifact."""
    seed = int(vector["user_seed"])
    stream_name = vector["stream_name"]
    expected_state = tuple(int(word) for word in vector["state_words"])
    expected_raw = [int(word) for word in vector["raw_u64"]]
    expected_samples = [float(text) for text in vector["unit_variance_samples"]]

    assert derive_stream_state(seed, stream_name) == expected_state

    raw_stream = open_stream(seed, stream_name)
    assert [raw_stream.next_u64() for _ in range(len(expected_raw))] == expected_raw

    sample_stream = open_stream(seed, stream_name)
    samples = sample_stream.unit_variance_noise(len(expected_samples))
    # Bit-exact: the mapping is exact and the sqrt(3) multiply is a single rounding,
    # identical on any IEEE-754 binary64 platform.
    assert samples.dtype == np.float64
    assert samples.tolist() == expected_samples

    # Internal consistency of the artifact itself: each pinned sample must equal the
    # documented mapping of the corresponding pinned raw output.
    for raw_word, sample in zip(expected_raw[:8], expected_samples, strict=True):
        z = (raw_word >> 11) * 2.0**-52 - 1.0  # exact (model-v1 §10.3)
        assert z * constants.UNIT_VARIANCE_UNIFORM_SCALE == sample


def test_golden_vector_grid_is_complete() -> None:
    """One vector per (reserved stream, pinned seed) pair; nothing missing or extra."""
    observed = {(v["stream_name"], int(v["user_seed"])) for v in _VECTORS}
    expected = set(itertools.product(constants.RNG_STREAM_NAMES, _VECTOR_SEEDS))
    assert observed == expected
    assert len(_VECTORS) == len(expected)


# --- generator core ----------------------------------------------------------------------


def test_hand_verified_generator_anchor() -> None:
    """First outputs from state (1, 2, 3, 4), derived by hand from model-v1 §10.1.

    These values were computed on paper from the published update rule, so they anchor
    the transcription independently of the (self-generated) golden vectors:

    - call 1: result = rotl(2·5, 7)·9 = 1280·9 = 11520;
      state → (7, 0, 262146, 6·2⁴⁵)
    - call 2: s1 = 0, result = 0;
      state → (211106232532999, 262149, 262149, 402653184)
    - call 3: result = rotl(262149·5, 7)·9 = 167775360·9 = 1509978240
    - call 4: s1 = 211106232532999, result = rotl(s1·5, 7)·9 = 1215971899390074240
    """
    generator = Xoshiro256StarStar((1, 2, 3, 4))
    outputs = [generator.next_u64() for _ in range(4)]
    assert outputs == [11520, 0, 1509978240, 1215971899390074240]


def test_output_and_state_stay_in_64_bits() -> None:
    """Every output and every state word remains a valid unsigned 64-bit integer."""
    generator = open_stream(2**64 - 1, "shimmer")
    for _ in range(1000):
        word = generator.next_u64()
        assert 0 <= word < 2**64
    assert all(0 <= word < 2**64 for word in generator.state)


# --- stream derivation --------------------------------------------------------------------


def test_derivation_matches_independent_sha256_construction() -> None:
    """The byte layout of §10.2, rebuilt with struct instead of int.to_bytes/from_bytes."""
    for seed, stream_name in ((0, "aspiration"), (7819304821, "jitter"), (1, "probe")):
        message = (
            b"klattwerk-rng-stream-v1"
            + b"\x00"
            + struct.pack("<Q", seed)
            + b"\x00"
            + stream_name.encode("utf-8")
        )
        expected = struct.unpack("<4Q", hashlib.sha256(message).digest())
        assert derive_stream_state(seed, stream_name) == expected


def test_derived_state_depends_on_seed_and_stream() -> None:
    """Every (seed, stream) pair yields a distinct state: both inputs matter."""
    seeds = (0, 1, 2, 3, 7819304821, 2**64 - 1)
    states = {
        derive_stream_state(seed, name)
        for seed in seeds
        for name in constants.RNG_STREAM_NAMES
    }
    assert len(states) == len(seeds) * len(constants.RNG_STREAM_NAMES)


def test_streams_from_one_seed_are_not_shifted_copies() -> None:
    """Cross-correlation over long runs: no stream is a lagged copy of another.

    For every ordered pair of reserved streams, slide the first 4096 samples of one
    stream across 8192 samples of the other (4097 lags per direction). A shifted-copy
    relationship at any covered lag would give a normalized coefficient near 1.0; for
    independent uniform sequences the expected maximum over all pairs and lags is about
    sqrt(2·ln(4097·12)/4096) ≈ 0.07. The 0.2 bound sits far from both, and the fixed
    seed makes the test deterministic.
    """
    n_long, n_window = 8192, 4096
    runs = {
        name: open_stream(7819304821, name).uniform_pm1(n_long)
        for name in constants.RNG_STREAM_NAMES
    }
    for name_a, name_b in itertools.permutations(constants.RNG_STREAM_NAMES, 2):
        x = runs[name_a] - runs[name_a].mean()
        w = runs[name_b][:n_window] - runs[name_b][:n_window].mean()
        correlation = signal.correlate(x, w, mode="valid", method="fft")
        coefficients = correlation / (n_window * x.std() * w.std())
        assert np.max(np.abs(coefficients)) < 0.2, (name_a, name_b)


def test_unknown_stream_name_is_rejected() -> None:
    """An unreserved stream name raises ModelError with UNKNOWN_RNG_STREAM."""
    for bad_name in ("vibrato", "", "Aspiration", "aspiration ", "probe2"):
        with pytest.raises(ModelError) as excinfo:
            derive_stream_state(0, bad_name)
        assert excinfo.value.code is ModelErrorCode.UNKNOWN_RNG_STREAM
        assert excinfo.value.context["stream_name"] == bad_name
        with pytest.raises(ModelError) as excinfo:
            open_stream(0, bad_name)
        assert excinfo.value.code is ModelErrorCode.UNKNOWN_RNG_STREAM


def test_all_reserved_stream_names_open() -> None:
    """All four reserved names (three render streams plus probe) derive and open."""
    for name in constants.RNG_STREAM_NAMES:
        generator = open_stream(0, name)
        assert isinstance(generator, Xoshiro256StarStar)
        assert len(generator.state) == 4


def test_out_of_range_seed_is_rejected() -> None:
    """A seed outside [0, 2**64) cannot be encoded as U64_LE."""
    with pytest.raises(OverflowError):
        derive_stream_state(-1, "aspiration")
    with pytest.raises(OverflowError):
        derive_stream_state(2**64, "aspiration")


# --- all-zero remap -------------------------------------------------------------------


def test_all_zero_digest_remap_is_deterministic() -> None:
    """A zero digest loads as (1, 0, 0, 0); a nonzero digest is untouched."""
    assert _state_words_from_digest(bytes(32)) == (1, 0, 0, 0)
    digest = bytes(range(32))
    assert _state_words_from_digest(digest) == struct.unpack("<4Q", digest)


def test_all_zero_state_constructor_remap() -> None:
    """The remap is reachable through the public constructor and is deterministic."""
    remapped = Xoshiro256StarStar((0, 0, 0, 0))
    assert remapped.state == (1, 0, 0, 0)
    explicit = Xoshiro256StarStar((1, 0, 0, 0))
    outputs = [remapped.next_u64() for _ in range(32)]
    assert outputs == [explicit.next_u64() for _ in range(32)]
    # The remapped generator escapes the degenerate all-zero orbit.
    assert any(outputs)


def test_constructor_validates_shape_and_range() -> None:
    """Malformed states fail loudly rather than truncating silently."""
    with pytest.raises(TypeError):
        Xoshiro256StarStar((1, 2, 3))
    with pytest.raises(TypeError):
        Xoshiro256StarStar((1, 2, 3, 4, 5))
    with pytest.raises(OverflowError):
        Xoshiro256StarStar((1, 2, 3, 2**64))
    with pytest.raises(OverflowError):
        Xoshiro256StarStar((-1, 2, 3, 4))


# --- state round trip ------------------------------------------------------------------


def test_state_round_trips_through_property() -> None:
    """Resuming from a captured state reproduces the sequence bit-for-bit."""
    original = open_stream(1, "aspiration")
    for _ in range(7):
        original.next_u64()
    snapshot = original.state
    resumed = Xoshiro256StarStar(snapshot)
    assert resumed.state == snapshot
    assert [original.next_u64() for _ in range(100)] == [
        resumed.next_u64() for _ in range(100)
    ]
    assert np.array_equal(original.uniform_pm1(50), resumed.uniform_pm1(50))
    assert original.state == resumed.state


# --- uniform mapping ------------------------------------------------------------------


def test_uniform_pm1_matches_spec_formula_and_range() -> None:
    """Batch output equals the literal §10.3 two-step formula applied to next_u64."""
    batch = open_stream(7819304821, "probe").uniform_pm1(256)
    scalar_stream = open_stream(7819304821, "probe")
    for value in batch:
        word = scalar_stream.next_u64()
        u = (word >> 11) * 2.0**-53  # exact
        z = 2.0 * u - 1.0  # exact
        assert value == z
    assert batch.dtype == np.float64
    assert np.all(batch >= -1.0)
    assert np.all(batch < 1.0)


def test_unit_variance_noise_is_exactly_scaled_uniform() -> None:
    """unit_variance_noise is uniform_pm1 times UNIT_VARIANCE_UNIFORM_SCALE, bit-exact."""
    uniform = open_stream(0, "jitter").uniform_pm1(4096)
    noise = open_stream(0, "jitter").unit_variance_noise(4096)
    assert noise.dtype == np.float64
    assert np.array_equal(noise, uniform * constants.UNIT_VARIANCE_UNIFORM_SCALE)
    assert np.all(noise >= -constants.UNIT_VARIANCE_UNIFORM_SCALE)
    assert np.all(noise < constants.UNIT_VARIANCE_UNIFORM_SCALE)


def test_zero_length_draws_leave_state_untouched() -> None:
    """A zero-length draw returns an empty array and consumes nothing."""
    generator = open_stream(0, "shimmer")
    before = generator.state
    assert generator.uniform_pm1(0).shape == (0,)
    assert generator.unit_variance_noise(0).shape == (0,)
    assert generator.state == before


def test_empirical_mean_and_variance_of_long_run() -> None:
    """A one-million-sample run has mean ≈ 0 and variance ≈ 1 within 5σ bounds.

    For n = 10⁶ i.i.d. samples of a uniform on [-√3, √3) (variance 1, fourth moment
    9/5): SE(mean) = 1/√n = 1.0e-3 and SE(sample variance) ≈ √((9/5 − 1)/n) ≈ 8.94e-4.
    The bounds below are 5 standard errors; the fixed seed makes the check
    deterministic, so it either passes forever or flags a real mapping defect.
    """
    n = 1_000_000
    noise = open_stream(0, "aspiration").unit_variance_noise(n)
    assert abs(float(noise.mean())) <= 5.0e-3
    assert abs(float(noise.var()) - 1.0) <= 4.5e-3
