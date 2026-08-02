"""Project-owned deterministic PRNG: xoshiro256** with SHA-256 named-stream derivation.

Implements model-v1 §10.1–§10.3 as fixed by ADR-002. The sequences produced here are part
of the frozen ``cascade-klatt-v1`` reproducibility contract — they must be reproducible
forever — so the generator is implemented from the published algorithm in pure Python
integer arithmetic masked to 64 bits, with no dependency on any library RNG whose sequence
could move with an upgrade.

Frozen conventions
------------------
Every choice below is normative. Changing any of them changes rendered waveforms and is a
model-version event, never a patch.

* **Generator** — xoshiro256** (Blackman & Vigna, published algorithm), state four
  unsigned 64-bit words ``s[0..3]``, transcribed in
  :meth:`Xoshiro256StarStar.next_u64` [model-v1 §10.1].
* **Stream derivation** — ``SHA-256(UTF8(domain) || 0x00 || U64_LE(user_seed) || 0x00 ||
  UTF8(stream_name))`` with domain
  :data:`klattwerk.model.constants.RNG_DOMAIN_SEPARATOR` [model-v1 §10.2]. Domain
  separation makes stream independence structural: each stream's state is a pure function
  of ``(user_seed, stream_name)``, so no stream can be perturbed by call order or by how
  many values another stream consumed.
* **State load order** — the 32 digest bytes are consumed in digest order as four 64-bit
  words, **each little-endian**: ``s[0] = LE64(digest[0:8])``, ``s[1] = LE64(digest[8:16])``,
  ``s[2] = LE64(digest[16:24])``, ``s[3] = LE64(digest[24:32])`` [model-v1 §10.2]. This
  word order and endianness are part of the model version.
* **All-zero remap** — an all-zero state (probability 2⁻²⁵⁶, but the contract must be
  total) is deterministically remapped by setting the least-significant bit of ``s[0]``.
  No other remapping exists. The remap applies wherever a state enters the generator —
  digest load and :class:`Xoshiro256StarStar` construction — so the generator can never
  occupy xoshiro's degenerate all-zero fixed point.
* **Uniform mapping** — the top 53 bits of each output map to ``[-1, 1)`` by the exact
  integer-to-float formula documented in :meth:`Xoshiro256StarStar.uniform_pm1`; the
  unit-variance scale is
  :data:`klattwerk.model.constants.UNIT_VARIANCE_UNIFORM_SCALE` [model-v1 §10.3].

``fixtures/golden/rng-vectors-v1.json`` pins the derived states, raw outputs, and mapped
samples for every reserved stream name; ``tests/model/test_rng.py`` compares them exactly.
A change to that file is a model-version event.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from klattwerk.model import constants
from klattwerk.model.errors import ModelError, ModelErrorCode

__all__ = ["Xoshiro256StarStar", "derive_stream_state", "open_stream"]

#: All 64-bit arithmetic is modulo 2**64 (model-v1 §10.1).
_MASK64: int = (1 << 64) - 1

#: The derivation encodes the user seed as ``U64_LE``: 8 bytes, little-endian (§10.2).
_SEED_BYTE_COUNT: int = 8

#: Bytes per state word in the digest split of §10.2.
_WORD_BYTE_COUNT: int = 8

#: xoshiro256** holds four 64-bit words — exactly one SHA-256 digest.
_STATE_WORD_COUNT: int = 4

#: ``2.0**-52``, exact in binary64. The §10.3 mapping ``u = k·2⁻⁵³``, ``z = 2u − 1``
#: is computed as the algebraically identical single step ``z = k·2⁻⁵² − 1``; both
#: forms are exact (see :meth:`Xoshiro256StarStar.uniform_pm1`), so folding them
#: changes no bit of any sample.
_TWO_POW_NEG_52: float = 2.0**-52


def _state_words_from_digest(digest: bytes) -> tuple[int, int, int, int]:
    """Split a 32-byte digest into the four state words, applying the all-zero remap.

    This is the frozen state-load convention of model-v1 §10.2: the digest bytes are
    consumed in digest order, eight at a time, each word read little-endian. If — and
    only if — all four words are zero, the least-significant bit of ``s[0]`` is set.

    Parameters
    ----------
    digest
        Exactly 32 bytes, normally a SHA-256 digest.

    Returns
    -------
    tuple[int, int, int, int]
        State words ``(s0, s1, s2, s3)``, never all zero.
    """
    s0 = int.from_bytes(digest[0:8], "little")
    s1 = int.from_bytes(digest[8:16], "little")
    s2 = int.from_bytes(digest[16:24], "little")
    s3 = int.from_bytes(digest[24:32], "little")
    if s0 == 0 and s1 == 0 and s2 == 0 and s3 == 0:
        s0 = 1  # deterministic all-zero remap: set the LSB of s[0] (model-v1 §10.2)
    return (s0, s1, s2, s3)


def derive_stream_state(user_seed: int, stream_name: str) -> tuple[int, int, int, int]:
    """Derive the frozen initial state of a reserved named PRNG stream.

    Byte-for-byte construction (model-v1 §10.2, ADR-002)::

        state_bytes = SHA-256(
            UTF8("klattwerk-rng-stream-v1")   # 23 bytes, RNG_DOMAIN_SEPARATOR
         || 0x00                              # 1 byte
         || U64_LE(user_seed)                 # 8 bytes, little-endian
         || 0x00                              # 1 byte
         || UTF8(stream_name)                 # variable
        )

    The digest is split into ``s[0..3]`` by :func:`_state_words_from_digest` (digest
    order, little-endian words — a frozen convention), with the all-zero state remapped
    by setting the least-significant bit of ``s[0]``.

    Parameters
    ----------
    user_seed
        Root seed, an unsigned 64-bit integer in ``[0, 2**64)``.
    stream_name
        One of the reserved names in
        :data:`klattwerk.model.constants.RNG_STREAM_NAMES`. Names are case-sensitive.

    Returns
    -------
    tuple[int, int, int, int]
        Initial state words ``(s0, s1, s2, s3)``.

    Raises
    ------
    ModelError
        With :data:`ModelErrorCode.UNKNOWN_RNG_STREAM` if ``stream_name`` is not
        reserved. Adding a stochastic component requires a new reserved name in a new
        model version — never reuse of an existing stream.
    OverflowError
        If ``user_seed`` is outside ``[0, 2**64)``. (Schema validation rejects such a
        document before it reaches the engine; this path guards direct API misuse.)
    """
    if stream_name not in constants.RNG_STREAM_NAMES:
        raise ModelError(
            ModelErrorCode.UNKNOWN_RNG_STREAM,
            f"unknown RNG stream name {stream_name!r}; reserved names are "
            f"{', '.join(constants.RNG_STREAM_NAMES)}",
            context={
                "stream_name": stream_name,
                "reserved_names": list(constants.RNG_STREAM_NAMES),
            },
        )
    message = (
        constants.RNG_DOMAIN_SEPARATOR.encode("utf-8")
        + b"\x00"
        + user_seed.to_bytes(_SEED_BYTE_COUNT, "little")
        + b"\x00"
        + stream_name.encode("utf-8")
    )
    return _state_words_from_digest(hashlib.sha256(message).digest())


class Xoshiro256StarStar:
    """xoshiro256** — the frozen generator of ``cascade-klatt-v1`` (model-v1 §10.1).

    Pure Python integer arithmetic masked to 64 bits; no library RNG anywhere, so the
    sequence cannot move with a dependency upgrade.

    Parameters
    ----------
    state
        Exactly four unsigned 64-bit words ``(s0, s1, s2, s3)``, normally produced by
        :func:`derive_stream_state`. An all-zero state is deterministically remapped by
        setting the least-significant bit of ``s[0]`` (model-v1 §10.2); every other
        state is used exactly as given.

    Raises
    ------
    TypeError
        If ``state`` does not contain exactly four words.
    OverflowError
        If any word is outside ``[0, 2**64)``.
    """

    __slots__ = ("_s",)

    def __init__(self, state: Sequence[int]) -> None:
        words = [int(word) for word in state]
        if len(words) != _STATE_WORD_COUNT:
            raise TypeError(
                f"state must contain exactly {_STATE_WORD_COUNT} words, got {len(words)}"
            )
        for word in words:
            if word < 0 or word > _MASK64:
                raise OverflowError(f"state word {word!r} is outside [0, 2**64)")
        if words[0] == 0 and words[1] == 0 and words[2] == 0 and words[3] == 0:
            words[0] = 1  # deterministic all-zero remap (model-v1 §10.2)
        self._s: tuple[int, int, int, int] = (words[0], words[1], words[2], words[3])

    @property
    def state(self) -> tuple[int, int, int, int]:
        """Current state words ``(s0, s1, s2, s3)``.

        Feeding this tuple back to :class:`Xoshiro256StarStar` resumes the sequence at
        exactly this point; the round trip is bit-exact.
        """
        return self._s

    def next_u64(self) -> int:
        """Advance one step and return the next 64-bit output.

        Transcription of the published algorithm (model-v1 §10.1), with
        ``rotl(x, k) = ((x << k) | (x >> (64 − k))) mod 2⁶⁴``::

            result = rotl(s[1] * 5, 7) * 9
            t      = (s[1] << 17) mod 2⁶⁴
            s[2] ^= s[0];  s[3] ^= s[1];  s[1] ^= s[2];  s[0] ^= s[3]
            s[2] ^= t
            s[3]  = rotl(s[3], 45)

        Returns
        -------
        int
            The next output word, in ``[0, 2**64)``.
        """
        s0, s1, s2, s3 = self._s
        r = (s1 * 5) & _MASK64
        result = ((((r << 7) | (r >> 57)) & _MASK64) * 9) & _MASK64  # rotl(·, 7): 57 = 64 − 7
        t = (s1 << 17) & _MASK64
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = ((s3 << 45) | (s3 >> 19)) & _MASK64  # rotl(·, 45): 19 = 64 − 45
        self._s = (s0, s1, s2, s3)
        return result

    def uniform_pm1(self, n: int) -> np.ndarray:
        """Draw ``n`` uniform samples on ``[-1, 1)`` by the exact §10.3 mapping.

        For each 64-bit output ``w``::

            k = w >> 11                       # top 53 bits, an integer in [0, 2**53)
            u = k * 2**-53                    # uniform on [0, 1),  exact in binary64
            z = 2*u - 1  =  k * 2**-52 - 1    # uniform on [-1, 1), exact in binary64

        **Which bits, and why.** The top 53 bits are kept because 53 is the binary64
        significand precision — ``u`` enumerates the multiples of ``2**-53`` in
        ``[0, 1)`` with no rounding — and because the *top* (never the bottom) bits are
        the generator authors' published convention for float extraction: they carry the
        scrambler's strongest statistical guarantees, so the mapping stays valid even
        for xoshiro variants with weak low bits. "Top" is frozen so two implementations
        cannot resolve the choice differently.

        **Exactness, checkable by hand.** ``k * 2**-53`` scales an integer below
        ``2**53`` by a power of two, which is exact; ``2u - 1 = (k - 2**52) * 2**-52``
        has integer magnitude at most ``2**52``, which is exact. No rounding occurs
        anywhere in the mapping. Hand check: ``w = 2**63 → k = 2**52 → z = 0.0``;
        ``w = 0 → z = -1.0``; ``w = 2**64 - 1 → k = 2**53 - 1 → z = 1 - 2**-52``.

        Consuming ``n`` samples advances the state exactly as ``n`` calls of
        :meth:`next_u64` would.

        Parameters
        ----------
        n
            Number of samples. A nonpositive ``n`` yields an empty array and leaves the
            state untouched.

        Returns
        -------
        numpy.ndarray
            ``float64`` array of length ``max(n, 0)`` with every value in ``[-1, 1)``.
        """
        # The Python loop below is the transcription of next_u64 with locals hoisted for
        # speed; generation is inherently sequential (ADR-002), so only the final
        # integer-to-float mapping is vectorized. The vectorized epilogue is bit-identical
        # to the scalar formula by construction: k < 2**53 converts to float64 exactly,
        # the multiply by 2**-52 is a power-of-two scaling (exact), and the subtraction
        # of 1 is exact for every k (see the docstring). No step rounds.
        out = [0] * max(n, 0)
        s0, s1, s2, s3 = self._s
        mask = _MASK64
        for i in range(len(out)):
            r = (s1 * 5) & mask
            r = ((((r << 7) | (r >> 57)) & mask) * 9) & mask
            t = (s1 << 17) & mask
            s2 ^= s0
            s3 ^= s1
            s1 ^= s2
            s0 ^= s3
            s2 ^= t
            s3 = ((s3 << 45) | (s3 >> 19)) & mask
            out[i] = r >> 11
        self._s = (s0, s1, s2, s3)
        k = np.asarray(out, dtype=np.int64)  # every k = w >> 11 is below 2**53: int64-safe
        return k.astype(np.float64) * _TWO_POW_NEG_52 - 1.0

    def unit_variance_noise(self, n: int) -> np.ndarray:
        """Draw ``n`` unit-theoretical-variance noise samples (model-v1 §10.3).

        Each sample is ``z * sqrt(3)`` with ``z`` from :meth:`uniform_pm1`; a uniform
        variable on ``[-1, 1)`` has variance ``1/3``, so the scale
        (:data:`~klattwerk.model.constants.UNIT_VARIANCE_UNIFORM_SCALE`) gives variance
        exactly 1 *in expectation*. The ``sqrt(3)`` multiply is the mapping's only
        rounding step. The realized sample variance of a finite draw fluctuates around 1
        and MUST NOT be corrected — no mean removal, no RMS normalization, no rescaling.

        Parameters
        ----------
        n
            Number of samples. A nonpositive ``n`` yields an empty array and leaves the
            state untouched.

        Returns
        -------
        numpy.ndarray
            ``float64`` array of length ``max(n, 0)`` with every value in
            ``[-sqrt(3), sqrt(3))``.
        """
        return self.uniform_pm1(n) * constants.UNIT_VARIANCE_UNIFORM_SCALE


def open_stream(user_seed: int, stream_name: str) -> Xoshiro256StarStar:
    """Open a reserved named stream positioned at its first output.

    Equivalent to ``Xoshiro256StarStar(derive_stream_state(user_seed, stream_name))``.

    Parameters
    ----------
    user_seed
        Root seed, an unsigned 64-bit integer in ``[0, 2**64)``.
    stream_name
        One of the reserved names in
        :data:`klattwerk.model.constants.RNG_STREAM_NAMES`.

    Returns
    -------
    Xoshiro256StarStar
        A fresh generator whose next output is the stream's first value.

    Raises
    ------
    ModelError
        With :data:`ModelErrorCode.UNKNOWN_RNG_STREAM` if ``stream_name`` is not
        reserved.
    """
    return Xoshiro256StarStar(derive_stream_state(user_seed, stream_name))
