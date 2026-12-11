"""Shared result vocabulary for every estimator in the analyzer.

The signals this package measures are only partially identifiable from audio
alone: silence carries no F0, stationary noise carries no formant structure,
and short or ambiguous segments may support only a weak estimate. The result
types here therefore make "inconclusive" a first-class outcome. An estimator
that cannot identify a quantity returns ``status="inconclusive"`` with low
confidence instead of a confident wrong number; exceptions are reserved for
malformed inputs, never for ordinary hard signals.

Two shapes cover the analyzer's outputs:

- :class:`ScalarEstimate` — a single measured quantity with a confidence and
  a machine-readable diagnostic trail.
- :class:`FrameTrack` — a per-frame time series (e.g. an F0 track) where
  individual frames may be undefined (``NaN``) or weakly supported.

Both are immutable and serialize to plain JSON-ready documents so results can
be archived and compared without importing this package.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

__all__ = ["FrameTrack", "ScalarEstimate", "Status", "inconclusive"]

Status = Literal["ok", "inconclusive", "failed"]

#: Runtime counterpart of :data:`Status` for validation.
_VALID_STATUSES: frozenset[str] = frozenset({"ok", "inconclusive", "failed"})

#: Confidence at or above which a frame counts as "confident" in summaries.
#: Matches the default threshold of :meth:`FrameTrack.voiced_fraction` so the
#: two views of a track agree by default.
_CONFIDENT_THRESHOLD: float = 0.5


class _FrozenDetails(Mapping[str, float | int | str]):
    """Read-only, picklable mapping for validated diagnostic entries."""

    __slots__ = ("_data",)

    def __init__(self, entries: Mapping[str, float | int | str]) -> None:
        self._data: dict[str, float | int | str] = dict(entries)

    def __getitem__(self, key: str) -> float | int | str:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._data!r})"

    def copy(self) -> dict[str, float | int | str]:
        return dict(self._data)

    def __copy__(self) -> _FrozenDetails:
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> _FrozenDetails:
        return _FrozenDetails(self._data)

    def __reduce__(self) -> tuple[type[_FrozenDetails], tuple[dict[str, float | int | str]]]:
        return (_FrozenDetails, (dict(self._data),))

    def __or__(self, other: object) -> dict[Any, Any]:
        if isinstance(other, Mapping):
            return {**self._data, **other}
        return NotImplemented

    def __ror__(self, other: object) -> dict[Any, Any]:
        if isinstance(other, Mapping):
            return {**other, **self._data}
        return NotImplemented


@dataclass(frozen=True)
class ScalarEstimate:
    """A single measured quantity with explicit confidence and provenance.

    Parameters
    ----------
    value : float or None
        The measured value, or ``None`` when the quantity could not be
        determined. Required when ``status`` is ``"ok"``; forbidden when
        ``status`` is ``"failed"``; optional for ``"inconclusive"``, where a
        weak candidate value may still be worth recording.
    unit : str
        Unit label for ``value``, e.g. ``"hz"``, ``"percent"``, ``"db"``,
        ``"linear"``. Absolute levels are meaningful in this signal domain
        (no normalization is applied in the producing chain), so the unit is
        part of the contract, not decoration.
    confidence : float
        Estimator self-assessed confidence in ``[0.0, 1.0]``.
    status : Status
        ``"ok"`` for an identifiable quantity, ``"inconclusive"`` when the
        audio does not support a confident answer, ``"failed"`` when the
        estimator could not run meaningfully at all.
    method : str
        Identifier of the estimator that produced this result, e.g.
        ``"yin-v1"``. Lets archived documents be traced to an algorithm
        version.
    details : Mapping of str to float, int, or str
        Numeric diagnostics and notes with string keys and finite floats,
        ints, or strings as values. Stored as a read-only copy.

    Raises
    ------
    ValueError
        If any invariant above is violated.
    """

    value: float | None
    unit: str
    confidence: float
    status: Status
    method: str
    details: Mapping[str, float | int | str]

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(_VALID_STATUSES)}, got {self.status!r}"
            )
        if not isinstance(self.unit, str) or not self.unit:
            raise ValueError(f"unit must be a non-empty string, got {self.unit!r}")
        if not isinstance(self.method, str) or not self.method:
            raise ValueError(f"method must be a non-empty string, got {self.method!r}")

        if isinstance(self.confidence, bool) or not isinstance(self.confidence, int | float):
            raise ValueError(f"confidence must be a number, got {type(self.confidence).__name__}")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence!r}")

        if self.status == "ok" and self.value is None:
            raise ValueError('status "ok" requires a value')
        if self.status == "failed" and self.value is not None:
            raise ValueError('status "failed" must not carry a value')
        if self.value is not None:
            if isinstance(self.value, bool) or not isinstance(self.value, int | float):
                raise ValueError(f"value must be a number or None, got {type(self.value).__name__}")
            if not math.isfinite(self.value):
                raise ValueError(
                    f"value must be finite, got {self.value!r}; use status "
                    '"inconclusive" or "failed" for unmeasurable quantities'
                )

        if not isinstance(self.details, Mapping):
            raise ValueError(f"details must be a mapping, got {type(self.details).__name__}")
        details = dict(self.details)
        for key, entry in details.items():
            if not isinstance(key, str):
                raise ValueError(f"details keys must be strings, got {key!r}")
            if isinstance(entry, bool) or not isinstance(entry, int | float | str):
                raise ValueError(
                    f"details[{key!r}] must be a float, int, or str, got {type(entry).__name__}"
                )
            if isinstance(entry, float) and not math.isfinite(entry):
                raise ValueError(
                    f"details[{key!r}] must be finite to stay JSON-serializable, got {entry!r}"
                )
        object.__setattr__(self, "details", _FrozenDetails(details))

    def __setstate__(self, state: dict[str, Any]) -> None:
        for field_name, field_value in state.items():
            object.__setattr__(self, field_name, field_value)
        self.__post_init__()

    def to_document(self) -> dict[str, Any]:
        """Return a JSON-ready plain dict of this estimate.

        Returns
        -------
        dict
            Plain-Python mapping with keys ``value``, ``unit``,
            ``confidence``, ``status``, ``method``, and ``details``. Safe to
            pass to :func:`json.dumps` unchanged.
        """
        return {
            "value": None if self.value is None else float(self.value),
            "unit": self.unit,
            "confidence": float(self.confidence),
            "status": self.status,
            "method": self.method,
            "details": dict(self.details),
        }


@dataclass(frozen=True, eq=False)
class FrameTrack:
    """A per-frame time series with per-frame confidence.

    Frames where the quantity is undefined (e.g. unvoiced frames in an F0
    track) carry ``NaN`` in ``values``; confidence expresses how strongly the
    audio supports each frame's value. Equality comparison is disabled
    (``eq=False``) because element-wise array comparison has no single
    correct truth value; compare summaries or documents instead.

    Parameters
    ----------
    times_s : numpy.ndarray
        Frame-center times in seconds, 1-D, finite, strictly ascending.
    values : numpy.ndarray
        Per-frame values, same length as ``times_s``. ``NaN`` marks an
        undefined frame; infinities are never valid measurements and are
        rejected.
    confidence : numpy.ndarray
        Per-frame confidence, same length, each entry finite and in
        ``[0, 1]``.

    Raises
    ------
    ValueError
        If lengths differ, arrays are not 1-D, times are non-finite or not
        strictly ascending, values contain infinities, or confidence entries
        fall outside ``[0, 1]``.

    Notes
    -----
    Inputs are copied to ``float64`` and marked read-only, so the frozen
    dataclass is immutable in substance, not just in attribute binding.
    An empty track (zero frames) is legal: a very short or silent input can
    legitimately produce no analysis frames.
    """

    times_s: np.ndarray
    values: np.ndarray
    confidence: np.ndarray

    def __post_init__(self) -> None:
        times = np.array(self.times_s, dtype=np.float64, copy=True)
        values = np.array(self.values, dtype=np.float64, copy=True)
        confidence = np.array(self.confidence, dtype=np.float64, copy=True)

        for name, array in (("times_s", times), ("values", values), ("confidence", confidence)):
            if array.ndim != 1:
                raise ValueError(f"{name} must be 1-D, got {array.ndim}-D")
        if not (times.shape == values.shape == confidence.shape):
            raise ValueError(
                "times_s, values, and confidence must have equal lengths, got "
                f"{times.size}, {values.size}, {confidence.size}"
            )
        if not np.all(np.isfinite(times)):
            raise ValueError("times_s must be finite")
        if times.size > 1 and not np.all(np.diff(times) > 0.0):
            raise ValueError("times_s must be strictly ascending")
        if np.any(np.isinf(values)):
            raise ValueError("values must be finite or NaN; infinities are not valid measurements")
        if not np.all(np.isfinite(confidence)):
            raise ValueError("confidence entries must be finite")
        if confidence.size and (confidence.min() < 0.0 or confidence.max() > 1.0):
            raise ValueError("confidence entries must be in [0, 1]")

        for array in (times, values, confidence):
            array.flags.writeable = False
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "confidence", confidence)

    def voiced_fraction(self, threshold: float = 0.5) -> float:
        """Fraction of frames that carry a supported, defined value.

        Parameters
        ----------
        threshold : float, optional
            Minimum confidence for a frame to count, by default ``0.5``.

        Returns
        -------
        float
            Fraction of frames with ``confidence >= threshold`` and a finite
            value, in ``[0, 1]``. An empty track returns ``0.0``: with no
            frames there is no evidence of voicing.
        """
        if self.times_s.size == 0:
            return 0.0
        supported = (self.confidence >= threshold) & np.isfinite(self.values)
        return float(np.count_nonzero(supported)) / float(self.times_s.size)

    def summarize(self) -> tuple[float, float] | None:
        """Collapse the track to a robust scalar summary.

        Only frames with a finite value and confidence at or above ``0.5``
        (the same default threshold as :meth:`voiced_fraction`) contribute;
        the median is used because frame tracks in this domain have outlier
        failure modes (e.g. octave errors) that a mean would absorb.

        Returns
        -------
        tuple of (float, float) or None
            ``(median value, mean confidence)`` over the confident finite
            frames, or ``None`` when no frame qualifies — the track-level
            analogue of an inconclusive estimate.
        """
        supported = (self.confidence >= _CONFIDENT_THRESHOLD) & np.isfinite(self.values)
        if not np.any(supported):
            return None
        return (
            float(np.median(self.values[supported])),
            float(np.mean(self.confidence[supported])),
        )


def inconclusive(
    unit: str, method: str, reason: str, **details: float | int | str
) -> ScalarEstimate:
    """Build a value-less inconclusive estimate with the reason on record.

    The standard exit for an estimator facing a legal but uninformative
    signal (silence, noise-only input, too-short segment): no value, zero
    confidence, and a machine-readable reason so downstream consumers can
    distinguish "not identifiable" from "not attempted".

    Parameters
    ----------
    unit : str
        Unit the estimate would have carried, e.g. ``"hz"``.
    method : str
        Identifier of the estimator giving up, e.g. ``"yin-v1"``.
    reason : str
        Short human-readable explanation; stored under ``details["reason"]``.
    **details : float, int, or str
        Additional diagnostics merged into the details dict.

    Returns
    -------
    ScalarEstimate
        Estimate with ``value=None``, ``confidence=0.0``, and
        ``status="inconclusive"``.
    """
    return ScalarEstimate(
        value=None,
        unit=unit,
        confidence=0.0,
        status="inconclusive",
        method=method,
        details={"reason": reason, **details},
    )
