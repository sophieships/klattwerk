"""Klatt three-sine deterministic flutter (model-v1 §13).

Flutter is **not** jitter. It is the deterministic, low-rate frequency modulation of
KLSYN88 [KK90]: a fixed sum of three sines at 12.7, 7.1, and 4.7 Hz, scaled by the flutter
amount and the baseline ``F0``. It has no stochastic component and consumes no PRNG
stream, so a flutter-only render is bit-identical across seeds. Conversely, measuring
local jitter on a flutter-only render yields a nonzero raw period variation unless the
deterministic baseline is removed first; that is a property of the metric, not a renderer
defect (model-v1 §13).

The published formula, transcribed exactly (model-v1 §13, tag [T, KK90])::

    delta_f0(t) = (FL / 50) * (F0(t) / 100)
                  * [ sin(2*pi*12.7*t) + sin(2*pi*7.1*t) + sin(2*pi*4.7*t) ]      [Hz]

where ``FL = flutter_amount_pct`` and ``F0(t)`` is the **baseline** trajectory value at
``t`` — never the jittered instantaneous value. The time origin is render start,
``t = 0``. This module computes the factored form preferred by model-v1 §5.1,
``F0(t) * (FL / 5000) * S(t)``, which is algebraically identical (``50 * 100 = 5000``
exactly in binary64) and makes the positivity bound visible: ``|S(t)| <= 3``, so the
implied frequency multiplier ``1 + (FL / 5000) * S(t)`` stays within ``[0.94, 1.06]`` for
``FL <= 100``.
"""

from __future__ import annotations

import math

import numpy as np

from .constants import FLUTTER_AMOUNT_SCALE, FLUTTER_COMPONENT_HZ, FLUTTER_F0_SCALE

__all__ = ["flutter_delta_hz"]


def flutter_delta_hz(times_s: np.ndarray, f0_hz: np.ndarray, amount_pct: float) -> np.ndarray:
    """Deterministic flutter frequency deviation at the given instants.

    Implements model-v1 §13 exactly, in the factored §5.1 form: with
    ``k_f = amount_pct / (FLUTTER_AMOUNT_SCALE * FLUTTER_F0_SCALE)`` (i.e. ``FL / 5000``)
    and the three-sine shape ``S(t)``, the result is ``f0_hz * (k_f * S(t))`` in Hz.
    ``S(t)`` is accumulated left to right in the frozen component order
    ``FLUTTER_COMPONENT_HZ = (12.7, 7.1, 4.7)`` with each angular frequency computed as
    ``2.0 * math.pi * f_i``.

    This function is a pure elementwise formula: it consumes no random stream, holds no
    state, and depends only on its arguments, so a flutter-only render is bit-identical
    across seeds. ``amount_pct = 0`` returns exact zeros.

    Parameters
    ----------
    times_s
        Evaluation instants in seconds from render start (``t = 0``). Any shape.
    f0_hz
        Baseline ``F0`` trajectory values at ``times_s``, in Hz — the interpolated
        baseline, never the jittered instantaneous frequency. Broadcastable against
        ``times_s``.
    amount_pct
        Flutter amount ``FL`` in percent, the historical control form (schema range
        0–100). Not validated here; range enforcement is the schema layer's job.

    Returns
    -------
    numpy.ndarray
        ``delta_f0`` in Hz, float64, with the broadcast shape of the inputs (0-d for
        scalar inputs).
    """
    t = np.asarray(times_s, dtype=np.float64)
    f0 = np.asarray(f0_hz, dtype=np.float64)
    k_f = amount_pct / (FLUTTER_AMOUNT_SCALE * FLUTTER_F0_SCALE)
    f_1, f_2, f_3 = FLUTTER_COMPONENT_HZ
    shape = (
        np.sin((2.0 * math.pi * f_1) * t)
        + np.sin((2.0 * math.pi * f_2) * t)
        + np.sin((2.0 * math.pi * f_3) * t)
    )
    return f0 * (k_f * shape)
