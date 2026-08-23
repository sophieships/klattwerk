"""klattwerk-analysis: target-blind acoustic analyzer.

The analyzer receives only audio, a sample rate, and generic search ranges;
no API accepts expected parameter values. This package must never import from
the ``klattwerk`` distribution. The boundary is enforced by
``tests/test_independence.py``.
"""

from .analyze import (
    ANALYSIS_VERSION,
    ANALYZER_NAME,
    AnalysisProfile,
    AnalysisResult,
    analyze,
    analyze_wav,
)
from .audio import IntegrityReport, LoadedAudio, integrity_report, load_wav
from .cycles import CycleTrack, find_cycles
from .f0 import summarize_f0, track_f0
from .formants import FormantsResult, estimate_formants
from .hnr import HNR_CEILING_DB, hnr_track, summarize_hnr
from .perturbation import local_jitter_pct, local_shimmer_pct
from .result import FrameTrack, ScalarEstimate, Status, inconclusive
from .tilt import residual_tilt_db_at_3khz

__version__ = "0.2.0"

__all__ = [
    "ANALYSIS_VERSION",
    "ANALYZER_NAME",
    "HNR_CEILING_DB",
    "AnalysisProfile",
    "AnalysisResult",
    "CycleTrack",
    "FormantsResult",
    "FrameTrack",
    "IntegrityReport",
    "LoadedAudio",
    "ScalarEstimate",
    "Status",
    "__version__",
    "analyze",
    "analyze_wav",
    "estimate_formants",
    "find_cycles",
    "hnr_track",
    "inconclusive",
    "integrity_report",
    "load_wav",
    "local_jitter_pct",
    "local_shimmer_pct",
    "residual_tilt_db_at_3khz",
    "summarize_f0",
    "summarize_hnr",
    "track_f0",
]
