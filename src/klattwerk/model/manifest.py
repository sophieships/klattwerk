"""Render-manifest assembly (model-v1 §16.3, charter §3.6, ``render-manifest-v1``).

Builds the immutable record written beside every rendered WAV: resolved configuration,
renderer and environment identity, PRNG stream states and consumption counts, decimator
identity, level metrics, content hashes, and the perturbation resolution records. The
document is validated against the frozen ``klattwerk.render-manifest/v1`` schema before it
is returned, so an unbuildable-but-truthful manifest is a loud failure here rather than an
invalid artifact on disk.

Everything reported is either taken from the render's own records
(:class:`~klattwerk.model.render.RenderResult` carries the schedule and both §11.10/§12.6
resolution records precisely because they are not recomputable from the waveform) or
measured from the artifacts being bound (`wav_sha256` hashes the exact bytes written).
Nothing is re-derived from the audio, and nothing is adjusted to satisfy the schema — a
mismatch is a defect in one of the two frozen contracts.

Environment identity is detected honestly: the threading policy reports whether the
reference pin of ``specs/reference-platform-v1.md`` §4 is actually in force in this
process, not what it is supposed to be. The renderer commit and dependency-lock hash can
come from a source checkout, explicit arguments, or the installed client's environment.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from klattwerk import __version__
from klattwerk.spec.canonical import spec_sha256
from klattwerk.spec.errors import SpecError, SpecErrorCode
from klattwerk.spec.model import Trajectory, VoiceSpec
from klattwerk.spec.schema import validate_render_manifest

from .constants import TIME_VARYING_BLOCK_LEN
from .render import RenderResult
from .resample import design_decimator
from .rng import derive_stream_state
from .wav import level_metrics

__all__ = ["build_manifest", "detect_environment", "detect_renderer_identity"]

#: Decimator design identifier (linear-phase Kaiser FIR, 105 dB design attenuation).
_DECIMATOR_DESIGN_ID: str = "kaiser-fir-105db-v1"

#: Thread-count pins of specs/reference-platform-v1.md §4; all must be "1" for the
#: reference policy to be truthfully reported as in force.
_THREAD_PIN_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

#: Manifest evaluation-path names for the engine's cascade modes.
_EVALUATION_PATHS: dict[str, str] = {"block": "block", "per_sample": "per_sample_reference"}


def _repo_root() -> Path | None:
    """The source checkout root, or ``None`` when running from an installed wheel."""
    root = Path(__file__).resolve().parents[3]
    return root if (root / "pyproject.toml").exists() else None


def detect_renderer_identity() -> tuple[str, str | None]:
    """Renderer package version and, when detectable, the source git commit.

    Returns
    -------
    tuple[str, str | None]
        ``(version, git_commit)``. The commit is ``None`` outside a git checkout —
        callers must then supply it explicitly.
    """
    root = _repo_root()
    if root is None:
        return __version__, None
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return __version__, None
    return __version__, commit


def detect_environment() -> dict[str, Any]:
    """Interpreter, platform, lock-file, and threading identity (charter §3.6).

    The threading policy is *measured*: ``single-thread-pinned-blas`` only when every
    thread-count pin of the reference platform is actually set to ``1`` in this
    process's environment, else ``unpinned`` — a manifest must report the policy in
    force, not the recommended one.

    Returns
    -------
    dict
        The manifest ``environment`` object, except ``dependency_lock_sha256`` is
        absent when no ``uv.lock`` is present.
    """
    pinned = all(os.environ.get(name) == "1" for name in _THREAD_PIN_VARS)
    env: dict[str, Any] = {
        "interpreter": platform.python_implementation(),
        "interpreter_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "threading_policy": "single-thread-pinned-blas" if pinned else "unpinned",
    }
    root = _repo_root()
    if root is not None and (root / "uv.lock").exists():
        env["dependency_lock_sha256"] = hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()
    return env


def _trajectory_document(trajectory: Trajectory) -> dict[str, Any]:
    """A trajectory in the manifest's resolved form (explicit knots, explicit mode)."""
    return trajectory.to_document()


def _stream_record(seed: int, name: str, values_consumed: int) -> dict[str, Any]:
    """One named-stream record: derived initial state words plus consumption count."""
    state = derive_stream_state(seed, name)
    return {
        "initial_state": [format(word, "016x") for word in state],
        "values_consumed": int(values_consumed),
    }


_COMMIT_RE = re.compile(r"\A[0-9a-f]{7,40}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _validate_provenance_values(commit: str, lock_hash: str) -> None:
    if not _COMMIT_RE.fullmatch(commit):
        raise SpecError(
            SpecErrorCode.VALUE_OUT_OF_RANGE,
            "/renderer/git_commit",
            f"renderer git_commit must be 7-40 lowercase hex characters, got {commit!r}",
            commit,
        )
    if not _SHA256_RE.fullmatch(lock_hash):
        raise SpecError(
            SpecErrorCode.VALUE_OUT_OF_RANGE,
            "/environment/dependency_lock_sha256",
            f"dependency_lock_sha256 must be 64 lowercase hex characters, got {lock_hash!r}",
            lock_hash,
        )


def build_manifest(
    spec: VoiceSpec,
    result: RenderResult,
    wav_bytes: bytes,
    *,
    git_commit: str | None = None,
    dependency_lock_sha256: str | None = None,
) -> dict[str, Any]:
    """Assemble and validate the ``klattwerk.render-manifest/v1`` document.

    Parameters
    ----------
    spec
        The validated input specification the render was produced from.
    result
        The completed render, carrying the source records the manifest reports.
    wav_bytes
        The exact WAV artifact bytes.
    git_commit
        Override for the renderer source commit. Installed clients can also set
        ``KLATTWERK_GIT_COMMIT``.
    dependency_lock_sha256
        Override for the lockfile hash. Installed clients can also set
        ``KLATTWERK_DEPENDENCY_LOCK_SHA256``.

    Returns
    -------
    dict
        The manifest document, already validated against the frozen schema.

    Raises
    ------
    ValueError
        If the renderer commit or lock hash is neither detectable nor supplied — the
        manifest never guesses identity fields.
    klattwerk.spec.errors.SpecError
        If the assembled document does not satisfy ``render-manifest-v1`` (a defect in
        a frozen contract, never something to silently repair).
    """
    version, detected_commit = detect_renderer_identity()
    commit = git_commit if git_commit is not None else detected_commit
    if commit is None:
        commit = os.environ.get("KLATTWERK_GIT_COMMIT")
    if commit is None:
        raise ValueError(
            "renderer git commit is not detectable outside a source checkout;"
            " set KLATTWERK_GIT_COMMIT or pass git_commit explicitly"
        )
    environment = detect_environment()
    lock_hash = dependency_lock_sha256
    if lock_hash is None:
        lock_hash = environment.get("dependency_lock_sha256")
    if lock_hash is None:
        lock_hash = os.environ.get("KLATTWERK_DEPENDENCY_LOCK_SHA256")
    if lock_hash is None:
        raise ValueError(
            "dependency lock hash is not detectable without uv.lock;"
            " set KLATTWERK_DEPENDENCY_LOCK_SHA256 or pass dependency_lock_sha256 explicitly"
        )
    _validate_provenance_values(commit, lock_hash)
    environment["dependency_lock_sha256"] = lock_hash

    fs = int(spec.render.sample_rate_hz)
    duration_s = float(spec.render.duration_s)
    design = design_decimator(result.oversample_factor)
    levels = level_metrics(result.waveform, fs, duration_s)

    jitter = result.source.jitter
    shimmer = result.source.shimmer
    assert jitter is not None and shimmer is not None  # render_source always populates
    jitter_target = float(spec.source.jitter.target_pct)
    shimmer_target = float(spec.source.shimmer.target_pct)
    jitter_consumed = jitter.multipliers.size if jitter_target > 0.0 else 0
    shimmer_consumed = shimmer.gains.size if shimmer_target > 0.0 else 0

    document: dict[str, Any] = {
        "manifest_version": "klattwerk.render-manifest/v1",
        "schema_version": spec.schema_version,
        "model_version": spec.model_version,
        "render": {
            "sample_rate_hz": fs,
            "duration_s": duration_s,
            "source_oversample_factor": result.oversample_factor,
            "seed": int(spec.render.seed),
            "headroom_policy": spec.render.headroom_policy,
            "n_output_samples": int(result.waveform.size),
            "block_length_samples": TIME_VARYING_BLOCK_LEN,
            "evaluation_path": _EVALUATION_PATHS[result.cascade_mode],
        },
        "renderer": {"version": version, "git_commit": commit},
        "environment": environment,
        "prng": {
            "algorithm": "xoshiro256**",
            "domain_string": "klattwerk-rng-stream-v1",
            "streams": {
                "aspiration": _stream_record(
                    spec.render.seed, "aspiration", result.source.aspiration.size
                ),
                "jitter": _stream_record(spec.render.seed, "jitter", jitter_consumed),
                "shimmer": _stream_record(spec.render.seed, "shimmer", shimmer_consumed),
            },
        },
        "decimator": {
            "design": _DECIMATOR_DESIGN_ID,
            "taps": int(design.taps.size),
            "group_delay_os_samples": int(design.group_delay_samples),
            "coefficient_sha256": design.sha256,
        },
        "resolved_trajectories": {
            "f0_hz": _trajectory_document(spec.source.f0_hz),
            "open_quotient": _trajectory_document(spec.source.open_quotient),
            "tilt_db_at_3khz": _trajectory_document(spec.source.tilt_db_at_3khz),
            "voicing_gain_db": _trajectory_document(spec.source.voicing_gain_db),
            "aspiration_gain_db": _trajectory_document(spec.source.aspiration_gain_db),
            "output_gain_db": _trajectory_document(spec.render.output_gain_db),
            "oral_formants": [
                {
                    "frequency_hz": _trajectory_document(formant.frequency_hz),
                    "bandwidth_hz": _trajectory_document(formant.bandwidth_hz),
                }
                for formant in spec.tract.oral_formants
            ],
        },
        "hashes": {
            "input_spec_sha256": spec_sha256(spec),
            "wav_sha256": hashlib.sha256(wav_bytes).hexdigest(),
        },
        "levels": {
            "peak": levels.peak,
            "rms_full": levels.rms_full,
            "rms_steady_state": levels.rms_steady_state,
            "steady_state_region_s": list(levels.steady_state_region_s),
            "dc_offset": levels.dc_offset,
            "clipped_sample_count": levels.clipped_sample_count,
            "nonfinite_sample_count": levels.nonfinite_sample_count,
            "initial_trimmed_delay_os_samples": int(design.group_delay_samples),
            "trailing_guard_os_samples": int(design.group_delay_samples),
        },
        "perturbation": {
            "realization_region_s": list(jitter.region_s),
            "n_target_cycles": int(jitter.n_target_cycles),
            "guard_cycle_count": int(jitter.n_guard_cycles),
            "fixed_point_iterations": int(jitter.fixed_point_iterations),
            "jitter": (
                None
                if jitter_target == 0.0
                else {
                    "target_pct": jitter_target,
                    "centering_constant": jitter.centering_constant,
                    "solved_scale": jitter.solved_scale,
                    "achieved_pct": jitter.achieved_pct,
                }
            ),
            "shimmer": (
                None
                if shimmer_target == 0.0
                else {
                    "target_pct": shimmer_target,
                    "centering_constant": shimmer.centering_constant,
                    "normalization_factor": shimmer.normalization_factor,
                    "solved_scale": shimmer.solved_scale,
                    "achieved_pct": shimmer.achieved_pct,
                    "mean_multiplier_error": float(
                        np.mean(shimmer.gains[: shimmer.n_target_cycles]) - 1.0
                    ),
                }
            ),
        },
    }
    validate_render_manifest(document)
    return document
