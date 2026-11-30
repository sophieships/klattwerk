"""Deterministic valid/invalid specification fuzzing for release hardening."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klattwerk.model.render import render_voice
from klattwerk.spec import load_voice_spec
from klattwerk.spec.errors import SpecError

__all__ = ["FuzzSummary", "random_valid_document", "run_fuzz"]


@dataclass(frozen=True, slots=True)
class FuzzSummary:
    """Actual fuzz cardinality and outcomes."""

    seed: int
    valid_generated: int
    valid_accepted: int
    valid_rendered: int
    invalid_generated: int
    invalid_rejected: int
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_document(self) -> dict[str, Any]:
        return {
            "fuzz_version": "klattwerk.release-fuzz/v1",
            "seed": self.seed,
            "valid_generated": self.valid_generated,
            "valid_accepted": self.valid_accepted,
            "valid_rendered": self.valid_rendered,
            "invalid_generated": self.invalid_generated,
            "invalid_rejected": self.invalid_rejected,
            "failures": list(self.failures),
            "passed": self.passed,
        }


def random_valid_document(rng: random.Random) -> dict[str, Any]:
    """Generate one document inside the parser envelope by construction."""
    sample_rate = rng.choice((44100, 48000))
    ceiling = 0.45 * sample_rate
    frequencies = sorted(rng.uniform(100.0, min(6500.0, ceiling - 100.0)) for _ in range(5))
    for index in range(1, len(frequencies)):
        frequencies[index] = max(frequencies[index], frequencies[index - 1] + 1.0)
    formants = [
        {
            "frequency_hz": frequency,
            "bandwidth_hz": rng.uniform(10.0, 500.0),
        }
        for frequency in frequencies
    ]
    return {
        "schema_version": "klattwerk.voice/v1",
        "model_version": "cascade-klatt-v1",
        "render": {
            "sample_rate_hz": sample_rate,
            "duration_s": rng.uniform(0.05, 0.25),
            "source_oversample_factor": 8,
            "seed": rng.randrange(0, 2**64),
            "output_gain_db": -30.0,
            # The accepted schema envelope includes gain/formant combinations that can
            # legitimately exceed full scale. Fuzzing asks whether they render finite and
            # deterministically, not whether a separate release headroom policy refuses
            # them, so retain the samples explicitly instead of misclassifying that
            # expected refusal as a model crash.
            "headroom_policy": "allow",
        },
        "source": {
            "f0_hz": rng.uniform(50.0, 500.0),
            "open_quotient": rng.uniform(0.2, 0.9),
            "tilt_db_at_3khz": rng.uniform(0.0, 40.0),
            "voicing_gain_db": rng.uniform(-30.0, -6.0),
            "aspiration_gain_db": rng.uniform(-90.0, -30.0),
        },
        "tract": {"oral_formants": formants},
    }


def _invalid_variant(document: dict[str, Any], index: int) -> dict[str, Any]:
    broken = copy.deepcopy(document)
    mode = index % 5
    if mode == 0:
        broken["source"]["f0_hz"] = 501.0
    elif mode == 1:
        broken["render"]["sample_rate_hz"] = 22050
    elif mode == 2:
        broken["source"]["open_quotient"] = 1.1
    elif mode == 3:
        broken["tract"]["oral_formants"][0]["bandwidth_hz"] = 0.0
    else:
        broken["unexpected"] = True
    return broken


def run_fuzz(
    *, valid_count: int, invalid_count: int, render_count: int, seed: int = 20260804
) -> FuzzSummary:
    """Generate, validate, and optionally render a deterministic fuzz corpus."""
    if min(valid_count, invalid_count, render_count) < 0 or render_count > valid_count:
        raise ValueError("counts must be nonnegative and render_count <= valid_count")
    rng = random.Random(seed)
    failures: list[str] = []
    accepted = 0
    rendered = 0
    rejected = 0
    valid_documents = [random_valid_document(rng) for _ in range(valid_count)]
    for index, document in enumerate(valid_documents):
        try:
            spec = load_voice_spec(json.dumps(document))
            accepted += 1
            if index < render_count:
                render_voice(spec)
                rendered += 1
        except Exception as error:  # noqa: BLE001 - fuzz evidence records every failure
            failures.append(f"valid[{index}] {type(error).__name__}: {error}")
    for index in range(invalid_count):
        base = (
            valid_documents[index % len(valid_documents)]
            if valid_documents
            else random_valid_document(rng)
        )
        try:
            load_voice_spec(json.dumps(_invalid_variant(base, index)))
        except SpecError:
            rejected += 1
        except Exception as error:  # noqa: BLE001 - a wrong exception type is a fuzz finding
            failures.append(f"invalid[{index}] wrong exception {type(error).__name__}: {error}")
        else:
            failures.append(f"invalid[{index}] was accepted")
    return FuzzSummary(
        seed=seed,
        valid_generated=valid_count,
        valid_accepted=accepted,
        valid_rendered=rendered,
        invalid_generated=invalid_count,
        invalid_rejected=rejected,
        failures=tuple(failures),
    )


def write_fuzz_summary(summary: FuzzSummary, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(summary.to_document(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
