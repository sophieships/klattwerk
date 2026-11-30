"""Versioned validation profiles and their target-blind analysis settings."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Any, cast

from klattwerk_analysis import AnalysisProfile

__all__ = ["MetricRule", "ValidationProfile", "load_profile", "profile_sha256"]


@dataclass(frozen=True, slots=True)
class MetricRule:
    """One comparison rule from a frozen validation profile."""

    metric: str
    tolerance: dict[str, float | str]
    identifiability: str
    settings_id: str


@dataclass(frozen=True, slots=True)
class ValidationProfile:
    """A generic analyzer configuration plus metric comparison rules."""

    profile_id: str
    profile_version: str
    corpus_id: str
    analysis: dict[str, Any]
    metrics: tuple[MetricRule, ...]

    def analysis_profile(self) -> AnalysisProfile:
        """Build the target-blind analyzer profile; no target values enter."""
        return AnalysisProfile(
            f0_min_hz=float(self.analysis["f0_min_hz"]),
            f0_max_hz=float(self.analysis["f0_max_hz"]),
            n_formants=int(self.analysis["n_formants"]),
            formant_ceiling_hz=float(self.analysis["formant_ceiling_hz"]),
            profile_name=self.profile_id,
        )

    def canonical_document(self) -> dict[str, Any]:
        """Return the canonical, hashable profile document."""
        return {
            "profile_id": self.profile_id,
            "profile_version": self.profile_version,
            "corpus_id": self.corpus_id,
            "analysis": dict(self.analysis),
            "metrics": [
                {
                    "metric": rule.metric,
                    "tolerance": dict(rule.tolerance),
                    "identifiability": rule.identifiability,
                    "settings_id": rule.settings_id,
                }
                for rule in self.metrics
            ],
        }


def _profile_catalog() -> dict[str, Any]:
    path = files("klattwerk.validate").joinpath("profiles-v1.json")
    return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))


def load_profile(profile_id: str) -> ValidationProfile:
    """Load a checked-in validation profile by its immutable identifier."""
    catalog = _profile_catalog()
    try:
        raw = catalog["profiles"][profile_id]
    except KeyError as exc:
        known = ", ".join(sorted(catalog["profiles"]))
        raise ValueError(
            f"unknown validation profile {profile_id!r}; choose one of {known}"
        ) from exc
    rules = tuple(
        MetricRule(
            metric=item["metric"],
            tolerance=dict(item["tolerance"]),
            identifiability=item["identifiability"],
            settings_id=item["settings_id"],
        )
        for item in raw["metrics"]
    )
    return ValidationProfile(
        profile_id=profile_id,
        profile_version=catalog["profile_version"],
        corpus_id=raw["corpus_id"],
        analysis=dict(raw["analysis"]),
        metrics=rules,
    )


def profile_sha256(profile: ValidationProfile) -> str:
    """Hash canonical profile bytes, including settings and tolerances."""
    payload = json.dumps(
        profile.canonical_document(), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
