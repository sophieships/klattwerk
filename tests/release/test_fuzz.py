from __future__ import annotations

import json
import random

from klattwerk.spec import load_voice_spec
from klattwerk.validate.fuzz import random_valid_document, run_fuzz


def test_valid_generator_is_deterministic() -> None:
    left = random_valid_document(random.Random(42))
    right = random_valid_document(random.Random(42))
    assert left == right
    assert left["render"]["headroom_policy"] == "allow"
    assert load_voice_spec(json.dumps(left)).model_version == "cascade-klatt-v1"


def test_reduced_fuzz_corpus_accepts_valid_and_rejects_invalid() -> None:
    summary = run_fuzz(valid_count=200, invalid_count=200, render_count=50)
    assert summary.passed, summary.failures
    assert summary.valid_accepted == 200
    assert summary.valid_rendered == 50
    assert summary.invalid_rejected == 200
