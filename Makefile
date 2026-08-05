.PHONY: sync test test-serial lint serve demo conformance calibrate

sync:
	uv sync

test:
	uv run pytest -q -n auto

test-serial:
	uv run pytest -q

lint:
	uv run ruff check src tests

serve:
	uv run klattwerk serve

demo:
	uv run klattwerk demo -o demos

conformance:
	uv run klattwerk-validate case fixtures/voices/v-a-minimal-constant-48k.yaml -o out/conformance

calibrate:
	uv run klattwerk-validate sweep experiments/sweeps/mvp-voice-calibration-v1.json -o out/calibration/mvp-voice-v1
