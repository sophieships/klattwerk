.PHONY: sync test test-serial check format package-smoke lite-wheel serve demo conformance calibrate calibrate-release release-report

VALID_CASES ?= 200
INVALID_CASES ?= 200
RENDER_CASES ?= 20
FULL_CALIBRATION ?= 0
DIST_DIR ?= dist

# The Python paths the static checks cover; CI and the pre-commit hook run `make check`.
PY_PATHS := src tests tools python/klattwerk-analysis/src python/klattwerk-analysis/tests

sync:
	uv sync --all-extras
	git config core.hooksPath .githooks

test:
	uv run pytest -q -n auto

test-serial:
	uv run pytest -q

check:
	uv run ruff check $(PY_PATHS)
	uv run ruff format --check $(PY_PATHS)
	uv run mypy

format:
	uv run ruff format $(PY_PATHS)

package-smoke: lite-wheel
	uv build --all-packages --out-dir "$(DIST_DIR)"
	uv run python tools/package_smoke.py "$(DIST_DIR)"

lite-wheel:
	rm -rf "$(DIST_DIR)/lite"
	uv build --wheel python/klattwerk-lite --out-dir "$(DIST_DIR)/lite"

serve:
	uv run klattwerk serve

demo:
	uv run klattwerk demo -o demos

conformance:
	uv run klattwerk-validate case fixtures/voices/v-a-minimal-constant-48k.yaml -o out/conformance

calibrate:
	uv run klattwerk-validate sweep experiments/sweeps/mvp-voice-calibration-v1.json -o out/calibration/mvp-voice-v1

calibrate-release:
	uv run klattwerk-validate sweep experiments/sweeps/mvp-voice-calibration-release-v1.json -o out/calibration/mvp-voice-release-v1

release-report:
	uv run python tools/generate_release_report.py --valid $(VALID_CASES) --invalid $(INVALID_CASES) --render $(RENDER_CASES) $(if $(filter 1,$(FULL_CALIBRATION)),--full-calibration,)
