# Agent guide — klattwerk

Claude Code reads this file via the `@AGENTS.md` import in `CLAUDE.md` — edit only this file.

Use `uv`, not bare `python`/`pytest`; canonical verification is `uv run pytest -q -n auto` and `uv run ruff check src tests python/klattwerk-analysis/src python/klattwerk-analysis/tests` (CI lints the workspace member too, so the shorter `make lint` can pass locally and fail in CI); use plain `uv run pytest -q` when a parallel run obscures a failure.

Two engines live here. The MVP engine (`source.py`, `filters.py`, `synth.py`, `analyze.py`) is specified by `docs/SPEC.md`. The conformance engine under `src/klattwerk/model/` is specified by `specs/model-v1.md` (`cascade-klatt-v1`, frozen) together with the ADRs in `specs/adr/`; any change to audible or DSP semantics there requires a new `model_version`, and where the spec and an ADR disagree that is a defect to report, not a choice to make. Read whichever document covers the code you are about to change.

`analyze.py` is the independent referee for analysis-by-synthesis tests: it must never import from `source`, `filters`, or `synth`, so a shared bug cannot validate itself.

Commit style: small and scoped — `feat(...)`, `fix(...)`, `test(...)`, `docs(...)`.

Run the control room with `make serve` (http://127.0.0.1:8641); render the listening suite with `make demo` (writes gitignored `demos/`).
