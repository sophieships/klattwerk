# Agent guide — klattwerk

Claude Code reads this file via the `@AGENTS.md` import in `CLAUDE.md` — edit only this file.

Use `uv`, not bare `python`/`pytest`; canonical verification is `uv run pytest -q -n auto` and `uv run ruff check src tests`; use plain `uv run pytest -q` when a parallel run obscures a failure.

Architecture, parameter conventions, and DSP module contracts live in `docs/SPEC.md` — read it before touching synthesis code.

`analyze.py` is the independent referee for analysis-by-synthesis tests: it must never import from `source`, `filters`, or `synth`, so a shared bug cannot validate itself.

Commit style: small and scoped — `feat(...)`, `fix(...)`, `test(...)`, `docs(...)`.

Run the control room with `make serve` (http://127.0.0.1:8641); render the listening suite with `make demo` (writes gitignored `demos/`).
