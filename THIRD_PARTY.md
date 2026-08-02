# THIRD-PARTY DEPENDENCIES AND LICENCE POLICY

Two things live in this file: the policy that governs what may enter the dependency graph,
and the inventory of what is currently in it.

Related: `PROVENANCE.md` covers where *algorithms* came from. This file covers where
*code we did not write but do ship or run* came from. Prior Klatt implementations are
neither — they are not dependencies and their source is not read (`CONTRIBUTING.md` §2).

---

## 1. Policy

**P1 — Licence compatibility is a merge gate.** No dependency whose terms are incompatible
with the project licence may enter the release dependency graph. This applies to
transitive dependencies and to native libraries bundled inside wheels, which are the ones
people miss.

**P2 — The release graph and the development graph are separate obligations.** A tool that
only ever runs on a maintainer's machine (linter, test runner, docs generator) does not
ship and is judged on a looser standard than a library that ends up in a user's
environment. Which graph a dependency belongs to is decided when it is added, recorded
here, and enforced by keeping it in `[dependency-groups] dev` rather than
`[project] dependencies`.

**P3 — Copyleft in the release graph requires an explicit, recorded decision.** Not a
prohibition — an escalation. Weak-copyleft native libraries reach Python projects through
binary wheels routinely and mostly harmlessly, but "we linked LGPL code into a release
artifact" is a decision the repository owner makes knowingly, not a fact discovered later.
See §3.

**P4 — A dependency that can silently change numerical output is treated as part of the
model, not as infrastructure.** Anything whose version bump could move a rendered sample
or an estimated metric must be pinned in the lockfile, named in the render manifest, and
covered by the determinism suite. This is why the PRNG is project-owned (ADR-002, D-005):
a stdlib or third-party RNG would make reproducibility a function of the lockfile.

**P5 — No vendored source without provenance.** Copying code into this repository, in any
quantity, requires the origin, version, licence, and modifications recorded here before
the commit lands. There is currently no vendored third-party source.

**P6 — Adding a dependency requires answering, in the pull request:** what it does that we
cannot reasonably do ourselves; its licence and its transitive licences; whether it lands
in the release graph or the development graph; whether it can affect numerical output
(P4); and what happens if it is abandoned. A dependency added without these answers is
reverted, not debated.

---

## 2. Current inventory

Versions are those resolved in `uv.lock` on 2026-08-02. Licence identifiers are read from
installed package metadata; where metadata gives only a classifier, that is shown.

### 2.1 Release graph — `klattwerk` (renderer, lab, spec/validate CLIs)

| Package | Resolved | Licence | Role |
|---|---|---|---|
| `numpy` | 2.5.1 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Array kernel for the whole DSP path |
| `scipy` | 1.18.0 | BSD-3-Clause | Filter design (Kaiser decimator, ADR-003), signal utilities |
| `soundfile` | 0.14.0 | BSD-3-Clause | WAV I/O — **bundles libsndfile; see §3** |
| `typer` | 0.27.0 | MIT | CLI framework for `klattwerk`, `klattwerk-render`, `klattwerk-validate` |
| `rich` | 15.0.0 | MIT | Terminal output |
| `jsonschema` | 4.26.0 | MIT | `klattwerk.voice/v1` and report-schema validation |
| `pyyaml` | 6.0.3 | MIT | YAML authoring input; JSON remains the canonical form |
| `fastapi` | 0.141.1 | MIT | Control room only (prototype lab) — not in the conformance path |
| `uvicorn` | 0.52.1 | BSD-3-Clause | Control room only — not in the conformance path |

`fastapi` and `uvicorn` serve the audible lab (`make serve`). Nothing in the conformance
renderer, analyzer, or validation stack imports them. They are candidates for demotion to
an optional extra so that a conformance-only install does not carry a web server; that is
a `pyproject.toml` change and therefore a coordinator decision, not one this document can
make.

### 2.2 Release graph — `klattwerk-analysis` (target-blind analyzer)

| Package | Resolved | Licence | Role |
|---|---|---|---|
| `numpy` | 2.5.1 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Estimator arrays |
| `scipy` | 1.18.0 | BSD-3-Clause | Resampling, windows, LPC support |
| `soundfile` | 0.14.0 | BSD-3-Clause | WAV read — **see §3** |
| `typer` | 0.27.0 | MIT | `klattwerk-analyze` CLI |

This set is deliberately narrow and must stay that way. The analyzer's independence claim
(D-025) is weakened by every dependency it shares with the renderer, because a defect in a
shared library is a correlated defect by definition. `numpy` and `scipy` are shared and
that is accepted: reimplementing an FFT would trade a small correlated-defect risk for a
large correctness risk. Adding a *speech-analysis* library would not be accepted —
estimators are implemented from published algorithms (`PROVENANCE.md` §9), which is the
entire point of the package.

**The analyzer must never depend on `klattwerk`.** This is enforced by an import-boundary
test, not by this paragraph.

### 2.3 Development graph

| Package | Resolved | Licence | Role |
|---|---|---|---|
| `pytest` | 9.1.1 | MIT | Test runner |
| `pytest-xdist` | 3.8.0 | MIT | Parallel execution (`-n auto`) |
| `ruff` | 0.16.1 | MIT | Lint and import ordering |
| `httpx` | 0.28.1 | BSD-3-Clause | Control-room tests |
| `hatchling` | build-time | MIT | Build backend for both distributions |
| `uv` | external tool | MIT OR Apache-2.0 | Environment and lock management; not a package dependency |

### 2.4 Notable transitive dependencies

All permissive. Listed because P1 applies transitively and "we only added `typer`" is not
a defence.

| Package | Licence | Pulled in by |
|---|---|---|
| `click` | BSD-3-Clause | `typer` |
| `shellingham` | ISC | `typer` |
| `pygments` | BSD-2-Clause | `rich` |
| `markdown-it-py`, `mdurl` | MIT | `rich` |
| `attrs`, `jsonschema-specifications`, `referencing`, `rpds-py` | MIT | `jsonschema` |
| `pydantic`, `pydantic-core`, `annotated-types` | MIT | `fastapi` |
| `starlette`, `anyio`, `sniffio`, `idna`, `h11` | MIT / BSD-3-Clause | `fastapi`, `uvicorn` |
| `httpcore`, `certifi` | BSD-3-Clause / **MPL-2.0** | `httpx` (development graph only) |
| `cffi`, `pycparser` | MIT-0 / BSD-3-Clause | `soundfile` |
| `packaging`, `pluggy`, `iniconfig`, `execnet` | Apache-2.0 OR BSD-2-Clause / MIT | `pytest`, `pytest-xdist` |
| `typing-extensions` | PSF-2.0 | several |

`certifi` is MPL-2.0 — file-level weak copyleft, unmodified, and development-graph only.
No action required, recorded so the next audit does not have to rediscover it.

---

## 3. Bundled native code: libsndfile inside `soundfile`

**This is the one item in the inventory that needs a decision rather than a note.**

`soundfile` is BSD-3-Clause Python code, but its binary wheels bundle **libsndfile**, which
is **LGPL-2.1-or-later**. The shipped library and its licence text are present in the
installed environment:

```text
.venv/lib/python3.14/site-packages/_soundfile_data/libsndfile_arm64.dylib
.venv/lib/python3.14/site-packages/_soundfile_data/COPYING   # GNU LGPL v2.1
```

Consequences to weigh, not to assume away:

- LGPL obligations attach to distribution of the library, and `soundfile` loads it
  dynamically via `cffi` — the arrangement copyleft-wise that is normally unproblematic
  for a separately-licensed application. It is still an obligation, and it still means the
  project distributes LGPL code if it ever ships a bundled environment, container image,
  or frozen binary.
- The obligation is invisible in `pyproject.toml`, which lists only `soundfile`
  (BSD-3-Clause). Anyone auditing declared metadata alone will miss it. That is precisely
  why P1 names bundled native libraries.
- The dependency is shallow and replaceable. WAV is the only format the project needs, the
  reference artifact is a 32-bit float WAV (spec §4.14), and the standard library's `wave`
  module plus `numpy` covers read and write for the formats in scope. Removing `soundfile`
  is a real option, not a hypothetical one.

**Action required (blocked on O-001):** once the project licence is chosen, the repository
owner records one of — (a) accept dynamic linking and add the LGPL notice to distributed
artifacts; (b) replace `soundfile` with a stdlib-based WAV reader/writer; (c) keep
`soundfile` for the lab and make the conformance path stdlib-only. Record the outcome in
`DECISIONS.md`.

---

## 4. Project licence — OPEN

**The project licence has not been selected. This document deliberately does not choose
one.**

It is tracked as open Gate 0 item **O-001** in `DECISIONS.md`, owned by the repository
owner. Until it is settled:

- §1 P1 cannot actually be evaluated. "Incompatible with the project licence" has no
  referent yet, so every dependency in §2 is provisionally accepted on the weaker basis
  that it is OSI-approved and permissive (with the two exceptions called out in §3 and
  §2.4).
- The §3 libsndfile decision cannot be made — its answer differs under a permissive
  licence, a weak-copyleft licence, and a strong-copyleft licence.
- `LICENSE` cannot be written, and the Gate 0 check-in artifact list (spec §9, Gate 0)
  cannot be completed.
- The release-artifact set has no licence and notice files, so no public release is
  possible regardless of technical readiness.

Nothing else in Gate 0 is blocked on this, so work proceeds — but Gate 0 does not close
with O-001 open.

---

## 5. Audit procedure

Run before each gate review and before any release-candidate tag.

```bash
# resolved versions and declared licences for the whole graph
uv run python -c "
import importlib.metadata as md
for d in sorted(md.distributions(), key=lambda d: d.metadata['Name'].lower()):
    m = d.metadata
    lic = m.get('License-Expression') or m.get('License') or ''
    if not lic or len(lic) > 60:
        lic = '; '.join(c for c in (m.get_all('Classifier') or []) if c.startswith('License')) or lic[:60]
    print(f\"{m['Name']}\t{d.version}\t{lic}\")
"

# native libraries bundled inside wheels — the ones declared metadata will not show you
find .venv -name '*.so' -o -name '*.dylib' -o -name '*.dll' | grep -v '^\.venv/lib/python[0-9.]*/lib-dynload'
find .venv -iname 'COPYING*' -o -iname 'LICENSE*' -o -iname 'LICENCE*'
```

Update §2 when a resolved version changes in a way that changes a licence, and whenever a
package is added or removed. A licence change on an existing dependency is a P1 finding
under the severity scale in spec §8.6, not a routine update.
