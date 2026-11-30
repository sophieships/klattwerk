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

### 2.1 Core release graph — `klattwerk` (renderer and spec CLI)

| Package | Resolved | Licence | Role |
|---|---|---|---|
| `numpy` | 2.5.1 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Array kernel for the whole DSP path |
| `scipy` | 1.18.0 | BSD-3-Clause | Filter design (Kaiser decimator, ADR-003), signal utilities |
| `soundfile` | 0.14.0 | BSD-3-Clause | WAV I/O — **bundles libsndfile; see §3** |
| `typer` | 0.27.0 | MIT | CLI framework for `klattwerk`, `klattwerk-render`, `klattwerk-validate` |
| `rich` | 15.0.0 | MIT | Terminal output |
| `jsonschema` | 4.26.0 | MIT | `klattwerk.voice/v1` and report-schema validation |
| `pyyaml` | 6.0.3 | MIT | YAML authoring input; JSON remains the canonical form |

### 2.2 Optional release graphs

| Extra | Package | Resolved | Licence | Role |
|---|---|---|---|---|
| `lab` | `fastapi` | 0.141.1 | MIT | Browser control room only |
| `lab` | `uvicorn` | 0.52.1 | BSD-3-Clause | Control-room ASGI server |
| `validate` | `klattwerk-analysis` | workspace | MIT | Target-blind analyzer and conformance tools |

The core renderer imports none of these packages. The `all` extra is the union of `lab`
and `validate`.

### 2.3 Release graph — `klattwerk-analysis` (target-blind analyzer)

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

### 2.4 Development graph

| Package | Resolved | Licence | Role |
|---|---|---|---|
| `pytest` | 9.1.1 | MIT | Test runner |
| `pytest-xdist` | 3.8.0 | MIT | Parallel execution (`-n auto`) |
| `ruff` | 0.16.1 | MIT | Lint and import ordering |
| `mypy` | 2.4.1 | MIT | Static type checking |
| `scipy-stubs` | 1.18.1.1 (1.17.1.5 on Python 3.11) | BSD-3-Clause | SciPy type stubs for mypy |
| `types-pyyaml` | 6.0.12.20261122 | Apache-2.0 | PyYAML type stubs for mypy |
| `types-jsonschema` | 4.26.0.20261006 | Apache-2.0 | jsonschema type stubs for mypy |
| `httpx` | 0.28.1 | BSD-3-Clause | Control-room tests |
| `hatchling` | build-time | MIT | Build backend for both distributions |
| `uv` | external tool | MIT OR Apache-2.0 | Environment and lock management; not a package dependency |

### 2.5 Notable transitive dependencies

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
| `mypy-extensions`, `librt`, `ast-serialize` | MIT | `mypy` (development graph only) |
| `pathspec` | **MPL-2.0** | `mypy` (development graph only) |
| `optype`, `numpy-typing-compat` | BSD-3-Clause | `scipy-stubs` (development graph only) |
| `typing-extensions` | PSF-2.0 | several |

`certifi` and `pathspec` are MPL-2.0 — file-level weak copyleft, unmodified, and
development-graph only. No action required, recorded so the next audit does not have to
rediscover it.

---

## 3. Bundled native code: libsndfile inside `soundfile`

**Decision: accepted under D-054.**

`soundfile` is BSD-3-Clause Python code, but its binary wheels bundle **libsndfile**, which
is **LGPL-2.1-or-later**. The shipped library and its licence text are present in the
installed environment:

```text
.venv/lib/python3.14/site-packages/_soundfile_data/libsndfile_arm64.dylib
.venv/lib/python3.14/site-packages/_soundfile_data/COPYING   # GNU LGPL v2.1
```

Distribution consequences:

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

The owner selected option (a): keep the dynamically linked libsndfile dependency. MIT is
compatible with this arrangement because the project and libsndfile remain separately
licensed. Any distribution that bundles a `soundfile` wheel, environment, container, or
frozen binary must retain libsndfile's LGPL-2.1-or-later notice and the user's ability to
replace/relink the library. PyPI wheels for klattwerk itself do not embed libsndfile; the
obligation is carried by the separately installed `soundfile` distribution. This decision
is D-054 and closes RB-001.

---

## 4. Project licence — MIT

The owner selected the MIT License on 2026-08-21 (D-054). It applies to both the
`klattwerk` and `klattwerk-analysis` distributions; each built artifact carries the licence
text and declares the MIT classifier.

The release graph in §2 is compatible with MIT:

- permissive runtime and development dependencies impose notice/attribution obligations
  but no incompatible relicensing requirement;
- development-only MPL-2.0 `certifi` is unmodified and outside shipped runtime artifacts;
- dynamically linked LGPL-2.1-or-later libsndfile remains separately licensed under the
  recorded §3 distribution policy.

O-001 and RB-001 are closed. Other release blockers remain independent of the licence.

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
