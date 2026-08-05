# klattwerk — conformance MVP: PR and commit plan

Execution plan for the conformance-tested parametric voice synthesizer described in
`specs/charter-v1.md` (derived from the `twerk` MVP implementation specification, v0.2).

This document is the coordination contract. It maps the specification's gates onto
branches, commits, and agent assignments, and records what each merge must prove
before the next branch opens.

## 0. Standing decisions that shape the plan

| Question | Decision | Recorded in |
|---|---|---|
| Public name | `klattwerk`; codename `twerk` retired at Gate 0 | ADR-005 |
| Language split | Python renderer + Python analyzer, separate distributions, enforced import boundary | ADR-001 |
| PRNG | project-owned `xoshiro256**`, SHA-256 stream derivation, checked-in vectors | ADR-002 |
| Oversampling | 8× default / 4× dev / 16× reference; Kaiser FIR decimator with hashed coefficients | ADR-003 |
| Source tap order | pulse → shimmer → radiation → voicing gain → tilt → decimate | ADR-004 |
| Time-varying tract | per-sample scalar reference + bounded-error 8-sample block fast path | ADR-006 Amendment 1 |
| Golden artifacts | hashes and manifests are committed; WAVs are regenerated, never committed | ADR-007 |

The existing Python prototype (`src/klattwerk/{params,source,filters,synth,presets,analyze,cli,web}.py`)
is **not** the conformance renderer. It stays in place as the audible lab — presets, morphing,
control room, demo suite — and keeps its own CLI entry point. The conformance stack is additive
and lives beside it. Nothing the prototype exposes today changes behaviour.

## 1. Branch and merge discipline

- One branch per PR, named `pr/NN-slug`, cut from `main`.
- Implementation agents never run git. The coordinator stages, splits into the commits
  listed below, reviews, and merges with `--no-ff` so each PR is one reviewable unit.
- A branch merges only when: full `uv run pytest -q -n auto` is green, `uv run ruff check`
  is clean, and every "merge gate" item for that PR is demonstrated by a test or an artifact.
- Nothing is pushed to `origin` without an explicit request.

## 2. Agent assignment policy

| Work type | Model | Why |
|---|---|---|
| Normative DSP, estimators, numeric solvers, calibration analysis | `fable` | Correctness is subtle and the failure modes are silent |
| Schemas, fixtures, scaffolding, CLI plumbing, docs, report templates | `opus` | Mechanical against a frozen contract |
| Adversarial review, leakage audit, independence checks | `fable` | Must out-think the implementer |

Clean-room enforcement is structural: analyzer agents are spawned with prompts that
describe only the *observable signal*, never the renderer's implementation, and they are
forbidden from reading `src/klattwerk/model/`. Renderer and analyzer are therefore written
by agents that have never seen each other's code, which is the strongest available control
on correlated defects given a single-language stack (ADR-001).

## 3. The pull requests

Current status: PRs 0–6 are merged on `main`; PR 7 is implemented on `pr/07-release` and
its reference-platform candidate report is green. Gate 0's technical artifacts exist, but
its licence and citation-confirmation owner decisions and the other machine-readable P1
entries in `release/blockers-v1.json` continue to block a public release.

### PR 0 — `pr/00-charter` (Gate 0: charter, semantics, clean-room freeze)

Foundation only. No DSP.

| # | Commit | Owner |
|---|---|---|
| 0.1 | `chore(layout): conformance stack scaffolding, workspace, import-boundary guard` | coordinator |
| 0.2 | `docs(spec): charter, model-v1 normative signal model, reading packet` | fable |
| 0.3 | `docs(adr): ADR-001..007 — language split, PRNG, oversampling, taps, name, block filter, goldens` | fable |
| 0.4 | `feat(schema): klattwerk.voice/v1, render-manifest-v1, validation-report-v1` | opus |
| 0.5 | `test(schema): 10 valid and 20 invalid example specifications` | opus |
| 0.6 | `docs: PROVENANCE, DECISIONS, THIRD_PARTY, clean-room contributor rules` | opus |

**Merge gate.** Every public field has a unit and an exact meaning; the analyzer blindness
boundary is written *and* enforced by a failing-if-violated test; the schema rejects all 20
invalid specs for the stated reason; no downstream agent needs to edit a schema to proceed.

### PR 1 — `pr/01-kernel` (Gate 1: static resonator and resampling kernel)

| # | Commit | Owner |
|---|---|---|
| 1.1 | `feat(dsp): scalar second-order resonator and five-section cascade` | fable |
| 1.2 | `feat(dsp): time-varying coefficients with state continuity and block fast path` | fable |
| 1.3 | `feat(dsp): source oversampling and deterministic Kaiser decimator` | fable |
| 1.4 | `feat(dsp): impulse and deterministic-noise probe modes` | opus |
| 1.5 | `test(dsp): analytic suite — coefficients, poles, transfer function, superposition` | fable |
| 1.6 | `test(dsp): decimator response and 4×/8×/16× convergence study` | fable |

**Merge gate.** All `mvp-analytic-v1` resonator and decimator thresholds pass; the
independent formula used by tests does not call the production coefficient function;
100,000 randomized valid sections produce no NaN/Inf; 8× is demonstrated sufficient.

### PR 2 — `pr/02-source` (Gate 2: deterministic source-only renderer)

| # | Commit | Owner |
|---|---|---|
| 2.1 | `feat(rng): named-stream xoshiro256** with SHA-256 derivation and test vectors` | fable |
| 2.2 | `feat(model): trajectory evaluation with frozen boundary semantics` | opus |
| 2.3 | `feat(source): root-solved cycle scheduler and normalized KLGLOTT88 pulse` | fable |
| 2.4 | `feat(source): radiation, spectral tilt, voicing gain, base-rate aspiration` | fable |
| 2.5 | `feat(source): Klatt three-sine flutter` | opus |
| 2.6 | `feat(source): exact finite-sequence local jitter and shimmer solvers` | fable |
| 2.7 | `test(source): event schedule, stream independence, exact perturbation targets` | fable |

**Merge gate.** Every source control passes without an acoustic analyzer; jitter and shimmer
hit their finite-sequence targets to 1e-6 percentage points with a stable cycle count and a
structured rejection for infeasible requests; toggling any stochastic control leaves the
other streams sample-identical.

### PR 3 — `pr/03-render` (Gate 3: static end-to-end renderer)

| # | Commit | Owner |
|---|---|---|
| 3.1 | `feat(render): end-to-end engine, stems, diagnostic bundle` | fable |
| 3.2 | `feat(wav): float32 export, headroom policy, level metrics` | opus |
| 3.3 | `feat(manifest): render manifest, canonical spec, hashing` | opus |
| 3.4 | `feat(cli): klattwerk-render check / canonicalize / render` | opus |
| 3.5 | `test(render): superposition, determinism, rate equivalence, performance` | fable |
| 3.6 | `fixtures(voice): canonical static voice and probe fixtures` | opus |

**Merge gate.** Separately filtered stems sum to the combined render within float tolerance;
manifests and hashes are reproducible; no hidden normalization anywhere in the path;
44.1 and 48 kHz agree at the metric level.

### PR 4 — `pr/04-analyzer` (Gate 4: independent analyzer baseline)

Clean-room. Agents on this branch may not read `src/klattwerk/model/`.

| # | Commit | Owner |
|---|---|---|
| 4.1 | `feat(analysis): WAV integrity, level and DC checks, result types` | opus |
| 4.2 | `feat(analysis): YIN F0 with continuity pass and per-frame confidence` | fable |
| 4.3 | `feat(analysis): waveform-matched cycle boundaries with sub-sample refinement` | fable |
| 4.4 | `feat(analysis): local jitter and shimmer estimators` | fable |
| 4.5 | `feat(analysis): Boersma lag-domain HNR with explicit edge policy` | fable |
| 4.6 | `feat(analysis): Burg LPC, root extraction, candidate filtering, DP tracker` | fable |
| 4.7 | `feat(analysis): residual-source tilt estimator` | fable |
| 4.8 | `feat(analysis): confidence, identifiability, analysis.json, CLI` | opus |
| 4.9 | `test(analysis): independent benchmark corpus and leakage audit` | fable |

**Merge gate.** The analyzer runs from WAV plus a generic profile; every estimator is
benchmarked against signals it did not generate; ambiguous inputs return `inconclusive`
rather than a confident wrong number; the leakage audit shows estimates are unchanged when
target fields are removed or randomized.

### PR 5 — `pr/05-validation` (Gate 5: harness, calibration, tolerance freeze)

| # | Commit | Owner |
|---|---|---|
| 5.1 | `feat(validate): compare stage, tolerance evaluation, status model` | fable |
| 5.2 | `feat(validate): suite runner and sweep engine` | opus |
| 5.3 | `feat(validate): JSON and Markdown conformance reports` | opus |
| 5.4 | `feat(validate): mvp-*-v1 profile and tolerance definitions` | fable |
| 5.5 | `experiments: sweep definitions and calibration run` | fable |
| 5.6 | `docs(reports): calibration maps, safe-domain definition, limitations` | fable |

**Merge gate.** Tolerances are justified by distributions over the sweep, not by anecdote;
the safe domain meets the minimum floor or the shortfall is stated explicitly; failed and
inconclusive points are retained in the published results.

### PR 6 — `pr/06-dynamics` (Gates 6 and 7: trajectories and perturbation interaction)

| # | Commit | Owner |
|---|---|---|
| 6.1 | `feat(model): dynamic trajectory fixtures and comparison-latency correction` | fable |
| 6.2 | `test(dynamic): trajectory RMSE, track identity, transient click bound` | fable |
| 6.3 | `test(perturbation): isolated and combined interaction suite` | fable |

**Merge gate.** Dynamic-safe fixtures meet trajectory RMSE and lag thresholds with zero
identity swaps; combined perturbations are compared after documented detrending, never
by assuming isolated values carry over.

### PR 7 — `pr/07-release` (Gate 8: hardening, docs, release candidate)

| # | Commit | Owner |
|---|---|---|
| 7.1 | `test(fuzz): randomized valid and invalid specification suites` | opus |
| 7.2 | `ci: Linux, macOS and Windows workflows with determinism repeat runs` | opus |
| 7.3 | `feat(oracle): pinned Praat comparison scripts and mapping document` | opus |
| 7.4 | `docs: README, tutorial, parameter glossary, limitations` | fable |
| 7.5 | `feat(release): one-command release report regeneration` | opus |

**Merge gate.** Definition of Done items that this environment can satisfy are checked off,
and every item it cannot satisfy — external oracle execution, non-macOS CI evidence — is
recorded as an open blocker with its severity, not quietly dropped.

## 4. Honest scope boundary

This environment has no Rust toolchain, no Praat installation, and one platform. The plan
therefore reaches a *reference-platform* release candidate, not a released MVP. The
following Definition-of-Done items cannot be closed here and are tracked as open blockers:

- external Praat/KlattGrid differential comparison (P1 — scripts written, never executed);
- Linux and Windows CI evidence (**closed** by the green three-platform Gate 8 run);
- the full 10,000/10,000 fuzz and 300-condition release corpus (**closed** by Gate 8
  workflow run 30986320669, with every failed/inconclusive condition retained);
- non-author reproduction and blinded listening exercises (P1 — require a second person).

Sweep sizes actually executed are recorded in each report's header. A reduced sweep is
never described as a full one.

## 5. Gate 8 execution record

Implemented commits on `pr/07-release`:

| Plan row | Commit | Result |
|---|---|---|
| 7.1 | `68283df` | deterministic valid/invalid fuzz harness; reduced 200/200/20 run passes |
| 7.2 | `5b5bbbd` | Linux/macOS/Windows CI plus repeated deterministic artifacts |
| 7.3 | `e9701ce` | Praat 6.6.30 metric-oracle script, exact version guard, and mapping document |
| 7.4 | `0999dd4` | README, tutorial, parameter glossary, and explicit limitations |
| 7.5 | `347c51b` | blocker registry and one-command consolidated release report |
| hardening | `0735222` | clean-wheel installation smoke and representative passing conformance case |

The consolidated reference-platform run at `0735222` passes lint, 1,363 tests (plus one
intentional skip), 71 repeated deterministic artifact tests, both package builds, clean
wheel installation/CLI smoke, one end-to-end blind conformance case, the 18-condition
reduced calibration, and the declared reduced fuzz corpus. The subsequent three-platform
workflow closes the Linux/Windows evidence item. Six P1 blockers remain, so the candidate
still states `public_release_ready: false`.

The post-merge release workflow then executed the full 10,000-valid / 10,000-invalid fuzz
corpus with 300 renders and all 300 acoustic calibration conditions. The artifact contains
the complete 300-case map; 114 cases retain at least one strict fail/inconclusive, so this
closes the P2 execution/evidence item but reinforces rather than closes RB-007.
