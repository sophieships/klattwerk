# ADR-007: Golden renders are manifests plus hashes; WAVs are never committed

- Status: accepted
- Date: 2026-08-02
- Owners: coordinator
- Affected model/schema/analyzer/profile versions: all golden fixtures under
  `fixtures/golden/`; reference platform only for exact hashes

## Context

The conformance suite needs golden renders: known-good outputs whose change is a signal.
Two questions must be settled before Gate 1 produces the first candidate goldens: what is
stored in the repository, and what process governs a change. The specification constrains
both: exact sample hashes are required on the reference build (§2.6), golden files cannot
be updated in the same commit as an implementation change without independent per-artifact
review (§8.4), and bulk-approving new goldens is a named forbidden patch (§12.19).

## Scientific basis

A golden's scientific value is falsifiability: it fails when and only when the rendered
signal changed. Storing the waveform itself adds no falsification power over storing its
SHA-256 — hash equality is exactly sample equality — while it does add megabytes of
binary churn per model revision and, worse, a review culture problem: committed binaries
cannot be code-reviewed, so golden updates degenerate into "the files changed, approve."
The reproducibility contract (§2.6: pinned build identity, deterministic coefficients,
frozen FMA/reassociation policy — for this Python renderer, pinned dependency lock and
single-threaded deterministic reductions) is what makes regeneration from the checked-in
specification a substitute for storage.

## Options considered

1. **Commit golden WAVs.** Rejected: repository bloat, diff-blind review, and it invites
   the §12.19 bulk-approval failure mode by making regeneration look like a file refresh.
2. **Commit compressed diagnostics (stems, event traces) alongside WAVs.** Same defects,
   larger.
3. **Commit manifests + SHA-256 hashes; regenerate WAVs on demand — chosen.**
4. **Metric-level goldens only (no exact hashes).** Rejected: §2.6 requires exact hashes on
   the reference platform; metric equivalence is the *cross-platform* relaxation, not the
   reference contract.

## Decision

- A golden artifact is a checked-in pair: the canonical voice specification (or probe
  fixture) and a **golden manifest** recording the render manifest fields plus SHA-256
  hashes of the canonical spec and the rendered WAV, and the four version identifiers a
  golden must pin (schema, model, analyzer, tolerance-profile — §5.3).
- **WAV files are never committed.** The golden test regenerates each WAV from the
  checked-in specification with the documented command and compares hashes. Exact equality
  is required on the reference platform; other platforms fall back to the metric-level
  equivalence suite with the toolchain difference identified in the manifest (§2.6).
- A hash change is a **reviewable event**. The submitting change must explain the
  difference **per class of change** (e.g. "decimator redesign moved all source-path
  goldens", "RNG vector fix moved aspiration-bearing goldens only"), supported by
  stage-level evidence — event traces, stems, coefficients — per the §12.19 recovery
  playbook. An unexplained class is a P1 until classified.
- **Bulk-approving new goldens is prohibited.** No tooling shortcut may regenerate and
  commit all golden manifests in one unreviewed step, and golden updates may not land in
  the same commit as the implementation change unless an independent reviewer has verified
  the reason for every changed artifact (§8.4).

## Consequences

- The repository stays small and every golden change is text-diffable in review.
- Regeneration is a hard dependency on determinism: if the renderer is not bit-reproducible
  from a clean checkout, golden verification fails honestly instead of a stale binary
  passing silently. This converts environment drift into a visible defect, which is the
  intent.
- A hash mismatch alone does not say *what* changed; the diagnostic bundle
  (stems, event traces, coefficient dumps) is the required forensic layer during review.
  Hash-only goldens without that layer would be an inadequate policy; with it, they are
  strictly better than committed binaries.
- Analyzer goldens (analysis.json for pinned inputs) follow the same manifest-plus-hash
  rule where they are bit-stable, and metric-tolerance comparison where floating variation
  is expected and documented.
- Cost: contributors must render to verify goldens (seconds per fixture at the DoD
  real-time factor), and CI regenerates rather than downloads.

## Required tests and evidence

- Golden verification test: for every golden manifest, render from the checked-in
  specification via the documented command and assert WAV SHA-256 and canonical-spec
  SHA-256 match exactly (reference platform), `uv run pytest` on the golden test module
  (PR 3 onward).
- Determinism: the reference deterministic suite repeats 20 times with no flake
  (specification §11.8); back-to-back renders of any golden are bit-identical.
- Review-process controls: a repository check that a change touching both `src/` DSP code
  and `fixtures/golden/` manifests carries the required per-class explanation
  (enforced procedurally by the coordinator at review; recorded in the PR description).
- Each golden manifest records all four version identifiers; a schema test rejects
  manifests missing any of them.

## Rollback or migration

Reverting to committed WAVs would require superseding this ADR and would still be bound by
§8.4/§12.19 review rules, so there is no silent path to it. Migration of goldens across an
intentional `model_version` change is: keep the old manifests under the old model
identifier (old renders must stay reproducible), generate new manifests under the new
identifier, and land them with the per-class explanations — never by overwriting history.
