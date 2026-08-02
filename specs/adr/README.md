# Architecture decision records

Decisions that fix a semantic, numeric, or process contract for the klattwerk conformance
stack. An accepted ADR is frozen: it is corrected only for typos and superseded only by a
newer ADR (see ADR-000 for the template and lifecycle rules). Where an ADR and
`specs/model-v1.md` state the same contract, `specs/model-v1.md` is normative.

## Index

| ADR | Title | Status |
|---|---|---|
| [ADR-000](ADR-000-template.md) | Architecture decision record template | accepted |
| [ADR-001](ADR-001-language-split.md) | Renderer and analyzer are both Python, as two separate distributions | accepted |
| [ADR-002](ADR-002-prng.md) | Project-owned xoshiro256** with SHA-256 named-stream derivation | accepted |
| [ADR-003](ADR-003-oversampling-and-decimation.md) | Source oversampling factors and the deterministic Kaiser FIR decimator | accepted |
| [ADR-004](ADR-004-source-tap-order-and-amplitude-semantics.md) | Frozen source tap order and unitless-dB amplitude semantics | accepted |
| [ADR-005](ADR-005-public-name-and-executables.md) | Public name `klattwerk`; frozen executables and identifier strings | accepted |
| [ADR-006](ADR-006-time-varying-filter-evaluation.md) | Per-sample reference plus a bounded-error 8-sample midpoint block fast path | accepted (amended) |
| [ADR-007](ADR-007-golden-artifact-policy.md) | Golden renders are manifests plus hashes; WAVs are never committed | accepted |

## Numbering rule

ADRs are numbered sequentially with three digits, in order of creation: the next ADR takes
the lowest unused number. Numbers are never reused and never reassigned — a rejected or
superseded ADR keeps its number and its file, with its status line updated and a pointer to
its successor. File names are `ADR-NNN-short-kebab-slug.md`; the slug never changes after
merge, so links stay stable.

## Approval requirements

- A new or superseding ADR is accepted by the coordinator after review by an agent or
  person who did not implement the affected subsystem.
- **Tolerance changes require two approvals: the coordinator plus the red team or the
  scientific-specification owner** (specification §8.4). The change must additionally
  satisfy the §11.10 governance chain — issue, defect classification, full relevant sweep
  rerun, before/after distributions, ADR approval, and a new profile version whenever
  thresholds or semantics move. Thresholds may be tightened at Gate 5 but never loosened,
  and the safe-domain floor never shrunk, without an explicit statement that the original
  MVP target was not met.
- A failing test may be reclassified only by ADR; it may not be deleted silently
  (specification §8.4).
