# ADR-000: Architecture decision record template

- Status: accepted
- Date: 2026-08-02
- Owners: coordinator
- Affected model/schema/analyzer/profile versions: none (process document)

This template is adapted from Appendix D of the MVP implementation specification, v0.2
(2026-08-01). Every ADR in this directory uses the section structure below, in this order,
with no sections omitted. "Not applicable" is an acceptable section body only when the
reason it does not apply is stated.

```markdown
# ADR-NNN: Title

- Status: proposed | accepted | superseded | rejected
- Date:
- Owners:
- Affected model/schema/analyzer/profile versions:

## Context
What ambiguity, defect, or tradeoff requires a decision?

## Scientific basis
Which references, equations, or experiments constrain the choice?

## Options considered
Include at least the status quo and one alternative.

## Decision
State exact semantics and ownership.

## Consequences
Include compatibility, validation, performance, and clean-room effects.

## Required tests and evidence
List commands, fixtures, and acceptance thresholds.

## Rollback or migration
How can the decision be reversed without silent semantic drift?
```

Conventions for this repository:

- An accepted ADR is frozen. Correcting a typo is allowed; changing a decision requires a
  new ADR that supersedes the old one and updates the old ADR's status line to
  `superseded` with a pointer forward. History is never rewritten.
- "Required tests and evidence" must name concrete test files or commands. A decision that
  cannot be held accountable by a test must say so explicitly and name the review process
  that substitutes for one.
- Where an ADR and `specs/model-v1.md` both state a numeric contract, `specs/model-v1.md`
  is normative and a discrepancy is a defect in one of the two documents, to be resolved by
  the coordinator before the next gate closes.
