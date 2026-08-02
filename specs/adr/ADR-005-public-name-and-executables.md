# ADR-005: Public name `klattwerk`; frozen executables and identifier strings

- Status: accepted
- Date: 2026-08-02
- Owners: coordinator
- Affected model/schema/analyzer/profile versions: `klattwerk.voice/v1`,
  `cascade-klatt-v1` (identifier strings only)

## Context

The source specification (v0.2, §1.3) treated its project name as a codename and required
a naming checkpoint before schemas and namespaces stabilize, explicitly warning that the
codename's existing colloquial meaning "may be distracting in academic, clinical, or
accessibility settings." Those are precisely this project's target audiences. Gate 0 is
where the schema identifier, PRNG domain string, and package namespaces freeze, so the
name must be resolved now (§1.3: frozen "before schemas and namespaces become stable").

## Scientific basis

Not a scientific question; the constraints are §1.3's checkpoint requirements
(registry collision, repository/executable names, trademark review, audience review) and
§5.3's versioning rule that identifier strings, once baked into schemas and hashes, cannot
move without a version change.

## Options considered

1. **Keep the codename.** Rejected on the specification's own audience-review criterion:
   the distraction risk in clinical and accessibility contexts is real, and the repository
   never shipped under it.
2. **A fresh unrelated name.** Rejected: the repository, package, and CLI already carry
   `klattwerk`; discarding working-name equity for no identified defect adds churn at the
   exact moment names must freeze.
3. **`klattwerk` — chosen.** The name the repository already carries: it credits the Klatt
   synthesis lineage [KLA80; KK90] and reads as "Klatt works/factory," which is accurate —
   this is a Klatt-style renderer plus a conformance workshop.

## Decision

The public name is **`klattwerk`**. The codename is retired at Gate 0 and appears in no
file except where the source specification's own history is being discussed
(e.g. provenance notes naming the origin document).

Frozen names:

| Thing | Name |
|---|---|
| Renderer package and lab CLI | `klattwerk` |
| Conformance renderer CLI | `klattwerk-render` |
| Analyzer distribution | `klattwerk-analysis` (import `klattwerk_analysis`) |
| Analyzer CLI | `klattwerk-analyze` |
| Validation CLI | `klattwerk-validate` |
| Schema identifier | `klattwerk.voice/v1` |
| Model version | `cascade-klatt-v1` |
| PRNG domain-separation string | `klattwerk-rng-stream-v1` |

The lab CLI (`klattwerk`) is the existing audible prototype; the conformance renderer is
`klattwerk-render`, keeping the two stacks' entry points distinct (see
`docs/IMPLEMENTATION_PLAN.md` §0).

## Consequences

- The name is load-bearing in two places that make later renaming expensive by design: the
  schema identifier is hashed into canonical specifications, and the PRNG domain string
  feeds the SHA-256 stream derivation (ADR-002), so a rename would change **every
  stochastic render** and force a new `model_version`. This is accepted: identifier
  stability is the point of freezing now.
- Outstanding checkpoint items, required by §1.3 **before any public package release** and
  tracked as open release items, not blockers to internal work:
  - PyPI collision check for `klattwerk` and `klattwerk-analysis` at registration time;
  - repository and executable-name collision check in the hosting namespace;
  - trademark review in the intended jurisdictions, including whether use of the surname
    "Klatt" in a scholarly-homage name needs any acknowledgment or carries any conflict;
  - none of these can be completed meaningfully from this environment at Gate 0.
- The audience-review item of §1.3 is discharged by this ADR's Options section.

## Required tests and evidence

- A repository hygiene check (release-suite test or CI grep) asserting the retired codename
  appears nowhere in the tree outside explicitly marked provenance/history passages.
- Schema tests assert `schema_version == "klattwerk.voice/v1"` and reject other values;
  RNG test vectors (ADR-002) bake in the domain string, so any drift in it fails exactly.
- Console-script entry points for all four executables exist and run `--help` successfully
  in the packaging tests.
- Release checklist entry for the outstanding registry/trademark checks, carried in the
  open-blocker register.

## Rollback or migration

Before any public release: a rename is a coordinated string migration — new schema
identifier, new domain string, new model version, regenerated vectors and goldens — done
in one reviewed change. After a public release: the old identifiers must remain readable
forever; a rename would introduce a new schema version with an explicit migration command
(§5.3), and old renders stay reproducible under the old strings. Neither path is silent.
