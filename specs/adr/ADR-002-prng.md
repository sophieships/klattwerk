# ADR-002: Project-owned xoshiro256** with SHA-256 named-stream derivation

- Status: accepted
- Date: 2026-08-02
- Owners: coordinator
- Affected model/schema/analyzer/profile versions: `cascade-klatt-v1`

## Context

Aspiration, jitter, and shimmer are stochastic controls whose exact sample sequences are
part of the reproducibility contract (specification §2.6, §4.8). Two failure modes must be
excluded by construction: (a) the random sequence moving when a dependency is upgraded, and
(b) stochastic controls coupling through a shared sequential stream, so that enabling
shimmer changes the aspiration waveform (specification §12.21). §4.8 requires a
project-owned PRNG selected at Gate 0, with published test vectors.

## Scientific basis

Specification §4.8 gives the normative stream derivation; with the retired codename
replaced by the frozen public domain string (ADR-005), it is:

```text
state_bytes = SHA-256(
  UTF8("klattwerk-rng-stream-v1\0")
  || U64_LE(user_seed)
  || UTF8("\0")
  || UTF8(stream_name)
)
```

Domain separation through a keyed hash guarantees stream independence regardless of call
order or how many values any one stream consumes: each stream's 256-bit state is a pure
function of `(user_seed, stream_name)`. xoshiro256** (Blackman & Vigna) is a public-domain,
fully specified generator whose 256-bit state exactly matches the SHA-256 digest size, so
the digest loads directly as state with no expansion or truncation step to specify. Its
statistical quality is adequate for audio noise synthesis; cryptographic strength is not a
requirement here — determinism and specifiability are.

## Options considered

1. **`numpy.random.Generator` / standard-library RNG.** Rejected; §4.8 forbids it
   ("Do not rely on a standard-library RNG whose sequence can change with dependency
   versions"). NumPy's bit-generator streams are stable in practice but are not contractual,
   and seeding conventions have changed historically.
2. **Project-owned PCG64.** Acceptable per §4.8. Not chosen: PCG splits its 256 derived
   bits into state and increment with additional conventions (odd-increment forcing) that
   would all need freezing; xoshiro's whole-digest state load is the smaller specification.
3. **Project-owned xoshiro256\*\* — chosen.**

## Decision

- Generator: project-owned xoshiro256\*\* implemented in this repository from the published
  algorithm. No external RNG library on the render path.
- Stream states: derived per the SHA-256 formula above with domain string
  `klattwerk-rng-stream-v1`. The 32 digest bytes are loaded as four unsigned 64-bit words,
  little-endian, into state words `s[0..3]` in digest order; the exact byte-order statement
  in `specs/model-v1.md` is normative. An all-zero state (probability 2^-256, but the
  contract must be total) is deterministically remapped by setting the least-significant
  bit of `s[0]`.
- Reserved stream names: `aspiration`, `jitter`, `shimmer`. A new stochastic component
  requires a new reserved name in a schema/model revision — never reuse of an existing
  stream, never positional offsets into one stream.
- Uniform mapping: from each 64-bit output, the top 53 bits form an integer `k`;
  `u = k * 2^-53` is uniform on `[0, 1)`; the sample is `(2u - 1) * sqrt(3)`, uniform on
  `[-sqrt(3), sqrt(3))` with unit theoretical variance. No blockwise mean removal, no
  hidden RMS normalization (§4.8).
- Test vectors for the raw generator, the stream derivation, and the mapped floats are
  checked into the repository and compared exactly.

## Consequences

- **Reproducibility:** aspiration samples are unchanged when jitter or shimmer is enabled,
  disabled, or reconfigured; render-duration extension leaves the aspiration prefix
  sample-identical (specification §4.9 note on prefix stability).
- **Performance:** generation is inherently sequential — each output depends on the prior
  state — and a scalar Python loop over it is the renderer's hot spot. The sanctioned
  optimization, if the real-time-factor target ever binds, is a jump-function decomposition:
  use xoshiro's published jump polynomial to split one stream into K deterministic
  segments, generate segments in parallel or vectorized form, and concatenate. That is
  bit-identical to the sequential sequence by construction. Switching to a library RNG
  whose sequence can move with a dependency version is never a sanctioned optimization,
  whatever the speedup.
- **Clean-room:** the algorithm is implemented from the authors' published description and
  reference listing; `PROVENANCE.md` records the source.

## Required tests and evidence

- Exact match of generator outputs, derived stream states, and mapped `[-1, 1)·sqrt(3)`
  floats against checked-in vectors (specification §11.1: "exact match").
- Sample-mean/variance test of the mapped noise against the theoretical values within
  standard-error bounds, as a semantic (not bit-level) check on the mapping.
- Cross-control independence: for a fixed root seed, toggling or reconfiguring jitter and
  shimmer leaves the `aspiration` sample sequence bit-identical, and vice versa for every
  pair (specification §11.1, §12.21).
- All-zero-state remap covered by a directed unit test with a synthetic digest of zeros.
- If a jump decomposition is ever added: a test that K-segment concatenated output is
  bit-identical to sequential output for several K and lengths, gating the fast path.
- Run via `uv run pytest` on the renderer's RNG test module (PR 2, commit 2.1).

## Rollback or migration

The PRNG contract is part of `cascade-klatt-v1`. Any change — generator family, domain
string, state loading, mapping formula, or stream-name semantics — changes rendered
waveforms and therefore requires a new `model_version` with fresh test vectors and golden
manifests. There is no in-place migration; old renders remain reproducible under the old
model identifier.
