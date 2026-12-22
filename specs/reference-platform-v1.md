# Reference platform `reference-platform-v1`

Resolves open Gate 0 items O-002 (reference platform, CPython build, CPU-feature policy)
and O-003 (floating-point contraction and thread policy).

`specs/model-v1.md` §1.3 requires bit-exactness only on the *designated reference build*.
Every other supported platform must meet metric-level equivalence. That distinction is
meaningless until "the reference build" names something specific, which is what this
document does.

## 1. The designated reference build

| Component | Pinned value |
|---|---|
| Operating system | macOS 27.0.1, Darwin kernel 27.0.0 |
| Architecture | `arm64` (AArch64) |
| CPU | Apple M2 Max |
| Interpreter | CPython 3.14.2, built 2025-12-05, Clang 21.1.4, as provided by the uv-managed distribution |
| NumPy | 2.5.1 |
| SciPy | 1.18.0 |
| Dependency set | exactly the resolution recorded in `uv.lock` |

D-057 moved the operating system from macOS 26.5.2 (Darwin 25.5.0) on 2026-12-21. The
checked-in golden hashes were made on 26.5.2 and match unchanged on 27.0.1.

The dependency-lock SHA-256 is recorded in every render manifest and every validation
report, so a result can always be traced to the resolution that produced it. It is
deliberately not transcribed here, where it would drift on the next `uv lock`.

## 2. Why the pin is at this granularity

Three of the model's constructs are sensitive to host numerics, and each is handled
differently rather than by hoping the platform is stable.

**Transcendental functions.** `sin`, `cos`, `exp` and `log` are not correctly rounded by
IEEE-754 and differ in the last ulp between math libraries. Resonator coefficients, the
tilt pole, the radiation gain and the flutter modulation all depend on them. These are
covered by the analytic thresholds of `mvp-analytic-v1`, which sit many orders of
magnitude above ulp-level disagreement, not by bit-exactness off the reference build.

**The decimator coefficients.** The Kaiser window depends on `I₀`, a library Bessel
function, which would make the coefficient vector a property of whichever SciPy is
installed. Model-v1 §15.3 removes the dependency entirely by pinning the coefficient
vector as a checked-in byte artifact verified at import. This is why a SciPy upgrade
cannot silently change every render.

**The PRNG stream.** Model-v1 §10 defines the generator in exact integer arithmetic with a
mapping to float64 that is exact by construction (`2u − 1` is representable for every
`k`). The stream is therefore identical on every platform, not merely on this one.

What remains genuinely platform-dependent is the accumulated rounding of long f64
reductions, which is why golden *hashes* are a reference-build claim and golden *metrics*
are a cross-platform claim.

## 3. Floating-point policy

- All engine arithmetic is IEEE-754 binary64. Reduced precision is not an option anywhere
  in the reference path, including intermediate accumulations.
- CPython's own arithmetic performs no fast-math reassociation and does not contract
  multiply-add pairs into FMA, so any expression evaluated in Python is plainly rounded.
- **Compiled dependencies are a different matter, and an earlier draft of this document
  got it wrong.** Measurement during Gate 1 showed that SciPy 1.18.0 on arm64 compiles
  `scipy.signal.lfilter`'s transposed-direct-form-II update *with* FMA contraction: the
  emitted stream matches `fma(a, x, z0)` bit-for-bit and does not match the plainly
  rounded form. Any claim that this project is FMA-free by construction is false.

  The consequence is handled rather than assumed away. `klattwerk.model.resonator`
  probes the installed build's multiply-add rounding profile once per process and rebuilds
  filter state to match it, so chunked filtering with carried state is bit-identical to
  filtering straight through *on whatever build is installed*. A build whose profile
  matches neither candidate fails loudly instead of drifting quietly. This is why the
  determinism claim is scoped to the designated reference build: the contraction policy of
  a compiled dependency is not something a pure-Python project can freeze by decree.
- Where NumPy may use pairwise or SIMD-blocked summation whose order depends on array
  size or alignment — `np.sum`, `np.mean`, `np.dot` — any reduction whose order is part of
  the contract must state so and use an explicitly ordered accumulation. Model-v1 already
  requires this in two places: the decimator tap normalization sum (§15.2) and the phase
  integral accumulation across knots (§5.3).

## 4. Thread policy

Reference renders and reference analyzer runs are single-threaded. Before any run whose
output is compared against a golden hash or contributes to a release report, set:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

The reason is not performance but determinism: a threaded BLAS or FFT can change the order
of a floating-point reduction between runs on the same machine, which turns a
reproducibility test into a flaky test. `pytest -n auto` parallelizes across *test
processes*, each single-threaded internally, and is unaffected.

## 5. What this pin does not claim

It does not claim these versions are required to *use* klattwerk, only that they are the
build against which exact-hash claims are made. Linux and Windows are supported platforms
under the source specification and must pass the metric-equivalence suite; neither is
exercised in this environment, which is tracked as an open release blocker in
`docs/IMPLEMENTATION_PLAN.md` §4.
