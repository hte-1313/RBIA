# Changelog

## 0.1.3

- Reject implicit third-party array conversions and nested masked diagnostic values.
- Omit likelihood factors common to every supported history, preventing unnecessary exact-rational evaluation.
- Add permutation, batching and input-validation regression tests.
- Add reproducible external empirical benchmarks and report negative calibration findings.

## 0.1.2

- Replaced imprint construction with adaptive Decimal arithmetic to avoid intermediate overflow and preserve cancelling effects.
- Replaced unstable extreme likelihood evaluation with exact rational likelihood contrasts and stable log-space normalisation.
- Added pre-coercion input validation, ordered history names and a public `log_prior` property.
- Hardened simulation arithmetic and prior sensitivity under strict NumPy error settings.
- Expanded regression, independent-reference, packaging and release checks.


## 0.1.1 — numerical and input-validation fixes

- Replace logarithm-based imprint products with scaled binary arithmetic, compensated summation and targeted high-precision recalculation.
- Reject masked arrays, nonrepresentable integer values and extended-precision inputs that round to zero.
- Validate invalid name containers consistently.
- Add adversarial regression tests and independent high-precision references.
- Test the built wheel and branch coverage in CI.

## 0.1.0 — initial development release

- Finite candidate-history Bayesian inference with diagonal Gaussian noise.
- Exponential multievent imprint means.
- Missing feature marginalisation and row-batched inference.
- Exact observational equivalence and prior-sensitivity diagnostics.
- Synthetic simulation, tests, benchmark and documentation.

This version does not learn unknown model parameters or discover unlisted historical events.
