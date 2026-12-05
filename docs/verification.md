# Verification: version 0.1.3

The original 0.1.2 archive was independently extracted and tested: 175 tests passed, and the arbitrary-precision audit matched 48 forward cases and 144 posterior rows. The new version adds 18 regression tests for implicit array conversion, nested masks, common-feature cancellation, alternative prior support, invalid inputs and order/batch invariance.

## Findings

- A mixed integer/float DataFrame could silently round 9007199254740993 to 9007199254740992 on implicit conversion. Generic third-party array providers now require explicit conversion. The package cannot detect loss that occurs before a user supplies a numeric array.
- A list containing a masked Boolean could expose its hidden value in `equivalent_histories`. Flat Boolean masks are now strictly validated.
- A feature with equal means across supported candidates could force costly exact-rational evaluation despite contributing no discriminating likelihood. Such factors are omitted after validating the full input. Changing prior support recalculates the mask.
- External evaluation found potential model misspecification and overconfidence. See empirical.md; the model family is intentionally unchanged rather than concealing the problem or adding unvalidated covariance code.

## Executed checks

- 193 source tests passed; 280/280 statements and 102/102 measured branches covered.
- Independent 1400-digit audit: 48 forward cases and 144 posterior rows passed.
- External reference comparison: 28,452 posterior rows, maximum absolute discrepancy 4.22e-15.
- Million-row ordinary-scale inference: 0.5465 seconds, 1,829,817 rows/s, peak traced inference allocations 1.1024 MiB, synthetic accuracy 0.997748. The 68.6646 MiB input and labels, interpreter and untracked native allocations are excluded from inference allocation figures. Single run; hardware dependent, not a guarantee.
- Synthetic example executed successfully.

These are local, self-performed checks, not independent peer review. Runtime tested on Python 3.13.5. Cross-version CI, Ruff, Twine and dependency/security audits require tools or environments not available locally. No claim of defect-free software, correct rounding for every transcendental expression, or externally calibrated probabilities is made.

## Packaging

The setuptools backend built a wheel and source archive, and rebuilt a wheel from the source archive. Wheel RECORD hashes and sizes were verified, and the installed wheel passed all 193 tests from outside the source directory. Python 3.10 syntax was parsed, TOML and YAML parsed, and all Python files were checked with tokenize for zero comments. This is not a Python 3.10 runtime test. The optional empirical dependency group is not needed for the runtime library.
