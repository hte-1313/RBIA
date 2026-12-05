
# Mathematical Proof Library

**Reverse Bayesian Imprinting Analysis — Version 0.1.3**

This directory contains the formal mathematical derivations, propositions,
theorems, proofs and corollaries associated with the mathematical
specification of Reverse Bayesian Imprinting Analysis (RBIA).

The proofs establish mathematical consequences of explicitly stated
assumptions and distinguish theoretical results from computational
implementations and proposed extensions.

[Return to Mathematical Foundations](../theory.md)

---

## I. Mathematical Construction

| Document | Mathematical subject |
|---|---|
| [01 — Finite Historical Inverse Problem](01-inverse-problem.md) | Hypothesis spaces, probability measures and well-posedness |
| [02 — Exponential Imprint Dynamics](02-exponential-dynamics.md) | Differential equations, existence, uniqueness and exponential attenuation |
| [03 — Multi-Event Forward Operator](03-forward-operator.md) | Additive superposition, event signatures and boundary conditions |
| [04 — Linear Algebra and Differential Sensitivity](04-linear-algebra.md) | Matrix factorisation, rank inequalities, Jacobians and null spaces |

## II. Probability Theory and Bayesian Inference

| Document | Mathematical subject |
|---|---|
| [05 — Gaussian Observation Model](05-gaussian-likelihood.md) | Multivariate Gaussian densities, covariance and whitening |
| [06 — Bayesian Posterior Inversion](06-bayes.md) | Bayes' theorem, posterior existence, normalisation and prior support |
| [07 — Posterior Odds and Decision Theory](07-decision-theory.md) | Likelihood ratios, decision boundaries and Bayesian loss minimisation |
| [08 — Missing-Data Marginalisation](08-missing-data.md) | Marginal integration, missingness assumptions and prior recovery |

## III. Identifiability and Historical Reconstruction

| Document | Mathematical subject |
|---|---|
| [09 — Observational Equivalence](09-identifiability.md) | Equivalence relations, structural identifiability and parameter confounding |
| [10 — Practical Distinguishability](10-distinguishability.md) | Mahalanobis distance, likelihood overlap and theoretical classification error |
| [11 — Prior Sensitivity](11-prior-sensitivity.md) | Total variation distance, posterior derivatives and stability |

## IV. Information Theory and Statistical Properties

| Document | Mathematical subject |
|---|---|
| [12 — Information Theory](12-information.md) | Entropy, KL divergence, mutual information, calibration and proper scoring rules |
| [13 — Generative Simulation](13-simulation.md) | Gaussian simulation, population moments, missingness and posterior consistency |

## V. Numerical Mathematics and Computational Analysis

| Document | Mathematical subject |
|---|---|
| [14 — Logarithmic Transformations](14-log-space.md) | Softmax invariance, log-sum-exp and logarithmic prior normalisation |
| [15 — Finite-Precision Numerical Analysis](15-numerical-analysis.md) | Binary64 arithmetic, cancellation, overflow, underflow and exact rational contrasts |
| [16 — Mathematical Invariance and Complexity](16-complexity.md) | Permutation invariance, batch decomposition and computational complexity |

## VI. Generalisations and Theoretical Limitations

| Document | Mathematical subject |
|---|---|
| [17 — Mathematical Extensions](17-extensions.md) | Generalised covariance, parameter uncertainty and continuous inverse problems |

---

## Mathematical Conventions

Throughout the proof library:

- Mathematical assumptions are stated explicitly.
- Definitions precede the results that depend upon them.
- Propositions and theorems are accompanied by mathematical proofs.
- Algebraic and analytical transformations are presented sequentially.
- Boundary conditions and degenerate cases are addressed where relevant.
- Exact mathematical arithmetic is distinguished from finite-precision computation.
- Implemented functionality is distinguished from derived properties and proposed extensions.

## Scope of Mathematical Validity

The results are conditional on the specified historical hypothesis
space, forward operator, prior distribution, observation likelihood
and identifiability assumptions.

Mathematical correctness does not independently establish empirical
validity, universal historical reconstruction or superiority over
alternative statistical methods.

Established mathematical results are not presented as original
theorems of RBIA.

---

## Related Documentation

- [Mathematical foundations](../theory.md)
- [Original mathematical foundations](../theory-original.md)
- [Public API](../api.md)
- [Verification report](../verification.md)
- [External empirical audit](../empirical.md)
- [Repository README](../../README.md)
