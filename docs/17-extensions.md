
# 17 — Mathematical Extensions and Generalised Historical Inverse Problems

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

**Status: Theoretical extensions and mathematical limitations**

- [Mathematical foundations — Section 17](../theory.md#17-mathematical-extensions-and-limitations)
- [Mathematical proof index](README.md)
- [Previous: Mathematical invariance and computational complexity](16-complexity.md)

---

## 1. Purpose and Mathematical Scope

Reverse Bayesian Imprinting Analysis establishes a finite Bayesian inverse problem in which historical hypotheses are evaluated through their expected observable imprints and associated measurement likelihoods.

The current implementation assumes:

- A finite, explicitly supplied historical hypothesis space.
- Known historical expected feature vectors.
- Shared diagonal Gaussian measurement covariance.
- Fixed historical prior weights.
- Conditional independence of measurement features given a historical hypothesis.
- Ignorable missingness under the specified observation model.
- Additive exponential imprint dynamics when the exponential forward operator is used.
- No automatic learning of unknown historical parameters.

These assumptions define a mathematically tractable inverse problem.

However, more general historical reconstruction problems may involve correlated measurements, uncertain signatures, unknown decay rates, continuous event ages, dependent historical events, model discrepancy and incomplete historical candidate spaces.

This document develops mathematical foundations for those generalisations.

The extensions include:

- Full Gaussian covariance matrices.
- History-dependent covariance.
- Correlated measurement errors.
- Generalised Gaussian likelihood ratios.
- Quadratic historical decision boundaries.
- Gaussian distinguishability under unequal covariance.
- Covariance-aware missing-data marginalisation.
- Conditional Gaussian prediction of unavailable measurements.
- Parameter-marginalised historical likelihoods.
- Hierarchical Bayesian inference.
- Calibration-conditioned historical reconstruction.
- Analytical uncertainty propagation.
- Nonlinear forward-model uncertainty.
- Continuous historical probability spaces.
- Posterior density existence and normalisation.
- Continuous posterior stability.
- Parameter transformation laws.
- Continuous structural identifiability.
- Fisher information.
- Information loss through historical attenuation.
- Bayesian regularisation.
- Numerical quadrature and candidate-grid approximation.
- Monte Carlo integration.
- Laplace approximation.
- Informative missingness.
- Model misspecification.
- Incomplete historical hypothesis spaces.
- Causal inference limitations.
- Future mathematical and computational research requirements.

Unless explicitly identified as existing functionality, the generalisations established here are not implemented in RBIA v0.1.3.

The mathematical results are conditional on their respective assumptions.

They do not establish universal historical reconstruction or independent empirical validity.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of finite candidate historical hypotheses |
| D | Number of observable measurement features |
| E | Number of potential historical events |
| Hₕ | Historical hypothesis h |
| H | Latent historical random variable |
| X | Observable random vector |
| x | Realised observation vector |
| O | Available-feature index set |
| U | Unavailable-feature index set |
| d | Number of available features |
| mₕ | Expected observation under history h |
| Σₕ | History-dependent measurement covariance |
| Σ | Shared measurement covariance |
| ΣOO | Covariance submatrix over observed features |
| ΣUU | Covariance submatrix over unavailable features |
| ΣUO | Cross-covariance between unavailable and observed features |
| πₕ | Prior probability of history h |
| pₕ | Posterior probability of history h |
| Lₕ | Conditional historical observation likelihood |
| θ | Uncertain forward-model parameter vector |
| Θ | Parameter space |
| C | Calibration information or dataset |
| μθ | Expected parameter vector |
| Vθ | Parameter covariance matrix |
| J | Forward-model Jacobian |
| t | Continuous historical parameter |
| 𝒯 | Continuous historical parameter space |
| μ | Historical prior probability measure |
| ρ | Historical prior density |
| Z | Bayesian normalisation integral |
| Φ | Negative log-likelihood potential |
| 𝓘 | Fisher information |
| R | Missingness indicator or mask |
| Q | Actual data-generating probability law |
| TV | Total variation distance |
| KL | Kullback-Leibler divergence |

All logarithms are natural logarithms.

Covariance matrices are symmetric and positive definite unless otherwise stated.

A probability density is distinguished from the probability assigned to an event or measurable parameter region.

The mathematical symbols used in this document do not imply corresponding public software functions.

---

## 3. Mathematical Structure of the Existing Framework

The current finite historical hypothesis space is

$$
\mathcal H=\{H_1,\ldots,H_K\}.
$$

Its prior distribution satisfies

$$
\pi_h\geq0,\qquad\sum_{h=1}^{K}\pi_h=1.
$$

The conditional observation model is

$$
X\mid H=H_h\sim\mathcal N_D(m_h,\Sigma),
$$

where

$$
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2)
$$

and

$$
\sigma_j>0.
$$

The posterior is

$$
p_h(x_O)=\frac{\pi_hL_h(x_O)}{\sum_{g=1}^{K}\pi_gL_g(x_O)}.
$$

**Equation (1).**

When the exponential forward operator is used,

$$
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

**Equation (2).**

The existing framework can therefore be understood as a particular finite, fixed-parameter, shared-diagonal-covariance Bayesian inverse problem.

The following sections enlarge that mathematical structure without changing the definition of the existing implementation.

---

# Part I — Generalised Gaussian Observation Models

---

## 4. History-Dependent Gaussian Covariance

Consider the generalised observation model

$$
X\mid H=H_h\sim\mathcal N_D(m_h,\Sigma_h).
$$

Here

$$
\Sigma_h\in\mathbb R^{D\times D}
$$

may differ between candidate histories.

Assume every covariance matrix is symmetric and positive definite:

$$
v^\top\Sigma_hv>0
$$

for every nonzero vector v.

### Mathematical Interpretation

Different historical configurations may produce different levels or patterns of observable uncertainty.

For example, two histories may have identical expected measurements but different measurement variability.

Such histories cannot be distinguished by mean comparison alone.

A history-dependent covariance model permits historical evidence to arise from both:

- Differences in expected observable values.
- Differences in conditional variability and correlation.

This extends the current shared-covariance RBIA formulation.

---

## 5. Positive-Definite Covariance and Gaussian Existence

### Theorem 5.1 — Covariance Invertibility

Every symmetric positive-definite covariance matrix is invertible.

### Proof

Suppose a positive-definite matrix Sigma were singular.

There would exist a nonzero vector v satisfying

$$
\Sigma v=0.
$$

Consequently,

$$
v^\top\Sigma v=0.
$$

This contradicts positive definiteness.

Therefore, Sigma is invertible.

**Q.E.D.**

### Theorem 5.2 — Positive Covariance Determinant

For a symmetric positive-definite covariance matrix,

$$
\det(\Sigma)>0.
$$

### Proof

By the spectral theorem, Sigma possesses an orthogonal eigendecomposition

$$
\Sigma=U\Lambda U^\top.
$$

Positive definiteness implies that every eigenvalue satisfies

$$
\lambda_j>0.
$$

The determinant is the product of the eigenvalues:

$$
\det(\Sigma)=\prod_{j=1}^{D}\lambda_j.
$$

Every factor is positive.

Therefore,

$$
\det(\Sigma)>0.
$$

**Q.E.D.**

### Corollary 5.1 — Gaussian Density Validity

The Gaussian density normalisation term

$$
(2\pi)^{-D/2}\det(\Sigma)^{-1/2}
$$

is well-defined, finite and strictly positive.

### Remark 5.1 — Singular Covariance

A positive-semidefinite but singular covariance may define a degenerate Gaussian probability measure supported on a lower-dimensional affine subspace.

It does not generally define an ordinary density with respect to D-dimensional Lebesgue measure.

Such models require a separate measure-theoretic treatment.

Replacing a covariance inverse by a pseudoinverse does not by itself establish a valid ordinary Gaussian density.

---

## 6. Generalised Gaussian Density Derivation

Let

$$
Z\sim\mathcal N_D(0,I_D).
$$

Let Sigma be symmetric positive definite.

By Cholesky factorisation, there exists an invertible lower-triangular matrix L with positive diagonal entries satisfying

$$
\Sigma=LL^\top.
$$

Define

$$
X=m+LZ.
$$

### Theorem 6.1 — Gaussian Transformation

The resulting random vector has mean m, covariance Sigma and density

$$
f_X(x)=(2\pi)^{-D/2}\det(\Sigma)^{-1/2}\exp\left[-\frac12(x-m)^\top\Sigma^{-1}(x-m)\right].
$$

**Equation (3).**

### Proof

The inverse transformation is

$$
z=L^{-1}(x-m).
$$

The absolute determinant of its Jacobian is

$$
|\det(L^{-1})|=\frac1{|\det L|}.
$$

The standard Gaussian density is

$$
f_Z(z)=(2\pi)^{-D/2}\exp\left(-\frac12z^\top z\right).
$$

By the change-of-variables formula,

$$
f_X(x)=f_Z(L^{-1}(x-m))|\det(L^{-1})|.
$$

Now,

$$
z^\top z=(x-m)^\top L^{-\top}L^{-1}(x-m).
$$

Since

$$
\Sigma^{-1}=L^{-\top}L^{-1},
$$

we obtain

$$
z^\top z=(x-m)^\top\Sigma^{-1}(x-m).
$$

Furthermore,

$$
\det(\Sigma)=\det(L)^2.
$$

Therefore,

$$
|\det L|=\det(\Sigma)^{1/2}.
$$

Substituting establishes Equation (3).

The expectation follows from

$$
\mathbb E[X]=m+L\mathbb E[Z]=m.
$$

The covariance follows from

$$
\mathrm{Cov}(X)=L\mathrm{Cov}(Z)L^\top=LL^\top=\Sigma.
$$

**Q.E.D.**

### Corollary 6.1 — Density Normalisation

$$
\int_{\mathbb R^D}f_X(x)\,dx=1.
$$

This follows directly from the invertible transformation of the normalised standard Gaussian density.

---

## 7. History-Dependent Log-Likelihood

For a generalised historical model,

$$
L_h(x)=(2\pi)^{-D/2}\det(\Sigma_h)^{-1/2}\exp\left[-\frac12(x-m_h)^\top\Sigma_h^{-1}(x-m_h)\right].
$$

### Theorem 7.1 — Complete Gaussian Log-Likelihood

$$
\log L_h(x)=-\frac D2\log(2\pi)-\frac12\log\det(\Sigma_h)-\frac12(x-m_h)^\top\Sigma_h^{-1}(x-m_h).
$$

**Equation (4).**

### Proof

Apply the logarithm to the Gaussian density.

Products become sums, powers become scalar multiples and the logarithm cancels the exponential.

The stated expression follows.

**Q.E.D.**

### Definition 7.1 — Generalised Squared Residual Distance

Define

$$
q_h(x)=(x-m_h)^\top\Sigma_h^{-1}(x-m_h).
$$

Then

$$
\log L_h(x)=-\frac D2\log(2\pi)-\frac12\log\det(\Sigma_h)-\frac12q_h(x).
$$

### Mathematical Interpretation

The generalised Gaussian likelihood contains two historically relevant components:

1. The Mahalanobis distance between the observation and candidate mean.
2. The logarithmic covariance determinant.

The determinant term accounts for the concentration or dispersion of the conditional Gaussian distribution.

It cannot generally be removed when covariance differs between histories.

---

## 8. Bayesian Posterior With Unequal Covariance

### Theorem 8.1 — Generalised Finite Bayesian Posterior

Under positive-definite history-dependent covariance,

$$
p_h(x)=\frac{\pi_h\det(\Sigma_h)^{-1/2}e^{-q_h(x)/2}}{\sum_{g=1}^{K}\pi_g\det(\Sigma_g)^{-1/2}e^{-q_g(x)/2}}.
$$

**Equation (5).**

### Proof

Bayes' theorem gives

$$
p_h(x)=\frac{\pi_hL_h(x)}{\sum_g\pi_gL_g(x)}.
$$

Substitute the complete Gaussian likelihood for every history.

The factor

$$
(2\pi)^{-D/2}
$$

is common to every historical candidate.

It therefore cancels from the numerator and denominator.

The remaining expression is Equation (5).

**Q.E.D.**

### Corollary 8.1 — Generalised Logarithmic Score

For positively supported histories, define

$$
z_h=\log\pi_h-\frac12\log\det(\Sigma_h)-\frac12q_h(x).
$$

Then

$$
p_h=\frac{e^{z_h}}{\sum_ge^{z_g}}.
$$

Unsupported histories receive negative-infinity scores.

### Corollary 8.2 — Stable Normalisation

The maximum-centred softmax construction from proof 14 remains mathematically valid:

$$
p_h=\frac{e^{z_h-z_\ast}}{\sum_ge^{z_g-z_\ast}},
$$

where

$$
z_\ast=\max_gz_g.
$$

### Important Numerical Qualification

The existing RBIA rational contrast fallback was developed for shared diagonal Gaussian covariance.

It does not automatically extend to arbitrary history-dependent covariance matrices and their determinant terms.

A generalised implementation would require independent numerical analysis.

---

## 9. Recovery of the Existing Shared-Covariance Framework

### Theorem 9.1 — Shared-Covariance Special Case

If

$$
\Sigma_h=\Sigma
$$

for every candidate history, then Equation (5) reduces to

$$
p_h(x)=\frac{\pi_he^{-q_h(x)/2}}{\sum_g\pi_ge^{-q_g(x)/2}}.
$$

### Proof

Under shared covariance,

$$
\det(\Sigma_h)^{-1/2}=\det(\Sigma)^{-1/2}
$$

for every h.

This positive factor is common to every historical weight.

It therefore cancels from the Bayesian normalisation.

**Q.E.D.**

### Corollary 9.1 — Shared Diagonal Covariance

If

$$
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2),
$$

then

$$
q_h(x)=\sum_{j=1}^{D}\frac{(x_j-m_{hj})^2}{\sigma_j^2}.
$$

This is precisely the ordinary RBIA likelihood geometry.

### Mathematical Conclusion

The current RBIA observation model is recovered as a special case of the more general Gaussian historical inference framework.

The generalisation is therefore mathematically consistent with the existing finite model.

---

## 10. Posterior Odds Under History-Dependent Covariance

Consider two positively supported histories a and b.

### Theorem 10.1 — Generalised Posterior Log-Odds

$$
\log\frac{p_a(x)}{p_b(x)}=\log\frac{\pi_a}{\pi_b}-\frac12\log\frac{\det(\Sigma_a)}{\det(\Sigma_b)}-\frac12[q_a(x)-q_b(x)].
$$

**Equation (6).**

### Proof

The posterior ratio is

$$
\frac{p_a}{p_b}=\frac{\pi_aL_a}{\pi_bL_b}.
$$

Substituting the generalised Gaussian likelihoods gives

$$
\frac{p_a}{p_b}=\frac{\pi_a}{\pi_b}\left(\frac{\det(\Sigma_b)}{\det(\Sigma_a)}\right)^{1/2}\exp\left[-\frac12(q_a-q_b)\right].
$$

Taking logarithms establishes Equation (6).

**Q.E.D.**

### Mathematical Interpretation

Posterior odds depend on:

- Relative historical prior probabilities.
- Relative covariance determinants.
- Relative Mahalanobis distances.

A historical candidate with greater uncertainty is not automatically favoured merely because its standardised residual distance is smaller.

The covariance determinant contributes a corresponding likelihood normalisation factor.

---

## 11. Quadratic Historical Decision Boundaries

Expand the generalised Gaussian quadratic form:

$$
q_h(x)=x^\top\Sigma_h^{-1}x-2m_h^\top\Sigma_h^{-1}x+m_h^\top\Sigma_h^{-1}m_h.
$$

### Theorem 11.1 — Quadratic Log-Odds Representation

The posterior log-odds between histories a and b can be expressed as

$$
\log\frac{p_a(x)}{p_b(x)}=x^\top A_{ab}x+b_{ab}^\top x+c_{ab},
$$

**Equation (7).**

where

$$
A_{ab}=\frac12(\Sigma_b^{-1}-\Sigma_a^{-1}),
$$

$$
b_{ab}=\Sigma_a^{-1}m_a-\Sigma_b^{-1}m_b,
$$

and

$$
c_{ab}=\log\frac{\pi_a}{\pi_b}-\frac12\log\frac{\det(\Sigma_a)}{\det(\Sigma_b)}-\frac12m_a^\top\Sigma_a^{-1}m_a+\frac12m_b^\top\Sigma_b^{-1}m_b.
$$

### Proof

Substitute the expanded expressions for q-a and q-b into Equation (6).

Collect all terms quadratic in x.

Their coefficient is

$$
\frac12(\Sigma_b^{-1}-\Sigma_a^{-1}).
$$

Collect all terms linear in x.

Their coefficient vector is

$$
\Sigma_a^{-1}m_a-\Sigma_b^{-1}m_b.
$$

The remaining terms are independent of x and form c-ab.

This establishes the quadratic representation.

**Q.E.D.**

### Corollary 11.1 — Pairwise Decision Boundary

The equal-posterior boundary satisfies

$$
x^\top A_{ab}x+b_{ab}^\top x+c_{ab}=0.
$$

It is a quadratic equation, potentially defining a degenerate or empty boundary.

### Corollary 11.2 — Shared-Covariance Reduction

When

$$
\Sigma_a=\Sigma_b,
$$

the quadratic coefficient vanishes:

$$
A_{ab}=0.
$$

The pairwise posterior log-odds become affine in x.

This recovers the linear decision-boundary result established in proof 07.

### Scientific Interpretation

Different uncertainty structures may produce nonlinear historical classification boundaries even when every conditional observation distribution is Gaussian.

---

## 12. Worked Example: Identical Means With Different Variances

Consider two historical hypotheses with equal prior probabilities.

Let

$$
X\mid H_1\sim\mathcal N(0,1)
$$

and

$$
X\mid H_2\sim\mathcal N(0,4).
$$

The means are identical.

The standard deviations are one and two respectively.

### 12.1 — Gaussian Likelihoods

$$
L_1(x)=\frac1{\sqrt{2\pi}}e^{-x^2/2},
$$

$$
L_2(x)=\frac1{2\sqrt{2\pi}}e^{-x^2/8}.
$$

### 12.2 — Posterior Odds

Because the prior probabilities are equal,

$$
\frac{p_1(x)}{p_2(x)}=\frac{L_1(x)}{L_2(x)}.
$$

Therefore,

$$
\frac{p_1(x)}{p_2(x)}=2e^{-3x^2/8}.
$$

### 12.3 — Equal-Posterior Boundary

Set the odds equal to one:

$$
2e^{-3x^2/8}=1.
$$

Taking logarithms,

$$
\log2-\frac38x^2=0.
$$

Thus,

$$
x^2=\frac83\log2.
$$

The decision boundaries are

$$
x=\pm\sqrt{\frac83\log2}.
$$

Numerically,

$$
x\approx\pm1.35956.
$$

### 12.4 — Posterior at the Common Mean

At x equal to zero,

$$
\frac{p_1(0)}{p_2(0)}=2.
$$

Consequently,

$$
p_1(0)=\frac23,\qquad p_2(0)=\frac13.
$$

### Interpretation

Observations close to the common mean favour the narrower distribution.

Sufficiently distant observations favour the broader distribution.

Although the historical means are identical, the conditional probability laws are different.

The current shared-covariance RBIA model cannot directly represent this distinction.

---

## 13. Generalised Gaussian Observational Equivalence

### Theorem 13.1 — Equality of Nondegenerate Gaussian Laws

Two Gaussian probability distributions

$$
P_a=\mathcal N_D(m_a,\Sigma_a)
$$

and

$$
P_b=\mathcal N_D(m_b,\Sigma_b)
$$

are identical if and only if

$$
m_a=m_b
$$

and

$$
\Sigma_a=\Sigma_b.
$$

**Equation (8).**

### Proof

Suppose the two probability laws are identical.

Identical probability laws possess identical expectations whenever those expectations exist.

Therefore,

$$
m_a=\mathbb E_{P_a}[X]=\mathbb E_{P_b}[X]=m_b.
$$

They also possess identical covariance matrices:

$$
\Sigma_a=\mathrm{Cov}_{P_a}(X)=\mathrm{Cov}_{P_b}(X)=\Sigma_b.
$$

Conversely, suppose their means and covariance matrices agree.

Substituting these identical parameters into the Gaussian density formula produces identical densities.

Therefore, the probability laws are identical.

**Q.E.D.**

### Corollary 13.1 — Mean Equality Is Not Sufficient

When history-dependent covariance is permitted,

$$
m_a=m_b
$$

does not by itself establish observational equivalence.

### Corollary 13.2 — Shared-Covariance Special Case

If the covariance matrices are known to be shared, equality of means is necessary and sufficient for Gaussian observational equivalence.

### Implementation Implication

The existing `equivalent_histories` diagnostic is appropriate for the current shared-covariance model.

A generalised diagnostic would also need to compare the relevant covariance matrices.

---

## 14. Relative Entropy Between General Gaussian Laws

Consider

$$
P_a=\mathcal N_D(m_a,\Sigma_a)
$$

and

$$
P_b=\mathcal N_D(m_b,\Sigma_b).
$$

### Theorem 14.1 — General Gaussian KL Divergence

$$
D_{\mathrm{KL}}(P_a\Vert P_b)=\frac12\left[\mathrm{tr}(\Sigma_b^{-1}\Sigma_a)+(m_b-m_a)^\top\Sigma_b^{-1}(m_b-m_a)-D+\log\frac{\det(\Sigma_b)}{\det(\Sigma_a)}\right].
$$

**Equation (9).**

### Proof

By definition,

$$
D_{\mathrm{KL}}(P_a\Vert P_b)=\mathbb E_{P_a}\left[\log\frac{f_a(X)}{f_b(X)}\right].
$$

Substitute the Gaussian logarithmic densities:

$$
\log\frac{f_a(X)}{f_b(X)}=\frac12\log\frac{\det(\Sigma_b)}{\det(\Sigma_a)}+\frac12(q_b(X)-q_a(X)).
$$

Under P-a,

$$
\mathbb E_{P_a}[q_a(X)]=D.
$$

To evaluate the other quadratic form, write

$$
X-m_b=(X-m_a)+(m_a-m_b).
$$

Expanding and taking expectations eliminates the cross-term because

$$
\mathbb E_{P_a}[X-m_a]=0.
$$

Using the identity

$$
\mathbb E[Y^\top AY]=\mathrm{tr}(A\mathrm{Cov}(Y))+\mathbb E[Y]^\top A\mathbb E[Y],
$$

we obtain

$$
\mathbb E_{P_a}[q_b(X)]=\mathrm{tr}(\Sigma_b^{-1}\Sigma_a)+(m_a-m_b)^\top\Sigma_b^{-1}(m_a-m_b).
$$

Substituting these expectations proves Equation (9).

**Q.E.D.**

### Corollary 14.1 — Shared-Covariance Reduction

When

$$
\Sigma_a=\Sigma_b=\Sigma,
$$

the determinant ratio equals one and

$$
\mathrm{tr}(\Sigma^{-1}\Sigma)=D.
$$

The divergence therefore reduces to

$$
D_{\mathrm{KL}}(P_a\Vert P_b)=\frac12(m_b-m_a)^\top\Sigma^{-1}(m_b-m_a).
$$

This recovers the shared-covariance distinguishability result from proof 10.

### Remark 14.1 — Asymmetry

Relative entropy generally satisfies

$$
D_{\mathrm{KL}}(P_a\Vert P_b)\neq D_{\mathrm{KL}}(P_b\Vert P_a).
$$

The generalised Gaussian divergence must not be interpreted as a symmetric distance metric.

---

# Part II — Correlated Measurements and Missing Information

---

## 15. Full Shared Covariance

The existing implementation uses

$$
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2).
$$

A general full covariance matrix permits off-diagonal entries:

$$
\Sigma_{ij}\neq0\qquad(i\neq j).
$$

The conditional correlation between features i and j is

$$
\rho_{ij}=\frac{\Sigma_{ij}}{\sqrt{\Sigma_{ii}\Sigma_{jj}}}.
$$

### Mathematical Interpretation

The diagonal entries describe individual feature variances.

The off-diagonal entries describe conditional relationships between measurement errors.

Ignoring nonzero off-diagonal covariance changes the statistical geometry of historical inference.

Under a joint Gaussian model, zero covariance between all distinct coordinates is equivalent to their mutual independence.

This equivalence need not hold for arbitrary non-Gaussian distributions.

---

## 16. Covariance-Aware Whitening

Let

$$
\Sigma=LL^\top
$$

be a Cholesky factorisation.

Define the whitened observation and mean by

$$
y=L^{-1}x
$$

and

$$
\mu_h=L^{-1}m_h.
$$

### Theorem 16.1 — Whitening of the Conditional Covariance

$$
\mathrm{Cov}(Y\mid H_h)=I_D.
$$

### Proof

The covariance transformation law gives

$$
\mathrm{Cov}(L^{-1}X\mid H_h)=L^{-1}\Sigma L^{-\top}.
$$

Substituting the Cholesky factorisation,

$$
L^{-1}LL^\top L^{-\top}=I_D.
$$

Therefore, the whitened conditional covariance is the identity.

**Q.E.D.**

### Corollary 16.1 — Whitened Residual Identity

$$
(x-m_h)^\top\Sigma^{-1}(x-m_h)=\|L^{-1}(x-m_h)\|_2^2.
$$

### Corollary 16.2 — Shared-Covariance Posterior Preservation

For complete observations, consistent whitening of observations and candidate means converts a full shared Gaussian covariance model into an identity-covariance Gaussian model without changing the exact posterior.

### Implementation Qualification

A complete-data, shared-full-covariance problem may be externally whitened before being supplied to the current RBIA interface.

However, covariance estimation, Cholesky factorisation and whitening must be performed externally.

This does not constitute native full-covariance support.

Furthermore, full whitening before handling missing coordinates generally mixes unavailable and available measurements.

Missing-data whitening must instead be constructed using the appropriate observed covariance submatrix.

---

## 17. Stable Covariance-Aware Likelihood Evaluation

A generalised implementation should avoid explicitly forming the covariance inverse whenever suitable factorisation-based methods are available.

Let

$$
\Sigma_h=L_h^{(c)}(L_h^{(c)})^\top
$$

denote a Cholesky factorisation.

The superscript distinguishes the matrix factor from the historical likelihood notation.

Define y-h by solving

$$
L_h^{(c)}y_h=x-m_h.
$$

### Theorem 17.1 — Factorised Quadratic Form

$$
q_h(x)=y_h^\top y_h.
$$

### Proof

The triangular system gives

$$
y_h=(L_h^{(c)})^{-1}(x-m_h).
$$

Consequently,

$$
y_h^\top y_h=(x-m_h)^\top(L_h^{(c)})^{-\top}(L_h^{(c)})^{-1}(x-m_h).
$$

The matrix product equals the covariance inverse.

Therefore, the expression equals q-h.

**Q.E.D.**

### Theorem 17.2 — Factorised Log-Determinant

Because the Cholesky factor has positive diagonal entries,

$$
\log\det(\Sigma_h)=2\sum_{j=1}^{D}\log L_{h,jj}^{(c)}.
$$

### Proof

The determinant of a triangular matrix is the product of its diagonal entries.

Also,

$$
\det(\Sigma_h)=\det(L_h^{(c)})^2.
$$

Taking logarithms gives the stated sum.

**Q.E.D.**

### Computational Significance

The generalised logarithmic likelihood can be evaluated using:

- A covariance factorisation.
- A triangular linear-system solution.
- A squared Euclidean norm.
- A sum of logarithmic diagonal entries.

These operations avoid unnecessary explicit matrix inversion.

### Complexity

For dense covariance matrices of dimension D:

- Cholesky factorisation requires O(D cubed) arithmetic operations.
- A triangular system with one right-hand side requires O(D squared) operations.
- Log-determinant evaluation after factorisation requires O(D) operations.

For complete data and fixed history-specific covariance matrices, factorisations may be computed once per historical candidate and reused.

A representative ordinary arithmetic bound is

$$
O(KD^3+NKD^2).
$$

For shared covariance, a single factorisation is sufficient.

With suitable preprocessing and complete observations, transformed means and observations may subsequently be compared using ordinary diagonal or identity-covariance inference.

Missingness patterns can require additional observed-submatrix factorisations.

These are theoretical complexity results for possible generalised algorithms, not current RBIA performance claims.

---

## 18. Equicorrelated Gaussian Measurements

Consider D measurement features with common variance sigma squared and common pairwise correlation rho.

Define

$$
\Sigma_\rho=\sigma^2[(1-\rho)I_D+\rho\mathbf{1}_D\mathbf{1}_D^\top].
$$

Assume D is at least two.

### Theorem 18.1 — Equicorrelation Eigenvalues

The covariance matrix has eigenvalue

$$
\sigma^2[1+(D-1)\rho]
$$

in the direction of the all-ones vector.

Every vector orthogonal to the all-ones vector has eigenvalue

$$
\sigma^2(1-\rho).
$$

### Proof

First consider the all-ones vector.

Because

$$
\mathbf{1}_D^\top\mathbf{1}_D=D,
$$

we obtain

$$
\Sigma_\rho\mathbf{1}_D=\sigma^2[(1-\rho)+D\rho]\mathbf{1}_D.
$$

Simplifying gives the first eigenvalue.

Now consider a vector v satisfying

$$
\mathbf{1}_D^\top v=0.
$$

Then

$$
\mathbf{1}_D\mathbf{1}_D^\top v=0.
$$

Consequently,

$$
\Sigma_\rho v=\sigma^2(1-\rho)v.
$$

This establishes the second eigenvalue with multiplicity D minus one.

**Q.E.D.**

### Corollary 18.1 — Positive-Definiteness Condition

The covariance is positive definite precisely when

$$
-\frac1{D-1}<\rho<1.
$$

### Proof

Both eigenvalues must be strictly positive.

The orthogonal-direction eigenvalue requires rho to be less than one.

The common-direction eigenvalue requires

$$
1+(D-1)\rho>0.
$$

Combining the inequalities proves the condition.

**Q.E.D.**

---

## 19. Correlation and Effective Historical Evidence

Suppose two historical means differ in the common measurement direction:

$$
m_a-m_b=\Delta\mathbf{1}_D.
$$

Use the equicorrelated covariance from Section 18.

### Theorem 19.1 — True Mahalanobis Separation

$$
d_{\mathrm{true}}^2=\frac{D\Delta^2}{\sigma^2[1+(D-1)\rho]}.
$$

**Equation (10).**

### Proof

The all-ones vector is an eigenvector of Sigma-rho with eigenvalue

$$
\sigma^2[1+(D-1)\rho].
$$

Its corresponding inverse-covariance eigenvalue is the reciprocal.

Therefore,

$$
\Sigma_\rho^{-1}\mathbf{1}_D=\frac{\mathbf{1}_D}{\sigma^2[1+(D-1)\rho]}.
$$

The squared Mahalanobis separation is

$$
d_{\mathrm{true}}^2=\Delta^2\mathbf{1}_D^\top\Sigma_\rho^{-1}\mathbf{1}_D.
$$

Substitution gives

$$
d_{\mathrm{true}}^2=\frac{\Delta^2D}{\sigma^2[1+(D-1)\rho]}.
$$

**Q.E.D.**

### Corollary 19.1 — Incorrect Independence Assumption

If the same measurements are incorrectly modelled using

$$
\Sigma_{\mathrm{ind}}=\sigma^2I_D,
$$

the assumed squared separation is

$$
d_{\mathrm{ind}}^2=\frac{D\Delta^2}{\sigma^2}.
$$

For nonzero Delta, their ratio is

$$
\frac{d_{\mathrm{ind}}^2}{d_{\mathrm{true}}^2}=1+(D-1)\rho.
$$

**Equation (11).**

### Corollary 19.2 — Effective Independent Feature Count

For this particular common-direction model, define

$$
D_{\mathrm{eff}}=\frac D{1+(D-1)\rho}.
$$

Then

$$
d_{\mathrm{true}}^2=\frac{D_{\mathrm{eff}}\Delta^2}{\sigma^2}.
$$

### Corollary 19.3 — Strong Positive Correlation

For fixed D,

$$
\lim_{\rho\to1^-}D_{\mathrm{eff}}=1.
$$

The D measurements approach the historical evidence of one common-direction measurement.

### Corollary 19.4 — Increasing Correlated Feature Count

For fixed positive rho,

$$
\lim_{D\to\infty}D_{\mathrm{eff}}=\frac1\rho.
$$

### Scientific Interpretation

Repeated or strongly correlated measurement features cannot automatically be treated as independent historical evidence.

Ignoring positive correlation in this common-signal direction exaggerates the assumed squared separation.

This provides a concrete mathematical mechanism for posterior overconfidence.

### Important Scope

The effective feature-count expression is specific to the equicorrelation structure and common mean-difference direction.

It is not a universal correction factor for arbitrary correlated measurements.

---

## 20. Posterior Overconfidence Under Ignored Correlation

Consider two equally probable histories whose mean difference lies in the common direction:

$$
m_a-m_b=\Delta\mathbf{1}_D.
$$

Define their midpoint by

$$
\bar m=\frac{m_a+m_b}{2}.
$$

Under shared covariance, the true log-likelihood ratio is

$$
\ell_{\mathrm{true}}(x)=(m_a-m_b)^\top\Sigma_\rho^{-1}(x-\bar m).
$$

Under an incorrectly independent model,

$$
\ell_{\mathrm{ind}}(x)=\frac{\Delta}{\sigma^2}\mathbf{1}_D^\top(x-\bar m).
$$

### Theorem 20.1 — Log-Odds Inflation

$$
\ell_{\mathrm{ind}}(x)=[1+(D-1)\rho]\ell_{\mathrm{true}}(x).
$$

**Equation (12).**

### Proof

Since the inverse covariance is symmetric and the all-ones vector is its eigenvector,

$$
\mathbf{1}_D^\top\Sigma_\rho^{-1}=\frac{\mathbf{1}_D^\top}{\sigma^2[1+(D-1)\rho]}.
$$

Substitute into the true log-likelihood ratio:

$$
\ell_{\mathrm{true}}(x)=\frac{\Delta\mathbf{1}_D^\top(x-\bar m)}{\sigma^2[1+(D-1)\rho]}.
$$

Comparing this with the independence-model expression establishes Equation (12).

**Q.E.D.**

### Corollary 20.1 — Posterior Extremity

For positive rho, D at least two and equal prior probabilities, the incorrectly independent model produces a posterior farther from one-half whenever the true log-likelihood ratio is nonzero.

### Proof

Define

$$
c=1+(D-1)\rho>1.
$$

The binary posterior function is

$$
g(z)=\frac1{1+e^{-z}}.
$$

It is strictly increasing.

If z is positive, then

$$
g(cz)>g(z)>\frac12.
$$

If z is negative, then

$$
g(cz)<g(z)<\frac12.
$$

Thus multiplying nonzero log-odds by c increases the distance of the posterior from one-half.

**Q.E.D.**

### Remark 20.1 — Equal Decision Boundary Does Not Imply Calibration

In this particular equal-prior model, multiplying the log-likelihood ratio by a positive constant preserves its sign.

Therefore, the two models can produce identical binary classifications while assigning substantially different probabilities.

Classification accuracy alone is insufficient to establish probability calibration.

### Remark 20.2 — Unequal Priors

When prior log-odds are nonzero, the likelihood-ratio inflation can also change the location of the posterior decision boundary.

### Remark 20.3 — Other Correlation Directions

For mean differences orthogonal to the common direction, the relevant covariance eigenvalue is

$$
\sigma^2(1-\rho).
$$

Positive correlation can then increase rather than decrease true Mahalanobis separation relative to a diagonal approximation.

Ignoring correlation is therefore not universally equivalent to overconfidence.

The direction of the mean difference and the full covariance geometry matter.

---

## 21. Relationship to the Existing Empirical Audit

The repository's external empirical audit reports results from three public datasets.

The reported results distinguish classification accuracy from probabilistic predictive quality.

In particular, the complete-data Wisconsin diagnostic breast cancer benchmark produced:

- RBIA classification accuracy of 0.9420.
- RBIA log loss of 0.6978.
- Logistic regression log loss of 0.0801.
- Prior-baseline log loss of 0.6603.

These figures demonstrate that high classification accuracy can coexist with poor probabilistic performance.

The existing audit identifies ignored conditional correlation as a possible contributor to overconfident errors.

The mathematical results in Sections 18–20 establish a specific mechanism through which ignored correlation can exaggerate historical likelihood evidence.

They do not establish that this mechanism is the sole explanation for the empirical results.

Other forms of distributional misspecification may also contribute.

### Validation Scope

The empirical datasets do not validate:

- Exponential historical decay.
- Continuous event-age reconstruction.
- Discovery of previously unknown events.
- Historical causation.
- Universal superiority over alternative statistical methods.

The medical dataset is a computational benchmark, not clinical validation.

See [External empirical audit](../empirical.md) for the complete protocol and its limitations.

---

## 22. Gaussian Missing-Data Marginalisation With Full Covariance

Partition the observable random vector into available and unavailable components:

$$
X=\begin{pmatrix}X_O\\X_U\end{pmatrix}.
$$

Partition the mean accordingly:

$$
m_h=\begin{pmatrix}m_{h,O}\\m_{h,U}\end{pmatrix}.
$$

The covariance has block form

$$
\Sigma_h=\begin{pmatrix}\Sigma_{h,OO}&\Sigma_{h,OU}\\\Sigma_{h,UO}&\Sigma_{h,UU}\end{pmatrix}.
$$

### Theorem 22.1 — Gaussian Marginal Law

The available measurement subvector satisfies

$$
X_O\mid H_h\sim\mathcal N_d(m_{h,O},\Sigma_{h,OO}).
$$

**Equation (13).**

### Proof

Let P-O be the coordinate-selection matrix that extracts the observed features.

Then

$$
X_O=P_OX.
$$

A linear transformation of a Gaussian random vector is Gaussian.

Its expectation is

$$
\mathbb E[X_O\mid H_h]=P_Om_h=m_{h,O}.
$$

Its covariance is

$$
\mathrm{Cov}(X_O\mid H_h)=P_O\Sigma_hP_O^\top=\Sigma_{h,OO}.
$$

Therefore, its Gaussian parameters are precisely the observed mean subvector and the observed covariance principal submatrix.

**Q.E.D.**

### Corollary 22.1 — Positive Definiteness of the Observed Submatrix

For a nonempty observed-feature set, every principal submatrix of a positive-definite covariance matrix is positive definite.

### Proof

Let v be a nonzero vector in the observed coordinate space.

Embed it into the complete coordinate space by defining

$$
w=P_O^\top v.
$$

Because the selection matrix uses distinct coordinates, w is nonzero.

Then

$$
v^\top\Sigma_{h,OO}v=w^\top\Sigma_hw>0.
$$

Thus the observed principal submatrix is positive definite.

**Q.E.D.**

### Corollary 22.2 — Generalised Observed-Data Likelihood

$$
L_h(x_O)=(2\pi)^{-d/2}\det(\Sigma_{h,OO})^{-1/2}\exp\left[-\frac12(x_O-m_{h,O})^\top\Sigma_{h,OO}^{-1}(x_O-m_{h,O})\right].
$$

### Boundary Case

When no measurements are available, the observation marginal likelihood is one.

Under an ignorable missingness mechanism,

$$
P(H_h\mid X_O)=\pi_h.
$$

When missingness itself contains historical information, this conclusion requires modification.

---

## 23. Marginal Covariance Is Not a Precision Submatrix

Define the complete precision matrix by

$$
\Omega=\Sigma^{-1}.
$$

A common mathematical error is to obtain the observed marginal precision by simply selecting the observed block of the complete precision matrix.

In general,

$$
(\Sigma_{OO})^{-1}\neq(\Sigma^{-1})_{OO}.
$$

### Theorem 23.1 — Observed Precision Block Identity

If both observed and unavailable coordinate sets are nonempty,

$$
(\Sigma^{-1})_{OO}=(\Sigma_{OO}-\Sigma_{OU}\Sigma_{UU}^{-1}\Sigma_{UO})^{-1}.
$$

### Proof

To determine the observed block of the inverse, solve

$$
\Sigma\begin{pmatrix}Y\\Z\end{pmatrix}=\begin{pmatrix}I\\0\end{pmatrix}.
$$

The block equations are

$$
\Sigma_{OO}Y+\Sigma_{OU}Z=I
$$

and

$$
\Sigma_{UO}Y+\Sigma_{UU}Z=0.
$$

The second equation gives

$$
Z=-\Sigma_{UU}^{-1}\Sigma_{UO}Y.
$$

Substituting into the first equation,

$$
(\Sigma_{OO}-\Sigma_{OU}\Sigma_{UU}^{-1}\Sigma_{UO})Y=I.
$$

Therefore,

$$
Y=(\Sigma_{OO}-\Sigma_{OU}\Sigma_{UU}^{-1}\Sigma_{UO})^{-1}.
$$

By construction, Y is the observed principal block of the inverse covariance.

**Q.E.D.**

### Mathematical Interpretation

Marginalising unavailable coordinates differs from conditioning on their values.

The Schur complement appearing in the precision-block expression is associated with conditional covariance.

The correct observed-data Gaussian likelihood uses

$$
\Sigma_{OO}
$$

before inversion.

### Implementation Consequence

A future full-covariance extension must select the observed covariance submatrix rather than simply select elements of the complete precision matrix.

---

## 24. Conditional Prediction of Unavailable Measurements

Although unavailable measurements should be marginalised when calculating the observed-data likelihood, a general Gaussian model can also predict them conditionally.

### Theorem 24.1 — Conditional Gaussian Distribution

For a fixed history h and nonempty observed-feature set,

$$
X_U\mid X_O=x_O,H_h\sim\mathcal N(\mu_{h,U\mid O},\Sigma_{h,U\mid O}),
$$

where

$$
\mu_{h,U\mid O}=m_{h,U}+\Sigma_{h,UO}\Sigma_{h,OO}^{-1}(x_O-m_{h,O})
$$

and

$$
\Sigma_{h,U\mid O}=\Sigma_{h,UU}-\Sigma_{h,UO}\Sigma_{h,OO}^{-1}\Sigma_{h,OU}.
$$

**Equation (14).**

### Proof

Suppress the historical index temporarily.

Define

$$
A=\Sigma_{UO}\Sigma_{OO}^{-1}.
$$

Construct the residual random vector

$$
V=X_U-m_U-A(X_O-m_O).
$$

Its expectation is zero.

Its cross-covariance with X-O is

$$
\mathrm{Cov}(V,X_O)=\Sigma_{UO}-A\Sigma_{OO}.
$$

Substituting A gives

$$
\mathrm{Cov}(V,X_O)=0.
$$

Because V and X-O are jointly Gaussian, zero cross-covariance implies independence.

The covariance of V is

$$
\mathrm{Cov}(V)=\Sigma_{UU}-A\Sigma_{OU}-\Sigma_{UO}A^\top+A\Sigma_{OO}A^\top.
$$

Substitution and simplification give

$$
\mathrm{Cov}(V)=\Sigma_{UU}-\Sigma_{UO}\Sigma_{OO}^{-1}\Sigma_{OU}.
$$

Finally,

$$
X_U=m_U+A(X_O-m_O)+V.
$$

Conditioning on X-O replaces that random vector by its realised value.

The independent residual V retains its Gaussian distribution.

This establishes the conditional mean and covariance.

**Q.E.D.**

### Corollary 24.1 — Conditional Covariance Reduction

$$
\Sigma_{U\mid O}\preceq\Sigma_{UU}.
$$

### Proof

The removed matrix is

$$
\Sigma_{UO}\Sigma_{OO}^{-1}\Sigma_{OU}.
$$

For every compatible vector v,

$$
v^\top\Sigma_{UO}\Sigma_{OO}^{-1}\Sigma_{OU}v\geq0
$$

because the inverse covariance is positive definite.

The removed matrix is therefore positive semidefinite.

**Q.E.D.**

### Scientific Interpretation

Observations can reduce uncertainty concerning correlated unavailable measurements.

However, predicted unavailable values are not additional independent evidence.

Treating imputed values as newly observed independent measurements can double-count information.

---

## 25. Posterior Predictive Distribution of Unavailable Features

When historical identity is uncertain, conditional prediction must also account for posterior historical uncertainty.

### Theorem 25.1 — Historical Mixture Prediction

Under ignorable missingness,

$$
f(x_U\mid x_O)=\sum_{h=1}^{K}p_h(x_O)f(x_U\mid x_O,H_h).
$$

### Proof

Apply the conditional law of total probability over the finite historical space.

Each conditional predictive component is weighted by the posterior probability of its history.

**Q.E.D.**

### Corollary 25.1 — Predictive Mean

$$
\mathbb E[X_U\mid x_O]=\sum_hp_h(x_O)\mu_{h,U\mid O}.
$$

### Corollary 25.2 — Predictive Covariance

Let

$$
\bar\mu_U=\sum_hp_h(x_O)\mu_{h,U\mid O}.
$$

Then

$$
\mathrm{Cov}(X_U\mid x_O)=\sum_hp_h\Sigma_{h,U\mid O}+\sum_hp_h(\mu_{h,U\mid O}-\bar\mu_U)(\mu_{h,U\mid O}-\bar\mu_U)^\top.
$$

### Proof

Apply the conditional law of total covariance:

$$
\mathrm{Cov}(X_U\mid x_O)=\mathbb E[\mathrm{Cov}(X_U\mid H,x_O)\mid x_O]+\mathrm{Cov}(\mathbb E[X_U\mid H,x_O]\mid x_O).
$$

Substituting the finite posterior historical probabilities gives the stated expression.

**Q.E.D.**

### Interpretation

Predictive uncertainty contains:

1. Within-history conditional measurement uncertainty.
2. Between-history uncertainty in the predicted feature values.

The complete predictive distribution is generally a Gaussian mixture rather than one Gaussian distribution.

### Implementation Status

Posterior predictive imputation is not a dedicated public feature of RBIA v0.1.3.

---

# Part III — Parameter Uncertainty and Hierarchical Inference

---

## 26. Uncertain Historical Forward Parameters

The existing forward operator uses supplied historical parameters:

$$
m_{hj}=b_j+\sum_es_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

A more general model allows some or all of these quantities to be uncertain.

Collect the uncertain parameters into a vector theta.

Define the historical forward map by

$$
m_h(\theta)=G(H_h,\theta).
$$

Possible uncertain parameters include:

- Baseline feature values.
- Event signatures.
- Event strengths.
- Event decay rates.
- Historical event ages.
- Measurement standard deviations.
- Measurement covariance.
- Instrument calibration parameters.

For each history, assign a conditional parameter distribution

$$
\mu_h(d\theta)=P(\theta\in d\theta\mid H_h).
$$

This distribution must represent the scientific uncertainty concerning the supplied historical model.

---

## 27. Parameter-Marginalised Historical Likelihood

### Theorem 27.1 — Marginal Likelihood Over Uncertain Parameters

Suppose the conditional observation density is

$$
f(x_O\mid H_h,\theta).
$$

The marginal historical likelihood is

$$
L_h(x_O)=\int_\Theta f(x_O\mid H_h,\theta)\mu_h(d\theta).
$$

**Equation (15).**

### Proof

The conditional joint distribution of the uncertain parameters and observed measurements can be constructed from the parameter probability measure and the observation probability kernel.

For any measurable observation region A,

$$
P(X_O\in A\mid H_h)=\int_\Theta P(X_O\in A\mid H_h,\theta)\mu_h(d\theta).
$$

Because the conditional observation distribution has a density,

$$
P(X_O\in A\mid H_h,\theta)=\int_A f(x_O\mid H_h,\theta)\,dx_O.
$$

Substitution gives

$$
P(X_O\in A\mid H_h)=\int_\Theta\int_Af(x_O\mid H_h,\theta)\,dx_O\,\mu_h(d\theta).
$$

The integrand is nonnegative.

Tonelli's theorem therefore permits interchanging the integrals:

$$
P(X_O\in A\mid H_h)=\int_A\left[\int_\Theta f(x_O\mid H_h,\theta)\mu_h(d\theta)\right]dx_O.
$$

The bracketed quantity is the marginal historical density.

This establishes Equation (15).

**Q.E.D.**

### Corollary 27.1 — Parameter Density Form

If the parameter measure possesses a density

$$
\rho_h(\theta),
$$

then

$$
L_h(x_O)=\int_\Theta f(x_O\mid H_h,\theta)\rho_h(\theta)\,d\theta.
$$

### Corollary 27.2 — Marginal Density Normalisation

$$
\int L_h(x_O)\,dx_O=1.
$$

### Proof

Apply Tonelli's theorem and the conditional density normalisation:

$$
\int L_h(x_O)\,dx_O=\int_\Theta\left[\int f(x_O\mid H_h,\theta)\,dx_O\right]\mu_h(d\theta).
$$

The inner integral equals one.

The parameter probability measure also has total mass one.

Therefore, the marginal density is normalised.

**Q.E.D.**

### Remark 27.1 — Pointwise Finiteness

Marginal density normalisation establishes finiteness almost everywhere.

It does not automatically guarantee that every particular realised observation has a finite marginal density.

A pointwise posterior calculation requires a finite positive normalising value at the realised observation.

---

## 28. Historical Posterior Under Parameter Uncertainty

### Theorem 28.1 — Parameter-Marginalised Bayes Formula

Whenever the normalisation denominator is positive and finite,

$$
P(H_h\mid x_O)=\frac{\pi_h\int_\Theta f(x_O\mid H_h,\theta)\mu_h(d\theta)}{\sum_g\pi_g\int_\Theta f(x_O\mid H_g,\theta)\mu_g(d\theta)}.
$$

**Equation (16).**

### Proof

By Theorem 27.1, the conditional observation density for each history is its parameter-marginalised likelihood.

Substituting those likelihoods into the finite Bayesian posterior formula proves the result.

**Q.E.D.**

### Corollary 28.1 — Deterministic Parameter Recovery

Suppose each parameter measure is concentrated at a known value theta-h:

$$
\mu_h=\delta_{\theta_h},
$$

where delta denotes a Dirac probability measure.

Then

$$
\int_\Theta f(x_O\mid H_h,\theta)\delta_{\theta_h}(d\theta)=f(x_O\mid H_h,\theta_h).
$$

Thus the fixed-parameter historical likelihood is recovered.

### Mathematical Conclusion

The current fixed-parameter RBIA framework is a special case of the parameter-marginalised framework in which the relevant parameter uncertainty is represented by point masses.

---

## 29. Joint Hierarchical Bayesian Posterior

A hierarchical historical model can be constructed using

$$
H\sim\pi,
$$

$$
\theta\mid H_h\sim\mu_h,
$$

and

$$
X\mid H_h,\theta\sim P_{h,\theta}.
$$

### Theorem 29.1 — Joint Posterior Measure

For a measurable parameter region A,

$$
P(H=H_h,\theta\in A\mid x)=\frac{\pi_h\int_Af(x\mid H_h,\theta)\mu_h(d\theta)}{Z(x)},
$$

where

$$
Z(x)=\sum_g\pi_g\int_\Theta f(x\mid H_g,\theta)\mu_g(d\theta).
$$

### Proof

The joint prior probability kernel assigns history h probability pi-h and conditional parameter measure mu-h.

Multiplying by the conditional observation density produces the joint unnormalised posterior measure.

Integrating over all histories and all parameter values gives Z(x).

Dividing by this positive finite quantity normalises the joint posterior.

The result follows from Bayes' theorem for probability measures.

**Q.E.D.**

### Corollary 29.1 — Marginal Historical Posterior

Choosing A equal to Theta recovers Equation (16).

### Corollary 29.2 — Conditional Parameter Posterior

For a history with positive marginal posterior probability,

$$
P(\theta\in A\mid H_h,x)=\frac{\int_Af(x\mid H_h,\theta)\mu_h(d\theta)}{\int_\Theta f(x\mid H_h,\theta)\mu_h(d\theta)}.
$$

### Mathematical Interpretation

A generalised framework can jointly describe uncertainty concerning:

- Which historical configuration occurred.
- The parameter values associated with that configuration.
- The predicted observable consequences.

The current implementation does not perform this joint inference automatically.

---

## 30. Calibration-Conditioned Historical Inference

Let C denote independently obtained calibration information.

Assume that the calibration data and target observation are conditionally independent given history and model parameters:

$$
X\perp C\mid(H,\theta).
$$

### Theorem 30.1 — Calibration-Conditioned Marginal Likelihood

$$
f(x\mid H_h,C)=\int_\Theta f(x\mid H_h,\theta)\mu_h(d\theta\mid C).
$$

### Proof

Condition on the uncertain parameters:

$$
f(x\mid H_h,C)=\int_\Theta f(x\mid H_h,\theta,C)\mu_h(d\theta\mid C).
$$

The stated conditional independence assumption implies

$$
f(x\mid H_h,\theta,C)=f(x\mid H_h,\theta).
$$

Substitution establishes the result.

**Q.E.D.**

### Corollary 30.1 — Calibration-Conditioned Historical Posterior

$$
P(H_h\mid x,C)=\frac{P(H_h\mid C)f(x\mid H_h,C)}{\sum_gP(H_g\mid C)f(x\mid H_g,C)}.
$$

### Remark 30.1 — Calibration May Alter the Historical Prior

If calibration information contains evidence about historical identity, then

$$
P(H_h\mid C)
$$

need not equal the original historical prior.

### Remark 30.2 — Avoidance of Evidence Double-Counting

Calibration information and target observations must enter the joint probability model consistently.

Using the same observation to estimate a parameter distribution and then treating that observation as entirely new independent evidence can produce an incorrect posterior.

### Scientific Interpretation

Reliable event signatures and decay parameters should ideally be established through independent calibration or a correctly specified joint inference model.

Parameter learning and historical reconstruction are related but distinct statistical tasks.

---

## 31. Shared Parameter Uncertainty Across Multiple Observations

Suppose several observations share one uncertain parameter vector.

Conditional on H and theta, assume the observations are independent:

$$
f(x_1,\ldots,x_N\mid H_h,\theta)=\prod_{i=1}^{N}f(x_i\mid H_h,\theta).
$$

### Theorem 31.1 — Joint Marginal Likelihood With Shared Parameters

$$
f(x_1,\ldots,x_N\mid H_h)=\int_\Theta\prod_{i=1}^{N}f(x_i\mid H_h,\theta)\mu_h(d\theta).
$$

### Proof

Apply parameter marginalisation to the complete joint conditional likelihood.

The common uncertain parameter is integrated once over the joint product.

**Q.E.D.**

### Important Distinction

In general,

$$
\int_\Theta\prod_if(x_i\mid H_h,\theta)\mu_h(d\theta)\neq\prod_i\int_\Theta f(x_i\mid H_h,\theta)\mu_h(d\theta).
$$

The expression on the right corresponds to a different model in which parameter uncertainty is independently averaged for each observation.

### Worked Counterexample

Suppose

$$
X_i=\theta+\epsilon_i,
$$

where

$$
\theta\sim\mathcal N(0,\tau^2)
$$

and the independent measurement errors satisfy

$$
\epsilon_i\sim\mathcal N(0,\sigma^2).
$$

Assume theta is independent of all measurement errors.

For two distinct observations,

$$
\mathrm{Cov}(X_i,X_j)=\mathrm{Var}(\theta)=\tau^2.
$$

Thus the observations are generally dependent after theta is marginalised.

### Mathematical Interpretation

Conditional independence given shared uncertain parameters does not imply marginal independence.

A generalised hierarchical implementation must distinguish shared uncertainty from independently varying uncertainty.

RBIA's existing observation-row batching must not be confused with hierarchical joint posterior inference.

---

## 32. Total Expectation Under Parameter Uncertainty

Suppose

$$
X\mid H_h,\theta\sim\mathcal N(m_h(\theta),\Sigma_h(\theta)).
$$

Assume the relevant moments exist.

### Theorem 32.1 — Parameter-Marginalised Mean

$$
\mathbb E[X\mid H_h]=\mathbb E_{\theta\mid H_h}[m_h(\theta)].
$$

### Proof

By the law of total expectation,

$$
\mathbb E[X\mid H_h]=\mathbb E[\mathbb E[X\mid H_h,\theta]\mid H_h].
$$

The inner expectation equals m-h of theta.

Substitution gives the result.

**Q.E.D.**

### Theorem 32.2 — Parameter-Marginalised Covariance

$$
\mathrm{Cov}(X\mid H_h)=\mathbb E_{\theta\mid H_h}[\Sigma_h(\theta)]+\mathrm{Cov}_{\theta\mid H_h}(m_h(\theta)).
$$

**Equation (17).**

### Proof

Define the conditional marginal mean by

$$
\bar m_h=\mathbb E[m_h(\theta)\mid H_h].
$$

Decompose the measurement deviation:

$$
X-\bar m_h=[X-m_h(\theta)]+[m_h(\theta)-\bar m_h].
$$

Expand its outer product and take conditional expectation over theta and X.

The cross-terms vanish because

$$
\mathbb E[X-m_h(\theta)\mid H_h,\theta]=0.
$$

The first remaining term is the expected conditional measurement covariance.

The second remaining term is the covariance of the uncertain conditional mean.

Their sum establishes Equation (17).

**Q.E.D.**

### Scientific Interpretation

Measurement uncertainty and uncertain historical forward parameters contribute separately to the marginal observable covariance.

Treating the forward parameters as perfectly known can omit a significant component of uncertainty.

Even when the conditional measurement covariance is diagonal, parameter uncertainty can induce correlated marginal measurements.

---

## 33. Exact Gaussian Propagation Through an Affine Forward Model

Suppose the uncertain parameter vector satisfies

$$
\theta\mid H_h\sim\mathcal N(\mu_{\theta,h},V_{\theta,h}).
$$

Let the historical forward map be affine:

$$
m_h(\theta)=c_h+B_h\theta.
$$

Let independent Gaussian measurement noise satisfy

$$
\epsilon_h\sim\mathcal N(0,\Sigma_h).
$$

The observation is

$$
X=c_h+B_h\theta+\epsilon_h.
$$

### Theorem 33.1 — Exact Marginal Gaussian Observation Model

$$
X\mid H_h\sim\mathcal N(c_h+B_h\mu_{\theta,h},\Sigma_h+B_hV_{\theta,h}B_h^\top).
$$

**Equation (18).**

### Proof

An affine transformation of a Gaussian random vector is Gaussian.

Therefore,

$$
B_h\theta\sim\mathcal N(B_h\mu_{\theta,h},B_hV_{\theta,h}B_h^\top).
$$

The independent sum of Gaussian random vectors is Gaussian.

The resulting expectation is

$$
\mathbb E[X\mid H_h]=c_h+B_h\mu_{\theta,h}.
$$

Independence implies that the covariance matrices add:

$$
\mathrm{Cov}(X\mid H_h)=B_hV_{\theta,h}B_h^\top+\Sigma_h.
$$

This establishes the complete marginal Gaussian law.

**Q.E.D.**

### Corollary 33.1 — Positive Definiteness Preservation

If Sigma-h is positive definite and V-theta-h is positive semidefinite, then

$$
\Sigma_h+B_hV_{\theta,h}B_h^\top
$$

is positive definite.

### Proof

For every nonzero v,

$$
v^\top\Sigma_hv>0.
$$

Also,

$$
v^\top B_hV_{\theta,h}B_h^\top v\geq0.
$$

Their sum is strictly positive.

**Q.E.D.**

### Corollary 33.2 — History-Dependent Effective Covariance

Different uncertainty-propagation matrices or parameter covariance matrices can produce different marginal covariances between historical candidates.

This motivates the history-dependent Gaussian extension developed in Part I.

---

## 34. Nonlinear Forward Models and Local Uncertainty Propagation

Exponential historical imprint dynamics are nonlinear in event age and decay rate.

Exact Gaussian uncertainty propagation is therefore not generally available.

Let the forward map

$$
m_h(\theta)
$$

be differentiable near a reference parameter vector theta-zero.

Define its Jacobian by

$$
J_h=\left.\frac{\partial m_h}{\partial\theta^\top}\right|_{\theta=\theta_0}.
$$

The first-order approximation is

$$
m_h(\theta)\approx m_h(\theta_0)+J_h(\theta-\theta_0).
$$

### Proposition 34.1 — First-Order Covariance Approximation

If the parameter covariance is V-theta and the measurement covariance is fixed,

$$
\mathrm{Cov}(X\mid H_h)\approx\Sigma_h+J_hV_\theta J_h^\top.
$$

**Equation (19).**

### Derivation

Replace the nonlinear forward map by its local affine approximation.

The covariance of the linearised parameter contribution is

$$
\mathrm{Cov}(J_h(\theta-\theta_0))=J_hV_\theta J_h^\top.
$$

Adding the independent measurement covariance gives the approximation.

### Remark 34.1 — Approximation Status

Equation (19) is exact for an affine forward map.

For a nonlinear forward map, it is a local approximation.

Its quality depends on the magnitude and structure of parameter uncertainty and the higher-order derivatives of the forward operator.

### Mathematical Interpretation

Uncertainty in one historical parameter can affect several measurement features simultaneously.

The resulting matrix

$$
J_hV_\theta J_h^\top
$$

can contain nonzero off-diagonal entries.

A diagonal conditional measurement model therefore need not imply diagonal marginal historical uncertainty.

---

## 35. Derivatives of the Exponential Forward Operator

For

$$
m_{hj}=b_j+\sum_es_{he}a_{ej}e^{-\lambda_et_{he}},
$$

the relevant derivatives are as follows.

### 35.1 — Baseline Derivative

$$
\frac{\partial m_{hj}}{\partial b_k}=\delta_{jk}.
$$

### 35.2 — Event Strength Derivative

$$
\frac{\partial m_{hj}}{\partial s_{he}}=a_{ej}e^{-\lambda_et_{he}}.
$$

### 35.3 — Event Age Derivative

$$
\frac{\partial m_{hj}}{\partial t_{he}}=-\lambda_es_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

### 35.4 — Decay-Rate Derivative

$$
\frac{\partial m_{hj}}{\partial\lambda_e}=-t_{he}s_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

### 35.5 — Signature Derivative

$$
\frac{\partial m_{hj}}{\partial a_{ek}}=\delta_{jk}s_{he}e^{-\lambda_et_{he}}.
$$

These follow from linearity and differentiation of the exponential function.

They provide the Jacobian components required for local uncertainty propagation.

### Remark 35.1 — Boundary Constraints

Ages, strengths and decay rates are nonnegative.

Local Gaussian approximations to uncertain parameters can assign probability outside their physically admissible ranges.

Constrained parameter distributions or suitable transformations may therefore be necessary.

---

## 36. Nonlinear Approximation Error

Suppose the forward map is twice continuously differentiable in a convex neighbourhood containing theta-zero and theta.

Assume its second derivative, viewed as a bilinear map, satisfies

$$
\|D^2m_h(\vartheta)[u,v]\|_2\leq L\|u\|_2\|v\|_2
$$

throughout that neighbourhood.

### Theorem 36.1 — First-Order Forward Remainder Bound

$$
\|m_h(\theta)-m_h(\theta_0)-J_h(\theta-\theta_0)\|_2\leq\frac L2\|\theta-\theta_0\|_2^2.
$$

**Equation (20).**

### Proof

Let

$$
v=\theta-\theta_0.
$$

Define the one-dimensional vector-valued function

$$
g(r)=m_h(\theta_0+rv)
$$

for r between zero and one.

Taylor's theorem with integral remainder gives

$$
g(1)=g(0)+g'(0)+\int_0^1(1-r)g''(r)\,dr.
$$

The first derivative at zero is

$$
g'(0)=J_hv.
$$

The second derivative satisfies

$$
g''(r)=D^2m_h(\theta_0+rv)[v,v].
$$

Using the assumed derivative bound,

$$
\|g''(r)\|_2\leq L\|v\|_2^2.
$$

Therefore, the norm of the remainder is bounded by

$$
L\|v\|_2^2\int_0^1(1-r)\,dr.
$$

The integral equals one-half.

This proves Equation (20).

**Q.E.D.**

### Corollary 36.1 — Expected Mean Approximation Error

Suppose the parameter distribution is supported within the stated neighbourhood and

$$
\theta_0=\mathbb E[\theta].
$$

If the second moment is finite, then

$$
\|\mathbb E[m_h(\theta)]-m_h(\theta_0)\|_2\leq\frac L2\mathbb E[\|\theta-\theta_0\|_2^2].
$$

### Interpretation

Evaluating the forward model only at the mean parameter value is not generally equivalent to averaging the forward model over uncertain parameters.

The discrepancy depends on forward-model curvature and parameter dispersion.

---

## 37. Exact Uncertainty Propagation for a Random Event Age

Consider one event with known decay rate lambda and uncertain nonnegative age T.

Let

$$
I(T)=I_0e^{-\lambda T}.
$$

Assume

$$
\lambda\geq0.
$$

### Theorem 37.1 — Expected Imprint Through the Laplace Transform

Define the age-distribution Laplace transform by

$$
\mathcal L_T(u)=\mathbb E[e^{-uT}].
$$

Then

$$
\mathbb E[I(T)]=I_0\mathcal L_T(\lambda).
$$

### Proof

By linearity of expectation,

$$
\mathbb E[I(T)]=I_0\mathbb E[e^{-\lambda T}].
$$

The expectation is the definition of the Laplace transform evaluated at lambda.

**Q.E.D.**

### Theorem 37.2 — Imprint Variance

$$
\mathrm{Var}(I(T))=I_0^2[\mathcal L_T(2\lambda)-\mathcal L_T(\lambda)^2].
$$

### Proof

The second moment is

$$
\mathbb E[I(T)^2]=I_0^2\mathbb E[e^{-2\lambda T}].
$$

Therefore,

$$
\mathbb E[I(T)^2]=I_0^2\mathcal L_T(2\lambda).
$$

Subtracting the square of the expectation proves the variance identity.

**Q.E.D.**

### Corollary 37.1 — Jensen's Inequality

If T has finite expectation,

$$
\mathbb E[e^{-\lambda T}]\geq e^{-\lambda\mathbb E[T]}.
$$

### Proof

The function

$$
g(t)=e^{-\lambda t}
$$

is convex because

$$
g''(t)=\lambda^2e^{-\lambda t}\geq0.
$$

Jensen's inequality therefore gives the stated result.

**Q.E.D.**

### Interpretation

For fixed positive decay, the expected attenuation factor under age uncertainty is generally greater than the attenuation factor evaluated only at the mean age.

For a positive initial imprint, this also increases the expected signed imprint relative to that plug-in value.

For a negative initial imprint, the signed inequality reverses, while the corresponding magnitude inequality is preserved.

---

## 38. Worked Example: Gamma-Distributed Event Age

Let the nonnegative event age have a Gamma distribution with shape alpha and rate beta:

$$
T\sim\mathrm{Gamma}(\alpha,\beta),
$$

where

$$
\alpha>0,\qquad\beta>0.
$$

Its density is

$$
f_T(t)=\frac{\beta^\alpha}{\Gamma(\alpha)}t^{\alpha-1}e^{-\beta t},\qquad t>0.
$$

### Theorem 38.1 — Gamma Attenuation Transform

$$
\mathbb E[e^{-\lambda T}]=\left(\frac{\beta}{\beta+\lambda}\right)^\alpha.
$$

**Equation (21).**

### Proof

By definition,

$$
\mathbb E[e^{-\lambda T}]=\frac{\beta^\alpha}{\Gamma(\alpha)}\int_0^\infty t^{\alpha-1}e^{-(\beta+\lambda)t}\,dt.
$$

The Gamma integral identity gives

$$
\int_0^\infty t^{\alpha-1}e^{-ct}\,dt=\frac{\Gamma(\alpha)}{c^\alpha}
$$

for positive c.

Taking

$$
c=\beta+\lambda
$$

and substituting proves Equation (21).

**Q.E.D.**

### Corollary 38.1 — Expected Historical Imprint

$$
\mathbb E[I(T)]=I_0\left(\frac{\beta}{\beta+\lambda}\right)^\alpha.
$$

### Corollary 38.2 — Historical Imprint Variance

$$
\mathrm{Var}(I(T))=I_0^2\left[\left(\frac{\beta}{\beta+2\lambda}\right)^\alpha-\left(\frac{\beta}{\beta+\lambda}\right)^{2\alpha}\right].
$$

### Numerical Example

Choose

$$
\alpha=2,\qquad\beta=1,\qquad\lambda=1,\qquad I_0=1.
$$

The mean age is

$$
\mathbb E[T]=\frac{\alpha}{\beta}=2.
$$

The expected imprint is

$$
\mathbb E[I(T)]=\left(\frac12\right)^2=\frac14.
$$

The plug-in imprint at the mean age is

$$
I(\mathbb E[T])=e^{-2}\approx0.135335.
$$

The imprint variance is

$$
\mathrm{Var}(I(T))=\frac19-\frac1{16}=\frac7{144}.
$$

### Conclusion

Replacing an uncertain age by its mean can substantially change the implied historical imprint.

The parameter-marginalised observation likelihood generally requires more than substituting the expected imprint into the original Gaussian likelihood.

---

## 39. Gaussian Mixtures Are Not Generally Gaussian

Suppose an uncertain parameter produces two possible conditional means:

$$
\theta\in\{-a,a\},
$$

with equal probabilities, where a is positive.

Let

$$
X\mid\theta\sim\mathcal N(\theta,\sigma^2).
$$

The marginal distribution is

$$
f_X(x)=\frac12\mathcal N(x;-a,\sigma^2)+\frac12\mathcal N(x;a,\sigma^2).
$$

### Proposition 39.1 — Marginal Mean and Variance

$$
\mathbb E[X]=0
$$

and

$$
\mathrm{Var}(X)=a^2+\sigma^2.
$$

These follow from total expectation and total variance.

### Theorem 39.1 — Failure of Exact Gaussian Moment Matching

For positive a, the marginal distribution is not the Gaussian distribution

$$
\mathcal N(0,a^2+\sigma^2).
$$

### Proof

Represent the observation as

$$
X=\theta+\epsilon,
$$

where epsilon is independent Gaussian noise.

The fourth moment is

$$
\mathbb E[X^4]=a^4+6a^2\sigma^2+3\sigma^4.
$$

A centred Gaussian with variance

$$
a^2+\sigma^2
$$

would instead have fourth moment

$$
3(a^2+\sigma^2)^2=3a^4+6a^2\sigma^2+3\sigma^4.
$$

The two fourth moments differ by

$$
2a^4>0.
$$

Identical distributions must have identical fourth moments.

Therefore, the marginal mixture is not the moment-matched Gaussian.

**Q.E.D.**

### Mathematical Interpretation

A parameter-marginalised model can possess the same mean and covariance as a Gaussian approximation while differing in tail behaviour, modality and likelihood ratios.

Moment matching is an approximation unless additional distributional conditions establish exact Gaussianity.

---

# Part IV — Continuous Historical Inverse Problems

---

## 40. Continuous Historical Hypothesis Spaces

The existing RBIA model considers a finite set of historical hypotheses.

A continuous extension replaces that finite set by a measurable historical parameter space

$$
\mathcal T\subseteq\mathbb R^p.
$$

A parameter value may encode:

- Continuous event ages.
- Continuous event strengths.
- Unknown decay rates.
- Several jointly uncertain historical quantities.

Let mu denote a prior probability measure on this space.

Assume a measurable forward map

$$
G:\mathcal T\to\mathbb R^D.
$$

The conditional observation model may be written as

$$
X\mid t\sim\mathcal N_D(G(t),\Sigma(t)).
$$

The objective is to determine a posterior probability measure over the continuous historical space.

### Mathematical Distinction

A continuous historical parameter value is not automatically assigned a positive point probability.

A posterior density describes probability per unit parameter volume.

Probabilities are assigned to measurable regions by integration.

---

## 41. Continuous Bayesian Posterior Measure

Let the likelihood associated with realised observation x be

$$
L_x(t)=f(x\mid t).
$$

Assume L-x is nonnegative and measurable.

Define the normalising integral by

$$
Z(x)=\int_{\mathcal T}L_x(t)\mu(dt).
$$

### Theorem 41.1 — Posterior Probability Measure

If

$$
0<Z(x)<\infty,
$$

then

$$
\mu^x(A)=\frac{\int_A L_x(t)\mu(dt)}{Z(x)}
$$

defines a probability measure on the historical parameter space.

**Equation (22).**

### Proof

For every measurable set A, the integral of the nonnegative likelihood is nonnegative.

Therefore,

$$
\mu^x(A)\geq0.
$$

For the empty set,

$$
\mu^x(\varnothing)=0.
$$

For a countable collection of disjoint measurable sets A-i, nonnegative integration and countable additivity give

$$
\int_{\bigcup_iA_i}L_x(t)\mu(dt)=\sum_i\int_{A_i}L_x(t)\mu(dt).
$$

Dividing by the common positive normalisation constant establishes countable additivity of the posterior.

Finally,

$$
\mu^x(\mathcal T)=\frac{Z(x)}{Z(x)}=1.
$$

Thus the posterior is a probability measure.

**Q.E.D.**

### Corollary 41.1 — Radon-Nikodym Representation

The posterior is absolutely continuous with respect to the prior.

Its Radon-Nikodym derivative is

$$
\frac{d\mu^x}{d\mu}(t)=\frac{L_x(t)}{Z(x)}.
$$

### Corollary 41.2 — Prior-Excluded Regions

If

$$
\mu(A)=0,
$$

then

$$
\mu^x(A)=0.
$$

### Interpretation

Bayesian observation updating cannot assign positive posterior mass to a region that was assigned exactly zero prior mass.

This is the continuous analogue of finite historical support preservation.

---

## 42. Continuous Posterior Density

Suppose the prior probability measure possesses a Lebesgue density rho:

$$
\mu(dt)=\rho(t)\,dt.
$$

### Theorem 42.1 — Continuous Bayes Density

$$
\rho(t\mid x)=\frac{f(x\mid t)\rho(t)}{\int_{\mathcal T}f(x\mid u)\rho(u)\,du}.
$$

**Equation (23).**

### Proof

Substitute the prior density representation into Equation (22):

$$
\mu^x(A)=\frac{\int_Af(x\mid t)\rho(t)\,dt}{Z(x)}.
$$

The integrand divided by Z is therefore the posterior density.

**Q.E.D.**

### Corollary 42.1 — Posterior Region Probability

For every measurable historical region A,

$$
P(t\in A\mid x)=\int_A\rho(t\mid x)\,dt.
$$

### Corollary 42.2 — Single-Point Probability

For an absolutely continuous posterior,

$$
P(t=t_0\mid x)=0
$$

for every individual parameter value t-zero.

### Remark 42.1 — Density Values May Exceed One

A probability density is not restricted to values between zero and one.

Only its integral over the complete parameter space must equal one.

Its integral over any measurable region must lie between zero and one.

### Scientific Interpretation

A continuous historical posterior should generally be interpreted through regions, credible intervals, posterior expectations and uncertainty summaries rather than probabilities assigned to individual exact ages.

---

## 43. Posterior Existence Under Shared Gaussian Noise

Suppose the continuous historical forward map is finite and measurable.

Let the covariance Sigma be fixed and positive definite.

The likelihood is

$$
L_x(t)=C_\Sigma\exp\left[-\frac12(x-G(t))^\top\Sigma^{-1}(x-G(t))\right],
$$

where

$$
C_\Sigma=(2\pi)^{-D/2}\det(\Sigma)^{-1/2}.
$$

### Theorem 43.1 — Positive Finite Evidence

For every finite observation x and every proper prior probability measure,

$$
0<Z(x)\leq C_\Sigma<\infty.
$$

### Proof

Positive definiteness implies

$$
(x-G(t))^\top\Sigma^{-1}(x-G(t))\geq0.
$$

Therefore,

$$
0<L_x(t)\leq C_\Sigma.
$$

Integrating against the prior probability measure gives

$$
Z(x)\leq C_\Sigma\mu(\mathcal T)=C_\Sigma.
$$

The likelihood is strictly positive throughout the finite-valued forward-model domain.

Its integral against a probability measure is therefore strictly positive.

Thus the evidence is positive and finite.

**Q.E.D.**

### Corollary 43.1 — Posterior Existence

The continuous posterior probability measure exists for every finite observation under the stated assumptions.

### Remark 43.1 — Improper Priors

The proof requires a proper prior probability measure.

An improper prior may produce a proper posterior in some cases, but this requires a separate proof of finite positive normalisation.

### Remark 43.2 — Parameter-Dependent Covariance

If covariance depends on the historical parameter, a uniform lower eigenvalue bound is one sufficient way to control likelihood magnitude.

For example, suppose

$$
\Sigma(t)\succeq cI_D
$$

for a fixed positive c.

Then

$$
\det(\Sigma(t))\geq c^D.
$$

Consequently,

$$
L_x(t)\leq(2\pi c)^{-D/2}.
$$

This provides a uniform integrable upper bound under a proper prior.

Without suitable covariance control, posterior normalisation must be examined separately.

---

## 44. Continuous Posterior Stability With Respect to Measurements

Consider the shared-covariance continuous model from Section 43.

Let

$$
x_n\to x.
$$

### Theorem 44.1 — Continuity of Bayesian Evidence

$$
Z(x_n)\to Z(x).
$$

### Proof

For each fixed historical parameter t, the Gaussian likelihood is continuous in x.

Therefore,

$$
L_{x_n}(t)\to L_x(t).
$$

Every likelihood is bounded above by the common finite constant C-Sigma.

The prior is a probability measure, so this constant is integrable.

The dominated convergence theorem yields

$$
\int L_{x_n}(t)\mu(dt)\to\int L_x(t)\mu(dt).
$$

These integrals are the respective Bayesian evidence values.

**Q.E.D.**

### Theorem 44.2 — Total Variation Continuity of the Posterior

$$
D_{\mathrm{TV}}(\mu^{x_n},\mu^x)\to0.
$$

**Equation (24).**

### Proof

The posterior densities with respect to the prior are

$$
r_n(t)=\frac{L_{x_n}(t)}{Z(x_n)}
$$

and

$$
r(t)=\frac{L_x(t)}{Z(x)}.
$$

Since Z(x) is strictly positive and Z(x-n) converges to Z(x), for sufficiently large n,

$$
Z(x_n)\geq\frac12Z(x).
$$

Consequently,

$$
0\leq r_n(t)\leq\frac{2C_\Sigma}{Z(x)}.
$$

Also,

$$
r_n(t)\to r(t)
$$

pointwise.

The absolute difference is bounded by an integrable constant.

Dominated convergence gives

$$
\int|r_n(t)-r(t)|\mu(dt)\to0.
$$

Total variation equals half this integral:

$$
D_{\mathrm{TV}}(\mu^{x_n},\mu^x)=\frac12\int|r_n-r|\,d\mu.
$$

Therefore, the total variation distance converges to zero.

**Q.E.D.**

### Mathematical Interpretation

Under the specified proper prior and fixed nondegenerate Gaussian measurement model, small observation perturbations produce continuously varying posterior measures.

This establishes a form of Bayesian well-posedness.

It does not establish unique deterministic reconstruction of the historical parameter.

---

## 45. Posterior Stability Under Approximate Forward Models

Let the exact and approximate forward maps generate likelihoods L and L-tilde.

Assume both are nonnegative and integrable under the same prior measure.

Define

$$
Z=\int L\,d\mu
$$

and

$$
\widetilde Z=\int\widetilde L\,d\mu.
$$

Assume both normalisation constants are strictly positive.

### Theorem 45.1 — Likelihood Perturbation Bound

$$
D_{\mathrm{TV}}(\mu^x,\widetilde\mu^x)\leq\frac{\int|L-\widetilde L|\,d\mu}{Z}.
$$

**Equation (25).**

### Proof

The posterior densities relative to the prior are

$$
\frac LZ
$$

and

$$
\frac{\widetilde L}{\widetilde Z}.
$$

Insert the intermediate quantity L-tilde divided by Z:

$$
\left|\frac LZ-\frac{\widetilde L}{\widetilde Z}\right|\leq\frac{|L-\widetilde L|}{Z}+\widetilde L\left|\frac1Z-\frac1{\widetilde Z}\right|.
$$

Integrating gives

$$
\int\left|\frac LZ-\frac{\widetilde L}{\widetilde Z}\right|d\mu\leq\frac{\int|L-\widetilde L|d\mu}{Z}+\frac{|\widetilde Z-Z|}{Z}.
$$

But

$$
|\widetilde Z-Z|\leq\int|L-\widetilde L|d\mu.
$$

Thus the integrated difference is bounded by twice the likelihood approximation error divided by Z.

Multiplying by one-half establishes Equation (25).

**Q.E.D.**

### Corollary 45.1 — Uniform Likelihood Error

If

$$
|L(t)-\widetilde L(t)|\leq\epsilon
$$

for prior-almost-every parameter value, then

$$
D_{\mathrm{TV}}(\mu^x,\widetilde\mu^x)\leq\frac{\epsilon}{Z}.
$$

### Remark 45.1 — Evidence Sensitivity

A small likelihood approximation error can have a significant posterior effect when the evidence Z is very small.

Numerical forward approximation quality must therefore be assessed relative to posterior normalisation.

---

## 46. Continuous Posterior Expectations

Let g be a measurable historical quantity of interest.

Assume

$$
\int|g(t)|\mu^x(dt)<\infty.
$$

### Theorem 46.1 — Posterior Expectation Formula

$$
\mathbb E[g(t)\mid x]=\frac{\int_{\mathcal T}g(t)L_x(t)\mu(dt)}{\int_{\mathcal T}L_x(t)\mu(dt)}.
$$

### Proof

By the posterior measure definition,

$$
\mathbb E[g(t)\mid x]=\int_{\mathcal T}g(t)\frac{L_x(t)}{Z(x)}\mu(dt).
$$

The normalisation constant is independent of t.

Extracting it gives the result.

**Q.E.D.**

### Corollary 46.1 — Posterior Mean Event Age

When the first moment exists,

$$
\mathbb E[T\mid x]=\frac{\int tL_x(t)\mu(dt)}{Z(x)}.
$$

### Corollary 46.2 — Posterior Age Variance

When the second moment exists,

$$
\mathrm{Var}(T\mid x)=\mathbb E[T^2\mid x]-\mathbb E[T\mid x]^2.
$$

### Corollary 46.3 — Credible Region

A measurable historical region A is a credible region of posterior probability 1 minus alpha when

$$
\mu^x(A)=1-\alpha.
$$

Regions with at least the requested probability can also be used, particularly for distributions with discrete components.

### Scientific Interpretation

A posterior mean, a credible region and a maximum-density parameter are different summaries.

They need not identify the same historical configuration.

Credible regions are conditional on the assumed Bayesian model and are not automatically externally calibrated confidence guarantees.

---

## 47. Parameter Reparameterisation

Let a continuous historical parameter t be transformed by a differentiable bijection

$$
u=g(t),
$$

with differentiable inverse and nonzero Jacobian determinant.

### Theorem 47.1 — Posterior Density Transformation

$$
\rho_U(u\mid x)=\rho_T(g^{-1}(u)\mid x)|\det Dg^{-1}(u)|.
$$

**Equation (26).**

### Proof

For every measurable region A in the transformed parameter space,

$$
P(U\in A\mid x)=P(T\in g^{-1}(A)\mid x).
$$

Using the posterior density,

$$
P(T\in g^{-1}(A)\mid x)=\int_{g^{-1}(A)}\rho_T(t\mid x)\,dt.
$$

Apply the multivariate change-of-variables formula.

The resulting density is Equation (26).

**Q.E.D.**

### Corollary 47.1 — Region Probability Invariance

Corresponding historical parameter regions possess identical posterior probabilities under consistent reparameterisation.

### Remark 47.1 — MAP Density Dependence

The location of a maximum posterior density is not generally invariant under nonlinear reparameterisation.

The Jacobian determinant changes the density representation.

Consequently, maximising density in one historical parameter coordinate system need not identify the same transformed value as maximising density in another.

### Example

Suppose the posterior of a positive historical parameter is

$$
\rho_T(t)=e^{-t},\qquad t>0.
$$

Its density has supremum at the lower boundary.

Transform using

$$
u=\log t.
$$

Then

$$
t=e^u
$$

and

$$
\left|\frac{dt}{du}\right|=e^u.
$$

The transformed density is

$$
\rho_U(u)=e^{u-e^u}.
$$

Differentiating its logarithm gives

$$
\frac{d}{du}\log\rho_U(u)=1-e^u.
$$

The transformed density reaches its maximum at

$$
u=0,
$$

corresponding to

$$
t=1.
$$

### Conclusion

Posterior probability measures transform consistently.

Posterior density maxima depend on the chosen parameter representation and reference measure.

---

# Part V — Continuous Identifiability and Inverse Conditioning

---

## 48. Structural Identifiability in Continuous Historical Models

Consider a continuous historical parameter space and an observation law indexed by t.

### Definition 48.1 — Global Structural Identifiability

The historical parameter is globally identifiable when

$$
P_t=P_u\implies t=u.
$$

### Theorem 48.1 — Shared-Covariance Gaussian Identifiability

Suppose

$$
P_t=\mathcal N(G(t),\Sigma)
$$

with fixed positive-definite covariance.

Then the historical parameter is globally identifiable if and only if the forward map G is injective.

### Proof

By the Gaussian equality result in Section 13,

$$
P_t=P_u\iff G(t)=G(u).
$$

If G is injective, equality of means implies equality of parameters.

Therefore, the model is identifiable.

Conversely, suppose G is not injective.

There exist distinct parameter values t and u satisfying

$$
G(t)=G(u).
$$

Their Gaussian observation laws are identical.

Thus the parameter is not globally identifiable.

**Q.E.D.**

### Corollary 48.1 — History-Dependent Covariance

For a general Gaussian model, identifiability requires injectivity of the combined parameter map

$$
t\longmapsto(G(t),\Sigma(t)).
$$

Mean injectivity is sufficient but not necessary when covariance also depends on the historical parameter.

### Remark 48.1 — Identifiability Is Not Exact Recovery

Even if the forward map is injective, nonzero measurement noise can prevent exact reconstruction from a finite observation.

Structural identifiability concerns whether distinct parameters define distinct probability laws.

It does not guarantee high practical estimation precision.

---

## 49. Local Identifiability Through the Forward Jacobian

Let

$$
G:\Theta\subseteq\mathbb R^p\to\mathbb R^D
$$

be continuously differentiable on an open neighbourhood of theta-zero.

Suppose D is at least p.

Define

$$
J(\theta_0)=\left.\frac{\partial G}{\partial\theta^\top}\right|_{\theta=\theta_0}.
$$

### Theorem 49.1 — Sufficient Local Injectivity Condition

If

$$
\mathrm{rank}(J(\theta_0))=p,
$$

then G is injective on some sufficiently small neighbourhood of theta-zero.

### Proof

Full column rank implies that some p-by-p submatrix formed by selecting p output coordinates is invertible.

Let P select those output coordinates.

Define

$$
F(\theta)=PG(\theta).
$$

Its Jacobian at theta-zero is invertible.

By the inverse function theorem, F is locally invertible and therefore locally injective.

Suppose two parameter values in that neighbourhood satisfy

$$
G(\theta_1)=G(\theta_2).
$$

Applying P gives

$$
F(\theta_1)=F(\theta_2).
$$

Local injectivity of F implies

$$
\theta_1=\theta_2.
$$

Therefore, G is locally injective.

**Q.E.D.**

### Remark 49.1 — Sufficient, Not Necessary

Full Jacobian rank is a sufficient condition for local injectivity.

Rank deficiency at one point does not necessarily establish local non-identifiability.

For example,

$$
G(t)=t^3
$$

is injective on the real line even though

$$
G'(0)=0.
$$

### Remark 49.2 — Local Versus Global

Local injectivity does not establish global injectivity.

Distinct parameter configurations outside the local neighbourhood may still generate identical observable distributions.

---

## 50. Fisher Information for Continuous Historical Parameters

Consider the Gaussian observation model

$$
X\mid\theta\sim\mathcal N(G(\theta),\Sigma),
$$

where Sigma is fixed and positive definite.

Define the log-likelihood by

$$
\ell(\theta;x)=\log f(x\mid\theta).
$$

### Definition 50.1 — Statistical Score

$$
s(\theta;x)=\nabla_\theta\ell(\theta;x).
$$

### Definition 50.2 — Fisher Information Matrix

$$
\mathcal I(\theta)=\mathbb E_\theta[s(\theta;X)s(\theta;X)^\top].
$$

Assume the derivatives and expectations are well-defined.

### Theorem 50.1 — Gaussian Forward-Model Score

$$
s(\theta;x)=J(\theta)^\top\Sigma^{-1}(x-G(\theta)).
$$

### Proof

The log-likelihood is

$$
\ell(\theta;x)=C-\frac12(x-G(\theta))^\top\Sigma^{-1}(x-G(\theta)).
$$

The constant C is independent of theta.

Differentiating the symmetric quadratic form with respect to the parameter vector gives

$$
\nabla_\theta\ell=J^\top\Sigma^{-1}(x-G(\theta)).
$$

**Q.E.D.**

### Theorem 50.2 — Fisher Information Identity

$$
\mathcal I(\theta)=J(\theta)^\top\Sigma^{-1}J(\theta).
$$

**Equation (27).**

### Proof

Substitute the score representation into the information definition:

$$
\mathcal I(\theta)=J^\top\Sigma^{-1}\mathbb E_\theta[(X-G(\theta))(X-G(\theta))^\top]\Sigma^{-1}J.
$$

The expectation in the middle is the covariance matrix Sigma.

Therefore,

$$
\mathcal I(\theta)=J^\top\Sigma^{-1}\Sigma\Sigma^{-1}J.
$$

Simplification yields Equation (27).

**Q.E.D.**

---

## 51. Fisher Information and Jacobian Rank

### Theorem 51.1 — Positive Semidefiniteness

For every parameter-space direction v,

$$
v^\top\mathcal I(\theta)v\geq0.
$$

### Proof

Using Equation (27),

$$
v^\top\mathcal I(\theta)v=(Jv)^\top\Sigma^{-1}(Jv).
$$

Since the inverse covariance is positive definite, the expression is nonnegative.

**Q.E.D.**

### Theorem 51.2 — Null-Space Equivalence

$$
\ker(\mathcal I(\theta))=\ker(J(\theta)).
$$

### Proof

If

$$
Jv=0,
$$

then

$$
\mathcal I v=J^\top\Sigma^{-1}Jv=0.
$$

Conversely, suppose

$$
\mathcal I v=0.
$$

Then

$$
v^\top\mathcal I v=0.
$$

Using the quadratic representation,

$$
(Jv)^\top\Sigma^{-1}(Jv)=0.
$$

Positive definiteness implies

$$
Jv=0.
$$

Both inclusions establish the null-space identity.

**Q.E.D.**

### Corollary 51.1 — Rank Equality

$$
\mathrm{rank}(\mathcal I(\theta))=\mathrm{rank}(J(\theta)).
$$

### Corollary 51.2 — First-Order Identifiable Directions

The information matrix is positive definite precisely when the forward Jacobian has full column rank.

### Important Scope

A null direction of the Fisher information indicates absence of local first-order information in that direction.

It does not universally establish equality of probability laws for finite parameter perturbations.

Higher-order behaviour may still contain information.

---

## 52. Fisher Information With Parameter-Dependent Covariance

Suppose the Gaussian model is

$$
X\mid\theta\sim\mathcal N(G(\theta),\Sigma(\theta)).
$$

Assume the mean and positive-definite covariance are differentiable.

Define

$$
G_i=\frac{\partial G}{\partial\theta_i},
$$

$$
\Sigma_i=\frac{\partial\Sigma}{\partial\theta_i}.
$$

### Theorem 52.1 — General Gaussian Fisher Information

The information matrix entries are

$$
\mathcal I_{ij}=G_i^\top\Sigma^{-1}G_j+\frac12\mathrm{tr}(\Sigma^{-1}\Sigma_i\Sigma^{-1}\Sigma_j).
$$

**Equation (28).**

### Proof

Let

$$
r=X-G(\theta).
$$

Using the standard derivative identities

$$
\frac{\partial}{\partial\theta_i}\log\det(\Sigma)=\mathrm{tr}(\Sigma^{-1}\Sigma_i)
$$

and

$$
\frac{\partial\Sigma^{-1}}{\partial\theta_i}=-\Sigma^{-1}\Sigma_i\Sigma^{-1},
$$

differentiate the Gaussian log-likelihood.

The score coordinate becomes

$$
s_i=G_i^\top\Sigma^{-1}r+\frac12r^\top\Sigma^{-1}\Sigma_i\Sigma^{-1}r-\frac12\mathrm{tr}(\Sigma^{-1}\Sigma_i).
$$

The first term is linear in the centred Gaussian residual.

The remaining terms form a centred quadratic expression.

Products between the linear and centred quadratic terms have expectation zero because centred Gaussian odd moments vanish.

The expectation of the product of the two linear terms is

$$
G_i^\top\Sigma^{-1}G_j.
$$

For symmetric matrices A and B and a centred Gaussian vector with covariance Sigma,

$$
\mathrm{Cov}(r^\top Ar,r^\top Br)=2\mathrm{tr}(A\Sigma B\Sigma).
$$

This identity follows by expanding the fourth moments and applying the Gaussian fourth-moment formula

$$
\mathbb E[r_ar_br_cr_d]=\Sigma_{ab}\Sigma_{cd}+\Sigma_{ac}\Sigma_{bd}+\Sigma_{ad}\Sigma_{bc}.
$$

Choose

$$
A=\Sigma^{-1}\Sigma_i\Sigma^{-1}
$$

and

$$
B=\Sigma^{-1}\Sigma_j\Sigma^{-1}.
$$

The covariance of the centred quadratic score terms is therefore

$$
\frac12\mathrm{tr}(\Sigma^{-1}\Sigma_i\Sigma^{-1}\Sigma_j).
$$

Adding the linear and quadratic contributions establishes Equation (28).

**Q.E.D.**

### Interpretation

Historical parameter information can arise from changes in expected measurements and changes in measurement variability.

The current shared-covariance model retains only the first information contribution.

---

## 53. Fisher Information for Continuous Exponential Event Age

Consider a single historical event with expected measurement vector

$$
G(t)=b+sae^{-\lambda t}.
$$

Here a is a signed feature vector, s is a known nonnegative strength and lambda is a known nonnegative decay rate.

Assume fixed positive-definite measurement covariance Sigma.

### Theorem 53.1 — Event-Age Fisher Information

$$
\mathcal I_t(t)=\lambda^2s^2e^{-2\lambda t}a^\top\Sigma^{-1}a.
$$

**Equation (29).**

### Proof

Differentiate the forward map:

$$
G'(t)=-\lambda sae^{-\lambda t}.
$$

For one scalar parameter, the Fisher information identity gives

$$
\mathcal I_t(t)=G'(t)^\top\Sigma^{-1}G'(t).
$$

Substitution yields

$$
\mathcal I_t(t)=\lambda^2s^2e^{-2\lambda t}a^\top\Sigma^{-1}a.
$$

**Q.E.D.**

### Corollary 53.1 — Shared Diagonal Noise

For diagonal covariance,

$$
\mathcal I_t(t)=\lambda^2s^2e^{-2\lambda t}\sum_{j=1}^{D}\frac{a_j^2}{\sigma_j^2}.
$$

### Corollary 53.2 — Exponential Information Loss

For positive decay rate,

$$
\lim_{t\to\infty}\mathcal I_t(t)=0.
$$

### Corollary 53.3 — Zero-Information Boundary Conditions

The age information vanishes when any of the following holds:

- The event strength equals zero.
- The decay rate equals zero.
- The complete event signature equals zero.

### Scientific Interpretation

The observable sensitivity to event age generally decreases as the event becomes older under exponential attenuation.

This establishes a mathematical reason why reconstructing sufficiently old events may become increasingly difficult.

The result concerns the specified exponential Gaussian model and does not establish that every real-world historical process follows this information-loss law.

---

## 54. Repeated Observations and Age Information

Suppose n conditionally independent repeated observations concern one shared historical age.

Assume each follows the same specified Gaussian model.

### Theorem 54.1 — Information Additivity

$$
\mathcal I_t^{(n)}(t)=n\mathcal I_t(t).
$$

### Proof

The joint log-likelihood is the sum of individual log-likelihoods.

Therefore, the joint score is

$$
s_n(t)=\sum_{i=1}^{n}s_i(t).
$$

The individual Gaussian scores have zero expectation.

Conditional independence makes the distinct-score cross-expectations vanish:

$$
\mathbb E[s_i(t)s_j(t)]=0\qquad(i\neq j).
$$

Consequently,

$$
\mathbb E[s_n(t)^2]=\sum_{i=1}^{n}\mathbb E[s_i(t)^2].
$$

Each individual expectation equals the single-observation Fisher information.

The sum is therefore n times that quantity.

**Q.E.D.**

### Corollary 54.1 — Conditional Cramer-Rao Bound

For an unbiased estimator of an interior age parameter, under the regularity assumptions of the Cramer-Rao inequality and positive Fisher information,

$$
\mathrm{Var}(\widehat t)\geq\frac1{n\mathcal I_t(t)}.
$$

Substituting Equation (29),

$$
\mathrm{Var}(\widehat t)\geq\frac{e^{2\lambda t}}{n\lambda^2s^2a^\top\Sigma^{-1}a}.
$$

**Equation (30).**

### Corollary 54.2 — Information-Based Standard Deviation Scale

$$
\mathrm{SD}(\widehat t)\geq\frac{e^{\lambda t}}{\sqrt n\,\lambda s\sqrt{a^\top\Sigma^{-1}a}}.
$$

This expression assumes positive lambda and strength and nonzero observable signature.

### Scientific Interpretation

Under the stated conditions, the lower bound on unbiased age-estimation uncertainty grows exponentially with event age.

Additional independent measurements increase Fisher information linearly in their number.

They reduce the corresponding standard deviation bound at the inverse-square-root rate.

### Important Limitations

The Cramer-Rao inequality:

- Requires an appropriate regular statistical model.
- Does not apply without qualification to biased estimators.
- Is not automatically a bound on Bayesian posterior variance.
- Does not guarantee that an efficient estimator exists.
- Does not apply directly at every constrained parameter boundary.
- Does not remove structural parameter confounding.

The existing RBIA implementation does not automatically estimate a continuous shared age from repeated observations.

---

## 55. Information-Based Historical Measurement Requirements

Assume the age-information model from Sections 53 and 54.

Suppose a target standard deviation for a regular unbiased age estimator is delta greater than zero.

### Proposition 55.1 — Necessary Information-Based Sample Size

A necessary condition for attaining

$$
\mathrm{SD}(\widehat t)\leq\delta
$$

is

$$
n\geq\frac{e^{2\lambda t}}{\delta^2\lambda^2s^2a^\top\Sigma^{-1}a}.
$$

### Proof

The Cramer-Rao inequality requires

$$
\mathrm{SD}(\widehat t)^2\geq\frac{e^{2\lambda t}}{n\lambda^2s^2a^\top\Sigma^{-1}a}.
$$

If the estimator standard deviation is no greater than delta, then

$$
\delta^2\geq\frac{e^{2\lambda t}}{n\lambda^2s^2a^\top\Sigma^{-1}a}.
$$

Rearranging the positive quantities gives the stated necessary sample-size inequality.

**Q.E.D.**

### Interpretation

Maintaining the same information-based age-estimation precision for progressively older events can require rapidly increasing independent evidence.

### Important Scope

This is a necessary condition derived from a lower bound.

It is not a sufficient sample-size prescription.

Actual estimation performance may be worse because of bias, parameter uncertainty, model misspecification, finite-sample effects or unavailable measurements.

---

## 56. Optimal Decay Scale for Local Age Information

Consider one event at a fixed positive age t.

Assume strength, signature and measurement covariance remain unchanged.

The Fisher information depends on the decay rate through

$$
g(\lambda)=\lambda^2e^{-2\lambda t}.
$$

### Theorem 56.1 — Maximum Local Age Information Over Positive Decay Rates

For fixed positive t, the function g is uniquely maximised at

$$
\lambda^\ast=\frac1t.
$$

**Equation (31).**

### Proof

For positive lambda,

$$
\log g(\lambda)=2\log\lambda-2\lambda t.
$$

Differentiate:

$$
\frac{d}{d\lambda}\log g(\lambda)=\frac2\lambda-2t.
$$

Setting the derivative equal to zero gives

$$
\lambda=\frac1t.
$$

The second derivative is

$$
\frac{d^2}{d\lambda^2}\log g(\lambda)=-\frac2{\lambda^2}<0.
$$

Therefore, the logarithm is strictly concave on the positive domain.

The stationary point is its unique global maximum.

Equivalently, it maximises g.

**Q.E.D.**

### Corollary 56.1 — Corresponding Attenuation

At the information-maximising decay rate,

$$
e^{-\lambda^\ast t}=e^{-1}.
$$

### Corollary 56.2 — Maximum Information

$$
\mathcal I_{t,\max}=\frac{s^2e^{-2}}{t^2}a^\top\Sigma^{-1}a.
$$

### Scientific Interpretation

For this restricted mathematical design problem, an imprint that decays too slowly has weak age sensitivity.

An imprint that decays too quickly may have insufficient remaining magnitude.

The optimal local information occurs when the attenuation exponent equals one.

### Important Scope

This result assumes the decay rate can be varied or an appropriate measurement channel selected without changing the other model quantities.

It is not a universal physical law or a claim that real decay rates are controllable.

For an unknown event age, a design objective averaged over the plausible age distribution may be more appropriate.

---

## 57. Joint Age and Strength Confounding

Consider the forward model

$$
G(s,t)=b+sae^{-\lambda t}.
$$

Assume lambda is known.

The derivative vectors are

$$
\frac{\partial G}{\partial s}=ae^{-\lambda t}
$$

and

$$
\frac{\partial G}{\partial t}=-\lambda sae^{-\lambda t}.
$$

### Theorem 57.1 — Jacobian Column Dependence

$$
\frac{\partial G}{\partial t}=-\lambda s\frac{\partial G}{\partial s}.
$$

Consequently, the two-column Jacobian has rank at most one.

### Proof

Substitute the derivative with respect to strength into the right-hand side.

The resulting expression equals the derivative with respect to age.

The derivative columns are therefore linearly dependent.

**Q.E.D.**

### Corollary 57.1 — Singular Joint Fisher Information

The joint Fisher information matrix for strength and age is singular.

### Corollary 57.2 — Explicit Information Matrix

Define

$$
A=a^\top\Sigma^{-1}a.
$$

Then

$$
\mathcal I(s,t)=Ae^{-2\lambda t}\begin{pmatrix}1&-\lambda s\\-\lambda s&\lambda^2s^2\end{pmatrix}.
$$

Its determinant is zero:

$$
\det(\mathcal I)=A^2e^{-4\lambda t}(\lambda^2s^2-\lambda^2s^2)=0.
$$

### Theorem 57.2 — Exact Strength-Age Equivalence

For any admissible alternative age t-prime, choose

$$
s'=se^{\lambda(t'-t)}.
$$

Then

$$
s'e^{-\lambda t'}=se^{-\lambda t}.
$$

Therefore,

$$
G(s',t')=G(s,t).
$$

### Proof

Substitution gives

$$
s'e^{-\lambda t'}=se^{\lambda(t'-t)}e^{-\lambda t'}=se^{-\lambda t}.
$$

The forward model depends on this effective amplitude.

Thus the expected measurements remain identical.

**Q.E.D.**

### Scientific Conclusion

The strength-age ambiguity is not merely a consequence of measurement noise.

Without additional constraints or information, it is an exact structural property of the single-rate exponential forward model.

A posterior distribution can still be well-defined under suitable priors, but the observation likelihood cannot independently resolve the ambiguity.

---

## 58. Breaking Strength-Age Confounding With Distinct Decay Rates

**Status: Theoretical measurement-design extension.**

Suppose one event produces two calibrated observable channels with distinct known decay rates:

$$
y_1=sa_1e^{-\lambda_1t},
$$

$$
y_2=sa_2e^{-\lambda_2t}.
$$

Assume:

- The common event strength s is strictly positive.
- Both calibrated signatures are nonzero.
- The baseline has been removed correctly.
- The two decay rates are distinct.
- The noiseless normalised channel values are positive.

### Theorem 58.1 — Exact Noiseless Age Identification

$$
t=\frac{\log(y_1/a_1)-\log(y_2/a_2)}{\lambda_2-\lambda_1}.
$$

**Equation (32).**

### Proof

Normalising the two channels gives

$$
\frac{y_1}{a_1}=se^{-\lambda_1t}
$$

and

$$
\frac{y_2}{a_2}=se^{-\lambda_2t}.
$$

Taking logarithms,

$$
\log(y_1/a_1)=\log s-\lambda_1t,
$$

$$
\log(y_2/a_2)=\log s-\lambda_2t.
$$

Subtract the second equality from the first:

$$
\log(y_1/a_1)-\log(y_2/a_2)=(\lambda_2-\lambda_1)t.
$$

The decay-rate difference is nonzero.

Dividing establishes Equation (32).

**Q.E.D.**

### Corollary 58.1 — Strength Reconstruction

Once the age is identified,

$$
s=\frac{y_1}{a_1}e^{\lambda_1t}.
$$

### Corollary 58.2 — Local Jacobian Rank

The Jacobian of the two-channel forward map with respect to strength and age is

$$
J=\begin{pmatrix}a_1e^{-\lambda_1t}&-\lambda_1sa_1e^{-\lambda_1t}\\a_2e^{-\lambda_2t}&-\lambda_2sa_2e^{-\lambda_2t}\end{pmatrix}.
$$

Its determinant is

$$
\det J=s a_1a_2(\lambda_1-\lambda_2)e^{-(\lambda_1+\lambda_2)t}.
$$

Under the stated assumptions, the determinant is nonzero.

Therefore, the two parameters are also locally identifiable through the Jacobian rank condition.

### Scientific Interpretation

Distinct independently calibrated attenuation mechanisms can provide complementary historical information.

They may break a structural ambiguity that cannot be resolved by repeatedly measuring one identical attenuation mechanism.

### Important Limitations

The logarithmic inversion formula assumes noiseless admissible channel measurements.

With measurement noise, normalised observations may become nonpositive and the direct logarithmic formula may be undefined or statistically unstable.

A probabilistic inference model is then required.

Closely spaced decay rates also produce poor conditioning because Equation (32) divides by their difference.

### Implementation Scope

The current `exponential_means` interface assigns one decay rate per event, shared across its feature signature.

This two-channel model requires an expanded forward-model specification or externally constructed candidate means.

Joint continuous age and strength inference remains outside the current API.

---

# Part VI — Bayesian Regularisation and Numerical Approximation

---

## 59. Negative Log-Posterior Formulation

Consider a continuous historical parameter vector theta with prior density rho.

Assume a shared Gaussian measurement covariance.

The posterior density is proportional to

$$
\rho(\theta\mid x)\propto\rho(\theta)\exp\left[-\frac12(x-G(\theta))^\top\Sigma^{-1}(x-G(\theta))\right].
$$

### Theorem 59.1 — MAP Optimisation Formulation

On the region of positive prior density, maximising the posterior density is equivalent to minimising

$$
\mathcal J(\theta)=\frac12(x-G(\theta))^\top\Sigma^{-1}(x-G(\theta))-\log\rho(\theta).
$$

**Equation (33).**

### Proof

Taking the negative logarithm of the posterior density gives

$$
-\log\rho(\theta\mid x)=\frac12(x-G(\theta))^\top\Sigma^{-1}(x-G(\theta))-\log\rho(\theta)+C.
$$

The normalisation term C does not depend on theta.

The negative logarithm is strictly decreasing on positive arguments.

Therefore, maximising the posterior density is equivalent to minimising the negative logarithm.

Removing the common constant yields Equation (33).

**Q.E.D.**

### Mathematical Interpretation

The first term measures agreement between observations and the historical forward model.

The second term represents prior information or regularisation.

For prior-excluded parameter regions, the objective may be assigned positive infinity.

### Remark 59.1 — MAP Existence

The transformation establishes equivalence of the optimisation objectives.

It does not automatically establish that a global minimum is attained or unique.

Those properties require additional assumptions.

---

## 60. Gaussian Prior and Quadratic Regularisation

Suppose the continuous parameter prior is

$$
\theta\sim\mathcal N(\theta_0,V_0),
$$

with positive-definite covariance V-zero.

Its negative log-density is

$$
-\log\rho(\theta)=\frac12(\theta-\theta_0)^\top V_0^{-1}(\theta-\theta_0)+C.
$$

### Corollary 60.1 — Regularised Historical Objective

The MAP objective becomes

$$
\mathcal J(\theta)=\frac12\|\Sigma^{-1/2}(x-G(\theta))\|_2^2+\frac12\|V_0^{-1/2}(\theta-\theta_0)\|_2^2.
$$

### Interpretation

The Gaussian prior produces quadratic regularisation around the prior mean.

The prior covariance determines how strongly deviations in different parameter directions are penalised.

### Important Qualification

For physically constrained parameters such as nonnegative event ages or strengths, an unconstrained Gaussian prior may assign probability to inadmissible values.

A truncated Gaussian prior, another constrained distribution or a suitable transformed parameterisation may be required.

---

## 61. Exact Linear-Gaussian Bayesian Inversion

Consider the affine historical forward model

$$
X=c+A\theta+\epsilon.
$$

Assume independent Gaussian measurement noise

$$
\epsilon\sim\mathcal N(0,\Sigma)
$$

and a Gaussian prior

$$
\theta\sim\mathcal N(\theta_0,V_0).
$$

Both covariance matrices are positive definite.

### Theorem 61.1 — Exact Gaussian Posterior

The posterior is

$$
\theta\mid x\sim\mathcal N(\theta_{\mathrm{post}},V_{\mathrm{post}}),
$$

where

$$
V_{\mathrm{post}}=(V_0^{-1}+A^\top\Sigma^{-1}A)^{-1}
$$

and

$$
\theta_{\mathrm{post}}=V_{\mathrm{post}}[V_0^{-1}\theta_0+A^\top\Sigma^{-1}(x-c)].
$$

**Equation (34).**

### Proof

The negative log-posterior, up to a constant, is

$$
\frac12(x-c-A\theta)^\top\Sigma^{-1}(x-c-A\theta)+\frac12(\theta-\theta_0)^\top V_0^{-1}(\theta-\theta_0).
$$

Expand both quadratic forms and collect terms involving theta.

Define

$$
Q=V_0^{-1}+A^\top\Sigma^{-1}A
$$

and

$$
r=V_0^{-1}\theta_0+A^\top\Sigma^{-1}(x-c).
$$

The resulting objective is

$$
\frac12\theta^\top Q\theta-\theta^\top r+C.
$$

Because V-zero is positive definite and the second matrix contribution is positive semidefinite, Q is positive definite.

Set

$$
\theta_{\mathrm{post}}=Q^{-1}r.
$$

Completing the square gives

$$
\frac12(\theta-\theta_{\mathrm{post}})^\top Q(\theta-\theta_{\mathrm{post}})+C'.
$$

This is the negative log-density of a Gaussian with mean theta-post and covariance Q inverse.

The stated posterior follows.

**Q.E.D.**

### Corollary 61.1 — Unique MAP

The posterior mode is unique and equals the posterior mean.

### Corollary 61.2 — Posterior Precision Addition

$$
V_{\mathrm{post}}^{-1}=V_0^{-1}+A^\top\Sigma^{-1}A.
$$

### Corollary 61.3 — Posterior Covariance Reduction

$$
V_{\mathrm{post}}\preceq V_0.
$$

### Proof

The likelihood information contribution is positive semidefinite:

$$
A^\top\Sigma^{-1}A\succeq0.
$$

Therefore,

$$
V_{\mathrm{post}}^{-1}\succeq V_0^{-1}.
$$

Inversion reverses the positive-definite matrix ordering.

Consequently,

$$
V_{\mathrm{post}}\preceq V_0.
$$

**Q.E.D.**

### Remark 61.1 — Prior Regularisation Versus Identifiability

The posterior covariance exists and is positive definite even when A has a nontrivial null space.

A proper Gaussian prior can therefore regularise an underdetermined inverse problem.

It does not make the likelihood structurally identifiable.

A posterior can be uniquely defined while some parameter directions remain identified only through prior assumptions.

---

## 62. Nonlinear MAP Gradient and Hessian

For the Gaussian-prior objective,

$$
\mathcal J(\theta)=\frac12r(\theta)^\top\Sigma^{-1}r(\theta)+\frac12(\theta-\theta_0)^\top V_0^{-1}(\theta-\theta_0),
$$

where

$$
r(\theta)=x-G(\theta).
$$

Assume the forward map is twice differentiable.

### Theorem 62.1 — Objective Gradient

$$
\nabla_\theta\mathcal J=-J^\top\Sigma^{-1}r+V_0^{-1}(\theta-\theta_0).
$$

### Proof

The derivative of the residual is negative J.

Differentiating the quadratic data-misfit term gives

$$
-J^\top\Sigma^{-1}r.
$$

Differentiating the Gaussian prior penalty gives

$$
V_0^{-1}(\theta-\theta_0).
$$

Adding the two derivatives establishes the result.

**Q.E.D.**

### Theorem 62.2 — Exact Objective Hessian

$$
\nabla_\theta^2\mathcal J=J^\top\Sigma^{-1}J-\sum_{j=1}^{D}(\Sigma^{-1}r)_j\nabla_\theta^2G_j+V_0^{-1}.
$$

**Equation (35).**

### Proof

Differentiate the gradient from Theorem 62.1.

The derivative acting on the residual produces

$$
J^\top\Sigma^{-1}J.
$$

The derivative acting on the Jacobian produces the weighted sum of the forward-map component Hessians with a negative sign.

The prior gradient contributes the constant Hessian

$$
V_0^{-1}.
$$

Combining the terms gives Equation (35).

**Q.E.D.**

### Corollary 62.1 — Gauss-Newton Approximation

Neglecting the residual-weighted second-derivative term gives

$$
H_{\mathrm{GN}}=J^\top\Sigma^{-1}J+V_0^{-1}.
$$

### Mathematical Interpretation

The Gauss-Newton approximation combines local likelihood information and prior precision.

However, the exact nonlinear objective need not be globally convex.

Multiple local minima and non-identifiable directions can remain.

The existence of gradient and Hessian expressions does not establish convergence of an arbitrary optimisation algorithm.

---

## 63. Existence of a Continuous MAP Estimate

### Theorem 63.1 — Compact-Domain MAP Existence

Suppose:

1. The historical parameter space is nonempty and compact.
2. The prior density has a continuous representative.
3. The observation likelihood is continuous in the parameter.
4. The posterior normalisation is positive and finite.

Then the posterior density attains a global maximum.

### Proof

The posterior density is proportional to the product of the continuous likelihood and continuous prior density.

Therefore, it is continuous on the compact parameter space.

By the extreme value theorem, a continuous real-valued function on a nonempty compact set attains its maximum.

Thus a MAP estimate exists.

**Q.E.D.**

### Corollary 63.1 — Coercive Objective

On a closed nonempty parameter domain, a continuous coercive negative log-posterior objective also attains its minimum, provided the objective is finite somewhere.

Coercivity means that the objective tends to positive infinity as the parameter norm tends to infinity within the domain.

### Remark 63.1 — Uniqueness

Existence does not imply uniqueness.

Several different historical parameter values may attain the same maximum posterior density.

A uniqueness result requires additional mathematical structure, such as strict convexity of an appropriate negative log-posterior objective.

---

## 64. Continuous Historical Grids and Numerical Quadrature

A continuous historical problem can be approximated by a finite set of representative parameter values.

Suppose a compact parameter region is partitioned into cells

$$
C_1,\ldots,C_K.
$$

Choose a representative parameter value t-h within each cell.

Define the prior cell masses by

$$
w_h=\mu(C_h).
$$

### Definition 64.1 — Finite Quadrature Approximation

The normalisation integral is approximated by

$$
Z_K(x)=\sum_{h=1}^{K}w_hL_x(t_h).
$$

The approximate historical cell probability is

$$
p_h^{(K)}(x)=\frac{w_hL_x(t_h)}{\sum_gw_gL_x(t_g)}.
$$

**Equation (36).**

### Mathematical Interpretation

Each finite historical grid point represents a parameter region.

The appropriate prior weight is the prior probability mass associated with that region.

This differs from treating the prior density value at the grid point as an unweighted probability.

### Remark 64.1 — Nonuniform Grids

For a sufficiently fine cell of volume Delta-h,

$$
w_h\approx\rho(t_h)\Delta_h.
$$

Consequently,

$$
p_h^{(K)}\propto L_x(t_h)\rho(t_h)\Delta_h.
$$

Ignoring cell volumes on a nonuniform grid changes the implied historical prior and posterior.

---

## 65. Convergence of Historical Grid Approximation

Assume:

- The historical domain is compact.
- The prior is a probability measure.
- The likelihood L-x is continuous.
- The maximum cell diameter tends to zero as the grid is refined.

Define the modulus of continuity

$$
\omega_L(\delta)=\sup_{\|t-u\|_2\leq\delta}|L_x(t)-L_x(u)|.
$$

### Theorem 65.1 — Quadrature Evidence Error

If every cell has diameter at most delta,

$$
|Z_K(x)-Z(x)|\leq\omega_L(\delta).
$$

### Proof

The exact evidence is

$$
Z(x)=\sum_h\int_{C_h}L_x(t)\mu(dt).
$$

The finite approximation is

$$
Z_K(x)=\sum_h\int_{C_h}L_x(t_h)\mu(dt).
$$

Subtracting gives

$$
Z_K-Z=\sum_h\int_{C_h}[L_x(t_h)-L_x(t)]\mu(dt).
$$

For every t in C-h,

$$
\|t-t_h\|_2\leq\delta.
$$

Thus

$$
|L_x(t_h)-L_x(t)|\leq\omega_L(\delta).
$$

Applying the triangle inequality and summing the prior cell masses,

$$
|Z_K-Z|\leq\omega_L(\delta)\sum_h\mu(C_h).
$$

The prior cell masses sum to one.

This proves the bound.

**Q.E.D.**

### Corollary 65.1 — Evidence Convergence

Continuity on a compact domain implies uniform continuity.

Therefore,

$$
\lim_{\delta\to0}\omega_L(\delta)=0.
$$

Consequently,

$$
Z_K(x)\to Z(x).
$$

### Corollary 65.2 — Lipschitz Likelihood

If the likelihood is Lipschitz with constant L-zero,

$$
|L_x(t)-L_x(u)|\leq L_0\|t-u\|_2,
$$

then

$$
|Z_K-Z|\leq L_0\delta.
$$

---

## 66. Convergence of Posterior Expectations

Let g be any continuous function on the compact historical parameter space.

Define the finite posterior expectation approximation by

$$
E_K[g]=\sum_hp_h^{(K)}g(t_h).
$$

### Theorem 66.1 — Posterior Expectation Convergence

As the maximum cell diameter tends to zero,

$$
E_K[g]\to\int_{\mathcal T}g(t)\mu^x(dt).
$$

**Equation (37).**

### Proof

The finite expectation can be written as

$$
E_K[g]=\frac{\sum_hw_hg(t_h)L_x(t_h)}{Z_K(x)}.
$$

Because both g and L-x are continuous on a compact domain, their product is continuous and uniformly continuous.

The quadrature argument of Theorem 65.1 therefore gives

$$
\sum_hw_hg(t_h)L_x(t_h)\to\int g(t)L_x(t)\mu(dt).
$$

Also,

$$
Z_K(x)\to Z(x)>0.
$$

Taking the limit of the ratio yields

$$
\lim_KE_K[g]=\frac{\int g(t)L_x(t)\mu(dt)}{Z(x)}.
$$

This is the continuous posterior expectation.

**Q.E.D.**

### Corollary 66.1 — Weak Posterior Convergence

Define the discrete approximate posterior measure by

$$
\nu_K=\sum_hp_h^{(K)}\delta_{t_h}.
$$

Then, under the stated assumptions,

$$
\nu_K\Rightarrow\mu^x.
$$

This follows from convergence of integrals against bounded continuous test functions.

### Important Distinction — Not Total Variation Convergence

Suppose the exact posterior is absolutely continuous with respect to Lebesgue measure.

Every finite discrete grid posterior assigns probability one to its finite support set.

The continuous posterior assigns that set probability zero.

Consequently,

$$
D_{\mathrm{TV}}(\nu_K,\mu^x)=1
$$

for every finite K.

Weak convergence does not imply total variation convergence of the discrete point-mass approximation to a continuous posterior.

### Corollary 66.2 — Continuous Cellwise Approximation

Instead of replacing each cell by a point mass, define a piecewise-constant approximate likelihood by

$$
\widetilde L_K(t)=L_x(t_h)\qquad(t\in C_h).
$$

Construct the approximate posterior relative to the original prior measure.

Then Theorem 45.1 gives

$$
D_{\mathrm{TV}}(\widetilde\mu_K^x,\mu^x)\leq\frac{\omega_L(\delta)}{Z(x)}.
$$

Consequently,

$$
D_{\mathrm{TV}}(\widetilde\mu_K^x,\mu^x)\to0.
$$

### Mathematical Interpretation

Different posterior approximations require different convergence metrics.

Finite point-mass approximations and continuous cellwise approximations must not be treated as identical mathematical objects.

---

## 67. Relationship Between Finite RBIA and Continuous Grid Approximation

The finite RBIA implementation can evaluate a supplied collection of candidate mean vectors corresponding to continuous parameter grid points.

Under its supported shared diagonal Gaussian model, a caller may externally construct:

- Historical parameter grid points.
- Corresponding expected feature vectors.
- Prior cell probability masses.
- Consistent historical labels.

The finite posterior then has the same mathematical structure as Equation (36).

### Important Limitations

This procedure does not establish that:

- The grid adequately resolves the continuous posterior.
- Every relevant posterior mode is represented.
- The historical parameter domain is complete.
- The chosen grid provides sufficient numerical integration accuracy.
- Finite candidate probabilities are exact continuous point probabilities.
- The current library automatically refines the grid.
- The library provides a certified continuous optimisation procedure.

### Mathematical Interpretation

Finite RBIA can be used as a component in an externally constructed discretisation of a continuous historical inverse problem.

That does not make the existing public API a native continuous Bayesian inference engine.

---

## 68. Truncation of an Unbounded Historical Parameter Space

Suppose a continuous posterior measure is defined on an unbounded parameter space.

Let A be a measurable retained region with

$$
\mu^x(A)>0.
$$

Define the truncated posterior by

$$
\mu_A^x(C)=\frac{\mu^x(C\cap A)}{\mu^x(A)}.
$$

### Theorem 68.1 — Exact Posterior Truncation Error

$$
D_{\mathrm{TV}}(\mu^x,\mu_A^x)=1-\mu^x(A).
$$

**Equation (38).**

### Proof

Let

$$
p_A=\mu^x(A).
$$

The truncated posterior has density relative to the complete posterior

$$
\frac{d\mu_A^x}{d\mu^x}(t)=\frac{\mathbf{1}_A(t)}{p_A}.
$$

Therefore,

$$
D_{\mathrm{TV}}(\mu^x,\mu_A^x)=\frac12\int\left|1-\frac{\mathbf{1}_A(t)}{p_A}\right|\mu^x(dt).
$$

Inside A, the integrand equals

$$
\frac1{p_A}-1.
$$

Its integral over A equals

$$
1-p_A.
$$

Outside A, the integrand equals one.

Its integral over the complement is also

$$
1-p_A.
$$

Taking half their sum gives

$$
D_{\mathrm{TV}}(\mu^x,\mu_A^x)=1-p_A.
$$

**Q.E.D.**

### Corollary 68.1 — Certified Tail Truncation

If the omitted posterior mass is no greater than epsilon, then the truncation total variation error is no greater than epsilon.

### Remark 68.1 — Prior Tail Mass Is Not Posterior Tail Mass

A region with small prior probability can receive substantial posterior probability if the observation likelihood strongly favours it.

A small omitted prior mass alone is insufficient to certify a small posterior truncation error.

---

## 69. Monte Carlo Approximation of Parameter-Marginalised Likelihoods

Suppose the historical marginal likelihood is

$$
L_h(x)=\mathbb E_{\theta\mid H_h}[f(x\mid H_h,\theta)].
$$

Draw independent parameter samples

$$
\theta_1,\ldots,\theta_M\sim\mu_h.
$$

Define

$$
\widehat L_{h,M}(x)=\frac1M\sum_{i=1}^{M}f(x\mid H_h,\theta_i).
$$

### Theorem 69.1 — Unbiased Marginal Likelihood Estimation

If the likelihood expectation is finite,

$$
\mathbb E[\widehat L_{h,M}(x)]=L_h(x).
$$

### Proof

By linearity of expectation,

$$
\mathbb E[\widehat L_{h,M}]=\frac1M\sum_{i=1}^{M}\mathbb E[f(x\mid H_h,\theta_i)].
$$

Each expectation equals the historical marginal likelihood.

Therefore, their average also equals that likelihood.

**Q.E.D.**

### Theorem 69.2 — Monte Carlo Variance

If the likelihood random variable has finite variance,

$$
\mathrm{Var}(\widehat L_{h,M})=\frac1M\mathrm{Var}_{\theta\mid H_h}(f(x\mid H_h,\theta)).
$$

### Proof

Independence makes the covariance terms between distinct sample contributions vanish.

The variance of their average is therefore the individual variance divided by M.

**Q.E.D.**

### Corollary 69.1 — Strong Consistency

Under the integrability assumptions of the strong law of large numbers,

$$
\widehat L_{h,M}(x)\to L_h(x)
$$

almost surely as M tends to infinity.

### Corollary 69.2 — Posterior Approximation Consistency

For a finite historical space, if the estimated likelihoods converge to their exact values and the exact evidence is positive and finite, then the corresponding normalised posterior estimates converge almost surely to the exact posterior.

This follows from continuity of finite normalisation at a positive denominator.

### Important Qualification

An unbiased estimator of each unnormalised likelihood does not generally produce an unbiased estimator of the normalised posterior.

Posterior normalisation involves a ratio of random quantities.

### Numerical Limitation

Prior-based Monte Carlo integration can be inefficient when the realised observation favours a very narrow region of the uncertain parameter space.

More advanced integration methods may then be required.

---

## 70. Importance Sampling for Continuous Historical Inference

Suppose the prior possesses density rho and define the unnormalised posterior density

$$
u(t)=L_x(t)\rho(t).
$$

Let q be a proposal probability density that is positive wherever u is positive, except possibly on sets of measure zero.

Draw independent samples

$$
T_i\sim q.
$$

Define the importance weight

$$
W_i=\frac{u(T_i)}{q(T_i)}.
$$

### Theorem 70.1 — Importance Sampling Evidence Identity

$$
Z(x)=\mathbb E_q[W].
$$

### Proof

By the definition of expectation,

$$
\mathbb E_q[W]=\int\frac{u(t)}{q(t)}q(t)\,dt.
$$

The proposal density cancels wherever the weight is defined.

The support condition ensures that no positive target mass is omitted.

Therefore,

$$
\mathbb E_q[W]=\int u(t)\,dt=Z(x).
$$

**Q.E.D.**

### Theorem 70.2 — Posterior Expectation Representation

For integrable g,

$$
\mathbb E[g(T)\mid x]=\frac{\mathbb E_q[g(T)W]}{\mathbb E_q[W]}.
$$

### Proof

The numerator equals

$$
\int g(t)u(t)\,dt.
$$

The denominator equals Z.

Their ratio is the posterior expectation formula.

**Q.E.D.**

### Self-Normalised Estimator

The corresponding sample approximation is

$$
\widehat E_M[g]=\frac{\sum_{i=1}^{M}W_ig(T_i)}{\sum_{i=1}^{M}W_i}.
$$

### Corollary 70.1 — Strong Consistency

Under finite absolute first moments for the relevant weighted quantities and positive finite evidence,

$$
\widehat E_M[g]\to\mathbb E[g(T)\mid x]
$$

almost surely.

### Remark 70.1 — Numerical Weight Degeneracy

A proposal distribution that poorly overlaps the posterior may produce highly concentrated importance weights.

A common weight-based diagnostic is

$$
\mathrm{ESS}=\frac{(\sum_iW_i)^2}{\sum_iW_i^2}.
$$

This effective sample-size statistic is a diagnostic rather than a universal accuracy certificate.

### Implementation Status

RBIA v0.1.3 does not implement a general importance-sampling posterior engine.

---

## 71. Local Laplace Approximation

Consider a smooth continuous posterior density written in the form

$$
\rho(\theta\mid x)\propto e^{-\mathcal J(\theta)}.
$$

Suppose theta-star is an interior local minimum of the objective satisfying

$$
\nabla\mathcal J(\theta_\ast)=0.
$$

Assume the Hessian

$$
H=\nabla^2\mathcal J(\theta_\ast)
$$

is positive definite.

### Proposition 71.1 — Local Quadratic Posterior Approximation

A second-order Taylor expansion gives

$$
\mathcal J(\theta)\approx\mathcal J(\theta_\ast)+\frac12(\theta-\theta_\ast)^\top H(\theta-\theta_\ast).
$$

Therefore, the corresponding local Gaussian approximation is

$$
\rho(\theta\mid x)\approx\mathcal N(\theta_\ast,H^{-1}).
$$

**Equation (39).**

### Derivation

Taylor expansion around the stationary point removes the linear term.

Substituting the quadratic approximation into the unnormalised posterior gives

$$
e^{-\mathcal J(\theta)}\approx e^{-\mathcal J(\theta_\ast)}\exp\left[-\frac12(\theta-\theta_\ast)^\top H(\theta-\theta_\ast)\right].
$$

The leading constant does not depend on theta.

The remaining expression is proportional to a Gaussian density with mean theta-star and covariance H inverse.

### Important Qualification

This is a local approximation, not a general exact posterior identity.

It may be unreliable when:

- Several posterior modes exist.
- The parameter lies near a constraint boundary.
- The Hessian is singular or nearly singular.
- The posterior is strongly asymmetric.
- The posterior possesses heavy tails.
- The likelihood contains structural confounding.
- The quadratic approximation is poor outside a small neighbourhood.

A global or asymptotic Laplace accuracy result requires additional concentration and regularity assumptions.

### Implementation Status

The current RBIA API does not provide continuous MAP optimisation or Laplace posterior approximation.

---

# Part VII — Generalised Missingness and Model Validity

---

## 72. Informative Missingness

Let R be a random observation mask.

The observed evidence includes both:

$$
X_O=x_O
$$

and the realised missingness pattern R.

The existing RBIA inference procedure excludes unavailable feature values.

This is appropriate under the stated ignorable missingness assumptions.

However, missingness itself may contain historical information.

### Theorem 72.1 — General Missingness-Aware Historical Posterior

$$
P(H_h\mid x_O,R=r)=\frac{\pi_hf_h(x_O,r)}{\sum_g\pi_gf_g(x_O,r)},
$$

where

$$
f_h(x_O,r)=\int f_h(x_O,x_U)P(R=r\mid x_O,x_U,H_h)\,dx_U.
$$

**Equation (40).**

### Proof

The complete joint observation and missingness model is

$$
f_h(x)P(R=r\mid x,H_h).
$$

The unavailable measurement values are not observed.

Marginalising them requires integrating the complete joint model over x-U.

This gives the observed-data and missingness likelihood f-h of x-O and r.

Substitution into Bayes' theorem establishes Equation (40).

**Q.E.D.**

### Mathematical Interpretation

An unavailable measurement can affect historical inference through the probability that it became unavailable.

Ignoring this mechanism is not universally valid.

---

## 73. Sufficient Condition for Missingness Ignorability

Suppose the missingness mechanism satisfies

$$
P(R=r\mid x_O,x_U,H_h)=g(r,x_O)
$$

for every history and unavailable measurement value.

### Theorem 73.1 — Common Missingness Factor Cancellation

Whenever the observed evidence has positive probability density,

$$
P(H_h\mid x_O,R=r)=P(H_h\mid x_O)
$$

where the right-hand side is calculated using the ordinary marginal observation likelihood.

### Proof

Substitute the missingness mechanism into Equation (40):

$$
f_h(x_O,r)=\int f_h(x_O,x_U)g(r,x_O)\,dx_U.
$$

The missingness factor is independent of x-U.

Therefore,

$$
f_h(x_O,r)=g(r,x_O)f_h(x_O).
$$

The factor is also independent of historical identity.

It consequently cancels from the posterior numerator and denominator.

**Q.E.D.**

### Corollary 73.1 — Completely Missing Observations

When no feature values are observed and the realised mask is independent of historical identity under the stated condition,

$$
P(H_h\mid R=r)=\pi_h.
$$

### Remark 73.1 — History-Dependent Missingness

If

$$
P(R=r\mid x,H_h)
$$

depends on historical identity after accounting for the available measurements, the missingness factor need not cancel.

---

## 74. Worked Informative Missingness Example

Consider two equally probable historical hypotheses.

Assume one measurement is completely unavailable.

Suppose its probability of being missing is

$$
P(R=0\mid H_1)=0.9
$$

and

$$
P(R=0\mid H_2)=0.1.
$$

The prior probabilities are

$$
\pi_1=\pi_2=\frac12.
$$

### Theorem 74.1 — Historical Posterior From Missingness Alone

For the observed missingness event,

$$
P(H_1\mid R=0)=0.9
$$

and

$$
P(H_2\mid R=0)=0.1.
$$

### Proof

Bayes' theorem gives

$$
P(H_1\mid R=0)=\frac{(1/2)(0.9)}{(1/2)(0.9)+(1/2)(0.1)}.
$$

Simplifying,

$$
P(H_1\mid R=0)=0.9.
$$

The complementary historical probability is 0.1.

**Q.E.D.**

### Interpretation

No numerical measurement value is available.

Nevertheless, the missingness pattern contains historical evidence because the two histories have different missingness probabilities.

The ordinary RBIA all-missing posterior would instead equal the supplied prior.

This difference reflects the assumed missingness model, not a contradiction of Bayes' theorem.

---

## 75. Structural Model Discrepancy

A historical forward model may be mathematically specified but scientifically incomplete.

Suppose the actual measurement process is better represented by

$$
X=G(H,\theta)+\delta(H,\theta)+\epsilon,
$$

where delta denotes model discrepancy.

Examples include:

- Unmodelled historical processes.
- Incorrect attenuation laws.
- Nonlinear interactions between historical events.
- Unaccounted environmental effects.
- Systematic calibration bias.
- Missing event signatures.

If delta is omitted, the fitted likelihood may incorrectly attribute model discrepancy to one of the supplied historical candidates.

### Proposition 75.1 — Gaussian Discrepancy Marginalisation

Suppose a random discrepancy vector satisfies

$$
\delta\mid H_h\sim\mathcal N(d_h,V_{\delta,h})
$$

and is independent of Gaussian measurement noise.

Then for a known forward mean m-h,

$$
X\mid H_h\sim\mathcal N(m_h+d_h,\Sigma_h+V_{\delta,h}).
$$

### Proof

The observation is a deterministic mean plus the sum of two independent Gaussian vectors.

Their expectations and covariance matrices add.

The resulting distribution is Gaussian.

**Q.E.D.**

### Scientific Limitation

An overly flexible discrepancy model can also absorb genuine historical signal.

Historical parameters and model discrepancy may become confounded.

Introducing a discrepancy distribution therefore requires independent scientific constraints and validation.

It is not an automatic solution to an incorrect forward model.

---

## 76. Finite Candidate Incompleteness

Suppose the actual history is absent from the supplied historical space:

$$
H_{\mathrm{true}}\notin\mathcal H.
$$

The finite RBIA posterior is still normalised over the supplied candidates:

$$
\sum_{h=1}^{K}p_h(x)=1.
$$

### Proposition 76.1 — Conditional Nature of Historical Normalisation

A posterior distribution normalised over a supplied finite historical space does not establish that the actual history belongs to that space.

### Proof

The normalisation identity follows algebraically from the Bayesian weights:

$$
p_h=\frac{\pi_hL_h}{\sum_g\pi_gL_g}.
$$

Summing over the supplied candidates gives one whenever the denominator is positive.

This calculation does not contain a test of whether the candidate list exhausts the actual physical historical possibilities.

Therefore, normalisation alone cannot establish historical completeness.

**Q.E.D.**

### Mathematical Interpretation

A finite model can assign high probability to the best available explanation even when every available explanation is incorrect.

Relative preference within the candidate space must be distinguished from absolute adequacy of the candidate space.

---

## 77. Posterior Concentration Under Model Misspecification

Suppose repeated observations

$$
X_1,\ldots,X_n
$$

are independently generated from an actual probability law Q.

The fitted historical candidate densities are

$$
f_1,\ldots,f_K.
$$

Assume:

- K is finite.
- The relevant prior weights are strictly positive.
- Candidate log-likelihood ratios are Q-integrable.
- All relevant candidate densities are positive Q-almost surely.
- The KL divergences used below are finite.

The repeated-observation posterior is

$$
p_h^{(n)}=\frac{\pi_h\prod_{i=1}^{n}f_h(X_i)}{\sum_g\pi_g\prod_{i=1}^{n}f_g(X_i)}.
$$

### Theorem 77.1 — Asymptotic Posterior Odds Under Misspecification

For supported histories a and b,

$$
\frac1n\log\frac{p_a^{(n)}}{p_b^{(n)}}\to D_{\mathrm{KL}}(Q\Vert P_b)-D_{\mathrm{KL}}(Q\Vert P_a)
$$

almost surely.

**Equation (41).**

### Proof

The posterior odds are

$$
\frac{p_a^{(n)}}{p_b^{(n)}}=\frac{\pi_a}{\pi_b}\prod_{i=1}^{n}\frac{f_a(X_i)}{f_b(X_i)}.
$$

Taking logarithms and dividing by n,

$$
\frac1n\log\frac{p_a^{(n)}}{p_b^{(n)}}=\frac1n\log\frac{\pi_a}{\pi_b}+\frac1n\sum_{i=1}^{n}\log\frac{f_a(X_i)}{f_b(X_i)}.
$$

The fixed prior log-odds divided by n converge to zero.

By the strong law of large numbers, the second term converges almost surely to

$$
\mathbb E_Q\left[\log\frac{f_a(X)}{f_b(X)}\right].
$$

Using the relative entropy identities,

$$
D_{\mathrm{KL}}(Q\Vert P_b)-D_{\mathrm{KL}}(Q\Vert P_a)=\mathbb E_Q\left[\log\frac{f_a(X)}{f_b(X)}\right].
$$

Combining the limits proves Equation (41).

**Q.E.D.**

### Corollary 77.1 — Unique KL-Minimising Candidate

Suppose one supported candidate a satisfies

$$
D_{\mathrm{KL}}(Q\Vert P_a)<D_{\mathrm{KL}}(Q\Vert P_b)
$$

for every other supported candidate b.

Then

$$
p_a^{(n)}\to1
$$

almost surely.

### Proof

The limiting posterior log-odds growth rate favouring a over every competitor is strictly positive.

Therefore,

$$
\frac{p_b^{(n)}}{p_a^{(n)}}\to0.
$$

Because the historical candidate space is finite,

$$
p_a^{(n)}=\frac1{1+\sum_{b\neq a}p_b^{(n)}/p_a^{(n)}}\to1.
$$

**Q.E.D.**

### Scientific Significance

Posterior concentration can occur around the statistically closest available model even when the actual data-generating law is absent.

Increasing evidence does not automatically correct structural model misspecification.

Instead, it can increase confidence in an incorrect but relatively better candidate.

### Implementation Scope

This theorem concerns repeated evidence about a shared historical hypothesis.

The ordinary RBIA row-wise prediction interface does not automatically accumulate independent observation rows into such a shared-history posterior.

---

## 78. An Explicit Unknown-History Component

One possible extension is to include an additional candidate

$$
H_0
$$

representing an alternative or unknown historical explanation.

Assign it positive prior mass pi-zero and a specified conditional observation likelihood L-zero.

Then

$$
P(H_0\mid x)=\frac{\pi_0L_0(x)}{\pi_0L_0(x)+\sum_{h=1}^{K}\pi_hL_h(x)}.
$$

### Proposition 78.1 — Expanded Historical Normalisation

If all candidate densities are valid, the expanded prior is normalised and the evidence is positive and finite, the resulting posterior is normalised over the K-plus-one candidate histories.

This follows directly from the finite Bayes formula.

### Important Scientific Limitation

An unknown-history component must itself possess a scientifically and mathematically meaningful observation model.

Adding a broad or arbitrary distribution does not guarantee detection of every unrepresented historical event.

The resulting unknown-history probability depends on:

- Its prior probability.
- Its conditional observation distribution.
- The supplied competing historical models.
- The observed evidence.

### Implementation Scope

A caller can manually supply an additional finite candidate within the currently supported observation model.

However, RBIA does not provide a dedicated unknown-event discovery or open-world historical detection algorithm.

---

## 79. Posterior Predictive Model Assessment

Let p-h denote the posterior historical probabilities.

Suppose X-new is a future independent replicate measurement conditional on the same history.

The finite posterior predictive density is

$$
f(x_{\mathrm{new}}\mid x)=\sum_hp_h(x)f(x_{\mathrm{new}}\mid H_h).
$$

### Theorem 79.1 — Posterior Predictive Normalisation

$$
\int f(x_{\mathrm{new}}\mid x)\,dx_{\mathrm{new}}=1.
$$

### Proof

Integrate the finite mixture:

$$
\int f(x_{\mathrm{new}}\mid x)\,dx_{\mathrm{new}}=\sum_hp_h(x)\int f(x_{\mathrm{new}}\mid H_h)\,dx_{\mathrm{new}}.
$$

Every conditional density integrates to one.

Therefore, the result equals

$$
\sum_hp_h(x)=1.
$$

**Q.E.D.**

### General Parameter-Uncertainty Version

When shared parameters are also uncertain,

$$
f(x_{\mathrm{new}}\mid x)=\sum_h\int f(x_{\mathrm{new}}\mid H_h,\theta)\,P(H_h,d\theta\mid x),
$$

under the appropriate conditional independence assumption.

### Scientific Interpretation

Posterior predictive assessment examines whether the fitted historical model generates observations resembling the observed system.

It can reveal inadequate variability, correlation, tail behaviour or unmodelled structure.

However, successful predictive agreement does not prove unique historical causation or model correctness.

Several different historical explanations can generate similar predictive distributions.

---

## 80. Bayesian Calibration Under the Assumed Model

Suppose a historical hypothesis is generated from the specified prior and observations are generated from the corresponding specified likelihood.

Let

$$
p_h(X)=P(H=H_h\mid X).
$$

Define the historical indicator

$$
Y_h=\mathbf{1}_{\{H=H_h\}}.
$$

### Theorem 80.1 — Model-Internal Posterior Calibration

$$
\mathbb E[Y_h\mid p_h(X)]=p_h(X).
$$

### Proof

By definition of conditional probability,

$$
\mathbb E[Y_h\mid X]=p_h(X).
$$

Because p-h is a measurable function of X, apply the tower property:

$$
\mathbb E[Y_h\mid p_h(X)]=\mathbb E[\mathbb E[Y_h\mid X]\mid p_h(X)].
$$

Substitution gives

$$
\mathbb E[Y_h\mid p_h(X)]=\mathbb E[p_h(X)\mid p_h(X)].
$$

The conditional expectation of a measurable quantity given itself equals that quantity.

Therefore,

$$
\mathbb E[Y_h\mid p_h(X)]=p_h(X).
$$

**Q.E.D.**

### Important Limitation

The theorem assumes that the data-generating process matches the specified Bayesian model.

If the real historical prior, forward process or observation likelihood differs from the assumed model, external calibration need not hold.

Simulation-based calibration and numerical verification do not independently establish real-world calibration.

See [Information Theory and Calibration](12-information.md).

---

# Part VIII — Causal and Scientific Limitations

---

## 81. Historical Inference Is Not Automatically Causal Inference

The RBIA posterior represents a conditional historical probability under a specified probabilistic model:

$$
P(H_h\mid X=x).
$$

This quantity is not generally equivalent to an interventional distribution of the form

$$
P(X\mid\mathrm{do}(H_h)).
$$

Conditional association describes how observed quantities vary across historical hypotheses.

Interventional inference describes how an outcome would change under a specified manipulation of its causal generating process.

### Mathematical Distinction

A causal interpretation requires additional assumptions concerning:

- The causal structure of the historical system.
- Confounding variables.
- Selection mechanisms.
- Temporal ordering.
- Intervention definitions.
- Invariance of structural mechanisms.

Bayes' theorem alone does not establish these assumptions.

---

## 82. Counterexample: Observational Equivalence With Different Causal Structures

Consider two binary variables H and X.

Let U be a Bernoulli random variable with probability one-half.

### Model A — Direct Causal Effect

Define

$$
H=U,
$$

$$
X=H.
$$

### Model B — Common-Cause Association

Define

$$
H=U,
$$

$$
X=U.
$$

### Theorem 82.1 — Identical Observational Distributions

Both models satisfy

$$
P(H=0,X=0)=\frac12
$$

and

$$
P(H=1,X=1)=\frac12.
$$

The other two joint outcomes have probability zero.

### Proof

In both models,

$$
H=X=U
$$

under their ordinary observational structural equations.

The joint probability distribution therefore follows directly from the Bernoulli distribution of U.

**Q.E.D.**

### Corollary 82.1 — Identical Historical Conditional Probabilities

In both models,

$$
P(H=1\mid X=1)=1.
$$

### Theorem 82.2 — Different Intervention Responses

Under an intervention fixing H equal to one, Model A gives

$$
P(X=1\mid\mathrm{do}(H=1))=1.
$$

Model B gives

$$
P(X=1\mid\mathrm{do}(H=1))=\frac12.
$$

### Proof

In Model A, replacing the structural equation for H by the fixed value one causes X, which equals H, to become one.

In Model B, replacing the structural equation for H does not alter U or the equation X equals U.

X therefore retains its Bernoulli probability of one-half.

**Q.E.D.**

### Scientific Conclusion

Identical observational probability laws and identical historical posterior probabilities can coexist with different causal mechanisms.

Observational inference alone is insufficient to determine causal effects.

This binary example illustrates a general causal-identification limitation; it is not proposed as an implemented RBIA Gaussian model.

---

## 83. Historical Signatures Require Independent Scientific Justification

An event signature is a model parameter describing the expected observable effect of a potential historical event.

The mathematical validity of

$$
m_{hj}=b_j+\sum_es_{he}a_{ej}e^{-\lambda_et_{he}}
$$

does not establish that a particular supplied signature accurately represents the corresponding real-world event.

Reliable signature construction may require:

- Controlled experiments.
- Independently documented historical observations.
- Mechanistic scientific models.
- Instrument calibration.
- Longitudinal measurement.
- External validation datasets.
- Appropriate uncertainty quantification.

### Mathematical Interpretation

A historical posterior can be accurate relative to its supplied likelihood while remaining scientifically inaccurate because the likelihood parameters are incorrect.

The forward operator is a mathematical representation of specified historical assumptions.

It is not independent proof that those assumptions describe the physical system.

---

## 84. Historical Dynamics Beyond Additive Exponential Superposition

The existing exponential forward operator assumes additive contributions:

$$
G(H)=b+\sum_eI_e(H).
$$

More general models may include interactions between event contributions.

One possible extension is

$$
G(H)=b+\sum_eI_e(H)+\sum_{e<f}J_{ef}(H),
$$

where J-ef represents an interaction term.

Other extensions may include:

- Non-exponential attenuation.
- Power-law attenuation.
- Multi-stage relaxation.
- Oscillatory responses.
- Saturating response functions.
- Threshold effects.
- Irreversible historical changes.
- Event-order-dependent interactions.
- Time-varying environmental effects.

### Proposition 84.1 — Bayesian Inverse Operator Independence From Forward Formula

The finite Bayesian posterior construction remains mathematically valid for any measurable candidate observation model with valid conditional likelihoods and positive finite normalisation.

### Proof

The Bayesian posterior depends on the candidate likelihoods:

$$
p_h=\frac{\pi_hL_h}{\sum_g\pi_gL_g}.
$$

The algebraic normalisation and probability-measure properties do not require those likelihoods to originate from an exponential forward map.

A different forward operator changes the conditional observation distributions but does not invalidate the Bayesian formula when its assumptions remain satisfied.

**Q.E.D.**

### Implementation Qualification

RBIA accepts directly specified candidate mean matrices.

Consequently, externally constructed non-exponential mean models can be evaluated using the current finite shared-diagonal-Gaussian inference engine.

However, the library does not automatically construct, learn or validate such alternative historical dynamics.

---

## 85. Distinction Between Mathematical Validity, Numerical Verification and Empirical Validity

Three separate levels of evaluation must be maintained.

### Level 1 — Mathematical Validity

Mathematical validity concerns whether the stated results follow from explicitly specified assumptions.

Examples include:

- Posterior normalisation.
- Gaussian likelihood identities.
- Identifiability conditions.
- Forward-model derivatives.
- Stability inequalities.
- Numerical approximation bounds.

### Level 2 — Numerical Verification

Numerical verification concerns whether an implementation evaluates its intended mathematical expressions with appropriate accuracy.

Examples include:

- Independent reference calculations.
- Analytical test cases.
- High-precision numerical comparisons.
- Overflow and underflow testing.
- Permutation and batching tests.
- Adversarial cancellation cases.

### Level 3 — Empirical Validity

Empirical validity concerns whether the mathematical model adequately describes the actual historical system.

Examples include:

- Independently calibrated event signatures.
- Appropriate measurement distributions.
- Realistic parameter uncertainty.
- Historical label reliability.
- Correct specification of missingness.
- External posterior calibration.
- Independent real-world prediction performance.

### Logical Distinction

A mathematically valid formula can be implemented inaccurately.

A numerically accurate implementation can evaluate an empirically incorrect model.

An empirically useful model can possess limitations outside its validated domain.

Success at one level does not establish universal success at the others.

---

## 86. Requirements for Future Full-Covariance Implementation

A future full-covariance RBIA extension would require:

1. Validation of covariance matrix dimensions.
2. Symmetry verification.
3. Positive-definiteness verification.
4. Numerically reliable covariance factorisation.
5. Stable logarithmic determinant evaluation.
6. Covariance-aware residual calculations.
7. Correct observed-submatrix extraction.
8. Appropriate handling of missingness patterns.
9. Shared and history-dependent covariance distinctions.
10. Generalised observational equivalence diagnostics.
11. Generalised likelihood-contrast numerical safeguards.
12. Independent reference calculations.
13. Extreme covariance and conditioning tests.
14. External statistical calibration.

Covariance estimation would introduce further statistical requirements, including sufficient calibration data and appropriate regularisation.

The mathematical derivations in this document establish the intended equations but do not supply the complete numerical implementation or verification suite.

---

## 87. Requirements for Future Parameter-Uncertainty Implementation

A parameter-marginalised extension would require:

- Explicit parameter probability measures.
- Scientifically appropriate parameter constraints.
- Calibration-conditioned prior construction.
- Distinction between shared and independent parameter uncertainty.
- Analytical integration where available.
- Numerical integration where necessary.
- Stable marginal likelihood estimation.
- Posterior approximation diagnostics.
- Correct treatment of hierarchical dependence.
- Independent numerical and statistical validation.

Parameter uncertainty should not be represented merely by adding arbitrary measurement variance unless a justified propagation model establishes that approximation.

---

## 88. Requirements for Future Continuous Historical Inference

A continuous historical inference extension would require:

- A precisely specified historical parameter space.
- Appropriate reference measures and prior distributions.
- Measurable and scientifically justified forward maps.
- Posterior normalisation analysis.
- Parameter constraint handling.
- Structural and practical identifiability analysis.
- Continuous optimisation or sampling algorithms.
- Numerical integration or posterior approximation.
- Multimodal posterior assessment.
- Convergence and error diagnostics.
- Stable treatment of extreme likelihoods.
- External validation of historical age and parameter estimates.

Potential computational approaches include:

- Adaptive numerical quadrature.
- Importance sampling.
- Markov chain Monte Carlo.
- Sequential Monte Carlo.
- Laplace approximation.
- Variational inference.
- Adaptive historical parameter grids.

Each approach introduces its own approximation, convergence and numerical reliability requirements.

No one method should be assumed universally appropriate for every historical inverse problem.

---

## 89. Proposed Mathematical Research Directions

The existing RBIA framework provides a tractable finite probabilistic formulation.

Potential research directions include:

### 89.1 — Correlated Historical Evidence

Develop covariance-aware historical likelihoods and investigate how measurement dependence affects posterior calibration.

### 89.2 — Signature Uncertainty

Construct hierarchical models that propagate independently estimated event-signature uncertainty.

### 89.3 — Continuous Event Timing

Develop continuous posterior distributions over historical event ages rather than only externally enumerated discrete ages.

### 89.4 — Joint Event Identification

Investigate joint inference of event presence, strength, age and decay parameters under identifiable measurement designs.

### 89.5 — Complementary Measurement Channels

Study measurement channels possessing distinct historical attenuation mechanisms to resolve structural parameter confounding.

### 89.6 — Historical Information Horizons

Investigate the relationship between attenuation, measurement precision, repeated observations and practical age distinguishability.

### 89.7 — Model Discrepancy

Develop scientifically constrained discrepancy models for unrepresented historical effects.

### 89.8 — Unknown Historical Events

Investigate explicit probabilistic models for unlisted histories and open-world historical reconstruction.

### 89.9 — Computational Candidate Reduction

Develop certified historical candidate pruning, equivalence-class compression and adaptive discretisation.

### 89.10 — Numerical Certification

Develop interval or other certified numerical methods for historical forward calculations and sensitive posterior comparisons.

### 89.11 — External Empirical Validation

Evaluate historical reconstruction using independently documented events, calibrated signatures and realistic missingness mechanisms.

### Research Scope

These are proposed directions.

Their inclusion does not imply successful implementation, empirical confirmation or mathematical novelty.

---

## 90. Implementation Status of the Generalised Framework

| Mathematical component | Status in RBIA v0.1.3 |
|---|---|
| Finite historical hypothesis space | Implemented |
| Directly specified historical mean matrix | Implemented |
| Exponential forward construction | Implemented |
| Shared diagonal Gaussian covariance | Implemented |
| Fixed historical prior weights | Implemented |
| Ignorable missing-feature marginalisation | Implemented |
| Batched historical posterior calculation | Implemented |
| Exact represented-mean equivalence diagnostic | Implemented |
| Prior sensitivity diagnostic | Implemented |
| Generative simulation | Implemented |
| External construction of alternative mean models | Supported through supplied means |
| Native shared full-covariance likelihood | Not implemented |
| History-dependent covariance | Not implemented |
| Covariance learning | Not implemented |
| Generalised covariance-aware equivalence diagnostic | Not implemented |
| Conditional Gaussian missing-value prediction | Not implemented |
| Explicit informative missingness model | Not implemented |
| Uncertain signature marginalisation | Not implemented |
| Parameter-marginalised likelihood integration | Not implemented |
| Hierarchical parameter inference | Not implemented |
| Joint calibration and historical inference | Not implemented |
| Native continuous historical posterior | Not implemented |
| Automatic continuous age estimation | Not implemented |
| Continuous Fisher information diagnostic | Derived theoretical property |
| Native continuous MAP optimisation | Not implemented |
| Gauss-Newton historical optimisation | Not implemented |
| Laplace posterior approximation | Not implemented |
| Importance sampling posterior engine | Not implemented |
| Markov chain Monte Carlo posterior engine | Not implemented |
| Adaptive continuous historical grids | Not implemented |
| Dedicated unknown-event discovery | Not implemented |
| Open-world historical detection | Not implemented |
| Automatic causal inference | Not implemented |
| Certified universal numerical accuracy | Not established |
| Universal empirical historical validity | Not established |

---

## 91. Mathematical Boundary Conditions

| Condition | Mathematical consequence |
|---|---|
| Shared covariance across histories | Gaussian determinant factors cancel |
| History-dependent covariance | Determinant terms generally remain |
| Equal means but unequal covariance | Histories may remain distinguishable |
| Equal Gaussian means and covariance | Identical conditional Gaussian laws |
| Singular covariance | Ordinary full-dimensional Gaussian density formula is invalid |
| Shared positive-definite covariance | Mahalanobis whitening is available |
| Positive correlation in a common signal direction | Independent-feature modelling can inflate evidence |
| Missing correlated features | Marginal likelihood uses the observed covariance submatrix |
| No available measurements under ignorable missingness | Posterior equals prior |
| History-dependent missingness | Missingness itself may provide historical evidence |
| Deterministic parameter distribution | Fixed-parameter likelihood is recovered |
| Affine Gaussian parameter uncertainty | Marginal observation law is Gaussian |
| Nonlinear uncertain forward map | Marginal observation law is generally non-Gaussian |
| Shared uncertain parameters across observations | Marginal observation dependence may arise |
| Proper prior and bounded positive likelihood | Posterior normalisation is positive and finite |
| Absolutely continuous historical posterior | Individual parameter values have probability zero |
| Prior-excluded parameter region | Posterior region probability remains zero |
| Injective shared-covariance forward map | Global structural identifiability |
| Full-column-rank forward Jacobian | Sufficient local injectivity |
| Rank deficiency at one point | Loss of first-order information; not necessarily non-identifiability |
| Positive exponential decay | Age information decreases exponentially with age |
| Zero event strength | No age information from that event |
| Zero decay rate | No age information from attenuation |
| Unknown strength and age with one decay mechanism | Exact structural confounding |
| Distinct known decay mechanisms | May break strength-age confounding |
| Proper Gaussian prior | Can regularise underdetermined linear inverse problems |
| Nonlinear reparameterisation | Posterior density mode may change |
| Continuous grid refinement under stated assumptions | Weak posterior approximation convergence |
| Finite point-mass grid versus continuous posterior | Total variation distance remains one |
| Omitted continuous posterior mass epsilon | Exact truncation TV error epsilon |
| Actual history absent from candidate space | Posterior still normalises over supplied candidates |
| Unique closest candidate under KL misspecification | Repeated-evidence posterior may concentrate on it |
| Observationally equivalent causal models | Historical probabilities do not identify causal effects |

---

## 92. Summary of Principal Mathematical Results

### 92.1 — General Gaussian Observation Model

$$
X\mid H_h\sim\mathcal N_D(m_h,\Sigma_h).
$$

### 92.2 — General Gaussian Log-Likelihood

$$
\log L_h=-\frac D2\log(2\pi)-\frac12\log\det(\Sigma_h)-\frac12q_h.
$$

### 92.3 — History-Dependent Gaussian Posterior

$$
p_h=\frac{\pi_h\det(\Sigma_h)^{-1/2}e^{-q_h/2}}{\sum_g\pi_g\det(\Sigma_g)^{-1/2}e^{-q_g/2}}.
$$

### 92.4 — Generalised Posterior Log-Odds

$$
\log\frac{p_a}{p_b}=\log\frac{\pi_a}{\pi_b}-\frac12\log\frac{\det(\Sigma_a)}{\det(\Sigma_b)}-\frac12(q_a-q_b).
$$

### 92.5 — Gaussian Observational Equivalence

$$
P_a=P_b\iff(m_a=m_b,\ \Sigma_a=\Sigma_b).
$$

### 92.6 — General Gaussian Relative Entropy

$$
D_{\mathrm{KL}}(P_a\Vert P_b)=\frac12\left[\mathrm{tr}(\Sigma_b^{-1}\Sigma_a)+(m_b-m_a)^\top\Sigma_b^{-1}(m_b-m_a)-D+\log\frac{\det(\Sigma_b)}{\det(\Sigma_a)}\right].
$$

### 92.7 — Correlated Common-Direction Mahalanobis Separation

$$
d_{\mathrm{true}}^2=\frac{D\Delta^2}{\sigma^2[1+(D-1)\rho]}.
$$

### 92.8 — Independence-Model Evidence Inflation

For the specified equicorrelated common-direction model,

$$
\frac{d_{\mathrm{ind}}^2}{d_{\mathrm{true}}^2}=1+(D-1)\rho.
$$

### 92.9 — Gaussian Observed-Data Marginal

$$
X_O\mid H_h\sim\mathcal N_d(m_{h,O},\Sigma_{h,OO}).
$$

### 92.10 — Conditional Unavailable-Feature Mean

$$
\mu_{U\mid O}=m_U+\Sigma_{UO}\Sigma_{OO}^{-1}(x_O-m_O).
$$

### 92.11 — Conditional Unavailable-Feature Covariance

$$
\Sigma_{U\mid O}=\Sigma_{UU}-\Sigma_{UO}\Sigma_{OO}^{-1}\Sigma_{OU}.
$$

### 92.12 — Parameter-Marginalised Likelihood

$$
L_h(x)=\int f(x\mid H_h,\theta)\mu_h(d\theta).
$$

### 92.13 — Marginalised Historical Posterior

$$
p_h(x)=\frac{\pi_h\int f(x\mid H_h,\theta)\mu_h(d\theta)}{\sum_g\pi_g\int f(x\mid H_g,\theta)\mu_g(d\theta)}.
$$

### 92.14 — Total Parameter-Uncertainty Covariance

$$
\mathrm{Cov}(X\mid H_h)=\mathbb E[\Sigma_h(\theta)\mid H_h]+\mathrm{Cov}(m_h(\theta)\mid H_h).
$$

### 92.15 — Exact Affine Gaussian Uncertainty Propagation

$$
X\mid H_h\sim\mathcal N(c_h+B_h\mu_{\theta,h},\Sigma_h+B_hV_{\theta,h}B_h^\top).
$$

### 92.16 — First-Order Nonlinear Covariance Approximation

$$
\mathrm{Cov}(X\mid H_h)\approx\Sigma_h+J_hV_\theta J_h^\top.
$$

### 92.17 — Nonlinear Forward Remainder Bound

Under the stated second-derivative assumptions,

$$
\|m_h(\theta)-m_h(\theta_0)-J_h(\theta-\theta_0)\|_2\leq\frac L2\|\theta-\theta_0\|_2^2.
$$

### 92.18 — Expected Random-Age Imprint

$$
\mathbb E[I(T)]=I_0\mathcal L_T(\lambda).
$$

### 92.19 — Random-Age Imprint Variance

$$
\mathrm{Var}(I(T))=I_0^2[\mathcal L_T(2\lambda)-\mathcal L_T(\lambda)^2].
$$

### 92.20 — Continuous Bayesian Posterior Measure

$$
\mu^x(A)=\frac{\int_A L_x(t)\mu(dt)}{\int_{\mathcal T}L_x(t)\mu(dt)}.
$$

### 92.21 — Continuous Posterior Density

$$
\rho(t\mid x)=\frac{f(x\mid t)\rho(t)}{\int f(x\mid u)\rho(u)\,du}.
$$

### 92.22 — Continuous Posterior Stability

Under the stated shared Gaussian covariance and proper prior assumptions,

$$
x_n\to x\implies D_{\mathrm{TV}}(\mu^{x_n},\mu^x)\to0.
$$

### 92.23 — Likelihood Approximation Error

$$
D_{\mathrm{TV}}(\mu^x,\widetilde\mu^x)\leq\frac{\int|L-\widetilde L|d\mu}{Z}.
$$

### 92.24 — Continuous Global Identifiability

Under shared Gaussian covariance,

$$
P_t=P_u\iff G(t)=G(u).
$$

### 92.25 — Local Fisher Information

$$
\mathcal I(\theta)=J(\theta)^\top\Sigma^{-1}J(\theta).
$$

### 92.26 — Fisher Information Null Space

$$
\ker(\mathcal I)=\ker(J).
$$

### 92.27 — General Gaussian Fisher Information

$$
\mathcal I_{ij}=G_i^\top\Sigma^{-1}G_j+\frac12\mathrm{tr}(\Sigma^{-1}\Sigma_i\Sigma^{-1}\Sigma_j).
$$

### 92.28 — Exponential Age Information

$$
\mathcal I_t(t)=\lambda^2s^2e^{-2\lambda t}a^\top\Sigma^{-1}a.
$$

### 92.29 — Conditional Cramer-Rao Age Bound

$$
\mathrm{Var}(\widehat t)\geq\frac{e^{2\lambda t}}{n\lambda^2s^2a^\top\Sigma^{-1}a}.
$$

This bound requires the stated unbiasedness, independence and regularity conditions.

### 92.30 — Information-Maximising Decay Scale

Under the restricted fixed-age design assumptions,

$$
\lambda^\ast=\frac1t.
$$

### 92.31 — Exact Strength-Age Confounding

$$
se^{-\lambda t}=s'e^{-\lambda t'}
$$

when

$$
s'=se^{\lambda(t'-t)}.
$$

### 92.32 — Dual-Decay Noiseless Age Reconstruction

$$
t=\frac{\log(y_1/a_1)-\log(y_2/a_2)}{\lambda_2-\lambda_1}.
$$

### 92.33 — Continuous MAP Objective

$$
\mathcal J(\theta)=\frac12(x-G(\theta))^\top\Sigma^{-1}(x-G(\theta))-\log\rho(\theta).
$$

### 92.34 — Exact Linear-Gaussian Posterior Covariance

$$
V_{\mathrm{post}}=(V_0^{-1}+A^\top\Sigma^{-1}A)^{-1}.
$$

### 92.35 — Exact Linear-Gaussian Posterior Mean

$$
\theta_{\mathrm{post}}=V_{\mathrm{post}}[V_0^{-1}\theta_0+A^\top\Sigma^{-1}(x-c)].
$$

### 92.36 — Finite Continuous-Grid Approximation

$$
p_h^{(K)}=\frac{w_hL_x(t_h)}{\sum_gw_gL_x(t_g)}.
$$

### 92.37 — Continuous Historical Truncation Error

$$
D_{\mathrm{TV}}(\mu^x,\mu_A^x)=1-\mu^x(A).
$$

### 92.38 — Importance Sampling Posterior Expectation

$$
\mathbb E[g(T)\mid x]=\frac{\mathbb E_q[g(T)W]}{\mathbb E_q[W]}.
$$

### 92.39 — Missingness-Aware Likelihood

$$
f_h(x_O,r)=\int f_h(x_O,x_U)P(R=r\mid x_O,x_U,H_h)\,dx_U.
$$

### 92.40 — Misspecified Posterior Odds Limit

Under the stated repeated-observation assumptions,

$$
\frac1n\log\frac{p_a^{(n)}}{p_b^{(n)}}\to D_{\mathrm{KL}}(Q\Vert P_b)-D_{\mathrm{KL}}(Q\Vert P_a).
$$

### 92.41 — Model-Internal Posterior Calibration

$$
\mathbb E[\mathbf{1}_{\{H=H_h\}}\mid p_h(X)]=p_h(X).
$$

Together, these results establish mathematical pathways from the existing finite historical model toward broader probabilistic historical inverse problems.

---

## 93. General Scientific Limitations

Neither the current framework nor the theoretical extensions established in this document independently prove:

- That every historical event leaves a measurable persistent imprint.
- That all historical imprint dynamics are exponential.
- That additive superposition is universally appropriate.
- That the supplied historical signatures are correct.
- That supplied historical ages are physically meaningful.
- That event strengths and ages are always separately identifiable.
- That measurement noise is Gaussian in every real-world application.
- That measurement features are conditionally independent.
- That covariance matrices are known accurately.
- That Gaussian moment matching preserves complete probability laws.
- That missingness is universally ignorable.
- That a proper posterior establishes unique historical reconstruction.
- That posterior concentration establishes model correctness.
- That regularisation removes structural likelihood ambiguity.
- That a full-rank local Jacobian establishes global injectivity.
- That Fisher information guarantees the existence of an efficient estimator.
- That the Cramer-Rao bound applies to every historical estimation procedure.
- That grid refinement automatically resolves all posterior modes.
- That Monte Carlo approximations are accurate for every finite sample size.
- That a local Gaussian approximation captures a multimodal posterior.
- That prior probabilities are independently scientifically justified.
- That the candidate historical hypothesis space is complete.
- That an unknown-history component detects every omitted explanation.
- That observational equivalence resolves causal ambiguity.
- That posterior historical probabilities establish causation.
- That simulation under the model establishes external calibration.
- That mathematical derivation establishes scientific novelty.
- That RBIA is universally superior to alternative statistical methods.
- That the proposed mathematical extensions are currently implemented.

These limitations define the appropriate interpretation of the RBIA mathematical framework.

They are not contradictions of its conditional mathematical results.

---

## 94. Conclusion of the Mathematical Extensions

Reverse Bayesian Imprinting Analysis currently implements a finite Bayesian historical inverse problem with explicitly supplied candidate means, fixed historical prior weights and shared diagonal Gaussian measurement covariance.

The mathematical construction can be generalised to history-dependent covariance:

$$
X\mid H_h\sim\mathcal N(m_h,\Sigma_h).
$$

In that setting, posterior comparison requires both Mahalanobis residual distances and covariance determinant terms.

Full covariance provides a more general representation of correlated historical measurement evidence.

Under the specified equicorrelated common-signal model, ignoring positive correlation inflates the assumed squared historical separation by

$$
1+(D-1)\rho.
$$

This establishes a concrete mathematical mechanism through which incorrectly independent measurements may produce overly extreme posterior probabilities.

Uncertain historical parameters can be incorporated by marginalising their conditional likelihoods:

$$
L_h(x)=\int f(x\mid H_h,\theta)\mu_h(d\theta).
$$

The resulting observation covariance includes measurement uncertainty and uncertainty propagated through the forward operator.

Continuous historical inference replaces the finite candidate prior distribution by a probability measure:

$$
\mu^x(A)=\frac{\int_A L_x(t)\mu(dt)}{\int_{\mathcal T}L_x(t)\mu(dt)}.
$$

Under appropriate conditions, this defines a normalised posterior measure that varies continuously with the observed measurements.

Continuous identifiability is governed by the injectivity of the parameter-to-observation-law mapping.

Local first-order information is characterised by the Fisher information matrix:

$$
\mathcal I(\theta)=J(\theta)^\top\Sigma^{-1}J(\theta).
$$

For exponential event-age inference,

$$
\mathcal I_t(t)=\lambda^2s^2e^{-2\lambda t}a^\top\Sigma^{-1}a.
$$

This demonstrates the mathematical loss of local age information under progressive exponential attenuation.

When event strength and age are both unknown, their effects may be structurally confounded.

Distinct calibrated attenuation mechanisms can, under suitable assumptions, provide complementary information that resolves this ambiguity.

Bayesian regularisation, analytical Gaussian inversion, numerical quadrature, Monte Carlo integration and local posterior approximations provide additional mathematical tools for generalised historical reconstruction.

Nevertheless, every extension remains conditional on its scientific modelling assumptions.

An accurately evaluated posterior can remain historically incorrect when the actual process is absent from the supplied candidate space.

A highly concentrated posterior does not establish causation or universal historical certainty.

The generalisations established here provide mathematical research directions rather than claims of additional implemented functionality.

---

## 95. Final Synthesis of the RBIA Mathematical Proof Library

The complete mathematical proof library develops the RBIA framework through seventeen connected mathematical subjects.

### I. Mathematical Construction

[Proof 01 — Finite Historical Inverse Problem](01-inverse-problem.md)

Establishes the finite historical probability space, the inverse problem and the existence and interpretation of historical posterior probabilities.

[Proof 02 — Exponential Imprint Dynamics](02-exponential-dynamics.md)

Derives the exponential attenuation law from a specified differential equation and examines its mathematical properties and parameter ambiguities.

[Proof 03 — Multi-Event Forward Operator](03-forward-operator.md)

Develops additive historical superposition and the construction of expected observable imprints.

[Proof 04 — Linear Algebra and Differential Sensitivity](04-linear-algebra.md)

Establishes matrix representations, rank properties, null spaces and forward-model derivatives.

### II. Probability Theory and Bayesian Inference

[Proof 05 — Gaussian Observation Model](05-gaussian-likelihood.md)

Establishes Gaussian likelihood construction, conditional independence, covariance and standardised residual geometry.

[Proof 06 — Bayesian Posterior Inversion](06-bayes.md)

Derives the finite posterior probability distribution, its normalisation and the preservation of exact prior support.

[Proof 07 — Posterior Odds and Decision Theory](07-decision-theory.md)

Develops historical likelihood ratios, posterior decision boundaries and Bayesian decision principles.

[Proof 08 — Missing-Data Marginalisation](08-missing-data.md)

Establishes observed-data likelihood construction, common-feature cancellation and posterior recovery under ignorable missingness.

### III. Historical Identifiability

[Proof 09 — Observational Equivalence](09-identifiability.md)

Develops observational equivalence classes, structural identifiability and historical parameter confounding.

[Proof 10 — Practical Distinguishability](10-distinguishability.md)

Establishes Gaussian separation measures, likelihood overlap and theoretical classification limits.

[Proof 11 — Prior Sensitivity](11-prior-sensitivity.md)

Develops posterior perturbation analysis, total variation distance and sensitivity to alternative prior assumptions.

### IV. Statistical and Information-Theoretic Properties

[Proof 12 — Information Theory](12-information.md)

Connects historical inference with entropy, relative entropy, mutual information, calibration and probabilistic scoring.

[Proof 13 — Generative Simulation](13-simulation.md)

Develops the mathematical structure of synthetic observations, population moments and repeated-evidence posterior consistency.

### V. Numerical and Computational Mathematics

[Proof 14 — Logarithmic Transformations](14-log-space.md)

Establishes logarithmic Bayesian normalisation, softmax invariance, prior support preservation and likelihood contrast calculations.

[Proof 15 — Finite-Precision Numerical Analysis](15-numerical-analysis.md)

Develops floating-point arithmetic, numerical conditioning, adaptive precision, exact rational fallback and error-propagation analysis.

[Proof 16 — Mathematical Invariance and Complexity](16-complexity.md)

Establishes permutation properties, observation batch decomposition, computational resource bounds and candidate-space growth.

### VI. Generalised Historical Inverse Problems

[Proof 17 — Mathematical Extensions](17-extensions.md)

Develops covariance-aware historical inference, parameter uncertainty, continuous Bayesian inversion, information-based identifiability, regularisation, posterior approximation and scientific limitations.

---

## 96. Complete Mathematical Representation

The existing framework can be summarised by the following mathematical sequence.

### Historical Configuration

$$
H_h\in\mathcal H.
$$

### Effective Historical Event Weights

$$
W_{he}=s_{he}e^{-\lambda_et_{he}}.
$$

### Historical Forward Construction

$$
M=\mathbf{1}_Kb^\top+WA.
$$

### Conditional Observation Model

$$
X\mid H_h\sim\mathcal N_D(m_h,\Sigma).
$$

### Available-Feature Likelihood Geometry

$$
q_h(x_O)=\sum_{j\in O}\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
$$

### Bayesian Historical Score

$$
z_h=\log\pi_h-\frac12q_h(x_O).
$$

### Historical Posterior Distribution

$$
p_h(x_O)=\frac{e^{z_h-z_\ast}}{\sum_ge^{z_g-z_\ast}},
$$

where z-star is the maximum supported score.

In exact arithmetic, these expressions define the finite Bayesian historical inverse operator.

The numerical implementation evaluates approximations to these mathematical quantities using the safeguards established in proofs 14 and 15.

The generalised framework replaces fixed likelihoods by appropriate uncertainty-integrated observation models:

$$
L_h(x)=\int f(x\mid H_h,\theta)\mu_h(d\theta).
$$

For continuous historical parameters, the corresponding Bayesian measure is

$$
\frac{d\mu^x}{d\mu}(t)=\frac{L_x(t)}{\int L_x(u)\mu(du)}.
$$

These expressions establish the connection between finite historical inference and broader probabilistic inverse problems.

---

## 97. Final Mathematical and Scientific Statement

Reverse Bayesian Imprinting Analysis is a framework for evaluating historical hypotheses through a specified forward model, observation likelihood and prior probability distribution.

Its finite mathematical construction establishes the conditional posterior probability of each supplied historical hypothesis.

The mathematical proof library establishes properties of that construction, including:

- Existence.
- Normalisation.
- Support preservation.
- Forward sensitivity.
- Observational equivalence.
- Structural identifiability conditions.
- Practical distinguishability.
- Bayesian decision properties.
- Information-theoretic relationships.
- Numerical stability properties.
- Computational resource bounds.
- Conditions for mathematical generalisation.

These properties are derived under explicit mathematical assumptions.

They do not independently establish that the supplied hypotheses exhaust real history, that the forward model is empirically correct or that the inferred historical explanation is causal.

The validity of a historical reconstruction ultimately depends on both the mathematical coherence of the inference framework and the scientific adequacy of its model assumptions.

The established mathematical principles applied throughout this library originate from probability theory, Bayesian statistics, differential equations, linear algebra, numerical analysis, information theory and inverse-problem theory.

No claim is made that those established principles are original discoveries of RBIA.

The framework's mathematical derivations, numerical implementation and empirical performance must be evaluated according to their respective evidence and limitations.

The theoretical extensions documented in proof 17 establish possible directions for future development.

They are not claims of functionality already present in RBIA v0.1.3.

---

## Mathematical References

The generalised framework draws upon established mathematical disciplines:

- Multivariate Gaussian probability.
- Gaussian covariance factorisation.
- Quadratic discriminant analysis.
- Conditional and marginal probability.
- Hierarchical Bayesian inference.
- Measure-theoretic probability.
- Continuous Bayesian inverse problems.
- Gaussian uncertainty propagation.
- Differential calculus.
- Fisher information.
- Structural identifiability.
- Statistical decision theory.
- Bayesian regularisation.
- Numerical integration.
- Importance sampling.
- Laplace approximation.
- Model misspecification.
- Posterior calibration.
- Causal inference.

Suggested foundational references:

- Albert Tarantola,
  *Inverse Problem Theory and Methods for Model Parameter Estimation*,
  SIAM, 2005.

- Jari Kaipio and Erkki Somersalo,
  *Statistical and Computational Inverse Problems*,
  Springer, 2005.

- Andrew M. Stuart,
  *Inverse Problems: A Bayesian Perspective*,
  Acta Numerica, 2010.

- Andrew Gelman and collaborators,
  *Bayesian Data Analysis*,
  Third Edition, CRC Press, 2013.

- George Casella and Roger L. Berger,
  *Statistical Inference*,
  Second Edition, Duxbury, 2002.

- James O. Berger,
  *Statistical Decision Theory and Bayesian Analysis*,
  Second Edition, Springer, 1985.

- T. W. Anderson,
  *An Introduction to Multivariate Statistical Analysis*,
  Third Edition, Wiley, 2003.

- A. W. van der Vaart,
  *Asymptotic Statistics*,
  Cambridge University Press, 1998.

- Roger A. Horn and Charles R. Johnson,
  *Matrix Analysis*,
  Second Edition, Cambridge University Press, 2013.

- Gene H. Golub and Charles F. Van Loan,
  *Matrix Computations*,
  Fourth Edition, Johns Hopkins University Press, 2013.

- Stephen Boyd and Lieven Vandenberghe,
  *Convex Optimization*,
  Cambridge University Press, 2004.

- Nicholas J. Higham,
  *Accuracy and Stability of Numerical Algorithms*,
  Second Edition, SIAM, 2002.

- Thomas M. Cover and Joy A. Thomas,
  *Elements of Information Theory*,
  Second Edition, Wiley, 2006.

- Christian P. Robert and George Casella,
  *Monte Carlo Statistical Methods*,
  Second Edition, Springer, 2004.

- Judea Pearl,
  *Causality: Models, Reasoning, and Inference*,
  Second Edition, Cambridge University Press, 2009.

### Additional References

- [Bayesian Workflow](https://arxiv.org/abs/2011.01808)
- [Validating Bayesian Inference Algorithms with Simulation-Based Calibration](https://arxiv.org/abs/1804.06788)
- [SciPy multivariate Gaussian documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_normal.html)
- [NumPy Cholesky factorisation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html)

---

## Relevant Source and Documentation Files

The following source files implement the current finite framework rather than the complete theoretical generalisations developed in this document.

- [Exponential forward operator](../../src/rbia/models.py)
- [Historical inference implementation](../../src/rbia/inference.py)
- [Numerical validation](../../src/rbia/_validation.py)
- [Historical diagnostics](../../src/rbia/diagnostics.py)
- [Generative simulation](../../src/rbia/simulation.py)
- [Public API](../api.md)
- [Verification report](../verification.md)
- [External empirical audit](../empirical.md)

---

## Navigation

- [Return to Mathematical Foundations — Section 17](../theory.md#17-mathematical-extensions-and-limitations)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 16 — Mathematical Invariance and Computational Complexity](16-complexity.md)
- [Original Mathematical Foundations](../theory-original.md)
- [Repository README](../../README.md)

---

**End of the RBIA Mathematical Proof Library — Version 0.1.3**
