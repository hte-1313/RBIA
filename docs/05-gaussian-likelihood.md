
# 05 — Mathematical Foundations of the Gaussian Observation Model

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 5](../theory.md#5-gaussian-observation-model)
- [Mathematical proof index](README.md)
- [Previous: Matrix factorisation and differential sensitivity](04-linear-algebra.md)
- [Next: Bayesian posterior inversion](06-bayes.md)

---

## 1. Purpose and Mathematical Scope

This document establishes the probabilistic observation model
underlying Reverse Bayesian Imprinting Analysis.

The preceding mathematical documents constructed the expected
observable measurements associated with explicitly specified
historical hypotheses.

Expected observations alone do not constitute a probability
model. A statistical observation mechanism is required to
describe the uncertainty between expected and realised
measurements.

RBIA v0.1.3 specifies this mechanism through conditionally
independent Gaussian measurement errors with known,
history-independent standard deviations.

The mathematical development includes:

- Gaussian normalisation integrals.
- Construction of univariate Gaussian densities.
- Gaussian expectation and variance.
- Multivariate Gaussian probability distributions.
- Positive-definite diagonal covariance matrices.
- Determinants and inverse covariance matrices.
- Conditional independence and likelihood factorisation.
- Change-of-variable transformations.
- Marginal observation distributions.
- Missing-feature likelihoods.
- Standardised residual distances.
- Mahalanobis geometry.
- Whitening transformations.
- Gaussian log-likelihoods.
- Likelihood normalisation cancellation.
- Common-feature cancellation.
- Likelihood-ratio transformations.
- Chi-squared residual distributions.
- Noncentral chi-squared distributions.
- Noise-weighted sufficient statistics.
- Conditional and marginal dependence.
- Statistical model misspecification.
- Numerical implementation constraints.

All mathematical results concern exact real arithmetic
unless explicitly stated otherwise.

The Gaussian distribution is an assumed statistical observation
model. Its mathematical properties do not establish that
arbitrary empirical measurements possess Gaussian errors.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| H | Latent historical random variable |
| Hₕ | Candidate historical hypothesis h |
| X | Observable random column vector |
| x | Realised observation vector |
| mₕ | Expected observation under history h |
| M | Historical mean matrix |
| ε | Gaussian measurement error vector |
| σⱼ | Standard deviation of feature j |
| Σ | Shared measurement covariance matrix |
| O | Observed-feature index set |
| U | Unavailable-feature index set |
| Pₒ | Observed-coordinate projection matrix |
| Σₒ | Observed-coordinate covariance matrix |
| Lₕ | Conditional historical observation density |
| ℓₕ | Reduced Gaussian log-likelihood score |
| qₕ | Squared standardised residual distance |
| z | Whitened observation vector |
| νₕ | Whitened historical mean vector |
| dₐᵦ | Mahalanobis separation between histories |
| πₕ | Prior probability of history h |
| pₕ | Posterior probability of history h |
| I | Identity matrix of appropriate dimension |

All vectors are treated as column vectors unless explicitly
stated otherwise.

Natural logarithms are used throughout.

The symbol π appearing in Gaussian normalisation constants
denotes the mathematical constant pi. Indexed quantities
such as πₕ denote historical prior probabilities.

---

## 3. Fundamental Observation Assumptions

### Assumption 3.1 — Finite Historical Hypothesis Space

Let

```math
\mathcal H=\{H_1,\ldots,H_K\},
\qquad K\geq1.
```

Each observation is associated with exactly one latent
candidate historical hypothesis within the specified model.

### Assumption 3.2 — Finite Observable Feature Space

Let

```math
X\in\mathbb R^D,
\qquad D\geq1.
```

Each complete observation contains D observable feature
coordinates.

### Assumption 3.3 — Known Historical Expected Observations

For each candidate historical hypothesis, a finite
expected observation vector is supplied:

```math
m_h\in\mathbb R^D.
```

The complete collection of historical expected observations
is represented by

```math
M=(m_{hj})\in\mathbb R^{K\times D}.
```

These means may be constructed using the exponential
forward operator or supplied directly.

### Assumption 3.4 — Additive Measurement Uncertainty

The observable random vector is

```math
X=m_H+\varepsilon,
```

where m-H denotes the expected observation vector
associated with the realised historical hypothesis.

The measurement error vector is independent of the
historical label.

### Assumption 3.5 — Zero-Mean Gaussian Measurement Errors

The measurement error vector satisfies

```math
\varepsilon\sim\mathcal N_D(0,\Sigma).
```

Consequently, the conditional observation model is

```math
X\mid H=H_h\sim\mathcal N_D(m_h,\Sigma).
```

**Equation (1).**

The specified conditional distribution is defined for
every candidate history, including candidates assigned
zero prior probability.

For zero-prior candidates, this is a model-specified
conditional kernel rather than conditioning by division
by the probability of a positive-probability event.

### Assumption 3.6 — Shared Diagonal Covariance

The observation covariance matrix is

```math
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2).
```

Every standard deviation is finite and strictly positive:

```math
0<\sigma_j<\infty,
\qquad j=1,\ldots,D.
```

The covariance matrix is identical across candidate
historical hypotheses.

Different features may possess different measurement
standard deviations.

### Assumption 3.7 — Fixed Observation Parameters

Historical means and measurement standard deviations
are supplied rather than automatically estimated.

The uncertainty represented by the Gaussian likelihood
is conditional on these fixed parameter values.

Uncertainty concerning the supplied means, signatures,
decay rates and measurement parameters is not automatically
propagated by the current model.

---

## 4. The Fundamental Gaussian Integral

### Theorem 4.1 — Gaussian Normalisation Integral

The integral

```math
J=\int_{-\infty}^{\infty}e^{-u^2/2}\,du
```

satisfies

```math
J=\sqrt{2\pi}.
```

### Proof

The integrand is strictly positive.

The integral is finite because its tails are bounded
by integrable exponential functions.

In particular, for absolute u at least one,

```math
e^{-u^2/2}\leq e^{-|u|/2}.
```

Consider the square of the integral:

```math
J^2=
\left(\int_{-\infty}^{\infty}e^{-u^2/2}\,du\right)
\left(\int_{-\infty}^{\infty}e^{-v^2/2}\,dv\right).
```

By Tonelli's theorem, the product can be expressed
as a nonnegative double integral:

```math
J^2=\int_{\mathbb R^2}e^{-(u^2+v^2)/2}\,du\,dv.
```

Introduce polar coordinates:

```math
u=r\cos\theta,
\qquad
v=r\sin\theta.
```

The squared radius satisfies

```math
u^2+v^2=r^2.
```

The absolute Jacobian determinant of the transformation is

```math
r.
```

Consequently,

```math
J^2=\int_0^{2\pi}\int_0^\infty
e^{-r^2/2}r\,dr\,d\theta.
```

The angular integration gives

```math
J^2=2\pi\int_0^\infty re^{-r^2/2}\,dr.
```

Introduce the substitution

```math
w=\frac{r^2}{2}.
```

Then

```math
dw=r\,dr.
```

Therefore,

```math
J^2=2\pi\int_0^\infty e^{-w}\,dw.
```

Evaluating the remaining integral,

```math
\int_0^\infty e^{-w}\,dw
=
\lim_{R\to\infty}(1-e^{-R})=1.
```

Hence,

```math
J^2=2\pi.
```

Because the original integral is strictly positive,
its value is the positive square root:

```math
J=\sqrt{2\pi}.
```

**Q.E.D.**

---

## 5. Construction of the Standard Gaussian Density

### Definition 5.1 — Standard Gaussian Density

Define

```math
\phi(z)=\frac{1}{\sqrt{2\pi}}e^{-z^2/2}.
```

### Proposition 5.1 — Probability Density Validity

The function φ is a valid probability density
on the real line.

### Proof

The exponential function is strictly positive, so

```math
\phi(z)>0
```

for every finite real z.

Furthermore,

```math
\int_{-\infty}^{\infty}\phi(z)\,dz
=
\frac{1}{\sqrt{2\pi}}
\int_{-\infty}^{\infty}e^{-z^2/2}\,dz.
```

Applying Theorem 4.1,

```math
\int_{-\infty}^{\infty}\phi(z)\,dz
=
\frac{\sqrt{2\pi}}{\sqrt{2\pi}}=1.
```

Thus φ is nonnegative and integrates to one.

Consequently, it is a valid probability density.

**Q.E.D.**

### Definition 5.2 — Standard Gaussian Random Variable

A random variable Z with density φ is said to possess
a standard Gaussian distribution:

```math
Z\sim\mathcal N(0,1).
```

### Definition 5.3 — Gaussian Cumulative Distribution Function

Define

```math
\Phi(z)=\int_{-\infty}^{z}\phi(u)\,du.
```

This function satisfies

```math
\Phi'(z)=\phi(z).
```

### Proposition 5.2 — Gaussian Symmetry

The standard Gaussian density is symmetric:

```math
\phi(-z)=\phi(z).
```

### Proof

Because

```math
(-z)^2=z^2,
```

we obtain

```math
\phi(-z)=\frac{1}{\sqrt{2\pi}}e^{-(-z)^2/2}
=\phi(z).
```

**Q.E.D.**

### Corollary 5.1 — Cumulative Distribution Symmetry

The Gaussian cumulative distribution satisfies

```math
\Phi(-z)=1-\Phi(z).
```

This follows by substituting the negative integration
variable and using the symmetry of φ.

In particular,

```math
\Phi(0)=\frac{1}{2}.
```

---

## 6. Expectation of the Standard Gaussian Distribution

### Theorem 6.1 — Zero Gaussian Expectation

For

```math
Z\sim\mathcal N(0,1),
```

the expectation is

```math
\mathbb E[Z]=0.
```

### Proof

By the definition of expectation,

```math
\mathbb E[Z]
=
\frac{1}{\sqrt{2\pi}}
\int_{-\infty}^{\infty}ze^{-z^2/2}\,dz.
```

The integral is absolutely convergent because

```math
\int_0^\infty ze^{-z^2/2}\,dz=1.
```

The integrand is an odd function:

```math
(-z)e^{-(-z)^2/2}=-ze^{-z^2/2}.
```

Therefore, its integral over the symmetric real line
vanishes.

Consequently,

```math
\mathbb E[Z]=0.
```

**Q.E.D.**

---

## 7. Variance of the Standard Gaussian Distribution

### Theorem 7.1 — Unit Gaussian Variance

For a standard Gaussian random variable,

```math
\mathrm{Var}(Z)=1.
```

### Proof

Since the expectation is zero,

```math
\mathrm{Var}(Z)=\mathbb E[Z^2].
```

The second moment is

```math
\mathbb E[Z^2]
=
\frac{1}{\sqrt{2\pi}}
\int_{-\infty}^{\infty}z^2e^{-z^2/2}\,dz.
```

Observe that

```math
\frac{d}{dz}e^{-z^2/2}=-ze^{-z^2/2}.
```

Therefore,

```math
z^2e^{-z^2/2}
=
-z\frac{d}{dz}e^{-z^2/2}.
```

Applying integration by parts over a finite symmetric
interval gives

```math
\int_{-R}^{R}z^2e^{-z^2/2}\,dz
=
[-ze^{-z^2/2}]_{-R}^{R}
+
\int_{-R}^{R}e^{-z^2/2}\,dz.
```

The boundary contribution vanishes as R tends to infinity
because exponential decay dominates linear growth:

```math
\lim_{|z|\to\infty}ze^{-z^2/2}=0.
```

Consequently,

```math
\int_{-\infty}^{\infty}z^2e^{-z^2/2}\,dz
=
\int_{-\infty}^{\infty}e^{-z^2/2}\,dz.
```

Using the Gaussian integral,

```math
\int_{-\infty}^{\infty}z^2e^{-z^2/2}\,dz
=\sqrt{2\pi}.
```

Substituting into the second-moment expression gives

```math
\mathbb E[Z^2]
=
\frac{\sqrt{2\pi}}{\sqrt{2\pi}}=1.
```

Therefore,

```math
\mathrm{Var}(Z)=1.
```

**Q.E.D.**

---

## 8. General Univariate Gaussian Distribution

### Definition 8.1 — Location-Scale Transformation

Let

```math
Z\sim\mathcal N(0,1).
```

For a finite location parameter μ and positive scale
parameter σ, define

```math
X=\mu+\sigma Z,
\qquad \sigma>0.
```

### Theorem 8.1 — General Gaussian Density

The probability density of X is

```math
f_X(x)=
\frac{1}{\sigma\sqrt{2\pi}}
\exp\left[-\frac{(x-\mu)^2}{2\sigma^2}\right].
```

**Equation (2).**

### Proof

The location-scale transformation is invertible because
the scale parameter is strictly positive.

Its inverse is

```math
z=\frac{x-\mu}{\sigma}.
```

Differentiating,

```math
\frac{dz}{dx}=\frac{1}{\sigma}.
```

By the change-of-variable formula for probability densities,

```math
f_X(x)=
\phi\left(\frac{x-\mu}{\sigma}\right)
\left|\frac{dz}{dx}\right|.
```

Substituting the standard Gaussian density gives

```math
f_X(x)=
\frac{1}{\sqrt{2\pi}}
\exp\left[-\frac{1}{2}
\left(\frac{x-\mu}{\sigma}\right)^2\right]
\frac{1}{\sigma}.
```

Rearranging,

```math
f_X(x)=
\frac{1}{\sigma\sqrt{2\pi}}
\exp\left[-\frac{(x-\mu)^2}{2\sigma^2}\right].
```

**Q.E.D.**

### Corollary 8.1 — Gaussian Expectation

```math
\mathbb E[X]=\mu.
```

### Proof

Using linearity of expectation,

```math
\mathbb E[X]=\mu+\sigma\mathbb E[Z].
```

Since the standard Gaussian expectation is zero,

```math
\mathbb E[X]=\mu.
```

**Q.E.D.**

### Corollary 8.2 — Gaussian Variance

```math
\mathrm{Var}(X)=\sigma^2.
```

### Proof

Adding a constant does not change variance.

Scaling a random variable by σ multiplies its variance
by σ squared.

Therefore,

```math
\mathrm{Var}(X)=\sigma^2\mathrm{Var}(Z).
```

Since the standard Gaussian variance is one,

```math
\mathrm{Var}(X)=\sigma^2.
```

**Q.E.D.**

The resulting distribution is denoted by

```math
X\sim\mathcal N(\mu,\sigma^2).
```

### Remark 8.1 — Standard Deviation Versus Variance

The `noise` argument of RBIA specifies standard deviations,
not variances.

If a measurement variance is supplied externally as v,
the corresponding standard deviation is

```math
\sigma=\sqrt v.
```

Confusing these quantities changes the likelihood and
therefore changes the resulting posterior probabilities.

---

## 9. Construction of the Multivariate Gaussian Error Vector

Let

```math
Z=(Z_1,\ldots,Z_D)^\top,
```

where the coordinates are independent and each satisfies

```math
Z_j\sim\mathcal N(0,1).
```

The joint standard Gaussian density is

```math
f_Z(z)=\prod_{j=1}^{D}\phi(z_j).
```

Substituting the scalar density,

```math
f_Z(z)=
\prod_{j=1}^{D}
\left[
\frac{1}{\sqrt{2\pi}}e^{-z_j^2/2}
\right].
```

Combining constant factors,

```math
f_Z(z)=
(2\pi)^{-D/2}
\exp\left(-\frac{1}{2}\sum_{j=1}^{D}z_j^2\right).
```

Since

```math
z^\top z=\sum_{j=1}^{D}z_j^2,
```

the joint density is

```math
f_Z(z)=(2\pi)^{-D/2}e^{-z^\top z/2}.
```

**Equation (3).**

Consequently,

```math
Z\sim\mathcal N_D(0,I_D).
```

### Proposition 9.1 — Multivariate Gaussian Normalisation

The standard multivariate Gaussian density satisfies

```math
\int_{\mathbb R^D}f_Z(z)\,dz=1.
```

### Proof

The joint density factorises into nonnegative
univariate Gaussian densities.

By Tonelli's theorem,

```math
\int_{\mathbb R^D}\prod_{j=1}^{D}\phi(z_j)\,dz
=
\prod_{j=1}^{D}
\int_{\mathbb R}\phi(z_j)\,dz_j.
```

Each individual integral equals one.

Therefore,

```math
\int_{\mathbb R^D}f_Z(z)\,dz
=
\prod_{j=1}^{D}1=1.
```

**Q.E.D.**

---

## 10. Expectation and Covariance of the Standard Gaussian Vector

### Proposition 10.1 — Vector Expectation

The standard Gaussian vector satisfies

```math
\mathbb E[Z]=0_D.
```

### Proof

Every coordinate has zero expectation.

Taking the expectation coordinatewise gives

```math
\mathbb E[Z]
=
(\mathbb E[Z_1],\ldots,\mathbb E[Z_D])^\top
=0_D.
```

**Q.E.D.**

### Proposition 10.2 — Identity Covariance

The covariance matrix satisfies

```math
\mathrm{Cov}(Z)=I_D.
```

### Proof

Since the mean vector is zero,

```math
\mathrm{Cov}(Z)=\mathbb E[ZZ^\top].
```

Its coordinate entries are

```math
[\mathrm{Cov}(Z)]_{jk}=\mathbb E[Z_jZ_k].
```

When j equals k,

```math
\mathbb E[Z_j^2]=1.
```

When j differs from k, independence gives

```math
\mathbb E[Z_jZ_k]
=
\mathbb E[Z_j]\mathbb E[Z_k]=0.
```

Consequently,

```math
[\mathrm{Cov}(Z)]_{jk}=\delta_{jk}.
```

Therefore,

```math
\mathrm{Cov}(Z)=I_D.
```

**Q.E.D.**

---

## 11. Construction of the Shared Measurement Covariance

Define the measurement standard-deviation vector by

```math
\sigma=(\sigma_1,\ldots,\sigma_D)^\top.
```

Define the diagonal scale matrix

```math
R=\mathrm{diag}(\sigma_1,\ldots,\sigma_D).
```

The measurement error vector is

```math
\varepsilon=RZ.
```

### Theorem 11.1 — Measurement Error Expectation

```math
\mathbb E[\varepsilon]=0_D.
```

### Proof

Since R is a fixed matrix,

```math
\mathbb E[\varepsilon]
=
R\mathbb E[Z].
```

The standard Gaussian vector has zero expectation.

Therefore,

```math
\mathbb E[\varepsilon]=R0_D=0_D.
```

**Q.E.D.**

### Theorem 11.2 — Measurement Error Covariance

The covariance of the measurement error vector is

```math
\Sigma=RR^\top.
```

### Proof

Using the zero-mean property,

```math
\mathrm{Cov}(\varepsilon)
=
\mathbb E[\varepsilon\varepsilon^\top].
```

Substituting the measurement error representation,

```math
\mathrm{Cov}(\varepsilon)
=
\mathbb E[RZZ^\top R^\top].
```

Because R is fixed,

```math
\mathrm{Cov}(\varepsilon)
=
R\mathbb E[ZZ^\top]R^\top.
```

By Proposition 10.2,

```math
\mathbb E[ZZ^\top]=I_D.
```

Consequently,

```math
\mathrm{Cov}(\varepsilon)=RI_DR^\top=RR^\top.
```

Because R is diagonal,

```math
RR^\top=
\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2).
```

Therefore,

```math
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2).
```

**Q.E.D.**

---

## 12. Positive Definiteness and Invertibility

### Theorem 12.1 — Positive-Definite Covariance

If every measurement standard deviation is strictly positive,
then

```math
\Sigma\succ0.
```

### Proof

Let v be any nonzero real feature vector.

The covariance quadratic form is

```math
v^\top\Sigma v
=
\sum_{j=1}^{D}\sigma_j^2v_j^2.
```

Every summand is nonnegative.

Because v is nonzero, at least one coordinate has

```math
v_j^2>0.
```

The corresponding measurement variance satisfies

```math
\sigma_j^2>0.
```

Consequently, at least one term in the quadratic form
is strictly positive.

Therefore,

```math
v^\top\Sigma v>0.
```

This establishes positive definiteness.

**Q.E.D.**

### Corollary 12.1 — Covariance Determinant

Since the covariance matrix is diagonal,

```math
\det(\Sigma)=\prod_{j=1}^{D}\sigma_j^2.
```

Every factor is strictly positive.

Consequently,

```math
\det(\Sigma)>0.
```

### Corollary 12.2 — Covariance Inverse

The inverse covariance matrix exists and is

```math
\Sigma^{-1}
=
\mathrm{diag}(\sigma_1^{-2},\ldots,\sigma_D^{-2}).
```

### Proof

Multiplication gives

```math
\Sigma\Sigma^{-1}
=
\mathrm{diag}
(\sigma_1^2\sigma_1^{-2},\ldots,
\sigma_D^2\sigma_D^{-2}).
```

Every diagonal entry equals one.

Therefore,

```math
\Sigma\Sigma^{-1}=I_D.
```

**Q.E.D.**

### Corollary 12.3 — Covariance Square Root

The positive-definite covariance square root is

```math
\Sigma^{1/2}
=
\mathrm{diag}(\sigma_1,\ldots,\sigma_D).
```

Its inverse is

```math
\Sigma^{-1/2}
=
\mathrm{diag}(\sigma_1^{-1},\ldots,\sigma_D^{-1}).
```

These matrices satisfy

```math
\Sigma^{1/2}\Sigma^{1/2}=\Sigma
```

and

```math
\Sigma^{-1/2}\Sigma^{-1/2}=\Sigma^{-1}.
```

### Remark 12.1 — Zero Measurement Variance

A zero measurement standard deviation would make
the diagonal covariance matrix singular.

The corresponding ordinary nondegenerate Gaussian
density would no longer be defined on the complete
feature space.

RBIA v0.1.3 excludes zero measurement standard deviations.

A degenerate Gaussian observation model would require
a separate mathematical treatment.

---

## 13. Derivation of the Multivariate Conditional Gaussian Density

### Theorem 13.1 — Historical Observation Density

Under the specified Gaussian observation model,

```math
X\mid H=H_h\sim\mathcal N_D(m_h,\Sigma),
```

the conditional observation density is

```math
L_h(x)=
\frac{
\exp\left[-\frac{1}{2}(x-m_h)^\top
\Sigma^{-1}(x-m_h)\right]
}{
(2\pi)^{D/2}\det(\Sigma)^{1/2}
}.
```

**Equation (4).**

### Proof

The conditional observation vector can be represented as

```math
X=m_h+\Sigma^{1/2}Z.
```

Since the covariance square root is invertible,
the inverse transformation is

```math
Z=\Sigma^{-1/2}(X-m_h).
```

For realised observations,

```math
z=\Sigma^{-1/2}(x-m_h).
```

The Jacobian matrix of this inverse transformation is

```math
\frac{\partial z}{\partial x^\top}
=\Sigma^{-1/2}.
```

The absolute Jacobian determinant is

```math
|\det(\Sigma^{-1/2})|
=
\det(\Sigma)^{-1/2}.
```

Applying the multivariate change-of-variable theorem,

```math
L_h(x)=
f_Z\left(\Sigma^{-1/2}(x-m_h)\right)
\det(\Sigma)^{-1/2}.
```

The standard Gaussian density is

```math
f_Z(z)=(2\pi)^{-D/2}
\exp\left(-\frac{1}{2}z^\top z\right).
```

Substituting the transformed observation gives

```math
z^\top z=
[\Sigma^{-1/2}(x-m_h)]^\top
[\Sigma^{-1/2}(x-m_h)].
```

Using the transpose identity,

```math
z^\top z=
(x-m_h)^\top
(\Sigma^{-1/2})^\top
\Sigma^{-1/2}(x-m_h).
```

The covariance inverse square root is symmetric.

Therefore,

```math
(\Sigma^{-1/2})^\top\Sigma^{-1/2}
=\Sigma^{-1}.
```

Consequently,

```math
z^\top z=(x-m_h)^\top\Sigma^{-1}(x-m_h).
```

Substituting into the transformed density,

```math
L_h(x)=
(2\pi)^{-D/2}\det(\Sigma)^{-1/2}
\exp\left[-\frac{1}{2}
(x-m_h)^\top\Sigma^{-1}(x-m_h)\right].
```

This is precisely Equation (4).

**Q.E.D.**

### Corollary 13.1 — Conditional Density Normalisation

For every candidate historical hypothesis,

```math
\int_{\mathbb R^D}L_h(x)\,dx=1.
```

This follows from the invertible change of variables
from the normalised standard Gaussian density.

### Corollary 13.2 — Strict Positivity

For every finite observation vector,

```math
L_h(x)>0.
```

The determinant is positive and the exponential of
every finite real argument is strictly positive.

### Remark 13.1 — Density Is Not Point Probability

The quantity Lₕ(x) is a probability density.

It is not the probability of observing exactly the
continuous vector x.

For a measurable observation region B,

```math
P(X\in B\mid H=H_h)=\int_B L_h(x)\,dx.
```

For a fixed observation vector under a nondegenerate
Gaussian model,

```math
P(X=x\mid H=H_h)=0.
```

A probability density may exceed one without violating
the axioms of probability.

Its integral over the complete observation space,
rather than its individual pointwise value, equals one.

---

## 14. Conditional Independence and Gaussian Factorisation

### Theorem 14.1 — Coordinate-Level Gaussian Likelihood

For each observable feature,

```math
X_j\mid H=H_h
\sim\mathcal N(m_{hj},\sigma_j^2).
```

The conditional feature density is

```math
f_j(x_j\mid H_h)=
\frac{1}{\sigma_j\sqrt{2\pi}}
\exp\left[-\frac{1}{2}
\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2\right].
```

### Proof

The conditional observation representation is

```math
X_j=m_{hj}+\sigma_jZ_j.
```

Applying the univariate location-scale transformation
of Theorem 8.1 gives the stated conditional distribution
and density.

**Q.E.D.**

### Theorem 14.2 — Conditional Gaussian Factorisation

Under the shared diagonal Gaussian covariance model,

```math
L_h(x)=\prod_{j=1}^{D}f_j(x_j\mid H_h).
```

**Equation (5).**

### Proof

The multivariate Gaussian likelihood is

```math
L_h(x)=
(2\pi)^{-D/2}\det(\Sigma)^{-1/2}
\exp\left[-\frac{1}{2}
(x-m_h)^\top\Sigma^{-1}(x-m_h)\right].
```

Using the diagonal determinant,

```math
\det(\Sigma)^{1/2}
=
\prod_{j=1}^{D}\sigma_j.
```

The quadratic form becomes

```math
(x-m_h)^\top\Sigma^{-1}(x-m_h)
=
\sum_{j=1}^{D}
\frac{(x_j-m_{hj})^2}{\sigma_j^2}.
```

Substitution gives

```math
L_h(x)=
(2\pi)^{-D/2}
\left(\prod_{j=1}^{D}\sigma_j^{-1}\right)
\exp\left[-\frac{1}{2}
\sum_{j=1}^{D}
\frac{(x_j-m_{hj})^2}{\sigma_j^2}\right].
```

Applying the exponential identity for finite sums,

```math
\exp\left(\sum_{j=1}^{D}u_j\right)
=
\prod_{j=1}^{D}e^{u_j},
```

we obtain

```math
L_h(x)=
\prod_{j=1}^{D}
\left[
\frac{1}{\sigma_j\sqrt{2\pi}}
\exp\left(-\frac{(x_j-m_{hj})^2}{2\sigma_j^2}\right)
\right].
```

Recognising each univariate density,

```math
L_h(x)=\prod_{j=1}^{D}f_j(x_j\mid H_h).
```

**Q.E.D.**

### Corollary 14.1 — Conditional Feature Independence

The conditional joint density factorises into the
conditional marginal densities.

Therefore, the observable features are mutually
independent conditional on the historical hypothesis.

For measurable feature sets B₁ through B-D,

```math
P(X_1\in B_1,\ldots,X_D\in B_D\mid H_h)
=
\prod_{j=1}^{D}P(X_j\in B_j\mid H_h).
```

### Remark 14.1 — Independence Versus Zero Covariance

For general probability distributions, zero covariance
does not imply statistical independence.

For a jointly Gaussian random vector, diagonal covariance
implies mutual independence, as established by the
Gaussian density factorisation.

The Gaussian assumption is essential to this implication.

### Remark 14.2 — Conditional Versus Marginal Independence

Conditional independence given history does not imply
unconditional independence in the population.

Mixing observations generated by different historical
hypotheses can introduce marginal dependence between
features.

This distinction is developed in Section 29.

---

## 15. Observed-Coordinate Projection

Real observation vectors may contain unavailable features.

Define the observed-feature index set by

```math
O\subseteq\{1,\ldots,D\}.
```

Define its complement by

```math
U=\{1,\ldots,D\}\setminus O.
```

Consequently,

```math
O\cap U=\varnothing
```

and

```math
O\cup U=\{1,\ldots,D\}.
```

Let

```math
d=|O|
```

denote the number of observed coordinates.

For a nonempty observation mask, define the coordinate
projection matrix

```math
P_O\in\mathbb R^{d\times D}.
```

The projected observation vector is

```math
X_O=P_OX.
```

The corresponding historical mean is

```math
m_{h,O}=P_Om_h.
```

The projected covariance matrix is

```math
\Sigma_O=P_O\Sigma P_O^\top.
```

### Theorem 15.1 — Projected Gaussian Distribution

For a fixed nonempty observation mask,

```math
X_O\mid H=H_h
\sim\mathcal N_d(m_{h,O},\Sigma_O).
```

### Proof

The complete conditional observation is represented by

```math
X=m_h+\Sigma^{1/2}Z.
```

Applying the coordinate projection,

```math
X_O=P_Om_h+P_O\Sigma^{1/2}Z.
```

A linear transformation of a jointly Gaussian vector
remains jointly Gaussian.

Its transformed expectation is

```math
\mathbb E[X_O\mid H_h]=P_Om_h=m_{h,O}.
```

Its transformed covariance is

```math
\mathrm{Cov}(X_O\mid H_h)
=
P_O\Sigma P_O^\top.
```

Therefore,

```math
X_O\mid H_h
\sim\mathcal N_d(m_{h,O},\Sigma_O).
```

**Q.E.D.**

### Corollary 15.1 — Observed Covariance Structure

If the observed indices are ordered as

```math
O=(j_1,\ldots,j_d),
```

then

```math
\Sigma_O=
\mathrm{diag}(\sigma_{j_1}^2,\ldots,\sigma_{j_d}^2).
```

Every retained variance is strictly positive.

Therefore, for a nonempty observation mask,

```math
\Sigma_O\succ0.
```

---

## 16. Derivation of the Observed-Data Likelihood

### Theorem 16.1 — Gaussian Marginalisation

The conditional density of the observed coordinates is

```math
L_h(x_O)=\prod_{j\in O}f_j(x_j\mid H_h).
```

### Proof

The complete conditional density factorises as

```math
L_h(x_O,x_U)
=
\prod_{j\in O}f_j(x_j\mid H_h)
\prod_{j\in U}f_j(x_j\mid H_h).
```

Marginalising the unavailable coordinates gives

```math
L_h(x_O)=
\int_{\mathbb R^{|U|}}
L_h(x_O,x_U)\,dx_U.
```

Substituting the factorised density,

```math
L_h(x_O)=
\int_{\mathbb R^{|U|}}
\prod_{j\in O}f_j(x_j\mid H_h)
\prod_{j\in U}f_j(x_j\mid H_h)\,dx_U.
```

The observed-coordinate factors do not depend on the
integration variables.

They can therefore be extracted from the integral:

```math
L_h(x_O)=
\left[\prod_{j\in O}f_j(x_j\mid H_h)\right]
\int_{\mathbb R^{|U|}}
\prod_{j\in U}f_j(x_j\mid H_h)\,dx_U.
```

By Tonelli's theorem, the remaining integral factorises:

```math
\int_{\mathbb R^{|U|}}
\prod_{j\in U}f_j(x_j\mid H_h)\,dx_U
=
\prod_{j\in U}
\int_{\mathbb R}f_j(x_j\mid H_h)\,dx_j.
```

Every marginal Gaussian density integrates to one.

Consequently,

```math
\prod_{j\in U}
\int_{\mathbb R}f_j(x_j\mid H_h)\,dx_j=1.
```

Therefore,

```math
L_h(x_O)=\prod_{j\in O}f_j(x_j\mid H_h).
```

**Q.E.D.**

### Corollary 16.1 — Explicit Observed Gaussian Density

Substituting the individual Gaussian densities gives

```math
L_h(x_O)=
(2\pi)^{-|O|/2}
\left(\prod_{j\in O}\sigma_j^{-1}\right)
\exp\left[
-\frac{1}{2}
\sum_{j\in O}
\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2
\right].
```

**Equation (6).**

### Corollary 16.2 — Empty Observation Mask

When

```math
O=\varnothing,
```

the empty product equals one and the empty sum equals zero.

Therefore,

```math
L_h(x_{\varnothing})=1.
```

Every historical hypothesis has the same likelihood
when no feature measurements are available.

Under ignorable missingness, Bayesian inversion
consequently returns the prior distribution.

### Remark 16.1 — Missingness Mechanism

The marginal density derived above integrates out
unavailable feature values.

It does not automatically incorporate the probability
of the missingness pattern itself.

If the observed mask contains additional historical
information, the correct likelihood may require
a separate missingness mechanism.

The complete probabilistic treatment is provided in

[Missing-Data Marginalisation](08-missing-data.md).

---

## 17. Standardised Residuals

### Definition 17.1 — Feature-Level Residual

For candidate history h and observed feature j, define

```math
r_{hj}=x_j-m_{hj}.
```

This quantity measures the signed deviation of the
observed feature from the expected historical value.

### Definition 17.2 — Standardised Residual

Define

```math
z_{hj}=\frac{x_j-m_{hj}}{\sigma_j}.
```

The standardised residual expresses the deviation in
units of the corresponding measurement standard deviation.

### Proposition 17.1 — Dimensionless Standardised Residual

Suppose feature j has physical dimension U-j.

Then

```math
[x_j]=[m_{hj}]=[\sigma_j]=U_j.
```

Consequently,

```math
[z_{hj}]
=
\frac{U_j}{U_j}=1.
```

The standardised residual is dimensionless.

This allows deviations measured in different physical
units to be combined within the Gaussian quadratic form.

### Proposition 17.2 — Effect of Measurement Uncertainty

For a fixed nonzero residual,

```math
\left(\frac{r_{hj}}{\sigma_j}\right)^2
=
\frac{r_{hj}^2}{\sigma_j^2}.
```

Increasing the measurement standard deviation decreases
this squared standardised discrepancy.

Decreasing the measurement standard deviation increases
it.

This is a property of the specified statistical likelihood,
not an automatic procedure for learning appropriate
measurement uncertainties.

---

## 18. Squared Mahalanobis Residual Distance

### Definition 18.1 — Historical Residual Distance

Define

```math
q_h(x_O)=
\sum_{j\in O}
\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
```

**Equation (7).**

For a nonempty observation mask, this can also be written as

```math
q_h(x_O)=
(x_O-m_{h,O})^\top
\Sigma_O^{-1}
(x_O-m_{h,O}).
```

### Theorem 18.1 — Nonnegativity

```math
q_h(x_O)\geq0.
```

### Proof

Every summand is the square of a real number.

Every such square is nonnegative.

A finite sum of nonnegative real numbers is nonnegative.

Therefore,

```math
q_h(x_O)\geq0.
```

**Q.E.D.**

### Corollary 18.1 — Zero Residual Distance

For a nonempty observation mask,

```math
q_h(x_O)=0
\iff
x_O=m_{h,O}.
```

### Proof

The squared distance is a sum of nonnegative terms.

It equals zero if and only if every term equals zero:

```math
\frac{x_j-m_{hj}}{\sigma_j}=0
\qquad
\text{for every }j\in O.
```

Because every standard deviation is strictly positive,

```math
x_j=m_{hj}
\qquad
\text{for every }j\in O.
```

This is equivalent to equality of the observed
and expected projected vectors.

**Q.E.D.**

### Corollary 18.2 — Empty-Mask Distance

If no features are observed,

```math
q_h(x_{\varnothing})=0.
```

This follows from the empty-sum convention.

---

## 19. Mahalanobis Inner Product and Metric Geometry

For a nonempty observation mask, define the weighted
inner product by

```math
\langle u,v\rangle_{\Sigma_O}
=
u^\top\Sigma_O^{-1}v.
```

### Proposition 19.1 — Valid Inner Product

This operation defines an inner product on the
observed feature space.

### Proof

Bilinearity follows from matrix multiplication.

Symmetry follows from the symmetry of the inverse
covariance matrix:

```math
u^\top\Sigma_O^{-1}v
=
v^\top\Sigma_O^{-1}u.
```

Positive definiteness follows because the inverse
covariance matrix is positive definite.

For any nonzero u,

```math
u^\top\Sigma_O^{-1}u>0.
```

All real inner-product axioms are satisfied.

**Q.E.D.**

### Definition 19.1 — Mahalanobis Norm

The induced norm is

```math
\|u\|_{\Sigma_O}
=
\sqrt{u^\top\Sigma_O^{-1}u}.
```

### Definition 19.2 — Mahalanobis Distance

For two observation vectors x and y, define

```math
d_{\Sigma_O}(x,y)
=
\sqrt{(x-y)^\top\Sigma_O^{-1}(x-y)}.
```

### Theorem 19.1 — Metric Properties

The Mahalanobis distance satisfies:

1. Nonnegativity.
2. Identity of indiscernibles.
3. Symmetry.
4. Triangle inequality.

### Proof

Because the inverse covariance square root is invertible,

```math
d_{\Sigma_O}(x,y)
=
\|\Sigma_O^{-1/2}(x-y)\|_2.
```

Nonnegativity follows from nonnegativity of the
Euclidean norm.

The distance is zero precisely when

```math
\Sigma_O^{-1/2}(x-y)=0.
```

Invertibility implies that this holds if and only if x
equals y.

Symmetry follows from

```math
\|\Sigma_O^{-1/2}(x-y)\|_2
=
\|\Sigma_O^{-1/2}(y-x)\|_2.
```

For a third observation vector v,

```math
x-y=(x-v)+(v-y).
```

Applying the linear transformation and Euclidean
triangle inequality gives

```math
d_{\Sigma_O}(x,y)
\leq
d_{\Sigma_O}(x,v)+d_{\Sigma_O}(v,y).
```

Thus the Mahalanobis distance is a metric.

**Q.E.D.**

### Remark 19.1 — Squared Distance Is Not Generally a Metric

The square of the Mahalanobis distance is nonnegative
and symmetric, but generally does not satisfy the
triangle inequality.

RBIA's Gaussian likelihood uses the squared distance
because it arises from the Gaussian quadratic exponent.

---

## 20. Whitening Transformation

### Definition 20.1 — Whitening Matrix

For a nonempty observation mask, define

```math
Q_O=\Sigma_O^{-1/2}.
```

The whitened observation vector is

```math
z=Q_Ox_O.
```

The whitened historical mean is

```math
\nu_h=Q_Om_{h,O}.
```

### Theorem 20.1 — Identity Covariance After Whitening

Under the conditional Gaussian observation model,

```math
Q_OX_O\mid H_h
\sim\mathcal N_d(\nu_h,I_d).
```

### Proof

The transformed mean is

```math
\mathbb E[Q_OX_O\mid H_h]
=
Q_Om_{h,O}=\nu_h.
```

The transformed covariance is

```math
\mathrm{Cov}(Q_OX_O\mid H_h)
=
Q_O\Sigma_OQ_O^\top.
```

Substituting the whitening matrix,

```math
Q_O\Sigma_OQ_O^\top
=
\Sigma_O^{-1/2}
\Sigma_O
\Sigma_O^{-1/2}.
```

Since the covariance matrix is positive definite,

```math
\Sigma_O^{-1/2}
\Sigma_O
\Sigma_O^{-1/2}=I_d.
```

The transformed vector is jointly Gaussian because
whitening is a linear transformation.

Consequently,

```math
Q_OX_O\mid H_h
\sim\mathcal N_d(\nu_h,I_d).
```

**Q.E.D.**

### Theorem 20.2 — Euclidean Representation of the Residual Distance

The squared standardised residual distance satisfies

```math
q_h(x_O)=\|z-\nu_h\|_2^2.
```

**Equation (8).**

### Proof

The difference between the whitened observation and
the whitened historical mean is

```math
z-\nu_h
=
\Sigma_O^{-1/2}x_O
-
\Sigma_O^{-1/2}m_{h,O}.
```

By linearity,

```math
z-\nu_h=
\Sigma_O^{-1/2}(x_O-m_{h,O}).
```

Taking the squared Euclidean norm gives

```math
\|z-\nu_h\|_2^2
=
(x_O-m_{h,O})^\top
\Sigma_O^{-1/2}
\Sigma_O^{-1/2}
(x_O-m_{h,O}).
```

Using

```math
\Sigma_O^{-1/2}\Sigma_O^{-1/2}
=
\Sigma_O^{-1},
```

we obtain

```math
\|z-\nu_h\|_2^2
=
(x_O-m_{h,O})^\top
\Sigma_O^{-1}
(x_O-m_{h,O}).
```

The right-hand side is precisely the squared
standardised residual distance.

Therefore,

```math
q_h(x_O)=\|z-\nu_h\|_2^2.
```

**Q.E.D.**

### Mathematical Interpretation

Whitening converts the shared diagonal Gaussian
observation problem into an equivalent Euclidean
distance problem in noise-standardised coordinates.

Features with larger measurement uncertainties are
scaled down relative to features with smaller
measurement uncertainties.

This transformation does not remove genuine historical
ambiguity between identical expected observations.

---

## 21. Derivation of the Gaussian Log-Likelihood

For a fixed observation mask, define the Gaussian
normalisation factor

```math
C_O=
(2\pi)^{-|O|/2}
\prod_{j\in O}\sigma_j^{-1}.
```

The observed-data likelihood is

```math
L_h(x_O)=C_Oe^{-q_h/2}.
```

### Theorem 21.1 — Complete Gaussian Log-Likelihood

The complete observed-data log-likelihood satisfies

```math
\log L_h(x_O)
=
-\frac{|O|}{2}\log(2\pi)
-
\sum_{j\in O}\log\sigma_j
-
\frac{1}{2}q_h.
```

**Equation (9).**

### Proof

Taking the logarithm of the likelihood,

```math
\log L_h(x_O)
=
\log(C_Oe^{-q_h/2}).
```

Using the logarithmic product identity,

```math
\log L_h(x_O)=\log C_O-\frac{1}{2}q_h.
```

Expanding the normalisation factor,

```math
\log C_O=
\log\left[
(2\pi)^{-|O|/2}
\prod_{j\in O}\sigma_j^{-1}
\right].
```

Applying logarithmic power and product identities gives

```math
\log C_O=
-\frac{|O|}{2}\log(2\pi)
-
\sum_{j\in O}\log\sigma_j.
```

Substituting establishes Equation (9).

**Q.E.D.**

### Definition 21.1 — Reduced Gaussian Log-Likelihood Score

Define

```math
\ell_h(x_O)=-\frac{1}{2}q_h(x_O).
```

Equivalently,

```math
\ell_h(x_O)=
-\frac{1}{2}
\sum_{j\in O}
\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
```

**Equation (10).**

The reduced log-likelihood differs from the complete
log-likelihood by a history-independent constant:

```math
\log L_h(x_O)=\log C_O+\ell_h(x_O).
```

### Corollary 21.1 — Reduced Score Bounds

Because squared residual distances are nonnegative,

```math
\ell_h(x_O)\leq0.
```

For a nonempty observation mask,

```math
\ell_h(x_O)=0
\iff
x_O=m_{h,O}.
```

For an empty observation mask, every reduced score
equals zero.

---

## 22. Cancellation of Shared Gaussian Normalisation Factors

### Theorem 22.1 — Historical Normalisation Cancellation

Let the historical prior probabilities satisfy

```math
\pi_h\geq0,
\qquad
\sum_{h=1}^{K}\pi_h=1.
```

The Bayesian posterior is

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}
{\sum_{g=1}^{K}\pi_gL_g(x_O)}.
```

Under the shared covariance model, this reduces to

```math
p_h(x_O)
=
\frac{\pi_he^{-q_h/2}}
{\sum_{g=1}^{K}\pi_ge^{-q_g/2}}.
```

**Equation (11).**

### Proof

The observed-data likelihood is

```math
L_h(x_O)=C_Oe^{-q_h/2}.
```

The factor C-O depends on the observed feature set
and shared measurement standard deviations.

It does not depend on the historical index.

Substituting into Bayes' theorem gives

```math
p_h(x_O)=
\frac{\pi_hC_Oe^{-q_h/2}}
{\sum_{g=1}^{K}\pi_gC_Oe^{-q_g/2}}.
```

Extracting the common factor from the denominator,

```math
p_h(x_O)=
\frac{\pi_hC_Oe^{-q_h/2}}
{C_O\sum_{g=1}^{K}\pi_ge^{-q_g/2}}.
```

Since every measurement standard deviation is strictly
positive, the normalisation factor satisfies

```math
C_O>0.
```

It therefore cancels:

```math
p_h(x_O)=
\frac{\pi_he^{-q_h/2}}
{\sum_{g=1}^{K}\pi_ge^{-q_g/2}}.
```

**Q.E.D.**

### Corollary 22.1 — Reduced Log-Likelihood Representation

Using the reduced scores,

```math
p_h(x_O)=
\frac{\pi_he^{\ell_h}}
{\sum_{g=1}^{K}\pi_ge^{\ell_g}}.
```

This is the fundamental likelihood transformation
underlying the RBIA posterior calculation.

### Remark 22.1 — Row-Specific Normalisation

Different observation rows may contain different
observed-feature sets.

Therefore, their Gaussian normalisation factors may differ.

However, for any fixed row, that factor remains identical
across candidate historical hypotheses.

The cancellation is valid separately for each row.

### Remark 22.2 — Limits of Normalisation Cancellation

The omitted Gaussian constants cannot generally be
discarded when comparing:

- Different covariance parameterisations.
- Models with different measurement standard deviations.
- Densities defined on different observed-feature spaces.
- Absolute marginal likelihoods or model evidence.

The cancellation established here concerns comparisons
between candidate histories under a fixed shared
observation covariance and a fixed feature mask.

The complete Bayesian inversion proof is provided in

[Bayesian Posterior Inversion](06-bayes.md).

---

## 23. Common-Feature Likelihood Cancellation

### Definition 23.1 — Positive Prior Support

Define

```math
S_\pi=\{h:\pi_h>0\}.
```

The positive prior support is nonempty.

### Definition 23.2 — Common Observed Features

Define the set of common observed features by

```math
C=\{j\in O:m_{aj}=m_{bj}
\text{ for all }a,b\in S_\pi\}.
```

Define the remaining observed features by

```math
O'=O\setminus C.
```

These are the available features whose expected values
are not identical across all supported histories.

### Theorem 23.1 — Cancellation of Common Features

Removing common observed features from the Gaussian
likelihood calculation leaves the exact posterior
distribution unchanged.

### Proof

For every common feature j, there exists a value c-j
such that

```math
m_{hj}=c_j
\qquad
\text{for every }h\in S_\pi.
```

Its conditional density is therefore

```math
f_j(x_j\mid H_h)
=
\frac{1}{\sigma_j\sqrt{2\pi}}
\exp\left[-\frac{(x_j-c_j)^2}{2\sigma_j^2}\right].
```

This expression does not depend on the supported
historical index.

Define the common likelihood factor

```math
F_C(x_C)=\prod_{j\in C}f_j(x_j\mid H_h).
```

The factor is identical across supported histories
and strictly positive.

The complete observed-data likelihood factorises as

```math
L_h(x_O)=F_C(x_C)L_h(x_{O'}).
```

For supported histories, substitute this into the
posterior formula:

```math
p_h(x_O)=
\frac{\pi_hF_C(x_C)L_h(x_{O'})}
{\sum_{g\in S_\pi}
\pi_gF_C(x_C)L_g(x_{O'})}.
```

Extracting and cancelling the common positive factor gives

```math
p_h(x_O)=
\frac{\pi_hL_h(x_{O'})}
{\sum_{g\in S_\pi}\pi_gL_g(x_{O'})}.
```

The right-hand side is precisely the posterior
computed using only the remaining observed features.

Consequently,

```math
p_h(x_O)=p_h(x_{O'}).
```

Unsupported histories retain posterior probability zero.

Thus the entire posterior distribution is unchanged.

**Q.E.D.**

### Corollary 23.1 — No Discriminatory Features

If every observed feature is common across all
supported histories, then

```math
O'=\varnothing.
```

The reduced likelihood is identical across supported
histories.

Consequently,

```math
p_h(x_O)=\pi_h.
```

### Corollary 23.2 — Single Supported History

If the positive prior support contains exactly one
historical hypothesis, that hypothesis necessarily
receives posterior probability one.

No feature-level likelihood comparison is required.

### Implementation Remark

RBIA v0.1.3 detects features whose represented mean
values are exactly identical across all positive-prior
histories.

These features are excluded from both the ordinary
floating-point likelihood calculation and the exact
rational fallback.

This avoids unnecessary computations and can prevent
extreme common residuals from triggering an otherwise
unnecessary numerical fallback.

Input validation still applies to these features.

The diagnostic detects exact equality rather than
approximate or near equality.

---

## 24. Gaussian Likelihood Ratios

Consider two candidate histories H-a and H-b.

### Theorem 24.1 — Pairwise Gaussian Likelihood Ratio

Under the shared observation covariance,

```math
\frac{L_a(x_O)}{L_b(x_O)}
=
\exp\left(\frac{q_b-q_a}{2}\right).
```

**Equation (12).**

### Proof

The conditional likelihoods are

```math
L_a(x_O)=C_Oe^{-q_a/2}
```

and

```math
L_b(x_O)=C_Oe^{-q_b/2}.
```

Taking their ratio,

```math
\frac{L_a(x_O)}{L_b(x_O)}
=
\frac{C_Oe^{-q_a/2}}
{C_Oe^{-q_b/2}}.
```

Cancelling the common positive factor,

```math
\frac{L_a(x_O)}{L_b(x_O)}
=
\frac{e^{-q_a/2}}{e^{-q_b/2}}.
```

Combining exponential terms gives

```math
\frac{L_a(x_O)}{L_b(x_O)}
=
e^{(q_b-q_a)/2}.
```

**Q.E.D.**

### Corollary 24.1 — Pairwise Log-Likelihood Ratio

Taking natural logarithms,

```math
\log\frac{L_a(x_O)}{L_b(x_O)}
=
\frac{q_b-q_a}{2}.
```

### Corollary 24.2 — Likelihood Ordering

The likelihood ordering satisfies

```math
L_a(x_O)>L_b(x_O)
\iff q_a<q_b.
```

Similarly,

```math
L_a(x_O)=L_b(x_O)
\iff q_a=q_b.
```

This equivalence concerns likelihoods, not necessarily
posterior probabilities.

Unequal prior probabilities can change the posterior
ordering.

---

## 25. Affine Representation of the Gaussian Log-Likelihood Ratio

### Theorem 25.1 — Linear Discrimination Geometry

For a fixed nonempty observation mask, the pairwise
Gaussian log-likelihood ratio satisfies

```math
\log\frac{L_a(x_O)}{L_b(x_O)}
=
(m_{a,O}-m_{b,O})^\top
\Sigma_O^{-1}
\left(x_O-\frac{m_{a,O}+m_{b,O}}{2}\right).
```

**Equation (13).**

### Proof

For brevity, write

```math
x=x_O,
\qquad
\mu_a=m_{a,O},
\qquad
\mu_b=m_{b,O},
\qquad
Q=\Sigma_O^{-1}.
```

The squared residual distances are

```math
q_a=(x-\mu_a)^\top Q(x-\mu_a)
```

and

```math
q_b=(x-\mu_b)^\top Q(x-\mu_b).
```

Expanding the first expression gives

```math
q_a=x^\top Qx
-2\mu_a^\top Qx
+\mu_a^\top Q\mu_a.
```

Similarly,

```math
q_b=x^\top Qx
-2\mu_b^\top Qx
+\mu_b^\top Q\mu_b.
```

Subtracting,

```math
q_b-q_a=
2(\mu_a-\mu_b)^\top Qx
+\mu_b^\top Q\mu_b
-\mu_a^\top Q\mu_a.
```

Since Q is symmetric,

```math
\mu_a^\top Q\mu_a-\mu_b^\top Q\mu_b
=
(\mu_a-\mu_b)^\top Q(\mu_a+\mu_b).
```

Therefore,

```math
q_b-q_a=
2(\mu_a-\mu_b)^\top Qx
-
(\mu_a-\mu_b)^\top Q(\mu_a+\mu_b).
```

Dividing by two,

```math
\frac{q_b-q_a}{2}
=
(\mu_a-\mu_b)^\top Q
\left(x-\frac{\mu_a+\mu_b}{2}\right).
```

Applying the Gaussian log-likelihood-ratio identity
establishes Equation (13).

**Q.E.D.**

### Corollary 25.1 — Equal-Likelihood Hyperplane

If the two observed historical means differ, the set
of observations satisfying equal likelihoods is

```math
(m_{a,O}-m_{b,O})^\top
\Sigma_O^{-1}
\left(x_O-\frac{m_{a,O}+m_{b,O}}{2}\right)=0.
```

This is an affine hyperplane in the observed feature
space.

It passes through the midpoint of the two means.

### Corollary 25.2 — Equivalent Gaussian Histories

If

```math
m_{a,O}=m_{b,O},
```

then

```math
L_a(x_O)=L_b(x_O)
```

for every possible observed vector.

The two hypotheses possess identical conditional
observation distributions.

### Remark 25.1 — Equal Likelihood at One Point

Two different historical means may produce equal
likelihoods at a particular observation.

This does not establish observational equivalence.

Observational equivalence requires equality of the
entire conditional probability distributions.

The distinction is developed further in

[Observational Equivalence and Structural Identifiability](09-identifiability.md).

---

## 26. Noise-Weighted Separation Between Historical Hypotheses

### Definition 26.1 — Pairwise Historical Separation

For two candidate histories, define

```math
d_{ab}^2=
(m_{a,O}-m_{b,O})^\top
\Sigma_O^{-1}
(m_{a,O}-m_{b,O}).
```

Equivalently,

```math
d_{ab}^2=
\sum_{j\in O}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

**Equation (14).**

The nonnegative square root is the Mahalanobis
separation between the two observed historical means.

For the empty observation mask, define the separation
to be zero.

### Proposition 26.1 — Whitened Historical Separation

In whitened coordinates,

```math
d_{ab}^2=\|\nu_a-\nu_b\|_2^2.
```

### Proof

The whitened mean difference is

```math
\nu_a-\nu_b
=
\Sigma_O^{-1/2}(m_{a,O}-m_{b,O}).
```

Taking its squared Euclidean norm and using the
covariance square-root identity gives Equation (14).

**Q.E.D.**

### Proposition 26.2 — Feature Removal and Separation

Suppose two observed-feature sets satisfy

```math
O_1\subseteq O_2.
```

Then

```math
d_{ab,O_1}^2\leq d_{ab,O_2}^2.
```

### Proof

The squared separation over the larger feature set is

```math
d_{ab,O_2}^2
=
\sum_{j\in O_2}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

Partition the sum:

```math
d_{ab,O_2}^2
=
d_{ab,O_1}^2
+
\sum_{j\in O_2\setminus O_1}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

Every additional term is nonnegative.

Therefore,

```math
d_{ab,O_2}^2\geq d_{ab,O_1}^2.
```

**Q.E.D.**

### Mathematical Interpretation

Under the specified diagonal covariance model, removing
features cannot increase the theoretical Mahalanobis
separation between two historical means.

This does not imply that adding a feature must improve
the correctness or confidence of every realised posterior.

Nor does it imply that adding misspecified or correlated
features improves empirical classification.

The theoretical relationship between separation,
distributional overlap and classification error is
developed in

[Practical Historical Distinguishability](10-distinguishability.md).

---

## 27. Distribution of Gaussian Residual Distances

**Status: Derived statistical property; not an implemented
public goodness-of-fit diagnostic.**

Fix a nonempty observation mask independently of the
Gaussian measurement errors.

Let

```math
d=|O|.
```

Suppose the true generating history is H-h.

The standardised residual coordinates then satisfy

```math
Z_j=\frac{X_j-m_{hj}}{\sigma_j}
\sim\mathcal N(0,1).
```

They are mutually independent under the specified
conditional Gaussian model.

### Theorem 27.1 — Central Chi-Squared Residual Distribution

Under the true historical hypothesis,

```math
q_h(X_O)\mid H_h\sim\chi_d^2.
```

### Proof

The squared residual distance is

```math
q_h(X_O)=
\sum_{j\in O}
\left(\frac{X_j-m_{hj}}{\sigma_j}\right)^2.
```

Substituting the standardised Gaussian residuals,

```math
q_h(X_O)=\sum_{j\in O}Z_j^2.
```

By definition, the sum of squares of d independent
standard Gaussian random variables has a central
chi-squared distribution with d degrees of freedom.

Therefore,

```math
q_h(X_O)\mid H_h\sim\chi_d^2.
```

**Q.E.D.**

### Proposition 27.1 — Moment-Generating Function

For a standard Gaussian random variable Z, the
moment-generating function of its square is

```math
\mathbb E[e^{uZ^2}]
=
(1-2u)^{-1/2},
\qquad u<\frac{1}{2}.
```

### Proof

By the standard Gaussian density,

```math
\mathbb E[e^{uZ^2}]
=
\frac{1}{\sqrt{2\pi}}
\int_{\mathbb R}
e^{uz^2-z^2/2}\,dz.
```

Combining the exponents,

```math
\mathbb E[e^{uZ^2}]
=
\frac{1}{\sqrt{2\pi}}
\int_{\mathbb R}
e^{-(1-2u)z^2/2}\,dz.
```

For u below one-half, the coefficient is positive.

Introduce

```math
v=\sqrt{1-2u}\,z.
```

Then

```math
dz=\frac{dv}{\sqrt{1-2u}}.
```

Substitution gives

```math
\mathbb E[e^{uZ^2}]
=
\frac{1}{\sqrt{2\pi}\sqrt{1-2u}}
\int_{\mathbb R}e^{-v^2/2}\,dv.
```

Applying the Gaussian integral,

```math
\mathbb E[e^{uZ^2}]
=
(1-2u)^{-1/2}.
```

**Q.E.D.**

### Corollary 27.1 — Chi-Squared Moment-Generating Function

By independence,

```math
\mathbb E[e^{u q_h}]
=
\prod_{j\in O}\mathbb E[e^{uZ_j^2}].
```

Consequently,

```math
M_q(u)=(1-2u)^{-d/2},
\qquad u<\frac{1}{2}.
```

### Corollary 27.2 — Expected Squared Residual

Differentiating the moment-generating function gives

```math
M_q'(u)=d(1-2u)^{-d/2-1}.
```

Evaluating at zero,

```math
\mathbb E[q_h\mid H_h]=M_q'(0)=d.
```

### Corollary 27.3 — Squared Residual Variance

Differentiating again,

```math
M_q''(u)=d(d+2)(1-2u)^{-d/2-2}.
```

Therefore,

```math
\mathbb E[q_h^2\mid H_h]=d(d+2).
```

The variance is

```math
\mathrm{Var}(q_h\mid H_h)
=
\mathbb E[q_h^2\mid H_h]
-
\mathbb E[q_h\mid H_h]^2.
```

Substituting the moments,

```math
\mathrm{Var}(q_h\mid H_h)
=
d(d+2)-d^2=2d.
```

Thus,

```math
\mathbb E[q_h\mid H_h]=d,
\qquad
\mathrm{Var}(q_h\mid H_h)=2d.
```

**Equation (15).**

### Corollary 27.4 — Reduced Log-Likelihood Moments

Since

```math
\ell_h=-\frac{1}{2}q_h,
```

the expected reduced log-likelihood under the true
historical hypothesis is

```math
\mathbb E[\ell_h\mid H_h]=-\frac{d}{2}.
```

Its variance is

```math
\mathrm{Var}(\ell_h\mid H_h)=\frac{d}{2}.
```

### Remark 27.1 — Residual Diagnostic Limitations

These distributional results require:

- A correctly specified Gaussian observation model.
- The true candidate historical mean.
- Known measurement standard deviations.
- A fixed observation mask, or an appropriate mask
  independent of the residuals.
- No additional data-dependent fitting or selection.

If the historical hypothesis is selected by minimising
the residual distance over multiple candidates, the
selected minimum does not generally follow the
same central chi-squared distribution.

Likewise, ignorable missingness for posterior inference
does not necessarily imply that residuals retain an
unselected chi-squared distribution conditional on
the realised mask.

The current RBIA API does not expose a calibrated
chi-squared goodness-of-fit test.

---

## 28. Residual Distribution Under an Incorrect Historical Hypothesis

Suppose history H-a generates the observation, but the
residual distance is evaluated against history H-b.

### Theorem 28.1 — Noncentral Chi-Squared Residual Distribution

For a fixed nonempty observation mask independent
of the measurement errors,

```math
q_b(X_O)\mid H_a
\sim\chi_d^2(d_{ab}^2).
```

Here the expression on the right denotes a noncentral
chi-squared distribution with d degrees of freedom
and noncentrality parameter d-ab squared.

### Proof

Under the generating history H-a,

```math
X_O=m_{a,O}+\Sigma_O^{1/2}Z,
```

where

```math
Z\sim\mathcal N_d(0,I_d).
```

The whitened residual relative to history H-b is

```math
\Sigma_O^{-1/2}(X_O-m_{b,O}).
```

Substituting the generating observation,

```math
\Sigma_O^{-1/2}(X_O-m_{b,O})
=
\Sigma_O^{-1/2}(m_{a,O}-m_{b,O})+Z.
```

Define the fixed standardised mean displacement

```math
\delta=
\Sigma_O^{-1/2}(m_{a,O}-m_{b,O}).
```

Then

```math
q_b(X_O)=\|Z+\delta\|_2^2.
```

Expanding coordinatewise,

```math
q_b(X_O)=\sum_{j=1}^{d}(Z_j+\delta_j)^2.
```

Each shifted coordinate is Gaussian with unit
variance and mean δ-j.

The coordinates remain independent.

By definition, the sum of their squares follows
a noncentral chi-squared distribution with
noncentrality parameter

```math
\omega=\sum_{j=1}^{d}\delta_j^2.
```

Since

```math
\omega=
(m_{a,O}-m_{b,O})^\top
\Sigma_O^{-1}
(m_{a,O}-m_{b,O}),
```

we have

```math
\omega=d_{ab}^2.
```

Therefore,

```math
q_b(X_O)\mid H_a
\sim\chi_d^2(d_{ab}^2).
```

**Q.E.D.**

### Proposition 28.1 — Noncentral Moment-Generating Function

For a standard Gaussian random variable Z and fixed
real number δ,

```math
\mathbb E[e^{u(Z+\delta)^2}]
=
(1-2u)^{-1/2}
\exp\left(\frac{u\delta^2}{1-2u}\right),
\qquad u<\frac{1}{2}.
```

### Proof

Using the Gaussian density,

```math
\mathbb E[e^{u(Z+\delta)^2}]
=
\frac{1}{\sqrt{2\pi}}
\int_{\mathbb R}
e^{u(z+\delta)^2-z^2/2}\,dz.
```

Expanding the exponent,

```math
u(z+\delta)^2-\frac{z^2}{2}
=
-\frac{1-2u}{2}z^2+2u\delta z+u\delta^2.
```

Define

```math
c=1-2u>0.
```

Completing the square gives

```math
-\frac{c}{2}z^2+2u\delta z+u\delta^2
=
-\frac{c}{2}
\left(z-\frac{2u\delta}{c}\right)^2
+
\frac{u\delta^2}{c}.
```

The remaining exponential factor does not depend on z.

Extracting it,

```math
\mathbb E[e^{u(Z+\delta)^2}]
=
\frac{e^{u\delta^2/c}}{\sqrt{2\pi}}
\int_{\mathbb R}
\exp\left[
-\frac{c}{2}
\left(z-\frac{2u\delta}{c}\right)^2
\right]dz.
```

Using a location-scale substitution, the integral equals

```math
\sqrt{\frac{2\pi}{c}}.
```

Consequently,

```math
\mathbb E[e^{u(Z+\delta)^2}]
=
c^{-1/2}e^{u\delta^2/c}.
```

Substituting the definition of c proves the result.

**Q.E.D.**

### Corollary 28.1 — Noncentral Residual Moment-Generating Function

By independence of the shifted Gaussian coordinates,

```math
M_q(u)
=
(1-2u)^{-d/2}
\exp\left(\frac{u d_{ab}^2}{1-2u}\right).
```

### Corollary 28.2 — Expected Incorrect-History Residual

The logarithmic moment-generating function is

```math
K_q(u)
=
-\frac{d}{2}\log(1-2u)
+
\frac{u d_{ab}^2}{1-2u}.
```

Differentiating,

```math
K_q'(u)
=
\frac{d}{1-2u}
+
\frac{d_{ab}^2}{(1-2u)^2}.
```

Evaluating at zero gives

```math
\mathbb E[q_b\mid H_a]
=
d+d_{ab}^2.
```

### Corollary 28.3 — Incorrect-History Residual Variance

Differentiating the logarithmic moment-generating
function again,

```math
K_q''(u)
=
\frac{2d}{(1-2u)^2}
+
\frac{4d_{ab}^2}{(1-2u)^3}.
```

Evaluating at zero gives

```math
\mathrm{Var}(q_b\mid H_a)
=
2d+4d_{ab}^2.
```

Hence,

```math
\mathbb E[q_b\mid H_a]=d+d_{ab}^2,
```

```math
\mathrm{Var}(q_b\mid H_a)=2(d+2d_{ab}^2).
```

**Equations (16).**

### Corollary 28.4 — Expected Log-Likelihood Penalty

Since the reduced log-likelihood is negative one-half
of the squared residual distance,

```math
\mathbb E[\ell_b\mid H_a]
=
-\frac{1}{2}(d+d_{ab}^2).
```

For the true historical hypothesis,

```math
\mathbb E[\ell_a\mid H_a]=-\frac{d}{2}.
```

Consequently,

```math
\mathbb E[\ell_a-\ell_b\mid H_a]
=
\frac{1}{2}d_{ab}^2.
```

This quantity is also the Kullback-Leibler divergence
between the corresponding shared-covariance Gaussian
observation distributions.

Its complete information-theoretic derivation is
provided in

[Practical Historical Distinguishability](10-distinguishability.md).

### Mathematical Interpretation

An incorrect historical mean produces a larger
expected squared residual whenever its observed mean
differs from the true historical mean.

However, individual random observations can still
produce smaller residuals under an incorrect history.

The result is an expectation identity, not a
guarantee of correct historical classification.

---

## 29. Conditional Independence Versus Marginal Dependence

Let the latent historical distribution be

```math
P(H=H_h)=\pi_h.
```

Conditional on the historical hypothesis,

```math
X\mid H_h\sim\mathcal N_D(m_h,\Sigma).
```

The marginal population distribution is therefore
a finite Gaussian mixture.

Its density is

```math
f_X(x)=\sum_{h=1}^{K}\pi_hL_h(x).
```

### Theorem 29.1 — Marginal Population Expectation

The unconditional observation mean is

```math
\bar m=\mathbb E[X]
=
\sum_{h=1}^{K}\pi_hm_h.
```

### Proof

By the law of total expectation,

```math
\mathbb E[X]
=
\mathbb E[\mathbb E[X\mid H]].
```

The conditional expectation under history h is m-h.

Therefore,

```math
\mathbb E[X]
=
\sum_{h=1}^{K}\pi_hm_h.
```

**Q.E.D.**

### Theorem 29.2 — Marginal Population Covariance

The unconditional observation covariance is

```math
\mathrm{Cov}(X)
=
\Sigma+
\sum_{h=1}^{K}
\pi_h(m_h-\bar m)(m_h-\bar m)^\top.
```

**Equation (17).**

### Proof

By the law of total covariance,

```math
\mathrm{Cov}(X)
=
\mathbb E[\mathrm{Cov}(X\mid H)]
+
\mathrm{Cov}(\mathbb E[X\mid H]).
```

The conditional covariance is identical across histories.

Consequently,

```math
\mathbb E[\mathrm{Cov}(X\mid H)]
=
\sum_{h=1}^{K}\pi_h\Sigma=\Sigma.
```

The conditional expectation is the historical mean
associated with the realised history.

Therefore,

```math
\mathrm{Cov}(\mathbb E[X\mid H])
=
\sum_{h=1}^{K}
\pi_h(m_h-\bar m)(m_h-\bar m)^\top.
```

Adding both components proves Equation (17).

**Q.E.D.**

### Corollary 29.1 — Marginal Cross-Feature Covariance

For distinct feature indices j and k,

```math
\mathrm{Cov}(X_j,X_k)
=
\sum_{h=1}^{K}
\pi_h(m_{hj}-\bar m_j)(m_{hk}-\bar m_k).
```

This quantity need not vanish.

Consequently, conditionally independent Gaussian
features may be correlated in the marginal population.

### Worked Counterexample

Consider two historical hypotheses with equal priors:

```math
\pi_1=\pi_2=\frac{1}{2}.
```

Let

```math
m_1=(-1,-1)^\top
```

and

```math
m_2=(1,1)^\top.
```

Let the conditional covariance be

```math
\Sigma=I_2.
```

The marginal mean is

```math
\bar m=(0,0)^\top.
```

The between-history covariance has diagonal entries
equal to one and off-diagonal entries equal to one.

Therefore,

```math
\mathrm{Var}(X_1)=2,
\qquad
\mathrm{Var}(X_2)=2.
```

Furthermore,

```math
\mathrm{Cov}(X_1,X_2)=1.
```

The marginal correlation is

```math
\mathrm{Corr}(X_1,X_2)
=
\frac{1}{\sqrt{2}\sqrt{2}}=\frac{1}{2}.
```

Thus the features are independent conditional on the
historical hypothesis, but positively correlated in
the overall population.

### Remark 29.1 — Empirical Covariance Interpretation

Marginal feature correlation alone does not establish
a violation of RBIA's conditional independence assumption.

The relevant assumption concerns residual dependence
within the specified historical hypotheses.

A suitable empirical audit must therefore distinguish
between covariance caused by differences between
historical means and covariance remaining within
historical groups.

---

## 30. Noise-Weighted Historical Discrimination Subspace

**Status: Derived mathematical property; not an implemented
dimensionality-reduction API.**

For a fixed nonempty observation mask, define the
whitened historical means

```math
\nu_h=\Sigma_O^{-1/2}m_{h,O}.
```

Choose a reference history H-r from the positive
prior support.

Define the historical discrimination subspace by

```math
\mathcal V=
\mathrm{span}
\{\nu_h-\nu_r:h\in S_\pi\}.
```

Let P-V denote the Euclidean orthogonal projection
onto this subspace.

### Theorem 30.1 — Posterior-Preserving Orthogonal Projection

Under the shared Gaussian covariance model, the
posterior distribution depends on the whitened
observation z only through

```math
P_{\mathcal V}z.
```

### Proof

For a supported history h, the reduced log-likelihood is

```math
\ell_h(z)
=
-\frac{1}{2}\|z-\nu_h\|_2^2.
```

Expanding the quadratic form,

```math
\ell_h(z)
=
-\frac{1}{2}\|z\|_2^2
+
\nu_h^\top z
-
\frac{1}{2}\|\nu_h\|_2^2.
```

Subtract the reduced score of the reference history:

```math
\ell_h(z)-\ell_r(z)
=
(\nu_h-\nu_r)^\top z
-
\frac{1}{2}
(\|\nu_h\|_2^2-\|\nu_r\|_2^2).
```

Decompose the whitened observation into its projected
and orthogonal components:

```math
z=P_{\mathcal V}z+(I-P_{\mathcal V})z.
```

Because the historical mean difference belongs
to the discrimination subspace,

```math
\nu_h-\nu_r\in\mathcal V.
```

The orthogonal component satisfies

```math
(I-P_{\mathcal V})z\in\mathcal V^\perp.
```

Consequently,

```math
(\nu_h-\nu_r)^\top(I-P_{\mathcal V})z=0.
```

Therefore,

```math
(\nu_h-\nu_r)^\top z
=
(\nu_h-\nu_r)^\top P_{\mathcal V}z.
```

The pairwise log-likelihood contrast becomes

```math
\ell_h(z)-\ell_r(z)
=
(\nu_h-\nu_r)^\top P_{\mathcal V}z
-
\frac{1}{2}
(\|\nu_h\|_2^2-\|\nu_r\|_2^2).
```

Every supported historical likelihood contrast
therefore depends on the observation only through
its projection onto the discrimination subspace.

The Bayesian posterior can be expressed entirely
through these contrasts:

```math
p_h(z)=
\frac{\pi_he^{\ell_h(z)-\ell_r(z)}}
{\sum_{g\in S_\pi}
\pi_ge^{\ell_g(z)-\ell_r(z)}}.
```

Consequently, all posterior coordinates depend on
z only through its orthogonal projection onto
the discrimination subspace.

Unsupported histories retain posterior probability zero.

**Q.E.D.**

### Corollary 30.1 — Posterior-Relevant Dimension Bound

Let

```math
K_+=|S_\pi|.
```

The discrimination subspace satisfies

```math
\dim\mathcal V\leq\min(K_+-1,|O|).
```

### Proof

The subspace is generated by at most K-plus minus one
nonzero-reference mean differences.

It is also a subspace of the observed feature space,
whose dimension is the number of observed coordinates.

Therefore, its dimension cannot exceed either quantity.

**Q.E.D.**

### Corollary 30.2 — Exponential Forward-Model Dimension Bound

When the historical means are constructed using
E event signatures, every observed mean difference
belongs to the image of the observed signature
transformation.

After whitening,

```math
\nu_h-\nu_r
=
\Sigma_O^{-1/2}A_O^\top(w_h-w_r).
```

Consequently,

```math
\dim\mathcal V
\leq
\min(K_+-1,E,|O|).
```

A sharper bound is

```math
\dim\mathcal V
\leq
\min(K_+-1,\mathrm{rank}(A_O)).
```

### Corollary 30.3 — Zero-Dimensional Discrimination

If every supported observed mean is identical,
the discrimination subspace is

```math
\mathcal V=\{0\}.
```

Its orthogonal projection is zero for every observation.

All historical likelihood contrasts vanish.

Therefore,

```math
p_h(x_O)=\pi_h.
```

### Remark 30.1 — Meaning of Sufficiency

The projected whitened observation preserves the
complete posterior distribution under the fixed
candidate means, prior support, covariance and
observation mask.

This is a model-specific sufficiency result for
historical discrimination.

It does not establish that the projection preserves
information about unknown covariance parameters,
unknown signatures or alternative observation models.

Nor does it establish that arbitrary dimensionality
reduction preserves the RBIA posterior.

The current implementation performs exact common-feature
exclusion rather than general orthogonal subspace
projection.

---

## 31. Invariance Under Consistent Feature Transformations

### Theorem 31.1 — Feature Translation Invariance

Let c be a fixed feature vector.

Apply the transformations

```math
x'=x+c
```

and

```math
m_h'=m_h+c.
```

Leave the measurement standard deviations unchanged.

Then the exact residual distances and posterior
probabilities remain unchanged.

### Proof

The transformed residual is

```math
x'-m_h'=(x+c)-(m_h+c).
```

Cancelling the common translation,

```math
x'-m_h'=x-m_h.
```

Consequently,

```math
q_h'(x')=q_h(x).
```

The reduced Gaussian scores are unchanged.

With the same prior probabilities, the posterior
probabilities are therefore unchanged.

**Q.E.D.**

### Theorem 31.2 — Coordinatewise Scaling Invariance

For each feature, let c-j be a nonzero finite
scaling constant.

Apply

```math
x_j'=c_jx_j
```

and

```math
m_{hj}'=c_jm_{hj}.
```

Transform the measurement standard deviation by

```math
\sigma_j'=|c_j|\sigma_j.
```

Then the squared standardised residual is preserved.

### Proof

The transformed squared residual is

```math
\left(
\frac{x_j'-m_{hj}'}{\sigma_j'}
\right)^2.
```

Substituting the transformations,

```math
\left(
\frac{c_j(x_j-m_{hj})}{|c_j|\sigma_j}
\right)^2.
```

Because

```math
\left(\frac{c_j}{|c_j|}\right)^2=1,
```

the expression becomes

```math
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
```

Summing over observed coordinates gives

```math
q_h'(x_O')=q_h(x_O).
```

Therefore, the exact posterior distribution is preserved.

**Q.E.D.**

### Corollary 31.1 — Physical Unit Conversion

Consistent conversion of feature units preserves
the exact historical posterior probabilities when
observations, expected means and standard deviations
are transformed together.

Transforming only the observations or only the means
does not generally preserve inference.

### Remark 31.1 — Density Transformation

Although posterior probabilities are preserved under
consistent invertible coordinatewise scaling, the
absolute probability densities transform by the
corresponding Jacobian factor.

The transformed density is

```math
L_h'(x')=
\frac{L_h(x)}
{\prod_{j\in O}|c_j|}.
```

This factor is common across candidate histories
and cancels from posterior comparisons.

---

## 32. Shared Scalar Measurement Noise

### Proposition 32.1 — Isotropic Gaussian Observation Model

Suppose a single positive measurement standard
deviation is assigned to every feature:

```math
\sigma_j=\sigma,
\qquad j=1,\ldots,D.
```

Then

```math
\Sigma=\sigma^2I_D.
```

The observed-data squared residual distance becomes

```math
q_h=
\frac{1}{\sigma^2}
\|x_O-m_{h,O}\|_2^2.
```

### Proof

The inverse covariance matrix is

```math
\Sigma_O^{-1}=\sigma^{-2}I_d.
```

Substituting into the Mahalanobis quadratic form,

```math
q_h=
(x_O-m_{h,O})^\top
\sigma^{-2}I_d
(x_O-m_{h,O}).
```

Extracting the common scalar,

```math
q_h=
\sigma^{-2}
(x_O-m_{h,O})^\top(x_O-m_{h,O}).
```

The remaining inner product is a squared Euclidean norm.

Therefore,

```math
q_h=
\frac{\|x_O-m_{h,O}\|_2^2}{\sigma^2}.
```

**Q.E.D.**

### Corollary 32.1 — Nearest-Mean Likelihood Rule

Under shared scalar measurement noise, maximising
the Gaussian likelihood is equivalent to minimising
ordinary Euclidean distance to the candidate mean.

With equal prior probabilities, the same equivalence
holds for maximum posterior probability.

With unequal prior probabilities, the posterior
decision can differ from the nearest-mean rule.

This scalar noise representation corresponds to
the broadcasting behaviour of the RBIA `noise`
argument.

---

## 33. Sensitivity to Common Measurement Noise Scaling

Suppose every measurement standard deviation is
multiplied by a common positive factor c:

```math
\sigma_j'=c\sigma_j.
```

### Theorem 33.1 — Residual Scaling

The transformed squared residual distance is

```math
q_h'=\frac{q_h}{c^2}.
```

### Proof

Substituting the scaled standard deviations,

```math
q_h'=
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{c\sigma_j}
\right)^2.
```

Extracting the common scaling factor,

```math
q_h'=
\frac{1}{c^2}
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
```

Consequently,

```math
q_h'=\frac{q_h}{c^2}.
```

**Q.E.D.**

### Theorem 33.2 — High-Noise Posterior Limit

For fixed observations, historical means and priors,

```math
\lim_{c\to\infty}p_h^{(c)}(x_O)=\pi_h.
```

### Proof

The posterior under scaled noise is

```math
p_h^{(c)}(x_O)=
\frac{\pi_h e^{-q_h/(2c^2)}}
{\sum_{g=1}^{K}\pi_g e^{-q_g/(2c^2)}}.
```

As c tends to infinity,

```math
\frac{q_h}{2c^2}\longrightarrow0.
```

Therefore,

```math
e^{-q_h/(2c^2)}\longrightarrow1.
```

Since the number of histories is finite, limits can
be taken through the denominator sum.

Consequently,

```math
\lim_{c\to\infty}p_h^{(c)}(x_O)
=
\frac{\pi_h}{\sum_{g=1}^{K}\pi_g}.
```

Prior normalisation gives

```math
\lim_{c\to\infty}p_h^{(c)}(x_O)=\pi_h.
```

**Q.E.D.**

### Theorem 33.3 — Low-Noise Posterior Limit

Define the minimum squared residual over the
positive prior support:

```math
q_{\min}=\min_{g\in S_\pi}q_g.
```

Define the set of supported minimisers:

```math
C_{\min}
=
\{h\in S_\pi:q_h=q_{\min}\}.
```

Then as c approaches zero through positive values,
the posterior converges to the prior restricted
and renormalised over the supported minimisers.

For histories belonging to that set,

```math
\lim_{c\to0^+}p_h^{(c)}(x_O)
=
\frac{\pi_h}{\sum_{g\in C_{\min}}\pi_g}.
```

For histories outside that set,

```math
\lim_{c\to0^+}p_h^{(c)}(x_O)=0.
```

### Proof

Restrict the posterior denominator to supported
historical hypotheses.

Multiply the numerator and denominator by

```math
e^{q_{\min}/(2c^2)}.
```

This gives

```math
p_h^{(c)}(x_O)=
\frac{\pi_he^{-(q_h-q_{\min})/(2c^2)}}
{\sum_{g\in S_\pi}
\pi_ge^{-(q_g-q_{\min})/(2c^2)}}.
```

For every supported minimiser,

```math
q_h-q_{\min}=0.
```

Its exponential factor therefore equals one.

For a supported nonminimiser,

```math
q_h-q_{\min}>0.
```

As c approaches zero from above,

```math
e^{-(q_h-q_{\min})/(2c^2)}
\longrightarrow0.
```

Thus only supported minimisers retain positive
limiting posterior mass.

The limiting denominator is

```math
\sum_{g\in C_{\min}}\pi_g.
```

It is strictly positive because the minimiser set
is nonempty and all its members have positive priors.

The stated limits follow.

Unsupported histories remain at posterior probability zero.

**Q.E.D.**

### Corollary 33.1 — Unique Supported Minimum

If one supported history uniquely minimises the
residual distance, then its posterior tends to one
as the common measurement noise approaches zero.

### Remark 33.1 — Artificial Confidence

Reducing the specified measurement uncertainty can
produce increasingly concentrated posterior probabilities.

This does not establish that the selected history
is correct.

If measurement noise is underestimated, or the
historical means are misspecified, the posterior may
become highly confident in an incorrect hypothesis.

The low-noise limit is a mathematical property of
the specified likelihood, not a procedure for
obtaining more accurate historical predictions.

The boundary value c equal to zero is outside
the admissible RBIA covariance domain.

---

## 34. Consequences of Correlated Measurement Errors

The current RBIA observation model assumes diagonal
conditional covariance.

Suppose instead that the true observation errors
possess a positive-definite covariance matrix
containing nonzero off-diagonal entries.

The correct Gaussian likelihood would involve

```math
(x-m_h)^\top\Sigma^{-1}(x-m_h),
```

where the inverse covariance is not necessarily diagonal.

### Proposition 34.1 — Correlated Gaussian Quadratic Form

For a general symmetric inverse covariance matrix Q,

```math
r^\top Qr
=
\sum_{j=1}^{D}Q_{jj}r_j^2
+
2\sum_{j<k}Q_{jk}r_jr_k.
```

### Proof

By matrix multiplication,

```math
r^\top Qr
=
\sum_{j=1}^{D}\sum_{k=1}^{D}r_jQ_{jk}r_k.
```

Separate the diagonal terms from the off-diagonal
terms.

Because Q is symmetric,

```math
Q_{jk}=Q_{kj}.
```

The paired off-diagonal terms therefore combine
to produce the factor of two.

This gives the stated expression.

**Q.E.D.**

### Mathematical Interpretation

A general correlated Gaussian likelihood includes
cross-feature residual interactions.

The current diagonal likelihood omits those terms.

Consequently, conditional correlation can cause the
diagonal observation model to misrepresent the
amount and direction of historical evidence.

The resulting posterior distortion need not always
have the same sign.

Depending on the covariance structure and historical
mean differences, inference may become overconfident
or underconfident.

---

## 35. Worked Example of Correlated Evidence

Consider two observable features and a true
conditional covariance matrix

```math
\Sigma_\rho
=
\begin{pmatrix}
1&\rho\\
\rho&1
\end{pmatrix},
\qquad -1<\rho<1.
```

The inverse covariance is

```math
\Sigma_\rho^{-1}
=
\frac{1}{1-\rho^2}
\begin{pmatrix}
1&-\rho\\
-\rho&1
\end{pmatrix}.
```

The condition on ρ ensures positive definiteness.

Suppose the difference between two historical
means is

```math
\Delta m=(a,a)^\top.
```

The correctly specified squared Mahalanobis
separation is

```math
d_{\mathrm{true}}^2
=
\Delta m^\top\Sigma_\rho^{-1}\Delta m.
```

Multiplication gives

```math
d_{\mathrm{true}}^2
=
\frac{2a^2(1-\rho)}{1-\rho^2}.
```

Since

```math
1-\rho^2=(1-\rho)(1+\rho),
```

we obtain

```math
d_{\mathrm{true}}^2
=
\frac{2a^2}{1+\rho}.
```

If the correlation is ignored and the covariance
is replaced by the identity matrix, the
assumed separation becomes

```math
d_{\mathrm{diag}}^2=2a^2.
```

For nonzero a, the ratio is

```math
\frac{d_{\mathrm{diag}}^2}{d_{\mathrm{true}}^2}
=
1+\rho.
```

Therefore, for positive correlation, the diagonal
model overstates the squared separation along this
common-direction mean difference.

For example, if

```math
\rho=0.9,\qquad a=1,
```

then

```math
d_{\mathrm{true}}^2=\frac{2}{1.9}
\approx1.05263,
```

whereas

```math
d_{\mathrm{diag}}^2=2.
```

The diagonal model represents substantially more
separation than the correctly specified correlated model.

### 35.1 — Opposite-Direction Mean Differences

Now suppose instead that

```math
\Delta m=(a,-a)^\top.
```

The corresponding correctly specified separation is

```math
d_{\mathrm{true}}^2
=
\frac{2a^2}{1-\rho}.
```

The diagonal approximation remains

```math
d_{\mathrm{diag}}^2=2a^2.
```

For nonzero a,

```math
\frac{d_{\mathrm{diag}}^2}{d_{\mathrm{true}}^2}
=
1-\rho.
```

For positive correlation, the diagonal model
understates the squared separation in this
opposite-direction case.

### 35.2 — Interpretation

These examples demonstrate that ignoring conditional
correlation can distort historical likelihood geometry.

Positive correlation does not universally imply
overconfidence in every discriminatory direction.

The effect depends on how the historical mean
differences align with the covariance structure.

The correlated covariance model is presented as a
mathematical extension.

RBIA v0.1.3 does not directly implement full
covariance likelihood calculations.

See

[Mathematical Extensions](17-extensions.md)

and the

[External Empirical Audit](../empirical.md).

---

## 36. History-Dependent Covariance and Normalisation

Consider a hypothetical extended model in which
different historical hypotheses possess different
positive-definite covariance matrices:

```math
X\mid H_h\sim\mathcal N_D(m_h,\Sigma_h).
```

For a fixed nonempty observation mask, the
corresponding conditional likelihood is

```math
L_h(x_O)
=
\frac{
\exp\left[
-\frac{1}{2}
(x_O-m_{h,O})^\top
\Sigma_{h,O}^{-1}
(x_O-m_{h,O})
\right]
}{
(2\pi)^{|O|/2}
\det(\Sigma_{h,O})^{1/2}
}.
```

Define

```math
q_h=
(x_O-m_{h,O})^\top
\Sigma_{h,O}^{-1}
(x_O-m_{h,O}).
```

### Proposition 36.1 — History-Dependent Likelihood Ratio

For two historical hypotheses,

```math
\log\frac{L_a(x_O)}{L_b(x_O)}
=
\frac{1}{2}
\log\frac{\det(\Sigma_{b,O})}
{\det(\Sigma_{a,O})}
+
\frac{q_b-q_a}{2}.
```

### Proof

The complete Gaussian log-likelihood under history a is

```math
\log L_a
=
-\frac{|O|}{2}\log(2\pi)
-
\frac{1}{2}\log\det(\Sigma_{a,O})
-
\frac{1}{2}q_a.
```

Similarly,

```math
\log L_b
=
-\frac{|O|}{2}\log(2\pi)
-
\frac{1}{2}\log\det(\Sigma_{b,O})
-
\frac{1}{2}q_b.
```

Subtracting the expressions cancels the common
dimension-dependent Gaussian constant.

The covariance determinant terms generally remain.

Consequently,

```math
\log L_a-\log L_b
=
\frac{1}{2}
[\log\det(\Sigma_{b,O})-\log\det(\Sigma_{a,O})]
+
\frac{q_b-q_a}{2}.
```

Combining the determinant logarithms proves the result.

**Q.E.D.**

### Remark 36.1 — Shared Covariance Requirement

History-independent covariance guarantees that the
Gaussian covariance normalisation factors cancel.

History-dependent covariance does not generally
permit that cancellation.

Even when different histories happen to possess equal
covariance determinants, their inverse covariance
quadratic forms can still differ.

The present RBIA implementation assumes shared
feature-specific standard deviations and does not
implement history-dependent covariance models.

---

## 37. Complete Worked Historical Likelihood Example

Consider the three historical mean vectors established
in the previous forward-operator and linear-algebra
documents:

```math
m_1=(10,5)^\top,
```

```math
m_2=(10,10)^\top,
```

```math
m_3=(11,7)^\top.
```

Let the measurement standard deviations be

```math
\sigma=(1,2)^\top.
```

The covariance matrix is

```math
\Sigma=\mathrm{diag}(1,4).
```

Its inverse is

```math
\Sigma^{-1}=\mathrm{diag}(1,1/4).
```

Its determinant is

```math
\det(\Sigma)=4.
```

Consider the observed measurement vector

```math
x=(10,9)^\top.
```

Both observable features are available.

### 37.1 — History H₁

The residual vector is

```math
x-m_1=(0,4)^\top.
```

Standardising the residual gives

```math
z_1=(0,2)^\top.
```

Therefore,

```math
q_1=0^2+2^2=4.
```

The reduced log-likelihood is

```math
\ell_1=-\frac{4}{2}=-2.
```

### 37.2 — History H₂

The residual vector is

```math
x-m_2=(0,-1)^\top.
```

The standardised residual is

```math
z_2=(0,-1/2)^\top.
```

Consequently,

```math
q_2=0^2+\left(-\frac{1}{2}\right)^2=\frac{1}{4}.
```

The reduced log-likelihood is

```math
\ell_2=-\frac{1}{8}.
```

### 37.3 — History H₃

The residual vector is

```math
x-m_3=(-1,2)^\top.
```

Standardising gives

```math
z_3=(-1,1)^\top.
```

Therefore,

```math
q_3=(-1)^2+1^2=2.
```

The reduced log-likelihood is

```math
\ell_3=-1.
```

### 37.4 — Gaussian Normalisation

The common likelihood normalisation factor is

```math
C=
(2\pi)^{-1}\det(\Sigma)^{-1/2}.
```

Substituting the covariance determinant,

```math
C=\frac{1}{2\pi}\cdot\frac{1}{2}
=\frac{1}{4\pi}.
```

The complete historical likelihoods are

```math
L_1(x)=\frac{e^{-2}}{4\pi},
```

```math
L_2(x)=\frac{e^{-1/8}}{4\pi},
```

and

```math
L_3(x)=\frac{e^{-1}}{4\pi}.
```

The likelihood comparison is summarised below.

| History | Squared residual | Reduced log-likelihood | Relative likelihood factor |
|---|---:|---:|---:|
| H₁ | 4 | −2 | 0.135335 |
| H₂ | 0.25 | −0.125 | 0.882497 |
| H₃ | 2 | −1 | 0.367879 |

The relative likelihood factors in the final column
are exp of the reduced log-likelihoods.

They are not posterior probabilities.

### 37.5 — Pairwise Likelihood Ratio

Comparing H₂ with H₁,

```math
\frac{L_2(x)}{L_1(x)}
=
\frac{e^{-1/8}}{e^{-2}}.
```

Combining exponential terms,

```math
\frac{L_2(x)}{L_1(x)}
=
e^{15/8}.
```

Numerically,

```math
\frac{L_2(x)}{L_1(x)}
\approx6.52082.
```

Thus the observed vector has approximately 6.52 times
the conditional density under H₂ as under H₁.

The corresponding posterior odds additionally depend
on their prior odds.

### 37.6 — Missing Second Feature

Now suppose the second feature is unavailable.

The observed-feature set is

```math
O=\{1\}.
```

The only available measurement is

```math
x_1=10.
```

The squared residual distances become

```math
q_1=(10-10)^2=0,
```

```math
q_2=(10-10)^2=0,
```

and

```math
q_3=(10-11)^2=1.
```

The corresponding relative likelihood factors are

```math
e^{\ell_1}=1,
```

```math
e^{\ell_2}=1,
```

and

```math
e^{\ell_3}=e^{-1/2}.
```

Therefore,

```math
L_1(x_O)=L_2(x_O).
```

The two histories are observationally equivalent
on the remaining feature.

Removing the second measurement has eliminated
the feature that distinguishes H₁ from H₂.

This illustrates the mathematical connection between:

- Gaussian likelihood geometry.
- Feature-dependent measurement uncertainty.
- Standardised residuals.
- Likelihood ratios.
- Missing-data marginalisation.
- Structural historical equivalence.

The example is synthetic and does not constitute
external empirical validation.

---

## 38. Relationship to the RBIA Implementation

The Gaussian observation model is implemented through
the `ImprintModel` class.

Its mathematical correspondence is:

| Mathematical quantity | Implementation |
|---|---|
| Historical mean matrix M | `ImprintModel.means` |
| Measurement standard deviations σ | `ImprintModel.noise` |
| Prior probabilities | `ImprintModel.prior` |
| Logarithmic prior probabilities | `ImprintModel.log_prior` |
| Historical labels | `ImprintModel.names` |
| Observation matrix | `data` argument |
| Unavailable feature values | `np.nan` |
| Reduced Gaussian likelihood scores | Internal posterior calculation |
| Posterior distribution | `predict_proba` |
| Batched posterior evaluation | `iter_predict_proba` |

The implementation accepts either a scalar measurement
standard deviation or one standard deviation for
each observable feature.

A scalar value is broadcast across all features.

The standard deviations must be strictly positive.

The observation covariance is not materialised as
a general dense covariance matrix.

Instead, the diagonal covariance assumption allows
the Gaussian quadratic form to be evaluated through
coordinatewise division and summation.

### 38.1 — Ordinary Likelihood Evaluation

For each supported historical hypothesis, the
implementation calculates the available informative
standardised residuals:

```math
r_{ihj}=\frac{x_{ij}-m_{hj}}{\sigma_j}.
```

It then evaluates the reduced log-likelihood:

```math
\ell_{ih}
=
-\frac{1}{2}\sum_{j\in O_i'}r_{ihj}^2.
```

Here O-i-prime denotes the observed features that
are not common across all supported histories.

Common likelihood factors are excluded because
they cancel from posterior comparisons.

### 38.2 — Missing Features

Unavailable observations are represented by NaN.

These coordinates are excluded from the Gaussian
residual calculation.

The mathematical operation corresponds to
marginalising the unavailable feature values,
not treating them as observed zeros.

### 38.3 — Extreme Numerical Values

Ordinary floating-point arithmetic may encounter
overflow, underflow or loss of significant
information in extreme residual calculations.

When a supported reduced likelihood score is below
negative 2048 or is nonfinite, the implementation
recalculates the affected observation using exact
rational arithmetic on the represented floating-point
inputs.

The fallback computes exact rational squared
residual distances before forming relative
likelihood contrasts.

Very negative contrasts are clipped before
conversion back to binary64.

The resulting posterior is still evaluated using
finite-precision logarithmic and exponential
arithmetic.

The exact-rational fallback therefore does not
make the complete returned posterior an exact
arithmetic result.

### 38.4 — Logarithmic Normalisation

The implementation combines relative Gaussian
log-likelihoods with logarithmic prior probabilities.

It uses maximum-score subtraction before
exponentiation to improve numerical stability.

The mathematical transformations are developed in

[Logarithmic Transformations](14-log-space.md).

The representability bounds, clipping justification
and limitations are developed in

[Finite-Precision Numerical Analysis](15-numerical-analysis.md).

### 38.5 — Implemented and Derived Properties

The implemented observation-model functionality
includes:

- Shared diagonal Gaussian likelihoods.
- Feature-specific measurement standard deviations.
- Scalar measurement-noise broadcasting.
- Missing-feature marginalisation.
- Exact common-feature exclusion.
- Reduced Gaussian log-likelihood evaluation.
- Exact-rational likelihood contrast fallback.
- Stable logarithmic posterior normalisation.

The following mathematical quantities are derived
in this document but are not additional public
RBIA v0.1.3 functions:

- General whitening transformations.
- Chi-squared goodness-of-fit diagnostics.
- Noncentral chi-squared residual diagnostics.
- Noise-weighted dimensionality reduction.
- General covariance estimation.
- History-dependent covariance inference.
- Automated measurement-noise calibration.
- Continuous Gaussian parameter estimation.

Relevant source and verification files:

- [Historical inference implementation](../../src/rbia/inference.py)
- [Input validation](../../src/rbia/_validation.py)
- [Generative simulation](../../src/rbia/simulation.py)
- [Inference verification tests](../../tests/test_inference.py)
- [Simulation verification tests](../../tests/test_simulation.py)

---

## 39. Mathematical Boundary Conditions

| Condition | Exact mathematical consequence |
|---|---|
| Positive finite measurement standard deviations | Nondegenerate Gaussian covariance |
| Zero measurement standard deviation | Outside the current model domain |
| Observation equals a historical mean | Zero squared residual for that history |
| Nonzero standardised residual | Strictly positive squared residual contribution |
| Empty observation mask | Unit likelihood and zero reduced score |
| Identical observed historical means | Identical conditional observation distributions |
| Equal residual distances at a particular observation | Equal likelihoods at that observation |
| Common feature across supported histories | Likelihood contribution cancels |
| Uniform prior probabilities | Posterior ordering agrees with likelihood ordering |
| Unequal prior probabilities | Posterior ordering may differ from likelihood ordering |
| Shared scalar measurement noise | Euclidean nearest-mean likelihood geometry |
| Increasing common noise scale without bound | Posterior converges to prior |
| Decreasing common noise scale towards zero | Posterior concentrates on supported residual minimisers |
| Correlated conditional errors | Diagonal Gaussian assumption may be misspecified |
| History-dependent covariance | Covariance normalisation terms may not cancel |

These results refer to the exact mathematical
observation model.

Computed binary64 results remain subject to
rounding and representability constraints.

---

## 40. Summary of Principal Mathematical Results

| Mathematical result | Significance |
|---|---|
| Gaussian integral | Establishes the normalisation constant |
| Standard Gaussian density | Defines a valid probability distribution |
| Gaussian expectation and variance | Establishes location and scale |
| Multivariate change of variables | Derives the historical observation density |
| Positive-definite covariance | Guarantees a nondegenerate Gaussian model |
| Conditional density factorisation | Establishes conditional feature independence |
| Observed-data marginalisation | Integrates out unavailable measurements |
| Mahalanobis residual distance | Combines feature discrepancies relative to noise |
| Whitening | Converts Gaussian geometry to Euclidean geometry |
| Shared normalisation cancellation | Justifies the reduced likelihood used by RBIA |
| Common-feature cancellation | Removes nondiscriminatory likelihood factors |
| Affine likelihood ratios | Establishes shared-covariance discrimination geometry |
| Central chi-squared distribution | Describes residuals under the true specified history |
| Noncentral chi-squared distribution | Describes residuals under an alternative historical mean |
| Conditional versus marginal dependence | Distinguishes within-history and population correlations |
| Historical discrimination subspace | Establishes posterior-preserving projection |
| Noise scaling limits | Explains likelihood concentration and prior recovery |
| Correlated covariance analysis | Demonstrates consequences of likelihood misspecification |

These results provide the probabilistic foundations
required for Bayesian historical inversion.

---

## 41. Mathematical and Statistical Limitations

The Gaussian observation model does not independently
establish:

- That empirical measurement errors are Gaussian.
- That conditional feature errors are independent.
- That the supplied measurement standard deviations
  are correctly calibrated.
- That expected historical means are accurate.
- That the actual historical hypothesis is included
  in the finite candidate set.
- That missingness is ignorable.
- That the specified prior probabilities are appropriate.
- That posterior confidence corresponds to empirical
  historical correctness.
- That the numerical implementation is universally
  correctly rounded.

A statistically misspecified likelihood can produce
incorrect posterior probabilities even when Bayes'
theorem is evaluated correctly.

The mathematical validity of the Gaussian density
must be distinguished from the empirical validity
of its application to a particular historical system.

---

## 42. Conclusion

The conditional historical observation model has been
established as

```math
X\mid H=H_h\sim\mathcal N_D(m_h,\Sigma),
```

where

```math
\Sigma=
\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2).
```

The observed-data conditional likelihood is

```math
L_h(x_O)=
(2\pi)^{-|O|/2}
\left(\prod_{j\in O}\sigma_j^{-1}\right)
\exp\left(-\frac{q_h}{2}\right),
```

with

```math
q_h=
\sum_{j\in O}
\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
```

The corresponding reduced Gaussian log-likelihood is

```math
\ell_h=-\frac{1}{2}q_h.
```

Under the shared Gaussian covariance assumption,
history-independent normalisation constants cancel
from posterior comparisons.

Consequently,

```math
p_h(x_O)=
\frac{\pi_he^{-q_h/2}}
{\sum_{g=1}^{K}\pi_ge^{-q_g/2}}.
```

The mathematical analysis has additionally established
the geometry of Gaussian likelihood comparisons,
the distribution of residual distances, the effects
of missing measurements, the influence of measurement
uncertainty and the consequences of covariance
misspecification.

These results form the statistical bridge between
the deterministic historical forward operator and
the Bayesian inverse operator.

They are consequences of explicitly specified
modelling assumptions and established mathematical
probability theory.

They do not establish universal empirical validity,
historical reconstruction accuracy or mathematical
novelty.

---

## Mathematical References

The following established mathematical subjects
provide the foundations for the derivations in
this document:

- Gaussian integration.
- Probability density transformations.
- Multivariate Gaussian probability theory.
- Covariance matrices.
- Conditional independence.
- Marginal probability distributions.
- Mahalanobis geometry.
- Orthogonal projections.
- Chi-squared distributions.
- Noncentral chi-squared distributions.
- Moment-generating functions.
- Gaussian discriminant analysis.
- Bayesian statistical inference.

Suggested mathematical references:

- George Casella and Roger L. Berger,
  Statistical Inference.
- T. W. Anderson,
  An Introduction to Multivariate Statistical Analysis.
- Kanti V. Mardia, John T. Kent and John M. Bibby,
  Multivariate Analysis.
- Christopher M. Bishop,
  Pattern Recognition and Machine Learning.
- Andrew Gelman and colleagues,
  Bayesian Data Analysis.

Established mathematical results are applied to the
RBIA framework for theoretical clarity and are not
presented as original mathematical discoveries.

---

## Navigation

- [Return to Mathematical Foundations — Section 5](../theory.md#5-gaussian-observation-model)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 04 — Matrix Factorisation and Differential Sensitivity](04-linear-algebra.md)
- [Next: 06 — Bayesian Posterior Inversion](06-bayes.md)
