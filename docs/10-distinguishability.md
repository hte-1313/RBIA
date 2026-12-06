
# 10 — Practical Distinguishability and Theoretical Classification Error

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 10](../theory.md#10-practical-distinguishability-and-theoretical-error)
- [Mathematical proof index](README.md)
- [Previous: Observational equivalence and structural identifiability](09-identifiability.md)
- [Next: Prior perturbation and sensitivity](11-prior-sensitivity.md)

---

## 1. Purpose and Mathematical Scope

Structural identifiability establishes whether distinct
historical hypotheses induce distinct observable
probability distributions.

However, distinct probability distributions may overlap
substantially when measurements contain uncertainty.

Consequently, structural identifiability does not
necessarily imply reliable historical reconstruction
from a finite number of observations.

This document establishes the mathematical foundations
of practical historical distinguishability within
Reverse Bayesian Imprinting Analysis.

The mathematical development includes:

- Noise-standardised historical separation.
- Mahalanobis distance.
- Whitening transformations.
- Metric and pseudometric properties.
- Optimal scalar discriminant projections.
- Gaussian log-likelihood-ratio distributions.
- Optimal binary classification.
- Equal-prior classification error.
- Unequal-prior classification error.
- Prior-induced decision thresholds.
- Sensitivity of theoretical error to separation.
- Neyman-Pearson statistical testing.
- Receiver operating characteristic curves.
- Area under the ROC curve.
- Gaussian likelihood overlap.
- Total variation distance.
- Kullback-Leibler divergence.
- Bhattacharyya coefficient and distance.
- Hellinger distance.
- Chernoff information.
- Bounds on theoretical classification error.
- Gaussian tail behaviour.
- Repeated-observation distinguishability.
- Theoretical observation-count requirements.
- Multiclass classification error bounds.
- Feature-specific discriminatory information.
- Random missingness and expected classification error.
- Measurement precision and experimental design.
- Exponential attenuation and temporal distinguishability.
- Fundamental statistical and computational limitations.

These results are mathematical consequences of the
specified Gaussian historical observation model.

RBIA v0.1.3 does not expose these quantities as a
complete public distinguishability diagnostic.

Unless explicitly stated otherwise, every derivation
concerns exact mathematical arithmetic.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| H | Latent historical random variable |
| Hₐ, Hᵦ | Two candidate historical hypotheses |
| O | Observed-feature index set |
| Xₒ | Observed-coordinate random vector |
| xₒ | Realised observed-coordinate vector |
| mₐ,ₒ | Projected historical mean of history a |
| mᵦ,ₒ | Projected historical mean of history b |
| Σₒ | Shared observed-coordinate covariance |
| Q | Inverse observed-coordinate covariance |
| σⱼ | Measurement standard deviation of feature j |
| Δ | Difference between projected historical means |
| d | Mahalanobis separation |
| z | Whitened observed vector |
| νₐ, νᵦ | Whitened historical means |
| u | Unit discriminant direction |
| Y | Scalar discriminant projection |
| Lₐ, Lᵦ | Conditional observation densities |
| α, β | Normalised binary prior probabilities |
| r | Binary prior log-odds |
| Φ | Standard Gaussian cumulative distribution function |
| φ | Standard Gaussian probability density |
| R* | Minimum expected zero-one classification loss |
| OVL | Likelihood overlap coefficient |
| TV | Total variation distance |
| KL | Kullback-Leibler divergence |
| BC | Bhattacharyya coefficient |
| DB | Bhattacharyya distance |
| DH | Hellinger distance |
| C | Chernoff information |
| n | Number of independent repeated observations |
| ε | Desired theoretical classification error |

The binary prior probabilities alpha and beta must
not be confused with statistical significance levels.

Natural logarithms are used throughout.

The standard Gaussian density is defined by

$$
\phi(y)=\frac{1}{\sqrt{2\pi}}e^{-y^2/2}.
$$

The corresponding cumulative distribution function is

$$
\Phi(y)=\int_{-\infty}^{y}\phi(v)\,dv.
$$

Gaussian symmetry gives

$$
\Phi(-y)=1-\Phi(y).
$$

---

## 3. Fundamental Mathematical Assumptions

### Assumption 3.1 — Fixed Historical Observation Model

Consider two historical hypotheses H-a and H-b.

For a nonempty observed-feature set, assume

$$
X_O\mid H_a\sim\mathcal N_{|O|}(m_{a,O},\Sigma_O)
$$

and

$$
X_O\mid H_b\sim\mathcal N_{|O|}(m_{b,O},\Sigma_O).
$$

The covariance matrix is shared and positive definite.

### Assumption 3.2 — Diagonal Measurement Covariance

The current RBIA model uses

$$
\Sigma_O=\mathrm{diag}(\sigma_j^2:j\in O).
$$

Every measurement standard deviation is finite and
strictly positive:

$$
0<\sigma_j<\infty.
$$

Several results below remain valid for general shared
positive-definite covariance matrices.

Such general covariance is not implemented by the
current RBIA public inference model.

### Assumption 3.3 — Binary Historical Prior

For binary classification, assume

$$
P(H_a)=\alpha,\qquad P(H_b)=\beta.
$$

Unless boundary cases are considered, require

$$
\alpha>0,\qquad\beta>0,\qquad\alpha+\beta=1.
$$

These are probabilities normalised over the two
histories being compared.

### Assumption 3.4 — Fixed or Ignorable Observation Mask

The principal derivations assume a fixed observation
mask.

They also describe measurement-only likelihoods under
appropriate ignorable missingness mechanisms.

The likelihoods do not include additional
history-dependent information from the observation mask.

See [Missing-Data Marginalisation](08-missing-data.md).

### Assumption 3.5 — Correct Model Specification

The theoretical classification errors are calculated
under the specified Gaussian probability distributions.

They are not guarantees concerning an arbitrary
external physical system or empirical dataset.

---

## 4. Mahalanobis Historical Separation

For compact notation, define

$$
\mu_a=m_{a,O},\qquad\mu_b=m_{b,O},\qquad Q=\Sigma_O^{-1}.
$$

Define the historical mean difference by

$$
\Delta=\mu_a-\mu_b.
$$

### Definition 4.1 — Squared Mahalanobis Separation

The squared separation between the two histories is

$$
d_{ab,O}^2=\Delta^\top Q\Delta.
$$

**Equation (1).**

The Mahalanobis separation is its nonnegative square root:

$$
d_{ab,O}=\sqrt{\Delta^\top Q\Delta}.
$$

When the histories and observation mask are fixed,
write simply d.

### Theorem 4.1 — Diagonal Gaussian Separation

Under the RBIA diagonal covariance model,

$$
d^2=\sum_{j\in O}\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

**Equation (2).**

### Proof

The inverse diagonal covariance matrix contains
the reciprocal measurement variances:

$$
\Sigma_O^{-1}=\mathrm{diag}(\sigma_j^{-2}:j\in O).
$$

Substitution into the quadratic form gives

$$
\Delta^\top\Sigma_O^{-1}\Delta=\sum_{j\in O}\Delta_j\sigma_j^{-2}\Delta_j.
$$

Since

$$
\Delta_j=m_{aj}-m_{bj},
$$

the expression becomes

$$
d^2=\sum_{j\in O}\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

**Q.E.D.**

### Mathematical Interpretation

Mahalanobis separation measures historical mean
differences relative to their measurement uncertainty.

A large absolute difference in a highly uncertain
feature may provide less discrimination than a smaller
difference in a precisely measured feature.

The separation is dimensionless when the measurement
means and standard deviations use consistent units.

---

## 5. Mathematical Properties of Historical Separation

### Theorem 5.1 — Nonnegativity

$$
d_{ab,O}\geq0.
$$

### Proof

The inverse covariance matrix is positive definite.

Therefore,

$$
\Delta^\top Q\Delta\geq0.
$$

Its nonnegative square root is consequently
nonnegative.

**Q.E.D.**

### Theorem 5.2 — Symmetry

$$
d_{ab,O}=d_{ba,O}.
$$

### Proof

Interchanging the histories replaces Delta with
negative Delta.

The squared separation becomes

$$
(-\Delta)^\top Q(-\Delta)=\Delta^\top Q\Delta.
$$

Taking nonnegative square roots establishes symmetry.

**Q.E.D.**

### Theorem 5.3 — Identity of Observable Means

$$
d_{ab,O}=0\iff\mu_a=\mu_b.
$$

### Proof

If the means are identical, the difference vector
is zero and the separation is zero.

Conversely, positive definiteness of Q implies

$$
\Delta^\top Q\Delta>0
$$

whenever Delta is nonzero.

Consequently, zero separation requires Delta to
equal zero.

**Q.E.D.**

### Theorem 5.4 — Triangle Inequality

For three historical hypotheses,

$$
d_{ac,O}\leq d_{ab,O}+d_{bc,O}.
$$

### Proof

Define the inverse covariance square root by

$$
W=\Sigma_O^{-1/2}.
$$

Then

$$
d_{ab,O}=\|W(\mu_a-\mu_b)\|_2.
$$

The mean difference between histories a and c satisfies

$$
\mu_a-\mu_c=(\mu_a-\mu_b)+(\mu_b-\mu_c).
$$

By linearity,

$$
W(\mu_a-\mu_c)=W(\mu_a-\mu_b)+W(\mu_b-\mu_c).
$$

Applying the Euclidean triangle inequality gives

$$
\|W(\mu_a-\mu_c)\|_2\leq\|W(\mu_a-\mu_b)\|_2+\|W(\mu_b-\mu_c)\|_2.
$$

This is the required inequality.

**Q.E.D.**

### Corollary 5.1 — Historical Pseudometric

Mahalanobis separation is a pseudometric on the
original historical hypothesis space.

Distinct historical labels may possess zero separation
if their projected means are identical.

### Corollary 5.2 — Metric on the Quotient Space

On the historical quotient space obtained by
identifying observationally equivalent histories,
Mahalanobis separation is a genuine metric.

Different equivalence classes possess distinct
projected means and therefore strictly positive
separation.

See [Structural Identifiability](09-identifiability.md).

---

## 6. Whitening Transformation

Define the whitened observation by

$$
z=\Sigma_O^{-1/2}x_O.
$$

Define the whitened historical means by

$$
\nu_a=\Sigma_O^{-1/2}\mu_a
$$

and

$$
\nu_b=\Sigma_O^{-1/2}\mu_b.
$$

### Theorem 6.1 — Whitened Gaussian Distribution

Under history H-a,

$$
Z\mid H_a\sim\mathcal N_{|O|}(\nu_a,I).
$$

Similarly,

$$
Z\mid H_b\sim\mathcal N_{|O|}(\nu_b,I).
$$

### Proof

A linear transformation of a Gaussian random vector
remains Gaussian.

The transformed mean is

$$
\mathbb E[Z\mid H_a]=\Sigma_O^{-1/2}\mu_a=\nu_a.
$$

The transformed covariance is

$$
\mathrm{Cov}(Z\mid H_a)=\Sigma_O^{-1/2}\Sigma_O\Sigma_O^{-1/2}.
$$

By the definition of the inverse covariance square
root,

$$
\Sigma_O^{-1/2}\Sigma_O\Sigma_O^{-1/2}=I.
$$

The same argument applies to history H-b.

**Q.E.D.**

### Corollary 6.1 — Euclidean Representation of Separation

$$
d=\|\nu_a-\nu_b\|_2.
$$

### Proof

The squared Euclidean distance between the whitened
means is

$$
\|\nu_a-\nu_b\|_2^2=\Delta^\top\Sigma_O^{-1}\Delta=d^2.
$$

Taking square roots proves the result.

**Q.E.D.**

### Remark 6.1 — Geometric Interpretation

Whitening transforms the shared Gaussian measurement
uncertainty into isotropic unit covariance.

The historical discrimination problem can therefore
be analysed using ordinary Euclidean geometry in the
whitened feature space.

---

## 7. Reduction to an Optimal Scalar Discriminant

Assume

$$
d>0.
$$

Define the midpoint of the whitened historical means:

$$
\nu_0=\frac{\nu_a+\nu_b}{2}.
$$

Define the unit discriminant direction:

$$
u=\frac{\nu_a-\nu_b}{d}.
$$

Since the denominator is the Euclidean norm of the
numerator,

$$
\|u\|_2=1.
$$

Define the scalar random variable

$$
Y=u^\top(Z-\nu_0).
$$

### Theorem 7.1 — Projected Gaussian Distributions

Under history H-a,

$$
Y\mid H_a\sim\mathcal N\left(\frac d2,1\right).
$$

Under history H-b,

$$
Y\mid H_b\sim\mathcal N\left(-\frac d2,1\right).
$$

**Equation (3).**

### Proof

The projected random variable is a linear
transformation of a Gaussian random vector.

Under history H-a, its mean is

$$
\mathbb E[Y\mid H_a]=u^\top(\nu_a-\nu_0).
$$

Substituting the midpoint,

$$
\nu_a-\nu_0=\frac{\nu_a-\nu_b}{2}.
$$

Since

$$
\nu_a-\nu_b=du,
$$

we obtain

$$
\mathbb E[Y\mid H_a]=\frac d2u^\top u=\frac d2.
$$

Similarly,

$$
\nu_b-\nu_0=-\frac{\nu_a-\nu_b}{2}=-\frac d2u.
$$

Consequently,

$$
\mathbb E[Y\mid H_b]=-\frac d2.
$$

The variance under either history is

$$
\mathrm{Var}(Y\mid H)=u^\top Iu=\|u\|_2^2=1.
$$

Thus the two scalar conditional distributions are
exactly as stated.

**Q.E.D.**

### Mathematical Interpretation

The complete multivariate binary Gaussian discrimination
problem can be reduced to two one-dimensional Gaussian
distributions with unit variance and means separated
by d.

This reduction preserves all binary likelihood-ratio
information.

---

## 8. Exact Gaussian Log-Likelihood Ratio

Define the log-likelihood ratio

$$
\ell_{ab}(x_O)=\log\frac{L_a(x_O)}{L_b(x_O)}.
$$

### Theorem 8.1 — Scalar Likelihood-Ratio Representation

The Gaussian log-likelihood ratio is

$$
\ell_{ab}(x_O)=dY.
$$

**Equation (4).**

### Proof

Because the Gaussian covariance is shared, the
normalisation constants cancel from the likelihood
ratio.

In whitened coordinates,

$$
\ell_{ab}(z)=-\frac12\|z-\nu_a\|_2^2+\frac12\|z-\nu_b\|_2^2.
$$

Expanding both squared norms gives

$$
\ell_{ab}(z)=(\nu_a-\nu_b)^\top z-\frac12(\|\nu_a\|_2^2-\|\nu_b\|_2^2).
$$

The difference of squared norms satisfies

$$
\|\nu_a\|_2^2-\|\nu_b\|_2^2=(\nu_a-\nu_b)^\top(\nu_a+\nu_b).
$$

Therefore,

$$
\ell_{ab}(z)=(\nu_a-\nu_b)^\top\left(z-\frac{\nu_a+\nu_b}{2}\right).
$$

Using the definitions of the midpoint and unit
discriminant direction,

$$
\ell_{ab}(z)=du^\top(z-\nu_0).
$$

Recognising the scalar discriminant variable gives

$$
\ell_{ab}(z)=dY.
$$

**Q.E.D.**

### Corollary 8.1 — Distribution Under History H-a

$$
\ell_{ab}(X_O)\mid H_a\sim\mathcal N\left(\frac{d^2}{2},d^2\right).
$$

### Corollary 8.2 — Distribution Under History H-b

$$
\ell_{ab}(X_O)\mid H_b\sim\mathcal N\left(-\frac{d^2}{2},d^2\right).
$$

### Proof

By Theorem 7.1, Y is Gaussian with conditional means
positive or negative d divided by two and unit
variance.

Multiplication by d multiplies the means by d
and the variances by d squared.

**Q.E.D.**

### Corollary 8.3 — Expected Logarithmic Evidence

Under the true history H-a,

$$
\mathbb E_a[\ell_{ab}(X_O)]=\frac{d^2}{2}.
$$

Under history H-b,

$$
\mathbb E_b[\ell_{ab}(X_O)]=-\frac{d^2}{2}.
$$

The standard deviation of the log-likelihood ratio
under either history is d.

---

## 9. Sufficiency of the Discriminant Projection

Consider the binary historical model with positive
prior probabilities alpha and beta.

By Bayes' theorem,

$$
P(H_a\mid z)=\frac{\alpha L_a(z)}{\alpha L_a(z)+\beta L_b(z)}.
$$

Divide numerator and denominator by the strictly
positive quantity alpha times L-a:

$$
P(H_a\mid z)=\frac{1}{1+\frac{\beta}{\alpha}\frac{L_b(z)}{L_a(z)}}.
$$

By Theorem 8.1,

$$
\frac{L_b(z)}{L_a(z)}=e^{-dY}.
$$

Therefore,

$$
P(H_a\mid z)=\frac{1}{1+\frac{\beta}{\alpha}e^{-dY}}.
$$

### Proposition 9.1 — Binary Posterior Sufficiency

The complete binary posterior depends on the
multivariate observation only through Y.

All components orthogonal to the discriminant
direction cancel from the posterior odds.

### Proof

The preceding expression is a function only of
the scalar Y and the fixed model parameters.

The complementary posterior probability is

$$
P(H_b\mid z)=1-P(H_a\mid z).
$$

Both posterior coordinates are therefore determined
by Y.

**Q.E.D.**

### Remark 9.1 — Binary Versus Multiclass Sufficiency

The scalar reduction is specific to the comparison
of two Gaussian histories.

A multiclass model may require several independent
discriminant directions.

One pairwise projection does not generally preserve
all multiclass posterior information.

---

## 10. Equal-Prior Optimal Binary Classification

Suppose the two historical hypotheses have equal
prior probabilities:

$$
\alpha=\beta=\frac12.
$$

Under zero-one classification loss, the Bayes-optimal
decision is the history with the greater posterior
probability.

Equal priors reduce this decision to a likelihood
comparison.

### Theorem 10.1 — Optimal Equal-Prior Decision

For distinct historical means, a Bayes-optimal
decision selects H-a when

$$
Y\geq0,
$$

and H-b when

$$
Y<0.
$$

### Proof

Under equal priors, selecting H-a is optimal
precisely when

$$
L_a(x_O)\geq L_b(x_O).
$$

Taking logarithms,

$$
\ell_{ab}(x_O)\geq0.
$$

Since

$$
\ell_{ab}(x_O)=dY
$$

and d is strictly positive, the inequality is
equivalent to

$$
Y\geq0.
$$

This establishes the decision rule.

**Q.E.D.**

### Theorem 10.2 — Exact Minimum Equal-Prior Error

The minimum expected binary classification error is

$$
R^\ast(d)=\Phi\left(-\frac d2\right).
$$

**Equation (5).**

### Proof

Under H-a, an error occurs when Y is negative.

By Theorem 7.1,

$$
Y\mid H_a\sim\mathcal N\left(\frac d2,1\right).
$$

Consequently,

$$
P_a(\mathrm{error})=P_a(Y<0)=\Phi\left(-\frac d2\right).
$$

Under H-b, an error occurs when Y is nonnegative.

Since

$$
Y\mid H_b\sim\mathcal N\left(-\frac d2,1\right),
$$

we obtain

$$
P_b(\mathrm{error})=1-\Phi\left(\frac d2\right).
$$

Gaussian symmetry implies

$$
1-\Phi\left(\frac d2\right)=\Phi\left(-\frac d2\right).
$$

The total expected error is the prior-weighted sum:

$$
R^\ast(d)=\frac12P_a(\mathrm{error})+\frac12P_b(\mathrm{error}).
$$

Substitution yields

$$
R^\ast(d)=\Phi\left(-\frac d2\right).
$$

The selected decision minimises conditional zero-one
loss and therefore achieves the minimum expected
classification risk.

**Q.E.D.**

### Corollary 10.1 — Exact Optimal Accuracy

$$
\mathrm{Acc}^\ast(d)=\Phi\left(\frac d2\right).
$$

This is a theoretical binary accuracy under the
specified Gaussian model, not an empirical guarantee.

---

## 11. Unequal-Prior Optimal Binary Classification

Let the binary historical prior satisfy

$$
\alpha+\beta=1,\qquad\alpha>0,\qquad\beta>0.
$$

Define the prior log-odds:

$$
r=\log\frac{\alpha}{\beta}.
$$

### Theorem 11.1 — Prior-Adjusted Decision Threshold

For d greater than zero, selecting history H-a
is Bayes optimal precisely when

$$
Y\geq-\frac rd.
$$

### Proof

The posterior log-odds are

$$
\log\frac{P(H_a\mid X_O)}{P(H_b\mid X_O)}=\log\frac{\alpha}{\beta}+\ell_{ab}(X_O).
$$

Substituting the definitions gives

$$
\log\frac{P(H_a\mid X_O)}{P(H_b\mid X_O)}=r+dY.
$$

The posterior probability of H-a is at least as
large as that of H-b precisely when

$$
r+dY\geq0.
$$

Since d is strictly positive, rearrangement gives

$$
Y\geq-\frac rd.
$$

**Q.E.D.**

### Theorem 11.2 — Exact Minimum Unequal-Prior Error

The minimum binary zero-one classification risk is

$$
R^\ast=\alpha\Phi\left(-\frac d2-\frac rd\right)+\beta\Phi\left(-\frac d2+\frac rd\right).
$$

**Equation (6).**

### Proof

Under H-a, a classification error occurs when

$$
Y<-\frac rd.
$$

The conditional distribution of Y has mean d
divided by two and unit variance.

Standardising gives

$$
P_a(\mathrm{error})=\Phi\left(-\frac rd-\frac d2\right).
$$

Under H-b, an error occurs when

$$
Y\geq-\frac rd.
$$

The conditional mean under H-b is negative d
divided by two.

Consequently,

$$
P_b(\mathrm{error})=1-\Phi\left(-\frac rd+\frac d2\right).
$$

By Gaussian symmetry,

$$
P_b(\mathrm{error})=\Phi\left(\frac rd-\frac d2\right).
$$

The overall minimum risk is

$$
R^\ast=\alpha P_a(\mathrm{error})+\beta P_b(\mathrm{error}).
$$

Substituting the two conditional error probabilities
establishes Equation (6).

**Q.E.D.**

### Corollary 11.1 — Equal-Prior Reduction

If

$$
\alpha=\beta=\frac12,
$$

then

$$
r=0.
$$

Equation (6) reduces to

$$
R^\ast=\Phi\left(-\frac d2\right).
$$

### Remark 11.1 — Prior-Dominated Accuracy

High expected classification accuracy can arise
from strongly unequal prior probabilities even
when observational discrimination is weak.

Classification accuracy alone therefore does not
measure the discriminatory information contained
in the observations.

---

## 12. Degenerate and Limiting Cases

### Case 12.1 — Exact Observational Equivalence

If

$$
d=0,
$$

the two historical measurement distributions are
identical.

The posterior odds remain equal to the prior odds.

The optimal decision is therefore to select a history
with maximum prior probability.

The minimum binary error becomes

$$
R^\ast(0)=\min\{\alpha,\beta\}.
$$

**Equation (7).**

The unequal-prior formula containing r divided by d
must not be evaluated directly at zero separation.

### Case 12.2 — One Supported History

If either binary prior probability equals zero,
the other history has prior probability one.

The model-relative minimum classification risk is

$$
R^\ast=0.
$$

This occurs because one candidate has been excluded
by the prior, not because observations necessarily
distinguish the histories.

### Case 12.3 — Infinite Separation Limit

For fixed strictly positive priors,

$$
\lim_{d\to\infty}R^\ast(d)=0.
$$

### Proof

As d increases without bound,

$$
\frac rd\longrightarrow0.
$$

Consequently, both Gaussian cumulative distribution
arguments in Equation (6) tend to negative infinity.

Both cumulative probabilities therefore converge
to zero.

**Q.E.D.**

### Case 12.4 — Zero Separation Limit

For fixed strictly positive priors,

$$
\lim_{d\to0^+}R^\ast(d)=\min\{\alpha,\beta\}.
$$

### Proof

If alpha is greater than beta, then r is positive.

As d approaches zero from above,

$$
-\frac d2-\frac rd\longrightarrow-\infty
$$

and

$$
-\frac d2+\frac rd\longrightarrow+\infty.
$$

Equation (6) therefore converges to beta.

The case in which beta is greater than alpha is
symmetric.

When alpha equals beta, the equal-prior error
formula converges to one-half.

All cases agree with Equation (7).

**Q.E.D.**

### Case 12.5 — Empty Observation Mask

When no feature measurements are available,

$$
d=0.
$$

Under fixed or ignorable missingness, the binary
posterior equals the prior and the minimum
classification risk is the smaller prior probability.

---

## 13. Strict Monotonicity of Classification Error

### Theorem 13.1 — Equal-Prior Error Derivative

Under equal priors,

$$
\frac{dR^\ast}{dd}=-\frac12\phi\left(\frac d2\right).
$$

### Proof

The error is

$$
R^\ast(d)=\Phi(-d/2).
$$

Differentiate using the chain rule:

$$
\frac{dR^\ast}{dd}=-\frac12\phi(-d/2).
$$

The standard Gaussian density is symmetric:

$$
\phi(-d/2)=\phi(d/2).
$$

This gives the stated derivative.

**Q.E.D.**

### Corollary 13.1 — Strict Error Reduction

For every finite nonnegative separation,

$$
\frac{dR^\ast}{dd}<0.
$$

Increasing the Mahalanobis separation strictly
decreases the optimal equal-prior classification
error.

### Theorem 13.2 — Unequal-Prior Error Monotonicity

For fixed strictly positive priors and d greater
than zero,

$$
\frac{dR^\ast}{dd}=-\alpha\phi\left(-\frac d2-\frac rd\right)<0.
$$

### Proof

Define

$$
A=-\frac d2-\frac rd,\qquad B=-\frac d2+\frac rd.
$$

The minimum risk is

$$
R^\ast=\alpha\Phi(A)+\beta\Phi(B).
$$

Differentiation gives

$$
\frac{dR^\ast}{dd}=\alpha\phi(A)\left(-\frac12+\frac r{d^2}\right)+\beta\phi(B)\left(-\frac12-\frac r{d^2}\right).
$$

Observe that

$$
A^2-B^2=2r.
$$

Using the standard Gaussian density,

$$
\frac{\phi(A)}{\phi(B)}=e^{-(A^2-B^2)/2}=e^{-r}.
$$

Since

$$
r=\log(\alpha/\beta),
$$

we obtain

$$
\alpha\phi(A)=\beta\phi(B).
$$

Substituting this equality into the derivative
causes the terms containing r divided by d squared
to cancel.

The remaining expression is

$$
\frac{dR^\ast}{dd}=-\alpha\phi(A).
$$

Because alpha is positive and the Gaussian density
is strictly positive at every finite real argument,
the derivative is strictly negative.

**Q.E.D.**

### Mathematical Interpretation

Under the correctly specified binary Gaussian model,
increasing historical separation strictly improves
the theoretically optimal classification performance,
even when the historical priors are unequal.

---

## 14. Theoretical Separation Requirements

Suppose equal-prior binary classification must attain
a theoretical error probability no greater than epsilon,
where

$$
0<\varepsilon<\frac12.
$$

### Theorem 14.1 — Required Mahalanobis Separation

The required separation is

$$
d\geq2\Phi^{-1}(1-\varepsilon).
$$

**Equation (8).**

### Proof

The optimal equal-prior error satisfies

$$
R^\ast=\Phi(-d/2).
$$

Requiring an error no greater than epsilon gives

$$
\Phi(-d/2)\leq\varepsilon.
$$

The Gaussian cumulative distribution function is
strictly increasing.

Applying its inverse,

$$
-\frac d2\leq\Phi^{-1}(\varepsilon).
$$

Multiplying by negative two reverses the inequality:

$$
d\geq-2\Phi^{-1}(\varepsilon).
$$

Gaussian symmetry implies

$$
-\Phi^{-1}(\varepsilon)=\Phi^{-1}(1-\varepsilon).
$$

Therefore,

$$
d\geq2\Phi^{-1}(1-\varepsilon).
$$

**Q.E.D.**

### Numerical Separation Requirements

| Desired minimum theoretical accuracy | Maximum theoretical error | Required separation |
|---|---:|---:|
| 90% | 10% | 2.563103 |
| 95% | 5% | 3.289707 |
| 99% | 1% | 4.652696 |
| 99.9% | 0.1% | 6.180465 |

Values are rounded numerical evaluations of the
exact Gaussian quantile formula.

These requirements concern equal-prior binary
classification under the stated model.

They are not universal multiclass classification
thresholds.

---

## 15. Neyman-Pearson Historical Hypothesis Testing

Bayesian classification minimises prior-weighted
expected loss.

A different statistical objective is to maximise
detection probability while limiting the probability
of a false declaration.

Consider H-b as the null hypothesis and H-a as
the alternative hypothesis.

Let a measurable test be represented by

$$
\psi(x_O)\in[0,1].
$$

The test value is the probability of declaring
history H-a conditional on the observation.

Define its false-positive probability by

$$
F(\psi)=\mathbb E_b[\psi(X_O)].
$$

Define its true-positive probability by

$$
T(\psi)=\mathbb E_a[\psi(X_O)].
$$

### Theorem 15.1 — Optimal Likelihood-Ratio Test

For a prescribed false-positive probability
strictly between zero and one, a threshold test
on the likelihood ratio maximises true-positive
probability.

### Proof

Let the prescribed false-positive probability
be gamma.

For d greater than zero, choose a positive
likelihood-ratio threshold k such that the test

$$
\psi^\ast(x_O)=\mathbf{1}_{\{L_a(x_O)>kL_b(x_O)\}}
$$

has false-positive probability gamma.

Such a threshold exists because the Gaussian
log-likelihood ratio has a continuous,
nondegenerate distribution.

Consider any alternative test psi satisfying

$$
F(\psi)\leq F(\psi^\ast).
$$

By construction, the integrand

$$
(\psi^\ast-\psi)(L_a-kL_b)
$$

is nonnegative everywhere.

Where L-a exceeds k times L-b, the first factor
is nonnegative.

Where L-a is smaller than k times L-b, both
factors are nonpositive.

Integrating gives

$$
\int(\psi^\ast-\psi)(L_a-kL_b)\,dx_O\geq0.
$$

Rearranging,

$$
T(\psi^\ast)-T(\psi)\geq k[F(\psi^\ast)-F(\psi)].
$$

The right-hand side is nonnegative because k
is positive and the alternative test satisfies
the false-positive constraint.

Consequently,

$$
T(\psi^\ast)\geq T(\psi).
$$

The likelihood-ratio threshold test therefore
maximises true-positive probability at the
specified false-positive constraint.

**Q.E.D.**

### Corollary 15.1 — Scalar Gaussian Testing Rule

Since the Gaussian likelihood ratio is

$$
\frac{L_a}{L_b}=e^{dY},
$$

the optimal test is equivalently a threshold
test on Y.

### Remark 15.1 — Relationship to Bayesian Classification

The Neyman-Pearson rule controls a conditional
false-positive probability.

The Bayesian rule minimises prior-weighted
expected classification loss.

These are different statistical objectives,
although both produce likelihood-ratio
threshold rules.

---

## 16. Receiver Operating Characteristic Curve

Consider the threshold rule

$$
Y>c.
$$

Declare history H-a when the inequality holds.

### Theorem 16.1 — False-Positive Probability

$$
\mathrm{FPR}(c)=\Phi\left(-c-\frac d2\right).
$$

### Proof

Under H-b,

$$
Y\sim\mathcal N(-d/2,1).
$$

Therefore,

$$
P_b(Y>c)=1-\Phi(c+d/2).
$$

Applying Gaussian symmetry gives

$$
P_b(Y>c)=\Phi(-c-d/2).
$$

**Q.E.D.**

### Theorem 16.2 — True-Positive Probability

$$
\mathrm{TPR}(c)=\Phi\left(\frac d2-c\right).
$$

### Proof

Under H-a,

$$
Y\sim\mathcal N(d/2,1).
$$

Consequently,

$$
P_a(Y>c)=1-\Phi(c-d/2).
$$

Gaussian symmetry gives

$$
P_a(Y>c)=\Phi(d/2-c).
$$

**Q.E.D.**

### Theorem 16.3 — Exact Gaussian ROC Curve

For a false-positive probability f satisfying

$$
0<f<1,
$$

the optimal Gaussian ROC curve is

$$
\mathrm{TPR}(f)=\Phi\left(\Phi^{-1}(f)+d\right).
$$

**Equation (9).**

### Proof

From Theorem 16.1,

$$
f=\Phi(-c-d/2).
$$

Applying the inverse cumulative distribution function,

$$
\Phi^{-1}(f)=-c-d/2.
$$

Rearranging,

$$
c=-\Phi^{-1}(f)-d/2.
$$

Substitute into the true-positive expression:

$$
\mathrm{TPR}(f)=\Phi\left(\frac d2+\Phi^{-1}(f)+\frac d2\right).
$$

Simplifying gives

$$
\mathrm{TPR}(f)=\Phi(\Phi^{-1}(f)+d).
$$

**Q.E.D.**

### Corollary 16.1 — Structural Equivalence

When the histories have identical observation
distributions, the best achievable ROC curve
is the diagonal:

$$
\mathrm{TPR}(f)=f.
$$

The diagonal is attained using suitable threshold
rules on nondegenerate common observations or
randomised tests.

### Corollary 16.2 — Increasing Separation

For every fixed interior false-positive probability,
the optimal true-positive probability strictly
increases with d.

The ROC curve therefore improves as the historical
mean separation increases relative to noise.

---

## 17. Area Under the ROC Curve

Let Y-a and Y-b be independent discriminant scores
drawn from the respective historical distributions.

For distinct historical means,

$$
Y_a\sim\mathcal N(d/2,1)
$$

and

$$
Y_b\sim\mathcal N(-d/2,1).
$$

The area under the ROC curve is the probability
that a randomly selected alternative observation
receives a greater discriminant score than an
independently selected null observation.

### Theorem 17.1 — Exact Gaussian AUC

$$
\mathrm{AUC}=\Phi\left(\frac d{\sqrt2}\right).
$$

**Equation (10).**

### Proof

Because the scores are independent Gaussian random
variables, their difference is Gaussian.

Its mean is

$$
\mathbb E[Y_a-Y_b]=\frac d2-\left(-\frac d2\right)=d.
$$

Its variance is

$$
\mathrm{Var}(Y_a-Y_b)=1+1=2.
$$

Therefore,

$$
Y_a-Y_b\sim\mathcal N(d,2).
$$

The AUC is

$$
\mathrm{AUC}=P(Y_a>Y_b).
$$

Equivalently,

$$
\mathrm{AUC}=P(Y_a-Y_b>0).
$$

Standardising the Gaussian difference gives

$$
\mathrm{AUC}=1-\Phi\left(-\frac d{\sqrt2}\right).
$$

Applying Gaussian symmetry establishes the result.

**Q.E.D.**

### Boundary Case

For identical historical distributions, the
likelihood-ratio score is constant.

Using the usual convention that tied scores
contribute one-half, the AUC is

$$
\mathrm{AUC}=\frac12.
$$

This agrees with Equation (10) evaluated at d
equal to zero.

### Remark 17.1 — AUC Versus Classification Accuracy

AUC is a ranking-based discrimination quantity.

It is independent of the selected binary prior
probabilities.

It is not generally equal to Bayes-optimal
classification accuracy.

For equal priors,

$$
\mathrm{Acc}^\ast=\Phi(d/2),
$$

whereas

$$
\mathrm{AUC}=\Phi(d/\sqrt2).
$$

These quantities measure different statistical
properties.

---

## 18. Gaussian Likelihood Overlap

### Definition 18.1 — Overlap Coefficient

For two probability densities, define

$$
\mathrm{OVL}(a,b)=\int_{\mathbb R^{|O|}}\min\{L_a(x),L_b(x)\}\,dx.
$$

The overlap coefficient measures their shared
probability mass in the density-minimum sense.

It satisfies

$$
0\leq\mathrm{OVL}(a,b)\leq1.
$$

### Theorem 18.1 — Exact Gaussian Overlap

Under shared Gaussian covariance,

$$
\mathrm{OVL}(a,b)=2\Phi\left(-\frac d2\right).
$$

**Equation (11).**

### Proof

Assume first that d is strictly positive.

Define the likelihood-preference region

$$
B_a=\{x:L_a(x)\geq L_b(x)\}.
$$

Its complement is

$$
B_b=\{x:L_a(x)<L_b(x)\}.
$$

On region B-a, the minimum likelihood is L-b.

On region B-b, the minimum likelihood is L-a.

Consequently,

$$
\mathrm{OVL}(a,b)=\int_{B_a}L_b(x)\,dx+\int_{B_b}L_a(x)\,dx.
$$

Recognising conditional probabilities,

$$
\mathrm{OVL}(a,b)=P_b(B_a)+P_a(B_b).
$$

By the equal-prior decision geometry,

$$
B_a=\{Y\geq0\},\qquad B_b=\{Y<0\}.
$$

The conditional error probabilities were established
in Theorem 10.2:

$$
P_b(Y\geq0)=\Phi(-d/2)
$$

and

$$
P_a(Y<0)=\Phi(-d/2).
$$

Adding gives

$$
\mathrm{OVL}(a,b)=2\Phi(-d/2).
$$

If d equals zero, the conditional densities are
identical.

Their minimum therefore equals either complete
normalised density, whose integral is one.

The formula also gives

$$
2\Phi(0)=1.
$$

Thus the result holds for every nonnegative d.

**Q.E.D.**

### Corollary 18.1 — Relationship to Equal-Prior Error

$$
R^\ast=\frac12\mathrm{OVL}(a,b).
$$

### Mathematical Interpretation

Likelihood overlap is independent of the historical
prior distribution.

It quantifies ambiguity arising from the observation
model itself.

---

## 19. Total Variation Between Historical Observation Laws

### Definition 19.1 — Continuous Total Variation Distance

For two conditional observation densities, define

$$
D_{\mathrm{TV}}(L_a,L_b)=\frac12\int|L_a(x)-L_b(x)|\,dx.
$$

This compares observation probability laws.

It is distinct from the posterior total variation
diagnostic implemented by RBIA for prior sensitivity.

### Theorem 19.1 — Overlap and Total Variation Identity

$$
D_{\mathrm{TV}}(L_a,L_b)=1-\mathrm{OVL}(a,b).
$$

### Proof

For nonnegative real numbers u and v,

$$
|u-v|=u+v-2\min\{u,v\}.
$$

Apply this identity pointwise to the two densities:

$$
|L_a-L_b|=L_a+L_b-2\min\{L_a,L_b\}.
$$

Integrating,

$$
\int|L_a-L_b|\,dx=\int L_a\,dx+\int L_b\,dx-2\int\min\{L_a,L_b\}\,dx.
$$

Both densities integrate to one.

Therefore,

$$
\int|L_a-L_b|\,dx=2-2\mathrm{OVL}(a,b).
$$

Dividing by two proves the identity.

**Q.E.D.**

### Corollary 19.1 — Exact Gaussian Total Variation

$$
D_{\mathrm{TV}}(L_a,L_b)=2\Phi(d/2)-1.
$$

**Equation (12).**

### Corollary 19.2 — Equal-Prior Bayes Risk

$$
R^\ast=\frac{1-D_{\mathrm{TV}}(L_a,L_b)}{2}.
$$

### Corollary 19.3 — Equivalent Historical Distributions

$$
D_{\mathrm{TV}}(L_a,L_b)=0\iff d=0.
$$

For distinct finite Gaussian means and nondegenerate
shared covariance,

$$
0<D_{\mathrm{TV}}(L_a,L_b)<1.
$$

The upper bound is strict because the Gaussian
densities overlap everywhere.

---

## 20. Kullback-Leibler Divergence

### Definition 20.1 — Relative Entropy

The Kullback-Leibler divergence from the observation
law of history a to that of history b is

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\int L_a(x)\log\frac{L_a(x)}{L_b(x)}\,dx.
$$

Equivalently,

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\mathbb E_a[\ell_{ab}(X_O)].
$$

### Theorem 20.1 — Exact Shared-Covariance Gaussian KL Divergence

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\frac12d^2.
$$

**Equation (13).**

### Proof

By Corollary 8.3,

$$
\mathbb E_a[\ell_{ab}(X_O)]=\frac{d^2}{2}.
$$

Substituting this expression into the definition
of KL divergence establishes the result.

**Q.E.D.**

### Alternative Direct Derivation

Under history H-a, write

$$
X_O=\mu_a+\varepsilon,
$$

where

$$
\mathbb E_a[\varepsilon]=0.
$$

The residual relative to history H-b is

$$
X_O-\mu_b=\varepsilon+\Delta.
$$

The Gaussian log-likelihood ratio becomes

$$
\ell_{ab}(X_O)=\frac12\left[(\varepsilon+\Delta)^\top Q(\varepsilon+\Delta)-\varepsilon^\top Q\varepsilon\right].
$$

Expanding and cancelling gives

$$
\ell_{ab}(X_O)=\varepsilon^\top Q\Delta+\frac12\Delta^\top Q\Delta.
$$

Taking expectation eliminates the linear
zero-mean residual term:

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\frac12\Delta^\top Q\Delta.
$$

By the definition of squared Mahalanobis
separation,

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\frac12d^2.
$$

**Q.E.D.**

### Corollary 20.1 — Symmetry Within This Gaussian Family

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=D_{\mathrm{KL}}(L_b\Vert L_a).
$$

### Remark 20.1 — KL Divergence Is Not Generally Symmetric

The symmetry established here follows from the
shared Gaussian covariance assumption.

General Kullback-Leibler divergence is not
symmetric and is not a metric.

Even in this Gaussian family, the squared
Mahalanobis quantity does not generally satisfy
the triangle inequality.

### Corollary 20.2 — Featurewise KL Contributions

Under diagonal covariance,

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\frac12\sum_{j\in O}\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

Thus each observed feature contributes a
nonnegative quantity to the total KL divergence.

---

## 21. Bhattacharyya Coefficient and Distance

### Definition 21.1 — Bhattacharyya Coefficient

Define

$$
\mathrm{BC}(a,b)=\int\sqrt{L_a(x)L_b(x)}\,dx.
$$

### Definition 21.2 — Bhattacharyya Distance

Define

$$
D_B(a,b)=-\log\mathrm{BC}(a,b).
$$

### Theorem 21.1 — Exact Gaussian Bhattacharyya Coefficient

Under shared Gaussian covariance,

$$
\mathrm{BC}(a,b)=e^{-d^2/8}.
$$

**Equation (14).**

### Proof

Let the shared Gaussian normalisation factor be

$$
C_\Sigma=(2\pi)^{-|O|/2}\det(\Sigma_O)^{-1/2}.
$$

The two Gaussian likelihoods are

$$
L_a(x)=C_\Sigma e^{-(x-\mu_a)^\top Q(x-\mu_a)/2}
$$

and

$$
L_b(x)=C_\Sigma e^{-(x-\mu_b)^\top Q(x-\mu_b)/2}.
$$

Taking the geometric mean gives

$$
\sqrt{L_a(x)L_b(x)}=C_\Sigma\exp\left[-\frac14\left((x-\mu_a)^\top Q(x-\mu_a)+(x-\mu_b)^\top Q(x-\mu_b)\right)\right].
$$

Define the midpoint

$$
\mu_0=\frac{\mu_a+\mu_b}{2}.
$$

Write

$$
v=x-\mu_0.
$$

Then

$$
x-\mu_a=v-\frac{\Delta}{2}
$$

and

$$
x-\mu_b=v+\frac{\Delta}{2}.
$$

Expanding both quadratic forms and adding
eliminates their cross terms:

$$
(x-\mu_a)^\top Q(x-\mu_a)+(x-\mu_b)^\top Q(x-\mu_b)=2v^\top Qv+\frac12\Delta^\top Q\Delta.
$$

Substituting into the geometric mean yields

$$
\sqrt{L_a(x)L_b(x)}=C_\Sigma e^{-v^\top Qv/2}e^{-d^2/8}.
$$

The first factor involving x is the normalised
Gaussian density with mean mu-zero and covariance
Sigma-O.

Consequently,

$$
\mathrm{BC}(a,b)=e^{-d^2/8}\int C_\Sigma e^{-(x-\mu_0)^\top Q(x-\mu_0)/2}\,dx.
$$

The integral equals one.

Therefore,

$$
\mathrm{BC}(a,b)=e^{-d^2/8}.
$$

**Q.E.D.**

### Corollary 21.1 — Exact Bhattacharyya Distance

$$
D_B(a,b)=\frac18d^2.
$$

**Equation (15).**

### Proof

By definition,

$$
D_B(a,b)=-\log(e^{-d^2/8})=\frac18d^2.
$$

**Q.E.D.**

### Corollary 21.2 — Relationship to KL Divergence

Within the shared-covariance Gaussian family,

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=4D_B(a,b).
$$

This identity is specific to the stated model
and does not hold for arbitrary probability
distributions.

---

## 22. Hellinger Distance

### Definition 22.1 — Squared Hellinger Distance

Use the normalised convention

$$
D_H^2(a,b)=\frac12\int(\sqrt{L_a(x)}-\sqrt{L_b(x)})^2\,dx.
$$

Under this convention,

$$
0\leq D_H(a,b)\leq1.
$$

### Theorem 22.1 — Bhattacharyya-Hellinger Identity

$$
D_H^2(a,b)=1-\mathrm{BC}(a,b).
$$

### Proof

Expand the squared difference:

$$
(\sqrt{L_a}-\sqrt{L_b})^2=L_a+L_b-2\sqrt{L_aL_b}.
$$

Integrating and multiplying by one-half gives

$$
D_H^2=\frac12\left[\int L_a\,dx+\int L_b\,dx-2\int\sqrt{L_aL_b}\,dx\right].
$$

Since both densities integrate to one,

$$
D_H^2=1-\mathrm{BC}(a,b).
$$

**Q.E.D.**

### Corollary 22.1 — Exact Gaussian Hellinger Distance

$$
D_H(a,b)=\sqrt{1-e^{-d^2/8}}.
$$

**Equation (16).**

### Corollary 22.2 — Equivalence Condition

$$
D_H(a,b)=0\iff d=0.
$$

### Remark 22.1 — Normalisation Conventions

Some mathematical references define Hellinger distance
without the factor one-half in its squared integral.

Those conventions differ by a constant scale factor.

The convention used here restricts the distance to
the interval from zero to one.

---

## 23. Chernoff Information

### Definition 23.1 — Chernoff Integral

For a parameter u satisfying

$$
0\leq u\leq1,
$$

define

$$
C_u(a,b)=\int L_a(x)^uL_b(x)^{1-u}\,dx.
$$

### Definition 23.2 — Chernoff Information

$$
C(a,b)=-\log\left(\min_{0\leq u\leq1}C_u(a,b)\right).
$$

### Theorem 23.1 — Exact Gaussian Chernoff Integral

Under shared Gaussian covariance,

$$
C_u(a,b)=\exp\left[-\frac12u(1-u)d^2\right].
$$

### Proof

Define the weighted historical mean

$$
\mu_u=u\mu_a+(1-u)\mu_b.
$$

The product of powered Gaussian densities is

$$
L_a(x)^uL_b(x)^{1-u}=C_\Sigma\exp\left[-\frac12\left(u(x-\mu_a)^\top Q(x-\mu_a)+(1-u)(x-\mu_b)^\top Q(x-\mu_b)\right)\right].
$$

The weighted quadratic forms satisfy

$$
u(x-\mu_a)^\top Q(x-\mu_a)+(1-u)(x-\mu_b)^\top Q(x-\mu_b)=(x-\mu_u)^\top Q(x-\mu_u)+u(1-u)\Delta^\top Q\Delta.
$$

To verify this identity, expand the left-hand side:

$$
x^\top Qx-2\mu_u^\top Qx+u\mu_a^\top Q\mu_a+(1-u)\mu_b^\top Q\mu_b.
$$

The final weighted mean-square expression satisfies

$$
u\mu_a^\top Q\mu_a+(1-u)\mu_b^\top Q\mu_b=\mu_u^\top Q\mu_u+u(1-u)\Delta^\top Q\Delta.
$$

Substituting establishes the weighted quadratic
identity.

Consequently,

$$
L_a(x)^uL_b(x)^{1-u}=C_\Sigma e^{-(x-\mu_u)^\top Q(x-\mu_u)/2}e^{-u(1-u)d^2/2}.
$$

The first exponential factor together with
C-Sigma forms a normalised Gaussian density.

Integrating gives

$$
C_u(a,b)=e^{-u(1-u)d^2/2}.
$$

**Q.E.D.**

### Theorem 23.2 — Exact Gaussian Chernoff Information

$$
C(a,b)=\frac18d^2.
$$

**Equation (17).**

### Proof

By Theorem 23.1,

$$
-\log C_u(a,b)=\frac12u(1-u)d^2.
$$

The quadratic function

$$
u(1-u)=\frac14-(u-\frac12)^2
$$

attains its maximum at u equal to one-half.

Its maximum value is one-quarter.

Consequently,

$$
C(a,b)=\frac12\cdot\frac14d^2=\frac18d^2.
$$

When d equals zero, every value of u yields zero
Chernoff information, and the same formula holds.

**Q.E.D.**

### Corollary 23.1 — Chernoff-Bhattacharyya Equality

For shared-covariance Gaussian distributions,

$$
C(a,b)=D_B(a,b).
$$

This equality need not hold for general probability
distributions.

---

## 24. General Bounds on Binary Classification Error

For binary prior probabilities alpha and beta,
the minimum zero-one classification risk is

$$
R^\ast=\int\min\{\alpha L_a(x),\beta L_b(x)\}\,dx.
$$

### Proof of the Risk Representation

At each observation, the Bayes classifier selects
the history with greater posterior probability.

Equivalently, it selects the greater of the two
prior-weighted densities.

The density contribution associated with an error
is the smaller prior-weighted density.

Integrating over the complete observation space
gives the stated minimum risk.

**Q.E.D.**

### Theorem 24.1 — Bhattacharyya Error Upper Bound

$$
R^\ast\leq\sqrt{\alpha\beta}\,\mathrm{BC}(a,b).
$$

### Proof

For any nonnegative numbers v and w,

$$
\min\{v,w\}\leq\sqrt{vw}.
$$

Apply the inequality to the weighted likelihoods:

$$
\min\{\alpha L_a,\beta L_b\}\leq\sqrt{\alpha\beta}\sqrt{L_aL_b}.
$$

Integrating gives

$$
R^\ast\leq\sqrt{\alpha\beta}\int\sqrt{L_aL_b}\,dx.
$$

The integral is the Bhattacharyya coefficient.

This proves the result.

**Q.E.D.**

### Corollary 24.1 — Gaussian Bhattacharyya Error Bound

$$
R^\ast\leq\sqrt{\alpha\beta}\,e^{-d^2/8}.
$$

**Equation (18).**

### Corollary 24.2 — Equal-Prior Exponential Error Bound

If the priors are equal,

$$
R^\ast\leq\frac12e^{-d^2/8}.
$$

### Theorem 24.2 — General Chernoff Error Bound

For every u between zero and one,

$$
R^\ast\leq\alpha^u\beta^{1-u}C_u(a,b).
$$

### Proof

For positive v and w,

$$
\min\{v,w\}\leq v^uw^{1-u}.
$$

If v is at most w, then

$$
v^uw^{1-u}\geq v^uv^{1-u}=v.
$$

The opposite case is symmetric.

Applying the inequality to the weighted
likelihoods and integrating gives

$$
R^\ast\leq\int(\alpha L_a)^u(\beta L_b)^{1-u}\,dx.
$$

Extracting the prior factors establishes the
claimed bound.

**Q.E.D.**

### Corollary 24.3 — Optimised Gaussian Chernoff Bound

$$
R^\ast\leq\min_{0\leq u\leq1}\left[\alpha^u\beta^{1-u}e^{-u(1-u)d^2/2}\right].
$$

For positive priors and d greater than zero,
the unconstrained minimiser of the logarithm
of the bound is

$$
u_0=\frac12-\frac{\log(\alpha/\beta)}{d^2}.
$$

The constrained minimiser is

$$
u^\ast=\min\{1,\max\{0,u_0\}\}.
$$

### Proof

The logarithm of the bound is

$$
f(u)=u\log\alpha+(1-u)\log\beta-\frac12u(1-u)d^2.
$$

Its derivative is

$$
f'(u)=\log(\alpha/\beta)-\frac12d^2+ud^2.
$$

Setting this derivative equal to zero gives

$$
u=\frac12-\frac{\log(\alpha/\beta)}{d^2}.
$$

The second derivative is

$$
f''(u)=d^2>0.
$$

Thus the logarithmic objective is strictly convex.

Restricting its minimiser to the closed unit interval
gives the clipped expression above.

**Q.E.D.**

### Remark 24.1 — Bounds Versus Exact Risk

The Chernoff and Bhattacharyya expressions are upper
bounds.

For the binary shared-covariance Gaussian model,
the exact error formula in Equation (6) is available
and should not be confused with these bounds.

---

## 25. Lower and Upper Error Bounds Through Distributional Overlap

### Theorem 25.1 — Prior-Weighted Overlap Lower Bound

$$
R^\ast\geq\min\{\alpha,\beta\}\mathrm{OVL}(a,b).
$$

### Proof

Let

$$
c=\min\{\alpha,\beta\}.
$$

Both prior probabilities are at least c.

Therefore,

$$
\alpha L_a\geq cL_a
$$

and

$$
\beta L_b\geq cL_b.
$$

Taking pointwise minima preserves the inequality:

$$
\min\{\alpha L_a,\beta L_b\}\geq c\min\{L_a,L_b\}.
$$

Integrating proves the stated bound.

**Q.E.D.**

### Corollary 25.1 — Gaussian Error Lower Bound

$$
R^\ast\geq2\min\{\alpha,\beta\}\Phi(-d/2).
$$

For positive priors and any finite separation,
the right-hand side is strictly positive.

Consequently, perfect classification from one
nondegenerate Gaussian observation is impossible.

### Theorem 25.2 — Total Variation Bounds Through Bhattacharyya Coefficient

$$
1-\mathrm{BC}(a,b)\leq D_{\mathrm{TV}}(L_a,L_b)\leq\sqrt{1-\mathrm{BC}(a,b)^2}.
$$

### Proof of the Lower Bound

Pointwise,

$$
\min\{L_a,L_b\}\leq\sqrt{L_aL_b}.
$$

Integrating gives

$$
\mathrm{OVL}(a,b)\leq\mathrm{BC}(a,b).
$$

Since total variation is one minus overlap,

$$
D_{\mathrm{TV}}(L_a,L_b)\geq1-\mathrm{BC}(a,b).
$$

### Proof of the Upper Bound

Factor the absolute density difference:

$$
|L_a-L_b|=|\sqrt{L_a}-\sqrt{L_b}|(\sqrt{L_a}+\sqrt{L_b}).
$$

By the Cauchy-Schwarz inequality,

$$
\int|L_a-L_b|\,dx\leq\sqrt{\int(\sqrt{L_a}-\sqrt{L_b})^2\,dx}\sqrt{\int(\sqrt{L_a}+\sqrt{L_b})^2\,dx}.
$$

The first integral equals

$$
2-2\mathrm{BC}(a,b).
$$

The second integral equals

$$
2+2\mathrm{BC}(a,b).
$$

Consequently,

$$
\int|L_a-L_b|\,dx\leq2\sqrt{1-\mathrm{BC}(a,b)^2}.
$$

Dividing by two gives the upper bound.

**Q.E.D.**

### Corollary 25.2 — Equal-Prior Bhattacharyya Risk Bounds

Under equal priors,

$$
\frac{1-\sqrt{1-e^{-d^2/4}}}{2}\leq R^\ast\leq\frac12e^{-d^2/8}.
$$

These bounds are consistent with the exact
Gaussian risk formula.

---

## 26. Gaussian Tail Bounds and Large-Separation Behaviour

Define the Gaussian upper-tail function by

$$
\overline\Phi(x)=1-\Phi(x).
$$

For positive x,

$$
\overline\Phi(x)=\int_x^\infty\phi(v)\,dv.
$$

### Theorem 26.1 — Gaussian Mills Bounds

For x greater than zero,

$$
\frac{x}{1+x^2}\phi(x)\leq\overline\Phi(x)\leq\frac{\phi(x)}{x}.
$$

### Proof of the Upper Bound

For every v at least x,

$$
1\leq\frac vx.
$$

Therefore,

$$
\int_x^\infty\phi(v)\,dv\leq\frac1x\int_x^\infty v\phi(v)\,dv.
$$

The Gaussian density derivative satisfies

$$
\phi'(v)=-v\phi(v).
$$

Consequently,

$$
\int_x^\infty v\phi(v)\,dv=\phi(x).
$$

Substitution proves the upper bound.

### Proof of the Lower Bound

Integration by parts gives

$$
\overline\Phi(x)=\frac{\phi(x)}x-\int_x^\infty\frac{\phi(v)}{v^2}\,dv.
$$

For v at least x,

$$
\frac1{v^2}\leq\frac1{x^2}.
$$

Therefore,

$$
\int_x^\infty\frac{\phi(v)}{v^2}\,dv\leq\frac{\overline\Phi(x)}{x^2}.
$$

Substituting this inequality gives

$$
\overline\Phi(x)\geq\frac{\phi(x)}x-\frac{\overline\Phi(x)}{x^2}.
$$

Rearranging,

$$
\left(1+\frac1{x^2}\right)\overline\Phi(x)\geq\frac{\phi(x)}x.
$$

Dividing by the positive coefficient yields

$$
\overline\Phi(x)\geq\frac{x}{1+x^2}\phi(x).
$$

Both bounds are established.

**Q.E.D.**

### Corollary 26.1 — Equal-Prior Error Tail Bounds

Substituting x equal to d divided by two gives

$$
\frac{2d}{d^2+4}\phi(d/2)\leq R^\ast(d)\leq\frac2d\phi(d/2).
$$

These bounds apply for strictly positive d.

### Corollary 26.2 — Large-Separation Error Asymptotic

As d tends to infinity,

$$
R^\ast(d)\sim\frac{2}{d\sqrt{2\pi}}e^{-d^2/8}.
$$

### Proof

The upper Mills bound is

$$
U(x)=\frac{\phi(x)}x.
$$

The lower bound is

$$
L(x)=\frac{x}{1+x^2}\phi(x).
$$

Their ratio satisfies

$$
\frac{L(x)}{U(x)}=\frac{x^2}{1+x^2}\longrightarrow1.
$$

Since the Gaussian upper tail lies between these
bounds, the squeeze theorem gives

$$
\overline\Phi(x)\sim\frac{\phi(x)}x.
$$

Substituting x equal to d divided by two establishes
the stated classification-error asymptotic.

**Q.E.D.**

### Mathematical Interpretation

At large Mahalanobis separation, the dominant
reduction in optimal equal-prior classification
error is exponential in squared separation.

The characteristic exponent is d squared
divided by eight.

---

## 27. Effect of Repeated Independent Observations

**Status: Derived theoretical extension; repeated
evidence pooling is not a public RBIA inference
operation.**

Suppose n conditionally independent and identically
distributed observations concern one shared
latent historical hypothesis.

The fixed observation mask and model parameters
remain unchanged.

### Theorem 27.1 — Joint Mahalanobis Separation

The combined separation is

$$
d_n=\sqrt n\,d.
$$

**Equation (19).**

### Proof

Stack the n observed vectors into one combined
random vector.

Its conditional mean difference consists of n
copies of Delta.

Conditional independence gives a block-diagonal
joint covariance containing n copies of Sigma-O.

The joint squared Mahalanobis separation is
therefore the sum of the individual squared
separations:

$$
d_n^2=\sum_{i=1}^{n}\Delta^\top\Sigma_O^{-1}\Delta.
$$

Each term equals d squared.

Consequently,

$$
d_n^2=nd^2.
$$

Taking the nonnegative square root gives

$$
d_n=\sqrt n\,d.
$$

**Q.E.D.**

### Corollary 27.1 — Equal-Prior Repeated-Observation Error

$$
R_n^\ast=\Phi\left(-\frac{\sqrt n\,d}{2}\right).
$$

### Corollary 27.2 — Unequal-Prior Repeated-Observation Error

For d greater than zero,

$$
R_n^\ast=\alpha\Phi\left(-\frac{\sqrt n\,d}{2}-\frac{r}{\sqrt n\,d}\right)+\beta\Phi\left(-\frac{\sqrt n\,d}{2}+\frac{r}{\sqrt n\,d}\right).
$$

### Corollary 27.3 — Repeated-Observation KL Divergence

$$
D_{\mathrm{KL}}(L_a^{(n)}\Vert L_b^{(n)})=\frac n2d^2.
$$

### Corollary 27.4 — Repeated-Observation Chernoff Information

$$
C_n(a,b)=\frac n8d^2.
$$

### Remark 27.1 — Structural Equivalence Cannot Be Removed

If

$$
d=0,
$$

then

$$
d_n=0
$$

for every observation count.

Repeated observations do not resolve exact
structural observational equivalence.

### Remark 27.2 — Independent Entities Are Different

RBIA ordinarily evaluates each input row as a
separate entity.

Multiple rows must not automatically be treated
as repeated evidence about one shared historical
hypothesis.

The repeated-observation results require the
explicit shared-history generative assumption
stated above.

---

## 28. Theoretical Observation-Count Requirements

Suppose the histories have equal priors and
strictly positive single-observation separation.

Let epsilon denote a desired maximum theoretical
classification error.

Assume

$$
0<\varepsilon<\frac12.
$$

### Theorem 28.1 — Minimum Required Observation Count

The minimum positive integer observation count is

$$
n_{\min}=\left\lceil\frac{4[\Phi^{-1}(1-\varepsilon)]^2}{d^2}\right\rceil.
$$

**Equation (20).**

### Proof

The repeated-observation classification error is

$$
R_n^\ast=\Phi\left(-\frac{\sqrt n\,d}{2}\right).
$$

Requiring

$$
R_n^\ast\leq\varepsilon
$$

and applying Theorem 14.1 gives

$$
\sqrt n\,d\geq2\Phi^{-1}(1-\varepsilon).
$$

Both sides are positive.

Squaring,

$$
nd^2\geq4[\Phi^{-1}(1-\varepsilon)]^2.
$$

Since d squared is positive,

$$
n\geq\frac{4[\Phi^{-1}(1-\varepsilon)]^2}{d^2}.
$$

The observation count must be an integer.

Taking the ceiling gives the smallest admissible
integer satisfying the inequality.

**Q.E.D.**

### Numerical Example

Suppose one observation provides separation

$$
d=1.
$$

| Desired theoretical accuracy | Maximum error | Minimum independent observations |
|---|---:|---:|
| 90% | 0.10 | 7 |
| 95% | 0.05 | 11 |
| 99% | 0.01 | 22 |
| 99.9% | 0.001 | 39 |

The table assumes every observation independently
measures the same latent historical configuration.

### Corollary 28.1 — Inverse-Squared Separation Scaling

Ignoring integer rounding, the required observation
count is proportional to

$$
\frac1{d^2}.
$$

Halving the single-observation separation multiplies
the unrounded required observation count by four.

### Remark 28.1 — Zero Separation

If d equals zero, no finite or infinite observation
count can reduce the equal-prior classification error
below one-half under the same observational model.

---

## 29. Asymptotic Classification Error Exponent

Consider equal-prior repeated-observation inference
with fixed positive separation.

By the Gaussian large-separation asymptotic,

$$
R_n^\ast\sim\frac{2}{\sqrt n\,d\sqrt{2\pi}}e^{-nd^2/8}.
$$

### Theorem 29.1 — Exact Asymptotic Error Exponent

$$
\lim_{n\to\infty}-\frac1n\log R_n^\ast=\frac18d^2.
$$

**Equation (21).**

### Proof

Write the asymptotic risk as

$$
R_n^\ast=\frac{2}{\sqrt n\,d\sqrt{2\pi}}e^{-nd^2/8}(1+o(1)).
$$

Taking logarithms gives

$$
\log R_n^\ast=\log\left(\frac{2}{d\sqrt{2\pi}}\right)-\frac12\log n-\frac n8d^2+o(1).
$$

Multiplying by negative one divided by n,

$$
-\frac1n\log R_n^\ast=\frac18d^2+\frac{\log n}{2n}-\frac1n\log\left(\frac{2}{d\sqrt{2\pi}}\right)+o(1/n).
$$

All terms other than d squared divided by eight
converge to zero.

Consequently,

$$
\lim_{n\to\infty}-\frac1n\log R_n^\ast=\frac18d^2.
$$

**Q.E.D.**

### Corollary 29.1 — Chernoff Error Exponent

The asymptotic error exponent equals the
Chernoff information of one observation:

$$
\lim_{n\to\infty}-\frac1n\log R_n^\ast=C(a,b).
$$

### Corollary 29.2 — Fixed Unequal Positive Priors

The same asymptotic error exponent holds when
the two prior probabilities are fixed, positive
and unequal.

### Proof

By Theorem 25.1,

$$
R_n^\ast\geq2\min\{\alpha,\beta\}\Phi(-\sqrt n\,d/2).
$$

By the Bhattacharyya upper bound,

$$
R_n^\ast\leq\sqrt{\alpha\beta}\,e^{-nd^2/8}.
$$

The lower and upper bounds have the same
logarithmic decay rate after division by n.

The fixed positive prior-dependent factors
do not affect that rate.

Applying the squeeze theorem proves the
corollary.

**Q.E.D.**

### Mathematical Interpretation

For two structurally distinguishable Gaussian
histories, repeated independent observations
reduce optimal classification error exponentially.

The rate is determined by the squared Mahalanobis
separation.

This is a model-relative asymptotic result rather
than a guarantee about finite empirical datasets.

---

## 30. Independent Observations with Different Measurement Conditions

Suppose n conditionally independent measurements
of one shared historical hypothesis have different
measurement covariances or observed-feature sets.

For observation i, define its pairwise separation by

$$
d_i^2=(\mu_{a,i}-\mu_{b,i})^\top\Sigma_i^{-1}(\mu_{a,i}-\mu_{b,i}).
$$

Each observation has a covariance shared between
the two histories.

### Theorem 30.1 — Additivity of Squared Separation

The total joint squared separation is

$$
d_{\mathrm{joint}}^2=\sum_{i=1}^{n}d_i^2.
$$

### Proof

Conditional independence makes the combined
covariance block diagonal.

The joint mean difference is the concatenation
of the individual mean differences.

Evaluating the joint Mahalanobis quadratic form
therefore gives the sum of the individual
quadratic forms.

This is exactly the stated identity.

**Q.E.D.**

### Corollary 30.1 — Combined Equal-Prior Error

$$
R^\ast=\Phi\left(-\frac12\sqrt{\sum_{i=1}^{n}d_i^2}\right).
$$

### Corollary 30.2 — Combined Relative Entropy

$$
D_{\mathrm{KL}}^{\mathrm{joint}}=\frac12\sum_{i=1}^{n}d_i^2.
$$

### Remark 30.1 — Dependence Between Measurements

The additive formula requires the stated conditional
independence or an equivalent block-diagonal covariance
structure.

Correlated repeated observations cannot generally
be counted as independent pieces of historical
evidence.

Their combined separation must account for the
complete joint covariance.

---

## 31. Multiclass Historical Classification

Return to a finite historical space containing K
candidate hypotheses.

Let the historical prior probabilities satisfy

$$
\sum_{h=1}^{K}\pi_h=1.
$$

Define the marginal observation density by

$$
f(x)=\sum_{h=1}^{K}\pi_hL_h(x).
$$

### Theorem 31.1 — Exact Multiclass Bayes Risk

Under zero-one classification loss,

$$
R_K^\ast=1-\int\max_{1\leq h\leq K}\{\pi_hL_h(x)\}\,dx.
$$

**Equation (22).**

### Proof

The minimum conditional zero-one loss is

$$
1-\max_hp_h(x).
$$

Taking expectation over the marginal observation
density gives

$$
R_K^\ast=\int[1-\max_hp_h(x)]f(x)\,dx.
$$

Since f integrates to one,

$$
R_K^\ast=1-\int f(x)\max_hp_h(x)\,dx.
$$

Bayes' theorem gives

$$
f(x)p_h(x)=\pi_hL_h(x).
$$

Therefore,

$$
f(x)\max_hp_h(x)=\max_h\{\pi_hL_h(x)\}.
$$

Substitution proves the result.

**Q.E.D.**

### Remark 31.1 — Absence of a Universal Pairwise Error Formula

The binary error formula depends only on two
historical means, their shared covariance and
their binary priors.

Multiclass error depends on the complete
configuration of the historical means.

The smallest pairwise separation alone does
not generally determine the exact multiclass
classification risk.

---

## 32. Pairwise Lower Bounds on Multiclass Error

Define the prior-weighted pairwise overlap by

$$
B_{ab}=\int\min\{\pi_aL_a(x),\pi_bL_b(x)\}\,dx.
$$

Here B-ab is a weighted overlap quantity, not
the Bayes factor used in the decision-theory
document.

### Theorem 32.1 — Pairwise Multiclass Error Lower Bound

For any distinct candidate pair,

$$
R_K^\ast\geq B_{ab}.
$$

### Proof

At a fixed observation, write

$$
v_h=\pi_hL_h(x).
$$

The local error density is

$$
\sum_{h=1}^{K}v_h-\max_hv_h.
$$

For any two distinct indices a and b, at least
one of their two contributions is not removed
by subtracting the maximum.

Consequently,

$$
\sum_hv_h-\max_hv_h\geq\min\{v_a,v_b\}.
$$

Integrating over the observation space proves

$$
R_K^\ast\geq B_{ab}.
$$

**Q.E.D.**

### Corollary 32.1 — Binary-Normalised Representation

When both priors are positive, define

$$
\alpha_{ab}=\frac{\pi_a}{\pi_a+\pi_b}
$$

and

$$
\beta_{ab}=\frac{\pi_b}{\pi_a+\pi_b}.
$$

Then

$$
B_{ab}=(\pi_a+\pi_b)R_{ab}^\ast,
$$

where R-ab-star is the exact binary Bayes risk
calculated using those normalised pairwise priors.

### Corollary 32.2 — Strongest Individual Pairwise Lower Bound

$$
R_K^\ast\geq\max_{a<b}B_{ab}
$$

when at least two candidates exist.

### Mathematical Interpretation

A difficult-to-distinguish pair of positively
supported histories creates an unavoidable
contribution to multiclass error.

However, the complete multiclass error may be
larger because other candidate pairs introduce
additional ambiguity.

---

## 33. Pairwise Upper Bounds on Multiclass Error

### Theorem 33.1 — Sum-of-Pairs Error Upper Bound

$$
R_K^\ast\leq\sum_{a<b}B_{ab}.
$$

### Proof

At a fixed observation, again define

$$
v_h=\pi_hL_h(x).
$$

Choose an index k attaining the maximum value:

$$
v_k=\max_hv_h.
$$

Then

$$
\sum_hv_h-\max_hv_h=\sum_{h\neq k}v_h.
$$

Because v-k is at least every other coordinate,

$$
\min\{v_k,v_h\}=v_h
$$

for every h different from k.

Thus

$$
\sum_hv_h-\max_hv_h=\sum_{h\neq k}\min\{v_k,v_h\}.
$$

The complete sum over all distinct unordered
pairs includes these terms and possibly other
nonnegative terms.

Therefore,

$$
\sum_hv_h-\max_hv_h\leq\sum_{a<b}\min\{v_a,v_b\}.
$$

Integrating establishes the result.

**Q.E.D.**

### Corollary 33.1 — Gaussian Bhattacharyya Multiclass Bound

Applying the pairwise geometric-mean inequality,

$$
R_K^\ast\leq\sum_{a<b}\sqrt{\pi_a\pi_b}\,e^{-d_{ab}^2/8}.
$$

**Equation (23).**

### Corollary 33.2 — Uniform-Prior Minimum-Separation Bound

Suppose K is at least two and every historical
prior equals one divided by K.

Define

$$
d_{\min}=\min_{a<b}d_{ab}.
$$

Then

$$
R_K^\ast\leq\frac{K-1}{2}e^{-d_{\min}^2/8}.
$$

### Proof

Under uniform priors,

$$
\sqrt{\pi_a\pi_b}=\frac1K.
$$

There are

$$
\frac{K(K-1)}2
$$

distinct unordered pairs.

Every pairwise exponential factor is at most

$$
e^{-d_{\min}^2/8}.
$$

Consequently,

$$
R_K^\ast\leq\frac1K\frac{K(K-1)}2e^{-d_{\min}^2/8}.
$$

Simplifying proves the bound.

**Q.E.D.**

### Corollary 33.3 — Prior-Only Upper Bound

Independently of pairwise separation,

$$
R_K^\ast\leq1-\max_h\pi_h.
$$

The Bayes-optimal classifier cannot have greater
expected error than a classifier that always
selects a maximum-prior history.

### Remark 33.1 — Loose Multiclass Bounds

The pairwise upper bounds can exceed one or be
larger than the prior-only error bound.

They remain mathematically valid but may be
uninformative.

A stronger combined upper bound is obtained by
taking the minimum of the available valid bounds.

### Remark 33.2 — Pairwise Overlaps Are Not Disjoint Errors

Pairwise overlap contributions may correspond
to overlapping regions of the observation space.

They must not generally be added and interpreted
as the exact multiclass error.

---

## 34. Feature-Specific Discriminatory Information

Under the diagonal covariance model, define the
pairwise contribution of feature j by

$$
c_{ab,j}=\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

Then

$$
d_{ab,O}^2=\sum_{j\in O}c_{ab,j}.
$$

Every feature contribution is nonnegative.

### Theorem 34.1 — Separation Monotonicity Under Feature Addition

If two observation masks satisfy

$$
O_1\subseteq O_2,
$$

then

$$
d_{ab,O_1}^2\leq d_{ab,O_2}^2.
$$

### Proof

The larger feature set can be partitioned into
the smaller feature set and its additional
coordinates.

Consequently,

$$
d_{ab,O_2}^2=d_{ab,O_1}^2+\sum_{j\in O_2\setminus O_1}c_{ab,j}.
$$

Every additional contribution is nonnegative.

This establishes the inequality.

**Q.E.D.**

### Corollary 34.1 — Exact Increase in Separation

$$
d_{ab,O_2}^2-d_{ab,O_1}^2=\sum_{j\in O_2\setminus O_1}c_{ab,j}.
$$

### Corollary 34.2 — Equality Condition

Adding features leaves the separation unchanged
if and only if every added feature has equal
historical means for the pair:

$$
m_{aj}=m_{bj}\qquad\text{for every }j\in O_2\setminus O_1.
$$

### Corollary 34.3 — Equal-Prior Error Monotonicity

Under the fixed binary Gaussian model,

$$
R^\ast(O_2)\leq R^\ast(O_1).
$$

### Remark 34.1 — Pair-Specific Informativeness

A feature may contribute zero separation for one
historical pair while providing substantial
separation for another pair.

Feature informativeness must therefore be interpreted
relative to the historical comparison being made.

---

## 35. Random Missingness and Expected Separation

Suppose each feature is independently retained
with probability one minus rho.

Define the availability indicators by

$$
R_j\sim\mathrm{Bernoulli}(1-\rho).
$$

Assume the mask is independent of the latent
history and complete observation values.

The realised squared separation is

$$
d_R^2=\sum_{j=1}^{D}R_jc_{ab,j}.
$$

### Theorem 35.1 — Expected Squared Separation

$$
\mathbb E[d_R^2]=(1-\rho)d_{\mathrm{full}}^2.
$$

### Proof

By linearity of expectation,

$$
\mathbb E[d_R^2]=\sum_{j=1}^{D}\mathbb E[R_j]c_{ab,j}.
$$

Every availability indicator has expectation
one minus rho.

Therefore,

$$
\mathbb E[d_R^2]=(1-\rho)\sum_{j=1}^{D}c_{ab,j}.
$$

The final sum equals the complete squared
Mahalanobis separation.

**Q.E.D.**

### Theorem 35.2 — Separation Variance

Under independent availability indicators,

$$
\mathrm{Var}(d_R^2)=\rho(1-\rho)\sum_{j=1}^{D}c_{ab,j}^2.
$$

### Proof

Independence eliminates all cross-covariance
terms in the variance of the weighted sum.

Thus,

$$
\mathrm{Var}(d_R^2)=\sum_{j=1}^{D}c_{ab,j}^2\mathrm{Var}(R_j).
$$

The Bernoulli variance is

$$
\mathrm{Var}(R_j)=\rho(1-\rho).
$$

Substituting proves the result.

**Q.E.D.**

### Remark 35.1 — Mean Identity Without Independence

The expected squared separation identity requires
only the stated marginal retention probabilities.

Independence is required for the displayed variance
formula, not for the mean identity.

---

## 36. Exact Expected Classification Error Under MCAR

Assume equal binary historical priors and an
independent Bernoulli missingness mechanism.

For a realised observation mask O, the optimal
conditional classification error is

$$
R^\ast(O)=\Phi(-d_O/2).
$$

### Theorem 36.1 — Exact Mask-Averaged Bayes Risk

The complete expected error is

$$
\overline R^\ast=\sum_{O\subseteq\{1,\ldots,D\}}(1-\rho)^{|O|}\rho^{D-|O|}\Phi(-d_O/2).
$$

**Equation (24).**

### Proof

Under MCAR, the mask distribution is independent
of historical labels.

Consequently, the conditional historical priors
remain equal for every mask with positive
probability.

The probability of a particular mask is

$$
P(O)=(1-\rho)^{|O|}\rho^{D-|O|}.
$$

By the law of total expectation,

$$
\overline R^\ast=\sum_OP(O)R^\ast(O).
$$

Substitution gives the stated finite sum.

**Q.E.D.**

### Boundary Cases

For complete measurement availability,

$$
\rho=0,
$$

the expected error reduces to the complete-feature
classification error.

For complete missingness,

$$
\rho=1,
$$

the expected error equals one-half.

Terms with exponent zero are interpreted using
the empty-product convention.

### Remark 36.1 — Unequal Priors

For unequal binary priors, the same mask-averaging
construction remains valid after replacing the
equal-prior error function by Equation (6),
with Equation (7) used for zero separation.

---

## 37. Why Expected Separation Does Not Determine Expected Error

Define the error as a function of squared
separation:

$$
g(v)=\Phi\left(-\frac{\sqrt v}{2}\right),\qquad v\geq0.
$$

### Theorem 37.1 — Convexity of Equal-Prior Error in Squared Separation

For positive v,

$$
g'(v)=-\frac{\phi(\sqrt v/2)}{4\sqrt v}.
$$

The second derivative is

$$
g''(v)=\frac{(v+4)\phi(\sqrt v/2)}{32v^{3/2}}>0.
$$

### Proof

Differentiating the cumulative distribution
function by the chain rule gives

$$
g'(v)=\phi(-\sqrt v/2)\left(-\frac1{4\sqrt v}\right).
$$

By Gaussian density symmetry,

$$
g'(v)=-\frac{\phi(\sqrt v/2)}{4\sqrt v}.
$$

Now differentiate the density term.

Since

$$
\phi'(x)=-x\phi(x),
$$

we obtain

$$
\frac{d}{dv}\phi(\sqrt v/2)=-\frac18\phi(\sqrt v/2).
$$

Applying the product rule to the first derivative,

$$
g''(v)=\frac{\phi(\sqrt v/2)}{32\sqrt v}+\frac{\phi(\sqrt v/2)}{8v^{3/2}}.
$$

Combining terms gives

$$
g''(v)=\frac{(v+4)\phi(\sqrt v/2)}{32v^{3/2}}.
$$

Every factor is positive for positive v.

Hence g is strictly convex on the positive
real line.

Its continuous extension to zero preserves
convexity on the nonnegative real line.

**Q.E.D.**

### Theorem 37.2 — Expected Missingness Error Lower Bound

Under equal priors and independent MCAR missingness,

$$
\mathbb E[R^\ast(O)]\geq\Phi\left(-\frac{\sqrt{1-\rho}\,d_{\mathrm{full}}}{2}\right).
$$

**Equation (25).**

### Proof

The expected classification error is

$$
\mathbb E[g(d_R^2)].
$$

By convexity and Jensen's inequality,

$$
\mathbb E[g(d_R^2)]\geq g(\mathbb E[d_R^2]).
$$

Using Theorem 35.1,

$$
\mathbb E[d_R^2]=(1-\rho)d_{\mathrm{full}}^2.
$$

Substituting into g gives

$$
g(\mathbb E[d_R^2])=\Phi\left(-\frac{\sqrt{1-\rho}\,d_{\mathrm{full}}}{2}\right).
$$

This proves the lower bound.

**Q.E.D.**

### Mathematical Interpretation

Replacing random squared separation by its mean
generally produces an overly optimistic estimate
of expected classification performance.

The exact expected error requires averaging the
nonlinear error function over the possible masks.

---

## 38. Worked Example of Missingness-Induced Error

Consider two histories with one discriminatory
feature and complete-data separation

$$
d_{\mathrm{full}}=4.
$$

Let the feature be independently unavailable
with probability

$$
\rho=0.5.
$$

Assume equal historical priors.

### 38.1 — Error When the Feature Is Available

The conditional optimal error is

$$
R^\ast_{\mathrm{observed}}=\Phi(-2)\approx0.022750132.
$$

### 38.2 — Error When the Feature Is Unavailable

The separation becomes zero.

Consequently,

$$
R^\ast_{\mathrm{missing}}=0.5.
$$

### 38.3 — Exact Expected Error

The two mask states have equal probability.

Therefore,

$$
\overline R^\ast=\frac12(0.022750132)+\frac12(0.5).
$$

Numerically,

$$
\overline R^\ast\approx0.261375066.
$$

The expected optimal classification accuracy is

$$
\mathrm{Acc}^\ast\approx0.738624934.
$$

### 38.4 — Expected-Separation Substitution

The expected squared separation is

$$
\mathbb E[d_R^2]=0.5(4^2)=8.
$$

Substituting this mean into the nonlinear risk
function gives

$$
g(8)=\Phi(-\sqrt2)\approx0.078649604.
$$

This is substantially smaller than the actual
mask-averaged expected error.

### Conclusion

The complete expected risk is approximately
26.14 percent.

The error obtained by substituting the average
squared separation is approximately 7.86 percent.

This example demonstrates why average separation
must not be treated as sufficient for computing
average classification error under random
feature missingness.

---

## 39. Measurement Noise and Historical Distinguishability

Consider a fixed historical mean difference and
variable positive measurement standard deviations.

The squared separation is

$$
d^2=\sum_{j\in O}\frac{\Delta_j^2}{\sigma_j^2}.
$$

### Theorem 39.1 — Noise Sensitivity of Squared Separation

For an observed feature j,

$$
\frac{\partial d^2}{\partial\sigma_j}=-\frac{2\Delta_j^2}{\sigma_j^3}.
$$

### Proof

All other feature contributions are independent
of sigma-j.

Differentiating the j-th contribution gives

$$
\frac{\partial}{\partial\sigma_j}(\Delta_j^2\sigma_j^{-2})=-2\Delta_j^2\sigma_j^{-3}.
$$

This is the stated expression.

**Q.E.D.**

### Corollary 39.1 — Noise Reduction

Reducing the standard deviation of a feature
with unequal historical means strictly increases
the corresponding pairwise squared separation.

If the historical means are equal on that feature,
changing its measurement precision does not alter
the pairwise separation.

### Theorem 39.2 — Common Noise Scaling

Suppose every observed measurement standard
deviation is multiplied by a positive constant c.

Then the new separation is

$$
d'=\frac dc.
$$

### Proof

The new squared separation is

$$
(d')^2=\sum_{j\in O}\frac{\Delta_j^2}{c^2\sigma_j^2}.
$$

Extracting the common factor,

$$
(d')^2=\frac1{c^2}d^2.
$$

Taking nonnegative square roots establishes
the result.

**Q.E.D.**

### Corollary 39.2 — Equal-Prior Error After Noise Scaling

$$
R^\ast(c)=\Phi\left(-\frac{d}{2c}\right).
$$

Doubling every measurement standard deviation
halves the Mahalanobis separation.

Halving every measurement standard deviation
doubles the Mahalanobis separation.

---

## 40. Invariance Under Consistent Feature Unit Transformations

Consider a coordinatewise affine transformation:

$$
X_j'=a_jX_j+b_j,
$$

where every scaling coefficient satisfies

$$
a_j\neq0.
$$

Transform the historical means consistently:

$$
m_{hj}'=a_jm_{hj}+b_j.
$$

Transform the standard deviations by

$$
\sigma_j'=|a_j|\sigma_j.
$$

### Theorem 40.1 — Unit Invariance of Mahalanobis Separation

The transformed separation satisfies

$$
d_{ab,O}'=d_{ab,O}.
$$

### Proof

The transformed mean difference is

$$
m_{aj}'-m_{bj}'=a_j(m_{aj}-m_{bj}).
$$

The additive coordinate offset cancels.

The transformed standardised squared difference
is

$$
\frac{(m_{aj}'-m_{bj}')^2}{(\sigma_j')^2}=\frac{a_j^2(m_{aj}-m_{bj})^2}{a_j^2\sigma_j^2}.
$$

The nonzero scale factors cancel.

Therefore,

$$
\frac{(m_{aj}'-m_{bj}')^2}{(\sigma_j')^2}=\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

Summing over observed coordinates proves equality
of squared separation.

Taking square roots establishes the result.

**Q.E.D.**

### Corollary 40.1 — Invariance of Derived Quantities

Consistent invertible feature unit transformations
preserve:

- Theoretical binary classification error.
- Gaussian likelihood overlap.
- Gaussian total variation.
- KL divergence.
- Bhattacharyya coefficient and distance.
- Hellinger distance.
- Chernoff information.
- ROC curves and AUC.

Every listed quantity is a function of the
unchanged Mahalanobis separation and, where
applicable, unchanged prior probabilities.

### Remark 40.1 — Finite-Precision Limitation

Mathematical invariance does not guarantee
bitwise-identical numerical results following
feature rescaling.

Floating-point representation and rounding
remain relevant.

---

## 41. Exponential Historical Dynamics and Temporal Distinguishability

Consider one historical event with known strength
s, known positive decay parameter lambda and fixed
event signature vector a.

Suppose two candidate histories differ only in
the elapsed time of that event.

Their expected observations are

$$
m_a=b+se^{-\lambda t_a}a
$$

and

$$
m_b=b+se^{-\lambda t_b}a.
$$

Define the noise-weighted signature magnitude:

$$
G_O=\sqrt{\sum_{j\in O}\frac{a_j^2}{\sigma_j^2}}.
$$

### Theorem 41.1 — Exact Temporal Separation

$$
d_{ab,O}=s|e^{-\lambda t_a}-e^{-\lambda t_b}|G_O.
$$

**Equation (26).**

### Proof

The featurewise historical mean difference is

$$
m_{aj}-m_{bj}=sa_j(e^{-\lambda t_a}-e^{-\lambda t_b}).
$$

Substituting into the squared Mahalanobis
separation gives

$$
d_{ab,O}^2=\sum_{j\in O}\frac{s^2a_j^2(e^{-\lambda t_a}-e^{-\lambda t_b})^2}{\sigma_j^2}.
$$

The historical strength and attenuation difference
are independent of the feature index.

Consequently,

$$
d_{ab,O}^2=s^2(e^{-\lambda t_a}-e^{-\lambda t_b})^2G_O^2.
$$

Taking the nonnegative square root establishes
the result.

**Q.E.D.**

### Corollary 41.1 — Fixed Temporal Difference

Let

$$
t_a=t,\qquad t_b=t+\delta,\qquad\delta>0.
$$

Then

$$
d(t,\delta)=se^{-\lambda t}(1-e^{-\lambda\delta})G_O.
$$

### Proof

Factor the exponential attenuation difference:

$$
e^{-\lambda t}-e^{-\lambda(t+\delta)}=e^{-\lambda t}(1-e^{-\lambda\delta}).
$$

Since lambda and delta are positive, the final
factor is positive.

Substitution proves the result.

**Q.E.D.**

### Corollary 41.2 — Historical Age Reduces Temporal Separation

For fixed positive temporal difference,

$$
\frac{\partial d(t,\delta)}{\partial t}=-\lambda d(t,\delta).
$$

If the strength and observed signature magnitude
are positive, this derivative is strictly negative.

Therefore, two histories separated by the same
elapsed-time difference become increasingly
difficult to distinguish as both events become
older under the exponential attenuation model.

### Corollary 41.3 — Equal-Prior Temporal Classification Error

$$
R^\ast(t,\delta)=\Phi\left[-\frac{sG_O}{2}e^{-\lambda t}(1-e^{-\lambda\delta})\right].
$$

This expression connects exponential imprint
decay directly to theoretical temporal
classification performance.

### Remark 41.1 — Model Restrictions

The result assumes known strength, known decay,
fixed signatures and otherwise identical
historical configurations.

It is not a universal temporal error formula for
arbitrary multi-event historical models.

---

## 42. Local Temporal Resolution

Consider the same isolated event model.

For a small positive elapsed-time difference
delta,

$$
e^{-\lambda\delta}=1-\lambda\delta+O(\delta^2).
$$

Consequently,

$$
1-e^{-\lambda\delta}=\lambda\delta+O(\delta^2).
$$

### Theorem 42.1 — First-Order Temporal Separation

As delta tends to zero from above,

$$
d(t,\delta)=\lambda se^{-\lambda t}G_O\delta+O(\delta^2).
$$

### Proof

The exact temporal separation is

$$
d(t,\delta)=se^{-\lambda t}(1-e^{-\lambda\delta})G_O.
$$

Substituting the exponential Taylor expansion
gives

$$
d(t,\delta)=se^{-\lambda t}G_O[\lambda\delta+O(\delta^2)].
$$

Expanding the fixed multiplicative factors
establishes the stated approximation.

**Q.E.D.**

### Corollary 42.1 — Local Temporal Sensitivity

$$
\lim_{\delta\to0^+}\frac{d(t,\delta)}{\delta}=\lambda se^{-\lambda t}G_O.
$$

### Mathematical Interpretation

The first-order discriminatory sensitivity to
small changes in historical age decreases
exponentially with age.

A historical parameter may remain structurally
identifiable while becoming progressively
harder to estimate in practice.

### Remark 42.1 — Approximation Validity

The first-order expansion is useful when the
dimensionless quantity lambda times delta is small.

For larger temporal differences, the exact
separation formula should be used.

---

## 43. Model-Relative Temporal Discrimination Horizon

**Status: Derived isolated-event theoretical result.**

Assume equal binary priors, known positive strength,
known positive decay and a fixed positive time
difference delta.

Suppose the target maximum classification error
is epsilon, with

$$
0<\varepsilon<\frac12.
$$

Define the required separation by

$$
d_{\mathrm{req}}=2\Phi^{-1}(1-\varepsilon).
$$

Define

$$
A=sG_O(1-e^{-\lambda\delta}).
$$

Then the exact temporal separation is

$$
d(t,\delta)=Ae^{-\lambda t}.
$$

### Theorem 43.1 — Maximum Model-Relative Age for a Fixed Temporal Discrimination Target

If

$$
A\geq d_{\mathrm{req}}>0,
$$

the target error can be attained precisely for
nonnegative ages satisfying

$$
t\leq\frac1\lambda\log\frac{A}{d_{\mathrm{req}}}.
$$

**Equation (27).**

### Proof

By Theorem 14.1, the target classification error
is attainable precisely when

$$
d(t,\delta)\geq d_{\mathrm{req}}.
$$

Substituting the exponential separation,

$$
Ae^{-\lambda t}\geq d_{\mathrm{req}}.
$$

Since A is positive,

$$
e^{-\lambda t}\geq\frac{d_{\mathrm{req}}}{A}.
$$

Taking logarithms,

$$
-\lambda t\geq\log\frac{d_{\mathrm{req}}}{A}.
$$

Dividing by negative lambda reverses the inequality:

$$
t\leq\frac1\lambda\log\frac{A}{d_{\mathrm{req}}}.
$$

The assumption that A is at least the required
separation guarantees a nonnegative upper bound.

**Q.E.D.**

### Corollary 43.1 — Unattainable Initial Separation

If

$$
A<d_{\mathrm{req}},
$$

then the discrimination target cannot be achieved
at any nonnegative age under the specified
single-observation model.

### Corollary 43.2 — Repeated-Observation Extension

With n conditionally independent observations of
the same historical configuration,

$$
d_n(t,\delta)=\sqrt n\,Ae^{-\lambda t}.
$$

When

$$
\sqrt n\,A\geq d_{\mathrm{req}},
$$

the corresponding model-relative age bound is

$$
t\leq\frac1\lambda\log\frac{\sqrt n\,A}{d_{\mathrm{req}}}.
$$

### Remark 43.1 — Scope of the Discrimination Horizon

This quantity is not an absolute physical limit
on how far into the past RBIA can reconstruct.

It applies only to the specified isolated-event,
known-parameter, fixed-time-difference, Gaussian
binary discrimination problem.

Different measurement systems, prior assumptions,
event signatures or observation mechanisms can
change the result.

The current RBIA library does not implement this
quantity as a public diagnostic.

---

## 44. Feature Selection and Experimental Design

Suppose a measurement system can select only a
specified number of independent feature coordinates.

For a fixed historical pair, define

$$
c_j=\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

Suppose exactly B features may be selected, with

$$
1\leq B\leq D.
$$

Assume every feature has equal acquisition cost,
and its mean difference and measurement noise
remain unchanged by the selection.

### Theorem 44.1 — Optimal Pairwise Feature Selection

The selected feature set maximising Mahalanobis
separation consists of B features with the largest
values of c-j.

### Proof

Let O be any feature subset containing exactly
B elements.

Suppose there exist indices j in O and k outside O
such that

$$
c_k>c_j.
$$

Construct a new subset by replacing j with k:

$$
O'=(O\setminus\{j\})\cup\{k\}.
$$

The new squared separation is

$$
d_{O'}^2=d_O^2-c_j+c_k.
$$

Since c-k exceeds c-j,

$$
d_{O'}^2>d_O^2.
$$

Therefore, a subset containing a smaller contribution
while excluding a strictly larger contribution
cannot be optimal.

A subset containing B largest contributions
admits no such improvement and maximises their sum.

**Q.E.D.**

### Corollary 44.1 — Optimal Binary Error Under Equal Feature Costs

Because the optimal binary error is decreasing
in separation, selecting B largest discriminatory
contributions also minimises the theoretical
binary classification error.

This holds for fixed positive binary priors.

### Remark 44.1 — Multiclass Feature Selection

A feature that is optimal for distinguishing one
historical pair may not be optimal for another.

One possible multiclass design objective is

$$
\max_{O:|O|=B}\min_{a<b}d_{ab,O}^2.
$$

This seeks a feature subset maximising the
smallest pairwise separation.

It is a proposed theoretical design objective,
not an implemented RBIA optimisation function.

### Remark 44.2 — Unequal Acquisition Costs

When feature measurements have unequal costs,
the largest-contribution rule is not generally
optimal.

The corresponding selection problem must account
for both discriminatory contribution and the
available measurement budget.

---

## 45. Complete Worked Binary Gaussian Example

Consider two candidate histories with means

$$
m_a=(0,0)^\top
$$

and

$$
m_b=(3,4)^\top.
$$

Let the shared measurement standard deviations be

$$
\sigma=(1,2)^\top.
$$

Assume both features are observed and the historical
priors are equal.

### 45.1 — First Feature Contribution

$$
c_1=\frac{(0-3)^2}{1^2}=9.
$$

### 45.2 — Second Feature Contribution

$$
c_2=\frac{(0-4)^2}{2^2}=4.
$$

### 45.3 — Total Squared Separation

$$
d^2=9+4=13.
$$

Therefore,

$$
d=\sqrt{13}.
$$

### 45.4 — Minimum Classification Error

$$
R^\ast=\Phi\left(-\frac{\sqrt{13}}2\right).
$$

### 45.5 — Optimal Classification Accuracy

$$
\mathrm{Acc}^\ast=\Phi\left(\frac{\sqrt{13}}2\right).
$$

### 45.6 — Likelihood Overlap

$$
\mathrm{OVL}=2\Phi\left(-\frac{\sqrt{13}}2\right).
$$

### 45.7 — Kullback-Leibler Divergence

$$
D_{\mathrm{KL}}=\frac{13}{2}=6.5.
$$

### 45.8 — Bhattacharyya Distance

$$
D_B=\frac{13}{8}=1.625.
$$

### 45.9 — Bhattacharyya Coefficient

$$
\mathrm{BC}=e^{-13/8}.
$$

### 45.10 — Hellinger Distance

$$
D_H=\sqrt{1-e^{-13/8}}.
$$

### 45.11 — Chernoff Information

$$
C=\frac{13}{8}=1.625.
$$

### 45.12 — AUC

$$
\mathrm{AUC}=\Phi\left(\sqrt{\frac{13}{2}}\right).
$$

### 45.13 — Removing the First Feature

If only feature two is available,

$$
d^2=4,\qquad d=2.
$$

The optimal equal-prior error becomes

$$
R^\ast=\Phi(-1)\approx0.158655254.
$$

### 45.14 — Removing the Second Feature

If only feature one is available,

$$
d^2=9,\qquad d=3.
$$

The optimal equal-prior error becomes

$$
R^\ast=\Phi(-1.5)\approx0.066807201.
$$

### Mathematical Interpretation

The first feature contributes more discriminatory
information than the second feature despite having
a smaller absolute mean difference.

This occurs because the first feature is measured
with greater precision.

Historical distinguishability is governed by
noise-standardised differences, not raw differences
alone.

---

## 46. Complete Numerical Separation Reference Table

The following values assume equal binary priors
and correctly specified Gaussian observations
with shared covariance.

| Separation d | Minimum error | Maximum accuracy | Likelihood overlap | KL divergence | Bhattacharyya distance |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.500000 | 0.500000 | 1.000000 | 0.000 | 0.00000 |
| 0.5 | 0.401294 | 0.598706 | 0.802587 | 0.125 | 0.03125 |
| 1.0 | 0.308538 | 0.691462 | 0.617075 | 0.500 | 0.12500 |
| 2.0 | 0.158655 | 0.841345 | 0.317311 | 2.000 | 0.50000 |
| 3.0 | 0.066807 | 0.933193 | 0.133614 | 4.500 | 1.12500 |
| 4.0 | 0.022750 | 0.977250 | 0.045500 | 8.000 | 2.00000 |
| 5.0 | 0.006210 | 0.993790 | 0.012419 | 12.500 | 3.12500 |
| 6.0 | 0.001350 | 0.998650 | 0.002700 | 18.000 | 4.50000 |

Values are rounded evaluations of the exact
mathematical expressions.

The error column is a minimum achievable expected
error under the model.

It is not a prediction that every empirical
dataset must attain the corresponding accuracy.

---

## 47. Worked Unequal-Prior Comparison

Suppose

$$
\alpha=0.8,\qquad\beta=0.2.
$$

The prior log-odds are

$$
r=\log4.
$$

The optimal binary classification error is

$$
R^\ast(d)=0.8\Phi\left(-\frac d2-\frac{\log4}{d}\right)+0.2\Phi\left(-\frac d2+\frac{\log4}{d}\right)
$$

for d greater than zero.

### Numerical Comparison

| Mahalanobis separation | Equal-prior minimum error | Unequal-prior minimum error |
|---:|---:|---:|
| 0 | 0.500000 | 0.200000 |
| 1 | 0.308538 | 0.186156 |
| 2 | 0.158655 | 0.112067 |
| 4 | 0.022750 | 0.017403 |

The unequal-prior model has a smaller prior-only
classification error before observing any
measurement.

Consequently, its improved expected accuracy
must not automatically be interpreted as
stronger historical measurement discrimination.

The Mahalanobis separation, likelihood overlap,
KL divergence and Bhattacharyya distance remain
unchanged when only the prior is altered.

---

## 48. Relationship to Information and Historical Reconstruction

The mathematical quantities developed in this
document describe different aspects of the same
pairwise historical comparison.

### Mahalanobis Separation

Measures the distance between historical mean
vectors relative to measurement noise.

$$
d^2=\Delta^\top\Sigma_O^{-1}\Delta.
$$

### Kullback-Leibler Divergence

Measures expected logarithmic likelihood evidence
under one historical law against another.

$$
D_{\mathrm{KL}}=\frac12d^2.
$$

### Bhattacharyya Distance

Measures the negative logarithm of the geometric
density overlap coefficient.

$$
D_B=\frac18d^2.
$$

### Total Variation

Measures the maximum difference in event probabilities
between the two observation laws.

$$
D_{\mathrm{TV}}=2\Phi(d/2)-1.
$$

### Equal-Prior Bayes Error

Measures the minimum achievable expected binary
classification loss under equal historical priors.

$$
R^\ast=\Phi(-d/2).
$$

### ROC Area

Measures the ability to rank independently drawn
observations from the two histories.

$$
\mathrm{AUC}=\Phi(d/\sqrt2).
$$

### Fundamental Distinction

These quantities have different definitions and
interpretations.

Under the shared-covariance Gaussian model, they
are related through the common Mahalanobis
separation.

Outside that model, these exact functional
relationships need not remain valid.

---

## 49. Relationship to RBIA v0.1.3

The current RBIA implementation provides:

- Historical expected mean vectors.
- Shared positive measurement standard deviations.
- Finite historical prior probabilities.
- Gaussian posterior inference.
- Missing-feature marginalisation.
- Exact represented-mean equivalence diagnostics.
- Prior sensitivity diagnostics.

The mathematical quantities in this document may
be derived from the supplied model means and
measurement standard deviations.

### Implementation Status

| Mathematical operation | Status in RBIA v0.1.3 |
|---|---|
| Gaussian posterior inference | Implemented |
| Shared diagonal Gaussian measurement noise | Implemented |
| Missing-feature marginalisation | Implemented |
| Exact represented-mean equivalence | Implemented |
| Pairwise Mahalanobis diagnostic | Derived; not a public diagnostic |
| Exact theoretical binary error | Derived; not implemented |
| Gaussian likelihood overlap | Derived; not implemented |
| Observation-law total variation | Derived; not implemented |
| Gaussian KL divergence | Derived; not implemented |
| Bhattacharyya distance | Derived; not implemented |
| Hellinger distance | Derived; not implemented |
| Chernoff information | Derived; not implemented |
| Theoretical ROC and AUC calculation | Derived; not implemented |
| Repeated-observation sample-size analysis | Derived extension |
| Temporal discrimination horizon | Derived isolated-event result |
| Multiclass theoretical error bounds | Derived; not implemented |
| Optimal feature-selection procedure | Derived extension |

The public `prior_sensitivity` diagnostic measures
total variation between posterior probability
vectors obtained using different prior assumptions.

It does not calculate the continuous total
variation distance between Gaussian observation
laws derived in Section 19.

### Relevant Documentation

- [Historical inference implementation](../../src/rbia/inference.py)
- [Historical diagnostics implementation](../../src/rbia/diagnostics.py)
- [Public API](../api.md)
- [Verification report](../verification.md)
- [External empirical audit](../empirical.md)

---

## 50. Numerical Considerations

The mathematical formulas in this document are
defined in exact real arithmetic.

Numerical evaluation introduces additional issues.

### 50.1 — Squared Separation Overflow

Direct evaluation of

$$
d^2=\sum_{j\in O}\left(\frac{\Delta_j}{\sigma_j}\right)^2
$$

may overflow in ordinary floating-point arithmetic
for extreme finite inputs.

A mathematical formula does not by itself establish
a numerically safe implementation.

### 50.2 — Gaussian Tail Underflow

For large separation, the exact Gaussian tail
probability remains strictly positive.

However, its numerical representation may round
to zero.

A represented error probability of zero must not
be interpreted as proof of mathematically perfect
classification.

### 50.3 — Cancellation in Upper-Tail Evaluation

Computing a very small tail probability through

$$
1-\Phi(x)
$$

can introduce cancellation when Phi of x is
numerically close to one.

Appropriate Gaussian survival functions or
logarithmic tail evaluation are preferable in
numerically sensitive applications.

### 50.4 — Exponential Coefficient Underflow

The Bhattacharyya coefficient

$$
e^{-d^2/8}
$$

may underflow for very large separation.

Its negative logarithm remains mathematically
equal to d squared divided by eight.

The distance should therefore not necessarily be
evaluated by first computing an exponentially
small coefficient and subsequently taking its
logarithm.

### 50.5 — Near-Equivalence

Very small represented historical mean differences
may produce squared separation values that are
numerically rounded to zero.

Such numerical behaviour must be distinguished
from exact equality of probability laws.

### 50.6 — Scope of Numerical Verification

RBIA's posterior inference contains specific
mechanisms for stable likelihood comparison.

The theoretical formulas in this document are
not automatically protected by those mechanisms
when evaluated externally.

See

[Logarithmic Transformations](14-log-space.md)

and

[Finite-Precision Numerical Analysis](15-numerical-analysis.md).

---

## 51. Mathematical Boundary Conditions

| Condition | Exact mathematical consequence |
|---|---|
| Identical observed historical means | Zero Mahalanobis separation |
| Zero separation | Observational equivalence |
| Zero separation with equal priors | Minimum binary error of one-half |
| Zero separation with unequal priors | Minimum error equals the smaller prior |
| Positive finite separation | Distinct but overlapping Gaussian laws |
| Infinite separation limit | Optimal binary error approaches zero |
| Equal binary priors | Error equals Phi of negative d divided by two |
| Unequal binary priors | Prior-adjusted Gaussian decision threshold |
| Increasing separation | Strictly decreasing optimal binary error |
| Increasing common measurement noise | Decreasing separation |
| Removing observed features | Separation cannot increase |
| Identical means on an added feature | No added pairwise separation |
| No available measurements | Zero measurement-only separation |
| Independent repeated observations | Squared separation grows additively |
| Exact equivalence under repeated observations | Structural ambiguity persists |
| Strongly unequal priors | High prior-only accuracy may occur |
| Small separation relative to noise | Weak practical distinguishability |
| Positive known exponential decay | Fixed age differences become less separable with increasing age |
| Informative missingness | Measurement-only error formulas may omit relevant evidence |
| Multiclass inference | Pairwise error formulas do not determine exact overall risk |
| Extreme numerical values | Represented error and divergence may differ from exact mathematical values |

These consequences hold under their respective
mathematical assumptions.

---

## 52. Summary of Principal Mathematical Results

### 52.1 — Mahalanobis Separation

$$
d_{ab,O}^2=(m_{a,O}-m_{b,O})^\top\Sigma_O^{-1}(m_{a,O}-m_{b,O}).
$$

### 52.2 — Diagonal Covariance Representation

$$
d_{ab,O}^2=\sum_{j\in O}\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

### 52.3 — Structural Equivalence

$$
H_a\sim_OH_b\iff d_{ab,O}=0.
$$

### 52.4 — Projected Gaussian Distributions

$$
Y\mid H_a\sim\mathcal N(d/2,1),\qquad Y\mid H_b\sim\mathcal N(-d/2,1).
$$

### 52.5 — Gaussian Log-Likelihood Ratio

$$
\ell_{ab}=dY.
$$

### 52.6 — Equal-Prior Minimum Classification Error

$$
R^\ast=\Phi(-d/2).
$$

### 52.7 — Unequal-Prior Minimum Classification Error

For d greater than zero and positive binary priors,

$$
R^\ast=\alpha\Phi\left(-\frac d2-\frac rd\right)+\beta\Phi\left(-\frac d2+\frac rd\right).
$$

### 52.8 — Equivalent-History Minimum Error

$$
R^\ast(0)=\min\{\alpha,\beta\}.
$$

### 52.9 — Exact Gaussian ROC Curve

$$
\mathrm{TPR}(f)=\Phi(\Phi^{-1}(f)+d).
$$

### 52.10 — ROC Area

$$
\mathrm{AUC}=\Phi(d/\sqrt2).
$$

### 52.11 — Likelihood Overlap

$$
\mathrm{OVL}(a,b)=2\Phi(-d/2).
$$

### 52.12 — Total Variation Distance

$$
D_{\mathrm{TV}}(L_a,L_b)=2\Phi(d/2)-1.
$$

### 52.13 — Kullback-Leibler Divergence

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=d^2/2.
$$

### 52.14 — Bhattacharyya Coefficient

$$
\mathrm{BC}(a,b)=e^{-d^2/8}.
$$

### 52.15 — Bhattacharyya Distance

$$
D_B(a,b)=d^2/8.
$$

### 52.16 — Hellinger Distance

$$
D_H(a,b)=\sqrt{1-e^{-d^2/8}}.
$$

### 52.17 — Chernoff Information

$$
C(a,b)=d^2/8.
$$

### 52.18 — Bhattacharyya Classification Error Bound

$$
R^\ast\leq\sqrt{\alpha\beta}\,e^{-d^2/8}.
$$

### 52.19 — Repeated Independent Observation Separation

$$
d_n=\sqrt n\,d.
$$

### 52.20 — Repeated-Observation Equal-Prior Error

$$
R_n^\ast=\Phi(-\sqrt n\,d/2).
$$

### 52.21 — Required Observation Count

For positive separation and an equal-prior error
target between zero and one-half,

$$
n_{\min}=\left\lceil\frac{4[\Phi^{-1}(1-\varepsilon)]^2}{d^2}\right\rceil.
$$

### 52.22 — Asymptotic Classification Error Exponent

$$
\lim_{n\to\infty}-\frac1n\log R_n^\ast=\frac18d^2.
$$

### 52.23 — Multiclass Bhattacharyya Error Bound

$$
R_K^\ast\leq\sum_{a<b}\sqrt{\pi_a\pi_b}\,e^{-d_{ab}^2/8}.
$$

### 52.24 — Expected Squared Separation Under MCAR

$$
\mathbb E[d_R^2]=(1-\rho)d_{\mathrm{full}}^2.
$$

### 52.25 — Expected Equal-Prior Error Under MCAR

$$
\mathbb E[R^\ast(O)]\geq\Phi\left(-\frac{\sqrt{1-\rho}\,d_{\mathrm{full}}}{2}\right).
$$

### 52.26 — Exponential Temporal Separation

$$
d(t,\delta)=se^{-\lambda t}(1-e^{-\lambda\delta})G_O.
$$

### 52.27 — Model-Relative Temporal Discrimination Horizon

Under the assumptions and feasibility conditions
of Theorem 43.1,

$$
t_{\max}=\frac1\lambda\log\frac{sG_O(1-e^{-\lambda\delta})}{2\Phi^{-1}(1-\varepsilon)}.
$$

Each expression remains conditional on its
respective mathematical assumptions.

---

## 53. Mathematical and Scientific Limitations

The practical distinguishability analysis does
not independently establish:

- That the true historical hypothesis is included
  in the supplied candidate model.
- That the specified historical means are correct.
- That the assumed Gaussian measurement distributions
  describe an external physical system.
- That the supplied measurement noise parameters
  are accurate.
- That observation errors are conditionally independent.
- That the historical prior probabilities are calibrated.
- That the missingness mechanism is ignorable.
- That pairwise classification error determines exact
  multiclass classification accuracy.
- That structurally identifiable histories can always
  be recovered reliably from finite observations.
- That all event strengths and ages are individually
  identifiable.
- That repeated measurements necessarily supply
  independent historical information.
- That a theoretical error threshold is attained by
  every realised empirical dataset.
- That a small theoretical classification error
  establishes correct historical causation.
- That a high posterior probability guarantees the
  adequacy of the supplied candidate model.
- That the proposed temporal discrimination horizon
  is a universal physical boundary.
- That the mathematical formulas can always be
  evaluated safely using ordinary floating-point
  arithmetic.
- That RBIA outperforms alternative statistical
  inference methods.

The theoretical minimum classification error is
an optimality statement relative to the specified
probability distributions and decision objective.

It is not independent empirical validation of
those distributions.

---

## 54. Conclusion

Practical historical distinguishability under
the RBIA Gaussian observation model is governed
by the relationship between historical mean
differences and measurement uncertainty.

The fundamental quantity is the Mahalanobis
separation:

$$
d_{ab,O}=\sqrt{(m_{a,O}-m_{b,O})^\top\Sigma_O^{-1}(m_{a,O}-m_{b,O})}.
$$

When this separation equals zero, the histories
are observationally equivalent.

When it is strictly positive, the histories induce
distinct Gaussian probability distributions.

However, those distributions continue to overlap.

Under equal historical priors, the minimum achievable
binary classification error is

$$
R^\ast=\Phi(-d/2).
$$

The likelihood overlap is

$$
\mathrm{OVL}=2\Phi(-d/2).
$$

The expected logarithmic evidence is quantified
by

$$
D_{\mathrm{KL}}=\frac12d^2.
$$

The Bhattacharyya and Chernoff quantities are

$$
D_B=C=\frac18d^2.
$$

For n independent repeated observations concerning
one shared historical hypothesis, the effective
separation becomes

$$
d_n=\sqrt n\,d.
$$

These relationships establish a precise mathematical
connection between:

- Historical mean separation.
- Measurement precision.
- Structural identifiability.
- Practical discrimination.
- Distributional overlap.
- Expected historical evidence.
- Theoretical classification error.
- Observation-count requirements.
- Information loss from missing measurements.
- Temporal resolution under exponential decay.

A historical model may therefore be structurally
identifiable but practically incapable of reliable
reconstruction at a particular measurement precision
or observation count.

The distinction between these two properties is
fundamental to scientifically responsible
interpretation of RBIA inference results.

The established Gaussian discrimination, statistical
decision theory and information divergence results
are applied here to the RBIA historical inverse
framework.

No claim is made that these established mathematical
results are original discoveries of RBIA.

---

## Mathematical References

The established mathematical disciplines underlying
this document include:

- Multivariate Gaussian probability theory.
- Mahalanobis geometry.
- Statistical decision theory.
- Binary and multiclass classification.
- Likelihood-ratio testing.
- Neyman-Pearson hypothesis testing.
- Receiver operating characteristic analysis.
- Gaussian tail asymptotics.
- Kullback-Leibler divergence.
- Bhattacharyya distance.
- Hellinger distance.
- Chernoff information.
- Asymptotic hypothesis testing.
- Conditional independence.
- Convexity and Jensen's inequality.
- Statistical experimental design.
- Inverse problem theory.

Suggested mathematical references:

- P. C. Mahalanobis,
  On the Generalised Distance in Statistics, 1936.

- Jerzy Neyman and Egon S. Pearson,
  On the Problem of the Most Efficient Tests of Statistical Hypotheses, 1933.

- Solomon Kullback and Richard A. Leibler,
  On Information and Sufficiency, 1951.

- Anil Kumar Bhattacharyya,
  On a Measure of Divergence Between Two Statistical Populations Defined by Their Probability Distributions, 1943.

- Herman Chernoff,
  A Measure of Asymptotic Efficiency for Tests of a Hypothesis Based on the Sum of Observations, 1952.

- Thomas M. Cover and Joy A. Thomas,
  Elements of Information Theory.

- George Casella and Roger L. Berger,
  Statistical Inference.

- James O. Berger,
  Statistical Decision Theory and Bayesian Analysis.

- Richard O. Duda, Peter E. Hart and David G. Stork,
  Pattern Classification.

- Christopher M. Bishop,
  Pattern Recognition and Machine Learning.

- A. W. van der Vaart,
  Asymptotic Statistics.

- Tom Fawcett,
  An Introduction to ROC Analysis, 2006.

These established mathematical results provide
the foundations for evaluating practical historical
distinguishability within the specified RBIA
probability model.

---

## Navigation

- [Return to Mathematical Foundations — Section 10](../theory.md#10-practical-distinguishability-and-theoretical-error)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 09 — Observational Equivalence and Structural Identifiability](09-identifiability.md)
- [Next: 11 — Prior Perturbation and Sensitivity](11-prior-sensitivity.md)
