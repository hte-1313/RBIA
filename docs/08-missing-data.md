
# 08 — Mathematical Foundations of Missing-Data Marginalisation

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 8](../theory.md#8-missing-data-marginalisation)
- [Mathematical proof index](README.md)
- [Previous: Posterior odds and decision theory](07-decision-theory.md)
- [Next: Observational equivalence and structural identifiability](09-identifiability.md)

---

## 1. Purpose and Mathematical Scope

This document establishes the mathematical foundations
of inference from incomplete multivariate observations
within Reverse Bayesian Imprinting Analysis.

An unavailable measurement must not automatically be
interpreted as a zero measurement, an absent historical
event or evidence of a particular historical hypothesis.

The mathematical treatment of unavailable observations
requires integration over the unobserved coordinates
of the specified probability distribution.

The mathematical development includes:

- Observed and unavailable feature partitions.
- Binary observation masks.
- Coordinate projection operators.
- Marginal probability distributions.
- Gaussian marginalisation.
- Conditional independence and likelihood factorisation.
- Empty-product and empty-sum conventions.
- Complete absence of measured evidence.
- Partial historical observational equivalence.
- Common-feature likelihood cancellation.
- Missing completely at random mechanisms.
- Missing at random mechanisms.
- Missing not at random mechanisms.
- History-dependent missingness.
- Observed-pattern likelihood construction.
- Necessary and sufficient conditions for ignorability.
- Missingness-induced prior transformations.
- Selection bias.
- Conditional distributions of unavailable measurements.
- Posterior predictive imputation.
- Information loss under feature removal.
- Expected decision risk under incomplete observations.
- Bernoulli missingness simulation.
- Numerical representation and implementation constraints.

The current RBIA implementation marginalises unavailable
measurements under its shared diagonal Gaussian model.

It does not explicitly estimate or model the stochastic
mechanism responsible for unavailable measurements.

All theoretical results concern exact mathematical
arithmetic unless explicitly stated otherwise.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| H | Latent historical random variable |
| Hₕ | Candidate historical hypothesis h |
| X | Complete observable random vector |
| x | Realised complete observation vector |
| J | Complete feature index set |
| O | Observed-feature index set |
| U | Unavailable-feature index set |
| R | Random binary observation mask |
| r | Realised binary observation mask |
| Xₒ | Observed-coordinate random vector |
| Xᵤ | Unavailable-coordinate random vector |
| Pₒ | Observed-coordinate projection matrix |
| Pᵤ | Unavailable-coordinate projection matrix |
| mₕ | Historical expected observation vector |
| Σ | Shared observation covariance |
| Σₒ | Observed-coordinate covariance |
| Σᵤ | Unavailable-coordinate covariance |
| πₕ | Historical prior probability |
| pₕ | Historical posterior probability |
| Sπ | Positive prior support |
| Lₕ | Conditional measurement likelihood |
| Gₕ | Joint likelihood of measurements and mask |
| κₕ | Conditional missingness-pattern probability |
| ηₕ | Marginalised missingness factor |
| qₕ | Squared standardised residual distance |
| ℓₕ | Reduced Gaussian log-likelihood |
| ρ | Missingness probability |
| Φ | Standard Gaussian cumulative distribution function |

The observation mask is represented mathematically
as a binary random vector.

In the current software implementation, unavailable
feature values are represented by `np.nan`.

A numerical NaN is a representation of an unavailable
measurement, not an additional real-valued feature.

Natural logarithms are used throughout.

---

## 3. Fundamental Mathematical Assumptions

### Assumption 3.1 — Finite Historical Hypothesis Space

Let

```math
\mathcal H=\{H_1,\ldots,H_K\},
\qquad K\geq1.
```

Each modelled entity belongs to exactly one candidate
historical hypothesis.

### Assumption 3.2 — Complete Feature Space

Let

```math
X=(X_1,\ldots,X_D)^\top\in\mathbb R^D,
\qquad D\geq1.
```

The complete random vector represents all modelled
feature measurements before any unavailable coordinates
are removed.

### Assumption 3.3 — Historical Prior Distribution

The historical prior satisfies

```math
P(H=H_h)=\pi_h,
```

where

```math
\pi_h\geq0,
\qquad
\sum_{h=1}^{K}\pi_h=1.
```

Define the positive prior support by

```math
S_\pi=\{h:\pi_h>0\}.
```

### Assumption 3.4 — Shared Gaussian Observation Model

For every candidate historical hypothesis,

```math
X\mid H=H_h
\sim
\mathcal N_D(m_h,\Sigma),
```

where

```math
\Sigma=
\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2).
```

Every measurement standard deviation satisfies

```math
0<\sigma_j<\infty.
```

Historical means and measurement standard deviations
are assumed known and finite.

### Assumption 3.5 — Conditional Feature Independence

Conditional on the historical hypothesis, the complete
observation density factorises:

```math
f_h(x)
=
\prod_{j=1}^{D}f_{hj}(x_j).
```

The individual feature density is

```math
f_{hj}(x_j)
=
\frac{1}{\sigma_j\sqrt{2\pi}}
\exp\left[
-\frac{(x_j-m_{hj})^2}{2\sigma_j^2}
\right].
```

The Gaussian derivation and independence proof are
established in

[Gaussian Observation Model](05-gaussian-likelihood.md).

### Assumption 3.6 — Distinction Between Measurement and Availability

The probability distribution governing feature values
is distinguished from the mechanism determining whether
those values are available.

The Gaussian observation model alone does not specify
the probability of a missingness pattern.

That mechanism must be introduced separately whenever
the pattern itself is informative for historical inference.

---

## 4. Partition of the Feature Index Space

### Definition 4.1 — Complete Feature Index Set

Define

```math
J=\{1,\ldots,D\}.
```

### Definition 4.2 — Observed-Feature Set

Let

```math
O\subseteq J
```

denote the indices of available measurements.

### Definition 4.3 — Unavailable-Feature Set

Define

```math
U=J\setminus O.
```

### Proposition 4.1 — Feature Partition

The sets O and U satisfy

```math
O\cup U=J
```

and

```math
O\cap U=\varnothing.
```

Consequently,

```math
|O|+|U|=D.
```

### Proof

Every feature index either belongs to O or does not
belong to O.

By the definition of the complement, every index
not belonging to O belongs to U.

Thus their union contains every feature index.

No index can simultaneously belong to O and its
complement.

The two sets are therefore disjoint.

Since J is finite, their cardinalities sum to D.

**Q.E.D.**

### Boundary Cases

Complete observation corresponds to

```math
O=J,
\qquad
U=\varnothing.
```

Complete unavailability corresponds to

```math
O=\varnothing,
\qquad
U=J.
```

Partial observation corresponds to

```math
0<|O|<D.
```

---

## 5. Binary Observation Masks

### Definition 5.1 — Observation Mask

Define a binary random vector

```math
R=(R_1,\ldots,R_D)^\top
\in\{0,1\}^D.
```

The convention is

```math
R_j=
\begin{cases}
1,&\text{feature }j\text{ is observed},\\
0,&\text{feature }j\text{ is unavailable}.
\end{cases}
```

For a realised mask r, define

```math
O(r)=\{j:r_j=1\}
```

and

```math
U(r)=\{j:r_j=0\}.
```

### Proposition 5.1 — Number of Possible Masks

A D-dimensional feature space possesses

```math
2^D
```

possible binary observation masks.

### Proof

Each of the D feature coordinates admits exactly
two availability states.

The complete mask is determined by choosing one
of these two states for every coordinate.

By the multiplication principle,

```math
|\{0,1\}^D|
=
\prod_{j=1}^{D}2
=
2^D.
```

**Q.E.D.**

### Corollary 5.1 — Masks with a Fixed Number of Observations

The number of masks containing exactly d observed
coordinates is

```math
\binom{D}{d}.
```

This follows because specifying such a mask is
equivalent to selecting d distinct observed indices
from the D available feature indices.

### Corollary 5.2 — Binomial Identity

Partitioning all masks according to their observed
coordinate counts gives

```math
\sum_{d=0}^{D}\binom{D}{d}=2^D.
```

### Remark 5.1 — Random Versus Fixed Masks

A fixed mask is an externally specified coordinate
selection.

A random mask is a stochastic variable that may
depend on measurement values, historical hypotheses
or other variables.

This distinction is essential.

Marginalisation over a fixed coordinate subset is
a probability operation.

Ignoring a random missingness mechanism is an
additional statistical assumption.

---

## 6. Observed and Unavailable Coordinate Projections

For a nonempty observed set, let

```math
d=|O|.
```

Define the coordinate projection matrix

```math
P_O\in\mathbb R^{d\times D}.
```

Its rows are the standard coordinate vectors
corresponding to the selected feature indices,
taken in a fixed order.

Similarly, define the unavailable-coordinate
projection matrix

```math
P_U\in\mathbb R^{|U|\times D}.
```

The corresponding random vectors are

```math
X_O=P_OX
```

and

```math
X_U=P_UX.
```

### Proposition 6.1 — Projection Orthogonality

The coordinate selection matrices satisfy

```math
P_OP_O^\top=I_{|O|}
```

and

```math
P_UP_U^\top=I_{|U|}.
```

They additionally satisfy

```math
P_OP_U^\top=0.
```

### Proof

Every row of a coordinate projection matrix is
a distinct standard basis vector.

Standard basis vectors have unit norm and are
mutually orthogonal.

Consequently, the row Gram matrices are identity
matrices.

Because O and U are disjoint, no row selected by
P-O is also selected by P-U.

Their cross Gram matrix is therefore zero.

**Q.E.D.**

### Proposition 6.2 — Complete Coordinate Decomposition

```math
P_O^\top P_O+P_U^\top P_U=I_D.
```

### Proof

The matrix

```math
P_O^\top P_O
```

is diagonal, with entry one at observed feature
coordinates and zero elsewhere.

Likewise,

```math
P_U^\top P_U
```

has entry one at unavailable coordinates and
zero elsewhere.

Since the two feature sets partition J, every
coordinate contributes exactly one diagonal unit
to their sum.

Therefore,

```math
P_O^\top P_O+P_U^\top P_U=I_D.
```

**Q.E.D.**

### Corollary 6.1 — Reconstruction from Both Coordinate Blocks

If both coordinate blocks are available, then

```math
X=P_O^\top X_O+P_U^\top X_U.
```

This follows by substituting the projected vectors
into Proposition 6.2.

When the unavailable block is not measured, this
identity does not provide its unknown values.

---

## 7. Marginal Probability Distributions

Consider a complete conditional density

```math
f_h(x_O,x_U)
=
f_{X_O,X_U\mid H_h}(x_O,x_U).
```

The unavailable coordinates are not part of the
realised available measurement.

### Definition 7.1 — Observed-Coordinate Marginal Density

The marginal conditional density is

```math
L_h(x_O)
=
\int_{\mathbb R^{|U|}}
f_h(x_O,x_U)\,dx_U.
```

**Equation (1).**

This operation integrates the density over every
possible value of the unavailable coordinates.

### Theorem 7.1 — Validity of Marginalisation

The function L-h is a valid conditional density
on the observed feature space.

### Proof

The complete conditional density is nonnegative.

Consequently,

```math
L_h(x_O)
=
\int f_h(x_O,x_U)\,dx_U
\geq0.
```

Integrating over the observed coordinates gives

```math
\int_{\mathbb R^{|O|}}L_h(x_O)\,dx_O
=
\int_{\mathbb R^{|O|}}
\int_{\mathbb R^{|U|}}
f_h(x_O,x_U)\,dx_U\,dx_O.
```

By Tonelli's theorem, the iterated integral is
the integral of the complete nonnegative density.

Thus,

```math
\int_{\mathbb R^{|O|}}L_h(x_O)\,dx_O
=
\int_{\mathbb R^D}f_h(x)\,dx.
```

The complete conditional density is normalised:

```math
\int_{\mathbb R^D}f_h(x)\,dx=1.
```

Therefore,

```math
\int_{\mathbb R^{|O|}}L_h(x_O)\,dx_O=1.
```

The marginal density is nonnegative and integrates
to one.

It is therefore a valid probability density.

**Q.E.D.**

### Remark 7.1 — Zero-Dimensional Integrals

When a coordinate block is empty, its space is
interpreted as the one-point space of dimension zero.

Integration over that block is interpreted using
unit mass on the unique point.

This convention makes complete observation and
complete unavailability consistent with the
general marginalisation formula.

---

## 8. Marginalisation Under Conditional Independence

### Theorem 8.1 — Independent Feature Marginalisation

Under the conditional independence assumption,

```math
L_h(x_O)
=
\prod_{j\in O}f_{hj}(x_j).
```

**Equation (2).**

### Proof

The complete conditional density factorises:

```math
f_h(x_O,x_U)
=
\left[
\prod_{j\in O}f_{hj}(x_j)
\right]
\left[
\prod_{j\in U}f_{hj}(x_j)
\right].
```

Substituting into the marginal density definition,

```math
L_h(x_O)
=
\int_{\mathbb R^{|U|}}
\left[
\prod_{j\in O}f_{hj}(x_j)
\right]
\left[
\prod_{j\in U}f_{hj}(x_j)
\right]
dx_U.
```

The observed-coordinate factors do not depend
on any integration variable.

They can therefore be extracted from the integral:

```math
L_h(x_O)
=
\left[
\prod_{j\in O}f_{hj}(x_j)
\right]
\int_{\mathbb R^{|U|}}
\prod_{j\in U}f_{hj}(x_j)\,dx_U.
```

By Tonelli's theorem,

```math
\int_{\mathbb R^{|U|}}
\prod_{j\in U}f_{hj}(x_j)\,dx_U
=
\prod_{j\in U}
\int_{\mathbb R}f_{hj}(x_j)\,dx_j.
```

Every individual conditional density integrates
to one:

```math
\int_{\mathbb R}f_{hj}(x_j)\,dx_j=1.
```

Consequently,

```math
\prod_{j\in U}
\int_{\mathbb R}f_{hj}(x_j)\,dx_j
=
\prod_{j\in U}1
=
1.
```

Substituting this result gives

```math
L_h(x_O)
=
\left[
\prod_{j\in O}f_{hj}(x_j)
\right](1).
```

Therefore,

```math
L_h(x_O)=\prod_{j\in O}f_{hj}(x_j).
```

**Q.E.D.**

### Mathematical Interpretation

The unavailable coordinates contribute an integrated
probability factor of one.

They do not contribute an artificial residual,
a numerical zero or a guessed measurement.

The operation is marginalisation, not imputation.

---

## 9. Observed-Coordinate Gaussian Distribution

Define the projected historical mean by

```math
m_{h,O}=P_Om_h.
```

Define the projected covariance matrix by

```math
\Sigma_O=P_O\Sigma P_O^\top.
```

### Theorem 9.1 — Gaussian Projection Law

For a fixed nonempty observed-feature set,

```math
X_O\mid H=H_h
\sim
\mathcal N_{|O|}(m_{h,O},\Sigma_O).
```

### Proof

The complete conditional Gaussian vector can
be represented as

```math
X=m_h+\Sigma^{1/2}Z,
```

where

```math
Z\sim\mathcal N_D(0,I_D).
```

Applying the projection operator,

```math
X_O=P_Om_h+P_O\Sigma^{1/2}Z.
```

An affine transformation of a jointly Gaussian
vector remains jointly Gaussian.

The transformed mean is

```math
\mathbb E[X_O\mid H_h]
=
P_Om_h.
```

The transformed covariance is

```math
\mathrm{Cov}(X_O\mid H_h)
=
P_O\Sigma^{1/2}I_D
(\Sigma^{1/2})^\top P_O^\top.
```

Since the covariance square root is symmetric,

```math
\Sigma^{1/2}(\Sigma^{1/2})^\top=\Sigma.
```

Consequently,

```math
\mathrm{Cov}(X_O\mid H_h)
=
P_O\Sigma P_O^\top.
```

Substituting the definitions of the projected
mean and covariance gives the stated Gaussian law.

**Q.E.D.**

### Corollary 9.1 — Diagonal Observed Covariance

If the observed coordinates are ordered as

```math
O=(j_1,\ldots,j_d),
```

then

```math
\Sigma_O
=
\mathrm{diag}
(\sigma_{j_1}^2,\ldots,\sigma_{j_d}^2).
```

### Corollary 9.2 — Positive Definiteness

For any nonzero observed-coordinate vector v,

```math
v^\top\Sigma_Ov
=
\sum_{k=1}^{d}\sigma_{j_k}^2v_k^2>0.
```

Therefore,

```math
\Sigma_O\succ0.
```

The observed-coordinate Gaussian distribution
remains nondegenerate whenever at least one
feature is observed.

### Remark 9.1 — Fixed Projection Versus Random Selection

The Gaussian projection law concerns a specified
coordinate subset.

It does not automatically establish that

```math
X_O\mid H=H_h,R=r
```

has the same Gaussian distribution.

Conditioning on a data-dependent missingness
pattern may introduce a selection effect.

That distinction is developed in Sections 16–23.

---

## 10. Explicit Gaussian Observed-Data Likelihood

### Theorem 10.1 — Marginal Gaussian Likelihood Formula

Under the RBIA observation model,

```math
L_h(x_O)
=
(2\pi)^{-|O|/2}
\left(
\prod_{j\in O}\sigma_j^{-1}
\right)
\exp\left[
-\frac{1}{2}
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2
\right].
```

**Equation (3).**

### Proof

By Theorem 8.1,

```math
L_h(x_O)=\prod_{j\in O}f_{hj}(x_j).
```

Substituting each univariate Gaussian density,

```math
L_h(x_O)
=
\prod_{j\in O}
\left[
\frac{1}{\sigma_j\sqrt{2\pi}}
\exp\left(
-\frac{(x_j-m_{hj})^2}{2\sigma_j^2}
\right)
\right].
```

Collecting the normalisation constants,

```math
\prod_{j\in O}
\frac{1}{\sigma_j\sqrt{2\pi}}
=
(2\pi)^{-|O|/2}
\prod_{j\in O}\sigma_j^{-1}.
```

Using the exponential product identity,

```math
\prod_{j\in O}
\exp\left[
-\frac{(x_j-m_{hj})^2}{2\sigma_j^2}
\right]
=
\exp\left[
-\frac{1}{2}
\sum_{j\in O}
\frac{(x_j-m_{hj})^2}{\sigma_j^2}
\right].
```

Combining the two expressions establishes
Equation (3).

**Q.E.D.**

### Definition 10.1 — Observed Squared Residual Distance

```math
q_{h,O}
=
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
```

### Definition 10.2 — Observed Gaussian Normalisation Constant

```math
C_O=
(2\pi)^{-|O|/2}
\prod_{j\in O}\sigma_j^{-1}.
```

Consequently,

```math
L_h(x_O)=C_Oe^{-q_{h,O}/2}.
```

### Corollary 10.1 — Reduced Observed-Data Log-Likelihood

The reduced Gaussian log-likelihood is

```math
\ell_{h,O}
=
-\frac{1}{2}q_{h,O}.
```

Equivalently,

```math
\ell_{h,O}
=
-\frac{1}{2}
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
```

This is the mathematical likelihood score underlying
RBIA inference with incomplete observations.

---

## 11. Historical Inference from Incomplete Measurements

### Theorem 11.1 — Observed-Data Bayesian Inversion

Under a fixed observation mask, or an appropriate
ignorable missingness mechanism,

```math
p_h(x_O)
=
\frac{
\pi_h
\exp\left[
-\frac{1}{2}
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2
\right]
}{
\sum_{g=1}^{K}
\pi_g
\exp\left[
-\frac{1}{2}
\sum_{j\in O}
\left(
\frac{x_j-m_{gj}}{\sigma_j}
\right)^2
\right]
}.
```

**Equation (4).**

### Proof

Bayes' theorem gives

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}
{\sum_g\pi_gL_g(x_O)}.
```

By Theorem 10.1,

```math
L_h(x_O)=C_Oe^{-q_{h,O}/2}.
```

Substituting,

```math
p_h(x_O)
=
\frac{\pi_hC_Oe^{-q_{h,O}/2}}
{\sum_g\pi_gC_Oe^{-q_{g,O}/2}}.
```

The Gaussian normalisation factor depends on
the observed-feature set and the shared noise
parameters.

It is independent of the historical index.

Consequently, it cancels:

```math
p_h(x_O)
=
\frac{\pi_he^{-q_{h,O}/2}}
{\sum_g\pi_ge^{-q_{g,O}/2}}.
```

Substituting the observed residual distances
establishes Equation (4).

**Q.E.D.**

### Corollary 11.1 — Independence of Unavailable Numerical Values

The marginalised posterior does not depend on the
realised values of the unavailable coordinates.

Those coordinates have been integrated over their
complete conditional probability distributions.

This property concerns the marginalised model.

It does not establish that unavailable values
cannot influence the mechanism that made them
unavailable.

---

## 12. Empty Products and Empty Sums

The empty-product convention is

```math
\prod_{j\in\varnothing}a_j=1.
```

The empty-sum convention is

```math
\sum_{j\in\varnothing}a_j=0.
```

These conventions preserve the algebraic identities
associated with finite products and sums.

For example, if O and U partition the complete
feature space, then

```math
\prod_{j\in J}a_j
=
\left(\prod_{j\in O}a_j\right)
\left(\prod_{j\in U}a_j\right).
```

If either set is empty, its product must equal
the multiplicative identity to preserve this relation.

Similarly,

```math
\sum_{j\in J}a_j
=
\sum_{j\in O}a_j+
\sum_{j\in U}a_j.
```

If either set is empty, its sum must equal
the additive identity.

These conventions allow the observed-data likelihood
to include the complete-missingness case without
introducing artificial measurements.

---

## 13. Complete Absence of Measured Evidence

### Theorem 13.1 — Empty Observation Likelihood

Suppose

```math
O=\varnothing.
```

Then

```math
L_h(x_\varnothing)=1
```

for every candidate historical hypothesis.

### Proof

By Theorem 8.1,

```math
L_h(x_\varnothing)
=
\prod_{j\in\varnothing}f_{hj}(x_j).
```

By the empty-product convention,

```math
L_h(x_\varnothing)=1.
```

Alternatively, all complete feature coordinates
are integrated out:

```math
L_h(x_\varnothing)
=
\int_{\mathbb R^D}f_h(x)\,dx.
```

The complete conditional density is normalised.

Consequently,

```math
L_h(x_\varnothing)=1.
```

**Q.E.D.**

### Corollary 13.1 — Zero Residual Distance

```math
q_{h,\varnothing}
=
\sum_{j\in\varnothing}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2
=
0.
```

### Corollary 13.2 — Zero Reduced Log-Likelihood

```math
\ell_{h,\varnothing}=0.
```

### Theorem 13.2 — Prior Recovery

Under fixed or ignorable missingness,

```math
p_h(x_\varnothing)=\pi_h.
```

**Equation (5).**

### Proof

The Bayesian posterior is

```math
p_h(x_\varnothing)
=
\frac{\pi_hL_h(x_\varnothing)}
{\sum_g\pi_gL_g(x_\varnothing)}.
```

By Theorem 13.1, every likelihood equals one.

Consequently,

```math
p_h(x_\varnothing)
=
\frac{\pi_h}
{\sum_g\pi_g}.
```

The prior distribution is normalised.

Therefore,

```math
p_h(x_\varnothing)=\pi_h.
```

**Q.E.D.**

### Remark 13.1 — Complete Missingness Is Not Necessarily Uninformative

The prior-recovery theorem concerns the marginalised
measurement likelihood.

If the fact that every measurement is unavailable
depends on the historical hypothesis, the missingness
pattern itself may provide historical information.

In that case, the correct posterior conditioned
on the pattern may differ from the original prior.

RBIA v0.1.3 does not explicitly model this mechanism.

---

## 14. Partial Observational Equivalence

Consider two candidate histories H-a and H-b.

### Theorem 14.1 — Equivalence on an Observed Coordinate Subset

If

```math
m_{a,O}=m_{b,O},
```

then

```math
L_a(x_O)=L_b(x_O)
```

for every possible observed vector.

### Proof

Equality of the projected means implies

```math
m_{aj}=m_{bj}
\qquad
\text{for every }j\in O.
```

The standardised residuals are therefore identical:

```math
\frac{x_j-m_{aj}}{\sigma_j}
=
\frac{x_j-m_{bj}}{\sigma_j}.
```

Squaring and summing over observed coordinates,

```math
q_{a,O}=q_{b,O}.
```

Because the Gaussian normalisation factor is shared,

```math
L_a(x_O)
=
C_Oe^{-q_{a,O}/2}
=
C_Oe^{-q_{b,O}/2}
=
L_b(x_O).
```

**Q.E.D.**

### Corollary 14.1 — Preservation of Pairwise Prior Odds

If both historical priors are positive,

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}.
```

### Proposition 14.1 — Equivalence Is Preserved by Feature Removal

Suppose

```math
O_1\subseteq O_2.
```

If

```math
m_{a,O_2}=m_{b,O_2},
```

then

```math
m_{a,O_1}=m_{b,O_1}.
```

### Proof

Equality on O-2 means that every coordinate
belonging to that set has an identical historical
mean under both hypotheses.

Every coordinate in O-1 also belongs to O-2.

Consequently, equality must hold on O-1.

**Q.E.D.**

### Mathematical Interpretation

Removing features cannot resolve an existing exact
observational equivalence between two histories.

However, removing features can create new equivalences
that were absent in the complete feature space.

This is a structural loss of historical discriminatory
information.

The complete equivalence relation and identifiability
analysis are developed in

[Observational Equivalence and Structural Identifiability](09-identifiability.md).

---

## 15. Common-Feature Likelihood Cancellation

Define the supported common-feature set by

```math
C=
\left\{
j\in J:
m_{aj}=m_{bj}
\text{ for all }a,b\in S_\pi
\right\}.
```

Define the informative feature set by

```math
I=J\setminus C.
```

For a realised observed-feature set O, define

```math
O'=O\cap I.
```

### Theorem 15.1 — Exact Common-Feature Cancellation

Under the shared diagonal Gaussian model,

```math
p_h(x_O)=p_h(x_{O'})
```

for every historical hypothesis, using the same
prior and ignoring any informative missingness mechanism.

### Proof

The observed-feature set can be partitioned as

```math
O=O'\cup(O\cap C),
```

with the two subsets disjoint.

By conditional feature independence,

```math
L_h(x_O)
=
\prod_{j\in O'}f_{hj}(x_j)
\prod_{j\in O\cap C}f_{hj}(x_j).
```

For every common feature j, there exists a mean c-j
such that

```math
m_{hj}=c_j
\qquad
\text{for all }h\in S_\pi.
```

Since measurement standard deviations are shared,
the corresponding feature density is independent
of the supported historical index.

Define the common factor

```math
A_C(x_{O\cap C})
=
\prod_{j\in O\cap C}
\frac{1}{\sigma_j\sqrt{2\pi}}
\exp\left[
-\frac{(x_j-c_j)^2}{2\sigma_j^2}
\right].
```

This factor is strictly positive and identical
across supported histories.

Consequently,

```math
L_h(x_O)
=
A_C(x_{O\cap C})L_h(x_{O'}).
```

Substituting into Bayes' theorem,

```math
p_h(x_O)
=
\frac{
\pi_hA_C(x_{O\cap C})L_h(x_{O'})
}{
\sum_{g\in S_\pi}
\pi_gA_C(x_{O\cap C})L_g(x_{O'})
}.
```

The common strictly positive factor cancels.

Therefore, for supported histories,

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_{O'})}
{\sum_{g\in S_\pi}\pi_gL_g(x_{O'})}.
```

The right-hand side is precisely the posterior
computed from O-prime.

Unsupported histories retain probability zero.

Hence,

```math
p_h(x_O)=p_h(x_{O'}).
```

**Q.E.D.**

### Corollary 15.1 — No Informative Observed Coordinates

If

```math
O\cap I=\varnothing,
```

then all available features contribute only
common likelihood factors.

Consequently,

```math
p_h(x_O)=\pi_h.
```

### Corollary 15.2 — Single Supported Historical Hypothesis

If

```math
|S_\pi|=1,
```

every feature is common across the positive prior support.

The sole supported history receives posterior
probability one.

### Remark 15.1 — Support Dependence

Common-feature cancellation is defined relative
to the positive prior support.

A feature may distinguish a zero-prior history
from a supported history while remaining irrelevant
to the current posterior comparison.

If prior support changes, the informative feature
set may also change.

### Remark 15.2 — Common Features and Absolute Evidence

A cancelled feature may be useful for checking
whether the supplied statistical model adequately
describes an observation.

Although its likelihood contribution cancels from
historical posterior comparisons, that contribution
remains part of the complete observation density.

Common-feature cancellation preserves relative
historical probabilities, not every possible
statistical diagnostic.

### Remark 15.3 — Numerical Validation

RBIA excludes common features from likelihood
calculations only after validating the input data.

The mathematical cancellation does not make invalid
numerical inputs acceptable.

---

## 16. Introduction of the Missingness Mechanism

The preceding results integrate unavailable
coordinates under the measurement model.

To analyse random missingness, introduce the
conditional mask probability

```math
\kappa_h(r\mid x)
=
P(R=r\mid X=x,H=H_h).
```

For every complete observation and historical
hypothesis, the mechanism must satisfy

```math
0\leq\kappa_h(r\mid x)\leq1
```

and

```math
\sum_{r\in\{0,1\}^D}
\kappa_h(r\mid x)=1.
```

Assume the mask probability functions are
measurable.

### Definition 16.1 — Complete Measurement-Mask Distribution

The joint conditional density and probability mass
of a complete observation and its mask is

```math
f_{X,R\mid H_h}(x,r)
=
f_h(x)\kappa_h(r\mid x).
```

The density is taken with respect to Lebesgue measure
for X and counting measure for the finite mask space.

### Proposition 16.1 — Validity of the Joint Mechanism

The complete measurement-mask distribution has
total probability one.

### Proof

Sum over every possible mask and integrate over
the complete measurement space:

```math
\sum_r
\int_{\mathbb R^D}
f_h(x)\kappa_h(r\mid x)\,dx.
```

Since the mask space is finite,

```math
\sum_r
\int f_h(x)\kappa_h(r\mid x)\,dx
=
\int f_h(x)
\left[
\sum_r\kappa_h(r\mid x)
\right]dx.
```

By normalisation of the missingness mechanism,

```math
\sum_r\kappa_h(r\mid x)=1.
```

Therefore,

```math
\int f_h(x)
\left[
\sum_r\kappa_h(r\mid x)
\right]dx
=
\int f_h(x)\,dx
=
1.
```

The joint distribution is nonnegative and
normalised.

**Q.E.D.**

---

## 17. The Full Observed-Pattern Likelihood

Suppose the realised mask is r.

Its associated coordinate sets are

```math
O=O(r),
\qquad
U=U(r).
```

The available information consists of both the
realised mask and the observed feature vector.

### Theorem 17.1 — Joint Observed-Pattern Likelihood

The correct joint conditional likelihood is

```math
G_h(r,x_O)
=
\int_{\mathbb R^{|U|}}
f_h(x_O,x_U)
\kappa_h(r\mid x_O,x_U)\,dx_U.
```

**Equation (6).**

### Proof

The joint complete measurement-mask distribution is

```math
f_h(x_O,x_U)
\kappa_h(r\mid x_O,x_U).
```

The unavailable measurements are not realised
as part of the available information.

They must therefore be integrated out.

Marginalising the joint distribution over
the unavailable coordinates gives

```math
G_h(r,x_O)
=
\int_{\mathbb R^{|U|}}
f_h(x_O,x_U)
\kappa_h(r\mid x_O,x_U)\,dx_U.
```

This establishes the joint likelihood of the
observed values and their availability pattern.

**Q.E.D.**

### Corollary 17.1 — Joint Pattern-Likelihood Normalisation

For each historical hypothesis,

```math
\sum_r
\int_{\mathbb R^{|O(r)|}}
G_h(r,x_{O(r)})\,dx_{O(r)}
=
1.
```

### Proof

Substitute Equation (6) and integrate over the
observed coordinates.

This reconstructs the integral over the complete
measurement space for each mask.

Summing over masks gives

```math
\sum_r
\int_{\mathbb R^D}
f_h(x)\kappa_h(r\mid x)\,dx
=
1
```

by Proposition 16.1.

**Q.E.D.**

### Remark 17.1 — Joint Versus Conditional Pattern Density

For a fixed mask r,

```math
G_h(r,x_O)
```

is the joint density of the observed coordinates
and the probability mass of that mask.

It is not generally normalised to one when
integrated over the observed coordinates alone.

Instead,

```math
\int G_h(r,x_O)\,dx_O
=
P(R=r\mid H=H_h).
```

This distinction is necessary when analysing
selection and informative missingness.

---

## 18. Factorisation of the Missingness Contribution

The complete conditional measurement density
can be factorised as

```math
f_h(x_O,x_U)
=
L_h(x_O)
f_h(x_U\mid x_O).
```

The Gaussian marginal likelihood is strictly positive
at every finite observed vector.

### Definition 18.1 — Marginalised Missingness Factor

Define

```math
\eta_h(r,x_O)
=
\int_{\mathbb R^{|U|}}
f_h(x_U\mid x_O)
\kappa_h(r\mid x_O,x_U)\,dx_U.
```

Equivalently,

```math
\eta_h(r,x_O)
=
P(R=r\mid X_O=x_O,H=H_h),
```

where O is the fixed coordinate set associated
with the specified mask r.

### Theorem 18.1 — Measurement-Missingness Factorisation

```math
G_h(r,x_O)
=
L_h(x_O)\eta_h(r,x_O).
```

**Equation (7).**

### Proof

Substitute the conditional density factorisation
into Equation (6):

```math
G_h(r,x_O)
=
\int
L_h(x_O)
f_h(x_U\mid x_O)
\kappa_h(r\mid x_O,x_U)\,dx_U.
```

The observed marginal likelihood does not depend
on the unavailable integration variables.

Consequently,

```math
G_h(r,x_O)
=
L_h(x_O)
\int
f_h(x_U\mid x_O)
\kappa_h(r\mid x_O,x_U)\,dx_U.
```

Recognising the marginalised missingness factor,

```math
G_h(r,x_O)
=
L_h(x_O)\eta_h(r,x_O).
```

**Q.E.D.**

### Proposition 18.1 — Missingness Factor Bounds

```math
0\leq\eta_h(r,x_O)\leq1.
```

### Proof

The mask probability satisfies

```math
0\leq\kappa_h(r\mid x_O,x_U)\leq1.
```

The conditional density of unavailable coordinates
is nonnegative and integrates to one.

Consequently,

```math
0
\leq
\int
f_h(x_U\mid x_O)
\kappa_h(r\mid x_O,x_U)\,dx_U
\leq
\int f_h(x_U\mid x_O)\,dx_U.
```

The final integral equals one.

This proves the stated bounds.

**Q.E.D.**

### Mathematical Interpretation

The available measurement values contribute L-h.

The fact that a particular measurement pattern
was realised contributes eta-h.

Ignoring eta-h is justified only when doing so
preserves the historical inference of interest.

---

## 19. Bayesian Inference Including the Missingness Pattern

### Theorem 19.1 — General Missingness-Aware Historical Posterior

Suppose the joint evidence density satisfies

```math
\sum_{g=1}^{K}\pi_gG_g(r,x_O)>0.
```

Then the correct posterior conditioned on both
the available measurements and the realised mask is

```math
p_h^\ast(r,x_O)
=
\frac{
\pi_hL_h(x_O)\eta_h(r,x_O)
}{
\sum_{g=1}^{K}
\pi_gL_g(x_O)\eta_g(r,x_O)
}.
```

**Equation (8).**

### Proof

Bayes' theorem applied to the joint observed
information gives

```math
p_h^\ast(r,x_O)
=
\frac{\pi_hG_h(r,x_O)}
{\sum_g\pi_gG_g(r,x_O)}.
```

By Theorem 18.1,

```math
G_h(r,x_O)=L_h(x_O)\eta_h(r,x_O).
```

Substituting this identity into the numerator
and denominator establishes Equation (8).

**Q.E.D.**

### Corollary 19.1 — Missingness-Aware Posterior Odds

When both histories have positive joint posterior
probabilities,

```math
\frac{p_a^\ast}{p_b^\ast}
=
\frac{\pi_a}{\pi_b}
\frac{L_a(x_O)}{L_b(x_O)}
\frac{\eta_a(r,x_O)}{\eta_b(r,x_O)}.
```

Taking logarithms,

```math
\log\frac{p_a^\ast}{p_b^\ast}
=
\log\frac{\pi_a}{\pi_b}
+
\log\frac{L_a(x_O)}{L_b(x_O)}
+
\log\frac{\eta_a(r,x_O)}{\eta_b(r,x_O)}.
```

**Equation (9).**

### Mathematical Interpretation

Historical odds can receive three distinct
contributions:

1. Historical prior information.
2. Available measurement information.
3. Missingness-pattern information.

The current RBIA calculation includes the first
two contributions.

It does not explicitly include the third.

### Corollary 19.2 — Possible Support Reduction

Even when

```math
\pi_h>0,
```

a missingness-aware posterior may equal zero if

```math
\eta_h(r,x_O)=0.
```

Thus the strict support-preservation result for
Gaussian measurements alone need not hold after
conditioning on a history-dependent availability
pattern.

### Remark 19.1 — Impossible Observed Patterns

If every supported history assigns zero joint
likelihood to the observed information, then

```math
\sum_g\pi_gG_g(r,x_O)=0.
```

The density-ratio posterior is not defined at
that observation.

The missingness-aware model regards the realised
information as outside its positive-evidence domain.

This differs from the strictly positive Gaussian
measurement likelihood considered by itself.

---

## 20. Necessary and Sufficient Conditions for Ignorability

Define the posterior that ignores the missingness
mechanism by

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}
{\sum_g\pi_gL_g(x_O)}.
```

Define the missingness-aware posterior by

```math
p_h^\ast(r,x_O)
=
\frac{
\pi_hL_h(x_O)\eta_h(r,x_O)
}{
\sum_g\pi_gL_g(x_O)\eta_g(r,x_O)
}.
```

Assume the joint evidence is positive.

### Theorem 20.1 — Exact Ignorability Criterion

For the specified prior, observation and mask,

```math
p_h^\ast(r,x_O)=p_h(x_O)
```

for every historical hypothesis if and only if
there exists a strictly positive factor eta such that

```math
\eta_h(r,x_O)=\eta
\qquad
\text{for all }h\in S_\pi.
```

**Equation (10).**

### Proof of Sufficiency

Suppose the marginalised missingness factor
is identical across all supported histories.

Then

```math
p_h^\ast(r,x_O)
=
\frac{\pi_hL_h(x_O)\eta}
{\sum_{g\in S_\pi}\pi_gL_g(x_O)\eta}.
```

Because eta is strictly positive, it cancels.

Consequently,

```math
p_h^\ast(r,x_O)
=
\frac{\pi_hL_h(x_O)}
{\sum_{g\in S_\pi}\pi_gL_g(x_O)}
=
p_h(x_O).
```

Unsupported histories have zero probability in
both distributions.

Therefore, the complete posteriors are equal.

### Proof of Necessity

Suppose

```math
p_h^\ast(r,x_O)=p_h(x_O)
```

for every historical hypothesis.

Define

```math
Z=\sum_g\pi_gL_g(x_O)
```

and

```math
Z^\ast
=
\sum_g\pi_gL_g(x_O)\eta_g(r,x_O).
```

Both normalisation factors are strictly positive
under the stated assumptions.

For every supported history,

```math
\frac{\pi_hL_h(x_O)\eta_h(r,x_O)}
{Z^\ast}
=
\frac{\pi_hL_h(x_O)}{Z}.
```

Because the prior and Gaussian likelihood are
strictly positive for a supported history,
their product can be cancelled.

Therefore,

```math
\frac{\eta_h(r,x_O)}{Z^\ast}
=
\frac{1}{Z}.
```

Rearranging,

```math
\eta_h(r,x_O)=\frac{Z^\ast}{Z}.
```

The right-hand side is strictly positive and
independent of the historical index.

Thus every supported historical hypothesis has
the same marginalised missingness factor.

This proves necessity.

Combining necessity and sufficiency establishes
the theorem.

**Q.E.D.**

### Corollary 20.1 — Posterior Reweighting by Missingness

The correct posterior can be expressed in terms
of the marginalised RBIA posterior:

```math
p_h^\ast(r,x_O)
=
\frac{
p_h(x_O)\eta_h(r,x_O)
}{
\sum_g p_g(x_O)\eta_g(r,x_O)
}.
```

### Proof

Divide the numerator and denominator of
Equation (8) by the strictly positive measurement
evidence density

```math
Z=\sum_g\pi_gL_g(x_O).
```

Recognising the measurement-only posterior
coordinates gives the stated expression.

**Q.E.D.**

### Remark 20.1 — Scope of Ignorability

This theorem establishes ignorability specifically
for inference about the finite historical variable H
under fixed model parameters.

It does not establish that the missingness mechanism
can be ignored when estimating unknown observation
parameters or fitting an extended statistical model.

---

## 21. Missing Completely at Random

### Definition 21.1 — MCAR Relative to Measurements and History

The missingness mechanism is missing completely
at random relative to the complete model if

```math
R\perp(H,X).
```

Equivalently,

```math
P(R=r\mid X=x,H=H_h)
=
P(R=r)
```

for the relevant conditional probability versions.

Thus,

```math
\kappa_h(r\mid x)=\kappa(r).
```

The mask distribution is independent of both
historical labels and measurement values.

### Theorem 21.1 — MCAR Ignorability

Under MCAR, every realised mask with positive
probability is ignorable for historical inference.

### Proof

The marginalised missingness factor is

```math
\eta_h(r,x_O)
=
\int
f_h(x_U\mid x_O)
\kappa(r)\,dx_U.
```

Since the mask probability is independent of
the unavailable coordinates,

```math
\eta_h(r,x_O)
=
\kappa(r)
\int f_h(x_U\mid x_O)\,dx_U.
```

The conditional density integrates to one.

Consequently,

```math
\eta_h(r,x_O)=\kappa(r).
```

This quantity is identical across historical
hypotheses.

For a realised mask of positive probability,
Theorem 20.1 applies.

Therefore,

```math
p_h^\ast(r,x_O)=p_h(x_O).
```

**Q.E.D.**

### Remark 21.1 — Independent Coordinates Are Not Required

MCAR does not require the availability indicators
of different features to be mutually independent.

For example, an entire block of features may
be lost together because of an independent
instrument failure.

The essential condition is independence of the
mask from the historical variable and complete
feature values.

Independent Bernoulli feature missingness is
one particular MCAR mechanism.

---

## 22. Missing at Random

The terminology missing at random must be applied
with respect to a specified collection of variables.

In RBIA, the historical label is itself latent.

This requires distinguishing dependence on
available measurements from dependence on the
unknown historical hypothesis.

### Definition 22.1 — History-Independent Observed-Data MAR

For each fixed mask r, suppose

```math
\kappa_h(r\mid x_O,x_U)
=
\kappa(r\mid x_O)
```

for all supported histories and relevant
complete observations.

The missingness mechanism may depend on the
available measurements but does not additionally
depend on the unavailable values or latent history.

### Theorem 22.1 — Ignorability Under History-Independent MAR

For realised information of positive joint evidence,
the preceding MAR condition implies

```math
p_h^\ast(r,x_O)=p_h(x_O).
```

### Proof

Substitute the MAR mechanism into the
marginalised missingness factor:

```math
\eta_h(r,x_O)
=
\int
f_h(x_U\mid x_O)
\kappa(r\mid x_O)\,dx_U.
```

The missingness mechanism does not depend on
the unavailable integration variables.

Therefore,

```math
\eta_h(r,x_O)
=
\kappa(r\mid x_O)
\int f_h(x_U\mid x_O)\,dx_U.
```

The conditional density integrates to one.

Consequently,

```math
\eta_h(r,x_O)=\kappa(r\mid x_O).
```

For the fixed realised observed vector and mask,
this factor is common across all supported histories.

By Theorem 20.1, it cancels from historical
posterior normalisation.

**Q.E.D.**

### Remark 22.1 — MAR Does Not Mean Independent Missingness

The mask probability may depend strongly on
available feature measurements.

Thus MAR need not imply independence between
the mask and the complete measurement vector.

The relevant property is that, for the realised
pattern, the missingness probability depends only
on available quantities and introduces no additional
history-dependent factor.

### Remark 22.2 — Conditional Independence Given History Is Insufficient

Suppose instead that

```math
\kappa_h(r\mid x_O,x_U)
=
\kappa_h(r\mid x_O).
```

This removes dependence on unavailable measurements
conditional on history.

However, the mechanism may still depend on H.

In that case,

```math
\eta_h(r,x_O)=\kappa_h(r\mid x_O).
```

These factors need not be identical across histories.

Consequently, the missingness mechanism is not
necessarily ignorable for inference about the
unknown historical variable.

### Remark 22.3 — Terminological Precision

A statement that data are MAR relative only to
the measured feature vector is not automatically
sufficient for latent historical inference.

A mechanism can be ignorable for one inferential
target but informative for another.

The exact criterion relevant to RBIA is
Theorem 20.1.

---

## 23. Missing Not at Random

### Definition 23.1 — Dependence on Unavailable Measurements

A missingness mechanism is nonignorable in the
usual measurement-based sense when its probability
depends on unavailable values after accounting
for the observed information.

In the present notation, this may occur when

```math
\kappa_h(r\mid x_O,x_U)
```

depends nontrivially on x-U.

Such dependence is commonly associated with
missing not at random, or MNAR, mechanisms.

### Proposition 23.1 — General MNAR Likelihood

When the mask depends on unavailable measurements,
the joint observed-pattern likelihood must
generally retain the missingness probability
inside the marginal integral:

```math
G_h(r,x_O)
=
\int
f_h(x_O,x_U)
\kappa_h(r\mid x_O,x_U)\,dx_U.
```

The missingness factor cannot generally be
extracted before integrating.

### Proof

An integral permits extraction of a multiplicative
factor only when that factor is independent of
the integration variable, or when an equivalent
factorisation has otherwise been established.

Under dependence on x-U, the function

```math
\kappa_h(r\mid x_O,x_U)
```

is not generally constant over the integration
domain.

Consequently, the extraction used in the MAR
proof is not generally valid.

The complete marginalisation must retain the
measurement density multiplied by the mask
probability.

**Q.E.D.**

### Remark 23.1 — MNAR Does Not Logically Imply Posterior Distortion in Every Case

A mechanism may depend on unavailable values
yet produce identical marginalised missingness
factors across all supported histories.

If that occurs, the factors still cancel from
historical posterior comparisons.

Therefore, dependence on unavailable values is
a reason to examine the missingness likelihood,
not a proof that every historical posterior
must change.

The necessary and sufficient condition remains

```math
\eta_a(r,x_O)=\eta_b(r,x_O)
```

for every supported historical pair, with positive
joint evidence.

### Remark 23.2 — History-Dependent Availability

A mechanism may directly depend on the latent
historical hypothesis even without depending on
unavailable feature values.

Such dependence can also make the observed mask
informative for historical inference.

It must be considered separately from the
traditional measurement-only MAR classification.

---

## 24. Worked Example: Missingness Alone Contains Historical Evidence

Consider two candidate historical hypotheses
with equal priors:

```math
\pi_1=\pi_2=\frac{1}{2}.
```

Suppose there is one modelled feature.

Let the probability of that feature being
unavailable satisfy

```math
P(R=0\mid H_1)=0.9
```

and

```math
P(R=0\mid H_2)=0.1.
```

Assume the mask is independent of the measurement
value conditional on history.

When the feature is unavailable, its integrated
measurement likelihood equals one.

Consequently,

```math
L_1(x_\varnothing)
=
L_2(x_\varnothing)
=
1.
```

However, the joint missingness likelihoods are

```math
G_1(0,x_\varnothing)=0.9
```

and

```math
G_2(0,x_\varnothing)=0.1.
```

### 24.1 — Correct Missingness-Aware Historical Probability

Bayes' theorem gives

```math
P(H_1\mid R=0)
=
\frac{0.5(0.9)}
{0.5(0.9)+0.5(0.1)}.
```

Simplifying,

```math
P(H_1\mid R=0)
=
\frac{0.45}{0.50}
=
0.9.
```

Similarly,

```math
P(H_2\mid R=0)=0.1.
```

### 24.2 — Measurement-Only Historical Probability

The current RBIA marginalisation calculation
ignores the history-dependent missingness factor.

It therefore returns

```math
p=(0.5,0.5)^\top.
```

### 24.3 — Comparison

| History | Prior | Measurement-only posterior | Missingness-aware posterior |
|---|---:|---:|---:|
| H₁ | 0.50 | 0.50 | 0.90 |
| H₂ | 0.50 | 0.50 | 0.10 |

### Mathematical Interpretation

No numerical feature measurement is available.

Nevertheless, the fact that the measurement is
unavailable strongly favours history H-1 under
the specified missingness mechanism.

The discrepancy is not a failure of Gaussian
marginal integration.

It arises because the measurement-only model
does not include the additional missingness
likelihood.

---

## 25. Worked Example: Detection-Limit Censoring

Consider one Gaussian measurement with two
candidate historical means:

```math
m_1=0,
\qquad
m_2=2.
```

Let the shared standard deviation be

```math
\sigma=1.
```

Choose equal historical priors:

```math
\pi_1=\pi_2=\frac{1}{2}.
```

Suppose the measuring instrument reports an
unavailable value precisely when the true
measurement lies below a detection threshold c.

Define

```math
R=
\begin{cases}
0,&X<c,\\
1,&X\geq c.
\end{cases}
```

The missingness event therefore conveys the
inequality

```math
X<c.
```

### Theorem 25.1 — Censored Gaussian Likelihood

For an unavailable measurement produced by this
known threshold mechanism,

```math
P(R=0\mid H_h)
=
\Phi\left(
\frac{c-m_h}{\sigma}
\right).
```

### Proof

By the definition of the missingness rule,

```math
P(R=0\mid H_h)
=
P(X<c\mid H_h).
```

Under the historical Gaussian observation model,

```math
X=m_h+\sigma Z,
\qquad
Z\sim\mathcal N(0,1).
```

Substituting into the threshold event,

```math
P(X<c\mid H_h)
=
P(m_h+\sigma Z<c).
```

Since the standard deviation is strictly positive,

```math
P(m_h+\sigma Z<c)
=
P\left(
Z<\frac{c-m_h}{\sigma}
\right).
```

The standard Gaussian cumulative distribution
function gives

```math
P(R=0\mid H_h)
=
\Phi\left(
\frac{c-m_h}{\sigma}
\right).
```

**Q.E.D.**

### 25.1 — Numerical Example

Let the threshold be

```math
c=1.
```

Under the first history,

```math
P(R=0\mid H_1)
=
\Phi(1)
\approx0.841344746.
```

Under the second history,

```math
P(R=0\mid H_2)
=
\Phi(-1)
\approx0.158655254.
```

Since the prior probabilities are equal,

```math
P(H_1\mid R=0)
=
\frac{\Phi(1)}
{\Phi(1)+\Phi(-1)}.
```

By Gaussian symmetry,

```math
\Phi(1)+\Phi(-1)=1.
```

Therefore,

```math
P(H_1\mid R=0)
\approx0.841344746.
```

Similarly,

```math
P(H_2\mid R=0)
\approx0.158655254.
```

### 25.2 — Contrast with Unrestricted Marginalisation

If the censored measurement is supplied to RBIA
as NaN without modelling the threshold, the
measurement is integrated over the complete
real line.

The resulting likelihood equals one for each
history.

Thus the measurement-only posterior is

```math
p=(0.5,0.5)^\top.
```

### Remark 25.1 — Censoring Versus Missingness

A censored measurement provides partial information
about its unavailable numerical value.

The correct likelihood integrates over the region
consistent with that partial information rather
than over the entire real line.

RBIA v0.1.3 does not implement censored Gaussian
likelihoods.

---

## 26. General Interval-Censored Historical Likelihood

Suppose a measurement is unavailable numerically,
but it is known to lie in an interval

```math
l<X_j\leq u,
\qquad l<u.
```

Allow infinite endpoints where appropriate.

### Theorem 26.1 — Gaussian Interval Probability

Under historical hypothesis H-h,

```math
P(l<X_j\leq u\mid H_h)
=
\Phi\left(
\frac{u-m_{hj}}{\sigma_j}
\right)
-
\Phi\left(
\frac{l-m_{hj}}{\sigma_j}
\right).
```

### Proof

By the Gaussian location-scale representation,

```math
X_j=m_{hj}+\sigma_jZ.
```

Substituting into the interval event,

```math
l<m_{hj}+\sigma_jZ\leq u.
```

Subtract the historical mean and divide by
the positive standard deviation:

```math
\frac{l-m_{hj}}{\sigma_j}
<
Z
\leq
\frac{u-m_{hj}}{\sigma_j}.
```

The probability of this interval under a standard
Gaussian distribution equals the difference of
its cumulative distribution values.

This establishes the result.

**Q.E.D.**

### Corollary 26.1 — Unrestricted Integration

When

```math
l=-\infty,
\qquad
u=+\infty,
```

the interval probability becomes

```math
\Phi(+\infty)-\Phi(-\infty)=1.
```

Ordinary marginalisation of an unavailable
Gaussian measurement is recovered.

### Remark 26.1 — Theoretical Extension

This interval-probability likelihood is a potential
extension to RBIA for measurement detection limits,
saturation or other forms of censoring.

It is not part of the current public implementation.

---

## 27. Missingness-Induced Historical Prior Transformations

Suppose the realised observation pattern has
history-specific probabilities

```math
\alpha_h(r)=P(R=r\mid H=H_h).
```

Assume

```math
P(R=r)=\sum_g\pi_g\alpha_g(r)>0.
```

### Theorem 27.1 — Pattern-Conditional Historical Distribution

The historical prior conditional on the realised
pattern is

```math
\pi_h^{(r)}
=
P(H=H_h\mid R=r)
=
\frac{\pi_h\alpha_h(r)}
{\sum_g\pi_g\alpha_g(r)}.
```

**Equation (11).**

### Proof

Apply Bayes' theorem to the historical hypothesis
and discrete mask event:

```math
P(H_h\mid R=r)
=
\frac{
P(R=r\mid H_h)P(H_h)
}{
P(R=r)
}.
```

By the law of total probability,

```math
P(R=r)
=
\sum_g
P(R=r\mid H_g)P(H_g).
```

Substituting the historical prior probabilities
and history-specific pattern probabilities proves
the stated expression.

**Q.E.D.**

### Theorem 27.2 — Conditional Prior Correction

Suppose the observation mask is independent of
the complete measurement vector conditional
on history:

```math
R\perp X\mid H.
```

Then the missingness-aware historical posterior
can be obtained using the pattern-conditional
prior and the original observed measurement likelihood:

```math
p_h^\ast(r,x_O)
=
\frac{
\pi_h^{(r)}L_h(x_O)
}{
\sum_g\pi_g^{(r)}L_g(x_O)
}.
```

### Proof

Conditional independence implies

```math
\kappa_h(r\mid x)=\alpha_h(r).
```

Consequently,

```math
\eta_h(r,x_O)=\alpha_h(r).
```

The complete historical posterior is therefore

```math
p_h^\ast(r,x_O)
=
\frac{\pi_h\alpha_h(r)L_h(x_O)}
{\sum_g\pi_g\alpha_g(r)L_g(x_O)}.
```

By Theorem 27.1,

```math
\pi_h\alpha_h(r)
=
P(R=r)\pi_h^{(r)}.
```

Substituting this relation introduces the same
strictly positive factor P(R=r) into every
numerator and denominator term.

The common factor cancels.

Consequently,

```math
p_h^\ast(r,x_O)
=
\frac{\pi_h^{(r)}L_h(x_O)}
{\sum_g\pi_g^{(r)}L_g(x_O)}.
```

**Q.E.D.**

### Remark 27.1 — Limits of Prior Correction

A mask-specific prior correction is not generally
sufficient when missingness depends on the
underlying measurement values.

In the general case, the factor

```math
\eta_h(r,x_O)
```

can depend on the realised observed vector.

A correct extension may then require both a
modified prior and a selection-adjusted
conditional likelihood.

The mask-dependent prior transformation is not
automatically performed by RBIA.

---

## 28. Selection Bias Under Incomplete Observations

Suppose an analysis includes only complete
observation rows.

Define the complete-case mask by

```math
r_{\mathrm{full}}=(1,\ldots,1)^\top.
```

Let

```math
\alpha_h
=
P(R=r_{\mathrm{full}}\mid H=H_h).
```

### Theorem 28.1 — Historical Composition of Complete Cases

Provided the complete-case event has positive
probability,

```math
P(H=H_h\mid R=r_{\mathrm{full}})
=
\frac{\pi_h\alpha_h}
{\sum_g\pi_g\alpha_g}.
```

### Proof

This is Theorem 27.1 applied to the complete-case
mask.

**Q.E.D.**

### Corollary 28.1 — Preservation of Historical Composition

The historical distribution among complete cases
equals the original prior if and only if the
complete-case probabilities are identical across
all positively supported historical hypotheses.

### Proof

If every supported alpha-h equals a common positive
constant, that constant cancels from the
complete-case historical distribution.

Conversely, suppose the complete-case historical
distribution equals the prior.

For every supported history,

```math
\frac{\pi_h\alpha_h}
{\sum_g\pi_g\alpha_g}
=
\pi_h.
```

Divide by the strictly positive prior probability:

```math
\alpha_h
=
\sum_g\pi_g\alpha_g.
```

The right-hand side is independent of h.

Therefore, every supported complete-case probability
must have the same value.

**Q.E.D.**

### Worked Example

Suppose

```math
\pi_1=\pi_2=0.5
```

and

```math
\alpha_1=0.9,
\qquad
\alpha_2=0.3.
```

The first history's probability among complete
cases is

```math
P(H_1\mid R=r_{\mathrm{full}})
=
\frac{0.5(0.9)}
{0.5(0.9)+0.5(0.3)}.
```

Simplifying,

```math
P(H_1\mid R=r_{\mathrm{full}})
=
\frac{0.45}{0.60}
=
0.75.
```

The second history has complete-case probability

```math
P(H_2\mid R=r_{\mathrm{full}})=0.25.
```

The original historical composition was equal.

The complete-case subset is not equally distributed.

### Remark 28.1 — Selection Can Also Change Feature Distributions

Even when the historical composition is preserved,
selection based on measurement values can distort
the conditional measurement distributions.

Consequently, equality of complete-case historical
proportions alone does not establish that the
selected dataset is statistically representative.

---

## 29. Selection-Adjusted Conditional Measurement Density

For a fixed historical hypothesis, suppose

```math
\alpha_h(r)=P(R=r\mid H_h)>0.
```

### Theorem 29.1 — Conditional Density Given the Mask

The density of the observed coordinates conditional
on the realised mask is

```math
f_h(x_O\mid R=r)
=
\frac{G_h(r,x_O)}{\alpha_h(r)}.
```

Using the factorised likelihood,

```math
f_h(x_O\mid R=r)
=
\frac{
L_h(x_O)\eta_h(r,x_O)
}{
\alpha_h(r)
}.
```

**Equation (12).**

### Proof

By conditional probability for a continuous-discrete
joint distribution,

```math
f_h(x_O\mid R=r)
=
\frac{
f_{X_O,R\mid H_h}(x_O,r)
}{
P(R=r\mid H_h)
}.
```

The joint density in the numerator is G-h.

The denominator is alpha-h.

Substituting Theorem 18.1 establishes the result.

**Q.E.D.**

### Corollary 29.1 — Normalisation

```math
\int
f_h(x_O\mid R=r)\,dx_O
=
1.
```

### Remark 29.1 — Avoiding Double Counting

The correct historical posterior may be constructed
using either:

- The original prior and the joint observed-pattern
  likelihood.
- The pattern-conditional prior and the corresponding
  selection-adjusted conditional measurement density.

These are equivalent representations.

The missingness contribution must not be counted
twice by combining an already pattern-adjusted
prior with an inappropriate additional copy of
the complete joint missingness likelihood.

---

## 30. Why Marginalisation Is Not Numerical Imputation

Suppose feature j is unavailable.

Marginalisation contributes the factor

```math
\int_{\mathbb R}f_{hj}(u)\,du=1.
```

Now suppose the unavailable measurement is replaced
by a numerical value c-j.

Treating that replacement as an actual observation
contributes

```math
f_{hj}(c_j).
```

These operations are generally different.

### Theorem 30.1 — Imputation-Induced Posterior Reweighting

Let U be the unavailable-coordinate set.

Suppose every unavailable coordinate is replaced
by a fixed numerical value c-j.

Under conditional independence, the resulting
plug-in posterior is

```math
\widetilde p_h
=
\frac{
p_h(x_O)
\prod_{j\in U}f_{hj}(c_j)
}{
\sum_g
p_g(x_O)
\prod_{j\in U}f_{gj}(c_j)
}.
```

**Equation (13).**

### Proof

The imputed complete likelihood is

```math
\widetilde L_h
=
L_h(x_O)
\prod_{j\in U}f_{hj}(c_j).
```

Applying Bayes' theorem,

```math
\widetilde p_h
=
\frac{
\pi_hL_h(x_O)
\prod_{j\in U}f_{hj}(c_j)
}{
\sum_g
\pi_gL_g(x_O)
\prod_{j\in U}f_{gj}(c_j)
}.
```

Divide both numerator and denominator by

```math
\sum_g\pi_gL_g(x_O)>0.
```

The resulting measurement-only posterior factors
are p-h.

Consequently,

```math
\widetilde p_h
=
\frac{
p_h(x_O)
\prod_{j\in U}f_{hj}(c_j)
}{
\sum_g
p_g(x_O)
\prod_{j\in U}f_{gj}(c_j)
}.
```

**Q.E.D.**

### Corollary 30.1 — Exact Plug-In Invariance Condition

The plug-in posterior equals the marginalised
posterior if and only if

```math
\prod_{j\in U}f_{hj}(c_j)
```

has the same value across every positively
supported history.

### Proof

All Gaussian factors are strictly positive.

The result follows by the same common-factor
cancellation and necessity argument established
in Theorem 20.1.

**Q.E.D.**

### Remark 30.1 — Artificial Evidence

A numerical replacement may favour particular
historical means.

Treating an estimated or guessed value as an
actual measurement can therefore introduce
artificial historical evidence.

Marginalisation avoids that operation.

---

## 31. Worked Example: Zero Imputation Distorts Historical Inference

Consider two candidate histories with one
measurement feature:

```math
m_1=0,
\qquad
m_2=4.
```

Let

```math
\sigma=1
```

and

```math
\pi_1=\pi_2=0.5.
```

Suppose the feature is unavailable and the
missingness mechanism is ignorable.

### 31.1 — Correct Marginalisation

No measurement is available.

Consequently,

```math
L_1=L_2=1.
```

The historical posterior is

```math
p_1=p_2=0.5.
```

### 31.2 — Numerical Zero Replacement

Suppose the missing measurement is replaced by

```math
x=0.
```

The residual distances become

```math
q_1=(0-0)^2=0
```

and

```math
q_2=(0-4)^2=16.
```

The posterior probability of history 1 becomes

```math
\widetilde p_1
=
\frac{0.5e^0}
{0.5e^0+0.5e^{-8}}.
```

Cancelling the common prior factor,

```math
\widetilde p_1
=
\frac{1}{1+e^{-8}}.
```

Numerically,

```math
\widetilde p_1
\approx0.999664650.
```

The second history receives

```math
\widetilde p_2
\approx0.000335350.
```

### 31.3 — Comparison

| Treatment | H₁ posterior | H₂ posterior |
|---|---:|---:|
| Correct marginalisation | 0.500000 | 0.500000 |
| Numerical zero imputation | 0.999665 | 0.000335 |

### Mathematical Interpretation

The unavailable measurement contains no historical
measurement evidence.

Nevertheless, replacing it with zero produces
an extremely concentrated posterior favouring
the historical hypothesis with mean zero.

The concentration is an artefact of treating an
unavailable measurement as an actual observed value.

This establishes why NaN and numerical zero
must remain mathematically distinct.

---

## 32. Conditional Distribution of Unavailable Measurements

**Status: Derived theoretical property; not an
implemented RBIA imputation function.**

Under the shared diagonal Gaussian observation model,
the observed and unavailable coordinate blocks are
conditionally independent given history.

### Theorem 32.1 — Conditional Block Independence

For fixed coordinate subsets O and U,

```math
X_O\perp X_U\mid H.
```

### Proof

By the complete density factorisation,

```math
f_h(x_O,x_U)
=
\prod_{j\in O}f_{hj}(x_j)
\prod_{j\in U}f_{hj}(x_j).
```

The first product is the observed marginal density.

The second product is the unavailable-coordinate
marginal density.

Consequently,

```math
f_h(x_O,x_U)
=
f_h(x_O)f_h(x_U).
```

This is the conditional independence factorisation.

**Q.E.D.**

### Corollary 32.1 — Unavailable Coordinates Conditional on History

For nonempty U,

```math
X_U\mid X_O=x_O,H=H_h
\sim
\mathcal N_{|U|}(m_{h,U},\Sigma_U).
```

The available measurement values do not change
the conditional unavailable-coordinate distribution
when the historical hypothesis is already fixed.

### Remark 32.1 — Additional Conditioning on the Mask

The preceding theorem conditions on history and
the fixed available coordinate vector.

It does not automatically remain valid after
conditioning on a missingness pattern that
depends on unavailable measurements.

Under the history-independent MAR condition
of Definition 22.1, the additional mask factor
is constant with respect to unavailable values
and therefore cancels from their conditional density.

Under general informative missingness, the mask
can alter the unavailable-coordinate distribution.

---

## 33. Posterior Predictive Distribution of Unavailable Features

For this section, assume a fixed mask or a
history-independent MAR mechanism of the form
established in Section 22.

The observed historical posterior is

```math
p_h(x_O)=P(H=H_h\mid x_O).
```

### Theorem 33.1 — Missing-Feature Predictive Mixture

The conditional distribution of the unavailable
coordinates is the Gaussian mixture

```math
f(x_U\mid x_O)
=
\sum_{h=1}^{K}
p_h(x_O)
\phi_{|U|}(x_U;m_{h,U},\Sigma_U),
```

where phi denotes the multivariate Gaussian density
with the specified mean and covariance.

**Equation (14).**

### Proof

By conditional total probability,

```math
f(x_U\mid x_O)
=
\sum_h
P(H_h\mid x_O)
f(x_U\mid x_O,H_h).
```

The historical probability factor is p-h.

By Corollary 32.1,

```math
f(x_U\mid x_O,H_h)
=
\phi_{|U|}(x_U;m_{h,U},\Sigma_U).
```

Substituting both factors establishes the
Gaussian mixture representation.

**Q.E.D.**

### Proposition 33.1 — Mixture Normalisation

```math
\int f(x_U\mid x_O)\,dx_U=1.
```

### Proof

Each Gaussian component integrates to one.

Consequently,

```math
\int f(x_U\mid x_O)\,dx_U
=
\sum_hp_h(x_O)=1.
```

**Q.E.D.**

### Remark 33.1 — Mixtures Are Not Generally Gaussian

A weighted mixture of Gaussian distributions
with different means is not generally a single
Gaussian distribution.

Replacing the complete mixture by one point
estimate discards its uncertainty structure.

---

## 34. Posterior Predictive Mean and Covariance

Define the predictive mean of the unavailable
feature block by

```math
\bar m_U
=
\sum_{h=1}^{K}p_h(x_O)m_{h,U}.
```

### Theorem 34.1 — Predictive Mean

```math
\mathbb E[X_U\mid x_O]=\bar m_U.
```

### Proof

By conditional iterated expectation,

```math
\mathbb E[X_U\mid x_O]
=
\sum_h
p_h(x_O)
\mathbb E[X_U\mid x_O,H_h].
```

Under the fixed-mask Gaussian model,

```math
\mathbb E[X_U\mid x_O,H_h]=m_{h,U}.
```

Therefore,

```math
\mathbb E[X_U\mid x_O]
=
\sum_hp_h(x_O)m_{h,U}
=
\bar m_U.
```

**Q.E.D.**

### Theorem 34.2 — Predictive Covariance

The unavailable-coordinate predictive covariance is

```math
\mathrm{Cov}(X_U\mid x_O)
=
\Sigma_U
+
\sum_{h=1}^{K}
p_h(x_O)
(m_{h,U}-\bar m_U)
(m_{h,U}-\bar m_U)^\top.
```

**Equation (15).**

### Proof

Apply the conditional law of total covariance:

```math
\mathrm{Cov}(X_U\mid x_O)
=
\mathbb E[
\mathrm{Cov}(X_U\mid x_O,H)
\mid x_O
]
+
\mathrm{Cov}(
\mathbb E[X_U\mid x_O,H]
\mid x_O
).
```

The first term is the within-history covariance.

Since the covariance is shared,

```math
\mathbb E[
\mathrm{Cov}(X_U\mid x_O,H)
\mid x_O
]
=
\sum_hp_h(x_O)\Sigma_U
=
\Sigma_U.
```

The conditional historical means are m-h,U.

Therefore, their posterior covariance is

```math
\sum_h
p_h(x_O)
(m_{h,U}-\bar m_U)
(m_{h,U}-\bar m_U)^\top.
```

Adding the two components proves Equation (15).

**Q.E.D.**

### Corollary 34.1 — Predictive Variance of One Unavailable Feature

For an unavailable feature j,

```math
\mathrm{Var}(X_j\mid x_O)
=
\sigma_j^2
+
\sum_hp_h(x_O)
(m_{hj}-\bar m_j)^2,
```

where

```math
\bar m_j=\sum_hp_h(x_O)m_{hj}.
```

### Mathematical Interpretation

Predictive uncertainty contains two distinct
components:

1. Within-history measurement uncertainty.
2. Uncertainty concerning the underlying historical mean.

A point-imputed feature value does not represent
either component completely.

### Corollary 34.2 — Predictive Dependence

Even though unavailable features are conditionally
independent given history, they may become
dependent after averaging over historical uncertainty.

For distinct unavailable features j and k,

```math
\mathrm{Cov}(X_j,X_k\mid x_O)
=
\sum_hp_h(x_O)
(m_{hj}-\bar m_j)
(m_{hk}-\bar m_k).
```

This quantity need not equal zero.

---

## 35. General Missingness-Aware Predictive Distribution

When missingness depends on unavailable measurements,
the predictive distribution must also incorporate
the missingness mechanism.

### Theorem 35.1 — Missingness-Adjusted Conditional Prediction

For a history satisfying

```math
\eta_h(r,x_O)>0,
```

the unavailable-coordinate conditional density is

```math
f_h(x_U\mid x_O,R=r)
=
\frac{
f_h(x_U\mid x_O)
\kappa_h(r\mid x_O,x_U)
}{
\eta_h(r,x_O)
}.
```

### Proof

Conditional Bayes' theorem gives

```math
f_h(x_U\mid x_O,R=r)
=
\frac{
f_h(x_U\mid x_O)
P(R=r\mid x_O,x_U,H_h)
}{
P(R=r\mid x_O,H_h)
}.
```

By definition, the numerator's mask probability
is kappa-h and the denominator is eta-h.

Substituting gives the stated expression.

**Q.E.D.**

### Corollary 35.1 — General Predictive Mixture

The correct missingness-aware predictive
distribution is

```math
f(x_U\mid x_O,R=r)
=
\sum_{h:p_h^\ast>0}
p_h^\ast(r,x_O)
f_h(x_U\mid x_O,R=r).
```

### Remark 35.1 — Censored Predictive Distributions

In the detection-limit example, the missingness
mechanism is an indicator of a threshold event.

Consequently, the unavailable measurement
distribution becomes a truncated Gaussian
conditional on history.

It is not the original unrestricted Gaussian
measurement distribution.

### Remark 35.2 — Implementation Scope

RBIA v0.1.3 does not expose general predictive
imputation distributions or truncated Gaussian
missing-data models.

These results establish possible mathematical
foundations for future extensions.

---

## 36. Coherence Between Marginalisation and Full-Data Inference

Consider two fixed observed-coordinate sets
satisfying

```math
O_1\subseteq O_2.
```

Define the additional feature set by

```math
V=O_2\setminus O_1.
```

Let the corresponding historical posteriors be

```math
p_h^{(1)}(X_{O_1})
=
P(H_h\mid X_{O_1})
```

and

```math
p_h^{(2)}(X_{O_2})
=
P(H_h\mid X_{O_2}).
```

### Theorem 36.1 — Marginal Posterior Coherence

```math
\mathbb E[
p_h^{(2)}(X_{O_2})
\mid X_{O_1}
]
=
p_h^{(1)}(X_{O_1}).
```

**Equation (16).**

### Proof

Express the historical posterior as a conditional
expectation:

```math
p_h^{(2)}(X_{O_2})
=
\mathbb E[
\mathbf 1_{\{H=H_h\}}
\mid X_{O_2}
].
```

Since O-1 is a subset of O-2, the smaller observation
information is contained in the larger information.

Applying the tower property,

```math
\mathbb E[
p_h^{(2)}(X_{O_2})
\mid X_{O_1}
]
=
\mathbb E[
\mathbb E[
\mathbf 1_{\{H=H_h\}}
\mid X_{O_2}
]
\mid X_{O_1}
].
```

The nested conditional expectation reduces to

```math
\mathbb E[
\mathbf 1_{\{H=H_h\}}
\mid X_{O_1}
].
```

This is precisely

```math
p_h^{(1)}(X_{O_1}).
```

**Q.E.D.**

### Corollary 36.1 — Integrating over Potential Additional Measurements

The smaller-information posterior satisfies

```math
p_h^{(1)}(x_{O_1})
=
\int
p_h^{(2)}(x_{O_1},x_V)
f(x_V\mid x_{O_1})\,dx_V.
```

The integration is taken with respect to the
predictive distribution of the additional
measurements.

### Remark 36.1 — Proper Integration Versus Plug-In Prediction

The preceding expression averages complete
posterior probabilities over the predictive
distribution of unavailable observations.

It does not generally equal the complete-data
posterior evaluated at the predictive mean:

```math
p_h^{(1)}(x_{O_1})
\neq
p_h^{(2)}
\left(
x_{O_1},
\mathbb E[X_V\mid x_{O_1}]
\right)
```

in general.

Bayesian posterior normalisation is nonlinear,
so taking an expectation and evaluating the
posterior do not generally commute.

---

## 37. Feature Removal and Mahalanobis Separation

For two historical hypotheses, define the
observed-coordinate squared separation by

```math
d_{ab,O}^2
=
\sum_{j\in O}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

### Theorem 37.1 — Monotonicity Under Feature Removal

If

```math
O_1\subseteq O_2,
```

then

```math
d_{ab,O_1}^2
\leq
d_{ab,O_2}^2.
```

### Proof

Partition the larger feature set into the
smaller set and the additional coordinates:

```math
O_2=O_1\cup(O_2\setminus O_1).
```

The squared separation over O-2 is

```math
d_{ab,O_2}^2
=
\sum_{j\in O_1}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}
+
\sum_{j\in O_2\setminus O_1}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

The first sum is

```math
d_{ab,O_1}^2.
```

Every term in the second sum is nonnegative.

Consequently,

```math
d_{ab,O_2}^2
\geq
d_{ab,O_1}^2.
```

**Q.E.D.**

### Corollary 37.1 — Exact Separation Loss

```math
d_{ab,O_2}^2-d_{ab,O_1}^2
=
\sum_{j\in O_2\setminus O_1}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

### Corollary 37.2 — Equality Condition

The separation is unchanged by feature removal
if and only if

```math
m_{aj}=m_{bj}
\qquad
\text{for every }j\in O_2\setminus O_1.
```

### Remark 37.1 — Scope of Separation Monotonicity

The result concerns theoretical Gaussian separation
under fixed, correctly specified model parameters.

It does not establish that the realised posterior
probability of the true history must decrease
whenever a feature is removed.

Removing a misleading realised measurement can
increase a particular posterior probability.

Similarly, removing misspecified features may
improve empirical performance.

---

## 38. Information-Theoretic Consequences of Missing Measurements

For a finite historical probability distribution,
define its Shannon entropy by

```math
\mathsf H(p)
=
-\sum_{h=1}^{K}p_h\log p_h,
```

using the convention

```math
0\log0=0.
```

Consider nested fixed observed-coordinate sets

```math
O_1\subseteq O_2.
```

### Theorem 38.1 — Expected Historical Entropy Monotonicity

```math
\mathbb E[
\mathsf H(p^{(2)})
\mid X_{O_1}
]
\leq
\mathsf H(p^{(1)}).
```

**Equation (17).**

### Proof

The function

```math
u\longmapsto-u\log u
```

is concave on the positive unit interval and
extends continuously to zero.

A finite sum of concave coordinate functions
is concave.

Consequently, Shannon entropy is concave on
the probability simplex.

By Theorem 36.1,

```math
\mathbb E[p^{(2)}\mid X_{O_1}]
=
p^{(1)}.
```

Applying conditional Jensen's inequality
to the concave entropy function,

```math
\mathbb E[
\mathsf H(p^{(2)})
\mid X_{O_1}
]
\leq
\mathsf H(
\mathbb E[p^{(2)}\mid X_{O_1}]
).
```

Substituting the posterior coherence identity
gives

```math
\mathbb E[
\mathsf H(p^{(2)})
\mid X_{O_1}
]
\leq
\mathsf H(p^{(1)}).
```

**Q.E.D.**

### Corollary 38.1 — Expected Conditional Entropy

Taking expectations gives

```math
\mathsf H(H\mid X_{O_2})
\leq
\mathsf H(H\mid X_{O_1}).
```

### Corollary 38.2 — Mutual Information Monotonicity

Using the mutual information identity

```math
I(H;X_O)
=
\mathsf H(H)-\mathsf H(H\mid X_O),
```

we obtain

```math
I(H;X_{O_1})
\leq
I(H;X_{O_2}).
```

### Remark 38.1 — Expected Rather Than Pointwise Uncertainty

Additional measurements cannot increase historical
entropy on average under the specified probability
model.

However, a particular additional measurement
may increase realised posterior entropy.

The theorem is an expectation inequality,
not a pointwise monotonicity claim.

The complete information-theoretic analysis
is developed in

[Information Theory](12-information.md).

---

## 39. Missing Measurements and Bayesian Decision Risk

Let the finite decision action space be

```math
\mathcal A.
```

Let the historical loss function be

```math
\mathcal L(a,H_h)\geq0.
```

Assume all losses are finite.

Define the minimum conditional Bayes risk by

```math
R^\ast(p)
=
\min_{a\in\mathcal A}
\sum_hp_h\mathcal L(a,H_h).
```

### Theorem 39.1 — Expected Risk Under Feature Removal

For nested fixed coordinate sets,

```math
O_1\subseteq O_2,
```

the corresponding historical posteriors satisfy

```math
\mathbb E[
R^\ast(p^{(2)})
\mid X_{O_1}
]
\leq
R^\ast(p^{(1)}).
```

### Proof

For every fixed action, conditional expected
loss is affine in the posterior vector.

The pointwise minimum of finitely many affine
functions is concave.

Therefore, minimum Bayes risk is a concave
function of the posterior vector.

By conditional posterior coherence,

```math
\mathbb E[p^{(2)}\mid X_{O_1}]
=
p^{(1)}.
```

Applying conditional Jensen's inequality,

```math
\mathbb E[
R^\ast(p^{(2)})
\mid X_{O_1}
]
\leq
R^\ast(
\mathbb E[p^{(2)}\mid X_{O_1}]
).
```

Substituting the coherence identity proves the
stated inequality.

**Q.E.D.**

### Corollary 39.1 — Expected Classification Accuracy

For zero-one classification loss,

```math
R^\ast(p)=1-\max_hp_h.
```

Consequently,

```math
\mathbb E[
\max_hp_h^{(2)}
\mid X_{O_1}
]
\geq
\max_hp_h^{(1)}.
```

### Mathematical Interpretation

Additional correctly modelled observations cannot
worsen the expected optimal decision performance
when the decision maker is free to use or ignore
the additional information.

This does not imply that adding measurements
must improve the realised accuracy of an arbitrary
classifier.

Nor does it guarantee improvement when the
statistical model is misspecified.

See

[Posterior Odds and Decision Theory](07-decision-theory.md).

---

## 40. Independent Bernoulli Missingness

RBIA's synthetic simulation uses independently
generated feature-level missingness.

Let

```math
\rho\in[0,1]
```

denote the probability that an individual feature
measurement is unavailable.

Then the availability indicator satisfies

```math
R_j\sim\mathrm{Bernoulli}(1-\rho).
```

Thus,

```math
P(R_j=1)=1-\rho
```

and

```math
P(R_j=0)=\rho.
```

Assume the indicators are mutually independent
and independent of the historical labels and
generated measurements.

### Theorem 40.1 — Probability of a Particular Observation Mask

For a fixed mask r with d observed coordinates,

```math
P(R=r)
=
(1-\rho)^d\rho^{D-d}.
```

For boundary values of rho, factors with exponent
zero are interpreted as one.

### Proof

By independence,

```math
P(R=r)
=
\prod_{j=1}^{D}P(R_j=r_j).
```

For observed coordinates, each probability factor
equals one minus rho.

For unavailable coordinates, each factor equals rho.

There are d observed coordinates and D minus d
unavailable coordinates.

Consequently,

```math
P(R=r)
=
(1-\rho)^d\rho^{D-d}.
```

**Q.E.D.**

### Theorem 40.2 — Distribution of the Number of Observed Features

Define

```math
N_O=\sum_{j=1}^{D}R_j.
```

Then

```math
N_O\sim\mathrm{Binomial}(D,1-\rho).
```

### Proof

There are

```math
\binom{D}{d}
```

masks containing exactly d observed coordinates.

Every such mask has probability

```math
(1-\rho)^d\rho^{D-d}.
```

Summing their probabilities gives

```math
P(N_O=d)
=
\binom{D}{d}
(1-\rho)^d\rho^{D-d}.
```

This is the binomial probability mass function.

**Q.E.D.**

### Corollary 40.1 — Expected Number of Observed Features

```math
\mathbb E[N_O]=D(1-\rho).
```

### Proof

By linearity of expectation,

```math
\mathbb E[N_O]
=
\sum_{j=1}^{D}\mathbb E[R_j].
```

Every Bernoulli availability indicator has
expectation one minus rho.

Therefore,

```math
\mathbb E[N_O]=D(1-\rho).
```

**Q.E.D.**

### Corollary 40.2 — Observed Feature Count Variance

Since the availability indicators are independent,

```math
\mathrm{Var}(N_O)
=
\sum_{j=1}^{D}\mathrm{Var}(R_j).
```

The Bernoulli variance is

```math
\mathrm{Var}(R_j)=\rho(1-\rho).
```

Consequently,

```math
\mathrm{Var}(N_O)=D\rho(1-\rho).
```

### Corollary 40.3 — Complete Observation Probability

```math
P(N_O=D)=(1-\rho)^D.
```

### Corollary 40.4 — Complete Missingness Probability

```math
P(N_O=0)=\rho^D.
```

---

## 41. Expected Historical Separation Under Random Missingness

Define the complete-feature squared Mahalanobis
separation between histories a and b by

```math
d_{ab}^2
=
\sum_{j=1}^{D}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

For a random observation mask, define

```math
d_{ab,R}^2
=
\sum_{j=1}^{D}
R_j
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

### Theorem 41.1 — Expected Separation Under Bernoulli Missingness

Under a common feature missingness probability rho,

```math
\mathbb E_R[d_{ab,R}^2]
=
(1-\rho)d_{ab}^2.
```

**Equation (18).**

### Proof

By linearity of expectation,

```math
\mathbb E_R[d_{ab,R}^2]
=
\sum_{j=1}^{D}
\mathbb E[R_j]
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

Every availability indicator satisfies

```math
\mathbb E[R_j]=1-\rho.
```

Substituting,

```math
\mathbb E_R[d_{ab,R}^2]
=
(1-\rho)
\sum_{j=1}^{D}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

The sum is the complete squared Mahalanobis
separation.

Therefore,

```math
\mathbb E_R[d_{ab,R}^2]
=
(1-\rho)d_{ab}^2.
```

**Q.E.D.**

### Remark 41.1 — Independence Is Not Required for the Mean Identity

The expected separation formula requires only
the specified marginal observation probabilities.

Mutual independence of the mask coordinates is
not necessary for this expectation identity.

Independence is required for the variance
formula below.

### Theorem 41.2 — Separation Variance Under Independent Missingness

Define

```math
c_j=
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

Under independent Bernoulli missingness,

```math
\mathrm{Var}_R(d_{ab,R}^2)
=
\rho(1-\rho)
\sum_{j=1}^{D}c_j^2.
```

### Proof

The random squared separation is

```math
d_{ab,R}^2=\sum_{j=1}^{D}c_jR_j.
```

Since the mask coordinates are independent,

```math
\mathrm{Var}_R(d_{ab,R}^2)
=
\sum_{j=1}^{D}
c_j^2\mathrm{Var}(R_j).
```

Using the Bernoulli variance,

```math
\mathrm{Var}(R_j)=\rho(1-\rho).
```

Substitution gives the stated result.

**Q.E.D.**

### Corollary 41.1 — Feature-Specific Missingness Probabilities

If feature j has missingness probability rho-j,
then

```math
\mathbb E_R[d_{ab,R}^2]
=
\sum_{j=1}^{D}
(1-\rho_j)
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

### Remark 41.2 — Separation Is Not Classification Accuracy

The linear expected-separation formula does not
imply a linear relationship between missingness
rate and classification accuracy.

Classification accuracy depends nonlinearly on
historical means, noise, priors and the realised
observation mask.

In particular, substituting expected squared
separation into a nonlinear classification-error
formula does not generally produce the expected
classification error.

---

## 42. Probability of Losing All Pairwise Discriminatory Features

Define the exact pairwise discriminatory feature
set by

```math
J_{ab}
=
\{j:m_{aj}\neq m_{bj}\}.
```

Let

```math
s_{ab}=|J_{ab}|.
```

Suppose each feature is independently unavailable
with probability rho.

### Theorem 42.1 — Probability of Mask-Induced Equivalence

The probability that histories a and b become
observationally equivalent on the retained
feature set is

```math
P(m_{a,O}=m_{b,O})
=
\rho^{s_{ab}}.
```

The empty-product convention gives probability
one when s-ab equals zero.

### Proof

The two historical means are equal on the
retained feature set if and only if no
discriminatory coordinate is retained.

Equivalently,

```math
m_{a,O}=m_{b,O}
\iff
R_j=0
\quad
\text{for every }j\in J_{ab}.
```

Each discriminatory feature is unavailable
with probability rho.

By independence,

```math
P(
R_j=0
\text{ for every }j\in J_{ab}
)
=
\prod_{j\in J_{ab}}\rho.
```

Since the discriminatory set contains s-ab
coordinates,

```math
\prod_{j\in J_{ab}}\rho
=
\rho^{s_{ab}}.
```

**Q.E.D.**

### Corollary 42.1 — Retention of Structural Discriminatory Information

```math
P(m_{a,O}\neq m_{b,O})
=
1-\rho^{s_{ab}}.
```

### Corollary 42.2 — Feature-Specific Missingness

Under independent but unequal missingness
probabilities,

```math
P(m_{a,O}=m_{b,O})
=
\prod_{j\in J_{ab}}\rho_j.
```

### Example

Suppose two histories differ on exactly
three observable features.

If every feature is independently unavailable
with probability one-half, then

```math
P(m_{a,O}=m_{b,O})
=
\left(\frac{1}{2}\right)^3
=
\frac{1}{8}.
```

Thus the probability of losing every pairwise
discriminatory feature is 12.5 percent.

### Remark 42.1 — Structural Versus Practical Distinguishability

Retaining at least one feature with a different
expected value prevents exact observational
equivalence under the shared Gaussian model.

It does not guarantee reliable historical
classification.

The retained mean difference may be extremely
small relative to its measurement uncertainty.

That distinction is developed further in

[Practical Historical Distinguishability](10-distinguishability.md).

---

## 43. Probability of Losing All Supported Historical Information

Recall the informative feature set

```math
I=
\left\{
j:
\text{there exist }a,b\in S_\pi
\text{ with }m_{aj}\neq m_{bj}
\right\}.
```

Let

```math
s=|I|.
```

### Theorem 43.1 — Probability of Structural Prior-Only Inference

Under independent Bernoulli missingness with
probability rho,

```math
P(O\cap I=\varnothing)=\rho^s.
```

### Proof

The observed informative set is empty precisely
when every informative coordinate is unavailable.

Therefore,

```math
P(O\cap I=\varnothing)
=
P(R_j=0
\text{ for every }j\in I).
```

By independence,

```math
P(O\cap I=\varnothing)
=
\prod_{j\in I}\rho
=
\rho^s.
```

**Q.E.D.**

### Corollary 43.1 — Prior Recovery on Such Masks

For every mask satisfying

```math
O\cap I=\varnothing,
```

the measurement-only posterior equals the prior.

Consequently, under the specified MCAR mechanism,

```math
P(p(X_O)=\pi)\geq\rho^s.
```

### Remark 43.1 — Why the Final Relation Is an Inequality

The absence of all informative coordinates is
a sufficient condition for posterior recovery
of the prior.

Other configurations may also produce equal
supported likelihoods at particular observations.

Therefore, the structural mask probability is
a lower bound without an additional argument
about the probability of accidental likelihood
ties.

---

## 44. Complete Worked Multivariate Marginalisation Example

Consider three historical expected observation
vectors:

```math
m_1=(10,5)^\top,
```

```math
m_2=(10,10)^\top,
```

and

```math
m_3=(11,7)^\top.
```

Let the shared measurement standard deviations be

```math
\sigma=(1,2)^\top.
```

Choose historical priors

```math
\pi=(0.6,0.2,0.2)^\top.
```

Suppose the observed first feature equals ten
and the second feature is unavailable.

The observed-coordinate set is

```math
O=\{1\}.
```

The unavailable-coordinate set is

```math
U=\{2\}.
```

### 44.1 — Marginal Likelihoods

For history 1,

```math
L_1(10)
=
\frac{1}{\sqrt{2\pi}}.
```

For history 2,

```math
L_2(10)
=
\frac{1}{\sqrt{2\pi}}.
```

For history 3,

```math
L_3(10)
=
\frac{1}{\sqrt{2\pi}}e^{-1/2}.
```

### 44.2 — Posterior Normalisation

Cancelling the common Gaussian factor gives

```math
Z=
0.6+0.2+0.2e^{-1/2}.
```

Therefore,

```math
Z=0.8+0.2e^{-1/2}.
```

### 44.3 — Historical Posterior

```math
p_1=
\frac{0.6}
{0.8+0.2e^{-1/2}},
```

```math
p_2=
\frac{0.2}
{0.8+0.2e^{-1/2}},
```

and

```math
p_3=
\frac{0.2e^{-1/2}}
{0.8+0.2e^{-1/2}}.
```

Numerically,

```math
p\approx
(0.65125,0.21708,0.13167)^\top.
```

### 44.4 — Mask-Induced Historical Equivalence

Histories 1 and 2 have identical means on the
retained coordinate.

Consequently,

```math
\frac{p_1}{p_2}
=
\frac{\pi_1}{\pi_2}
=
3.
```

Their relative historical odds cannot be changed
by observing the first feature alone.

### 44.5 — Predictive Distribution of the Unavailable Feature

Under the fixed-mask or history-independent
MAR assumptions, the second feature has
predictive density

```math
f(x_2\mid x_1=10)
=
p_1\phi(x_2;5,4)
+
p_2\phi(x_2;10,4)
+
p_3\phi(x_2;7,4),
```

where phi denotes the univariate Gaussian density
with the specified mean and variance.

The predictive mean is

```math
\mathbb E[X_2\mid X_1=10]
=
5p_1+10p_2+7p_3.
```

Substituting the exact posterior expressions,

```math
\mathbb E[X_2\mid X_1=10]
=
\frac{5+1.4e^{-1/2}}
{0.8+0.2e^{-1/2}}.
```

Numerically,

```math
\mathbb E[X_2\mid X_1=10]
\approx6.34876.
```

The predictive variance satisfies

```math
\mathrm{Var}(X_2\mid X_1=10)
=
4+
\sum_{h=1}^{3}
p_h(m_{h2}-\bar m_2)^2.
```

This predictive distribution describes uncertainty
about the unavailable measurement.

It must not be interpreted as an additional
independently observed measurement.

---

## 45. Extension to Correlated Gaussian Measurements

**Status: Mathematical extension; not implemented
by RBIA v0.1.3.**

Suppose the complete covariance matrix is positive
definite but not necessarily diagonal.

Partition it according to observed and unavailable
coordinates:

```math
\Sigma=
\begin{pmatrix}
\Sigma_{OO}&\Sigma_{OU}\\
\Sigma_{UO}&\Sigma_{UU}
\end{pmatrix}.
```

Assume both coordinate blocks are nonempty.

### Theorem 45.1 — Marginal Gaussian Distribution with Correlated Errors

If

```math
X\mid H_h\sim\mathcal N_D(m_h,\Sigma),
```

then

```math
X_O\mid H_h
\sim
\mathcal N_{|O|}(m_{h,O},\Sigma_{OO}).
```

### Proof

The projection proof of Theorem 9.1 does not
require a diagonal complete covariance matrix.

Applying that proof gives

```math
\mathrm{Cov}(P_OX\mid H_h)
=
P_O\Sigma P_O^\top.
```

The selected principal covariance block is

```math
P_O\Sigma P_O^\top=\Sigma_{OO}.
```

The projected mean is m-h,O.

Therefore, the observed-coordinate distribution
has the stated Gaussian parameters.

**Q.E.D.**

### Corollary 45.1 — Correlated Observed-Data Likelihood

```math
L_h(x_O)
=
\frac{
\exp\left[
-\frac{1}{2}
(x_O-m_{h,O})^\top
\Sigma_{OO}^{-1}
(x_O-m_{h,O})
\right]
}{
(2\pi)^{|O|/2}
\det(\Sigma_{OO})^{1/2}
}.
```

### Remark 45.1 — Marginal Covariance Versus Conditional Covariance

The correct observed-data marginal covariance is
the principal covariance block Sigma-OO.

It is not generally obtained by selecting the
corresponding block of the complete precision
matrix and treating that block as the marginal
precision.

In general,

```math
(\Sigma^{-1})_{OO}
\neq
(\Sigma_{OO})^{-1}.
```

Using the incorrect block would generally change
the historical likelihood.

---

## 46. Conditional Gaussian Imputation with Correlated Errors

Continue with the general positive-definite
Gaussian covariance model of Section 45.

Define

```math
B=\Sigma_{UO}\Sigma_{OO}^{-1}.
```

### Theorem 46.1 — Conditional Gaussian Distribution

For a fixed historical hypothesis,

```math
X_U\mid X_O=x_O,H_h
\sim
\mathcal N_{|U|}
(\mu_{U\mid O,h},V_{U\mid O}),
```

where

```math
\mu_{U\mid O,h}
=
m_{h,U}
+
\Sigma_{UO}\Sigma_{OO}^{-1}
(x_O-m_{h,O})
```

and

```math
V_{U\mid O}
=
\Sigma_{UU}
-
\Sigma_{UO}\Sigma_{OO}^{-1}\Sigma_{OU}.
```

**Equation (19).**

### Proof

Define the residual random vector

```math
Y=
X_U-m_{h,U}
-
B(X_O-m_{h,O}).
```

Because Y is an affine transformation of jointly
Gaussian variables, the pair consisting of Y
and X-O is jointly Gaussian.

Its cross covariance is

```math
\mathrm{Cov}(Y,X_O\mid H_h)
=
\Sigma_{UO}-B\Sigma_{OO}.
```

Substituting the definition of B,

```math
B\Sigma_{OO}
=
\Sigma_{UO}
\Sigma_{OO}^{-1}
\Sigma_{OO}
=
\Sigma_{UO}.
```

Consequently,

```math
\mathrm{Cov}(Y,X_O\mid H_h)=0.
```

For jointly Gaussian variables, zero cross
covariance implies independence.

Therefore,

```math
Y\perp X_O\mid H.
```

The residual mean is zero.

Its covariance is

```math
\mathrm{Cov}(Y\mid H_h)
=
\Sigma_{UU}
-
B\Sigma_{OU}
-
\Sigma_{UO}B^\top
+
B\Sigma_{OO}B^\top.
```

Since the covariance blocks satisfy the
appropriate symmetry relations,

```math
B\Sigma_{OU}
=
\Sigma_{UO}\Sigma_{OO}^{-1}\Sigma_{OU}.
```

Similarly,

```math
\Sigma_{UO}B^\top
=
\Sigma_{UO}\Sigma_{OO}^{-1}\Sigma_{OU}
```

and

```math
B\Sigma_{OO}B^\top
=
\Sigma_{UO}\Sigma_{OO}^{-1}\Sigma_{OU}.
```

Combining the three terms gives

```math
\mathrm{Cov}(Y\mid H_h)
=
\Sigma_{UU}
-
\Sigma_{UO}\Sigma_{OO}^{-1}\Sigma_{OU}.
```

Rearranging the residual definition,

```math
X_U
=
m_{h,U}
+
B(X_O-m_{h,O})
+
Y.
```

Conditioning on the observed vector fixes
the first two terms.

The independent Gaussian residual retains
its zero mean and derived covariance.

This establishes the conditional Gaussian
distribution.

**Q.E.D.**

### Corollary 46.1 — Diagonal Covariance Special Case

Under diagonal covariance,

```math
\Sigma_{UO}=0.
```

Consequently,

```math
\mu_{U\mid O,h}=m_{h,U}
```

and

```math
V_{U\mid O}=\Sigma_{UU}.
```

The conditional unavailable-feature distribution
reduces to the independent-coordinate result
of Corollary 32.1.

### Remark 46.1 — Common-Feature Cancellation Under Correlation

A feature with identical expected values across
historical hypotheses need not be removable
under a general correlated covariance model.

Its realised value may provide information about
the residual errors of other features.

The coordinatewise common-feature cancellation
implemented by RBIA is justified by the current
diagonal Gaussian structure.

It must not be transferred automatically to a
full-covariance extension.

---

## 47. Row-Specific Observation Masks

Consider N modelled entities.

For row i, define

```math
O_i=\{j:x_{ij}\text{ is available}\}.
```

Its reduced Gaussian score for history h is

```math
\ell_{ih}
=
-\frac{1}{2}
\sum_{j\in O_i}
\left(
\frac{x_{ij}-m_{hj}}{\sigma_j}
\right)^2.
```

The corresponding posterior is

```math
p_{ih}
=
\frac{\pi_he^{\ell_{ih}}}
{\sum_g\pi_ge^{\ell_{ig}}}.
```

### Proposition 47.1 — Row-Specific Marginalisation

Each observation row may possess its own
observed-coordinate set.

No requirement exists that every entity have
the same availability pattern.

### Proof

The marginal likelihood is constructed using
the observed coordinates of the individual
entity.

Its Gaussian normalisation factor is

```math
C_{O_i}
=
(2\pi)^{-|O_i|/2}
\prod_{j\in O_i}\sigma_j^{-1}.
```

For a fixed row, this factor is shared across
all candidate historical hypotheses.

Consequently, it cancels separately within
that row's posterior calculation.

No common observation mask across rows is
required.

**Q.E.D.**

### Remark 47.1 — Comparability of Absolute Likelihoods

Rows with different observation masks may
have likelihood densities defined on spaces
of different dimensions.

Their absolute likelihood densities and raw
residual scores should not automatically be
compared as though they represented identical
measurement information.

### Remark 47.2 — Row-Level Independence

RBIA evaluates row-level historical posteriors.

It does not automatically combine multiple
incomplete rows as measurements of one shared
latent historical hypothesis.

Such evidence pooling requires an additional
probabilistic specification.

---

## 48. Numerical Representation of Missing Measurements

RBIA represents unavailable numerical measurements
using `np.nan`.

For a validated observation row, the available
feature mask is determined by the logical negation
of the NaN indicator.

The model additionally stores a Boolean vector
identifying informative coordinates.

The implemented likelihood mask corresponds to

```math
O_i'=O_i\cap I.
```

### 48.1 — Ordinary Residual Evaluation

The exact mathematical residual construction is

```math
r_{ihj}
=
\begin{cases}
\dfrac{x_{ij}-m_{hj}}{\sigma_j},
&j\in O_i',\\
0,
&j\notin O_i'.
\end{cases}
```

The reduced likelihood score is then

```math
\ell_{ih}
=
-\frac{1}{2}
\sum_{j=1}^{D}r_{ihj}^2.
```

### Proposition 48.1 — Masked Residual Equivalence

```math
\sum_{j=1}^{D}r_{ihj}^2
=
\sum_{j\in O_i'}
\left(
\frac{x_{ij}-m_{hj}}{\sigma_j}
\right)^2.
```

### Proof

Partition the complete feature index set
into the retained and excluded coordinates.

Then

```math
\sum_{j=1}^{D}r_{ihj}^2
=
\sum_{j\in O_i'}r_{ihj}^2
+
\sum_{j\notin O_i'}r_{ihj}^2.
```

By definition, every excluded residual is zero.

Consequently,

```math
\sum_{j\notin O_i'}r_{ihj}^2=0.
```

The retained residuals equal the standardised
observed differences.

Substituting establishes the stated identity.

**Q.E.D.**

### Remark 48.1 — Zero Residual Is Not Zero Imputation

Assigning a zero contribution to an excluded
residual is not equivalent to replacing the
missing observation value with zero.

The former removes the likelihood contribution.

The latter evaluates a historical residual
against an artificial numerical measurement.

These are mathematically different operations.

### 48.2 — Avoiding Invalid NaN Arithmetic

NaN values cannot safely be incorporated into
ordinary arithmetic sums.

A numerical implementation must avoid evaluating
unavailable coordinates as though they were
ordinary measurements.

RBIA uses a masked subtraction operation with
a zero-initialised output array.

This prevents excluded coordinates from producing
unwanted NaN residual contributions.

### 48.3 — Exact Rational Fallback

The exact rational likelihood fallback also
selects only coordinates satisfying both
availability and historical informativeness.

Its squared distances therefore correspond
to the same marginalised and common-feature
reduced mathematical likelihood.

The numerical fallback does not impute the
excluded coordinates.

### 48.4 — Input Validation

The representation of missing values as NaN
does not permit arbitrary invalid numerical inputs.

The public API requires valid real-valued
numerical arrays and rejects infinities.

Invalid model means or measurement standard
deviations are also rejected.

Masked-array inputs must be explicitly converted
according to the public API requirements.

See

[Public API and Numerical Constraints](../api.md).

---

## 49. Relationship to Synthetic Missingness Simulation

RBIA's public simulation function is

`simulate(model, n, seed=None, missing_rate=0.0)`.

The mathematical generating procedure is:

1. Draw a historical hypothesis from the supplied prior.
2. Generate Gaussian measurement noise.
3. Construct the corresponding complete observation.
4. Independently designate individual feature
   measurements as unavailable.

The complete measurement model is

```math
X_{ij}
=
m_{H^{(i)},j}
+
\sigma_jZ_{ij},
```

where the standard Gaussian draws are independent
under the specified generating model.

The intended availability mechanism is

```math
R_{ij}
\sim
\mathrm{Bernoulli}(1-\rho).
```

The mask is generated independently of the
historical labels and generated feature values.

### Proposition 49.1 — Synthetic Ignorability

Under the intended simulation mechanism,

```math
R\perp(H,X).
```

Consequently, the missingness mechanism is MCAR
and satisfies the ignorability result established
in Theorem 21.1.

### Boundary Case 49.1 — Zero Missingness

If

```math
\rho=0,
```

every feature remains available.

### Boundary Case 49.2 — Complete Missingness

If

```math
\rho=1,
```

every generated feature measurement is designated
unavailable.

The measurement-only posterior then recovers
the prior under the specified model.

The numerical result remains subject to ordinary
floating-point representation.

### Remark 49.1 — Simulation Limitations

Independent Bernoulli missingness provides a
controlled mathematical mechanism for testing
marginalised inference.

It does not reproduce every real-world
missingness process.

Successful inference under synthetic MCAR
conditions does not establish validity under:

- History-dependent missingness.
- Measurement censoring.
- Selection bias.
- Nonrandom instrument failure.
- Missingness depending on unavailable values.
- Correlated observation errors.
- Incorrect historical mean specifications.

The simulation also uses finite-precision
probabilities and pseudorandom numerical
generation.

The complete generative theory is developed in

[Generative Simulation](13-simulation.md).

---

## 50. Relationship to Implementation and Verification

The current RBIA implementation includes the
following mathematical operations:

| Mathematical operation | Implementation status |
|---|---|
| NaN-based availability identification | Implemented |
| Row-specific observation masks | Implemented |
| Gaussian observed-coordinate marginalisation | Implemented |
| Empty-observation prior recovery | Implemented |
| Zero-prior historical exclusion | Implemented |
| Single-supported-history shortcut | Implemented |
| Exact common-feature exclusion | Implemented |
| Masked ordinary residual calculation | Implemented |
| Masked exact rational likelihood fallback | Implemented |
| Independent synthetic feature missingness | Implemented |
| Missingness mechanism estimation | Not implemented |
| History-dependent mask likelihoods | Not implemented |
| MNAR likelihood integration | Not implemented |
| Censored Gaussian likelihoods | Not implemented |
| Posterior predictive imputation | Not implemented |
| Full-covariance Gaussian marginalisation | Not implemented |
| Automatic selection-bias correction | Not implemented |

### 50.1 — Relevant Source Files

- [Historical inference implementation](../../src/rbia/inference.py)
- [Numerical input validation](../../src/rbia/_validation.py)
- [Generative simulation](../../src/rbia/simulation.py)
- [Inference verification tests](../../tests/test_inference.py)
- [Simulation verification tests](../../tests/test_simulation.py)
- [Public API](../api.md)
- [Verification report](../verification.md)

### 50.2 — Mathematical Verification Targets

Important implementation verification properties
include:

- Agreement with independent scalar Bayesian calculations
  when feature measurements are unavailable.
- Recovery of the prior when all measurements are missing.
- Agreement between marginalisation and removing the
  corresponding feature from the model.
- Preservation of prior odds for histories that are
  equivalent on the retained coordinates.
- Exclusion of unavailable extreme-value coordinates
  from residual calculations.
- Deterministic posterior recovery when only one
  historical hypothesis is supported.
- Consistency across batching arrangements and feature
  permutations within numerical precision.

These verification targets test the specified
measurement-only inference procedure.

They do not establish that arbitrary empirical
missingness mechanisms are ignorable.

---

## 51. Mathematical Boundary Conditions

| Condition | Exact mathematical consequence |
|---|---|
| Every feature observed | Complete Gaussian measurement likelihood |
| Some features unavailable | Marginal likelihood over retained coordinates |
| Every feature unavailable | Unit measurement likelihood |
| Empty mask with ignorable missingness | Posterior equals prior |
| Empty mask with informative missingness | Posterior may differ from prior |
| Missing observation represented by NaN | Measurement contribution excluded |
| Missing observation replaced by zero | Artificial numerical measurement introduced |
| Identical observed means | Equal measurement likelihoods |
| All informative features unavailable | Measurement-only posterior equals prior |
| MCAR mechanism | Missingness factor cancels |
| History-independent observed-data MAR | Missingness factor cancels at a fixed realised observation |
| History-dependent MAR conditional on history | Missingness may remain informative |
| Dependence on unavailable measurements | General missingness integral may be required |
| Mask impossible under a supported history | Missingness-aware posterior for that history may equal zero |
| Mask impossible under every supported history | Missingness-aware density-ratio posterior undefined |
| Positive-definite correlated covariance | Marginal covariance is the observed principal block |
| Additional correctly modelled measurements | Expected optimal risk cannot increase |
| Independent missingness probability equal to zero | All generated measurements retained |
| Independent missingness probability equal to one | All generated measurements unavailable |

These boundary conditions refer to the mathematical
model and the assumptions stated in their respective
proofs.

---

## 52. Summary of Principal Mathematical Results

### 52.1 — General Marginalisation

```math
L_h(x_O)
=
\int_{\mathbb R^{|U|}}
f_h(x_O,x_U)\,dx_U.
```

### 52.2 — Conditional Independence Factorisation

```math
L_h(x_O)
=
\prod_{j\in O}f_{hj}(x_j).
```

### 52.3 — Observed Gaussian Residual

```math
q_{h,O}
=
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
```

### 52.4 — Measurement-Only Bayesian Inversion

```math
p_h(x_O)
=
\frac{\pi_he^{-q_{h,O}/2}}
{\sum_g\pi_ge^{-q_{g,O}/2}}.
```

### 52.5 — Complete Missingness

Under ignorable missingness,

```math
p_h(x_\varnothing)=\pi_h.
```

### 52.6 — Joint Observed-Pattern Likelihood

```math
G_h(r,x_O)
=
\int
f_h(x_O,x_U)
\kappa_h(r\mid x_O,x_U)\,dx_U.
```

### 52.7 — Missingness Factorisation

```math
G_h(r,x_O)
=
L_h(x_O)\eta_h(r,x_O).
```

### 52.8 — Missingness-Aware Posterior

```math
p_h^\ast(r,x_O)
=
\frac{
\pi_hL_h(x_O)\eta_h(r,x_O)
}{
\sum_g\pi_gL_g(x_O)\eta_g(r,x_O)
}.
```

### 52.9 — Necessary and Sufficient Ignorability Condition

For positive joint evidence, the measurement-only
and missingness-aware posteriors coincide exactly
if and only if

```math
\eta_h(r,x_O)=\eta>0
\qquad
\text{for all }h\in S_\pi.
```

### 52.10 — Pattern-Conditional Historical Prior

```math
\pi_h^{(r)}
=
\frac{
\pi_hP(R=r\mid H_h)
}{
\sum_g\pi_gP(R=r\mid H_g)
}.
```

### 52.11 — Posterior Predictive Mean

Under the specified predictive assumptions,

```math
\mathbb E[X_U\mid x_O]
=
\sum_hp_h(x_O)m_{h,U}.
```

### 52.12 — Posterior Predictive Covariance

```math
\mathrm{Cov}(X_U\mid x_O)
=
\Sigma_U+
\sum_hp_h
(m_{h,U}-\bar m_U)
(m_{h,U}-\bar m_U)^\top.
```

### 52.13 — Marginal Posterior Coherence

For nested fixed observed-coordinate sets,

```math
\mathbb E[p_h^{(2)}\mid X_{O_1}]
=
p_h^{(1)}.
```

### 52.14 — Expected Entropy Monotonicity

```math
\mathbb E[
\mathsf H(p^{(2)})
\mid X_{O_1}
]
\leq
\mathsf H(p^{(1)}).
```

### 52.15 — Expected Mahalanobis Separation Under Missingness

```math
\mathbb E_R[d_{ab,R}^2]
=
(1-\rho)d_{ab}^2.
```

### 52.16 — Probability of Complete Missingness

Under independent Bernoulli feature missingness,

```math
P(N_O=0)=\rho^D.
```

### 52.17 — Probability of Losing Every Pairwise Discriminatory Feature

```math
P(m_{a,O}=m_{b,O})
=
\rho^{s_{ab}}.
```

Each mathematical result is conditional on the
assumptions established in its corresponding
section.

---

## 53. Mathematical and Statistical Limitations

The missing-data treatment implemented by RBIA
does not independently establish:

- That unavailable observations are MCAR.
- That real-world missingness is ignorable.
- That missingness is independent of latent history.
- That unavailable measurements can be recovered exactly.
- That censored values should be treated as ordinary
  missing measurements.
- That complete-case subsets are representative.
- That missingness probabilities are known.
- That missingness mechanisms are identifiable from
  available observations alone.
- That posterior predictive means are actual measurements.
- That removing features always worsens realised
  historical classification.
- That additional measurements always improve empirical
  performance under misspecification.
- That structural distinguishability guarantees reliable
  historical reconstruction.
- That all numerical posterior calculations are
  universally correctly rounded.

A correct marginalisation of the measurement likelihood
does not compensate for an omitted informative
missingness mechanism.

Similarly, a mathematically valid missingness model
does not independently establish that its assumptions
describe a particular empirical system.

---

## 54. Conclusion

The mathematical treatment of unavailable observations
in RBIA follows from marginal probability theory.

The complete measurement likelihood is integrated
over unavailable coordinates:

```math
L_h(x_O)
=
\int_{\mathbb R^{|U|}}
f_h(x_O,x_U)\,dx_U.
```

Under conditional Gaussian feature independence,
the unavailable-coordinate integrals equal one.

Consequently,

```math
L_h(x_O)=\prod_{j\in O}f_{hj}(x_j).
```

The resulting reduced Gaussian likelihood uses
only the available coordinates:

```math
\ell_{h,O}
=
-\frac{1}{2}
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
```

Unavailable measurements are marginalised rather
than replaced by artificial numerical observations.

However, the general mathematical treatment of
random missingness requires the joint likelihood

```math
G_h(r,x_O)
=
\int
f_h(x_O,x_U)
\kappa_h(r\mid x_O,x_U)\,dx_U.
```

This likelihood can be decomposed as

```math
G_h(r,x_O)
=
L_h(x_O)\eta_h(r,x_O).
```

The current measurement-only inference is
equivalent to missingness-aware inference precisely
when the marginalised missingness factor is
strictly positive and common across all supported
historical hypotheses.

The mathematical analysis has established:

- Validity of observed-coordinate marginalisation.
- Gaussian likelihood reduction.
- Complete absence of measured evidence.
- Exact recovery of the prior under appropriate assumptions.
- Common-feature cancellation.
- Missingness-induced historical equivalence.
- Joint measurement and missingness likelihoods.
- Necessary and sufficient ignorability conditions.
- MCAR and history-independent MAR results.
- Informative missingness and censoring limitations.
- Selection-induced historical distribution changes.
- The distinction between marginalisation and imputation.
- Predictive distributions for unavailable measurements.
- Expected information and decision-risk relationships.
- Independent Bernoulli missingness properties.
- Expected Mahalanobis separation reduction.
- Mathematical foundations for correlated Gaussian extensions.

The treatment establishes the validity of the
specified missing-data inference under its assumptions.

It does not establish that every missingness mechanism
encountered in a real historical system is ignorable.

The mathematical validity of marginal probability
theory must remain distinct from the empirical
validity of the missingness assumptions.

Established statistical and mathematical results
are applied to the RBIA framework without claiming
independent novelty for those results.

---

## Mathematical References

The mathematical disciplines underlying this
document include:

- Probability density marginalisation.
- Conditional probability distributions.
- Multivariate Gaussian probability theory.
- Conditional independence.
- Missing-data mechanisms.
- Censoring and truncation.
- Selection bias.
- Bayesian predictive distributions.
- Conditional expectation.
- Conditional covariance.
- Schur complements.
- Information theory.
- Statistical decision theory.
- Bernoulli and binomial probability distributions.

Suggested references:

- Donald B. Rubin,
  Inference and Missing Data,
  Biometrika, 1976.

- Roderick J. A. Little and Donald B. Rubin,
  Statistical Analysis with Missing Data.

- Stef van Buuren,
  Flexible Imputation of Missing Data.

- George Casella and Roger L. Berger,
  Statistical Inference.

- T. W. Anderson,
  An Introduction to Multivariate Statistical Analysis.

- James O. Berger,
  Statistical Decision Theory and Bayesian Analysis.

- Thomas M. Cover and Joy A. Thomas,
  Elements of Information Theory.

- Andrew Gelman and colleagues,
  Bayesian Data Analysis.

Established results from these mathematical subjects
are applied to the explicitly specified historical
inverse problem formulated by RBIA.

---

## Navigation

- [Return to Mathematical Foundations — Section 8](../theory.md#8-missing-data-marginalisation)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 07 — Posterior Odds and Decision Theory](07-decision-theory.md)
- [Next: 09 — Observational Equivalence and Structural Identifiability](09-identifiability.md)
