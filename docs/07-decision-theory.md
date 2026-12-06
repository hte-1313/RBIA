
# 07 — Posterior Odds, Decision Geometry and Bayesian Decision Theory

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 7](../theory.md#7-posterior-odds-and-decision-geometry)
- [Mathematical proof index](README.md)
- [Previous: Bayesian posterior inversion](06-bayes.md)
- [Next: Missing-data marginalisation](08-missing-data.md)

---

## 1. Purpose and Mathematical Scope

This document establishes the mathematical relationship
between posterior historical probabilities and optimal
decisions under the Reverse Bayesian Imprinting Analysis
framework.

The preceding mathematical documents established the
historical forward operator, Gaussian observation model
and finite Bayesian inverse.

The present document develops the decision-theoretic
consequences of that inverse construction.

The mathematical development includes:

- Posterior probability ratios.
- Prior odds and posterior odds.
- Pairwise Bayes factors.
- Logarithmic likelihood-ratio transformations.
- Affine posterior log-odds.
- Pairwise decision hyperplanes.
- Multiclass decision regions.
- Convex polyhedral classification geometry.
- Noise-weighted Voronoi and power diagrams.
- Binary logistic posterior representations.
- Multiclass softmax representations.
- Conditional expected loss.
- Bayesian optimal decision rules.
- Maximum a posteriori estimation.
- Maximum likelihood estimation.
- Expected classification accuracy.
- Minimum achievable classification risk.
- General asymmetric loss matrices.
- Binary cost-sensitive decision thresholds.
- Event-presence decisions.
- Posterior mean estimation.
- Posterior median estimation.
- Posterior quantile estimation.
- Posterior mode estimation.
- Discrete candidate-age constraints.
- Multivariate historical estimation.
- Posterior credible sets.
- Decisions with abstention.
- Value of additional information.
- Posterior perturbation and decision stability.
- Statistical decision-making limitations.

The results concern exact mathematical arithmetic under
the explicitly specified historical observation model.

RBIA v0.1.3 implements posterior probability evaluation.

The decision rules, loss functions, credible sets and
estimation procedures developed in this document are
derived mathematical consequences of those probabilities.

They are not additional public functions implemented
by the current RBIA library.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| H | Latent historical random variable |
| Hₕ | Candidate historical hypothesis h |
| O | Observed-feature index set |
| xₒ | Observed feature vector |
| mₕ,ₒ | Projected historical mean |
| Σₒ | Shared observed-coordinate covariance |
| Q | Inverse observed-coordinate covariance |
| πₕ | Prior probability of history h |
| pₕ | Posterior probability of history h |
| Sπ | Positive prior support |
| Lₕ | Conditional historical likelihood |
| qₕ | Squared standardised residual distance |
| ℓₕ | Reduced Gaussian log-likelihood |
| Bₐᵦ | Bayes factor comparing histories a and b |
| rₐᵦ | Posterior log-odds |
| z | Whitened observation vector |
| νₕ | Whitened historical mean |
| A | Decision action space |
| a | Selected decision action |
| L(a,h) | Loss of action a when history h is true |
| R(a given xₒ) | Conditional expected loss |
| δ | Decision rule |
| tₕ | Candidate historical age |
| Φ | Standard Gaussian cumulative distribution function |
| F | Posterior cumulative distribution function |
| τ | Posterior quantile level |
| α | Credible-set error probability |

The loss function and likelihood are distinct
mathematical objects.

Conditional observation likelihoods are denoted by Lₕ.

Decision losses are denoted by the mathematical
symbol used for loss in the subsequent equations.

The decision action space must not be confused with
the event signature matrix A introduced in the
forward-operator documents.

Natural logarithms are used throughout.

All vectors are treated as column vectors unless
explicitly stated otherwise.

---

## 3. Fundamental Posterior Construction

Let the historical hypothesis space be

```math
\mathcal H=\{H_1,\ldots,H_K\},
\qquad K\geq1.
```

The prior distribution satisfies

```math
\pi_h\geq0,
\qquad
\sum_{h=1}^{K}\pi_h=1.
```

Define the positive prior support by

```math
S_\pi=\{h:\pi_h>0\}.
```

Under the shared diagonal Gaussian observation model,
the squared standardised residual distance is

```math
q_h(x_O)=
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
```

The conditional observation likelihood is

```math
L_h(x_O)=C_Oe^{-q_h(x_O)/2},
```

where

```math
C_O=(2\pi)^{-|O|/2}
\prod_{j\in O}\sigma_j^{-1}.
```

The Bayesian posterior is

```math
p_h(x_O)=
\frac{\pi_hL_h(x_O)}
{\sum_{g=1}^{K}\pi_gL_g(x_O)}.
```

Cancelling the shared Gaussian normalisation factor gives

```math
p_h(x_O)=
\frac{\pi_he^{-q_h(x_O)/2}}
{\sum_{g=1}^{K}\pi_ge^{-q_g(x_O)/2}}.
```

**Equation (1).**

The existence, normalisation and support preservation
of this posterior were established in

[Bayesian Posterior Inversion](06-bayes.md).

In particular,

```math
p_h(x_O)>0\iff\pi_h>0.
```

Consequently, posterior odds and their logarithms
are well-defined between positively supported histories.

Unless otherwise stated, decision geometry is developed
for a fixed nonempty observation mask.

The empty observation mask is treated separately.

---

## 4. Posterior Odds Factorisation

### Definition 4.1 — Prior Odds

For two supported historical hypotheses, define

```math
\mathrm{Odds}_{ab}^{\mathrm{prior}}
=
\frac{\pi_a}{\pi_b}.
```

### Definition 4.2 — Posterior Odds

Define

```math
\mathrm{Odds}_{ab}^{\mathrm{post}}(x_O)
=
\frac{p_a(x_O)}{p_b(x_O)}.
```

### Definition 4.3 — Pairwise Bayes Factor

Define

```math
B_{ab}(x_O)=
\frac{L_a(x_O)}{L_b(x_O)}.
```

Since every Gaussian likelihood is strictly positive
for finite observations, this ratio is well-defined.

### Theorem 4.1 — Posterior Odds Decomposition

The posterior odds satisfy

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}B_{ab}(x_O).
```

**Equation (2).**

### Proof

By Bayes' theorem,

```math
p_a(x_O)=
\frac{\pi_aL_a(x_O)}
{\sum_g\pi_gL_g(x_O)}
```

and

```math
p_b(x_O)=
\frac{\pi_bL_b(x_O)}
{\sum_g\pi_gL_g(x_O)}.
```

Taking their ratio,

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{
\pi_aL_a(x_O)/\sum_g\pi_gL_g(x_O)
}{
\pi_bL_b(x_O)/\sum_g\pi_gL_g(x_O)
}.
```

The common strictly positive posterior normalisation
factor cancels.

Therefore,

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_aL_a(x_O)}
{\pi_bL_b(x_O)}.
```

Separating the prior and likelihood contributions,

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}
\frac{L_a(x_O)}{L_b(x_O)}.
```

By the definition of the Bayes factor,

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}B_{ab}(x_O).
```

**Q.E.D.**

### Corollary 4.1 — Reciprocal Bayes Factors

```math
B_{ba}(x_O)=\frac{1}{B_{ab}(x_O)}.
```

### Corollary 4.2 — Transitivity of Bayes Factors

For three candidate histories,

```math
B_{ab}(x_O)B_{bc}(x_O)=B_{ac}(x_O).
```

### Proof

Direct substitution gives

```math
\frac{L_a}{L_b}
\frac{L_b}{L_c}
=
\frac{L_a}{L_c}.
```

The strictly positive intermediate likelihood cancels.

**Q.E.D.**

### Remark 4.1 — Interpretation of Bayes Factors

A Bayes factor compares the conditional observation
densities of two specified hypotheses.

It does not incorporate their prior odds.

In the current finite RBIA model, each historical
hypothesis has a supplied conditional likelihood.

If a hypothetical extension contains uncertain
within-history parameters, a model-level Bayes factor
may require integrating those parameters out.

---

## 5. Gaussian Bayes Factor

### Theorem 5.1

Under the shared diagonal Gaussian observation model,

```math
B_{ab}(x_O)
=
\exp\left(\frac{q_b-q_a}{2}\right).
```

### Proof

The conditional likelihoods are

```math
L_a=C_Oe^{-q_a/2}
```

and

```math
L_b=C_Oe^{-q_b/2}.
```

Taking their ratio gives

```math
B_{ab}
=
\frac{C_Oe^{-q_a/2}}
{C_Oe^{-q_b/2}}.
```

Cancelling the common positive factor,

```math
B_{ab}
=
\frac{e^{-q_a/2}}{e^{-q_b/2}}.
```

Using the exponential quotient identity,

```math
B_{ab}
=
e^{-q_a/2+q_b/2}.
```

Therefore,

```math
B_{ab}
=
\exp\left(\frac{q_b-q_a}{2}\right).
```

**Q.E.D.**

### Corollary 5.1 — Posterior Odds in Residual Form

```math
\frac{p_a}{p_b}
=
\frac{\pi_a}{\pi_b}
\exp\left(\frac{q_b-q_a}{2}\right).
```

**Equation (3).**

### Corollary 5.2 — Direction of Observational Evidence

```math
B_{ab}>1\iff q_a<q_b.
```

Similarly,

```math
B_{ab}=1\iff q_a=q_b
```

and

```math
B_{ab}<1\iff q_a>q_b.
```

These comparisons describe the direction of likelihood
evidence independently of prior preference.

---

## 6. Logarithmic Posterior Odds

### Definition 6.1

For supported histories, define

```math
r_{ab}(x_O)
=
\log\frac{p_a(x_O)}{p_b(x_O)}.
```

### Theorem 6.1 — Additive Log-Odds Representation

```math
r_{ab}(x_O)
=
\log\frac{\pi_a}{\pi_b}
+
\log B_{ab}(x_O).
```

### Proof

Taking the natural logarithm of Equation (2),

```math
\log\frac{p_a}{p_b}
=
\log\left(
\frac{\pi_a}{\pi_b}B_{ab}
\right).
```

All factors are strictly positive.

The logarithm of a product therefore equals the sum
of the logarithms:

```math
\log\frac{p_a}{p_b}
=
\log\frac{\pi_a}{\pi_b}
+
\log B_{ab}.
```

**Q.E.D.**

### Corollary 6.1 — Gaussian Posterior Log-Odds

Using Theorem 5.1,

```math
r_{ab}(x_O)
=
\log\frac{\pi_a}{\pi_b}
+
\frac{q_b-q_a}{2}.
```

**Equation (4).**

### Corollary 6.2 — Antisymmetry

```math
r_{ba}=-r_{ab}.
```

### Corollary 6.3 — Additive Consistency

For three supported histories,

```math
r_{ab}+r_{bc}=r_{ac}.
```

### Proof

By logarithmic identities,

```math
\log\frac{p_a}{p_b}
+
\log\frac{p_b}{p_c}
=
\log\left(
\frac{p_a}{p_b}
\frac{p_b}{p_c}
\right).
```

Cancelling the intermediate probability,

```math
r_{ab}+r_{bc}
=
\log\frac{p_a}{p_c}
=
r_{ac}.
```

**Q.E.D.**

### Mathematical Interpretation

The logarithmic representation separates historical
preference into two additive quantities:

- The prior log-odds.
- The observed log-likelihood contrast.

This representation is fundamental to the classification
geometry and numerical transformations developed throughout
the RBIA mathematical specification.

---

## 7. Affine Transformation of Gaussian Posterior Log-Odds

For a nonempty observation mask, define

```math
x=x_O,
\qquad
\mu_h=m_{h,O},
\qquad
Q=\Sigma_O^{-1}.
```

The covariance is symmetric and positive definite.

Consequently, its inverse is also symmetric and
positive definite.

### Theorem 7.1 — Affine Posterior Log-Odds

The posterior log-odds satisfy

```math
r_{ab}(x)
=
\log\frac{\pi_a}{\pi_b}
+
(\mu_a-\mu_b)^\top Q
\left(
x-\frac{\mu_a+\mu_b}{2}
\right).
```

**Equation (5).**

### Proof

The squared residual distances are

```math
q_a=(x-\mu_a)^\top Q(x-\mu_a)
```

and

```math
q_b=(x-\mu_b)^\top Q(x-\mu_b).
```

Expand the first quadratic form:

```math
q_a
=
x^\top Qx
-
x^\top Q\mu_a
-
\mu_a^\top Qx
+
\mu_a^\top Q\mu_a.
```

Because Q is symmetric,

```math
x^\top Q\mu_a=\mu_a^\top Qx.
```

Therefore,

```math
q_a
=
x^\top Qx
-
2\mu_a^\top Qx
+
\mu_a^\top Q\mu_a.
```

Similarly,

```math
q_b
=
x^\top Qx
-
2\mu_b^\top Qx
+
\mu_b^\top Q\mu_b.
```

Subtracting the two quadratic forms,

```math
q_b-q_a
=
2(\mu_a-\mu_b)^\top Qx
+
\mu_b^\top Q\mu_b
-
\mu_a^\top Q\mu_a.
```

Observe that

```math
(\mu_a-\mu_b)^\top Q(\mu_a+\mu_b)
=
\mu_a^\top Q\mu_a
-
\mu_b^\top Q\mu_b.
```

The mixed terms cancel because Q is symmetric.

Consequently,

```math
q_b-q_a
=
2(\mu_a-\mu_b)^\top Qx
-
(\mu_a-\mu_b)^\top Q(\mu_a+\mu_b).
```

Factoring,

```math
\frac{q_b-q_a}{2}
=
(\mu_a-\mu_b)^\top Q
\left(
x-\frac{\mu_a+\mu_b}{2}
\right).
```

Substituting into Equation (4) gives

```math
r_{ab}(x)
=
\log\frac{\pi_a}{\pi_b}
+
(\mu_a-\mu_b)^\top Q
\left(
x-\frac{\mu_a+\mu_b}{2}
\right).
```

**Q.E.D.**

### Corollary 7.1 — Affine Coefficient Representation

Define

```math
\beta_{ab}=Q(\mu_a-\mu_b)
```

and

```math
c_{ab}
=
\log\frac{\pi_a}{\pi_b}
-
\frac{1}{2}
\left(
\mu_a^\top Q\mu_a
-
\mu_b^\top Q\mu_b
\right).
```

Then

```math
r_{ab}(x)=\beta_{ab}^\top x+c_{ab}.
```

**Equation (6).**

The posterior log-odds are affine functions
of the observed feature coordinates.

### Corollary 7.2 — Constant Log-Odds Gradient

```math
\nabla_xr_{ab}(x)=Q(\mu_a-\mu_b).
```

### Proof

Differentiate Equation (6) with respect to x.

The derivative of the affine constant is zero.

The gradient of the linear term is its coefficient
vector.

Therefore,

```math
\nabla_xr_{ab}(x)=\beta_{ab}.
```

Substituting the definition of the coefficient
establishes the result.

**Q.E.D.**

### Corollary 7.3 — Zero Log-Odds Hessian

```math
\nabla_x^2r_{ab}(x)=0.
```

The log-odds are affine, so all second derivatives
with respect to the observed coordinates vanish.

The posterior probabilities themselves are generally
nonlinear functions of those coordinates.

---

## 8. Pairwise Decision Hyperplanes

### Definition 8.1 — Pairwise Equal-Posterior Set

Define

```math
\mathcal D_{ab}
=
\{x:p_a(x)=p_b(x)\}.
```

### Theorem 8.1 — Pairwise Decision Boundary

If the observed historical means differ, the
equal-posterior set is the affine hyperplane

```math
(\mu_a-\mu_b)^\top Q
\left(
x-\frac{\mu_a+\mu_b}{2}
\right)
=
-\log\frac{\pi_a}{\pi_b}.
```

**Equation (7).**

### Proof

For supported histories,

```math
p_a=p_b
\iff
\frac{p_a}{p_b}=1.
```

Taking logarithms,

```math
\frac{p_a}{p_b}=1
\iff
r_{ab}(x)=0.
```

By Theorem 7.1,

```math
r_{ab}(x)
=
\log\frac{\pi_a}{\pi_b}
+
(\mu_a-\mu_b)^\top Q
\left(
x-\frac{\mu_a+\mu_b}{2}
\right).
```

Setting this expression equal to zero gives
Equation (7).

Since the means differ,

```math
\mu_a-\mu_b\neq0.
```

Since Q is invertible,

```math
Q(\mu_a-\mu_b)\neq0.
```

The boundary is therefore the solution set of
one nontrivial affine equation.

Such a solution set is an affine hyperplane.

**Q.E.D.**

### Corollary 8.1 — Pairwise Preference Regions

The region in which history a is at least as probable
as history b satisfies

```math
p_a(x)\geq p_b(x)
\iff
\beta_{ab}^\top x+c_{ab}\geq0.
```

Similarly,

```math
p_a(x)>p_b(x)
\iff
\beta_{ab}^\top x+c_{ab}>0.
```

The weak preference region is a closed half-space.

The strict preference region is an open half-space.

### Corollary 8.2 — Equal-Prior Midpoint Boundary

If

```math
\pi_a=\pi_b,
```

then

```math
\log\frac{\pi_a}{\pi_b}=0.
```

The decision boundary becomes

```math
(\mu_a-\mu_b)^\top Q
\left(
x-\frac{\mu_a+\mu_b}{2}
\right)=0.
```

It therefore passes through the midpoint

```math
x_{\mathrm{mid}}
=
\frac{\mu_a+\mu_b}{2}.
```

### Remark 8.1 — Pairwise Boundary Versus Multiclass Boundary

An equal-posterior hyperplane between histories a and b
need not form an active multiclass classification boundary.

A third history may possess greater posterior probability
than both histories along part or all of that hyperplane.

The complete multiclass geometry requires simultaneous
comparison against every supported candidate.

---

## 9. Degenerate Pairwise Decision Geometry

### Theorem 9.1 — Identical Observed Historical Means

Suppose

```math
\mu_a=\mu_b.
```

Then

```math
r_{ab}(x)=\log\frac{\pi_a}{\pi_b}
```

for every possible observation.

### Proof

Substitute identical historical means into Equation (5).

The difference vector becomes zero:

```math
\mu_a-\mu_b=0.
```

Consequently, the observation-dependent term vanishes.

Therefore,

```math
r_{ab}(x)=\log\frac{\pi_a}{\pi_b}.
```

**Q.E.D.**

### Corollary 9.1 — Equal Means and Equal Priors

If

```math
\mu_a=\mu_b,
\qquad
\pi_a=\pi_b,
```

then

```math
p_a(x)=p_b(x)
```

for every observation.

The equal-posterior set is the complete observed
feature space.

### Corollary 9.2 — Equal Means and Unequal Priors

If

```math
\mu_a=\mu_b,
\qquad
\pi_a>\pi_b,
```

then

```math
p_a(x)>p_b(x)
```

for every observation.

In this case, the equal-posterior set is empty.

### Mathematical Interpretation

When two histories have identical observed means,
observations cannot alter their relative preference.

Their posterior ordering is entirely determined
by their prior ordering.

No decision hyperplane can separate them on the
basis of historical evidence.

The complete structural equivalence theory is
developed in

[Observational Equivalence and Structural Identifiability](09-identifiability.md).

---

## 10. Noise-Weighted Decision Geometry

Define the whitening transformation by

```math
z=\Sigma_O^{-1/2}x_O.
```

Define the whitened historical means by

```math
\nu_h=\Sigma_O^{-1/2}m_{h,O}.
```

The squared residual distance becomes

```math
q_h=\|z-\nu_h\|_2^2.
```

### Theorem 10.1 — Whitened Posterior Log-Odds

```math
r_{ab}(z)
=
\log\frac{\pi_a}{\pi_b}
+
(\nu_a-\nu_b)^\top
\left(
z-\frac{\nu_a+\nu_b}{2}
\right).
```

### Proof

In Equation (5), substitute

```math
Q=\Sigma_O^{-1}.
```

Factor the inverse covariance as

```math
Q=
\Sigma_O^{-1/2}\Sigma_O^{-1/2}.
```

Because the inverse covariance square root is symmetric,

```math
(\mu_a-\mu_b)^\top Q
=
[\Sigma_O^{-1/2}(\mu_a-\mu_b)]^\top
\Sigma_O^{-1/2}.
```

The first transformed factor is

```math
\Sigma_O^{-1/2}(\mu_a-\mu_b)
=
\nu_a-\nu_b.
```

The second transformed factor is

```math
\Sigma_O^{-1/2}
\left(
x-\frac{\mu_a+\mu_b}{2}
\right)
=
z-\frac{\nu_a+\nu_b}{2}.
```

Substitution establishes the result.

**Q.E.D.**

### Corollary 10.1 — Orthogonal Boundary Direction

In whitened coordinates, the decision hyperplane has
normal vector

```math
\nu_a-\nu_b.
```

For distinct whitened means, it is orthogonal to
the line joining those means.

---

## 11. Prior-Induced Displacement of the Decision Boundary

Suppose

```math
\nu_a\neq\nu_b.
```

Define the Mahalanobis separation

```math
d_{ab}=\|\nu_a-\nu_b\|_2.
```

Define the midpoint

```math
z_0=\frac{\nu_a+\nu_b}{2}
```

and the unit normal vector

```math
u_{ab}
=
\frac{\nu_a-\nu_b}{d_{ab}}.
```

### Theorem 11.1 — Signed Boundary Displacement

The pairwise decision boundary satisfies

```math
u_{ab}^\top(z-z_0)
=
-\frac{1}{d_{ab}}
\log\frac{\pi_a}{\pi_b}.
```

**Equation (8).**

### Proof

The whitened decision boundary is

```math
(\nu_a-\nu_b)^\top(z-z_0)
=
-\log\frac{\pi_a}{\pi_b}.
```

Since the means differ,

```math
d_{ab}>0.
```

Using the unit normal definition,

```math
\nu_a-\nu_b=d_{ab}u_{ab}.
```

Substituting,

```math
d_{ab}u_{ab}^\top(z-z_0)
=
-\log\frac{\pi_a}{\pi_b}.
```

Dividing by the strictly positive separation gives

```math
u_{ab}^\top(z-z_0)
=
-\frac{\log(\pi_a/\pi_b)}{d_{ab}}.
```

**Q.E.D.**

### Corollary 11.1 — Boundary Displacement Magnitude

The perpendicular distance from the equal-prior
midpoint hyperplane to the actual pairwise
decision hyperplane is

```math
\frac{|\log(\pi_a/\pi_b)|}{d_{ab}}.
```

### Corollary 11.2 — Direction of Prior Preference

If

```math
\pi_a>\pi_b,
```

then

```math
\log\frac{\pi_a}{\pi_b}>0.
```

The signed displacement is negative along the
normal directed from history b towards history a.

Consequently, the boundary moves towards the side
containing the less probable historical mean,
and possibly beyond that mean.

This enlarges the pairwise preference region of
history a.

### Remark 11.1 — Weakly Separated Histories

For fixed unequal prior odds, the displacement
magnitude increases as the Mahalanobis separation
decreases.

This establishes a quantitative relationship between
weak observational separation and prior influence.

The limit of zero separation must be treated through
the degenerate case in Section 9 rather than by
dividing by zero.

---

## 12. Multiclass Gaussian Discriminant Scores

For supported histories, define

```math
g_h(x)
=
\log\pi_h
-
\frac{1}{2}q_h(x).
```

Expanding the quadratic form,

```math
g_h(x)
=
\log\pi_h
-
\frac{1}{2}x^\top Qx
+
\mu_h^\top Qx
-
\frac{1}{2}\mu_h^\top Q\mu_h.
```

The term

```math
-\frac{1}{2}x^\top Qx
```

is identical across all histories.

Define the affine discriminant score

```math
\delta_h(x)
=
\mu_h^\top Qx
-
\frac{1}{2}\mu_h^\top Q\mu_h
+
\log\pi_h.
```

**Equation (9).**

### Theorem 12.1 — Equivalent Posterior Ranking

For supported histories a and b,

```math
p_a(x)\geq p_b(x)
\iff
\delta_a(x)\geq\delta_b(x).
```

### Proof

The posterior is

```math
p_h(x)=
\frac{e^{g_h(x)}}
{\sum_{k\in S_\pi}e^{g_k(x)}}.
```

The denominator is positive and common to all
supported historical hypotheses.

Therefore,

```math
p_a\geq p_b
\iff
e^{g_a}\geq e^{g_b}.
```

The exponential function is strictly increasing.

Consequently,

```math
e^{g_a}\geq e^{g_b}
\iff
g_a\geq g_b.
```

Since every g-score differs from its corresponding
affine discriminant score by the same quantity,

```math
g_h(x)
=
\delta_h(x)-\frac{1}{2}x^\top Qx,
```

the common term cancels from pairwise comparisons.

Thus,

```math
g_a\geq g_b
\iff
\delta_a\geq\delta_b.
```

Combining these equivalences proves the theorem.

**Q.E.D.**

### Corollary 12.1 — Difference of Discriminant Scores

```math
\delta_a(x)-\delta_b(x)=r_{ab}(x).
```

### Remark 12.1 — Relationship to Linear Discriminant Analysis

This is the same mathematical discriminant structure
associated with Gaussian classification under a
shared covariance matrix.

RBIA does not automatically estimate the discriminant
parameters through a fitted linear discriminant
analysis procedure.

The coefficients follow from the supplied historical
means, priors and measurement covariance.

---

## 13. Multiclass Posterior Decision Regions

### Definition 13.1 — Maximum-Posterior Region

For a supported history h, define

```math
\mathcal R_h
=
\{x:p_h(x)\geq p_g(x)
\text{ for every }g\in S_\pi\}.
```

This region includes points at which history h
ties with another maximum-posterior history.

### Theorem 13.1 — Half-Space Representation

```math
\mathcal R_h
=
\bigcap_{\substack{g\in S_\pi\\g\neq h}}
\{x:\delta_h(x)-\delta_g(x)\geq0\}.
```

### Proof

By definition, a point belongs to the region precisely
when the posterior of history h is not smaller than
that of any other supported history.

By Theorem 12.1, this is equivalent to

```math
\delta_h(x)\geq\delta_g(x)
```

for every supported competitor.

Rearranging each inequality,

```math
\delta_h(x)-\delta_g(x)\geq0.
```

All such inequalities must hold simultaneously.

Their common solution set is their intersection.

Therefore,

```math
\mathcal R_h
=
\bigcap_{\substack{g\in S_\pi\\g\neq h}}
\{x:\delta_h(x)-\delta_g(x)\geq0\}.
```

**Q.E.D.**

### Theorem 13.2 — Convexity of Maximum-Posterior Regions

Every maximum-posterior region is convex.

### Proof

Each discriminant difference is affine.

Write a particular comparison as

```math
\beta^\top x+c\geq0.
```

Suppose x and y satisfy this inequality.

For any

```math
\theta\in[0,1],
```

consider their convex combination

```math
u=\theta x+(1-\theta)y.
```

Then

```math
\beta^\top u+c
=
\theta(\beta^\top x+c)
+
(1-\theta)(\beta^\top y+c).
```

Both terms on the right are nonnegative.

Consequently,

```math
\beta^\top u+c\geq0.
```

Every comparison region is therefore convex,
including the degenerate cases of the empty set
and the complete feature space.

An intersection of convex sets is convex.

Since the maximum-posterior region is the
intersection of all pairwise comparison regions,
it is convex.

**Q.E.D.**

### Corollary 13.1 — Polyhedral Geometry

The maximum-posterior regions are closed convex
polyhedra because they are defined by finitely many
affine inequalities.

They may be:

- Empty.
- Bounded.
- Unbounded.
- Lower-dimensional.
- Equal to the complete observed feature space.

### Corollary 13.2 — Coverage of the Observation Space

Because every finite posterior distribution attains
its maximum,

```math
\bigcup_{h\in S_\pi}\mathcal R_h
=
\mathbb R^{|O|}.
```

### Remark 13.1 — Overlapping Regions

Weak maximum-posterior regions may overlap at ties.

For distinct observed means, pairwise tie sets lie
on affine hyperplanes and have zero probability
under a nondegenerate continuous Gaussian mixture.

However, identical discriminant functions can produce
ties on regions of positive probability.

A deterministic classification rule must therefore
specify how ties are resolved.

One possible rule is to choose the smallest
candidate index among the maximisers.

The choice of tie-breaking rule does not change
conditional zero-one Bayes risk.

### Remark 13.2 — Geometry Under General Loss Functions

The polyhedral geometry established here concerns
maximum-posterior classification.

Arbitrary asymmetric loss matrices can produce
decision regions with different geometry.

Convexity and affine boundaries must not be
assumed for every possible Bayesian decision rule.

---

## 14. Voronoi Geometry Under Equal Priors

Suppose all supported historical hypotheses have
equal prior probabilities.

Let

```math
K_+=|S_\pi|.
```

Then

```math
\pi_h=\frac{1}{K_+},
\qquad h\in S_\pi.
```

### Theorem 14.1 — Nearest Whitened Mean Rule

Maximum-posterior classification is equivalent to

```math
\widehat h
\in
\arg\min_{h\in S_\pi}
\|z-\nu_h\|_2^2.
```

### Proof

For supported histories,

```math
p_h(z)
=
\frac{
K_+^{-1}e^{-\|z-\nu_h\|_2^2/2}
}{
\sum_{g\in S_\pi}
K_+^{-1}e^{-\|z-\nu_g\|_2^2/2}
}.
```

The common prior factor cancels.

The posterior ordering is therefore the ordering
of the exponential likelihood factors.

Since the function

```math
u\longmapsto e^{-u/2}
```

is strictly decreasing, maximising the posterior is
equivalent to minimising the squared distance.

Thus,

```math
\arg\max_{h\in S_\pi}p_h(z)
=
\arg\min_{h\in S_\pi}
\|z-\nu_h\|_2^2.
```

**Q.E.D.**

### Corollary 14.1 — Voronoi Cells

Under equal priors, the weak decision region is

```math
\mathcal V_h
=
\left\{
z:
\|z-\nu_h\|_2
\leq
\|z-\nu_g\|_2
\text{ for every }g\in S_\pi
\right\}.
```

These are Euclidean Voronoi cells in the whitened
feature space.

Duplicate sites can have coincident cells.

### Corollary 14.2 — Mahalanobis Voronoi Geometry

In the original feature coordinates, the same
classification regions are generated using
Mahalanobis distance:

```math
\widehat h
\in
\arg\min_{h\in S_\pi}
(x-\mu_h)^\top
Q(x-\mu_h).
```

### Corollary 14.3 — Shared Scalar Measurement Noise

If

```math
\Sigma_O=\sigma^2I,
```

then

```math
q_h=\frac{\|x-\mu_h\|_2^2}{\sigma^2}.
```

For equal priors, the common positive scale factor
does not alter the minimising historical index.

Therefore, classification reduces to the ordinary
Euclidean nearest-mean rule.

---

## 15. Weighted Power-Diagram Geometry Under Unequal Priors

For a supported history, define the prior-adjusted
squared distance

```math
D_h(z)
=
\|z-\nu_h\|_2^2
-
2\log\pi_h.
```

### Theorem 15.1 — Prior-Adjusted Distance Minimisation

```math
\arg\max_{h\in S_\pi}p_h(z)
=
\arg\min_{h\in S_\pi}D_h(z).
```

**Equation (10).**

### Proof

The unnormalised logarithmic posterior score is

```math
g_h(z)
=
\log\pi_h
-
\frac{1}{2}\|z-\nu_h\|_2^2.
```

Multiplying by negative two gives

```math
-2g_h(z)
=
\|z-\nu_h\|_2^2
-
2\log\pi_h.
```

Thus,

```math
-2g_h(z)=D_h(z).
```

Multiplication by a strictly negative constant
reverses the ordering.

Consequently,

```math
\arg\max_hg_h(z)
=
\arg\min_hD_h(z).
```

Posterior maximisation and logarithmic score
maximisation are equivalent.

The stated identity follows.

**Q.E.D.**

### Mathematical Interpretation

Define the power weight of history h by

```math
\omega_h=2\log\pi_h.
```

Then

```math
D_h(z)=\|z-\nu_h\|_2^2-\omega_h.
```

The maximum-posterior decision regions are power
cells in the whitened feature space.

A power diagram is an additively weighted
squared-distance generalisation of a Voronoi diagram.

Larger prior probabilities give larger power weights
and reduce the adjusted distance relative to otherwise
identical alternatives.

### Remark 15.1 — Possible Empty Decision Regions

Under unequal priors, a positively supported
history need not possess any observation at
which it maximises the posterior.

For example, a history with an observed mean
identical to another history but a smaller prior
is dominated in posterior ranking everywhere.

Positive posterior probability and the existence
of a maximum-posterior decision region are
different mathematical properties.

---

## 16. Binary Logistic Posterior Representation

Consider two histories with strictly positive priors.

Define

```math
r(x)=\log\frac{p_1(x)}{p_2(x)}.
```

### Theorem 16.1 — Logistic Probability Representation

```math
p_1(x)=\frac{1}{1+e^{-r(x)}}.
```

Similarly,

```math
p_2(x)=\frac{1}{1+e^{r(x)}}.
```

### Proof

Since there are exactly two supported historical
hypotheses,

```math
p_1+p_2=1.
```

The posterior odds satisfy

```math
\frac{p_1}{p_2}=e^r.
```

Substituting

```math
p_2=1-p_1
```

gives

```math
\frac{p_1}{1-p_1}=e^r.
```

Rearranging,

```math
p_1=e^r-e^rp_1.
```

Therefore,

```math
p_1(1+e^r)=e^r.
```

Dividing by the strictly positive factor,

```math
p_1=\frac{e^r}{1+e^r}.
```

Multiplying numerator and denominator by the
positive factor exp of negative r gives

```math
p_1=\frac{1}{1+e^{-r}}.
```

The complementary probability follows from
posterior normalisation.

**Q.E.D.**

### Corollary 16.1 — Affine Logistic Form

Under shared Gaussian covariance,

```math
r(x)=\beta_{12}^\top x+c_{12}.
```

Consequently,

```math
p_1(x)
=
\frac{1}
{1+\exp[-(\beta_{12}^\top x+c_{12})]}.
```

### Corollary 16.2 — Binary Posterior Gradient

The gradient satisfies

```math
\nabla_xp_1(x)
=
p_1(x)(1-p_1(x))\beta_{12}.
```

### Proof

For the logistic function,

```math
s(r)=\frac{1}{1+e^{-r}},
```

differentiation gives

```math
s'(r)=
\frac{e^{-r}}{(1+e^{-r})^2}.
```

Since

```math
s(r)(1-s(r))
=
\frac{e^{-r}}{(1+e^{-r})^2},
```

we obtain

```math
s'(r)=s(r)(1-s(r)).
```

Applying the chain rule,

```math
\nabla_xp_1
=
s'(r)\nabla_xr.
```

Because

```math
\nabla_xr=\beta_{12},
```

the result follows.

**Q.E.D.**

### Remark 16.1 — Statistical Interpretation

The binary posterior has a logistic functional form.

This does not imply that RBIA performs logistic
regression training.

The affine coefficients are determined by the
supplied Gaussian observation model and prior odds.

---

## 17. Multiclass Softmax Representation

For supported histories, let the affine discriminant
scores be those defined in Section 12.

### Theorem 17.1

The posterior can be represented as

```math
p_h(x)=
\frac{e^{\delta_h(x)}}
{\sum_{g\in S_\pi}e^{\delta_g(x)}},
\qquad h\in S_\pi.
```

Unsupported histories satisfy

```math
p_h(x)=0.
```

### Proof

The posterior is

```math
p_h(x)=
\frac{e^{g_h(x)}}
{\sum_{g\in S_\pi}e^{g_g(x)}}.
```

The logarithmic posterior score satisfies

```math
g_h(x)=\delta_h(x)-\frac{1}{2}x^\top Qx.
```

Consequently,

```math
e^{g_h(x)}
=
e^{\delta_h(x)}e^{-x^\top Qx/2}.
```

The factor involving the observation quadratic form
is identical across supported histories.

It therefore cancels from the posterior ratio.

This produces the stated softmax representation.

**Q.E.D.**

### Remark 17.1 — Computational Evaluation

The affine softmax representation is algebraically
equivalent to the Gaussian residual representation
in exact arithmetic.

It does not follow that the two expressions have
identical finite-precision behaviour.

Expanding quadratic forms can introduce severe
cancellation or overflow.

The current RBIA implementation uses standardised
residuals and numerical likelihood contrasts rather
than relying exclusively on the expanded affine
formula.

---

## 18. General Bayesian Decision Theory

A posterior probability distribution describes
uncertainty about the latent historical hypothesis.

A decision rule specifies what action to take
under that uncertainty.

### Definition 18.1 — Decision Action Space

Let

```math
\mathcal A
```

denote a nonempty set of admissible actions.

Examples include:

- Selecting a candidate historical hypothesis.
- Estimating an event age.
- Estimating an event strength.
- Declaring an event present or absent.
- Returning a subset of candidate histories.
- Abstaining from a definitive classification.

### Definition 18.2 — Decision Loss Function

Define a nonnegative loss function

```math
\mathcal L:
\mathcal A\times\mathcal H
\longrightarrow[0,\infty).
```

The quantity

```math
\mathcal L(a,H_h)
```

represents the loss incurred by selecting action a
when historical hypothesis H-h is true.

### Definition 18.3 — Conditional Posterior Risk

For an observed vector, define

```math
R(a\mid x_O)
=
\sum_{h=1}^{K}
p_h(x_O)\mathcal L(a,H_h).
```

**Equation (11).**

This is the conditional expected loss of action a.

### Definition 18.4 — Bayes Action

A Bayes action satisfies

```math
a^\ast(x_O)
\in
\arg\min_{a\in\mathcal A}
R(a\mid x_O).
```

**Equation (12).**

The optimal action depends on:

- The posterior historical distribution.
- The admissible action space.
- The specified loss function.

### Remark 18.1 — Existence of a Minimiser

For a finite nonempty action space and finite losses,
a minimum always exists.

For continuous action spaces, additional assumptions
may be necessary to guarantee that the infimum is
attained.

The continuous estimation problems considered below
possess explicitly established minimisers.

---

## 19. Optimality of Conditional Bayes Decisions

Let a measurable decision rule be denoted by

```math
\delta:\mathcal X_O\longrightarrow\mathcal A.
```

Its overall expected risk under the specified joint
historical observation model is

```math
\mathcal R(\delta)
=
\mathbb E[
\mathcal L(\delta(X_O),H)
].
```

### Theorem 19.1 — Conditional Risk Decomposition

```math
\mathcal R(\delta)
=
\mathbb E_{X_O}
[
R(\delta(X_O)\mid X_O)
].
```

### Proof

By the law of iterated expectations,

```math
\mathbb E[
\mathcal L(\delta(X_O),H)
]
=
\mathbb E
\left[
\mathbb E[
\mathcal L(\delta(X_O),H)
\mid X_O
]
\right].
```

Conditional on the observation, the selected action
is fixed.

Since the historical hypothesis space is finite,

```math
\mathbb E[
\mathcal L(\delta(X_O),H)
\mid X_O
]
=
\sum_{h=1}^{K}
p_h(X_O)\mathcal L(\delta(X_O),H_h).
```

The right-hand side is the conditional risk.

Substitution proves the theorem.

**Q.E.D.**

### Theorem 19.2 — Global Bayes Optimality

Suppose a measurable decision rule selects a
conditional risk minimiser for almost every observation.

Then that rule minimises the overall expected risk
among admissible measurable decision rules.

### Proof

Let the conditionally optimal rule be

```math
\delta^\ast(x)
\in
\arg\min_{a\in\mathcal A}R(a\mid x).
```

For any alternative rule,

```math
R(\delta^\ast(x)\mid x)
\leq
R(\delta(x)\mid x)
```

almost everywhere.

Taking expectations preserves the inequality:

```math
\mathbb E[
R(\delta^\ast(X)\mid X)
]
\leq
\mathbb E[
R(\delta(X)\mid X)
].
```

Applying Theorem 19.1,

```math
\mathcal R(\delta^\ast)
\leq
\mathcal R(\delta).
```

Thus the conditionally optimal rule is globally
Bayes optimal.

**Q.E.D.**

### Remark 19.1 — Model-Relative Optimality

Bayes optimality is defined relative to the specified
probability model and loss function.

A mathematically Bayes-optimal decision may perform
poorly under an incorrectly specified real-world
data-generating distribution.

---

## 20. Maximum A Posteriori Estimation

Suppose the action space consists of selecting one
candidate historical hypothesis.

Define zero-one classification loss by

```math
\mathcal L_{01}(a,H_h)
=
\begin{cases}
0,&a=H_h,\\
1,&a\neq H_h.
\end{cases}
```

### Theorem 20.1 — MAP Minimises Zero-One Loss

A maximum a posteriori decision is a Bayes action
under zero-one classification loss.

Equivalently,

```math
\widehat h_{\mathrm{MAP}}
\in
\arg\max_{h=1,\ldots,K}p_h(x_O).
```

**Equation (13).**

### Proof

Consider the decision to select history H-a.

Its conditional expected zero-one loss is

```math
R_{01}(H_a\mid x_O)
=
\sum_{h=1}^{K}
p_h(x_O)\mathcal L_{01}(H_a,H_h).
```

The loss equals zero when the selected history
is correct and one otherwise.

Consequently,

```math
R_{01}(H_a\mid x_O)
=
\sum_{h\neq a}p_h(x_O).
```

Using posterior normalisation,

```math
\sum_{h\neq a}p_h(x_O)
=
1-p_a(x_O).
```

Therefore,

```math
R_{01}(H_a\mid x_O)=1-p_a(x_O).
```

Minimising one minus the posterior probability is
equivalent to maximising the posterior probability.

Hence,

```math
\arg\min_aR_{01}(H_a\mid x_O)
=
\arg\max_ap_a(x_O).
```

**Q.E.D.**

### Corollary 20.1 — Minimum Conditional Classification Risk

```math
R_{01}^\ast(x_O)
=
1-\max_hp_h(x_O).
```

### Corollary 20.2 — Conditional Probability of Correct Classification

Under a MAP decision,

```math
P(\widehat H_{\mathrm{MAP}}=H\mid x_O)
=
\max_hp_h(x_O).
```

This identity holds under the specified joint
probability model.

### Corollary 20.3 — MAP Tie Handling

If several historical hypotheses attain the
same maximum posterior probability, every one
of them minimises conditional zero-one loss.

The optimal decision need not be unique.

### Remark 20.1 — Classification Versus Estimation

MAP is optimal under zero-one historical
classification loss.

It does not generally minimise absolute age error,
squared age error, financial cost or other
application-specific consequences.

Those objectives require their own loss functions.

---

## 21. Maximum Likelihood Versus Maximum A Posteriori

### Definition 21.1 — Maximum Likelihood Historical Estimate

Define the maximum likelihood estimate over
the supplied candidate space by

```math
\widehat h_{\mathrm{ML}}
\in
\arg\max_{h=1,\ldots,K}L_h(x_O).
```

### Theorem 21.1 — Gaussian Maximum Likelihood Rule

Under shared Gaussian covariance,

```math
\arg\max_hL_h(x_O)
=
\arg\min_hq_h(x_O).
```

### Proof

The likelihood is

```math
L_h=C_Oe^{-q_h/2}.
```

The factor C-O is strictly positive and common
to every history.

It therefore does not affect the maximising index.

Since the exponential likelihood factor is strictly
decreasing in the squared residual distance,
maximising the likelihood is equivalent to
minimising that distance.

**Q.E.D.**

### Theorem 21.2 — Equal-Prior Equivalence

If all candidate histories possess equal positive
prior probabilities, then

```math
\arg\max_hp_h(x_O)
=
\arg\max_hL_h(x_O).
```

### Proof

Under equal priors,

```math
\pi_h=\frac{1}{K}.
```

Substituting into the posterior formula,

```math
p_h=
\frac{K^{-1}L_h}
{\sum_gK^{-1}L_g}.
```

Cancelling the common prior factor gives

```math
p_h=
\frac{L_h}{\sum_gL_g}.
```

The denominator is common to all histories.

Consequently, maximising the posterior is equivalent
to maximising the likelihood.

**Q.E.D.**

### Remark 21.1 — Zero-Prior Candidates

If the prior contains zeros, MAP excludes those
histories.

Maximum likelihood over the complete supplied
candidate space need not exclude them.

Equal-prior equivalence remains valid on the positive
prior support when all supported priors are equal
and the maximum likelihood comparison is explicitly
restricted to that support.

### Remark 21.2 — Unequal Priors

When priors differ, the most likely history need not
be the most probable history.

A likelihood advantage may be outweighed by a
sufficiently strong opposing prior.

---

## 22. Minimum Achievable Classification Risk

For a fixed observation mask, let

```math
f(x_O)=\sum_{h=1}^{K}\pi_hL_h(x_O)
```

denote the marginal observation density.

### Theorem 22.1 — Multiclass Bayes Classification Risk

The minimum achievable expected zero-one
classification risk is

```math
\mathcal R_{01}^\ast
=
1-
\int_{\mathbb R^{|O|}}
\max_h\{\pi_hL_h(x_O)\}\,dx_O.
```

**Equation (14).**

### Proof

By Corollary 20.1, the minimum conditional risk is

```math
R_{01}^\ast(x_O)=1-\max_hp_h(x_O).
```

Taking expectation under the marginal observation
distribution gives

```math
\mathcal R_{01}^\ast
=
\int
[1-\max_hp_h(x_O)]
f(x_O)\,dx_O.
```

Separate the two terms:

```math
\mathcal R_{01}^\ast
=
\int f(x_O)\,dx_O
-
\int
\max_hp_h(x_O)f(x_O)\,dx_O.
```

The marginal density integrates to one.

Furthermore,

```math
p_h(x_O)f(x_O)=\pi_hL_h(x_O).
```

Because f is strictly positive and common across
histories,

```math
f(x_O)\max_hp_h(x_O)
=
\max_h\{\pi_hL_h(x_O)\}.
```

Substitution establishes Equation (14).

**Q.E.D.**

### Corollary 22.1 — Maximum Model-Based Expected Accuracy

```math
\mathrm{Acc}^\ast
=
\int
\max_h\{\pi_hL_h(x_O)\}\,dx_O.
```

Equivalently,

```math
\mathrm{Acc}^\ast
=
\mathbb E_{X_O}
[\max_hp_h(X_O)].
```

### Corollary 22.2 — Prior-Only Risk Bound

```math
\mathcal R_{01}^\ast
\leq
1-\max_h\pi_h.
```

### Proof

A decision rule that always selects a history
with maximum prior probability has expected
zero-one loss

```math
1-\max_h\pi_h.
```

The Bayes-optimal classifier cannot have greater
expected risk than an admissible constant
classification rule.

Therefore, the bound follows.

**Q.E.D.**

### Corollary 22.3 — Nonzero Error Under Overlapping Gaussian Laws

If at least two historical hypotheses have positive
prior probabilities, then

```math
\mathcal R_{01}^\ast>0.
```

### Proof

For every finite observation, every supported
posterior probability is strictly positive.

When at least two histories are supported,

```math
\max_hp_h(x_O)<1.
```

Therefore,

```math
R_{01}^\ast(x_O)>0.
```

A nonnegative measurable random variable that is
strictly positive almost surely has strictly positive
expectation.

Consequently,

```math
\mathcal R_{01}^\ast>0.
```

**Q.E.D.**

### Remark 22.1 — No Universal Perfect Classification

Distinct Gaussian means do not imply disjoint
conditional observation distributions.

Under nondegenerate Gaussian noise, their
observation densities overlap.

Thus, even structurally identifiable histories
cannot generally be classified perfectly from
one observation.

The exact binary classification error and
Gaussian overlap formulas are developed in

[Practical Distinguishability](10-distinguishability.md).

### Remark 22.2 — Empty Observation Mask

For the empty observation mask, the integral
is interpreted over the unique zero-dimensional
observation point with unit mass.

Since the posterior equals the prior,

```math
\mathcal R_{01}^\ast
=
1-\max_h\pi_h.
```

---

## 23. General Finite Loss Matrices

Suppose the action space contains J possible actions:

```math
\mathcal A=\{a_1,\ldots,a_J\}.
```

Define the loss matrix by

```math
C_{ah}=\mathcal L(a_a,H_h).
```

The matrix has dimensions

```math
C\in\mathbb R_{\geq0}^{J\times K}.
```

Let the posterior probability vector be

```math
p=(p_1,\ldots,p_K)^\top.
```

### Theorem 23.1 — Matrix Representation of Conditional Risk

The complete vector of conditional action risks is

```math
r=Cp.
```

### Proof

By the definition of matrix multiplication,

```math
(Cp)_a
=
\sum_{h=1}^{K}C_{ah}p_h.
```

Substituting the loss matrix definition,

```math
(Cp)_a
=
\sum_{h=1}^{K}
p_h\mathcal L(a_a,H_h).
```

The right-hand side is the conditional expected
loss of action a-a.

Consequently,

```math
r_a=(Cp)_a.
```

Since this holds for every action, the complete
risk vector satisfies

```math
r=Cp.
```

**Q.E.D.**

### Corollary 23.1 — Optimal Finite Action

```math
a^\ast
\in
\arg\min_{a=1,\ldots,J}(Cp)_a.
```

### Corollary 23.2 — Pairwise Action Preference

Action a is at least as desirable as action b
if and only if

```math
\sum_{h=1}^{K}
(C_{ah}-C_{bh})p_h\leq0.
```

This follows by subtracting their conditional risks.

### Mathematical Interpretation

The decision geometry of a finite loss matrix is
linear in posterior probability space.

For a fixed action, the set of posterior vectors
under which that action is optimal is an
intersection of half-spaces with the probability
simplex.

It is therefore a convex polyhedron in posterior
probability space.

However, the transformation from observations
to posterior probabilities is nonlinear.

The corresponding action regions in observation
space need not be convex under arbitrary losses.

---

## 24. Binary Classification with Asymmetric Costs

Consider two candidate histories and two possible
classification actions.

Assume correct classifications have zero loss.

Define

```math
C_{12}>0
```

as the loss of selecting history 1 when history 2
is true.

Define

```math
C_{21}>0
```

as the loss of selecting history 2 when history 1
is true.

The loss matrix is

```math
C=
\begin{pmatrix}
0&C_{12}\\
C_{21}&0
\end{pmatrix}.
```

### Theorem 24.1 — Cost-Sensitive Posterior Threshold

Selecting history 1 minimises conditional expected
loss if and only if

```math
p_1\geq
\frac{C_{12}}{C_{12}+C_{21}}.
```

**Equation (15).**

### Proof

The risk of selecting history 1 is

```math
R_1=C_{12}p_2.
```

The risk of selecting history 2 is

```math
R_2=C_{21}p_1.
```

History 1 is optimal when

```math
C_{12}p_2\leq C_{21}p_1.
```

Since

```math
p_2=1-p_1,
```

we obtain

```math
C_{12}(1-p_1)
\leq
C_{21}p_1.
```

Expanding,

```math
C_{12}-C_{12}p_1
\leq
C_{21}p_1.
```

Rearranging,

```math
C_{12}
\leq
(C_{12}+C_{21})p_1.
```

The sum of the costs is strictly positive.

Dividing gives

```math
p_1\geq
\frac{C_{12}}{C_{12}+C_{21}}.
```

**Q.E.D.**

### Corollary 24.1 — Posterior Odds Threshold

When both posterior probabilities are positive,

```math
\frac{p_1}{p_2}
\geq
\frac{C_{12}}{C_{21}}.
```

### Corollary 24.2 — Log-Odds Threshold

```math
r_{12}(x)
\geq
\log\frac{C_{12}}{C_{21}}.
```

### Corollary 24.3 — Gaussian Cost-Sensitive Boundary

For distinct observed historical means and positive
prior support, the decision boundary is

```math
(\mu_1-\mu_2)^\top Q
\left(
x-\frac{\mu_1+\mu_2}{2}
\right)
=
\log\frac{C_{12}}{C_{21}}
-
\log\frac{\pi_1}{\pi_2}.
```

The costs and prior odds both shift the
decision hyperplane.

### Corollary 24.4 — Symmetric Classification Costs

If

```math
C_{12}=C_{21},
```

then the threshold becomes

```math
p_1\geq\frac{1}{2}.
```

This recovers ordinary binary MAP classification.

### Remark 24.1 — Meaning of Asymmetric Loss

If falsely declaring history 1 is substantially
more costly than failing to declare it,
a higher posterior probability is required
before selecting that history.

The appropriate costs are application-dependent.

They are not determined automatically by
the RBIA posterior calculation.

---

## 25. Binary Decisions for Historical Event Presence

Suppose an event is present in a subset C
of the candidate historical space.

Its posterior presence probability is

```math
p_C=
\sum_{h:H_h\in C}p_h.
```

Its posterior absence probability is

```math
1-p_C.
```

Let

```math
C_{\mathrm{FP}}>0
```

denote the loss of falsely declaring the event present.

Let

```math
C_{\mathrm{FN}}>0
```

denote the loss of falsely declaring the event absent.

### Theorem 25.1 — Optimal Event Declaration Threshold

Declaring the event present minimises conditional
expected loss if and only if

```math
p_C
\geq
\frac{C_{\mathrm{FP}}}
{C_{\mathrm{FP}}+C_{\mathrm{FN}}}.
```

### Proof

The expected loss of declaring presence is

```math
R_{\mathrm{present}}
=
C_{\mathrm{FP}}(1-p_C).
```

The expected loss of declaring absence is

```math
R_{\mathrm{absent}}
=
C_{\mathrm{FN}}p_C.
```

Presence is an optimal decision when

```math
C_{\mathrm{FP}}(1-p_C)
\leq
C_{\mathrm{FN}}p_C.
```

Rearranging gives

```math
C_{\mathrm{FP}}
\leq
(C_{\mathrm{FP}}+C_{\mathrm{FN}})p_C.
```

Dividing by the positive sum of the costs
establishes the stated threshold.

**Q.E.D.**

### Corollary 25.1 — Equal Event Declaration Costs

Under equal false-positive and false-negative costs,

```math
p_C\geq\frac{1}{2}
```

is the condition for declaring presence optimal.

### Remark 25.1 — Event Decisions Versus Full-History Decisions

The most probable complete history need not contain
an event whose aggregated posterior presence
probability exceeds one-half.

For example, several individually less probable
histories may collectively assign substantial
probability to the same event.

Therefore, selecting a complete MAP history and
making an event-level optimal decision are
different operations.

### Remark 25.2 — Co-Occurring Historical Events

Events may co-occur.

If event decisions are made independently under
additive per-event loss, their separate optimal
declarations minimise that additive loss when every
combination of declarations is admissible.

If the selected events must correspond to one
admissible candidate history, independent event
decisions need not form an admissible configuration.

The action space and joint loss must then incorporate
those constraints explicitly.

---

## 26. Randomised Bayesian Decisions

Suppose a decision rule chooses action a from
a finite action space with probability

```math
\eta_a\geq0,
\qquad
\sum_a\eta_a=1.
```

The randomisation is performed conditional on the
observation and does not use additional information
about the true historical hypothesis.

### Theorem 26.1 — Randomisation Cannot Improve Minimum Conditional Risk

The risk of the randomised decision is

```math
R_{\mathrm{rand}}(x)
=
\sum_a\eta_aR(a\mid x).
```

It satisfies

```math
R_{\mathrm{rand}}(x)
\geq
\min_aR(a\mid x).
```

### Proof

The randomised risk is a convex combination of
the deterministic action risks.

For every admissible action,

```math
R(a\mid x)\geq\min_bR(b\mid x).
```

Multiplying by its nonnegative selection probability,

```math
\eta_aR(a\mid x)
\geq
\eta_a\min_bR(b\mid x).
```

Summing over all actions,

```math
\sum_a\eta_aR(a\mid x)
\geq
\left(\sum_a\eta_a\right)
\min_bR(b\mid x).
```

The selection probabilities sum to one.

Therefore,

```math
R_{\mathrm{rand}}(x)
\geq
\min_bR(b\mid x).
```

**Q.E.D.**

### Corollary 26.1 — Randomisation Among Tied Optimal Actions

Randomisation supported entirely on conditional
risk-minimising actions attains the same minimum
risk as any one of those actions.

Randomisation does not produce a smaller
conditional Bayes risk in this unconstrained
finite decision problem.

---

## 27. Posterior Estimation of Historical Age

Suppose a scalar historical age is well-defined
for every supported candidate history:

```math
t_h\in\mathbb R_{\geq0}.
```

The posterior distribution of the age variable T
is induced by the historical posterior.

For any real value u,

```math
P(T=u\mid x_O)
=
\sum_{h:t_h=u}p_h(x_O).
```

This aggregation is necessary when multiple
different historical hypotheses share the same
candidate age.

### Definition 27.1 — Posterior Age Mean

```math
\bar t_p
=
\mathbb E[T\mid x_O]
=
\sum_{h=1}^{K}p_h(x_O)t_h.
```

### Definition 27.2 — Posterior Age Variance

```math
V_t
=
\mathrm{Var}(T\mid x_O)
=
\sum_{h=1}^{K}p_h(x_O)(t_h-\bar t_p)^2.
```

### Remark 27.1 — Event-Specific Age

If a particular event is absent from some historical
hypotheses, its age may be physically undefined
in those histories.

In that case, age estimation should generally be
conditioned on the event being present, provided
its posterior presence probability is positive.

An arbitrary age assigned to an absent event
must not be interpreted as a physical event age.

---

## 28. Posterior Mean Under Squared Error Loss

Let the admissible age estimate be a real number a.

Define squared temporal loss by

```math
\mathcal L_2(a,H_h)=(a-t_h)^2.
```

The conditional expected squared loss is

```math
R_2(a\mid x_O)
=
\sum_{h=1}^{K}p_h(a-t_h)^2.
```

### Theorem 28.1 — Posterior Mean Optimality

The unique real-valued minimiser of conditional
expected squared temporal loss is

```math
a^\ast=\bar t_p
=
\sum_{h=1}^{K}p_ht_h.
```

**Equation (16).**

### Proof by Differentiation

Expand the quadratic loss:

```math
R_2(a)
=
\sum_{h=1}^{K}
p_h(a^2-2at_h+t_h^2).
```

Separating terms gives

```math
R_2(a)
=
a^2\sum_hp_h
-
2a\sum_hp_ht_h
+
\sum_hp_ht_h^2.
```

Using posterior normalisation,

```math
\sum_hp_h=1.
```

Using the posterior mean definition,

```math
\sum_hp_ht_h=\bar t_p.
```

Therefore,

```math
R_2(a)
=
a^2-2a\bar t_p+\sum_hp_ht_h^2.
```

Differentiate with respect to the action:

```math
\frac{dR_2}{da}
=
2a-2\bar t_p.
```

Setting the derivative equal to zero gives

```math
2a-2\bar t_p=0.
```

Consequently,

```math
a=\bar t_p.
```

The second derivative is

```math
\frac{d^2R_2}{da^2}=2>0.
```

Thus the risk is strictly convex, and its
unique global minimiser is the posterior mean.

**Q.E.D.**

### Theorem 28.2 — Squared Risk Decomposition

For any real-valued age estimate,

```math
R_2(a\mid x_O)
=
V_t+(a-\bar t_p)^2.
```

**Equation (17).**

### Proof

Write

```math
a-t_h=(a-\bar t_p)+(\bar t_p-t_h).
```

Squaring,

```math
(a-t_h)^2
=
(a-\bar t_p)^2
+
2(a-\bar t_p)(\bar t_p-t_h)
+
(\bar t_p-t_h)^2.
```

Take the posterior-weighted sum:

```math
R_2(a)
=
(a-\bar t_p)^2\sum_hp_h
+
2(a-\bar t_p)
\sum_hp_h(\bar t_p-t_h)
+
\sum_hp_h(\bar t_p-t_h)^2.
```

The first sum equals one.

The middle sum satisfies

```math
\sum_hp_h(\bar t_p-t_h)
=
\bar t_p\sum_hp_h-\sum_hp_ht_h
=
\bar t_p-\bar t_p=0.
```

The final term is the posterior variance.

Therefore,

```math
R_2(a)
=
(a-\bar t_p)^2+V_t.
```

**Q.E.D.**

### Corollary 28.1 — Minimum Squared Temporal Risk

```math
R_2^\ast(x_O)=V_t.
```

### Corollary 28.2 — Excess Squared Risk

The excess conditional squared loss of any estimate
relative to the posterior mean is

```math
R_2(a)-R_2(\bar t_p)
=
(a-\bar t_p)^2.
```

### Mathematical Interpretation

The posterior mean is optimal for squared temporal
error because it balances all candidate ages
according to their posterior probabilities.

It need not coincide with the most probable
candidate age.

It need not even belong to the supplied candidate
age grid.

It is a continuous-valued summary of a discrete
posterior, not an independently inferred continuous
historical parameter.

---

## 29. Candidate-Constrained Squared Error Estimation

Suppose the selected age must belong to a finite
nonempty admissible set

```math
\mathcal T_{\mathrm{adm}}
=
\{\tau_1,\ldots,\tau_J\}.
```

### Theorem 29.1 — Optimal Discrete Squared Error Estimate

The Bayes-optimal constrained age satisfies

```math
a^\ast
\in
\arg\min_{a\in\mathcal T_{\mathrm{adm}}}
|a-\bar t_p|.
```

### Proof

By Theorem 28.2,

```math
R_2(a)=V_t+(a-\bar t_p)^2.
```

The posterior variance does not depend on the action.

Consequently,

```math
\arg\min_{a\in\mathcal T_{\mathrm{adm}}}R_2(a)
=
\arg\min_{a\in\mathcal T_{\mathrm{adm}}}
(a-\bar t_p)^2.
```

Since squaring is strictly increasing on the
nonnegative real numbers, minimising squared
distance is equivalent to minimising absolute
distance from the posterior mean.

Therefore,

```math
a^\ast
\in
\arg\min_{a\in\mathcal T_{\mathrm{adm}}}
|a-\bar t_p|.
```

**Q.E.D.**

### Corollary 29.1 — Discretisation Penalty

The additional squared risk caused by restricting
the action to the admissible age grid is

```math
\min_{a\in\mathcal T_{\mathrm{adm}}}
R_2(a)-V_t
=
\min_{a\in\mathcal T_{\mathrm{adm}}}
(a-\bar t_p)^2.
```

### Remark 29.1 — Candidate Constraints

The admissible action set need not equal the
positive posterior support.

The permitted age estimates are a decision-theoretic
choice.

When the action must be an actual candidate history
rather than merely its scalar age, additional
historical constraints may apply.

---

## 30. Posterior Median Under Absolute Error Loss

Define absolute temporal loss by

```math
\mathcal L_1(a,H_h)=|a-t_h|.
```

The conditional risk is

```math
R_1(a\mid x_O)
=
\sum_{h=1}^{K}p_h|a-t_h|.
```

Define the posterior cumulative distribution function:

```math
F(a)=P(T\leq a\mid x_O)
=
\sum_{h:t_h\leq a}p_h.
```

Define its left limit by

```math
F(a^-)=P(T<a\mid x_O).
```

### Definition 30.1 — Posterior Median

A real number m is a posterior median if

```math
P(T\leq m\mid x_O)\geq\frac{1}{2}
```

and

```math
P(T\geq m\mid x_O)\geq\frac{1}{2}.
```

Equivalently,

```math
F(m^-)\leq\frac{1}{2}\leq F(m).
```

### Theorem 30.1 — Posterior Median Optimality

The complete set of real-valued minimisers of
conditional expected absolute temporal loss is
the set of posterior medians.

**Equation (18).**

### Proof

Each absolute-value function

```math
a\longmapsto|a-t_h|
```

is convex.

A nonnegative weighted sum of convex functions
is convex.

Therefore, R-1 is a convex function of a.

At points different from a candidate age,
the derivative of an individual loss is

```math
\frac{d}{da}|a-t_h|
=
\begin{cases}
-1,&a<t_h,\\
1,&a>t_h.
\end{cases}
```

At a candidate age, the function has left and
right derivatives.

The complete left derivative of the conditional
risk is

```math
R'_{1,-}(a)
=
P(T<a\mid x_O)
-
P(T\geq a\mid x_O).
```

Using probability normalisation,

```math
R'_{1,-}(a)=2F(a^-)-1.
```

Similarly, the right derivative is

```math
R'_{1,+}(a)
=
P(T\leq a\mid x_O)
-
P(T>a\mid x_O).
```

Consequently,

```math
R'_{1,+}(a)=2F(a)-1.
```

A convex real-valued function attains its global
minimum at a point precisely when its left
derivative is nonpositive and its right derivative
is nonnegative:

```math
R'_{1,-}(a)\leq0\leq R'_{1,+}(a).
```

Substituting the derivative formulas,

```math
2F(a^-)-1\leq0
```

and

```math
2F(a)-1\geq0.
```

These inequalities are equivalent to

```math
F(a^-)\leq\frac{1}{2}\leq F(a).
```

This is exactly the posterior median condition.

Hence the posterior medians are precisely the
minimisers of expected absolute temporal loss.

**Q.E.D.**

### Corollary 30.1 — Nonuniqueness of Posterior Medians

The posterior median need not be unique.

For example, if posterior probability one-half
is assigned to age zero and one-half to age ten,
then every age in the interval

```math
[0,10]
```

minimises the expected absolute error.

### Corollary 30.2 — Existence on a Finite Age Grid

If the admissible age set contains every positively
supported posterior age, at least one posterior
median belongs to that set.

The smallest posterior-supported age at which
the cumulative probability reaches one-half
is such a median.

### Remark 30.1 — Arbitrary Restricted Age Sets

If the admissible action set excludes every
posterior median, the restricted optimum must
be found by minimising the absolute-loss risk
over the allowed values.

Simply selecting the nearest admissible value
to one arbitrarily chosen median need not
minimise the risk.

---

## 31. Posterior Quantiles Under Asymmetric Absolute Loss

Let

```math
\tau\in(0,1).
```

Define the asymmetric absolute loss function

```math
\mathcal L_\tau(a,t)
=
\begin{cases}
\tau(t-a),&t\geq a,\\
(1-\tau)(a-t),&t<a.
\end{cases}
```

This loss assigns different costs to underestimation
and overestimation.

The conditional risk is

```math
R_\tau(a)
=
\sum_{h=1}^{K}p_h\mathcal L_\tau(a,t_h).
```

### Theorem 31.1 — Posterior Quantile Optimality

The complete set of real-valued Bayes actions
under asymmetric absolute loss satisfies

```math
F(a^-)\leq\tau\leq F(a).
```

**Equation (19).**

### Proof

The asymmetric absolute loss is convex in a.

For a below the true age, its slope is negative τ.

For a above the true age, its slope is one minus τ.

Consequently, the left derivative of the
conditional risk is

```math
R'_{\tau,-}(a)
=
(1-\tau)P(T<a)
-
\tau P(T\geq a).
```

Using probability normalisation,

```math
R'_{\tau,-}(a)
=
(1-\tau)F(a^-)
-
\tau[1-F(a^-)].
```

Expanding and simplifying,

```math
R'_{\tau,-}(a)=F(a^-)-\tau.
```

Similarly, the right derivative is

```math
R'_{\tau,+}(a)
=
(1-\tau)P(T\leq a)
-
\tau P(T>a).
```

Therefore,

```math
R'_{\tau,+}(a)=F(a)-\tau.
```

By convex optimality, a minimiser satisfies

```math
R'_{\tau,-}(a)\leq0\leq R'_{\tau,+}(a).
```

Substituting,

```math
F(a^-)-\tau\leq0
```

and

```math
F(a)-\tau\geq0.
```

Hence,

```math
F(a^-)\leq\tau\leq F(a).
```

This is precisely the stated quantile condition.

**Q.E.D.**

### Corollary 31.1 — Median as a Special Quantile

If

```math
\tau=\frac{1}{2},
```

the asymmetric loss becomes one-half of ordinary
absolute error.

Multiplication by a positive constant does not
alter the minimising action.

Therefore, posterior median optimality is recovered.

### Corollary 31.2 — Unequal Temporal Costs

Suppose underestimation carries per-unit cost

```math
c_{\mathrm{under}}>0
```

and overestimation carries per-unit cost

```math
c_{\mathrm{over}}>0.
```

Then the corresponding optimal posterior
quantile level is

```math
\tau=
\frac{c_{\mathrm{under}}}
{c_{\mathrm{under}}+c_{\mathrm{over}}}.
```

### Proof

Divide the original asymmetric temporal loss by
the positive constant

```math
c_{\mathrm{under}}+c_{\mathrm{over}}.
```

The resulting underestimation coefficient equals τ.

The overestimation coefficient equals one minus τ.

This normalised loss is the asymmetric absolute
loss of Theorem 31.1.

Positive scaling preserves the set of minimisers.

**Q.E.D.**

### Mathematical Interpretation

When underestimating a historical age is more costly
than overestimating it, the optimal quantile level
exceeds one-half.

The corresponding decision generally favours
larger age estimates than the median.

The quantile is determined by the specified
relative costs, not by an arbitrary confidence
preference.

---

## 32. Posterior Age Mode Under Exact-Match Loss

Suppose the objective is to predict the exact
candidate age.

Define the exact-match age loss by

```math
\mathcal L_{\mathrm{age},01}(a,t_h)
=
\begin{cases}
0,&a=t_h,\\
1,&a\neq t_h.
\end{cases}
```

### Theorem 32.1 — Posterior Age Mode Optimality

The conditional risk is

```math
R_{\mathrm{age},01}(a)
=
1-P(T=a\mid x_O).
```

Consequently, a posterior age mode minimises
the exact-match age loss:

```math
a^\ast
\in
\arg\max_aP(T=a\mid x_O).
```

### Proof

By the definition of the conditional risk,

```math
R_{\mathrm{age},01}(a)
=
\sum_{h:t_h\neq a}p_h.
```

Using posterior normalisation,

```math
R_{\mathrm{age},01}(a)
=
1-\sum_{h:t_h=a}p_h.
```

The sum over matching ages equals the posterior
probability assigned to age a.

Therefore,

```math
R_{\mathrm{age},01}(a)
=
1-P(T=a\mid x_O).
```

Minimising this quantity is equivalent to
maximising the posterior probability of the
selected age.

**Q.E.D.**

### Remark 32.1 — History Mode Versus Age Mode

The most probable historical hypothesis and
the most probable historical age may differ.

Suppose three histories have posterior probabilities

```math
p=(0.40,0.35,0.25)^\top
```

and corresponding ages

```math
t=(0,10,10)^\top.
```

The maximum-posterior complete history is
the first history.

However,

```math
P(T=0\mid x_O)=0.40
```

and

```math
P(T=10\mid x_O)=0.35+0.25=0.60.
```

The posterior age mode is therefore ten.

Aggregating histories by the quantity being
estimated is essential.

---

## 33. Complete Comparison of Mode, Median and Mean

Consider three historical hypotheses with distinct
candidate ages:

```math
t_1=0,\qquad t_2=10,\qquad t_3=20.
```

Suppose the posterior distribution is

```math
p_1=0.40,\qquad p_2=0.35,\qquad p_3=0.25.
```

These are synthetic posterior probabilities used
to demonstrate decision-theoretic distinctions.

### 33.1 — Maximum A Posteriori Estimate

The greatest posterior probability is

```math
\max_hp_h=0.40.
```

Consequently,

```math
\widehat t_{\mathrm{MAP}}=0.
```

### 33.2 — Posterior Median

The posterior cumulative probabilities are

```math
F(0)=0.40
```

and

```math
F(10)=0.40+0.35=0.75.
```

The cumulative probability first reaches one-half
at age ten.

Therefore,

```math
\widehat t_{\mathrm{median}}=10.
```

### 33.3 — Posterior Mean

The posterior mean is

```math
\widehat t_{\mathrm{mean}}
=
0.40(0)+0.35(10)+0.25(20).
```

Simplifying,

```math
\widehat t_{\mathrm{mean}}
=
0+3.5+5=8.5.
```

### 33.4 — Expected Absolute Error of the MAP Estimate

For action zero,

```math
R_1(0)
=
0.40|0-0|
+
0.35|0-10|
+
0.25|0-20|.
```

Therefore,

```math
R_1(0)=3.5+5=8.5.
```

### 33.5 — Expected Absolute Error of the Median

For action ten,

```math
R_1(10)
=
0.40|10-0|
+
0.35|10-10|
+
0.25|10-20|.
```

Consequently,

```math
R_1(10)=4+2.5=6.5.
```

The median has lower expected absolute error than
the MAP estimate.

### 33.6 — Expected Squared Error of the MAP Estimate

For action zero,

```math
R_2(0)
=
0.40(0)^2
+
0.35(10)^2
+
0.25(20)^2.
```

Therefore,

```math
R_2(0)=35+100=135.
```

### 33.7 — Posterior Variance

The posterior second moment is

```math
\mathbb E[T^2\mid x_O]
=
0.40(0)^2
+
0.35(10)^2
+
0.25(20)^2.
```

Consequently,

```math
\mathbb E[T^2\mid x_O]=135.
```

The posterior variance is

```math
V_t
=
135-(8.5)^2.
```

Since

```math
(8.5)^2=72.25,
```

we obtain

```math
V_t=62.75.
```

### 33.8 — Expected Squared Error of the Posterior Mean

By Theorem 28.2,

```math
R_2(8.5)
=
V_t+(8.5-8.5)^2.
```

Therefore,

```math
R_2(8.5)=62.75.
```

### 33.9 — Expected Squared Error of the Median

Similarly,

```math
R_2(10)
=
62.75+(10-8.5)^2.
```

Consequently,

```math
R_2(10)=62.75+2.25=65.
```

### 33.10 — Comparison of Decision Objectives

| Decision | Selected age | Expected absolute error | Expected squared error |
|---|---:|---:|---:|
| MAP estimate | 0 | 8.5 | 135 |
| Posterior median | 10 | 6.5 | 65 |
| Posterior mean | 8.5 | 6.725 | 62.75 |

The MAP estimate minimises exact-match classification
loss.

The posterior median minimises absolute temporal
error.

The posterior mean minimises squared temporal
error.

The three estimates are different because their
optimisation objectives are different.

---

## 34. Multivariate Historical Parameter Estimation

Suppose each supported historical hypothesis possesses
a finite parameter vector

```math
\theta_h\in\mathbb R^P.
```

The coordinates must represent quantities that are
jointly well-defined across the supported histories.

Define the posterior mean parameter vector by

```math
\bar\theta_p
=
\sum_{h=1}^{K}p_h\theta_h.
```

Define the posterior covariance matrix by

```math
V_p
=
\sum_{h=1}^{K}
p_h(\theta_h-\bar\theta_p)
(\theta_h-\bar\theta_p)^\top.
```

Let G be a symmetric positive-definite loss
weighting matrix.

Define quadratic vector loss by

```math
\mathcal L_G(a,\theta_h)
=
(a-\theta_h)^\top G(a-\theta_h).
```

### Theorem 34.1 — Posterior Mean Vector Optimality

Over the complete real action space, the unique
Bayes action is

```math
a^\ast=\bar\theta_p.
```

The conditional risk decomposes as

```math
R_G(a)
=
\mathrm{tr}(GV_p)
+
(a-\bar\theta_p)^\top G(a-\bar\theta_p).
```

**Equation (20).**

### Proof

Decompose the parameter error:

```math
a-\theta_h
=
(a-\bar\theta_p)
+
(\bar\theta_p-\theta_h).
```

Expanding the weighted quadratic form gives

```math
(a-\theta_h)^\top G(a-\theta_h)
=
(a-\bar\theta_p)^\top G(a-\bar\theta_p)
+
2(a-\bar\theta_p)^\top G(\bar\theta_p-\theta_h)
+
(\bar\theta_p-\theta_h)^\top
G(\bar\theta_p-\theta_h).
```

Take the posterior-weighted sum.

The first term is independent of h and remains
unchanged because the posterior probabilities
sum to one.

The cross term vanishes because

```math
\sum_hp_h(\bar\theta_p-\theta_h)=0.
```

The remaining variance term is

```math
\sum_hp_h
(\theta_h-\bar\theta_p)^\top
G(\theta_h-\bar\theta_p).
```

For any vector v,

```math
v^\top Gv=\mathrm{tr}(Gvv^\top).
```

Applying this identity and linearity of the trace,

```math
\sum_hp_h
(\theta_h-\bar\theta_p)^\top
G(\theta_h-\bar\theta_p)
=
\mathrm{tr}(GV_p).
```

Consequently,

```math
R_G(a)
=
\mathrm{tr}(GV_p)
+
(a-\bar\theta_p)^\top G(a-\bar\theta_p).
```

The first term is independent of the action.

Because G is positive definite, the second term
is nonnegative and equals zero if and only if

```math
a=\bar\theta_p.
```

Therefore, the posterior mean is the unique
global risk minimiser.

**Q.E.D.**

### Corollary 34.1 — Positive-Semidefinite Loss

If G is positive semidefinite rather than positive
definite, the posterior mean remains an optimal action.

However, uniqueness can fail.

The complete unrestricted minimiser set is

```math
\bar\theta_p+\ker(G).
```

### Corollary 34.2 — Constrained Vector Estimation

If the action must belong to a specified admissible
set, the optimal action minimises

```math
(a-\bar\theta_p)^\top G(a-\bar\theta_p)
```

over that set, provided a minimiser exists.

### Remark 34.1 — Physical Feasibility

The posterior mean vector need not correspond to
a physically feasible history when the admissible
historical parameter space is nonconvex.

For example, averaging mutually exclusive event
configurations can produce a vector that is not
one of the specified historical hypotheses.

Posterior expectation is a statistical summary,
not necessarily a valid reconstructed history.

### Remark 34.2 — Units of Multivariate Loss

When the parameter vector contains different
physical quantities, the loss weighting matrix
must account for their units and relative
importance.

Unweighted squared error across incompatible
physical quantities is not automatically a
meaningful decision objective.

---

## 35. Historical Posterior Credible Sets

Let the desired posterior probability content be

```math
1-\alpha,
\qquad 0<\alpha<1.
```

### Definition 35.1 — Historical Credible Set

A subset C of the candidate historical space is
a credible set at the specified probability
content if

```math
\sum_{h:H_h\in C}p_h
\geq
1-\alpha.
```

### Definition 35.2 — Posterior Probability Ordering

Choose an ordering of historical hypotheses such that

```math
p_{(1)}\geq p_{(2)}\geq\cdots\geq p_{(K)}.
```

Define the cumulative ordered posterior mass by

```math
S_r=\sum_{i=1}^{r}p_{(i)}.
```

Let

```math
r^\ast
=
\min\{r:S_r\geq1-\alpha\}.
```

Such an index exists because

```math
S_K=1.
```

### Theorem 35.1 — Minimum-Cardinality Credible Set

The subset containing the r-star largest posterior
probabilities has the smallest possible cardinality
among credible sets with posterior mass at least
one minus alpha.

### Proof

By construction,

```math
S_{r^\ast}\geq1-\alpha.
```

Therefore, the selected subset is a credible set.

Suppose another subset contains r histories,
where

```math
r<r^\ast.
```

The sum of any r posterior coordinates cannot
exceed the sum of the r largest coordinates.

Thus,

```math
\sum_{h:H_h\in C}p_h
\leq
\sum_{i=1}^{r}p_{(i)}
=
S_r.
```

By minimality of r-star,

```math
S_r<1-\alpha.
```

Consequently, every subset with fewer than r-star
histories fails to attain the required posterior
probability content.

The selected subset therefore has minimum
possible cardinality.

**Q.E.D.**

### Corollary 35.1 — Discrete Posterior Overshoot

The credible set may contain more posterior mass
than the requested target because individual
candidate probabilities are indivisible.

In general,

```math
S_{r^\ast}\neq1-\alpha.
```

Exact equality is not guaranteed.

### Remark 35.1 — Ties and Nonuniqueness

If several histories share the same posterior
probability at the selection boundary,
multiple minimum-cardinality credible sets
may exist.

A deterministic tie convention may be used
when a unique returned subset is required.

Alternatively, all tied boundary histories may
be included, producing a potentially larger
credible set.

### Remark 35.2 — Probability Content Versus Physical Coverage

A historical credible set contains a specified
posterior probability under the supplied
historical model.

It does not guarantee that the actual real-world
history is among its members if the candidate
space or likelihood is misspecified.

---

## 36. Posterior Credible Intervals for Historical Age

Suppose a scalar historical age has posterior
cumulative distribution F.

Define the lower quantile function by

```math
Q_T(u)=
\inf\{t:F(t)\geq u\},
\qquad u\in(0,1).
```

For a finite posterior age distribution, this
quantile is attained at a supported age.

Define the equal-tail interval by

```math
I_\alpha=
\left[
Q_T\left(\frac{\alpha}{2}\right),
Q_T\left(1-\frac{\alpha}{2}\right)
\right].
```

### Theorem 36.1 — Posterior Probability Content

The equal-tail interval satisfies

```math
P(T\in I_\alpha\mid x_O)\geq1-\alpha.
```

### Proof

Let the lower endpoint be l and the upper
endpoint be u.

By the definition of the lower quantile,

```math
P(T<l\mid x_O)
=
F(l^-)
\leq
\frac{\alpha}{2}.
```

Similarly,

```math
F(u)\geq1-\frac{\alpha}{2}.
```

Therefore,

```math
P(T>u\mid x_O)
=
1-F(u)
\leq
\frac{\alpha}{2}.
```

The complement of the closed interval consists
of these two disjoint tail events.

Consequently,

```math
P(T\notin[l,u]\mid x_O)
=
P(T<l\mid x_O)+P(T>u\mid x_O).
```

Applying the tail bounds,

```math
P(T\notin[l,u]\mid x_O)
\leq
\frac{\alpha}{2}+\frac{\alpha}{2}
=
\alpha.
```

Taking complements gives

```math
P(T\in[l,u]\mid x_O)\geq1-\alpha.
```

**Q.E.D.**

### Remark 36.1 — Discreteness and Interval Length

A discrete equal-tail credible interval may
contain more than the requested probability mass.

It is not necessarily the shortest interval
with the required posterior probability.

It also need not correspond to a minimum-cardinality
set of supported candidate ages.

These are distinct optimisation problems.

### Remark 36.2 — Multimodal Age Distributions

A credible interval may span regions containing
little or no posterior probability.

For multimodal historical age distributions,
a disconnected credible set may communicate
the posterior structure more accurately than
a single interval.

---

## 37. Credible-Set Coverage Under the Generative Model

Let C(X) be a measurable observation-dependent
subset of the historical hypothesis space.

Suppose its posterior probability content satisfies

```math
P(H\in C(X)\mid X)\geq1-\alpha
```

almost surely under the specified model.

### Theorem 37.1 — Prior-Predictive Coverage

The unconditional coverage satisfies

```math
P(H\in C(X))\geq1-\alpha.
```

### Proof

Apply the law of iterated expectations to the
coverage indicator:

```math
P(H\in C(X))
=
\mathbb E[
\mathbf 1_{\{H\in C(X)\}}
].
```

Conditioning on X,

```math
P(H\in C(X))
=
\mathbb E_X
[
P(H\in C(X)\mid X)
].
```

By the assumed posterior probability content,

```math
P(H\in C(X)\mid X)\geq1-\alpha
```

almost surely.

Taking expectations yields

```math
P(H\in C(X))\geq1-\alpha.
```

**Q.E.D.**

### Remark 37.1 — Coverage Is Model-Dependent

The theorem establishes unconditional coverage
under the specified joint historical and
observation model.

It does not establish the same coverage separately
for every fixed true historical hypothesis.

Nor does it establish empirical coverage under
a misspecified external data-generating process.

Bayesian posterior probability and frequentist
conditional coverage must not be treated as
automatically interchangeable.

---

## 38. Credible Sets as Decision Actions

Suppose the decision action is to return a subset C
of the historical hypothesis space.

Define the loss by

```math
\mathcal L(C,H_h)
=
c|C|+
\mathbf 1_{\{H_h\notin C\}},
```

where c is a strictly positive cost associated
with including one candidate.

### Theorem 38.1 — Optimal Cost-Penalised Historical Set

If every subset, including the empty set, is
admissible, an optimal action includes every
history satisfying

```math
p_h>c
```

and excludes every history satisfying

```math
p_h<c.
```

Histories with posterior probability equal to c
may be included or excluded without changing
conditional risk.

### Proof

The conditional risk is

```math
R(C)
=
c|C|+
P(H\notin C\mid x_O).
```

Using posterior complementarity,

```math
R(C)
=
c|C|+
1-\sum_{h:H_h\in C}p_h.
```

Since the set cardinality is the sum of one
over all included histories,

```math
R(C)
=
1+
\sum_{h:H_h\in C}(c-p_h).
```

Each history contributes independently to this
sum when it is included.

Including a history decreases risk when

```math
c-p_h<0.
```

It increases risk when

```math
c-p_h>0.
```

It leaves risk unchanged when

```math
c-p_h=0.
```

The stated inclusion rule therefore minimises
the complete conditional risk.

**Q.E.D.**

### Remark 38.1 — Fixed Coverage Versus Penalised Set Size

The cost-penalised optimal set need not satisfy
a specified posterior coverage target.

Minimum-cardinality credible sets and
cost-penalised decision sets solve different
mathematical optimisation problems.

---

## 39. Bayesian Classification with Abstention

Suppose the decision action space contains the
K historical hypotheses and an additional action

```math
a_{\mathrm{reject}}.
```

This action represents abstaining from a definitive
historical classification.

Use ordinary zero-one classification loss for
historical predictions.

Assign abstention a constant loss

```math
c\in[0,1].
```

### Theorem 39.1 — Optimal Abstention Rule

Let

```math
p_{\max}=\max_hp_h(x_O).
```

A MAP classification is optimal when

```math
p_{\max}\geq1-c.
```

Abstention is optimal when

```math
p_{\max}\leq1-c.
```

At equality, both actions have the same
conditional risk.

### Proof

The minimum conditional risk among ordinary
classification actions is

```math
R_{\mathrm{class}}^\ast=1-p_{\max}.
```

The abstention loss is constant across true
historical hypotheses.

Consequently,

```math
R_{\mathrm{reject}}
=
\sum_hp_hc.
```

Using posterior normalisation,

```math
R_{\mathrm{reject}}=c.
```

Classification is at least as desirable as
abstention when

```math
1-p_{\max}\leq c.
```

Rearranging,

```math
p_{\max}\geq1-c.
```

Conversely, abstention is at least as desirable
as classification when

```math
1-p_{\max}\geq c,
```

which is equivalent to

```math
p_{\max}\leq1-c.
```

Equality gives equal conditional risks.

**Q.E.D.**

### Corollary 39.1 — Minimum Risk with Abstention

```math
R^\ast_{\mathrm{abstain}}
=
\min\{c,1-p_{\max}\}.
```

### Worked Example

Suppose the abstention cost is

```math
c=0.10.
```

The classification threshold is

```math
1-c=0.90.
```

A definitive historical classification is therefore
optimal under this loss function only when the
maximum posterior probability is at least 0.90.

### Remark 39.1 — Confidence Thresholds and Model Adequacy

A posterior-based abstention rule does not
automatically detect observations that are poorly
explained by every supplied historical hypothesis.

As established in

[Bayesian Posterior Inversion](06-bayes.md),

a misspecified candidate set can produce a highly
concentrated posterior despite extremely small
absolute likelihoods for every candidate.

Reliable model rejection may require additional
model-adequacy diagnostics.

The abstention rule derived here addresses
conditional decision risk within the supplied model.

---

## 40. Value of Additional Historical Information

Consider two nested information sets represented
by sigma-algebras

```math
\mathscr F\subseteq\mathscr G.
```

The larger information set contains everything
available in the smaller information set.

For each history, define

```math
p_h^{\mathscr F}
=
P(H=H_h\mid\mathscr F)
```

and

```math
p_h^{\mathscr G}
=
P(H=H_h\mid\mathscr G).
```

Assume a finite nonempty action space and finite
nonnegative losses.

Define the minimum conditional decision risk by

```math
R^\ast(p)
=
\min_a\sum_hp_h\mathcal L(a,H_h).
```

### Theorem 40.1 — Concavity of Minimum Posterior Risk

The function R-star is concave on the
probability simplex.

### Proof

Let p and q be posterior probability vectors
and choose

```math
\theta\in[0,1].
```

For any action a,

```math
R(a\mid\theta p+(1-\theta)q)
=
\theta R(a\mid p)+(1-\theta)R(a\mid q).
```

By definition of minimum risk,

```math
R(a\mid p)\geq R^\ast(p)
```

and

```math
R(a\mid q)\geq R^\ast(q).
```

Consequently,

```math
R(a\mid\theta p+(1-\theta)q)
\geq
\theta R^\ast(p)+(1-\theta)R^\ast(q).
```

This inequality holds for every admissible action.

Taking the minimum over actions gives

```math
R^\ast(\theta p+(1-\theta)q)
\geq
\theta R^\ast(p)+(1-\theta)R^\ast(q).
```

This establishes concavity.

**Q.E.D.**

### Theorem 40.2 — Additional Information Cannot Increase Expected Bayes Risk

```math
\mathbb E[
R^\ast(p^{\mathscr G})
\mid\mathscr F
]
\leq
R^\ast(p^{\mathscr F}).
```

**Equation (21).**

### Proof

The posterior probabilities are conditional
expectations of historical indicator variables.

By the tower property,

```math
\mathbb E[
p_h^{\mathscr G}
\mid\mathscr F
]
=
p_h^{\mathscr F}.
```

Applying this identity coordinatewise,

```math
\mathbb E[
p^{\mathscr G}
\mid\mathscr F
]
=
p^{\mathscr F}.
```

By Theorem 40.1, minimum posterior risk is concave.

Conditional Jensen's inequality therefore gives

```math
\mathbb E[
R^\ast(p^{\mathscr G})
\mid\mathscr F
]
\leq
R^\ast
\left(
\mathbb E[
p^{\mathscr G}
\mid\mathscr F
]
\right).
```

Substituting the tower-property identity establishes

```math
\mathbb E[
R^\ast(p^{\mathscr G})
\mid\mathscr F
]
\leq
R^\ast(p^{\mathscr F}).
```

**Q.E.D.**

### Corollary 40.1 — Expected Classification Improvement

Under zero-one classification loss,

```math
R^\ast(p)=1-\max_hp_h.
```

Consequently,

```math
\mathbb E[
\max_hp_h^{\mathscr G}
\mid\mathscr F
]
\geq
\max_hp_h^{\mathscr F}.
```

Additional correctly modelled information cannot
reduce the expected optimal classification accuracy.

### Corollary 40.2 — Expected Value of Sample Information

Define the conditional value of the additional
information by

```math
\mathrm{EVSI}
=
R^\ast(p^{\mathscr F})
-
\mathbb E[
R^\ast(p^{\mathscr G})
\mid\mathscr F
].
```

Then

```math
\mathrm{EVSI}\geq0.
```

### Remark 40.1 — Cost of Acquiring Evidence

If obtaining the additional information incurs
a known conditional cost c, measured in the same
units as the decision loss, its net expected
value is

```math
\mathrm{EVSI}-c.
```

Additional information may therefore be
decision-theoretically useful without being
economically or practically worthwhile.

### Remark 40.2 — Individual Posterior Confidence

The theorem concerns expected optimal risk.

It does not imply that every new observation
must increase the largest posterior probability.

An informative observation can reveal ambiguity
that was not apparent from the earlier evidence.

The realised posterior may become less concentrated
even though additional information is beneficial
in expectation.

---

## 41. Expected Reduction in Squared Historical Estimation Risk

Let T be a finite-valued historical age variable
defined on the candidate historical space.

For nested information sets,

```math
\mathscr F\subseteq\mathscr G,
```

define

```math
m_{\mathscr F}
=
\mathbb E[T\mid\mathscr F]
```

and

```math
m_{\mathscr G}
=
\mathbb E[T\mid\mathscr G].
```

### Theorem 41.1 — Conditional Total Variance Decomposition

```math
\mathrm{Var}(T\mid\mathscr F)
=
\mathbb E[
\mathrm{Var}(T\mid\mathscr G)
\mid\mathscr F
]
+
\mathrm{Var}(m_{\mathscr G}\mid\mathscr F).
```

**Equation (22).**

### Proof

Decompose the residual:

```math
T-m_{\mathscr F}
=
(T-m_{\mathscr G})
+
(m_{\mathscr G}-m_{\mathscr F}).
```

Squaring gives

```math
(T-m_{\mathscr F})^2
=
(T-m_{\mathscr G})^2
+
2(T-m_{\mathscr G})
(m_{\mathscr G}-m_{\mathscr F})
+
(m_{\mathscr G}-m_{\mathscr F})^2.
```

Take the conditional expectation given the
larger information set.

Both conditional means are measurable with
respect to that larger information set.

The cross term vanishes because

```math
\mathbb E[
T-m_{\mathscr G}
\mid\mathscr G
]=0.
```

Consequently,

```math
\mathbb E[
(T-m_{\mathscr F})^2
\mid\mathscr G
]
=
\mathrm{Var}(T\mid\mathscr G)
+
(m_{\mathscr G}-m_{\mathscr F})^2.
```

Take conditional expectation given the smaller
information set.

The tower property gives

```math
\mathrm{Var}(T\mid\mathscr F)
=
\mathbb E[
\mathrm{Var}(T\mid\mathscr G)
\mid\mathscr F
]
+
\mathbb E[
(m_{\mathscr G}-m_{\mathscr F})^2
\mid\mathscr F
].
```

Again by the tower property,

```math
\mathbb E[m_{\mathscr G}\mid\mathscr F]
=
m_{\mathscr F}.
```

Therefore, the final term is the conditional
variance of the larger-information posterior mean.

This establishes Equation (22).

**Q.E.D.**

### Corollary 41.1 — Expected Posterior Variance Reduction

Since every variance is nonnegative,

```math
\mathbb E[
\mathrm{Var}(T\mid\mathscr G)
\mid\mathscr F
]
\leq
\mathrm{Var}(T\mid\mathscr F).
```

### Corollary 41.2 — Squared Error Value of Information

Because posterior variance is the minimum
conditional squared estimation risk,

```math
\mathrm{EVSI}_2
=
\mathrm{Var}(m_{\mathscr G}\mid\mathscr F)
\geq0.
```

This provides an exact mathematical expression
for the expected benefit of additional information
under squared historical estimation loss.

---

## 42. Decision Stability Under Posterior Perturbations

Let p and q be two posterior probability
distributions over the same finite historical space.

Define their total variation distance by

```math
D_{\mathrm{TV}}(p,q)
=
\frac{1}{2}\sum_{h=1}^{K}|p_h-q_h|.
```

### Lemma 42.1 — Coordinate Perturbation Bound

For every historical coordinate,

```math
|p_h-q_h|
\leq D_{\mathrm{TV}}(p,q).
```

### Proof

Define

```math
d_h=p_h-q_h.
```

Since both distributions are normalised,

```math
\sum_hd_h=0.
```

Consequently, the total positive deviation equals
the magnitude of the total negative deviation.

Each is equal to half the sum of all absolute
deviations:

```math
\sum_{h:d_h>0}d_h
=
\sum_{h:d_h<0}(-d_h)
=
D_{\mathrm{TV}}(p,q).
```

The magnitude of any individual positive or
negative deviation cannot exceed the total
deviation of its corresponding sign.

Therefore,

```math
|d_h|\leq D_{\mathrm{TV}}(p,q).
```

**Q.E.D.**

### Definition 42.1 — MAP Probability Margin

Suppose K is at least two and history a is the
unique maximum-posterior hypothesis under p.

Define

```math
\gamma_p
=
p_a-\max_{b\neq a}p_b.
```

Uniqueness implies

```math
\gamma_p>0.
```

### Theorem 42.1 — Sufficient MAP Stability Condition

If

```math
\gamma_p>2D_{\mathrm{TV}}(p,q),
```

then history a remains the unique maximum-posterior
hypothesis under q.

**Equation (23).**

### Proof

For any competing history b,

```math
q_a-q_b
=
p_a-p_b+(q_a-p_a)-(q_b-p_b).
```

Therefore,

```math
q_a-q_b
\geq
p_a-p_b
-
|q_a-p_a|
-
|q_b-p_b|.
```

By Lemma 42.1,

```math
|q_a-p_a|
\leq D_{\mathrm{TV}}(p,q)
```

and

```math
|q_b-p_b|
\leq D_{\mathrm{TV}}(p,q).
```

Consequently,

```math
q_a-q_b
\geq
p_a-p_b-2D_{\mathrm{TV}}(p,q).
```

By definition of the margin,

```math
p_a-p_b\geq\gamma_p.
```

Therefore,

```math
q_a-q_b
\geq
\gamma_p-2D_{\mathrm{TV}}(p,q).
```

Under the assumed strict inequality, the
right-hand side is strictly positive.

Thus,

```math
q_a>q_b
```

for every competitor.

History a remains the unique maximum-posterior
hypothesis.

**Q.E.D.**

### Remark 42.1 — Sufficient Rather Than Necessary

The stability condition is sufficient.

Failure to satisfy it does not prove that the
MAP decision changes.

It means only that this particular bound does
not certify invariance of the decision.

The complete prior sensitivity analysis is
developed in

[Prior Perturbation and Sensitivity](11-prior-sensitivity.md).

---

## 43. General Decision Risk Stability

Suppose the loss associated with a fixed action
a is bounded across candidate histories:

```math
L_{\min}(a)
\leq
\mathcal L(a,H_h)
\leq
L_{\max}(a).
```

Define its loss range by

```math
\Delta_L(a)
=
L_{\max}(a)-L_{\min}(a).
```

### Theorem 43.1 — Total Variation Risk Bound

For two posterior distributions p and q,

```math
|R(a\mid p)-R(a\mid q)|
\leq
\Delta_L(a)D_{\mathrm{TV}}(p,q).
```

**Equation (24).**

### Proof

The risk difference is

```math
R(a\mid p)-R(a\mid q)
=
\sum_h(p_h-q_h)\mathcal L(a,H_h).
```

Because

```math
\sum_h(p_h-q_h)=0,
```

subtracting a common constant from every loss
does not alter the risk difference.

Define the shifted loss by

```math
\widetilde L_h
=
\mathcal L(a,H_h)-L_{\min}(a).
```

Then

```math
0\leq\widetilde L_h\leq\Delta_L(a).
```

The risk difference becomes

```math
\sum_h(p_h-q_h)\widetilde L_h.
```

Write

```math
d_h=p_h-q_h.
```

For an upper bound, omit the nonpositive
contributions associated with negative d-h:

```math
\sum_hd_h\widetilde L_h
\leq
\sum_{h:d_h>0}d_h\widetilde L_h.
```

Since the shifted losses are bounded by the
loss range,

```math
\sum_{h:d_h>0}d_h\widetilde L_h
\leq
\Delta_L(a)\sum_{h:d_h>0}d_h.
```

The sum of positive probability deviations equals
the total variation distance.

Therefore,

```math
R(a\mid p)-R(a\mid q)
\leq
\Delta_L(a)D_{\mathrm{TV}}(p,q).
```

Interchanging p and q establishes the opposite
bound.

Combining both bounds proves the result.

**Q.E.D.**

### Corollary 43.1 — Uniform Risk Perturbation Bound

Suppose the action space is finite and every
action's loss range is bounded by a common
constant B:

```math
\Delta_L(a)\leq B.
```

Then

```math
|R(a\mid p)-R(a\mid q)|
\leq
BD_{\mathrm{TV}}(p,q)
```

for every action.

### Corollary 43.2 — Optimal Risk Stability

Under the same assumptions,

```math
|R^\ast(p)-R^\ast(q)|
\leq
BD_{\mathrm{TV}}(p,q).
```

### Proof

Let a-q minimise the conditional risk under q.

Then

```math
R^\ast(p)
\leq
R(a_q\mid p).
```

Applying the uniform risk bound,

```math
R(a_q\mid p)
\leq
R(a_q\mid q)+BD_{\mathrm{TV}}(p,q).
```

Since a-q is optimal under q,

```math
R(a_q\mid q)=R^\ast(q).
```

Consequently,

```math
R^\ast(p)-R^\ast(q)
\leq
BD_{\mathrm{TV}}(p,q).
```

Interchanging p and q proves the reverse bound.

**Q.E.D.**

### Corollary 43.3 — Regret Under a Perturbed Posterior

Let a-p minimise conditional risk under p and
let a-q minimise conditional risk under q.

Then

```math
R(a_q\mid p)-R(a_p\mid p)
\leq
2BD_{\mathrm{TV}}(p,q).
```

### Proof

Decompose the regret:

```math
R(a_q\mid p)-R(a_p\mid p)
=
[R(a_q\mid p)-R(a_q\mid q)]
+
[R(a_q\mid q)-R(a_p\mid q)]
+
[R(a_p\mid q)-R(a_p\mid p)].
```

The middle term is nonpositive because a-q
minimises risk under q.

The first and third terms are each bounded
above by B times the total variation distance.

Consequently,

```math
R(a_q\mid p)-R(a_p\mid p)
\leq
2BD_{\mathrm{TV}}(p,q).
```

**Q.E.D.**

### Mathematical Interpretation

Small changes in posterior probabilities imply
bounded changes in expected decision loss when
the loss ranges are bounded.

This provides a quantitative connection between
posterior robustness and decision robustness.

The bound does not require the chosen action
itself to remain unchanged.

---

## 44. Observation Perturbations and Pairwise Decision Stability

For distinct supported historical means, the
posterior log-odds are affine:

```math
r_{ab}(x)=\beta_{ab}^\top x+c_{ab}.
```

Suppose the observation is perturbed by

```math
x'=x+\Delta x.
```

### Theorem 44.1 — Exact Log-Odds Perturbation

```math
r_{ab}(x')-r_{ab}(x)
=
\beta_{ab}^\top\Delta x.
```

### Proof

Substituting the perturbed observation gives

```math
r_{ab}(x')
=
\beta_{ab}^\top(x+\Delta x)+c_{ab}.
```

Subtracting the original log-odds,

```math
r_{ab}(x')-r_{ab}(x)
=
\beta_{ab}^\top(x+\Delta x)
-
\beta_{ab}^\top x.
```

By linearity,

```math
r_{ab}(x')-r_{ab}(x)
=
\beta_{ab}^\top\Delta x.
```

**Q.E.D.**

### Corollary 44.1 — Euclidean Perturbation Bound

By the Cauchy-Schwarz inequality,

```math
|r_{ab}(x')-r_{ab}(x)|
\leq
\|\beta_{ab}\|_2\|\Delta x\|_2.
```

### Corollary 44.2 — Noise-Weighted Perturbation Bound

In whitened coordinates,

```math
|r_{ab}(z')-r_{ab}(z)|
\leq
d_{ab}\|z'-z\|_2.
```

### Proof

The whitened log-odds coefficient is

```math
\nu_a-\nu_b.
```

Its Euclidean norm equals the Mahalanobis
separation d-ab.

Applying the Cauchy-Schwarz inequality proves
the bound.

**Q.E.D.**

### Theorem 44.2 — Pairwise Preference Stability

Suppose history a is strictly preferred to
history b at observation z:

```math
r_{ab}(z)>0.
```

If

```math
d_{ab}\|z'-z\|_2<r_{ab}(z),
```

then

```math
r_{ab}(z')>0.
```

Consequently, history a remains strictly preferred
to history b.

### Proof

By Corollary 44.2,

```math
r_{ab}(z')
\geq
r_{ab}(z)-d_{ab}\|z'-z\|_2.
```

The assumed inequality makes the right-hand side
strictly positive.

Therefore,

```math
r_{ab}(z')>0.
```

**Q.E.D.**

---

## 45. Distance to a Pairwise Decision Boundary

Suppose the whitened historical means differ.

The decision boundary has the affine form

```math
r_{ab}(z)=v^\top z+c=0,
```

where

```math
v=\nu_a-\nu_b.
```

### Theorem 45.1 — Exact Distance to the Pairwise Boundary

The Euclidean distance from z to the
equal-posterior hyperplane is

```math
\mathrm{dist}(z,\mathcal D_{ab})
=
\frac{|r_{ab}(z)|}{d_{ab}}.
```

**Equation (25).**

### Proof

Let u be a displacement taking z to the
decision hyperplane.

Then

```math
r_{ab}(z+u)=0.
```

Using the affine representation,

```math
r_{ab}(z)+v^\top u=0.
```

Therefore,

```math
v^\top u=-r_{ab}(z).
```

Taking absolute values and applying
Cauchy-Schwarz,

```math
|r_{ab}(z)|
=
|v^\top u|
\leq
\|v\|_2\|u\|_2.
```

Hence every displacement reaching the boundary
satisfies

```math
\|u\|_2
\geq
\frac{|r_{ab}(z)|}{\|v\|_2}.
```

Now define

```math
u^\ast
=
-\frac{r_{ab}(z)}{\|v\|_2^2}v.
```

Then

```math
v^\top u^\ast
=
-\frac{r_{ab}(z)}{\|v\|_2^2}
v^\top v
=
-r_{ab}(z).
```

Thus this displacement reaches the boundary.

Its norm is

```math
\|u^\ast\|_2
=
\frac{|r_{ab}(z)|}{\|v\|_2}.
```

The lower bound is therefore attained.

Since

```math
\|v\|_2=d_{ab},
```

the stated distance follows.

**Q.E.D.**

### Corollary 45.1 — Multiclass Robustness Radius

Suppose a is the unique MAP history at z.

Define

```math
\rho_a(z)
=
\min_{\substack{b\in S_\pi\\d_{ab}>0}}
\frac{r_{ab}(z)}{d_{ab}}.
```

If there are no competitors with distinct observed
means, interpret the minimum as positive infinity.

Every perturbation satisfying

```math
\|z'-z\|_2<\rho_a(z)
```

preserves history a as the unique MAP history.

### Proof

For every competitor with positive Mahalanobis
separation, the perturbation condition implies

```math
d_{ab}\|z'-z\|_2<r_{ab}(z).
```

By Theorem 44.2, the corresponding posterior
preference remains strict.

Competitors with zero separation have constant
posterior log-odds by Theorem 9.1.

Their strict posterior preference therefore
remains unchanged under any observation perturbation.

Since history a remains strictly preferred to
every competitor, it remains the unique MAP history.

**Q.E.D.**

### Remark 45.1 — Scope of the Robustness Radius

This is a mathematical robustness result for
perturbations of the observed vector under fixed
candidate means, prior probabilities, covariance
and observation mask.

It is not a guarantee of robustness to incorrect
historical signatures, changes in missingness,
model misspecification or numerical computation errors.

It is not an implemented RBIA public diagnostic.

---

## 46. Worked Gaussian Decision Geometry Example

Consider a one-dimensional historical inverse problem
with two candidate means:

```math
m_1=0,\qquad m_2=4.
```

Let the shared measurement standard deviation be

```math
\sigma=2.
```

The measurement variance is

```math
\sigma^2=4.
```

Choose prior probabilities

```math
\pi_1=0.8,\qquad\pi_2=0.2.
```

### 46.1 — Residual Distances

For history 1,

```math
q_1=\frac{x^2}{4}.
```

For history 2,

```math
q_2=\frac{(x-4)^2}{4}.
```

### 46.2 — Log-Likelihood Contrast

Comparing history 2 with history 1,

```math
\log\frac{L_2}{L_1}
=
\frac{q_1-q_2}{2}.
```

Substituting,

```math
\log\frac{L_2}{L_1}
=
\frac{x^2-(x-4)^2}{8}.
```

Expanding,

```math
(x-4)^2=x^2-8x+16.
```

Consequently,

```math
\log\frac{L_2}{L_1}
=
\frac{8x-16}{8}
=
x-2.
```

### 46.3 — Posterior Log-Odds

The prior log-odds are

```math
\log\frac{\pi_2}{\pi_1}
=
\log\frac{0.2}{0.8}
=
-\log4.
```

Therefore,

```math
r_{21}(x)
=
x-2-\log4.
```

### 46.4 — Maximum Likelihood Boundary

The likelihoods are equal when

```math
x-2=0.
```

Consequently,

```math
x_{\mathrm{ML}}=2.
```

### 46.5 — Maximum-Posterior Boundary

The posteriors are equal when

```math
x-2-\log4=0.
```

Solving gives

```math
x_{\mathrm{MAP}}=2+\log4.
```

Numerically,

```math
x_{\mathrm{MAP}}\approx3.386294.
```

The stronger prior preference for history 1 shifts
the posterior classification boundary towards
history 2.

### 46.6 — Observation Between the Two Boundaries

Suppose

```math
x=3.
```

The log-likelihood ratio is

```math
\log\frac{L_2}{L_1}=1.
```

Consequently,

```math
\frac{L_2}{L_1}=e>1.
```

Maximum likelihood therefore selects history 2.

However, the posterior log-odds are

```math
r_{21}(3)=1-\log4.
```

Numerically,

```math
r_{21}(3)\approx-0.386294.
```

The posterior probability of history 2 is

```math
p_2(3)
=
\frac{1}{1+\exp[-(1-\log4)]}.
```

Equivalently,

```math
p_2(3)=\frac{e}{4+e}.
```

Numerically,

```math
p_2(3)\approx0.404610.
```

The complementary probability is

```math
p_1(3)\approx0.595390.
```

The MAP rule selects history 1.

### 46.7 — Cost-Sensitive Classification

Suppose incorrectly selecting history 2 carries
four times the loss of incorrectly selecting
history 1.

The relevant posterior threshold for selecting
history 2 is

```math
p_2\geq\frac{4}{4+1}=0.8.
```

Equivalently,

```math
r_{21}(x)\geq\log4.
```

Substituting the posterior log-odds,

```math
x-2-\log4\geq\log4.
```

Therefore,

```math
x\geq2+2\log4.
```

Numerically,

```math
x\geq4.772589.
```

The cost-sensitive rule requires stronger
observational evidence before selecting history 2.

### Mathematical Interpretation

The same Gaussian historical observation model
produces three different decision boundaries:

| Decision rule | Boundary |
|---|---:|
| Maximum likelihood | 2.000000 |
| Maximum a posteriori | 3.386294 |
| Specified asymmetric loss | 4.772589 |

The likelihood model, historical means and measurement
noise remain unchanged.

Only the decision objective and prior influence differ.

---

## 47. Worked Example of Historical Event Aggregation

Consider four mutually exclusive historical hypotheses
describing possible combinations of two events.

| History | Event A | Event B | Posterior probability |
|---|---|---|---:|
| H₁ | Absent | Absent | 0.35 |
| H₂ | Present | Absent | 0.30 |
| H₃ | Absent | Present | 0.10 |
| H₄ | Present | Present | 0.25 |

The posterior probabilities sum to one.

### 47.1 — Complete Historical MAP Estimate

The largest individual posterior probability is

```math
p_1=0.35.
```

Therefore, complete-history MAP classification
selects H₁.

### 47.2 — Posterior Probability of Event A

Event A is present in histories H₂ and H₄.

Consequently,

```math
P(A\mid x_O)
=
p_2+p_4.
```

Substituting,

```math
P(A\mid x_O)=0.30+0.25=0.55.
```

### 47.3 — Posterior Probability of Event B

Event B is present in histories H₃ and H₄.

Therefore,

```math
P(B\mid x_O)
=
p_3+p_4.
```

Substituting,

```math
P(B\mid x_O)=0.10+0.25=0.35.
```

### 47.4 — Joint Event Presence Probability

Both events are present only in history H₄.

Consequently,

```math
P(A\cap B\mid x_O)=0.25.
```

### 47.5 — Individual Event Decisions

Under equal false-positive and false-negative
costs, an event-presence declaration is optimal
when its posterior presence probability is
at least one-half.

For event A,

```math
0.55>0.5.
```

The optimal event-level decision is presence.

For event B,

```math
0.35<0.5.
```

The optimal event-level decision is absence.

### 47.6 — Complete-History Versus Event-Level Loss

Under additive zero-one loss for the two individual
event declarations, the conditional risk of declaring
both events absent is

```math
R_{00}=P(A\mid x_O)+P(B\mid x_O).
```

Thus,

```math
R_{00}=0.55+0.35=0.90.
```

The conditional risk of declaring event A present
and event B absent is

```math
R_{10}
=
P(A^c\mid x_O)+P(B\mid x_O).
```

Therefore,

```math
R_{10}=0.45+0.35=0.80.
```

The second declaration has smaller expected
event-level loss.

However, H₁ remains optimal under zero-one loss
on the entire historical configuration.

This example demonstrates why joint historical
classification and individual event reconstruction
must distinguish their respective loss functions.

---

## 48. Decision Theory Under Complete Missingness

Suppose

```math
O=\varnothing.
```

Under the fixed-mask or ignorable-missingness
assumption,

```math
p_h(x_\varnothing)=\pi_h.
```

### Proposition 48.1 — Prior-Only Bayes Decisions

The optimal action becomes

```math
a^\ast
\in
\arg\min_{a\in\mathcal A}
\sum_{h=1}^{K}\pi_h\mathcal L(a,H_h).
```

### Proof

The conditional risk is

```math
R(a\mid x_\varnothing)
=
\sum_hp_h(x_\varnothing)\mathcal L(a,H_h).
```

Since the posterior equals the prior, substitution
gives

```math
R(a\mid x_\varnothing)
=
\sum_h\pi_h\mathcal L(a,H_h).
```

Minimising this expression over the action space
establishes the result.

**Q.E.D.**

### Corollary 48.1 — Prior-Only MAP Decision

```math
\widehat h_{\mathrm{MAP}}
\in
\arg\max_h\pi_h.
```

### Corollary 48.2 — Prior-Only Squared Age Estimate

```math
\widehat t_{\mathrm{mean}}
=
\sum_h\pi_ht_h.
```

### Corollary 48.3 — Prior-Only Absolute Age Estimate

Any median of the prior-induced age distribution
minimises expected absolute temporal loss.

### Remark 48.1 — Absence of Observational Evidence

A prior-only optimal decision is a valid consequence
of the specified decision problem.

It does not constitute historical evidence recovered
from present-day measurements.

If the missingness pattern is itself informative,
the correct posterior may differ from the prior.

That case requires the additional missingness
analysis developed in

[Missing-Data Marginalisation](08-missing-data.md).

---

## 49. Statistical Decision Theory and Historical Accuracy

The preceding mathematical development establishes
optimality relative to specific losses.

The following distinction is fundamental.

### Historical Classification

Exact-match historical classification treats every
incorrect candidate label as one unit of loss.

A slightly incorrect event age and an extremely
incorrect event age can therefore incur the same
classification loss.

### Absolute Temporal Estimation

Absolute temporal loss measures the magnitude of
the historical age error:

```math
|a-t_h|.
```

Larger temporal discrepancies receive greater loss.

### Squared Temporal Estimation

Squared temporal loss increases quadratically:

```math
(a-t_h)^2.
```

Large temporal errors are penalised more strongly.

### Asymmetric Temporal Estimation

Asymmetric loss distinguishes underestimation
from overestimation.

The optimal decision becomes a posterior quantile
determined by the relative costs.

### Proposition 49.1 — Absence of a Universal Optimal Summary

There is no single posterior summary that
necessarily minimises all of these loss functions.

### Proof by Counterexample

The worked example in Section 33 establishes that
for one posterior age distribution,

```math
\widehat t_{\mathrm{MAP}}=0,
```

```math
\widehat t_{\mathrm{median}}=10,
```

and

```math
\widehat t_{\mathrm{mean}}=8.5.
```

These are distinct.

The MAP estimate uniquely minimises the
exact-match age loss in that example.

The median minimises absolute temporal loss.

The mean uniquely minimises squared temporal loss.

No single action simultaneously equals all three
distinct optimal estimates.

Therefore, a universally optimal posterior summary
does not exist across these decision objectives.

**Q.E.D.**

### Mathematical Interpretation

The appropriate historical estimate must be selected
according to the scientific or practical objective.

Classification accuracy alone does not adequately
describe every historical reconstruction problem.

Similarly, a low temporal estimation error does not
necessarily imply accurate recovery of the complete
historical event configuration.

---

## 50. Prior Dependence and Model-Specific Decisions

Suppose the posterior is constructed using a
specified prior distribution and fixed likelihoods.

The resulting decisions inherit their dependence
on those prior probabilities.

For supported histories,

```math
r_{ab}
=
\log\frac{\pi_a}{\pi_b}
+
\log\frac{L_a}{L_b}.
```

A change in prior odds can alter posterior odds
without altering the observed measurements.

The consequences may include:

- Different maximum-posterior historical hypotheses.
- Different classification regions.
- Different posterior means.
- Different posterior medians.
- Different posterior credible sets.
- Different event-presence decisions.
- Different decisions under asymmetric losses.

### Proposition 50.1 — Observation-Invariant Prior Preference Under Equivalence

If two historical hypotheses have identical conditional
observation distributions, then observations cannot
change their relative posterior odds.

### Proof

Identical observation distributions under the shared
Gaussian model imply identical continuous likelihood
functions.

Therefore,

```math
\frac{L_a(x_O)}{L_b(x_O)}=1
```

for every observation.

By the posterior odds factorisation,

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}.
```

The relative posterior preference is consequently
determined entirely by the prior odds.

**Q.E.D.**

### Remark 50.1 — Scientific Interpretation

A Bayesian optimal decision among observationally
equivalent histories may be determined by prior
preference rather than recovered historical evidence.

The existence of an optimal decision must not
be confused with the existence of an identifiable
historical explanation.

---

## 51. Relationship to RBIA v0.1.3

The current RBIA implementation provides posterior
probability distributions over explicitly specified
historical hypotheses.

The relevant public interface includes:

- `ImprintModel`
- `ImprintModel.means`
- `ImprintModel.noise`
- `ImprintModel.prior`
- `ImprintModel.log_prior`
- `ImprintModel.names`
- `predict_proba`
- `iter_predict_proba`
- `equivalent_histories`
- `prior_sensitivity`

### 51.1 — Implemented Mathematical Foundation

The implemented posterior calculation corresponds
to the exact mathematical expression

```math
p_h=
\frac{\pi_he^{-q_h/2}}
{\sum_g\pi_ge^{-q_g/2}}.
```

The implementation evaluates numerically stable
representations of this expression subject to
binary64 representability constraints.

### 51.2 — Derived Decision Procedures

The following quantities can be constructed
mathematically from the returned posterior:

- Maximum-posterior historical classification.
- Posterior probabilities of composite events.
- Expected loss under a specified loss matrix.
- Posterior historical means.
- Posterior medians and quantiles.
- Posterior credible sets and intervals.
- Classification with abstention.
- Cost-sensitive historical decisions.

These operations require appropriate external
post-processing and, where relevant, knowledge
of the supplied candidate historical parameters.

### 51.3 — Decision Geometry

The affine discriminant equations and geometric
decision regions are exact mathematical consequences
of the shared Gaussian covariance assumption.

RBIA does not currently expose public functions
for constructing or visualising:

- Pairwise classification hyperplanes.
- Multiclass Voronoi cells.
- Weighted power diagrams.
- Decision-region polyhedra.
- Decision-boundary distances.
- Certified classification robustness radii.

### 51.4 — Finite-Precision Decision Limitations

Exact posterior orderings can be affected by
floating-point rounding.

In particular:

- Distinct exact probabilities may round to the
  same represented probability.
- Extremely small positive posterior values may
  round to zero.
- Near-tied decisions may be sensitive to numerical
  perturbations.
- Exact-arithmetic robustness bounds do not
  automatically certify floating-point decisions.

The numerical theory is developed further in

[Logarithmic Transformations](14-log-space.md)

and

[Finite-Precision Numerical Analysis](15-numerical-analysis.md).

### 51.5 — Relevant Implementation Documentation

- [Historical inference implementation](../../src/rbia/inference.py)
- [Prior and identifiability diagnostics](../../src/rbia/diagnostics.py)
- [Public API and numerical constraints](../api.md)
- [Verification report](../verification.md)
- [External empirical audit](../empirical.md)

The decision-theoretic results established here
are mathematical consequences of the specified
posterior model.

They are not claims that the current library
implements a complete statistical decision
analysis system.

---

## 52. Summary of Principal Mathematical Results

### 52.1 — Posterior Odds

```math
\frac{p_a}{p_b}
=
\frac{\pi_a}{\pi_b}
\frac{L_a}{L_b}.
```

### 52.2 — Gaussian Posterior Log-Odds

```math
\log\frac{p_a}{p_b}
=
\log\frac{\pi_a}{\pi_b}
+
\frac{q_b-q_a}{2}.
```

### 52.3 — Affine Decision Geometry

```math
\log\frac{p_a}{p_b}
=
\log\frac{\pi_a}{\pi_b}
+
(m_{a,O}-m_{b,O})^\top
\Sigma_O^{-1}
\left(
x_O-\frac{m_{a,O}+m_{b,O}}{2}
\right).
```

### 52.4 — General Bayesian Decision Rule

```math
a^\ast
\in
\arg\min_{a\in\mathcal A}
\sum_hp_h\mathcal L(a,H_h).
```

### 52.5 — Maximum A Posteriori Classification

```math
\widehat h_{\mathrm{MAP}}
\in
\arg\max_hp_h.
```

### 52.6 — Minimum Conditional Classification Risk

```math
R_{01}^\ast=1-\max_hp_h.
```

### 52.7 — Cost-Sensitive Binary Threshold

```math
p_1\geq
\frac{C_{12}}{C_{12}+C_{21}}.
```

### 52.8 — Squared Historical Estimation Loss

```math
\widehat t_{\mathrm{mean}}
=
\sum_hp_ht_h.
```

### 52.9 — Minimum Squared Temporal Risk

```math
R_2^\ast
=
\mathrm{Var}(T\mid x_O).
```

### 52.10 — Absolute Historical Estimation Loss

```math
F(\widehat t_{\mathrm{median}}^-)
\leq
\frac{1}{2}
\leq
F(\widehat t_{\mathrm{median}}).
```

### 52.11 — Asymmetric Historical Estimation Loss

```math
F(a^-)\leq\tau\leq F(a).
```

### 52.12 — Classification with Abstention

```math
p_{\max}\geq1-c
```

is the condition under which MAP classification
is at least as desirable as abstention.

### 52.13 — Expected Value of Additional Information

```math
\mathbb E[
R^\ast(p^{\mathscr G})
\mid\mathscr F
]
\leq
R^\ast(p^{\mathscr F}).
```

### 52.14 — MAP Stability

```math
\gamma_p>2D_{\mathrm{TV}}(p,q)
```

is sufficient to preserve the unique MAP decision.

### 52.15 — General Risk Stability

```math
|R(a\mid p)-R(a\mid q)|
\leq
\Delta_L(a)D_{\mathrm{TV}}(p,q).
```

### 52.16 — Distance to a Pairwise Decision Boundary

For distinct observed means,

```math
\mathrm{dist}(z,\mathcal D_{ab})
=
\frac{|r_{ab}(z)|}{d_{ab}}.
```

Each result is conditional on the assumptions
established in its respective mathematical section.

---

## 53. Mathematical Boundary Conditions

| Condition | Mathematical consequence |
|---|---|
| Equal positive prior probabilities | MAP equals maximum likelihood |
| Unequal prior probabilities | Posterior and likelihood rankings may differ |
| Shared Gaussian covariance | Pairwise posterior log-odds are affine |
| Distinct observed means | Pairwise equality defines a hyperplane |
| Identical means and equal priors | Pairwise posterior equality everywhere |
| Identical means and unequal priors | Constant strict posterior preference |
| Equal supported priors after whitening | Voronoi decision geometry |
| Unequal supported priors after whitening | Weighted power-diagram geometry |
| Zero prior probability | History cannot be a MAP maximiser |
| Single supported history | Its posterior probability equals one |
| Zero-one classification loss | MAP is optimal |
| Squared temporal loss | Posterior mean is optimal |
| Absolute temporal loss | Posterior median is optimal |
| Asymmetric absolute loss | Posterior quantile is optimal |
| Exact-match age loss | Posterior age mode is optimal |
| Finite candidate-constrained squared loss | Select an admissible age nearest the posterior mean |
| Multiple tied optimal actions | Decision need not be unique |
| Complete absence of observed features | Prior-only decision under ignorable missingness |
| Constant abstention cost | Classification threshold depends on rejection cost |
| Nested correctly modelled information | Expected minimum decision risk cannot increase |
| Large posterior decision margin | Greater certified resistance to bounded posterior perturbations |

These statements describe exact mathematical
properties rather than universal finite-precision
or empirical performance guarantees.

---

## 54. Mathematical and Statistical Limitations

The decision-theoretic framework does not establish:

- That the specified historical hypotheses exhaust
  the actual physical possibilities.
- That Gaussian likelihood assumptions are
  empirically correct.
- That prior probabilities are appropriately calibrated.
- That every event is structurally identifiable.
- That every historical age can be recovered.
- That the most probable history is physically correct.
- That posterior concentration establishes good
  absolute model fit.
- That MAP minimises every relevant historical loss.
- That posterior means correspond to admissible
  physical histories.
- That credible sets possess universal external
  coverage guarantees.
- That individual additional observations always
  increase posterior confidence.
- That decision stability under one perturbation
  implies stability under all perturbations.
- That classification geometry remains affine under
  history-dependent covariance.
- That arbitrary loss functions produce convex
  decision regions in observation space.
- That the computed floating-point posterior
  always preserves exact mathematical ordering.
- That RBIA establishes historical causation.
- That the decision procedures outperform
  alternative statistical methods.

Bayesian optimality is conditional on the supplied
probability model, admissible actions and specified
loss function.

If those assumptions are inappropriate, mathematically
optimal decisions under the model may nevertheless
be unsuitable for the real-world problem.

---

## 55. Conclusion

The finite Bayesian posterior constructed by RBIA
supports a rigorous mathematical decision framework.

The posterior odds decompose into prior odds and
conditional observation evidence:

```math
\frac{p_a}{p_b}
=
\frac{\pi_a}{\pi_b}
\frac{L_a}{L_b}.
```

Under shared Gaussian covariance, the resulting
log-odds are affine:

```math
r_{ab}(x)=\beta_{ab}^\top x+c_{ab}.
```

This establishes the mathematical structure of
pairwise hyperplanes and multiclass polyhedral
decision regions.

The posterior probability vector also defines
conditional expected loss:

```math
R(a\mid x_O)
=
\sum_hp_h(x_O)\mathcal L(a,H_h).
```

An optimal historical decision is therefore

```math
a^\ast(x_O)
\in
\arg\min_{a\in\mathcal A}R(a\mid x_O).
```

Different loss functions produce different
optimal posterior summaries:

```math
\text{Zero-one loss}\longrightarrow\text{Posterior mode},
```

```math
\text{Squared loss}\longrightarrow\text{Posterior mean},
```

```math
\text{Absolute loss}\longrightarrow\text{Posterior median},
```

and

```math
\text{Asymmetric absolute loss}
\longrightarrow
\text{Posterior quantile}.
```

These results establish that historical inference
and historical decision-making are related but
mathematically distinct operations.

RBIA supplies a probability distribution over
explicitly specified candidate histories.

The appropriate historical decision depends on
the purpose for which those probabilities are used.

The derived decision procedures do not eliminate
model uncertainty, guarantee historical correctness
or resolve structural non-identifiability.

They establish optimality under clearly defined
mathematical assumptions and decision objectives.

No claim is made that established Bayesian
decision-theoretic results are original
mathematical discoveries of RBIA.

---

## Mathematical References

The established mathematical subjects underlying
this document include:

- Bayesian probability theory.
- Likelihood-ratio transformations.
- Gaussian discriminant analysis.
- Affine geometry.
- Convex analysis.
- Voronoi diagrams.
- Power diagrams.
- Statistical decision theory.
- Conditional expected loss.
- Bayesian point estimation.
- Quantile estimation.
- Posterior credible sets.
- Conditional Jensen's inequality.
- Value of information.
- Total variation distance.
- Statistical robustness.

Suggested mathematical references:

- James O. Berger,
  Statistical Decision Theory and Bayesian Analysis.

- Morris H. DeGroot,
  Optimal Statistical Decisions.

- George Casella and Roger L. Berger,
  Statistical Inference.

- Christopher M. Bishop,
  Pattern Recognition and Machine Learning.

- Trevor Hastie, Robert Tibshirani and Jerome Friedman,
  The Elements of Statistical Learning.

- Stephen Boyd and Lieven Vandenberghe,
  Convex Optimization.

- Franz Aurenhammer,
  Power Diagrams: Properties, Algorithms and Applications.

- Roger Koenker,
  Quantile Regression.

- Andrew Gelman and colleagues,
  Bayesian Data Analysis.

The application of these established mathematical
principles to the RBIA historical inverse framework
is presented for theoretical completeness and clarity.

---

## Navigation

- [Return to Mathematical Foundations — Section 7](../theory.md#7-posterior-odds-and-decision-geometry)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 06 — Bayesian Posterior Inversion](06-bayes.md)
- [Next: 08 — Missing-Data Marginalisation](08-missing-data.md)
