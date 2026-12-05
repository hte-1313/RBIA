
# 01 — Formal Construction of the Finite Historical Inverse Problem

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 1](../theory.md#1-finite-historical-inverse-problem)
- [Mathematical proof index](README.md)
- [Next: Exponential imprint dynamics](02-exponential-dynamics.md)

---

## 1. Purpose and Mathematical Scope

This document establishes the formal mathematical construction of
Reverse Bayesian Imprinting Analysis as a finite probabilistic
inverse problem.

The objective is to establish the existence, normalisation,
uniqueness of the continuous density-ratio version, and stability
of the posterior distribution under explicitly stated assumptions.

The mathematical arguments concern exact real arithmetic.
Finite-precision computational considerations are treated separately.

The results are consequences of established probability theory,
measure theory and Bayesian inference.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| E | Number of historical events, when applicable |
| H | Latent historical random variable |
| X | Observable random vector |
| F | Historical forward operator |
| B | Bayesian inverse operator |
| m | Expected historical observation |
| π | Prior probability distribution |
| Σ | Observation covariance matrix |
| O | Set of observed-feature indices |
| U | Set of unavailable-feature indices |
| L | Historical likelihood |
| p | Posterior probability distribution |

All vectors are treated as column vectors unless explicitly
stated otherwise.

---

## 3. Fundamental Modelling Assumptions

### Assumption 1 — Finite Hypothesis Space

Let the number of candidate historical hypotheses satisfy

```math
K\in\mathbb N,\qquad K\geq1.
```

The historical hypothesis space is

```math
\mathcal H=\{H_1,H_2,\ldots,H_K\}.
```

The candidate histories are mutually exclusive and collectively
exhaustive within the specified model.

They are not necessarily exhaustive of every possible history
of the real system.

### Assumption 2 — Finite Observation Dimension

Let

```math
D\in\mathbb N,\qquad D\geq1.
```

Define the observation space

```math
\mathcal X=\mathbb R^D.
```

Each complete observation is represented by a vector

```math
x=(x_1,x_2,\ldots,x_D)^\top.
```

### Assumption 3 — Known Historical Forward Operator

Assume a specified mapping

```math
\mathcal F:\mathcal H\longrightarrow\mathbb R^D.
```

For each historical hypothesis,

```math
\mathcal F(H_h)=m_h.
```

The expected observations are finite and supplied to the model.

The forward operator is not assumed to be injective.

### Assumption 4 — Valid Prior Distribution

Let the unnormalised prior weights satisfy

```math
w_h\geq0,\qquad \sum_{h=1}^{K}w_h>0.
```

Define

```math
\pi_h=\frac{w_h}{\sum_{g=1}^{K}w_g}.
```

The resulting vector is

```math
\pi=(\pi_1,\ldots,\pi_K)^\top.
```

### Assumption 5 — Gaussian Observation Errors

Assume

```math
\varepsilon\sim\mathcal N_D(0,\Sigma),
```

independently of the latent history, where

```math
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2).
```

Every standard deviation is finite and strictly positive:

```math
\sigma_j>0,\qquad j=1,\ldots,D.
```

The covariance matrix is shared across all candidate histories.

### Assumption 6 — Fixed Model Parameters

The forward-model parameters, prior probabilities and observation
noise parameters are treated as fixed.

The present model does not automatically estimate unknown
historical signatures, decay rates, event strengths or
continuous event ages.

### Assumption 7 — Ignorable Missingness

Where only a subset of features is observed, inference is performed
using the corresponding marginal observation distribution.

Any missingness mechanism must be ignorable for the historical
inference under consideration.

A history-dependent missingness mechanism may introduce additional
evidence not represented by the current model.

---

## 4. Definition of the Probability Simplex

### Definition 4.1

The standard probability simplex in K coordinates is

```math
\Delta_{K-1}=\left\{p\in\mathbb R^K:p_h\geq0,\ \sum_{h=1}^{K}p_h=1\right\}.
```

Every element represents a categorical probability distribution
over the finite historical hypothesis space.

### Proposition 4.1 — Validity of Prior Normalisation

Under Assumption 4,

```math
\pi\in\Delta_{K-1}.
```

### Proof

Define the total prior weight

```math
W=\sum_{h=1}^{K}w_h.
```

By assumption,

```math
W>0.
```

For each historical hypothesis,

```math
\pi_h=\frac{w_h}{W}.
```

Since each weight is nonnegative,

```math
\pi_h\geq0.
```

Summing over the hypothesis space gives

```math
\sum_{h=1}^{K}\pi_h=\sum_{h=1}^{K}\frac{w_h}{W}.
```

Because W is independent of the summation index,

```math
\sum_{h=1}^{K}\pi_h=\frac{1}{W}\sum_{h=1}^{K}w_h.
```

Substituting the definition of W,

```math
\sum_{h=1}^{K}\pi_h=\frac{W}{W}=1.
```

Consequently,

```math
\pi\in\Delta_{K-1}.
```

**Q.E.D.**

### Corollary 4.1 — Uniform Prior

If every unnormalised prior weight is equal to the same positive
constant c, then

```math
w_h=c,\qquad c>0.
```

Hence,

```math
W=Kc.
```

Therefore,

```math
\pi_h=\frac{c}{Kc}=\frac{1}{K}.
```

The uniform distribution is a valid prior over the historical
hypothesis space.

---

## 5. Measure-Theoretic Construction of the Historical Space

### Definition 5.1 — Historical Probability Space

Since the historical hypothesis space is finite, define its
sigma-algebra as the power set

```math
\mathscr F_{\mathcal H}=2^{\mathcal H}.
```

For any subset

```math
C\subseteq\mathcal H,
```

define the prior probability measure

```math
P_{\mathcal H}(C)=\sum_{h:H_h\in C}\pi_h.
```

### Proposition 5.1 — Probability Measure Properties

The function

```math
P_{\mathcal H}:\mathscr F_{\mathcal H}\longrightarrow[0,1]
```

is a probability measure.

### Proof

#### Nonnegativity

Every prior probability is nonnegative. Therefore,

```math
P_{\mathcal H}(C)=\sum_{h:H_h\in C}\pi_h\geq0.
```

#### Normalisation

For the complete historical space,

```math
P_{\mathcal H}(\mathcal H)=\sum_{h=1}^{K}\pi_h=1.
```

#### Empty-set probability

The empty sum is zero:

```math
P_{\mathcal H}(\varnothing)=0.
```

#### Countable additivity

Let the sets

```math
C_1,C_2,\ldots
```

be pairwise disjoint subsets of the finite historical space.

Then every historical hypothesis belongs to at most one of these
sets.

Consequently,

```math
P_{\mathcal H}\left(\bigcup_{i=1}^{\infty}C_i\right)=\sum_{i=1}^{\infty}\sum_{h:H_h\in C_i}\pi_h.
```

Rearranging the sums gives

```math
P_{\mathcal H}\left(\bigcup_{i=1}^{\infty}C_i\right)=\sum_{i=1}^{\infty}P_{\mathcal H}(C_i).
```

Because the underlying historical space is finite, only finitely
many of the disjoint sets can be nonempty.

All probability measure axioms are satisfied.

**Q.E.D.**

---

## 6. Construction of the Forward Operator

### Definition 6.1 — Historical Forward Mapping

Define

```math
\mathcal F(H_h)=m_h\in\mathbb R^D.
```

The complete collection of expected historical observations is

```math
M=(m_{hj})\in\mathbb R^{K\times D}.
```

The row indexed by h is the transpose of the expected observation
vector associated with history h.

### Proposition 6.1 — Measurability of the Forward Operator

The forward operator

```math
\mathcal F:(\mathcal H,2^{\mathcal H})\longrightarrow(\mathbb R^D,\mathscr B(\mathbb R^D))
```

is measurable.

### Proof

Let B be an arbitrary Borel-measurable subset of the observation
space.

The inverse image of B under the forward operator is

```math
\mathcal F^{-1}(B)=\{H_h\in\mathcal H:m_h\in B\}.
```

By construction,

```math
\mathcal F^{-1}(B)\subseteq\mathcal H.
```

Since every subset of the finite historical space belongs to
its power-set sigma-algebra,

```math
\mathcal F^{-1}(B)\in2^{\mathcal H}.
```

Therefore the inverse image of every Borel-measurable observation
set is measurable in the historical space.

Hence the forward operator is measurable.

**Q.E.D.**

---

## 7. Construction of the Stochastic Observation Model

### Definition 7.1

The observable random vector is defined by

```math
X=\mathcal F(H)+\varepsilon.
```

Conditional on the historical hypothesis,

```math
X\mid H=H_h=m_h+\varepsilon.
```

### Proposition 7.1 — Conditional Expectation

The conditional expectation of the observation vector is

```math
\mathbb E[X\mid H=H_h]=m_h.
```

### Proof

Starting from the observation model,

```math
X=m_h+\varepsilon
```

conditional on history h.

Taking conditional expectations,

```math
\mathbb E[X\mid H=H_h]=\mathbb E[m_h+\varepsilon\mid H=H_h].
```

By linearity,

```math
\mathbb E[X\mid H=H_h]=m_h+\mathbb E[\varepsilon\mid H=H_h].
```

The Gaussian observation errors are independent of H and have
zero expectation.

Therefore,

```math
\mathbb E[\varepsilon\mid H=H_h]=0.
```

Hence,

```math
\mathbb E[X\mid H=H_h]=m_h.
```

**Q.E.D.**

### Proposition 7.2 — Conditional Covariance

The conditional covariance is

```math
\mathrm{Cov}(X\mid H=H_h)=\Sigma.
```

### Proof

The conditional covariance is defined by

```math
\mathrm{Cov}(X\mid H=H_h)=\mathbb E[(X-m_h)(X-m_h)^\top\mid H=H_h].
```

Substituting the stochastic observation equation,

```math
X-m_h=\varepsilon.
```

Therefore,

```math
\mathrm{Cov}(X\mid H=H_h)=\mathbb E[\varepsilon\varepsilon^\top\mid H=H_h].
```

By independence and the zero-mean Gaussian assumption,

```math
\mathbb E[\varepsilon\varepsilon^\top\mid H=H_h]=\Sigma.
```

Thus,

```math
\mathrm{Cov}(X\mid H=H_h)=\Sigma.
```

**Q.E.D.**

---

## 8. Positive Definiteness of the Observation Covariance

### Proposition 8.1

The shared diagonal covariance matrix is positive definite.

### Proof

Let

```math
v=(v_1,\ldots,v_D)^\top\in\mathbb R^D
```

be any nonzero vector.

Then

```math
v^\top\Sigma v=\sum_{j=1}^{D}\sigma_j^2v_j^2.
```

Every term is nonnegative.

Because v is nonzero, there exists at least one coordinate j
for which

```math
v_j^2>0.
```

By Assumption 5,

```math
\sigma_j^2>0.
```

Consequently,

```math
\sigma_j^2v_j^2>0
```

for at least one coordinate.

It follows that

```math
v^\top\Sigma v>0.
```

Therefore,

```math
\Sigma\succ0.
```

**Q.E.D.**

### Corollary 8.1 — Covariance Invertibility

The covariance matrix is nonsingular, with inverse

```math
\Sigma^{-1}=\mathrm{diag}(\sigma_1^{-2},\ldots,\sigma_D^{-2}).
```

Furthermore,

```math
\det(\Sigma)=\prod_{j=1}^{D}\sigma_j^2>0.
```

Thus a nondegenerate Gaussian density exists for every
candidate historical hypothesis.

---

## 9. Construction of the Joint Probability Model

Let the observation space be equipped with its Borel
sigma-algebra

```math
\mathscr B(\mathbb R^D).
```

For each historical hypothesis, let

```math
L_h(x)=f_{X\mid H=H_h}(x)
```

denote its Gaussian observation density.

The joint distribution of historical hypotheses and observable
measurements is defined, for measurable observation sets B, by

```math
P(H=H_h,X\in B)=\pi_h\int_B L_h(x)\,dx.
```

### Proposition 9.1 — Joint Distribution Normalisation

The joint distribution has total probability one.

### Proof

Summing over all historical hypotheses and integrating over the
complete observation space,

```math
\sum_{h=1}^{K}\pi_h\int_{\mathbb R^D}L_h(x)\,dx.
```

Each conditional Gaussian density is normalised:

```math
\int_{\mathbb R^D}L_h(x)\,dx=1.
```

Therefore,

```math
\sum_{h=1}^{K}\pi_h\int_{\mathbb R^D}L_h(x)\,dx=\sum_{h=1}^{K}\pi_h.
```

By prior normalisation,

```math
\sum_{h=1}^{K}\pi_h=1.
```

Hence the constructed joint distribution has total mass one.

Nonnegativity follows from the nonnegative priors and densities.
Countable additivity follows from the corresponding properties
of integration and finite sums of measures.

**Q.E.D.**

---

## 10. Marginal Observation Distribution

### Theorem 10.1 — Finite Gaussian Mixture Representation

The marginal observation density is

```math
f_X(x)=\sum_{h=1}^{K}\pi_hL_h(x).
```

### Proof

Let B be an arbitrary measurable subset of the observation
space.

By the law of total probability,

```math
P(X\in B)=\sum_{h=1}^{K}P(H=H_h,X\in B).
```

Using the joint probability construction,

```math
P(X\in B)=\sum_{h=1}^{K}\pi_h\int_B L_h(x)\,dx.
```

Since the historical sum is finite, linearity of integration
gives

```math
P(X\in B)=\int_B\sum_{h=1}^{K}\pi_hL_h(x)\,dx.
```

Therefore, the marginal observation density is

```math
f_X(x)=\sum_{h=1}^{K}\pi_hL_h(x).
```

**Q.E.D.**

### Corollary 10.1 — Strictly Positive Marginal Density

For every finite observation vector,

```math
f_X(x)>0.
```

### Proof

Every nondegenerate Gaussian density is strictly positive at
every finite observation vector:

```math
L_h(x)>0.
```

At least one prior probability is strictly positive because

```math
\sum_{h=1}^{K}\pi_h=1.
```

Thus there exists a historical index a satisfying

```math
\pi_aL_a(x)>0.
```

All remaining terms in the marginal density are nonnegative.

Hence,

```math
f_X(x)=\sum_{h=1}^{K}\pi_hL_h(x)\geq\pi_aL_a(x)>0.
```

**Q.E.D.**

---

## 11. Formal Construction of the Bayesian Inverse Operator

### Definition 11.1

Define the historical posterior by

```math
p_h(x)=\frac{\pi_hL_h(x)}{f_X(x)}.
```

Substituting the marginal observation density,

```math
p_h(x)=\frac{\pi_hL_h(x)}{\sum_{g=1}^{K}\pi_gL_g(x)}.
```

The Bayesian inverse operator is

```math
\mathcal B(x)=(p_1(x),\ldots,p_K(x))^\top.
```

### Theorem 11.1 — Existence of the Bayesian Inverse

For every finite observation vector and valid model
specification, the Bayesian inverse operator exists.

### Proof

By Corollary 10.1,

```math
f_X(x)>0.
```

The numerator satisfies

```math
\pi_hL_h(x)\geq0.
```

Both the numerator and denominator are finite in exact real
arithmetic for the specified finite-dimensional nondegenerate
Gaussian model.

Therefore the ratio

```math
p_h(x)=\frac{\pi_hL_h(x)}{f_X(x)}
```

is well-defined for every historical index.

Since the number of candidate histories is finite, all
posterior coordinates can be assembled into

```math
\mathcal B(x)\in\mathbb R^K.
```

Thus the Bayesian inverse operator exists.

**Q.E.D.**

---

## 12. Verification of the Conditional Probability Identity

### Theorem 12.1 — Posterior as a Regular Conditional Distribution

The density-ratio posterior satisfies the defining conditional
probability identity

```math
P(H=H_h,X\in B)=\int_B p_h(x)f_X(x)\,dx
```

for every Borel-measurable observation set B.

### Proof

Substitute the posterior definition into the right-hand side:

```math
\int_B p_h(x)f_X(x)\,dx=\int_B\frac{\pi_hL_h(x)}{f_X(x)}f_X(x)\,dx.
```

The marginal density is strictly positive.

Consequently, it cancels:

```math
\int_B p_h(x)f_X(x)\,dx=\int_B\pi_hL_h(x)\,dx.
```

Since the prior probability is constant with respect to x,

```math
\int_B p_h(x)f_X(x)\,dx=\pi_h\int_B L_h(x)\,dx.
```

By the definition of the joint distribution,

```math
\pi_h\int_B L_h(x)\,dx=P(H=H_h,X\in B).
```

Therefore,

```math
P(H=H_h,X\in B)=\int_B p_h(x)f_X(x)\,dx.
```

The posterior is continuous and therefore measurable because
it is a ratio of continuous functions with a strictly positive
denominator.

Together with posterior normalisation, proved below, this
establishes a regular conditional probability distribution
on the finite historical space.

**Q.E.D.**

### Remark 12.1 — Conditioning on Continuous Observations

For a continuously distributed observation vector, an individual
point generally has probability zero.

Consequently, the posterior is not obtained by dividing the
probabilities of point events.

Instead, the density-ratio construction defines a version of
the conditional probability distribution.

---

## 13. Posterior Normalisation

### Theorem 13.1

The Bayesian inverse operator maps the observation space into
the probability simplex:

```math
\mathcal B:\mathbb R^D\longrightarrow\Delta_{K-1}.
```

### Proof

For every historical hypothesis,

```math
p_h(x)=\frac{\pi_hL_h(x)}{\sum_{g=1}^{K}\pi_gL_g(x)}.
```

Because the numerator is nonnegative and the denominator is
strictly positive,

```math
p_h(x)\geq0.
```

Summing over all historical hypotheses gives

```math
\sum_{h=1}^{K}p_h(x)=\sum_{h=1}^{K}\frac{\pi_hL_h(x)}{\sum_{g=1}^{K}\pi_gL_g(x)}.
```

The denominator is common to all terms, so

```math
\sum_{h=1}^{K}p_h(x)=\frac{\sum_{h=1}^{K}\pi_hL_h(x)}{\sum_{g=1}^{K}\pi_gL_g(x)}.
```

The numerator and denominator are identical up to a dummy
summation index.

Therefore,

```math
\sum_{h=1}^{K}p_h(x)=1.
```

Since all posterior coordinates are nonnegative,

```math
0\leq p_h(x)\leq1.
```

Thus,

```math
\mathcal B(x)\in\Delta_{K-1}.
```

**Q.E.D.**

---

## 14. Uniqueness of the Bayesian Inverse

### Theorem 14.1 — Uniqueness Almost Everywhere

Any two regular conditional probability kernels satisfying
the conditional probability identity coincide almost everywhere
with respect to the marginal observation distribution.

### Proof

Suppose p and q are two such posterior probability kernels.

For each historical index and every measurable observation set B,

```math
\int_B p_h(x)f_X(x)\,dx=\int_B q_h(x)f_X(x)\,dx.
```

Subtracting,

```math
\int_B[p_h(x)-q_h(x)]f_X(x)\,dx=0.
```

Define

```math
g_h(x)=p_h(x)-q_h(x).
```

Suppose the set

```math
B_+=\{x:g_h(x)>0\}
```

has positive marginal probability.

Because g is strictly positive on this set, its integral over
that set with respect to the marginal probability measure
would be strictly positive.

This contradicts the conditional probability identity.

An identical argument applied to

```math
B_-=\{x:g_h(x)<0\}
```

shows that this set must also have zero marginal probability.

Therefore,

```math
p_h(x)=q_h(x)
```

almost everywhere.

The number of historical hypotheses is finite. Taking the
union of the exceptional null sets across all historical
indices still produces a null set.

Consequently,

```math
p(x)=q(x)
```

almost everywhere under the marginal observation distribution.

**Q.E.D.**

### Corollary 14.1 — Uniqueness of the Continuous Posterior Version

The density-ratio posterior is the unique continuous version
of the conditional historical distribution.

### Proof

Suppose two continuous posterior kernels disagree at a point.

Continuity implies that at least one posterior coordinate
also differs throughout some nonempty open neighbourhood of
that point.

The marginal Gaussian mixture density is strictly positive
everywhere. Hence every nonempty open neighbourhood has
positive marginal probability.

This contradicts Theorem 14.1.

Therefore two continuous posterior kernels cannot disagree
at any point.

**Q.E.D.**

---

## 15. Stability and Continuous Dependence

### Theorem 15.1 — Continuity with Respect to Observations

For fixed valid model parameters, the Bayesian inverse
operator is continuous.

### Proof

For each historical hypothesis, the Gaussian likelihood is
a continuous function of the observation vector.

Thus,

```math
L_h:\mathbb R^D\longrightarrow(0,\infty)
```

is continuous.

Multiplication by the fixed prior probability preserves
continuity:

```math
x\longmapsto\pi_hL_h(x).
```

A finite sum of continuous functions is continuous. Therefore,

```math
f_X(x)=\sum_{g=1}^{K}\pi_gL_g(x)
```

is continuous.

Moreover,

```math
f_X(x)>0
```

for every finite observation vector.

A quotient of continuous functions is continuous wherever its
denominator is nonzero.

Hence each posterior coordinate

```math
p_h(x)=\frac{\pi_hL_h(x)}{f_X(x)}
```

is continuous.

Since the number of posterior coordinates is finite, the
vector-valued operator

```math
\mathcal B(x)=(p_1(x),\ldots,p_K(x))^\top
```

is continuous.

**Q.E.D.**

### Corollary 15.1 — Sequential Stability

If a sequence of observations satisfies

```math
x_n\longrightarrow x,
```

then

```math
\mathcal B(x_n)\longrightarrow\mathcal B(x).
```

### Corollary 15.2 — Local Uniform Continuity

Let C be a compact subset of the observation space.

By the Heine-Cantor theorem, the restriction

```math
\mathcal B|_C
```

is uniformly continuous.

Therefore, for every positive tolerance there exists a
positive observation perturbation threshold such that
sufficiently small perturbations within C produce posterior
perturbations smaller than the prescribed tolerance.

This result concerns mathematical continuity. It does not
guarantee that every inverse problem is numerically well
conditioned or statistically informative.

---

## 16. Historical Non-Injectivity

### Definition 16.1 — Injective Historical Forward Operator

The forward operator is injective when

```math
\mathcal F(H_a)=\mathcal F(H_b)\implies H_a=H_b.
```

### Proposition 16.1 — Nonexistence of a Deterministic Left Inverse

If the forward operator is not injective, there is no
deterministic function

```math
\mathcal G:\mathbb R^D\longrightarrow\mathcal H
```

satisfying

```math
\mathcal G(\mathcal F(H_h))=H_h
```

for every candidate history.

### Proof

Assume that the forward operator is not injective.

Then there exist distinct historical hypotheses such that

```math
H_a\neq H_b
```

but

```math
\mathcal F(H_a)=\mathcal F(H_b).
```

Suppose a deterministic left inverse exists.

Applying it to both sides gives

```math
\mathcal G(\mathcal F(H_a))=\mathcal G(\mathcal F(H_b)).
```

By the defining property of the left inverse,

```math
H_a=H_b.
```

This contradicts the assumption that the two histories are
distinct.

Therefore such a deterministic left inverse cannot exist.

**Q.E.D.**

### Corollary 16.1 — Probabilistic Historical Reconstruction

Non-injectivity does not prevent construction of the Bayesian
posterior distribution.

Instead of attempting to assign a unique inverse history,
the Bayesian inverse distributes probability across the
candidate historical hypotheses.

The resulting posterior is well-defined even when the
underlying deterministic inverse is not unique.

---

## 17. Incomplete Observation Spaces

Let the observed-feature index set satisfy

```math
O\subseteq\{1,\ldots,D\}.
```

Define the coordinate projection

```math
P_O:\mathbb R^D\longrightarrow\mathbb R^{|O|}.
```

The projected observation is

```math
X_O=P_OX.
```

The projected forward operator is

```math
\mathcal F_O=P_O\mathcal F.
```

Therefore,

```math
\mathcal F_O(H_h)=P_Om_h.
```

For a nonempty mask, the projected Gaussian distribution is

```math
X_O\mid H=H_h\sim\mathcal N_{|O|}(P_Om_h,P_O\Sigma P_O^\top).
```

The projected covariance remains positive definite.

Consequently, the same mathematical construction applies
in the reduced observation space.

For the empty observation mask, the observation space is
a singleton carrying no feature information.

Its likelihood is defined by the empty-product convention:

```math
L_h=1.
```

The posterior is therefore

```math
p_h=\frac{\pi_h}{\sum_{g=1}^{K}\pi_g}=\pi_h.
```

Thus, under ignorable missingness,

```math
\mathcal B(x_{\varnothing})=\pi.
```

A complete proof of the missing-data marginalisation result
is provided in the dedicated missing-data document.

[Complete missing-data marginalisation proofs](08-missing-data.md)

---

## 18. Mathematical Well-Posedness

### Theorem 18.1 — Well-Posedness of the Finite Bayesian Inverse

Under the stated assumptions, the density-ratio Bayesian
inverse problem has the following properties:

1. Existence of a posterior probability distribution.
2. Uniqueness of the continuous posterior version.
3. Continuous dependence on the observed feature vector
   for a fixed observation mask and fixed model parameters.

### Proof

Existence follows from Theorem 11.1.

The posterior is a valid probability distribution by
Theorem 13.1.

Uniqueness of the continuous posterior version follows
from Corollary 14.1.

Continuous dependence follows from Theorem 15.1.

For incomplete observations, the same construction applies
to the projected nondegenerate Gaussian model.

For the empty mask, the posterior is the constant prior
distribution.

Therefore all three stated properties hold.

**Q.E.D.**

### Remark 18.1 — Scope of Well-Posedness

This result establishes well-posedness of the posterior
probability assignment.

It does not establish:

- Uniqueness of the actual historical event.
- Injectivity of the historical forward operator.
- Reliable recovery of closely overlapping historical hypotheses.
- Robustness under arbitrarily large changes in prior probabilities.
- Uniform stability as observation noise approaches zero.
- Correctness of the supplied physical observation model.
- Recovery of histories absent from the candidate space.
- Correctly rounded finite-precision posterior calculations.

These are mathematically and statistically distinct questions.

---

## 19. Boundary Conditions

| Mathematical condition | Consequence |
|---|---|
| Single supported history | Posterior probability one for that history |
| Zero prior probability | Zero posterior probability |
| No observed features | Posterior equals prior |
| Identical likelihoods across supported histories | Posterior equals prior |
| Identical expected observations for two histories | Their relative posterior odds equal their prior odds |
| Distinct expected observations | Distinct conditional Gaussian laws, but not necessarily reliable classification |
| Zero measurement standard deviation | Outside the current model domain |
| Unlisted historical hypothesis | Cannot be recovered by the specified finite model |

---

## 20. Relationship to the RBIA Implementation

| Mathematical object | Implementation |
|---|---|
| Historical hypothesis space | `ImprintModel.names` |
| Expected historical observations | `ImprintModel.means` |
| Prior distribution | `ImprintModel.prior` |
| Logarithmic prior distribution | `ImprintModel.log_prior` |
| Diagonal measurement uncertainty | `ImprintModel.noise` |
| Historical forward construction | `exponential_means` |
| Bayesian inverse operator | `ImprintModel.predict_proba` |
| Batched inverse evaluation | `ImprintModel.iter_predict_proba` |

Relevant source files:

- [Historical inference implementation](../../src/rbia/inference.py)
- [Forward-model implementation](../../src/rbia/models.py)
- [Mathematical input validation](../../src/rbia/_validation.py)

The mathematical properties established in this document
refer to the exact finite probabilistic model.

The implementation evaluates this model using finite-precision
numerical arithmetic and additional numerical safeguards.

---

## 21. Conclusion

Reverse Bayesian Imprinting Analysis is mathematically
formulated as a finite Bayesian inverse problem.

The historical forward operator maps candidate histories to
expected observable measurements. A Gaussian observation
model introduces conditional measurement uncertainty.

The Bayesian inverse operator maps available observations
to a probability distribution over the specified historical
hypothesis space.

Existence, probability normalisation, uniqueness of the
continuous posterior version and continuous dependence on
observations have been established under the stated assumptions.

These results provide the formal mathematical foundation
for the remaining RBIA derivations.

They do not establish empirical superiority, universal
historical identifiability or novelty of standard Bayesian
probability theory.

---

## Navigation

- [Return to Mathematical Foundations — Section 1](../theory.md#1-finite-historical-inverse-problem)
- [Return to Mathematical Proof Library](README.md)
- [Next: 02 — Exponential Imprint Dynamics](02-exponential-dynamics.md)
