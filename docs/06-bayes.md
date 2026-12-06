
# 06 — Mathematical Foundations of Bayesian Posterior Inversion

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 6](../theory.md#6-bayesian-posterior-inversion)
- [Mathematical proof index](README.md)
- [Previous: Gaussian observation model](05-gaussian-likelihood.md)
- [Next: Posterior odds and decision theory](07-decision-theory.md)

---

## 1. Purpose and Mathematical Scope

This document establishes the complete mathematical construction
of the Bayesian inverse operator underlying Reverse Bayesian
Imprinting Analysis.

The preceding mathematical documents established:

- The finite historical hypothesis space.
- The exponential dynamics of individual historical imprints.
- The additive multi-event forward operator.
- The linear-algebraic structure of expected observations.
- The conditional Gaussian observation model.

The present document establishes how these components combine
to produce a posterior probability distribution over the
specified historical hypothesis space.

The mathematical development includes:

- Prior probability measures.
- Normalisation of unnormalised prior weights.
- Construction of joint probability distributions.
- Marginal observation evidence.
- Bayes' theorem for continuous observations.
- The Radon-Nikodym interpretation of posterior probabilities.
- Existence of the Bayesian inverse.
- Posterior nonnegativity and normalisation.
- Preservation of prior support.
- Prior scaling invariance.
- Likelihood scaling invariance.
- Uniqueness of the continuous posterior version.
- Posterior continuity and differentiability.
- Quantitative observation sensitivity.
- Posterior probabilities of composite historical events.
- Conditional historical probability distributions.
- Bayesian sequential updating.
- Independent-row posterior factorisation.
- Conservation of prior probability in expectation.
- The distinction between posterior confidence and correctness.
- Mathematical and computational boundary conditions.

All principal mathematical results concern exact real arithmetic
unless explicitly stated otherwise.

Bayes' theorem is an established mathematical result.

The contribution of this document is its rigorous application
to the specific finite historical inverse problem formulated
by RBIA, not a claim of novelty for Bayesian probability theory.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| H | Latent historical random variable |
| Hₕ | Candidate historical hypothesis h |
| X | Observable random vector |
| x | Realised observation |
| O | Observed-feature index set |
| Xₒ | Projected observable random vector |
| xₒ | Realised observed-feature vector |
| mₕ | Expected observation under history h |
| mₕ,ₒ | Projected historical mean |
| Σ | Shared observation covariance |
| Σₒ | Observed-coordinate covariance |
| wₕ | Unnormalised prior weight |
| πₕ | Normalised prior probability |
| Sπ | Positive prior support |
| Lₕ | Conditional historical likelihood |
| qₕ | Squared standardised residual distance |
| ℓₕ | Reduced Gaussian log-likelihood |
| f | Marginal observation evidence density |
| Z | Reduced posterior normalisation factor |
| pₕ | Posterior probability of history h |
| B | Bayesian inverse operator |
| Δ | Probability simplex |
| C | Subset of historical hypotheses |

The symbol w in this document denotes a prior weight.

It must not be confused with the attenuated-strength
vectors introduced in the forward-operator documents.

Natural logarithms are used throughout.

Vectors are treated as column vectors unless explicitly
stated otherwise.

---

## 3. Fundamental Mathematical Assumptions

### Assumption 3.1 — Finite Historical Space

Let the historical hypothesis space be

```math
\mathcal H=\{H_1,\ldots,H_K\},
\qquad K\geq1.
```

The candidate historical hypotheses are mutually exclusive
and collectively exhaustive within the specified model.

They need not exhaust every possible history of the
underlying real-world system.

### Assumption 3.2 — Finite Observation Space

Let the complete observation space be

```math
\mathcal X=\mathbb R^D,
\qquad D\geq1.
```

For an observed-feature index set

```math
O\subseteq\{1,\ldots,D\},
```

the available observation belongs to

```math
x_O\in\mathbb R^{|O|}.
```

The empty observation mask is interpreted as a
zero-dimensional observation space containing one point.

### Assumption 3.3 — Known Historical Means

Each candidate historical hypothesis possesses a finite
expected observation vector:

```math
m_h\in\mathbb R^D.
```

These means may be constructed through the exponential
historical forward operator or supplied directly.

### Assumption 3.4 — Valid Prior Weights

For each historical hypothesis, let

```math
w_h\geq0.
```

All weights are finite, and at least one is strictly positive.

Consequently,

```math
0<\sum_{h=1}^{K}w_h<\infty.
```

### Assumption 3.5 — Shared Gaussian Observation Model

For every candidate history,

```math
X\mid H=H_h\sim\mathcal N_D(m_h,\Sigma),
```

where

```math
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2)
```

and

```math
0<\sigma_j<\infty.
```

The covariance is shared across all candidate histories.

For zero-prior histories, the conditional distribution
is understood as a model-specified probability kernel.

### Assumption 3.6 — Fixed Model Specification

The historical means, prior weights and measurement
standard deviations are supplied to the model.

The current Bayesian inverse does not automatically
estimate these quantities.

All posterior probabilities are conditional on the
specified model parameters.

### Assumption 3.7 — Ignorable Missingness

When some features are unavailable, the observation
likelihood is constructed by marginalising those
unavailable feature values.

If the observation mask is random, its probability must
not introduce omitted history-dependent likelihood factors.

Otherwise, the missingness mechanism must be incorporated
into the probabilistic model.

Unless otherwise stated, the proofs below concern a fixed
observation mask or an ignorable missingness mechanism.

---

## 4. The Probability Simplex

### Definition 4.1 — Finite Probability Simplex

Define

```math
\Delta_{K-1}
=
\left\{
p\in\mathbb R^K:
p_h\geq0,\
\sum_{h=1}^{K}p_h=1
\right\}.
```

Every element of this simplex represents a categorical
probability distribution over the historical space.

### Proposition 4.1 — Convexity of the Probability Simplex

The probability simplex is convex.

### Proof

Let

```math
p,r\in\Delta_{K-1}
```

and choose

```math
\alpha\in[0,1].
```

Define

```math
u=\alpha p+(1-\alpha)r.
```

Every coordinate satisfies

```math
u_h=\alpha p_h+(1-\alpha)r_h\geq0.
```

Furthermore,

```math
\sum_{h=1}^{K}u_h
=
\alpha\sum_{h=1}^{K}p_h
+
(1-\alpha)\sum_{h=1}^{K}r_h.
```

Since both probability vectors are normalised,

```math
\sum_{h=1}^{K}u_h
=
\alpha+(1-\alpha)=1.
```

Therefore,

```math
u\in\Delta_{K-1}.
```

The probability simplex is convex.

**Q.E.D.**

### Proposition 4.2 — Compactness of the Probability Simplex

The probability simplex is compact.

### Proof

The simplex is defined by finitely many closed
nonnegativity constraints and one closed equality constraint.

It is therefore closed.

Every coordinate satisfies

```math
0\leq p_h\leq1.
```

Consequently, the simplex is bounded.

By the Heine-Borel theorem, a closed and bounded subset
of a finite-dimensional Euclidean space is compact.

Hence the probability simplex is compact.

**Q.E.D.**

---

## 5. Normalisation of Historical Prior Weights

### Definition 5.1 — Total Prior Weight

Define

```math
W_\pi=\sum_{g=1}^{K}w_g.
```

By Assumption 3.4,

```math
W_\pi>0.
```

### Definition 5.2 — Normalised Prior Distribution

The historical prior probability is

```math
\pi_h=\frac{w_h}{W_\pi}.
```

Equivalently,

```math
\pi_h=
\frac{w_h}{\sum_{g=1}^{K}w_g}.
```

**Equation (1).**

### Theorem 5.1 — Validity of Prior Normalisation

The normalised prior vector belongs to the probability simplex:

```math
\pi\in\Delta_{K-1}.
```

### Proof

Every unnormalised prior weight is nonnegative.

The total prior weight is strictly positive.

Therefore,

```math
\pi_h=\frac{w_h}{W_\pi}\geq0.
```

Summing over every candidate history gives

```math
\sum_{h=1}^{K}\pi_h
=
\sum_{h=1}^{K}\frac{w_h}{W_\pi}.
```

Since the denominator is independent of the summation index,

```math
\sum_{h=1}^{K}\pi_h
=
\frac{1}{W_\pi}\sum_{h=1}^{K}w_h.
```

By the definition of the total prior weight,

```math
\sum_{h=1}^{K}\pi_h
=
\frac{W_\pi}{W_\pi}=1.
```

Consequently,

```math
\pi\in\Delta_{K-1}.
```

**Q.E.D.**

### Corollary 5.1 — Bounds on Prior Probabilities

Every historical prior probability satisfies

```math
0\leq\pi_h\leq1.
```

### Corollary 5.2 — Uniform Prior

If all historical weights equal the same positive
constant c, then

```math
w_h=c,
\qquad h=1,\ldots,K.
```

The total weight is

```math
W_\pi=Kc.
```

Therefore,

```math
\pi_h=\frac{c}{Kc}=\frac{1}{K}.
```

When the prior argument is omitted, RBIA v0.1.3
constructs this uniform prior distribution in log space.

### Remark 5.1 — Prior Weights Need Not Sum to One

The supplied weights are not required to be normalised
probabilities.

For example,

```math
w=(6,3,1)^\top
```

and

```math
w'=(0.6,0.3,0.1)^\top
```

represent the same exact prior distribution:

```math
\pi=(0.6,0.3,0.1)^\top.
```

The normalisation transformation determines the
probability distribution from relative weights.

---

## 6. Prior Scaling Invariance

### Theorem 6.1 — Common Positive Scaling

For any positive finite constant c, define

```math
w_h'=cw_h.
```

Then the normalised prior distribution is unchanged:

```math
\pi_h'=\pi_h.
```

### Proof

By definition,

```math
\pi_h'
=
\frac{w_h'}{\sum_{g=1}^{K}w_g'}.
```

Substituting the transformed weights gives

```math
\pi_h'
=
\frac{cw_h}{\sum_{g=1}^{K}cw_g}.
```

Extracting the common scalar from the denominator,

```math
\pi_h'
=
\frac{cw_h}{c\sum_{g=1}^{K}w_g}.
```

Since c is strictly positive, it cancels.

Therefore,

```math
\pi_h'
=
\frac{w_h}{\sum_{g=1}^{K}w_g}
=
\pi_h.
```

**Q.E.D.**

### Corollary 6.1 — Equivalence of Prior Weight Representations

Two nonzero, nonnegative weight vectors represent
the same normalised prior if and only if one is a
positive scalar multiple of the other.

### Proof

The forward implication follows from Theorem 6.1.

Conversely, suppose

```math
\frac{w_h'}{W_\pi'}
=
\frac{w_h}{W_\pi}
```

for every historical index.

Rearranging,

```math
w_h'
=
\frac{W_\pi'}{W_\pi}w_h.
```

Both total weights are strictly positive.

Thus the ratio

```math
c=\frac{W_\pi'}{W_\pi}
```

is positive and independent of h.

Consequently,

```math
w'=cw.
```

**Q.E.D.**

### Numerical Remark

These are exact real-arithmetic identities.

Rescaling represented floating-point inputs can introduce
rounding, underflow, overflow or changes in the represented
relative weights.

The mathematical invariance therefore does not guarantee
bitwise identical computed results under arbitrary
floating-point rescaling.

---

## 7. Positive Prior Support

### Definition 7.1

The positive prior support is

```math
S_\pi=\{h\in\{1,\ldots,K\}:\pi_h>0\}.
```

### Proposition 7.1 — Nonempty Prior Support

The positive prior support is nonempty.

### Proof

Suppose the positive prior support were empty.

Every prior probability would then equal zero.

Consequently,

```math
\sum_{h=1}^{K}\pi_h=0.
```

This contradicts prior normalisation:

```math
\sum_{h=1}^{K}\pi_h=1.
```

Therefore,

```math
S_\pi\neq\varnothing.
```

**Q.E.D.**

### Proposition 7.2 — Weight Support Preservation

Normalising prior weights preserves their positive support:

```math
\pi_h>0\iff w_h>0.
```

### Proof

The prior normalisation denominator is strictly positive.

Division by a strictly positive number preserves both
strict positivity and zero.

Consequently,

```math
\frac{w_h}{W_\pi}>0\iff w_h>0.
```

**Q.E.D.**

### Remark 7.1 — Mathematical Versus Represented Support

An exact positive prior probability may be too small
to represent as a positive binary64 number.

RBIA stores normalised prior probabilities in logarithmic
space and identifies supported histories through finite
logarithmic prior values.

The linear-space `prior` property can nevertheless
underflow for extremely small probabilities.

The represented linear prior must therefore not always
be used as a substitute for the internal logarithmic
support information.

---

## 8. Construction of the Conditional Historical Likelihood

For a nonempty observed-feature set, the projected
conditional observation distribution is

```math
X_O\mid H=H_h
\sim
\mathcal N_{|O|}(m_{h,O},\Sigma_O).
```

The conditional likelihood is

```math
L_h(x_O)
=
\frac{
\exp\left[
-\frac{1}{2}
(x_O-m_{h,O})^\top
\Sigma_O^{-1}
(x_O-m_{h,O})
\right]
}{
(2\pi)^{|O|/2}\det(\Sigma_O)^{1/2}
}.
```

Define the squared standardised residual distance by

```math
q_h(x_O)
=
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
```

Define the common Gaussian normalisation factor by

```math
C_O=
(2\pi)^{-|O|/2}
\prod_{j\in O}\sigma_j^{-1}.
```

The likelihood becomes

```math
L_h(x_O)=C_Oe^{-q_h(x_O)/2}.
```

**Equation (2).**

The complete Gaussian density derivation is established in

[Gaussian Observation Model](05-gaussian-likelihood.md).

### Proposition 8.1 — Strict Likelihood Positivity

For every finite observed vector and valid model specification,

```math
0<L_h(x_O)<\infty.
```

### Proof

Every standard deviation is finite and strictly positive.

Consequently, the common normalisation factor satisfies

```math
0<C_O<\infty.
```

For finite observed values and finite historical means,
the squared residual distance is a finite nonnegative
real number.

Therefore,

```math
0<e^{-q_h/2}\leq1.
```

Multiplying the two positive finite factors gives

```math
0<L_h(x_O)<\infty.
```

**Q.E.D.**

### Corollary 8.1 — Empty Observation Likelihood

When no features are observed,

```math
O=\varnothing.
```

The empty sum and empty product conventions give

```math
q_h=0,
\qquad C_O=1.
```

Consequently,

```math
L_h(x_\varnothing)=1.
```

This corresponds to the probability law on the
zero-dimensional observation space.

---

## 9. Construction of the Joint Probability Measure

Equip the finite historical space with its power-set
sigma-algebra.

Equip the observed feature space with its Borel
sigma-algebra.

For a measurable observation region B, define

```math
P(H=H_h,X_O\in B)
=
\pi_h\int_B L_h(x_O)\,dx_O.
```

**Equation (3).**

For the empty observation mask, integration is replaced
by integration with respect to unit mass on the unique
zero-dimensional observation point.

### Theorem 9.1 — Validity of the Joint Distribution

Equation (3) defines a probability distribution on the
product of the historical and observed feature spaces.

### Proof

First, both the prior probabilities and conditional
densities are nonnegative.

Therefore,

```math
P(H=H_h,X_O\in B)\geq0.
```

Each conditional observation density is normalised:

```math
\int_{\mathbb R^{|O|}}L_h(x_O)\,dx_O=1.
```

Summing over all historical hypotheses and integrating
over the complete observed feature space gives

```math
\sum_{h=1}^{K}
\pi_h
\int_{\mathbb R^{|O|}}L_h(x_O)\,dx_O.
```

Using conditional density normalisation,

```math
\sum_{h=1}^{K}
\pi_h
\int_{\mathbb R^{|O|}}L_h(x_O)\,dx_O
=
\sum_{h=1}^{K}\pi_h.
```

By prior normalisation,

```math
\sum_{h=1}^{K}\pi_h=1.
```

Countable additivity follows from countable additivity
of the conditional probability measures and the finite
sum over historical hypotheses.

Thus the constructed joint distribution is nonnegative,
countably additive and has total mass one.

It is therefore a valid probability distribution.

**Q.E.D.**

### Corollary 9.1 — Recovery of the Historical Marginal

Integrating over all possible observations gives

```math
P(H=H_h)
=
\pi_h
\int_{\mathbb R^{|O|}}L_h(x_O)\,dx_O
=
\pi_h.
```

The joint construction preserves the specified
historical prior distribution.

---

## 10. Marginal Observation Evidence

### Definition 10.1 — Evidence Density

Define

```math
f(x_O)
=
\sum_{g=1}^{K}\pi_gL_g(x_O).
```

**Equation (4).**

This quantity is the marginal observation density
under the specified historical mixture model.

It is also referred to as the marginal likelihood
or evidence density for the observed vector.

### Theorem 10.1 — Marginal Evidence Derivation

For every measurable observation region B,

```math
P(X_O\in B)
=
\int_B f(x_O)\,dx_O.
```

### Proof

The historical hypotheses partition the modelled
historical space.

By the law of total probability,

```math
P(X_O\in B)
=
\sum_{g=1}^{K}
P(H=H_g,X_O\in B).
```

Substituting the joint distribution,

```math
P(X_O\in B)
=
\sum_{g=1}^{K}
\pi_g\int_B L_g(x_O)\,dx_O.
```

Since the sum is finite, linearity of integration gives

```math
P(X_O\in B)
=
\int_B
\sum_{g=1}^{K}\pi_gL_g(x_O)\,dx_O.
```

Using Equation (4),

```math
P(X_O\in B)
=
\int_B f(x_O)\,dx_O.
```

**Q.E.D.**

### Corollary 10.1 — Evidence Normalisation

The marginal observation density satisfies

```math
\int_{\mathbb R^{|O|}}f(x_O)\,dx_O=1.
```

### Proof

Integrating Equation (4),

```math
\int f(x_O)\,dx_O
=
\sum_{g=1}^{K}
\pi_g\int L_g(x_O)\,dx_O.
```

Every conditional density integrates to one.

Therefore,

```math
\int f(x_O)\,dx_O
=
\sum_{g=1}^{K}\pi_g=1.
```

**Q.E.D.**

### Remark 10.1 — Evidence Density Versus Event Probability

For a continuous observation vector, f is a density,
not the probability of observing one exact point.

A density may exceed one because its numerical value
depends on the units and dimension of the observation space.

The evidence density is distinct from a posterior
historical probability.

---

## 11. Existence and Strict Positivity of Marginal Evidence

### Theorem 11.1 — Positive Evidence

For every finite observed vector and valid model specification,

```math
0<f(x_O)<\infty.
```

### Proof

The positive prior support is nonempty.

Therefore, there exists at least one historical index a
such that

```math
\pi_a>0.
```

By Proposition 8.1,

```math
L_a(x_O)>0.
```

Consequently,

```math
\pi_aL_a(x_O)>0.
```

All remaining terms in the marginal evidence sum are
nonnegative.

Hence,

```math
f(x_O)
=
\sum_{g=1}^{K}\pi_gL_g(x_O)
\geq
\pi_aL_a(x_O)>0.
```

The sum contains finitely many finite terms.

Therefore,

```math
f(x_O)<\infty.
```

Combining the two inequalities proves

```math
0<f(x_O)<\infty.
```

**Q.E.D.**

### Proposition 11.1 — Evidence Bounds

The evidence density satisfies

```math
\min_{g\in S_\pi}L_g(x_O)
\leq
f(x_O)
\leq
\max_{g\in S_\pi}L_g(x_O).
```

### Proof

The evidence is a convex combination of the supported
historical likelihoods.

For every supported history,

```math
L_{\min}\leq L_g(x_O)\leq L_{\max}.
```

Multiplying by the corresponding nonnegative prior,

```math
\pi_gL_{\min}
\leq
\pi_gL_g(x_O)
\leq
\pi_gL_{\max}.
```

Summing over the positive prior support gives

```math
L_{\min}\sum_{g\in S_\pi}\pi_g
\leq
f(x_O)
\leq
L_{\max}\sum_{g\in S_\pi}\pi_g.
```

The supported prior probabilities sum to one.

Consequently,

```math
L_{\min}\leq f(x_O)\leq L_{\max}.
```

**Q.E.D.**

### Corollary 11.1 — Gaussian Evidence Upper Bound

Because every reduced Gaussian score is nonpositive,

```math
L_h(x_O)\leq C_O.
```

Therefore,

```math
0<f(x_O)\leq C_O.
```

---

## 12. Bayes' Theorem for Continuous Observations

### Definition 12.1 — Historical Posterior Probability

Define

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}{f(x_O)}.
```

Substituting Equation (4),

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}
{\sum_{g=1}^{K}\pi_gL_g(x_O)}.
```

**Equation (5).**

### Theorem 12.1 — Conditional Probability Identity

The density-ratio posterior satisfies

```math
P(H=H_h,X_O\in B)
=
\int_B p_h(x_O)f(x_O)\,dx_O
```

for every measurable observation region B.

### Proof

Substitute the posterior definition:

```math
\int_B p_h(x_O)f(x_O)\,dx_O
=
\int_B
\frac{\pi_hL_h(x_O)}{f(x_O)}
f(x_O)\,dx_O.
```

The marginal evidence is strictly positive.

Therefore, the evidence factors cancel:

```math
\int_B p_h(x_O)f(x_O)\,dx_O
=
\int_B\pi_hL_h(x_O)\,dx_O.
```

The prior probability is independent of the integration
variable.

Consequently,

```math
\int_B p_h(x_O)f(x_O)\,dx_O
=
\pi_h\int_B L_h(x_O)\,dx_O.
```

By construction of the joint distribution,

```math
\pi_h\int_B L_h(x_O)\,dx_O
=
P(H=H_h,X_O\in B).
```

Therefore,

```math
P(H=H_h,X_O\in B)
=
\int_B p_h(x_O)f(x_O)\,dx_O.
```

**Q.E.D.**

### Mathematical Interpretation

The posterior is a version of the conditional probability

```math
p_h(x_O)=P(H=H_h\mid X_O=x_O).
```

For continuous observations, this notation is understood
through the density-ratio construction.

It is not obtained by dividing the probabilities of
zero-probability point events.

---

## 13. Radon-Nikodym Interpretation of Bayesian Inversion

This section establishes the measure-theoretic meaning
of the posterior construction.

Define the marginal observation probability measure by

```math
\mu(B)=P(X_O\in B).
```

For each historical hypothesis, define the finite measure

```math
\nu_h(B)=P(H=H_h,X_O\in B).
```

### Proposition 13.1 — Absolute Continuity

For every historical hypothesis,

```math
\nu_h\ll\mu.
```

Here the notation denotes absolute continuity of measures.

### Proof

The event

```math
\{H=H_h,X_O\in B\}
```

is a subset of the event

```math
\{X_O\in B\}.
```

Therefore,

```math
0\leq\nu_h(B)\leq\mu(B).
```

If

```math
\mu(B)=0,
```

then necessarily

```math
\nu_h(B)=0.
```

This is precisely the definition of absolute continuity.

Hence,

```math
\nu_h\ll\mu.
```

**Q.E.D.**

### Theorem 13.1 — Posterior as a Radon-Nikodym Derivative

The posterior probability satisfies

```math
p_h=\frac{d\nu_h}{d\mu}
```

almost everywhere with respect to the marginal observation
measure.

### Proof

By Proposition 13.1, the measure ν-h is absolutely
continuous with respect to μ.

Both measures are finite.

The Radon-Nikodym theorem therefore guarantees a
nonnegative measurable derivative satisfying

```math
\nu_h(B)
=
\int_B
\frac{d\nu_h}{d\mu}(x_O)\,d\mu(x_O).
```

From Theorem 12.1,

```math
\nu_h(B)
=
\int_B p_h(x_O)f(x_O)\,dx_O.
```

Since

```math
d\mu(x_O)=f(x_O)\,dx_O,
```

we obtain

```math
\nu_h(B)=\int_B p_h(x_O)\,d\mu(x_O).
```

Thus p-h satisfies the defining integral identity
of the Radon-Nikodym derivative.

By uniqueness of that derivative almost everywhere,

```math
p_h=\frac{d\nu_h}{d\mu}
```

almost everywhere with respect to μ.

**Q.E.D.**

### Mathematical Significance

The Bayesian inverse is a mathematically valid
conditional probability construction.

The density-ratio formula provides an explicit
continuous representative of the underlying
conditional probability derivative.

---

## 14. Derivation of the Fundamental RBIA Posterior Equation

### Theorem 14.1 — Gaussian Bayesian Inversion

Under the shared diagonal Gaussian observation model,

```math
p_h(x_O)
=
\frac{\pi_h\exp(-q_h/2)}
{\sum_{g=1}^{K}\pi_g\exp(-q_g/2)}.
```

**Equation (6).**

This is the fundamental posterior equation implemented
by RBIA v0.1.3.

### Proof

Begin with Bayes' theorem:

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}
{\sum_{g=1}^{K}\pi_gL_g(x_O)}.
```

The conditional Gaussian likelihood is

```math
L_h(x_O)=C_Oe^{-q_h/2}.
```

Substituting the Gaussian expression,

```math
p_h(x_O)
=
\frac{\pi_hC_Oe^{-q_h/2}}
{\sum_{g=1}^{K}\pi_gC_Oe^{-q_g/2}}.
```

The covariance is shared across historical hypotheses.

The observation mask is fixed for the current posterior
calculation.

Consequently, C-O is independent of the historical index.

Extracting the common factor from the denominator,

```math
p_h(x_O)
=
\frac{\pi_hC_Oe^{-q_h/2}}
{C_O\sum_{g=1}^{K}\pi_ge^{-q_g/2}}.
```

Because C-O is strictly positive, it cancels:

```math
p_h(x_O)
=
\frac{\pi_he^{-q_h/2}}
{\sum_{g=1}^{K}\pi_ge^{-q_g/2}}.
```

This establishes Equation (6).

**Q.E.D.**

### Corollary 14.1 — Explicit Coordinate-Level Posterior

Substituting the squared residual expression gives

```math
p_h(x_O)
=
\frac{
\pi_h
\exp\left[
-\frac{1}{2}
\sum_{j\in O}
\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2
\right]
}{
\sum_{g=1}^{K}
\pi_g
\exp\left[
-\frac{1}{2}
\sum_{j\in O}
\left(\frac{x_j-m_{gj}}{\sigma_j}\right)^2
\right]
}.
```

**Equation (7).**

This expression establishes the direct transformation
from present-day multivariate observations to
posterior probabilities over candidate histories.

---

## 15. Complete Exponential Historical Posterior

When the historical means are constructed using the
exponential forward operator,

```math
m_{hj}
=
b_j+\sum_{e=1}^{E}
s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

Substituting into the observation residual,

```math
x_j-m_{hj}
=
x_j-b_j-\sum_{e=1}^{E}
s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

Consequently, the squared standardised residual becomes

```math
q_h(x_O)
=
\sum_{j\in O}
\frac{
\left(
x_j-b_j-\sum_{e=1}^{E}
s_{he}a_{ej}e^{-\lambda_e t_{he}}
\right)^2
}{
\sigma_j^2
}.
```

**Equation (8).**

### Theorem 15.1 — Composite RBIA Inverse Operator

The exponential historical forward model and Gaussian
Bayesian inverse combine into

```math
p_h(x_O)
=
\frac{
\pi_h
\exp\left[
-\frac{1}{2}
\sum_{j\in O}
\frac{
\left(
x_j-b_j-\sum_{e=1}^{E}
s_{he}a_{ej}e^{-\lambda_e t_{he}}
\right)^2
}{\sigma_j^2}
\right]
}{
\sum_{g=1}^{K}
\pi_g
\exp\left[
-\frac{1}{2}
\sum_{j\in O}
\frac{
\left(
x_j-b_j-\sum_{e=1}^{E}
s_{ge}a_{ej}e^{-\lambda_e t_{ge}}
\right)^2
}{\sigma_j^2}
\right]
}.
```

**Equation (9).**

### Proof

The exponential forward construction uniquely determines
the historical means.

The Gaussian observation model assigns a conditional
likelihood to each historical mean.

The Bayesian inverse transforms these likelihoods and
prior probabilities into posterior probabilities.

Equation (9) follows by substituting Equation (8)
into Equation (6).

Every denominator is strictly positive by Theorem 11.1
and cancellation of the positive Gaussian normalisation
factor.

Therefore, the complete composite inverse is
mathematically well-defined.

**Q.E.D.**

### Remark 15.1 — Interpretation of the Composite Equation

The equation combines three logically distinct components:

1. Historical imprint dynamics.
2. Statistical observation uncertainty.
3. Bayesian probability normalisation.

The exponential forward law does not independently
determine historical probabilities.

Likewise, Bayesian inference does not independently
establish that the forward law is physically correct.

The resulting probabilities are conditional on the
combined specification.

RBIA also permits direct specification of historical
means without using the exponential constructor.

---

## 16. Reduced Posterior Normalisation Factor

### Definition 16.1

Define the reduced normalisation factor by

```math
Z(x_O)
=
\sum_{g=1}^{K}\pi_ge^{-q_g/2}.
```

Then the posterior becomes

```math
p_h(x_O)
=
\frac{\pi_he^{-q_h/2}}{Z(x_O)}.
```

### Theorem 16.1 — Existence of the Reduced Normalisation

For every finite observation,

```math
0<Z(x_O)\leq1.
```

### Proof

Every squared residual distance is nonnegative.

Consequently,

```math
0<e^{-q_g/2}\leq1.
```

Multiplying by the corresponding prior probability,

```math
0\leq\pi_ge^{-q_g/2}\leq\pi_g.
```

At least one prior probability is strictly positive.

Its corresponding weighted likelihood is therefore
strictly positive.

Hence,

```math
Z(x_O)>0.
```

Summing the upper bounds,

```math
Z(x_O)
\leq
\sum_{g=1}^{K}\pi_g=1.
```

Combining both results establishes

```math
0<Z(x_O)\leq1.
```

**Q.E.D.**

### Corollary 16.1 — Distance-Based Bounds

Define the supported minimum and maximum squared
residual distances by

```math
q_{\min}=\min_{g\in S_\pi}q_g
```

and

```math
q_{\max}=\max_{g\in S_\pi}q_g.
```

Then

```math
e^{-q_{\max}/2}
\leq
Z(x_O)
\leq
e^{-q_{\min}/2}.
```

### Proof

For every supported history,

```math
q_{\min}\leq q_g\leq q_{\max}.
```

The function

```math
u\longmapsto e^{-u/2}
```

is decreasing.

Therefore,

```math
e^{-q_{\max}/2}
\leq e^{-q_g/2}
\leq e^{-q_{\min}/2}.
```

Taking the prior-weighted sum proves the result.

**Q.E.D.**

### Corollary 16.2 — Relationship to Full Evidence

The marginal evidence density satisfies

```math
f(x_O)=C_OZ(x_O).
```

Thus Z is a reduced normalisation factor, not generally
the complete marginal likelihood density.

If the implementation additionally removes common
historical features, its remaining normalisation factor
also omits their common likelihood contributions.

Those omitted terms do not affect posterior probabilities,
but they matter when calculating absolute evidence.

---

## 17. Posterior Nonnegativity

### Theorem 17.1

For every historical hypothesis,

```math
p_h(x_O)\geq0.
```

### Proof

The posterior numerator satisfies

```math
\pi_he^{-q_h/2}\geq0.
```

The denominator satisfies

```math
Z(x_O)>0.
```

Division of a nonnegative number by a strictly positive
number preserves nonnegativity.

Consequently,

```math
p_h(x_O)
=
\frac{\pi_he^{-q_h/2}}{Z(x_O)}
\geq0.
```

**Q.E.D.**

---

## 18. Posterior Normalisation

### Theorem 18.1 — Conservation of Total Posterior Probability

For every valid observed vector,

```math
\sum_{h=1}^{K}p_h(x_O)=1.
```

### Proof

By the fundamental posterior equation,

```math
\sum_{h=1}^{K}p_h(x_O)
=
\sum_{h=1}^{K}
\frac{\pi_he^{-q_h/2}}{Z(x_O)}.
```

The denominator is independent of the summation index.

Therefore,

```math
\sum_{h=1}^{K}p_h(x_O)
=
\frac{1}{Z(x_O)}
\sum_{h=1}^{K}\pi_he^{-q_h/2}.
```

By definition,

```math
Z(x_O)=\sum_{h=1}^{K}\pi_he^{-q_h/2}.
```

Substituting,

```math
\sum_{h=1}^{K}p_h(x_O)
=
\frac{Z(x_O)}{Z(x_O)}.
```

Since Z is strictly positive,

```math
\sum_{h=1}^{K}p_h(x_O)=1.
```

**Q.E.D.**

### Corollary 18.1 — Posterior Coordinate Bounds

Combining nonnegativity and normalisation gives

```math
0\leq p_h(x_O)\leq1.
```

### Corollary 18.2 — Posterior Simplex Membership

The posterior vector satisfies

```math
p(x_O)\in\Delta_{K-1}.
```

The Bayesian inverse operator therefore maps observed
feature vectors into the probability simplex.

---

## 19. Preservation of Prior Support

### Theorem 19.1 — Zero-Prior Exclusion

If a candidate history has zero prior probability, then
its posterior probability is zero for every finite observation:

```math
\pi_h=0\implies p_h(x_O)=0.
```

### Proof

Substituting a zero prior into the posterior formula,

```math
p_h(x_O)
=
\frac{0\cdot e^{-q_h/2}}{Z(x_O)}.
```

Since the denominator is strictly positive,

```math
p_h(x_O)=0.
```

**Q.E.D.**

### Theorem 19.2 — Positive-Prior Preservation

If a candidate history possesses strictly positive
prior probability, then its exact posterior probability
is strictly positive for every finite observation:

```math
\pi_h>0\implies p_h(x_O)>0.
```

### Proof

For finite squared residual distances,

```math
e^{-q_h/2}>0.
```

If the prior probability is strictly positive, then

```math
\pi_he^{-q_h/2}>0.
```

The denominator is also strictly positive.

Consequently,

```math
p_h(x_O)>0.
```

**Q.E.D.**

### Corollary 19.1 — Exact Support Equality

Combining the preceding results,

```math
p_h(x_O)>0\iff\pi_h>0.
```

Therefore,

```math
\{h:p_h(x_O)>0\}=S_\pi.
```

The exact posterior preserves the positive support
of the prior distribution.

### Corollary 19.2 — Strict Posterior Bounds with Multiple Histories

If at least two histories possess positive prior probabilities,
then every supported posterior coordinate satisfies

```math
0<p_h(x_O)<1.
```

### Proof

Positive-prior preservation establishes strict positivity.

When at least two histories are supported, the denominator
contains the positive numerator of history h and at least
one additional strictly positive term.

Consequently,

```math
Z(x_O)>\pi_he^{-q_h/2}.
```

Therefore,

```math
p_h(x_O)<1.
```

**Q.E.D.**

### Mathematical Interpretation

Under a nondegenerate Gaussian observation model,
every finite observation has positive density under
every candidate history.

Consequently, finite observations cannot eliminate a
positively supported history with exact probability zero.

They can make its posterior probability arbitrarily
small, but the exact probability remains positive.

### Numerical Remark

The exact support-preservation theorem does not imply
that every returned binary64 posterior coordinate is
strictly positive.

Extremely small positive probabilities may underflow
or round to zero.

Likewise, a probability strictly below one may be
represented as exactly one.

The mathematical and computational statements must
therefore remain distinct.

---

## 20. The Single-Supported-History Case

### Theorem 20.1

If precisely one historical hypothesis H-a possesses
positive prior probability, then

```math
p_a(x_O)=1
```

and

```math
p_h(x_O)=0,\qquad h\neq a.
```

### Proof

Since the prior probabilities sum to one and only one
coordinate is positive,

```math
\pi_a=1.
```

Every other prior probability is zero.

The posterior denominator therefore reduces to

```math
Z(x_O)=e^{-q_a/2}.
```

The posterior probability of the supported history is

```math
p_a(x_O)
=
\frac{e^{-q_a/2}}{e^{-q_a/2}}=1.
```

Every unsupported history has zero posterior probability
by Theorem 19.1.

**Q.E.D.**

### Implementation Remark

RBIA v0.1.3 explicitly detects this case and returns
the deterministic posterior probability vector after
validating the observation data.

No likelihood comparison between histories is required.

### Statistical Interpretation

A posterior probability of one in this case is a
consequence of the specified prior support.

It does not demonstrate that the observations independently
confirmed the selected history.

---

## 21. Posterior Invariance Under Prior Weight Scaling

### Theorem 21.1 — Direct Unnormalised Weight Representation

The posterior may be expressed directly using the
unnormalised prior weights:

```math
p_h(x_O)
=
\frac{w_hL_h(x_O)}
{\sum_{g=1}^{K}w_gL_g(x_O)}.
```

Under the shared Gaussian observation model,

```math
p_h(x_O)
=
\frac{w_he^{-q_h/2}}
{\sum_{g=1}^{K}w_ge^{-q_g/2}}.
```

**Equation (10).**

### Proof

The normalised prior is

```math
\pi_h=\frac{w_h}{W_\pi}.
```

Substituting into Bayes' theorem gives

```math
p_h(x_O)
=
\frac{
(w_h/W_\pi)L_h(x_O)
}{
\sum_{g=1}^{K}(w_g/W_\pi)L_g(x_O)
}.
```

Extracting the common factor from the denominator,

```math
p_h(x_O)
=
\frac{
w_hL_h(x_O)/W_\pi
}{
\left(\sum_{g=1}^{K}w_gL_g(x_O)\right)/W_\pi
}.
```

Because the total prior weight is strictly positive,
it cancels.

Therefore,

```math
p_h(x_O)
=
\frac{w_hL_h(x_O)}
{\sum_{g=1}^{K}w_gL_g(x_O)}.
```

Substituting the shared-covariance Gaussian likelihood
and cancelling its common normalisation factor gives

```math
p_h(x_O)
=
\frac{w_he^{-q_h/2}}
{\sum_{g=1}^{K}w_ge^{-q_g/2}}.
```

**Q.E.D.**

### Corollary 21.1 — Posterior Scaling Invariance

For any positive constant c, let

```math
w_h'=cw_h.
```

Then

```math
p_h'(x_O)=p_h(x_O).
```

### Proof

Substitution gives

```math
p_h'(x_O)
=
\frac{cw_hL_h(x_O)}
{\sum_{g=1}^{K}cw_gL_g(x_O)}.
```

The common positive factor cancels, producing the
original posterior formula.

**Q.E.D.**

---

## 22. Likelihood Scaling Invariance

### Theorem 22.1 — Common Likelihood Factor Cancellation

For a fixed observation, let c be a strictly positive
finite scalar independent of historical index.

Define transformed likelihood values by

```math
L_h'(x_O)=cL_h(x_O).
```

Then the resulting normalised historical probabilities
are unchanged:

```math
p_h'(x_O)=p_h(x_O).
```

### Proof

By the posterior formula,

```math
p_h'(x_O)
=
\frac{\pi_hcL_h(x_O)}
{\sum_{g=1}^{K}\pi_gcL_g(x_O)}.
```

Extracting the common factor,

```math
p_h'(x_O)
=
\frac{\pi_hcL_h(x_O)}
{c\sum_{g=1}^{K}\pi_gL_g(x_O)}.
```

Since c is strictly positive, it cancels.

Thus,

```math
p_h'(x_O)=p_h(x_O).
```

**Q.E.D.**

### Corollary 22.1 — Observation-Dependent Common Factors

The common factor may depend on the observation itself:

```math
L_h'(x_O)=c(x_O)L_h(x_O),
```

provided

```math
0<c(x_O)<\infty
```

and the factor is identical across candidate histories
at that observation.

The posterior remains unchanged pointwise.

### Remark 22.1 — Likelihood Scores Versus Probability Densities

Multiplying likelihoods by an arbitrary observation-dependent
positive factor need not produce normalised probability
densities.

The posterior invariance concerns normalisation across
historical hypotheses at a fixed observation.

It does not imply that the transformed likelihood
functions define a new valid generative model.

### Corollary 22.2 — Logarithmic Translation Invariance

Suppose reduced log-likelihood scores are transformed by

```math
\ell_h'=\ell_h+c
```

for a common finite real scalar c.

Then

```math
e^{\ell_h'}=e^ce^{\ell_h}.
```

The positive factor e-c is common across histories.

Consequently,

```math
\frac{\pi_he^{\ell_h'}}
{\sum_g\pi_ge^{\ell_g'}}
=
\frac{\pi_he^{\ell_h}}
{\sum_g\pi_ge^{\ell_g}}.
```

This property provides the mathematical basis for
maximum-score subtraction during stable numerical
posterior evaluation.

The complete numerical transformations are developed in

[Logarithmic Transformations](14-log-space.md).

---

## 23. Posterior Recovery of the Prior

### Theorem 23.1 — Identical Supported Likelihoods

Suppose there exists a positive finite value L such that

```math
L_h(x_O)=L
\qquad
\text{for all }h\in S_\pi.
```

Then

```math
p_h(x_O)=\pi_h
```

for every historical hypothesis.

### Proof

For a supported history,

```math
p_h(x_O)
=
\frac{\pi_hL}
{\sum_{g\in S_\pi}\pi_gL}.
```

Extracting the common likelihood factor,

```math
p_h(x_O)
=
\frac{\pi_hL}
{L\sum_{g\in S_\pi}\pi_g}.
```

The supported prior probabilities sum to one.

Consequently,

```math
p_h(x_O)=\frac{\pi_hL}{L}=\pi_h.
```

Unsupported histories have both prior and posterior
probability zero.

Therefore, the complete posterior equals the prior.

**Q.E.D.**

### Theorem 23.2 — Converse Prior Recovery Condition

At a fixed observation,

```math
p(x_O)=\pi
```

if and only if all supported historical likelihoods
have the same value.

### Proof

The sufficient condition follows from Theorem 23.1.

Conversely, suppose

```math
p_h(x_O)=\pi_h
```

for every historical index.

For every supported history,

```math
\pi_h
=
\frac{\pi_hL_h(x_O)}{f(x_O)}.
```

Since the prior probability is strictly positive,
division by it is valid:

```math
1=\frac{L_h(x_O)}{f(x_O)}.
```

Therefore,

```math
L_h(x_O)=f(x_O).
```

The right-hand side does not depend on the historical index.

Hence every supported likelihood has the same value.

**Q.E.D.**

### Corollary 23.1 — Empty Observation Recovery

When no features are observed,

```math
L_h(x_\varnothing)=1.
```

Therefore,

```math
p_h(x_\varnothing)=\pi_h.
```

For a random observation mask, this is the correct
posterior only when the missingness mechanism is
ignorable for the historical inference.

### Corollary 23.2 — Equal Residual Distances

Under the shared Gaussian observation model,

```math
q_a=q_b
```

for every supported pair a and b implies

```math
p(x_O)=\pi.
```

### Remark 23.1 — Local Equality Versus Structural Equivalence

The posterior may equal the prior at a particular
observation even when the historical means are distinct.

Structural observational equivalence requires equality
of the complete conditional observation distributions,
not merely equal likelihood values at one point.

---

## 24. Posterior Probability Amplification and Suppression

### Theorem 24.1 — Relative Probability Update

For a supported historical hypothesis,

```math
\frac{p_h(x_O)}{\pi_h}
=
\frac{L_h(x_O)}{f(x_O)}.
```

### Proof

The posterior is

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}{f(x_O)}.
```

Dividing by the strictly positive prior probability gives

```math
\frac{p_h(x_O)}{\pi_h}
=
\frac{L_h(x_O)}{f(x_O)}.
```

**Q.E.D.**

### Corollary 24.1 — Posterior Amplification

For a supported history,

```math
p_h(x_O)>\pi_h
\iff
L_h(x_O)>f(x_O).
```

### Corollary 24.2 — Posterior Suppression

For a supported history,

```math
p_h(x_O)<\pi_h
\iff
L_h(x_O)<f(x_O).
```

### Corollary 24.3 — Unchanged Probability

For a supported history,

```math
p_h(x_O)=\pi_h
\iff
L_h(x_O)=f(x_O).
```

### Mathematical Interpretation

A candidate history gains posterior probability when
its conditional likelihood exceeds the prior-weighted
marginal evidence density.

It loses probability when its likelihood is below
that evidence density.

The relevant comparison is relative to the other
candidate histories and their prior probabilities.

A large absolute likelihood alone does not determine
whether a history gains posterior probability.

---

## 25. Conservation of Historical Probability Updates

### Theorem 25.1 — Zero-Sum Probability Change

Define the posterior change by

```math
\Delta p_h=p_h-\pi_h.
```

Then

```math
\sum_{h=1}^{K}\Delta p_h=0.
```

### Proof

Summing the probability changes gives

```math
\sum_{h=1}^{K}\Delta p_h
=
\sum_{h=1}^{K}(p_h-\pi_h).
```

Separating the sums,

```math
\sum_{h=1}^{K}\Delta p_h
=
\sum_{h=1}^{K}p_h
-
\sum_{h=1}^{K}\pi_h.
```

Both distributions are normalised.

Therefore,

```math
\sum_{h=1}^{K}\Delta p_h=1-1=0.
```

**Q.E.D.**

### Corollary 25.1 — Compensation of Probability Gains

Define the increasing and decreasing probability sets by

```math
A_+=\{h:p_h>\pi_h\}
```

and

```math
A_-=\{h:p_h<\pi_h\}.
```

Then

```math
\sum_{h\in A_+}(p_h-\pi_h)
=
\sum_{h\in A_-}(\pi_h-p_h).
```

### Proof

Partition the zero-sum identity into positive, negative
and zero contributions:

```math
\sum_{h\in A_+}(p_h-\pi_h)
+
\sum_{h\in A_-}(p_h-\pi_h)=0.
```

Rearranging gives the stated equality.

**Q.E.D.**

### Mathematical Interpretation

Bayesian updating redistributes probability mass
within the fixed historical hypothesis space.

An increase in the probability of one or more histories
must be compensated by a decrease elsewhere unless
the posterior equals the prior.

This is conservation of total categorical probability.

It is not a physical conservation law for historical
event strengths or imprints.

---

## 26. Construction of the Bayesian Inverse Operator

### Definition 26.1

For a fixed observation mask, define

```math
\mathcal B_O:\mathbb R^{|O|}
\longrightarrow\Delta_{K-1}
```

by

```math
\mathcal B_O(x_O)
=
(p_1(x_O),\ldots,p_K(x_O))^\top.
```

### Theorem 26.1 — Well-Defined Bayesian Inverse

For every valid model specification and finite
observed vector, the Bayesian inverse operator
produces a valid posterior probability distribution.

### Proof

The denominator of every posterior coordinate
is strictly positive by Theorem 11.1.

Therefore, every posterior coordinate exists.

By Theorem 17.1, every coordinate is nonnegative.

By Theorem 18.1, the posterior coordinates sum to one.

Consequently,

```math
\mathcal B_O(x_O)\in\Delta_{K-1}.
```

The Bayesian inverse is therefore well-defined for
every admissible observed vector.

**Q.E.D.**

### Remark 26.1 — Probabilistic Rather Than Deterministic Inversion

The Bayesian inverse does not generally satisfy a
deterministic left-inverse identity of the form

```math
\mathcal B_O(\mathcal F_O(H_h))=H_h.
```

Indeed, its output is a probability vector rather than
a historical label.

Even observing the exact expected mean of one history
does not guarantee posterior probability one for that
history when other histories have positive prior
probabilities and nondegenerate Gaussian likelihoods.

The Bayesian inverse addresses uncertainty rather than
removing it by assumption.

---

## 27. Uniqueness of the Conditional Posterior

### Theorem 27.1 — Almost-Everywhere Uniqueness

Let p and r be two measurable posterior probability
kernels satisfying

```math
P(H=H_h,X_O\in B)
=
\int_B p_h(x_O)f(x_O)\,dx_O
```

and

```math
P(H=H_h,X_O\in B)
=
\int_B r_h(x_O)f(x_O)\,dx_O
```

for every measurable observation region B.

Then

```math
p(x_O)=r(x_O)
```

almost everywhere with respect to the marginal
observation probability measure.

### Proof

For every measurable region B, subtract the two
conditional probability identities:

```math
\int_B
[p_h(x_O)-r_h(x_O)]
f(x_O)\,dx_O=0.
```

Let μ denote the marginal observation probability measure.

Then

```math
\int_B(p_h-r_h)\,d\mu=0.
```

By uniqueness of the Radon-Nikodym derivative,

```math
p_h=r_h
```

almost everywhere with respect to μ.

There are finitely many historical hypotheses.

The union of finitely many exceptional null sets
is again a null set.

Consequently,

```math
p=r
```

almost everywhere.

**Q.E.D.**

### Remark 27.1 — Pointwise Versus Almost-Everywhere Uniqueness

Conditional distributions for continuous observations
are generally unique only almost everywhere.

Their values can be modified on sets of marginal
probability zero without violating the conditional
probability identity.

The density-ratio formula selects a particular
well-defined version at every finite observation.

The uniqueness of this continuous version is
established in the following section.

---

## 28. Posterior Continuity and Pointwise Uniqueness

### Theorem 28.1 — Continuity of the Bayesian Inverse

For a fixed valid model specification and observation mask,
the Bayesian inverse is continuous.

### Proof

Each conditional Gaussian likelihood is a continuous
function of the observed vector.

Multiplication by a fixed prior probability preserves
continuity.

Consequently,

```math
x_O\longmapsto\pi_hL_h(x_O)
```

is continuous for every historical index.

The marginal evidence is a finite sum of continuous
functions:

```math
f(x_O)=\sum_{g=1}^{K}\pi_gL_g(x_O).
```

Therefore, f is continuous.

Furthermore, Theorem 11.1 establishes

```math
f(x_O)>0
```

at every finite observed vector.

A quotient of continuous functions is continuous
wherever its denominator is nonzero.

Thus

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}{f(x_O)}
```

is continuous for every historical index.

Because the posterior vector has finitely many
coordinates, the complete Bayesian inverse is continuous.

For the empty observation mask, the operator is
constant and therefore continuous.

**Q.E.D.**

### Theorem 28.2 — Uniqueness of the Continuous Posterior Version

The density-ratio posterior is the unique continuous
version of the conditional historical distribution.

### Proof

Suppose two continuous posterior versions differ
at some observed vector.

Then at least one posterior coordinate differs
at that point.

By continuity, that coordinate must also differ
throughout some nonempty open neighbourhood.

For a nonempty observation mask, the marginal
Gaussian mixture density is strictly positive
throughout the observed feature space.

Consequently, every nonempty open observation region
has strictly positive marginal probability.

The two posterior versions would therefore disagree
on a set of positive marginal probability.

This contradicts Theorem 27.1.

Hence two continuous posterior versions cannot
disagree at any point.

For the empty observation mask, the unique point
has probability one and the posterior equals the prior.

Therefore, the density-ratio posterior is the unique
continuous posterior version.

**Q.E.D.**

---

## 29. Differentiability of the Bayesian Posterior

**Status: Derived analytical property; not an implemented
public differentiation function.**

Fix a nonempty observed-feature mask.

For brevity, write

```math
x=x_O,
\qquad
\mu_h=m_{h,O},
\qquad
Q=\Sigma_O^{-1}.
```

The reduced Gaussian log-likelihood is

```math
\ell_h(x)
=
-\frac{1}{2}(x-\mu_h)^\top Q(x-\mu_h).
```

### Theorem 29.1 — Observation Gradient of the Reduced Score

The gradient of the reduced log-likelihood is

```math
\nabla_x\ell_h(x)
=
-Q(x-\mu_h).
```

### Proof

Expand the quadratic expression:

```math
\ell_h(x)
=
-\frac{1}{2}x^\top Qx
+
\mu_h^\top Qx
-
\frac{1}{2}\mu_h^\top Q\mu_h.
```

The inverse covariance matrix is symmetric.

Therefore,

```math
\nabla_x(x^\top Qx)=2Qx.
```

The linear term satisfies

```math
\nabla_x(\mu_h^\top Qx)=Q\mu_h.
```

The final term is independent of x.

Consequently,

```math
\nabla_x\ell_h(x)
=
-Qx+Q\mu_h.
```

Factoring,

```math
\nabla_x\ell_h(x)
=
-Q(x-\mu_h).
```

**Q.E.D.**

### Definition 29.1 — Posterior-Weighted Historical Mean

Define

```math
\bar\mu_p(x)
=
\sum_{g=1}^{K}p_g(x)\mu_g.
```

This is the posterior expectation of the projected
historical mean vector.

### Theorem 29.2 — Posterior Observation Gradient

For every historical hypothesis,

```math
\nabla_x p_h(x)
=
p_h(x)Q
\left(
\mu_h-\bar\mu_p(x)
\right).
```

**Equation (11).**

### Proof

Write the posterior as

```math
p_h(x)
=
\frac{\pi_he^{\ell_h(x)}}{Z(x)}.
```

The normalisation factor satisfies

```math
Z(x)=\sum_{g=1}^{K}\pi_ge^{\ell_g(x)}.
```

Differentiating,

```math
\nabla_x Z(x)
=
\sum_{g=1}^{K}
\pi_ge^{\ell_g(x)}
\nabla_x\ell_g(x).
```

Applying the quotient rule,

```math
\nabla_x p_h
=
\frac{
\pi_he^{\ell_h}\nabla_x\ell_h
}{Z}
-
\frac{
\pi_he^{\ell_h}\nabla_xZ
}{Z^2}.
```

Recognising the posterior factor,

```math
\nabla_x p_h
=
p_h
\left(
\nabla_x\ell_h
-
\frac{\nabla_xZ}{Z}
\right).
```

Moreover,

```math
\frac{\nabla_xZ}{Z}
=
\sum_{g=1}^{K}
p_g\nabla_x\ell_g.
```

Consequently,

```math
\nabla_x p_h
=
p_h
\left(
\nabla_x\ell_h
-
\sum_{g=1}^{K}p_g\nabla_x\ell_g
\right).
```

Using Theorem 29.1,

```math
\nabla_x\ell_h=-Q(x-\mu_h).
```

Therefore,

```math
\sum_{g=1}^{K}p_g\nabla_x\ell_g
=
-\sum_{g=1}^{K}p_gQ(x-\mu_g).
```

Extracting the common matrix and using normalisation,

```math
\sum_{g=1}^{K}p_g\nabla_x\ell_g
=
-Qx+Q\bar\mu_p.
```

Substituting,

```math
\nabla_xp_h
=
p_h[-Qx+Q\mu_h+Qx-Q\bar\mu_p].
```

The observation terms cancel.

Hence,

```math
\nabla_xp_h
=
p_hQ(\mu_h-\bar\mu_p).
```

**Q.E.D.**

### Corollary 29.1 — Conservation of Posterior Derivatives

The posterior gradients satisfy

```math
\sum_{h=1}^{K}\nabla_xp_h=0.
```

### Proof

Summing Equation (11),

```math
\sum_{h=1}^{K}\nabla_xp_h
=
Q
\left[
\sum_{h=1}^{K}p_h\mu_h
-
\bar\mu_p\sum_{h=1}^{K}p_h
\right].
```

By definition,

```math
\sum_{h=1}^{K}p_h\mu_h=\bar\mu_p.
```

By posterior normalisation,

```math
\sum_{h=1}^{K}p_h=1.
```

Therefore,

```math
\sum_{h=1}^{K}\nabla_xp_h
=
Q(\bar\mu_p-\bar\mu_p)=0.
```

**Q.E.D.**

### Corollary 29.2 — Smoothness

For fixed valid model parameters and a fixed observation
mask, the exact posterior is infinitely differentiable
with respect to the observed feature coordinates.

This follows because its numerator and denominator
are smooth functions and the denominator is
strictly positive everywhere.

Unsupported posterior coordinates are identically zero
and are therefore also smooth.

### Remark 29.1 — Computational Scope

The exact mathematical posterior admits analytical derivatives.

This does not establish differentiability of the computed
binary64 posterior function.

Rounding, underflow and numerical fallback thresholds
may introduce computational discontinuities.

RBIA v0.1.3 does not expose an automatic posterior
differentiation API.

---

## 30. Quantitative Posterior Stability

Continuity establishes that sufficiently small
observation perturbations produce small posterior
perturbations for fixed model parameters.

The shared Gaussian structure permits a stronger
global quantitative result.

Define whitened coordinates by

```math
z=\Sigma_O^{-1/2}x_O
```

and

```math
\nu_h=\Sigma_O^{-1/2}m_{h,O}.
```

Define the supported historical diameter by

```math
R_\nu
=
\max_{a,b\in S_\pi}
\|\nu_a-\nu_b\|_2.
```

The diameter is finite because the supported
historical set is finite.

### Theorem 30.1 — Whitened Posterior Gradient

In whitened coordinates,

```math
\nabla_zp_h(z)
=
p_h(z)
\left(
\nu_h-\sum_{g=1}^{K}p_g(z)\nu_g
\right).
```

### Proof

Whitening converts the Gaussian covariance into
the identity matrix.

Applying Theorem 29.2 with identity covariance
and historical means ν-h gives the result.

**Q.E.D.**

### Theorem 30.2 — Posterior Coordinate Gradient Bound

For every historical hypothesis,

```math
\|\nabla_zp_h(z)\|_2
\leq
R_\nu p_h(z)(1-p_h(z)).
```

Consequently,

```math
\|\nabla_zp_h(z)\|_2
\leq\frac{R_\nu}{4}.
```

### Proof

For an unsupported history, the posterior is
identically zero and the result is immediate.

For a supported history, use Theorem 30.1:

```math
\nabla_zp_h
=
p_h
\left(
\nu_h-\sum_{g=1}^{K}p_g\nu_g
\right).
```

Since the posterior probabilities sum to one,

```math
\nu_h-\sum_{g=1}^{K}p_g\nu_g
=
\sum_{g=1}^{K}p_g(\nu_h-\nu_g).
```

The term corresponding to g equal to h vanishes.

Unsupported histories also contribute zero.

Consequently,

```math
\nabla_zp_h
=
p_h
\sum_{\substack{g\in S_\pi\\g\neq h}}
p_g(\nu_h-\nu_g).
```

Applying the triangle inequality,

```math
\|\nabla_zp_h\|_2
\leq
p_h
\sum_{\substack{g\in S_\pi\\g\neq h}}
p_g\|\nu_h-\nu_g\|_2.
```

By the definition of the supported diameter,

```math
\|\nu_h-\nu_g\|_2\leq R_\nu.
```

Hence,

```math
\|\nabla_zp_h\|_2
\leq
R_\nu p_h
\sum_{\substack{g\in S_\pi\\g\neq h}}p_g.
```

Using posterior normalisation,

```math
\sum_{\substack{g\in S_\pi\\g\neq h}}p_g=1-p_h.
```

Therefore,

```math
\|\nabla_zp_h\|_2
\leq R_\nu p_h(1-p_h).
```

For any probability u in the unit interval,

```math
u(1-u)
=
\frac{1}{4}
-
\left(u-\frac{1}{2}\right)^2
\leq\frac{1}{4}.
```

Applying this inequality to p-h yields

```math
\|\nabla_zp_h\|_2
\leq\frac{R_\nu}{4}.
```

**Q.E.D.**

### Theorem 30.3 — Global Lipschitz Stability

For two whitened observation vectors z and z-prime,

```math
|p_h(z')-p_h(z)|
\leq
\frac{R_\nu}{4}\|z'-z\|_2.
```

**Equation (12).**

### Proof

Consider the line segment

```math
z(u)=z+u(z'-z),
\qquad u\in[0,1].
```

By the chain rule,

```math
\frac{d}{du}p_h(z(u))
=
\nabla_zp_h(z(u))^\top(z'-z).
```

Integrating over the interval,

```math
p_h(z')-p_h(z)
=
\int_0^1
\nabla_zp_h(z(u))^\top(z'-z)\,du.
```

Taking absolute values and applying the
Cauchy-Schwarz inequality,

```math
|p_h(z')-p_h(z)|
\leq
\int_0^1
\|\nabla_zp_h(z(u))\|_2
\|z'-z\|_2\,du.
```

By Theorem 30.2,

```math
\|\nabla_zp_h(z(u))\|_2\leq\frac{R_\nu}{4}.
```

Substituting the uniform bound,

```math
|p_h(z')-p_h(z)|
\leq
\int_0^1
\frac{R_\nu}{4}
\|z'-z\|_2\,du.
```

The integrand bound is constant in u.

Therefore,

```math
|p_h(z')-p_h(z)|
\leq
\frac{R_\nu}{4}\|z'-z\|_2.
```

**Q.E.D.**

### Corollary 30.1 — Stability in Original Observation Coordinates

Substituting the whitening transformation,

```math
|p_h(x_O')-p_h(x_O)|
\leq
\frac{R_\nu}{4}
\|\Sigma_O^{-1/2}(x_O'-x_O)\|_2.
```

### Corollary 30.2 — Total Variation Observation Stability

For two whitened observations,

```math
D_{\mathrm{TV}}(p(z'),p(z))
=
\frac{1}{2}
\sum_{h=1}^{K}
|p_h(z')-p_h(z)|.
```

A uniform bound is

```math
D_{\mathrm{TV}}(p(z'),p(z))
\leq
\frac{R_\nu}{2}
\left(1-\frac{1}{K_+}\right)
\|z'-z\|_2,
```

where

```math
K_+=|S_\pi|.
```

### Proof

From Theorem 30.2,

```math
\sum_{h=1}^{K}\|\nabla_zp_h\|_2
\leq
R_\nu\sum_{h=1}^{K}p_h(1-p_h).
```

Using posterior normalisation,

```math
\sum_{h=1}^{K}p_h(1-p_h)
=
1-\sum_{h=1}^{K}p_h^2.
```

By the Cauchy-Schwarz inequality on the positive support,

```math
\left(\sum_{h\in S_\pi}p_h\right)^2
\leq
K_+\sum_{h\in S_\pi}p_h^2.
```

Since the supported probabilities sum to one,

```math
\sum_{h=1}^{K}p_h^2\geq\frac{1}{K_+}.
```

Consequently,

```math
\sum_{h=1}^{K}\|\nabla_zp_h\|_2
\leq
R_\nu\left(1-\frac{1}{K_+}\right).
```

Integrating along the line segment between z and z-prime,
as in Theorem 30.3, gives

```math
\sum_{h=1}^{K}|p_h(z')-p_h(z)|
\leq
R_\nu
\left(1-\frac{1}{K_+}\right)
\|z'-z\|_2.
```

Dividing by two establishes the stated total variation bound.

**Q.E.D.**

### Remark 30.1 — Scope of the Stability Bounds

These bounds establish global mathematical continuity
and quantitative observation sensitivity for fixed
candidate means, prior support, covariance and mask.

They do not establish uniform stability when the
covariance approaches singularity.

They do not guarantee stability under arbitrary
changes to the historical model or prior distribution.

They are also not certified floating-point error bounds.

---

## 31. Posterior Probabilities of Composite Historical Events

Let C be a subset of the historical hypothesis space.

Define its prior probability by

```math
\pi(C)
=
\sum_{h:H_h\in C}\pi_h.
```

Define its posterior probability by

```math
p(C\mid x_O)
=
\sum_{h:H_h\in C}p_h(x_O).
```

### Theorem 31.1 — Composite Historical Posterior

The posterior probability of C is

```math
p(C\mid x_O)
=
\frac{
\sum_{h:H_h\in C}\pi_hL_h(x_O)
}{
\sum_{g=1}^{K}\pi_gL_g(x_O)
}.
```

### Proof

Substitute the individual posterior formula:

```math
p(C\mid x_O)
=
\sum_{h:H_h\in C}
\frac{\pi_hL_h(x_O)}{f(x_O)}.
```

The denominator is common to every term.

Consequently,

```math
p(C\mid x_O)
=
\frac{
\sum_{h:H_h\in C}\pi_hL_h(x_O)
}{
f(x_O)
}.
```

Substituting the marginal evidence formula proves
the result.

**Q.E.D.**

### Corollary 31.1 — Complementary Historical Events

Let

```math
C^c=\mathcal H\setminus C.
```

Then

```math
p(C^c\mid x_O)=1-p(C\mid x_O).
```

### Proof

The sets C and its complement partition the
historical hypothesis space.

Consequently,

```math
p(C\mid x_O)+p(C^c\mid x_O)
=
\sum_{h=1}^{K}p_h(x_O)=1.
```

Rearranging gives the result.

**Q.E.D.**

### Corollary 31.2 — Disjoint Historical Events

For disjoint subsets C and B,

```math
p(C\cup B\mid x_O)
=
p(C\mid x_O)+p(B\mid x_O).
```

This follows because no historical hypothesis is counted
in both subsets.

### Corollary 31.3 — Historical Monotonicity

If

```math
C\subseteq B,
```

then

```math
p(C\mid x_O)\leq p(B\mid x_O).
```

### Mathematical Interpretation

The posterior can describe both individual candidate
histories and composite historical propositions.

For example, a user may define a subset containing
every candidate history in which a particular event
is present.

The posterior probability of that event is the sum
of the posterior probabilities of the corresponding
histories.

This aggregation is valid only when the candidate
histories are mutually exclusive model states.

---

## 32. Event-Level Historical Probabilities

Suppose the exponential forward model specifies an
event-strength matrix

```math
S=(s_{he})\in\mathbb R_{\geq0}^{K\times E}.
```

For event e, define the historical subset

```math
C_e=\{H_h:s_{he}>0\}.
```

This subset contains every candidate history in
which event e is specified as present.

### Theorem 32.1 — Posterior Event Presence Probability

The probability that event e is present within the
specified candidate model is

```math
P(C_e\mid x_O)
=
\sum_{h:s_{he}>0}p_h(x_O).
```

### Proof

The event-presence proposition is the union of
the mutually exclusive candidate histories
in which event e has positive strength.

By finite posterior additivity, its probability
is the sum of their individual posterior probabilities.

Therefore,

```math
P(C_e\mid x_O)
=
\sum_{h:s_{he}>0}p_h(x_O).
```

**Q.E.D.**

### Corollary 32.1 — Posterior Event Absence

```math
P(C_e^c\mid x_O)
=
\sum_{h:s_{he}=0}p_h(x_O).
```

By complementarity,

```math
P(C_e^c\mid x_O)
=
1-P(C_e\mid x_O).
```

### Corollary 32.2 — Joint Event Presence

For two distinct modelled events e and f,

```math
P(C_e\cap C_f\mid x_O)
=
\sum_{\substack{h:s_{he}>0\\s_{hf}>0}}
p_h(x_O).
```

### Remark 32.1 — Multiple Events Are Not Exclusive

Individual candidate histories are mutually exclusive.

Historical events themselves need not be mutually exclusive.

A single candidate history may contain several events.

Consequently, event-presence probabilities need not
sum to one across event indices.

In general,

```math
\sum_{e=1}^{E}P(C_e\mid x_O)
```

may exceed one.

### Proposition 32.1 — Expected Number of Present Events

Define the event count of history h by

```math
N_h
=
\sum_{e=1}^{E}\mathbf 1_{\{s_{he}>0\}}.
```

Then the posterior expected number of modelled present
events satisfies

```math
\mathbb E[N_H\mid x_O]
=
\sum_{e=1}^{E}P(C_e\mid x_O).
```

### Proof

By the definition of posterior expectation,

```math
\mathbb E[N_H\mid x_O]
=
\sum_{h=1}^{K}p_h(x_O)N_h.
```

Substituting the event count,

```math
\mathbb E[N_H\mid x_O]
=
\sum_{h=1}^{K}p_h(x_O)
\sum_{e=1}^{E}\mathbf 1_{\{s_{he}>0\}}.
```

Interchanging the finite summations gives

```math
\mathbb E[N_H\mid x_O]
=
\sum_{e=1}^{E}
\sum_{h=1}^{K}
p_h(x_O)\mathbf 1_{\{s_{he}>0\}}.
```

The inner sum is precisely the posterior presence
probability of event e.

Consequently,

```math
\mathbb E[N_H\mid x_O]
=
\sum_{e=1}^{E}P(C_e\mid x_O).
```

**Q.E.D.**

### Implementation Remark

These event-level probabilities are derived by aggregating
the returned historical posterior probabilities using
the user-specified candidate configurations.

They are not separate event-discovery or event-probability
functions implemented by RBIA v0.1.3.

The supplied historical means alone need not uniquely
identify the underlying event-strength configurations.

---

## 33. Posterior Restriction to a Historical Subset

Let C be a subset of historical hypotheses satisfying

```math
\pi(C)>0.
```

Define the restricted prior by

```math
\pi_h^C
=
\begin{cases}
\pi_h/\pi(C), & H_h\in C,\\
0, & H_h\notin C.
\end{cases}
```

### Theorem 33.1 — Conditioning on a Historical Subset

For a history belonging to C, the posterior calculated
under the restricted prior is

```math
p_h^C(x_O)
=
\frac{p_h(x_O)}{p(C\mid x_O)}.
```

For histories outside C,

```math
p_h^C(x_O)=0.
```

### Proof

Bayesian inversion using the restricted prior gives

```math
p_h^C(x_O)
=
\frac{\pi_h^CL_h(x_O)}
{\sum_{g=1}^{K}\pi_g^CL_g(x_O)}.
```

For a history inside C, substitute the restricted
prior definition:

```math
p_h^C(x_O)
=
\frac{
\pi_hL_h(x_O)/\pi(C)
}{
\sum_{g:H_g\in C}
\pi_gL_g(x_O)/\pi(C)
}.
```

The common positive factor involving π(C) cancels:

```math
p_h^C(x_O)
=
\frac{
\pi_hL_h(x_O)
}{
\sum_{g:H_g\in C}\pi_gL_g(x_O)
}.
```

Divide the numerator and denominator by the original
marginal evidence:

```math
p_h^C(x_O)
=
\frac{
\pi_hL_h(x_O)/f(x_O)
}{
\sum_{g:H_g\in C}
\pi_gL_g(x_O)/f(x_O)
}.
```

Recognising the original posterior probabilities,

```math
p_h^C(x_O)
=
\frac{
p_h(x_O)
}{
\sum_{g:H_g\in C}p_g(x_O)
}.
```

Thus,

```math
p_h^C(x_O)
=
\frac{p_h(x_O)}{p(C\mid x_O)}.
```

The denominator is positive because C has positive
prior mass and Gaussian likelihoods are strictly positive.

Histories outside C have zero restricted prior probability
and therefore zero restricted posterior probability.

**Q.E.D.**

### Remark 33.1 — Candidate-Space Restriction

Removing candidate histories and renormalising the
remaining priors is mathematically equivalent to
conditioning on their retained historical subset,
provided the remaining likelihoods are unchanged.

This can produce larger posterior probabilities for
the retained histories.

Such increases do not represent additional observational
evidence.

They arise from the restriction of the historical
hypothesis space.

---

## 34. Posterior Expectations of Historical Quantities

Let a real-valued historical quantity be specified by

```math
g:\mathcal H\longrightarrow\mathbb R.
```

Write

```math
g_h=g(H_h).
```

### Definition 34.1 — Posterior Expectation

The posterior expectation is

```math
\mathbb E[g(H)\mid x_O]
=
\sum_{h=1}^{K}p_h(x_O)g_h.
```

### Theorem 34.1 — Posterior Expectation Bounds

For finite historical values,

```math
\min_{h\in S_\pi}g_h
\leq
\mathbb E[g(H)\mid x_O]
\leq
\max_{h\in S_\pi}g_h.
```

### Proof

Every supported value satisfies

```math
g_{\min}\leq g_h\leq g_{\max}.
```

Multiplying by the nonnegative posterior probability,

```math
p_hg_{\min}\leq p_hg_h\leq p_hg_{\max}.
```

Summing over the positive support and using posterior
normalisation gives

```math
g_{\min}
\leq
\sum_{h=1}^{K}p_hg_h
\leq
g_{\max}.
```

The middle term is the posterior expectation.

**Q.E.D.**

### Definition 34.2 — Posterior Variance

Define

```math
\bar g_p
=
\sum_{h=1}^{K}p_hg_h.
```

The posterior variance is

```math
\mathrm{Var}(g(H)\mid x_O)
=
\sum_{h=1}^{K}p_h(g_h-\bar g_p)^2.
```

### Proposition 34.1 — Posterior Second-Moment Identity

```math
\mathrm{Var}(g(H)\mid x_O)
=
\sum_{h=1}^{K}p_hg_h^2-\bar g_p^2.
```

### Proof

Expand the squared deviations:

```math
\sum_{h=1}^{K}p_h(g_h-\bar g_p)^2
=
\sum_{h=1}^{K}
p_h(g_h^2-2g_h\bar g_p+\bar g_p^2).
```

Separating terms gives

```math
\sum_{h=1}^{K}p_hg_h^2
-
2\bar g_p\sum_{h=1}^{K}p_hg_h
+
\bar g_p^2\sum_{h=1}^{K}p_h.
```

By definition,

```math
\sum_{h=1}^{K}p_hg_h=\bar g_p.
```

By normalisation,

```math
\sum_{h=1}^{K}p_h=1.
```

Substituting,

```math
\mathrm{Var}(g(H)\mid x_O)
=
\sum_{h=1}^{K}p_hg_h^2
-
2\bar g_p^2+\bar g_p^2.
```

Therefore,

```math
\mathrm{Var}(g(H)\mid x_O)
=
\sum_{h=1}^{K}p_hg_h^2-\bar g_p^2.
```

**Q.E.D.**

### Corollary 34.1 — Zero Posterior Variance

Under the exact support-preserving Gaussian posterior,

```math
\mathrm{Var}(g(H)\mid x_O)=0
```

if and only if the historical quantity has the same
value across every supported history.

### Remark 34.1 — Historical Age Expectations

If each candidate history possesses a well-defined
scalar age t-h, its posterior expectation is

```math
\mathbb E[t_H\mid x_O]
=
\sum_{h=1}^{K}p_h(x_O)t_h.
```

However, this expectation need not equal any supplied
candidate age.

It is a summary of a discrete posterior, not an
automatically estimated continuous historical parameter.

For a particular event absent from some histories,
its physical age may be undefined in those histories.

An event-specific age expectation should then be
defined conditionally on event presence when appropriate,
rather than assigning an arbitrary age to absent events.

The decision-theoretic interpretation of posterior
means and medians is developed in

[Posterior Odds and Decision Theory](07-decision-theory.md).

---

## 35. Bayesian Sequential Updating

**Status: Derived mathematical property; repeated-evidence
pooling is not directly implemented by the current API.**

Suppose two observations X and Y concern the same
latent historical hypothesis.

Let their conditional likelihoods be

```math
L_h^X(x)=f_{X\mid H_h}(x)
```

and

```math
L_h^Y(y)=f_{Y\mid H_h}(y).
```

Assume that X and Y are conditionally independent
given the historical hypothesis.

Then

```math
f_{X,Y\mid H_h}(x,y)
=
L_h^X(x)L_h^Y(y).
```

### Theorem 35.1 — Sequential Bayesian Updating Identity

The posterior obtained by updating the prior first
with observation x and subsequently with observation y
equals the posterior obtained by jointly processing
both observations:

```math
p_h(x,y)
=
\frac{\pi_hL_h^X(x)L_h^Y(y)}
{\sum_{g=1}^{K}\pi_gL_g^X(x)L_g^Y(y)}.
```

### Proof

After observing x, the posterior is

```math
p_h^{(1)}(x)
=
\frac{\pi_hL_h^X(x)}
{\sum_{g=1}^{K}\pi_gL_g^X(x)}.
```

Define the first normalisation factor by

```math
Z_X=\sum_{g=1}^{K}\pi_gL_g^X(x).
```

Use this posterior as the prior for the second
conditionally independent observation:

```math
p_h^{(2)}(x,y)
=
\frac{p_h^{(1)}(x)L_h^Y(y)}
{\sum_{g=1}^{K}p_g^{(1)}(x)L_g^Y(y)}.
```

Substituting the first posterior,

```math
p_h^{(2)}(x,y)
=
\frac{
\pi_hL_h^X(x)L_h^Y(y)/Z_X
}{
\sum_{g=1}^{K}
\pi_gL_g^X(x)L_g^Y(y)/Z_X
}.
```

Since Z-X is strictly positive, the common factor cancels.

Consequently,

```math
p_h^{(2)}(x,y)
=
\frac{\pi_hL_h^X(x)L_h^Y(y)}
{\sum_{g=1}^{K}\pi_gL_g^X(x)L_g^Y(y)}.
```

By conditional independence, the product likelihood
equals the joint observation likelihood.

Thus this expression is precisely the joint Bayesian
posterior.

**Q.E.D.**

### Corollary 35.1 — Finite Repeated-Evidence Updating

For n conditionally independent observations of the
same historical hypothesis,

```math
p_h^{(n)}
=
\frac{
\pi_h\prod_{i=1}^{n}L_h^{(i)}(x^{(i)})
}{
\sum_{g=1}^{K}
\pi_g\prod_{i=1}^{n}L_g^{(i)}(x^{(i)})
}.
```

### Proof

The result follows by induction.

For n equal to one, the expression is ordinary
Bayes' theorem.

Assume the expression holds for n observations.

Updating that posterior with observation n plus one
introduces the additional likelihood factor.

Cancellation of the preceding normalisation factor
produces the stated formula for n plus one observations.

Therefore, the identity holds for every positive
integer n.

**Q.E.D.**

### Corollary 35.2 — Evidence Order Invariance

Under conditional independence and fixed likelihood
specifications, the final exact posterior is invariant
under permutation of the evidence order.

This follows because finite multiplication of scalar
likelihood values is commutative.

### Remark 35.1 — Dependent Observations

If the observations are not conditionally independent,
the joint likelihood is generally not the product
of the marginal likelihoods.

Instead,

```math
f_{X,Y\mid H_h}(x,y)
=
f_{X\mid H_h}(x)
f_{Y\mid X,H_h}(y\mid x).
```

The second update must use the appropriate conditional
likelihood of the new observation given the previous
evidence and the historical hypothesis.

Ignoring this dependence can count the same information
more than once or otherwise distort the posterior.

### Remark 35.2 — Numerical Sequential Updating

In exact arithmetic, sequential updating preserves
positive prior support under strictly positive likelihoods.

In finite precision, an intermediate posterior
coordinate may underflow to zero.

Reusing that represented zero as a new prior weight
can permanently exclude a history that would retain
positive probability in the exact calculation.

A numerically robust repeated-evidence extension should
therefore retain logarithmic weights rather than relying
only on repeatedly normalised linear probabilities.

---

## 36. Distinction Between Repeated Evidence and Independent Entities

RBIA processes observation rows independently.

The standard interpretation is that each observation row
belongs to its own latent historical hypothesis.

For N rows, let

```math
H^{(1)},\ldots,H^{(N)}
```

denote their respective latent historical variables.

Assume that the historical variables are independent
with common categorical prior π.

Assume that each observation depends only on its
corresponding latent historical variable, with independent
measurement errors across entities.

### Theorem 36.1 — Joint Posterior Factorisation Across Entities

Under these independence assumptions,

```math
P(
H^{(1)}=H_{h_1},\ldots,H^{(N)}=H_{h_N}
\mid
x^{(1)},\ldots,x^{(N)}
)
=
\prod_{i=1}^{N}p_{i,h_i}.
```

Here,

```math
p_{i,h}
=
\frac{
\pi_hL_h^{(i)}(x^{(i)})
}{
\sum_{g=1}^{K}\pi_gL_g^{(i)}(x^{(i)})
}.
```

### Proof

By the assumed independence of historical variables
and conditional observation processes, the joint
historical-observation density factorises:

```math
f(h_1,\ldots,h_N,x^{(1)},\ldots,x^{(N)})
=
\prod_{i=1}^{N}
\pi_{h_i}L_{h_i}^{(i)}(x^{(i)}).
```

The marginal observation density is obtained by
summing over every historical label configuration:

```math
f(x^{(1)},\ldots,x^{(N)})
=
\sum_{h_1=1}^{K}
\cdots
\sum_{h_N=1}^{K}
\prod_{i=1}^{N}
\pi_{h_i}L_{h_i}^{(i)}(x^{(i)}).
```

Since each factor depends only on its corresponding
historical index, the finite sums factorise:

```math
f(x^{(1)},\ldots,x^{(N)})
=
\prod_{i=1}^{N}
\left[
\sum_{g=1}^{K}
\pi_gL_g^{(i)}(x^{(i)})
\right].
```

By Bayes' theorem, the joint posterior is therefore

```math
\frac{
\prod_{i=1}^{N}
\pi_{h_i}L_{h_i}^{(i)}(x^{(i)})
}{
\prod_{i=1}^{N}
\left[
\sum_{g=1}^{K}
\pi_gL_g^{(i)}(x^{(i)})
\right]
}.
```

Separating the ratios,

```math
\prod_{i=1}^{N}
\frac{
\pi_{h_i}L_{h_i}^{(i)}(x^{(i)})
}{
\sum_{g=1}^{K}\pi_gL_g^{(i)}(x^{(i)})
}.
```

Each factor is the corresponding row-level posterior.

Consequently, the joint posterior factorises as

```math
\prod_{i=1}^{N}p_{i,h_i}.
```

**Q.E.D.**

### Remark 36.1 — Missingness and Entity Factorisation

When masks vary across rows, the preceding factorisation
requires fixed masks or an appropriate observation and
missingness model that preserves the stated independence
structure across entities.

### Remark 36.2 — Fundamental Difference Between the Two Models

Repeated observations of the same latent history
require a single prior multiplied by the relevant
joint evidence likelihood.

Independent entities possess separate latent histories
and separate row-level posterior distributions.

These are different probabilistic models.

The current RBIA `predict_proba` function implements
row-level posterior evaluation.

It does not automatically infer whether multiple rows
represent repeated measurements of one shared history.

It does not automatically pool their likelihoods into
a single common-history posterior.

---

## 37. Posterior Probability Conservation in Expectation

### Theorem 37.1 — Expected Posterior Equals the Prior

Under the correctly specified joint probability model
and a fixed observation mask,

```math
\mathbb E_{X_O}[p_h(X_O)]=\pi_h.
```

**Equation (13).**

### Proof

By the definition of expectation under the marginal
observation distribution,

```math
\mathbb E_{X_O}[p_h(X_O)]
=
\int_{\mathbb R^{|O|}}
p_h(x_O)f(x_O)\,dx_O.
```

Substitute the posterior definition:

```math
\mathbb E_{X_O}[p_h(X_O)]
=
\int
\frac{\pi_hL_h(x_O)}{f(x_O)}
f(x_O)\,dx_O.
```

The marginal density is strictly positive.

Consequently,

```math
\mathbb E_{X_O}[p_h(X_O)]
=
\int\pi_hL_h(x_O)\,dx_O.
```

Extract the constant prior probability:

```math
\mathbb E_{X_O}[p_h(X_O)]
=
\pi_h\int L_h(x_O)\,dx_O.
```

The conditional likelihood integrates to one.

Therefore,

```math
\mathbb E_{X_O}[p_h(X_O)]=\pi_h.
```

**Q.E.D.**

### Alternative Proof by Iterated Expectations

The posterior probability is a conditional expectation
of a historical indicator:

```math
p_h(X_O)
=
\mathbb E[
\mathbf 1_{\{H=H_h\}}
\mid X_O
].
```

Taking expectations,

```math
\mathbb E[p_h(X_O)]
=
\mathbb E[
\mathbb E[
\mathbf 1_{\{H=H_h\}}
\mid X_O
]
].
```

By the law of iterated expectations,

```math
\mathbb E[p_h(X_O)]
=
\mathbb E[\mathbf 1_{\{H=H_h\}}].
```

The expectation of an indicator equals the probability
of its event.

Consequently,

```math
\mathbb E[p_h(X_O)]
=
P(H=H_h)=\pi_h.
```

**Q.E.D.**

### Corollary 37.1 — Expected Posterior Vector

Coordinatewise application of Theorem 37.1 gives

```math
\mathbb E[p(X_O)]=\pi.
```

### Corollary 37.2 — Expected Composite Historical Probability

For any historical subset C,

```math
\mathbb E_{X_O}[p(C\mid X_O)]=\pi(C).
```

### Corollary 37.3 — Expected Historical Quantity

For any finite real-valued historical quantity g,

```math
\mathbb E_{X_O}
\left[
\mathbb E[g(H)\mid X_O]
\right]
=
\mathbb E[g(H)].
```

### Mathematical Interpretation

Individual observations redistribute probability
between historical hypotheses.

Under the specified joint generative model, averaging
the exact posterior over all possible observations
recovers the prior distribution.

This does not mean individual observations contain
no historical information.

It means the probabilistic update preserves the
unconditional historical distribution in expectation.

### Remark 37.1 — Random Observation Masks

The iterated-expectation identity also holds for a
random mask when conditioning on the complete available
information, including the mask itself, using the
correct posterior for that information.

It need not hold for a misspecified posterior that
incorrectly ignores informative missingness.

---

## 38. Posterior Updating as a Martingale

**Status: Derived theoretical extension.**

Consider a sequence of information sets represented by
nested sigma-algebras

```math
\mathscr F_0
\subseteq
\mathscr F_1
\subseteq
\mathscr F_2
\subseteq\cdots.
```

For a fixed latent historical hypothesis, define

```math
p_h^{(n)}
=
P(H=H_h\mid\mathscr F_n).
```

Equivalently,

```math
p_h^{(n)}
=
\mathbb E[
\mathbf 1_{\{H=H_h\}}
\mid\mathscr F_n
].
```

### Theorem 38.1 — Posterior Martingale Property

For every historical hypothesis,

```math
\mathbb E[
p_h^{(n+1)}
\mid\mathscr F_n
]
=
p_h^{(n)}.
```

### Proof

Substitute the conditional expectation representation:

```math
\mathbb E[
p_h^{(n+1)}
\mid\mathscr F_n
]
=
\mathbb E[
\mathbb E[
\mathbf 1_{\{H=H_h\}}
\mid\mathscr F_{n+1}
]
\mid\mathscr F_n
].
```

Because the information sets are nested, the tower
property of conditional expectation gives

```math
\mathbb E[
p_h^{(n+1)}
\mid\mathscr F_n
]
=
\mathbb E[
\mathbf 1_{\{H=H_h\}}
\mid\mathscr F_n
].
```

The right-hand side is precisely

```math
p_h^{(n)}.
```

Therefore,

```math
\mathbb E[
p_h^{(n+1)}
\mid\mathscr F_n
]
=
p_h^{(n)}.
```

**Q.E.D.**

### Corollary 38.1 — Almost-Sure Posterior Convergence

Each posterior coordinate satisfies

```math
0\leq p_h^{(n)}\leq1.
```

It is therefore a bounded martingale.

By the martingale convergence theorem, there exists
a limiting random variable such that

```math
p_h^{(n)}\longrightarrow p_h^{(\infty)}
```

almost surely and in mean.

Since the historical space is finite, the posterior
vector converges almost surely.

### Remark 38.1 — Convergence Does Not Imply Correct Identification

Martingale convergence establishes the existence of
a limiting posterior distribution.

It does not establish that the limit assigns
probability one to the true historical hypothesis.

Such concentration requires additional identifiability
and data-generating assumptions.

If different histories induce identical observable
distributions, their relative historical ambiguity
may persist indefinitely.

The repeated-evidence consistency conditions are
developed further in

[Generative Simulation and Posterior Consistency](13-simulation.md).

---

## 39. Posterior Odds and Prior Influence

Consider two supported historical hypotheses H-a and H-b.

### Theorem 39.1 — Posterior Odds Factorisation

Their posterior odds satisfy

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}
\frac{L_a(x_O)}{L_b(x_O)}.
```

### Proof

Using the posterior formula for both histories,

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_aL_a(x_O)/f(x_O)}
{\pi_bL_b(x_O)/f(x_O)}.
```

The common evidence density cancels.

Therefore,

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_aL_a(x_O)}
{\pi_bL_b(x_O)}.
```

Separating the prior and likelihood ratios gives

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}
\frac{L_a(x_O)}{L_b(x_O)}.
```

**Q.E.D.**

### Corollary 39.1 — Gaussian Posterior Odds

Under the shared Gaussian covariance model,

```math
\frac{p_a}{p_b}
=
\frac{\pi_a}{\pi_b}
e^{(q_b-q_a)/2}.
```

### Corollary 39.2 — Logarithmic Posterior Odds

Taking natural logarithms,

```math
\log\frac{p_a}{p_b}
=
\log\frac{\pi_a}{\pi_b}
+
\frac{q_b-q_a}{2}.
```

### Corollary 39.3 — Equivalent Historical Likelihoods

If

```math
L_a(x_O)=L_b(x_O),
```

then

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}.
```

The observation does not alter their relative odds.

### Remark 39.1 — Prior and Evidence Contributions

The posterior odds decompose into two separate
contributions:

- Prior historical odds.
- The likelihood ratio supplied by the observations.

A history with greater likelihood does not necessarily
possess greater posterior probability.

A sufficiently strong opposing prior can outweigh
the likelihood advantage.

The complete decision geometry and Bayesian loss
minimisation proofs are developed in

[Posterior Odds and Decision Theory](07-decision-theory.md).

---

## 40. Complete Worked Mathematical Example

Consider the historical mean vectors established
in the preceding forward-model and Gaussian
observation documents:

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

Suppose the observed vector is

```math
x=(10,9)^\top.
```

The corresponding squared standardised residual distances
were established in the Gaussian observation document:

```math
q_1=4,
\qquad
q_2=\frac{1}{4},
\qquad
q_3=2.
```

Therefore, the reduced log-likelihoods are

```math
\ell_1=-2,
\qquad
\ell_2=-\frac{1}{8},
\qquad
\ell_3=-1.
```

### 40.1 — Prior Construction

Choose unnormalised historical prior weights

```math
w=(6,2,2)^\top.
```

The total prior weight is

```math
W_\pi=6+2+2=10.
```

The normalised prior is therefore

```math
\pi=(0.6,0.2,0.2)^\top.
```

### 40.2 — Prior-Weighted Likelihood Factors

For history H₁,

```math
u_1=\pi_1e^{-q_1/2}=0.6e^{-2}.
```

For history H₂,

```math
u_2=\pi_2e^{-q_2/2}=0.2e^{-1/8}.
```

For history H₃,

```math
u_3=\pi_3e^{-q_3/2}=0.2e^{-1}.
```

The approximate values are

| History | Prior | Reduced log-likelihood | Prior-weighted likelihood |
|---|---:|---:|---:|
| H₁ | 0.6 | -2 | 0.08120117 |
| H₂ | 0.2 | -0.125 | 0.17649938 |
| H₃ | 0.2 | -1 | 0.07357589 |

### 40.3 — Reduced Posterior Normalisation

The denominator is

```math
Z
=
0.6e^{-2}
+
0.2e^{-1/8}
+
0.2e^{-1}.
```

Numerically,

```math
Z\approx0.33127644.
```

### 40.4 — Posterior Construction

For history H₁,

```math
p_1
=
\frac{0.6e^{-2}}{Z}
\approx0.245.
```

For history H₂,

```math
p_2
=
\frac{0.2e^{-1/8}}{Z}
\approx0.533.
```

For history H₃,

```math
p_3
=
\frac{0.2e^{-1}}{Z}
\approx0.222.
```

The posterior distribution is approximately

```math
p=(0.245,0.533,0.222)^\top.
```

The exact probabilities sum to one by construction.

### 40.5 — Comparison Between Prior and Posterior

| History | Prior probability | Approximate posterior probability |
|---|---:|---:|
| H₁ | 0.600 | 0.245 |
| H₂ | 0.200 | 0.533 |
| H₃ | 0.200 | 0.222 |

History H₁ initially possesses the largest prior probability.

However, the observed measurements favour history H₂
strongly enough to overcome that prior advantage.

History H₂ becomes the maximum-posterior hypothesis.

This is a demonstration of Bayesian probability
redistribution, not empirical evidence about an
actual historical process.

### 40.6 — Full Marginal Evidence

The common Gaussian normalisation factor is

```math
C_O=\frac{1}{4\pi}.
```

Consequently, the full marginal observation density is

```math
f(x)=\frac{Z}{4\pi}.
```

This distinguishes the reduced posterior normalisation
factor Z from the complete marginal likelihood density.

---

## 41. Worked Example with Missing Measurements

Now suppose the second feature is unavailable.

The observation mask is

```math
O=\{1\}.
```

The remaining observed measurement is

```math
x_1=10.
```

The squared residual distances are

```math
q_1=0,
\qquad q_2=0,
\qquad q_3=1.
```

The prior-weighted likelihood factors are

```math
u_1=0.6,
```

```math
u_2=0.2,
```

and

```math
u_3=0.2e^{-1/2}.
```

The reduced normalisation factor becomes

```math
Z_O=0.8+0.2e^{-1/2}.
```

The posterior probabilities are

```math
p_1
=
\frac{0.6}{0.8+0.2e^{-1/2}},
```

```math
p_2
=
\frac{0.2}{0.8+0.2e^{-1/2}},
```

and

```math
p_3
=
\frac{0.2e^{-1/2}}{0.8+0.2e^{-1/2}}.
```

Numerically,

```math
p\approx(0.651,0.217,0.132)^\top.
```

### 41.1 — Relative Odds of Indistinguishable Histories

The first two historical hypotheses possess identical
expected values on the remaining observed feature.

Their posterior odds satisfy

```math
\frac{p_1}{p_2}
=
\frac{0.6}{0.2}=3.
```

Their prior odds are also

```math
\frac{\pi_1}{\pi_2}=3.
```

Consequently, the remaining measurement cannot alter
their relative historical odds.

### 41.2 — Complete Absence of Observations

If both features are unavailable, then

```math
O=\varnothing.
```

Every historical residual distance is zero.

The posterior is therefore

```math
p=\pi=(0.6,0.2,0.2)^\top.
```

This conclusion assumes ignorable missingness.

### 41.3 — Interpretation

The complete observation vector favours H₂.

Removing the second feature eliminates the measurement
that distinguishes H₁ from H₂.

Their relative posterior probabilities consequently
revert to their relative prior probabilities.

This demonstrates the distinction between prior
information and observational information within
the same fixed historical model.

---

## 42. Binary Historical Posterior Representation

For a two-history model, suppose

```math
\pi_1>0,
\qquad
\pi_2>0,
\qquad
\pi_1+\pi_2=1.
```

Define the posterior log-odds by

```math
r(x_O)
=
\log\frac{\pi_1}{\pi_2}
+
\log\frac{L_1(x_O)}{L_2(x_O)}.
```

### Theorem 42.1 — Logistic Representation

The binary historical posterior satisfies

```math
p_1(x_O)=\frac{1}{1+e^{-r(x_O)}}.
```

The complementary probability is

```math
p_2(x_O)=\frac{1}{1+e^{r(x_O)}}.
```

### Proof

By the posterior odds identity,

```math
\frac{p_1}{p_2}=e^r.
```

Since the model contains exactly two histories,

```math
p_2=1-p_1.
```

Substituting,

```math
\frac{p_1}{1-p_1}=e^r.
```

Multiplying by the denominator,

```math
p_1=e^r(1-p_1).
```

Expanding,

```math
p_1=e^r-e^rp_1.
```

Collecting the p-one terms,

```math
p_1(1+e^r)=e^r.
```

Dividing by the positive factor,

```math
p_1=\frac{e^r}{1+e^r}.
```

Dividing numerator and denominator by e-r gives

```math
p_1=\frac{1}{1+e^{-r}}.
```

The complementary probability is

```math
p_2=1-p_1.
```

Substituting and simplifying,

```math
p_2=\frac{1}{1+e^r}.
```

**Q.E.D.**

### Corollary 42.1 — Shared Gaussian Binary Representation

Under the RBIA Gaussian observation model,

```math
r(x_O)
=
\log\frac{\pi_1}{\pi_2}
+
\frac{q_2-q_1}{2}.
```

Therefore,

```math
p_1(x_O)
=
\frac{1}{
1+
\exp\left[
-\log\frac{\pi_1}{\pi_2}
-\frac{q_2-q_1}{2}
\right]
}.
```

### Remark 42.1 — Relationship to Logistic Classification

Under shared covariance, the Gaussian posterior
log-odds are affine in the observed feature vector.

Consequently, the binary posterior admits a logistic
functional representation.

This does not mean RBIA trains a logistic regression
model.

Its coefficients are determined by the supplied
historical means, priors and observation covariance.

---

## 43. Posterior Confidence Versus Historical Correctness

### Proposition 43.1 — Relative Rather Than Absolute Model Fit

A large posterior probability does not independently
establish that the corresponding historical likelihood
is large in absolute terms.

### Proof

Consider a fixed observation and historical likelihoods
L-h.

For any strictly positive common factor c, define
transformed likelihood scores

```math
L_h'=cL_h.
```

By Theorem 22.1, the posterior distribution is unchanged.

The common factor may be arbitrarily small.

Therefore, normalised historical probabilities alone
cannot determine the absolute scale of the likelihood
scores.

**Q.E.D.**

The scaled scores in this argument need not themselves
define normalised conditional densities.

The argument establishes an information limitation
of posterior normalisation.

### Worked Gaussian Example

Consider a single observable feature and two
historical hypotheses:

```math
m_1=0,
\qquad m_2=1.
```

Let the measurement standard deviation be

```math
\sigma=1.
```

Choose equal prior probabilities:

```math
\pi_1=\pi_2=\frac{1}{2}.
```

Suppose the observed value is

```math
x=100.
```

The squared residual distances are

```math
q_1=(100-0)^2=10000
```

and

```math
q_2=(100-1)^2=9801.
```

Both histories are extraordinarily poor absolute
explanations of the observed value under the assumed
unit-variance Gaussian model.

Nevertheless, their posterior odds satisfy

```math
\frac{p_2}{p_1}
=
e^{(10000-9801)/2}.
```

Therefore,

```math
\frac{p_2}{p_1}=e^{99.5}.
```

The posterior probability of the second history is

```math
p_2=\frac{1}{1+e^{-99.5}}.
```

This exact probability is extremely close to one.

Thus the Bayesian inverse can assign nearly all
probability to one candidate even when every
supplied candidate is an exceptionally poor
absolute explanation of the observation.

### Mathematical Interpretation

The posterior answers a relative question:

Which of the specified historical hypotheses is
most probable under the supplied statistical model?

It does not independently answer:

Does the candidate model contain a physically adequate
explanation of the observation?

An absolute model-adequacy assessment requires
additional diagnostics, independent calibration or
comparison with alternative models.

RBIA v0.1.3 does not automatically reject an observation
because every candidate has poor absolute likelihood.

---

## 44. Unlisted Historical Hypotheses

### Proposition 44.1 — Candidate-Space Limitation

The Bayesian inverse assigns probability only to
historical hypotheses contained in its specified
finite historical space.

### Proof

By definition,

```math
\mathcal B_O(x_O)\in\Delta_{K-1}.
```

Every coordinate of this simplex corresponds to one
of the K supplied historical hypotheses.

The posterior normalisation is performed exclusively
over these K candidates:

```math
\sum_{h=1}^{K}p_h(x_O)=1.
```

A historical hypothesis outside this finite space
has no corresponding posterior coordinate.

Therefore, the inverse operator cannot assign an
explicit posterior probability to an unlisted hypothesis.

**Q.E.D.**

### Remark 44.1 — Outside-Model Possibilities

An unlisted history is not necessarily an event of
physical probability zero.

Rather, it is outside the domain of the specified
finite model.

The model does not provide a probability for that
alternative unless it is incorporated into an
appropriately extended hypothesis space.

### Remark 44.2 — Adding an Alternative History

Adding a new candidate history generally changes
the posterior normalisation denominator.

Even when the existing historical means remain
unchanged, their posterior probabilities can change.

Historical probabilities are therefore conditional
on the candidate space as well as the supplied
likelihoods and priors.

---

## 45. Relationship to the RBIA Implementation

The Bayesian inverse is implemented by the
`ImprintModel` class.

The mathematical correspondence is as follows:

| Mathematical object | Implementation |
|---|---|
| Historical hypothesis space | `ImprintModel.names` |
| Historical mean matrix | `ImprintModel.means` |
| Prior weights | `prior` constructor argument |
| Normalised prior probabilities | `ImprintModel.prior` |
| Logarithmic prior probabilities | `ImprintModel.log_prior` |
| Measurement standard deviations | `ImprintModel.noise` |
| Positive prior support | Finite internal logarithmic prior entries |
| Reduced Gaussian likelihood | Internal residual calculation |
| Posterior probability vector | One row of the returned posterior matrix |
| Bayesian inverse operator | `predict_proba` |
| Batched posterior evaluation | `iter_predict_proba` |

### 45.1 — Prior Validation

The implementation requires:

- One prior weight per candidate history.
- Nonnegative prior weights.
- At least one strictly positive prior weight.
- Valid finite numerical inputs.
- Compatible array dimensions.

When the prior is omitted, a uniform logarithmic
prior is constructed.

### 45.2 — Logarithmic Prior Normalisation

The exact prior normalisation formula is

```math
\pi_h=\frac{w_h}{\sum_gw_g}.
```

Directly summing extreme floating-point weights can
produce overflow even when the normalised prior
probabilities are mathematically valid.

The implementation therefore constructs normalised
prior probabilities in logarithmic space.

For positive represented weights, it uses binary
mantissa and exponent decomposition.

Zero prior weights are represented by negative
infinity in log space.

The complete transformation and numerical justification
are established in

[Logarithmic Transformations](14-log-space.md).

### 45.3 — Positive Support Selection

The implementation identifies supported histories
through finite logarithmic prior entries.

Unsupported histories do not participate in the
likelihood comparison.

This corresponds to exact zero-prior exclusion.

### 45.4 — Common-Feature Exclusion

Features whose represented mean values are exactly
identical across every supported history contribute
a common likelihood factor.

That factor cancels from posterior normalisation.

The implementation excludes such features from
both the ordinary likelihood calculation and the
exact rational fallback after input validation.

### 45.5 — Ordinary Posterior Calculation

For every supported history, the implementation
evaluates the reduced Gaussian score

```math
\ell_{ih}
=
-\frac{1}{2}
\sum_{j\in O_i'}
\left(
\frac{x_{ij}-m_{hj}}{\sigma_j}
\right)^2.
```

Here O-i-prime is the available informative feature
set for observation row i.

The reduced likelihood scores are shifted by their
row-wise maximum.

Logarithmic prior probabilities are then added.

The resulting posterior log-weights are shifted
again before exponentiation and normalisation.

### 45.6 — Exact Rational Likelihood Contrasts

When any supported reduced likelihood score is below
negative 2048 or is nonfinite, the implementation
recalculates the affected observation row.

The fallback represents the validated binary64 input
values exactly using rational arithmetic.

It computes squared standardised residual distances
before forming the relative contrast

```math
\frac{q_{\min}-q_h}{2}.
```

Here q-min is the smallest squared residual distance
among the supported histories.

Before conversion back to binary64, contrasts below
negative 2300 are clipped to negative 2300.

The mathematical and numerical consequences of
this clipping are developed separately in

[Finite-Precision Numerical Analysis](15-numerical-analysis.md).

### 45.7 — Finite-Precision Output

The final posterior calculation uses binary64
logarithmic, exponential and normalisation operations.

Consequently:

- Returned posterior sums are subject to rounding.
- Very small positive probabilities may round to zero.
- Probabilities below one may round to one.
- Exact mathematical invariances need not be bitwise
  invariant in floating-point arithmetic.
- The rational fallback does not make the final
  posterior an exact rational or arbitrary-precision
  probability vector.

The term exact Bayesian inference refers to the
finite analytical Bayesian model, rather than a
claim of universally exact numerical arithmetic.

### 45.8 — Mathematical Properties Not Directly Implemented

The additional results developed in this document
do not imply public RBIA functions for:

- Absolute marginal evidence calculation.
- Automatic posterior differentiation.
- Posterior Lipschitz stability diagnostics.
- Automatic historical event aggregation.
- Posterior expectation and variance utilities.
- Repeated-evidence pooling for shared latent histories.
- Martingale-based historical learning.
- Automatic model rejection.
- Unknown-history discovery.
- Continuous historical parameter estimation.

These are derived mathematical properties or potential
foundations for subsequent software extensions.

### Relevant Source Files

- [Historical inference implementation](../../src/rbia/inference.py)
- [Prior construction and numerical input validation](../../src/rbia/_validation.py)
- [Public API and numerical constraints](../api.md)
- [Verification report](../verification.md)

---

## 46. Mathematical Boundary Conditions

| Condition | Exact mathematical consequence |
|---|---|
| All prior weights zero | Invalid prior specification |
| Negative prior weight | Outside the model domain |
| Positive common prior scaling | Prior and posterior remain unchanged |
| Zero prior probability | Exact posterior probability remains zero |
| Positive prior probability | Exact posterior remains strictly positive |
| Multiple supported histories | Supported exact posterior coordinates remain below one |
| Single supported history | Posterior probability one for that history |
| Empty observed-feature mask | Posterior equals prior under ignorable missingness |
| Equal supported likelihoods | Posterior equals prior at that observation |
| Common positive likelihood scaling | Posterior remains unchanged |
| Common finite log-score translation | Posterior remains unchanged |
| Identical observed means for two histories | Their posterior odds equal their prior odds |
| Fixed valid covariance and mask | Posterior is continuous and smooth in observations |
| Historical subset with positive prior mass | Restricted posterior equals conditional renormalisation |
| Co-occurring events | Event-presence probabilities need not sum to one |
| Independent evidence concerning one shared history | Likelihood factors may be combined sequentially |
| Independent entities with separate histories | Joint posterior factorises across entities |
| True history omitted from candidate space | Model cannot explicitly recover that history |
| Extremely poor likelihoods for all candidates | Posterior may nevertheless be highly concentrated |
| Zero measurement standard deviation | Outside the current nondegenerate Gaussian model |

These results describe the exact mathematical model.

Finite-precision numerical results may differ where
rounding, underflow or representability constraints
are relevant.

---

## 47. Summary of Principal Mathematical Results

The following equations establish the core Bayesian
inverse construction.

### 47.1 — Prior Normalisation

```math
\pi_h=
\frac{w_h}{\sum_{g=1}^{K}w_g}.
```

### 47.2 — Joint Historical-Observation Distribution

```math
P(H=H_h,X_O\in B)
=
\pi_h\int_B L_h(x_O)\,dx_O.
```

### 47.3 — Marginal Evidence

```math
f(x_O)=\sum_{g=1}^{K}\pi_gL_g(x_O).
```

### 47.4 — Bayesian Posterior

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}{f(x_O)}.
```

### 47.5 — Fundamental Gaussian Posterior

```math
p_h(x_O)
=
\frac{\pi_he^{-q_h/2}}
{\sum_{g=1}^{K}\pi_ge^{-q_g/2}}.
```

### 47.6 — Probability Conservation

```math
\sum_{h=1}^{K}p_h(x_O)=1.
```

### 47.7 — Exact Support Preservation

```math
p_h(x_O)>0\iff\pi_h>0.
```

### 47.8 — Observation Sensitivity

```math
\nabla_xp_h
=
p_h\Sigma_O^{-1}
\left(
m_{h,O}-\sum_{g=1}^{K}p_gm_{g,O}
\right).
```

### 47.9 — Quantitative Stability

```math
|p_h(z')-p_h(z)|
\leq
\frac{R_\nu}{4}\|z'-z\|_2.
```

### 47.10 — Posterior Probability of a Historical Subset

```math
p(C\mid x_O)
=
\sum_{h:H_h\in C}p_h(x_O).
```

### 47.11 — Expected Posterior Identity

```math
\mathbb E_{X_O}[p_h(X_O)]=\pi_h.
```

### 47.12 — Posterior Odds Decomposition

```math
\log\frac{p_a}{p_b}
=
\log\frac{\pi_a}{\pi_b}
+
\frac{q_b-q_a}{2}.
```

All equations are conditional on the relevant assumptions
established in their respective mathematical sections.

---

## 48. Mathematical and Statistical Limitations

The Bayesian inverse operator establishes a mathematically
valid probability assignment under the specified
finite historical model.

It does not independently establish:

- That the actual history is among the supplied candidates.
- That the supplied historical means are physically correct.
- That historical events obey exponential attenuation.
- That the supplied prior probabilities are appropriate.
- That measurement standard deviations are correctly calibrated.
- That Gaussian measurement errors are empirically valid.
- That features are conditionally independent.
- That missingness is ignorable.
- That distinct historical parameters are identifiable.
- That concentrated posteriors imply accurate predictions.
- That posterior probabilities are empirically calibrated.
- That arbitrary repeated observations are independent.
- That every finite-precision result is correctly rounded.
- That Bayesian inversion establishes historical causation.
- That RBIA outperforms alternative statistical methods.

The mathematical validity of Bayes' theorem is distinct
from the empirical validity of the assumptions supplied
to it.

A mathematically correct posterior can still be
statistically misleading when the model is misspecified.

See the

[External Empirical Audit](../empirical.md)

for the documented limitations identified under external
classification data.

---

## 49. Conclusion

Reverse Bayesian Imprinting Analysis formulates historical
reconstruction as a finite Bayesian inverse problem.

The historical forward operator supplies expected
observable measurements:

```math
\mathcal F(H_h)=m_h.
```

The Gaussian observation model assigns conditional
probability densities:

```math
X\mid H=H_h\sim\mathcal N_D(m_h,\Sigma).
```

The historical prior supplies probability weights:

```math
\pi_h\geq0,
\qquad
\sum_{h=1}^{K}\pi_h=1.
```

The Bayesian inverse combines the prior and likelihood
through

```math
\mathcal B_O(x_O)
=
\left(
\frac{\pi_hL_h(x_O)}
{\sum_{g=1}^{K}\pi_gL_g(x_O)}
\right)_{h=1}^{K}.
```

For the shared diagonal Gaussian observation model,
this becomes

```math
\mathcal B_O(x_O)
=
\left(
\frac{\pi_h e^{-q_h/2}}
{\sum_{g=1}^{K}\pi_g e^{-q_g/2}}
\right)_{h=1}^{K}.
```

The mathematical development has established:

- Existence of the marginal evidence density.
- Strict positivity of the Bayesian normalisation.
- Validity of the posterior conditional probability kernel.
- Posterior nonnegativity.
- Posterior normalisation.
- Exact preservation of prior support.
- Prior and likelihood scaling invariance.
- Uniqueness almost everywhere of conditional probability
  kernels.
- Pointwise uniqueness of the continuous posterior version.
- Smooth dependence on observed feature values.
- Analytical posterior gradients.
- Quantitative observation stability bounds.
- Aggregation of composite historical probabilities.
- Conditional historical subset normalisation.
- Sequential Bayesian updating.
- Independent-entity posterior factorisation.
- Conservation of prior probability in expectation.
- Posterior martingale properties.
- Fundamental limitations of posterior confidence.

These results complete the central probabilistic
construction of RBIA.

The Bayesian inverse determines a distribution over
explicitly specified historical hypotheses.

It does not eliminate historical uncertainty, establish
universal identifiability or guarantee that the true
historical explanation is contained in the model.

The mathematical results are consequences of the
stated assumptions and established probability theory.

No claim of independent novelty is made for
Bayes' theorem or its standard mathematical properties.

---

## Mathematical References

The mathematical subjects underlying this document include:

- Finite probability spaces.
- Probability measures and sigma-algebras.
- Conditional probability distributions.
- Radon-Nikodym derivatives.
- Finite mixture distributions.
- Bayesian statistical inference.
- Gaussian likelihood theory.
- Probability simplex geometry.
- Multivariate differential calculus.
- Lipschitz continuity.
- Conditional expectation.
- Martingale convergence.
- Bayesian sequential updating.

Suggested mathematical references:

- George Casella and Roger L. Berger,
  Statistical Inference.
- Patrick Billingsley,
  Probability and Measure.
- Rick Durrett,
  Probability: Theory and Examples.
- David Williams,
  Probability with Martingales.
- Andrew Gelman and colleagues,
  Bayesian Data Analysis.
- James O. Berger,
  Statistical Decision Theory and Bayesian Analysis.

Additional methodological references:

- [Bayesian Workflow](https://arxiv.org/abs/2011.01808)
- [Validating Bayesian Inference Algorithms with Simulation-Based Calibration](https://arxiv.org/abs/1804.06788)

Established mathematical results are applied to
the RBIA framework for theoretical clarity.

---

## Navigation

- [Return to Mathematical Foundations — Section 6](../theory.md#6-bayesian-posterior-inversion)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 05 — Gaussian Observation Model](05-gaussian-likelihood.md)
- [Next: 07 — Posterior Odds and Decision Theory](07-decision-theory.md)
