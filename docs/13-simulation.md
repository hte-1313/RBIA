
# 13 — Generative Simulation and Posterior Consistency

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 13](../theory.md#13-generative-simulation-and-posterior-consistency)
- [Mathematical proof index](README.md)
- [Previous: Information theory and posterior uncertainty](12-information.md)
- [Next: Logarithmic transformations](14-log-space.md)

---

## 1. Purpose and Mathematical Scope

Reverse Bayesian Imprinting Analysis defines a
probabilistic relationship between candidate
historical configurations and their expected
observable imprints.

The generative direction of this relationship
allows synthetic observations to be constructed
from known historical hypotheses.

The inverse direction uses those observations
to infer probability distributions over the
candidate historical space.

Generative simulation therefore provides a
controlled mathematical environment in which
historical inference can be examined against
known generating labels.

This document establishes:

- Construction of the historical generative model.
- Categorical historical sampling.
- Gaussian random vector generation.
- Conditional observation distributions.
- Gaussian mixture representations.
- Joint and marginal probability laws.
- Population means and covariance matrices.
- Conditional and marginal feature dependence.
- Characteristic and moment-generating functions.
- Higher-order population moments.
- Missing Completely at Random mechanisms.
- Observation-mask probabilities.
- Expected missingness and missingness variance.
- Historical sampling frequencies.
- Monte Carlo estimation.
- Strong laws of large numbers.
- Central limit approximations.
- Finite-sample concentration bounds.
- Model-relative recovery performance.
- Population calibration and proper scoring.
- Repeated-observation posterior inference.
- Sufficient statistics for repeated Gaussian measurements.
- Almost-sure posterior consistency.
- Asymptotic posterior concentration rates.
- Observational equivalence under repeated evidence.
- Consistency under independently varying observation masks.
- Irreducible historical classification error.
- Numerical simulation and finite-precision limitations.

The public `simulate` function is implemented
in RBIA v0.1.3.

The probability identities and statistical
convergence theorems are derived mathematical
properties.

Repeated evidence pooling, asymptotic concentration
diagnostics and the additional statistical
estimators developed here are not dedicated
public operations in RBIA v0.1.3.

All mathematical derivations concern ideal
probability distributions and exact real arithmetic
unless explicitly stated otherwise.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| E | Number of potential historical events |
| n | Number of simulated entities or repeated observations |
| H | Latent historical random variable |
| Hₕ | Candidate historical hypothesis h |
| Jᵢ | Historical index of simulated entity i |
| π | Normalised historical prior |
| mₕ | Expected observation vector under history h |
| M | Matrix of candidate historical mean vectors |
| σ | Vector of measurement standard deviations |
| Σ | Shared measurement covariance matrix |
| Zᵢ | Standard Gaussian random vector |
| Xᵢ | Complete synthetic observation vector |
| Xᵢⱼ | Feature j of synthetic entity i |
| μ | Marginal population mean |
| Cₘ | Covariance of historical expected means |
| V | Marginal population covariance |
| Rᵢⱼ | Feature-availability indicator |
| Oᵢ | Observed-feature index set of entity i |
| r | Missingness probability |
| Lₕ | Conditional observation density |
| pₕ | Historical posterior probability |
| Nₕ | Number of sampled entities from history h |
| X̄ₙ | Sample mean |
| Sₙ | Sample covariance matrix |
| dₐᵦ | Mahalanobis separation |
| C | Observational equivalence class |
| KL | Kullback-Leibler divergence |
| Φ | Standard Gaussian cumulative distribution function |
| Fₙ | Information available after n repeated observations |
| R* | Minimum expected classification risk |

The mathematical historical indices are written
using one-based indexing.

The RBIA Python simulator returns zero-based
integer candidate indices.

Thus mathematical history H-h corresponds to
Python label h minus one.

The symbol n is used for either a population
sample of independent entities or repeated
measurements of one history.

The relevant interpretation is stated explicitly
for each result.

---

## 3. Fundamental Mathematical Assumptions

### Assumption 3.1 — Finite Historical Hypothesis Space

Let

$$
\mathcal H=\{H_1,\ldots,H_K\},\qquad K\geq1.
$$

Each candidate has a specified expected observation
vector

$$
m_h\in\mathbb R^D.
$$

All candidate mean coordinates are finite.

### Assumption 3.2 — Valid Historical Prior

The historical prior satisfies

$$
\pi_h\geq0,\qquad\sum_{h=1}^{K}\pi_h=1.
$$

At least one history has positive prior probability.

Define the positive support by

$$
S_\pi=\{h:\pi_h>0\}.
$$

### Assumption 3.3 — Shared Gaussian Measurement Noise

For every feature,

$$
0<\sigma_j<\infty.
$$

Define the diagonal noise-scaling matrix by

$$
B=\mathrm{diag}(\sigma_1,\ldots,\sigma_D).
$$

The measurement covariance matrix is

$$
\Sigma=BB^\top=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2).
$$

Since every measurement standard deviation is
strictly positive, Sigma is positive definite.

### Assumption 3.4 — Independent Entity Generation

For ordinary generative simulation, historical
indices are independently sampled according
to the same prior distribution.

Standard Gaussian noise vectors are independently
generated across entities and independently of
the historical indices.

### Assumption 3.5 — Independent Missingness

Where synthetic missingness is introduced,
the availability indicators are independent
across entries and independent of the complete
generated observations and historical labels.

### Assumption 3.6 — Fixed Generating Parameters

The historical means, prior probabilities and
measurement uncertainty remain fixed throughout
the experiment.

### Assumption 3.7 — Correct Specification for Consistency

Posterior consistency results additionally require
that the true repeated-observation law is represented
by a positively supported candidate in the model.

These assumptions do not assert that the same
model correctly describes an external physical
or historical system.

---

## 4. Mathematical Construction of the Generative Model

For each independent entity i, draw a historical
index

$$
J_i\sim\mathrm{Categorical}(\pi).
$$

Independently draw a standard Gaussian vector

$$
Z_i\sim\mathcal N_D(0,I_D).
$$

Define the complete synthetic observation by

$$
X_i=m_{J_i}+BZ_i.
$$

**Equation (1).**

Coordinatewise,

$$
X_{ij}=m_{J_i,j}+\sigma_jZ_{ij}.
$$

**Equation (2).**

This is the fundamental RBIA simulation equation.

The selected historical mean determines the
expected imprint.

The Gaussian term represents measurement
uncertainty around that expected imprint.

If the historical means are constructed using
the exponential forward model, then

$$
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

Substituting into Equation (2) gives

$$
X_{ij}=b_j+\sum_{e=1}^{E}s_{J_i,e}a_{ej}e^{-\lambda_et_{J_i,e}}+\sigma_jZ_{ij}.
$$

**Equation (3).**

Thus synthetic observations can be generated
from the complete exponential historical
forward construction.

The simulator itself operates on the candidate
mean matrix already supplied to the model.

It does not independently estimate event ages,
strengths or decay rates.

---

## 5. Categorical Historical Sampling

### Definition 5.1 — Categorical Distribution

A categorical historical index J satisfies

$$
P(J=h)=\pi_h,\qquad h=1,\ldots,K.
$$

### Proposition 5.1 — Normalisation

$$
\sum_{h=1}^{K}P(J=h)=1.
$$

### Proof

Substitute the categorical probabilities:

$$
\sum_{h=1}^{K}P(J=h)=\sum_{h=1}^{K}\pi_h=1.
$$

**Q.E.D.**

### Proposition 5.2 — Zero-Prior Exclusion

If

$$
\pi_h=0,
$$

then

$$
P(J=h)=0.
$$

A history excluded by the mathematical prior
cannot be generated by categorical sampling.

### Definition 5.2 — Historical Indicator Variable

For each candidate history, define

$$
Y_{ih}=\mathbf{1}_{\{J_i=h\}}.
$$

Exactly one historical indicator equals one
for each generated entity:

$$
\sum_{h=1}^{K}Y_{ih}=1.
$$

### Theorem 5.1 — Historical Indicator Expectation

$$
\mathbb E[Y_{ih}]=\pi_h.
$$

### Proof

The indicator equals one with probability
pi-h and zero otherwise.

Therefore,

$$
\mathbb E[Y_{ih}]=1\cdot\pi_h+0\cdot(1-\pi_h)=\pi_h.
$$

**Q.E.D.**

### Corollary 5.1 — Historical Indicator Variance

$$
\mathrm{Var}(Y_{ih})=\pi_h(1-\pi_h).
$$

This follows from the standard Bernoulli variance
identity.

---

## 6. Categorical Covariance Structure

Define the complete historical indicator vector

$$
Y_i=(Y_{i1},\ldots,Y_{iK})^\top.
$$

### Theorem 6.1 — Categorical Mean Vector

$$
\mathbb E[Y_i]=\pi.
$$

### Theorem 6.2 — Categorical Covariance Matrix

$$
\mathrm{Cov}(Y_i)=\mathrm{diag}(\pi)-\pi\pi^\top.
$$

**Equation (4).**

### Proof

The product of indicators belonging to
different candidate histories is zero:

$$
Y_{ih}Y_{ig}=0,\qquad h\neq g.
$$

This follows because one entity cannot
simultaneously possess two mutually exclusive
candidate labels.

For identical indices,

$$
Y_{ih}^2=Y_{ih}.
$$

Consequently,

$$
\mathbb E[Y_iY_i^\top]=\mathrm{diag}(\pi).
$$

Using the covariance definition,

$$
\mathrm{Cov}(Y_i)=\mathbb E[Y_iY_i^\top]-\mathbb E[Y_i]\mathbb E[Y_i]^\top.
$$

Substitution gives

$$
\mathrm{Cov}(Y_i)=\mathrm{diag}(\pi)-\pi\pi^\top.
$$

**Q.E.D.**

### Corollary 6.1 — Cross-History Indicator Covariance

For different historical indices,

$$
\mathrm{Cov}(Y_{ih},Y_{ig})=-\pi_h\pi_g.
$$

### Remark 6.1 — Relationship to Prior Sensitivity

The same categorical covariance structure
appears in the posterior sensitivity Jacobian:

$$
J_p=\mathrm{diag}(p)-pp^\top.
$$

See [Prior Perturbation and Sensitivity](11-prior-sensitivity.md).

The categorical covariance matrix is therefore
fundamental to both generative historical
sampling and differential posterior sensitivity.

---

## 7. Conditional Gaussian Observation Distribution

### Theorem 7.1 — Conditional Gaussian Law

Conditional on the generating historical index,

$$
X_i\mid J_i=h\sim\mathcal N_D(m_h,\Sigma).
$$

**Equation (5).**

### Proof

The generative construction is

$$
X_i=m_{J_i}+BZ_i.
$$

Conditional on J-i equal to h, the mean
vector becomes fixed:

$$
X_i=m_h+BZ_i.
$$

The Gaussian vector Z-i is independent
of J-i.

Therefore, conditioning on the historical
index does not change its distribution.

An affine transformation of a multivariate
Gaussian random vector remains Gaussian.

The conditional mean is

$$
\mathbb E[X_i\mid J_i=h]=m_h+B\mathbb E[Z_i].
$$

Since

$$
\mathbb E[Z_i]=0,
$$

we obtain

$$
\mathbb E[X_i\mid J_i=h]=m_h.
$$

The conditional covariance is

$$
\mathrm{Cov}(X_i\mid J_i=h)=B\mathrm{Cov}(Z_i)B^\top.
$$

Since the standard Gaussian covariance is
the identity matrix,

$$
\mathrm{Cov}(Z_i)=I_D.
$$

Consequently,

$$
\mathrm{Cov}(X_i\mid J_i=h)=BI_DB^\top=BB^\top.
$$

By definition,

$$
BB^\top=\Sigma.
$$

Thus,

$$
X_i\mid J_i=h\sim\mathcal N_D(m_h,\Sigma).
$$

**Q.E.D.**

### Corollary 7.1 — Conditional Feature Distributions

For every historical index and feature,

$$
X_{ij}\mid J_i=h\sim\mathcal N(m_{hj},\sigma_j^2).
$$

### Corollary 7.2 — Conditional Independence of Features

Because the conditional distribution is Gaussian
with diagonal covariance, its feature coordinates
are conditionally independent.

Hence,

$$
L_h(x)=\prod_{j=1}^{D}L_{hj}(x_j).
$$

This conditional independence must not be confused
with unconditional independence after averaging
over the historical prior.

---

## 8. Conditional Observation Density

By the multivariate Gaussian density formula,

$$
L_h(x)=\frac{1}{(2\pi)^{D/2}\det(\Sigma)^{1/2}}\exp\left[-\frac12(x-m_h)^\top\Sigma^{-1}(x-m_h)\right].
$$

Because Sigma is diagonal,

$$
\det(\Sigma)=\prod_{j=1}^{D}\sigma_j^2.
$$

Its inverse is

$$
\Sigma^{-1}=\mathrm{diag}(\sigma_1^{-2},\ldots,\sigma_D^{-2}).
$$

Consequently,

$$
L_h(x)=\prod_{j=1}^{D}\frac{1}{\sqrt{2\pi}\sigma_j}\exp\left[-\frac12\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2\right].
$$

**Equation (6).**

This is the same conditional Gaussian density
used by the mathematical inverse model.

See [Gaussian Observation Model](05-gaussian-likelihood.md).

### Mathematical Interpretation

The simulation and inference directions are
constructed using the same conditional
probability model.

The forward probability law generates
observations given a historical label.

Bayesian inversion estimates historical
probabilities given those observations.

---

## 9. Joint Historical-Observation Distribution

### Theorem 9.1 — Joint Density

The joint historical-observation density is

$$
f_{J,X}(h,x)=\pi_hL_h(x).
$$

### Proof

By conditional probability factorisation,

$$
P(J=h,X\in A)=P(J=h)P(X\in A\mid J=h)
$$

for every measurable observation region A.

Using the categorical prior and conditional
density,

$$
P(J=h,X\in A)=\pi_h\int_A L_h(x)\,dx.
$$

Therefore, the joint density with respect to
counting measure over histories and Lebesgue
measure over observations is

$$
f_{J,X}(h,x)=\pi_hL_h(x).
$$

**Q.E.D.**

### Corollary 9.1 — Joint Normalisation

$$
\sum_{h=1}^{K}\int_{\mathbb R^D}f_{J,X}(h,x)\,dx=1.
$$

### Proof

Substituting the joint density,

$$
\sum_h\int\pi_hL_h(x)\,dx=\sum_h\pi_h\int L_h(x)\,dx.
$$

Every conditional Gaussian density integrates
to one.

Therefore,

$$
\sum_h\int\pi_hL_h(x)\,dx=\sum_h\pi_h=1.
$$

**Q.E.D.**

---

## 10. Marginal Gaussian Mixture Distribution

### Theorem 10.1 — Prior Predictive Density

The marginal observation density is

$$
f_X(x)=\sum_{h=1}^{K}\pi_hL_h(x).
$$

**Equation (7).**

### Proof

Marginalising over the discrete historical
variable gives

$$
f_X(x)=\sum_hf_{J,X}(h,x).
$$

Using the joint density from Theorem 9.1,

$$
f_X(x)=\sum_h\pi_hL_h(x).
$$

**Q.E.D.**

### Corollary 10.1 — Gaussian Mixture Representation

The unconditional observation law is the finite
Gaussian mixture

$$
P_X=\sum_{h=1}^{K}\pi_h\mathcal N_D(m_h,\Sigma).
$$

Every mixture component has the same
conditional covariance but may possess
a different expected historical imprint.

### Corollary 10.2 — Bayesian Inversion

The conditional probability of the generating
historical label is

$$
P(J=h\mid X=x)=\frac{\pi_hL_h(x)}{\sum_g\pi_gL_g(x)}.
$$

This is exactly the mathematical RBIA posterior.

### Remark 10.1 — Mixture Versus Single Gaussian

A finite mixture of Gaussian components is
not generally itself Gaussian.

Even when every component has identical
covariance, different historical mean vectors
can produce:

- Multimodality.
- Asymmetry.
- Non-Gaussian higher-order moments.
- Marginal feature dependence.

The Gaussian assumption applies conditionally
on history.

It must not automatically be imposed on the
complete prior predictive population.

---

## 11. Population Mean

### Definition 11.1 — Marginal Historical Observation Mean

Define

$$
\mu=\mathbb E[X].
$$

### Theorem 11.1 — Prior-Weighted Population Mean

$$
\mu=\sum_{h=1}^{K}\pi_hm_h.
$$

**Equation (8).**

### Proof

By the law of total expectation,

$$
\mathbb E[X]=\mathbb E[\mathbb E[X\mid J]].
$$

The conditional mean is

$$
\mathbb E[X\mid J=h]=m_h.
$$

Therefore,

$$
\mathbb E[X]=\sum_{h=1}^{K}P(J=h)m_h.
$$

Substituting the categorical probabilities gives

$$
\mu=\sum_{h=1}^{K}\pi_hm_h.
$$

**Q.E.D.**

### Corollary 11.1 — Coordinatewise Mean

For every feature,

$$
\mu_j=\sum_{h=1}^{K}\pi_hm_{hj}.
$$

### Corollary 11.2 — Matrix Representation

Let M be the K-by-D historical mean matrix,
with row h equal to the transpose of m-h.

Then

$$
\mu=M^\top\pi.
$$

### Geometric Interpretation

The population mean is a convex combination
of the candidate historical means.

Consequently, it belongs to their convex hull:

$$
\mu\in\mathrm{conv}\{m_h:h\in S_\pi\}.
$$

The mean of the synthetic population need
not coincide with any individual historical
candidate.

---

## 12. Historical Mean Covariance

Define the covariance of the randomly selected
historical mean vector by

$$
C_m=\mathrm{Cov}(m_J).
$$

### Theorem 12.1 — Historical Covariance Representation

$$
C_m=\sum_{h=1}^{K}\pi_h(m_h-\mu)(m_h-\mu)^\top.
$$

**Equation (9).**

### Proof

By the covariance definition,

$$
C_m=\mathbb E[(m_J-\mu)(m_J-\mu)^\top].
$$

The selected mean vector equals m-h with
probability pi-h.

Therefore,

$$
C_m=\sum_h\pi_h(m_h-\mu)(m_h-\mu)^\top.
$$

**Q.E.D.**

### Corollary 12.1 — Alternative Representation

$$
C_m=\sum_h\pi_hm_hm_h^\top-\mu\mu^\top.
$$

### Proof

Expand the centred outer product:

$$
(m_h-\mu)(m_h-\mu)^\top=m_hm_h^\top-m_h\mu^\top-\mu m_h^\top+\mu\mu^\top.
$$

Take the prior-weighted sum.

Using

$$
\sum_h\pi_hm_h=\mu
$$

and

$$
\sum_h\pi_h=1,
$$

the cross terms simplify to give

$$
C_m=\sum_h\pi_hm_hm_h^\top-\mu\mu^\top.
$$

**Q.E.D.**

### Theorem 12.2 — Positive Semidefiniteness

$$
C_m\succeq0.
$$

### Proof

For any real vector v,

$$
v^\top C_mv=\sum_h\pi_h[v^\top(m_h-\mu)]^2.
$$

Every term is nonnegative.

Consequently,

$$
v^\top C_mv\geq0.
$$

**Q.E.D.**

---

## 13. Population Covariance

### Theorem 13.1 — Law of Total Covariance

The marginal covariance of complete synthetic
observations is

$$
V=\mathrm{Cov}(X)=\Sigma+C_m.
$$

Equivalently,

$$
\mathrm{Cov}(X)=\Sigma+\sum_{h=1}^{K}\pi_h(m_h-\mu)(m_h-\mu)^\top.
$$

**Equation (10).**

### Proof

The generative equation is

$$
X=m_J+BZ.
$$

Subtract the population mean:

$$
X-\mu=(m_J-\mu)+BZ.
$$

The covariance is

$$
\mathrm{Cov}(X)=\mathbb E[(X-\mu)(X-\mu)^\top].
$$

Expanding gives four terms:

$$
\mathrm{Cov}(X)=\mathbb E[(m_J-\mu)(m_J-\mu)^\top]+\mathbb E[BZZ^\top B^\top]+\mathbb E[(m_J-\mu)Z^\top B^\top]+\mathbb E[BZ(m_J-\mu)^\top].
$$

The first term is C-m.

The second term is

$$
B\mathbb E[ZZ^\top]B^\top=BI_DB^\top=\Sigma.
$$

Because the Gaussian noise is independent
of the historical index and has zero mean,

$$
\mathbb E[(m_J-\mu)Z^\top B^\top]=0.
$$

The remaining cross term also equals zero.

Consequently,

$$
\mathrm{Cov}(X)=C_m+\Sigma.
$$

**Q.E.D.**

### Alternative Conditional Covariance Proof

The law of total covariance gives

$$
\mathrm{Cov}(X)=\mathbb E[\mathrm{Cov}(X\mid J)]+\mathrm{Cov}(\mathbb E[X\mid J]).
$$

Since the conditional covariance is always
Sigma,

$$
\mathbb E[\mathrm{Cov}(X\mid J)]=\Sigma.
$$

The conditional mean is m-J, so

$$
\mathrm{Cov}(\mathbb E[X\mid J])=C_m.
$$

Substituting establishes the same result.

**Q.E.D.**

### Mathematical Interpretation

The complete population covariance consists
of two distinct uncertainty sources:

1. Within-history measurement variability.
2. Between-history expected imprint variability.

These components must not be conflated.

---

## 14. Coordinatewise Population Variance and Covariance

### Corollary 14.1 — Marginal Feature Variance

For feature j,

$$
\mathrm{Var}(X_j)=\sigma_j^2+\sum_h\pi_h(m_{hj}-\mu_j)^2.
$$

Thus,

$$
\mathrm{Var}(X_j)\geq\sigma_j^2.
$$

### Equality Condition

The marginal variance equals the conditional
measurement variance precisely when

$$
m_{hj}=\mu_j
$$

for every positively supported history.

### Corollary 14.2 — Marginal Cross-Feature Covariance

For two distinct features j and k,

$$
\mathrm{Cov}(X_j,X_k)=\sum_h\pi_h(m_{hj}-\mu_j)(m_{hk}-\mu_k).
$$

The conditional measurement covariance does not
contribute because it is diagonal.

### Mathematical Interpretation

Even though feature noise is independent
conditional on historical identity, marginal
observations can become correlated because
the same latent historical label influences
multiple features.

### Remark 14.1 — Zero Covariance Is Not General Independence

A Gaussian mixture can possess zero covariance
between two coordinates while those coordinates
remain statistically dependent.

Therefore, diagonal marginal covariance
does not by itself establish marginal
independence.

---

## 15. Matrix Representation of Population Covariance

Let M be the K-by-D historical mean matrix.

Let Y be the categorical one-hot historical
indicator vector.

Then

$$
m_J=M^\top Y.
$$

### Theorem 15.1 — Historical Covariance Matrix Factorisation

$$
C_m=M^\top[\mathrm{diag}(\pi)-\pi\pi^\top]M.
$$

**Equation (11).**

### Proof

Using the covariance transformation identity,

$$
\mathrm{Cov}(M^\top Y)=M^\top\mathrm{Cov}(Y)M.
$$

By Theorem 6.2,

$$
\mathrm{Cov}(Y)=\mathrm{diag}(\pi)-\pi\pi^\top.
$$

Substitution establishes the result.

**Q.E.D.**

### Corollary 15.1 — Complete Population Covariance

$$
V=\Sigma+M^\top[\mathrm{diag}(\pi)-\pi\pi^\top]M.
$$

### Corollary 15.2 — Historical Covariance Rank Bound

Let s be the number of positively supported
historical hypotheses.

Then

$$
\mathrm{rank}(C_m)\leq\min\{D,s-1\}.
$$

### Proof

The categorical covariance matrix has rank
s minus one.

For any compatible matrix product,

$$
\mathrm{rank}(ABC)\leq\min\{\mathrm{rank}(A),\mathrm{rank}(B),\mathrm{rank}(C)\}.
$$

Applying this to the historical covariance
factorisation gives

$$
\mathrm{rank}(C_m)\leq s-1.
$$

Because C-m is D-by-D, its rank cannot
exceed D.

Combining the two bounds proves the result.

**Q.E.D.**

### Corollary 15.3 — Positive-Definite Population Covariance

Because Sigma is positive definite and C-m
is positive semidefinite,

$$
V\succ0.
$$

### Proof

For every nonzero vector v,

$$
v^\top Vv=v^\top\Sigma v+v^\top C_mv.
$$

The first term is strictly positive.

The second term is nonnegative.

Therefore,

$$
v^\top Vv>0.
$$

**Q.E.D.**

---

## 16. Historical Second-Moment Matrix

### Theorem 16.1 — Uncentred Observation Second Moment

$$
\mathbb E[XX^\top]=\Sigma+\sum_h\pi_hm_hm_h^\top.
$$

### Proof

Conditional on history h,

$$
\mathrm{Cov}(X\mid J=h)=\Sigma.
$$

By the covariance identity,

$$
\mathbb E[XX^\top\mid J=h]=\Sigma+m_hm_h^\top.
$$

Take expectations over the historical index:

$$
\mathbb E[XX^\top]=\sum_h\pi_h(\Sigma+m_hm_h^\top).
$$

Since the prior probabilities sum to one,

$$
\mathbb E[XX^\top]=\Sigma+\sum_h\pi_hm_hm_h^\top.
$$

**Q.E.D.**

### Corollary 16.1 — Expected Squared Observation Magnitude

Taking the trace gives

$$
\mathbb E[\|X\|_2^2]=\mathrm{tr}(\Sigma)+\sum_h\pi_h\|m_h\|_2^2.
$$

For the diagonal RBIA covariance,

$$
\mathrm{tr}(\Sigma)=\sum_{j=1}^{D}\sigma_j^2.
$$

Thus,

$$
\mathbb E[\|X\|_2^2]=\sum_{j=1}^{D}\sigma_j^2+\sum_h\pi_h\|m_h\|_2^2.
$$

---

## 17. Moment-Generating Function

### Definition 17.1 — Multivariate Moment-Generating Function

For a random vector X, define

$$
M_X(t)=\mathbb E[e^{t^\top X}]
$$

where

$$
t\in\mathbb R^D.
$$

### Theorem 17.1 — Gaussian Mixture Moment-Generating Function

For the historical generative model,

$$
M_X(t)=e^{t^\top\Sigma t/2}\sum_h\pi_he^{t^\top m_h}.
$$

**Equation (12).**

### Proof

By conditional expectation,

$$
M_X(t)=\sum_h\pi_h\mathbb E[e^{t^\top X}\mid J=h].
$$

Conditional on history h, X is Gaussian
with mean m-h and covariance Sigma.

The Gaussian moment-generating function is

$$
\mathbb E[e^{t^\top X}\mid J=h]=e^{t^\top m_h+t^\top\Sigma t/2}.
$$

Substituting gives

$$
M_X(t)=\sum_h\pi_he^{t^\top m_h+t^\top\Sigma t/2}.
$$

The covariance term is independent of the
historical index.

Extracting it yields

$$
M_X(t)=e^{t^\top\Sigma t/2}\sum_h\pi_he^{t^\top m_h}.
$$

**Q.E.D.**

### Corollary 17.1 — Existence of Moments

Because the candidate set is finite and all
model means and noise parameters are finite,
the moment-generating function exists for
every finite real vector t.

Consequently, all finite-order polynomial
moments of the ideal Gaussian mixture exist.

### Corollary 17.2 — Characteristic Function

For real t, the characteristic function is

$$
\varphi_X(t)=e^{-t^\top\Sigma t/2}\sum_h\pi_he^{it^\top m_h},
$$

where i is the imaginary unit.

---

## 18. Exact Gaussianity of the Marginal Population

### Theorem 18.1 — Gaussian Marginal Characterisation

The marginal observation distribution is Gaussian
if and only if all positively supported historical
mean vectors are identical.

### Proof of Sufficiency

Suppose every supported historical mean equals
a common vector m-zero.

Then

$$
m_J=m_0
$$

almost surely.

The generative equation reduces to

$$
X=m_0+BZ.
$$

Therefore,

$$
X\sim\mathcal N_D(m_0,\Sigma).
$$

### Proof of Necessity

Suppose the marginal observation distribution
is Gaussian.

Its mean and covariance must equal the previously
derived population moments:

$$
X\sim\mathcal N_D(\mu,\Sigma+C_m).
$$

Its moment-generating function is consequently

$$
M_X(t)=e^{t^\top\mu+t^\top(\Sigma+C_m)t/2}.
$$

The mixture moment-generating function from
Theorem 17.1 is

$$
M_X(t)=e^{t^\top\Sigma t/2}\sum_h\pi_he^{t^\top m_h}.
$$

Equating the two expressions and cancelling
the common positive covariance factor gives

$$
\sum_h\pi_he^{t^\top m_h}=e^{t^\top\mu+t^\top C_mt/2}.
$$

The left-hand side is the moment-generating
function of the finite-valued random vector m-J.

The right-hand side is the moment-generating
function of a possibly degenerate Gaussian
random vector with covariance C-m.

By uniqueness of moment-generating functions,
m-J must possess that Gaussian law.

If C-m were nonzero, its positive semidefinite
structure would imply the existence of a
direction v satisfying

$$
v^\top C_mv>0.
$$

The scalar projection of m-J in that direction
would then be a nondegenerate Gaussian random
variable.

However, m-J takes only finitely many values.

Its scalar projection must therefore also
take only finitely many values.

A nondegenerate Gaussian distribution cannot
have finite support.

This is a contradiction.

Consequently,

$$
C_m=0.
$$

Using the historical covariance representation,

$$
\mathrm{tr}(C_m)=\sum_h\pi_h\|m_h-\mu\|_2^2.
$$

The sum can equal zero only when every
positively supported mean equals mu.

Thus all supported historical mean vectors
are identical.

**Q.E.D.**

### Mathematical Interpretation

A nontrivial historical Gaussian mixture is
generally not a single Gaussian population.

Approximating it using only its mean and
covariance can discard historical mixture
structure.

---

## 19. Higher-Order Feature Moments

Consider one feature j.

Define its history-dependent centred mean by

$$
A_h=m_{hj}-\mu_j.
$$

The centred observation is

$$
X_j-\mu_j=A_J+\sigma_jZ_j.
$$

The standard Gaussian moments satisfy

$$
\mathbb E[Z_j]=0,\qquad\mathbb E[Z_j^2]=1,
$$

$$
\mathbb E[Z_j^3]=0,\qquad\mathbb E[Z_j^4]=3.
$$

### Theorem 19.1 — Third Central Moment

$$
\mathbb E[(X_j-\mu_j)^3]=\sum_h\pi_h(m_{hj}-\mu_j)^3.
$$

### Proof

Expand the cube:

$$
(A_J+\sigma_jZ_j)^3=A_J^3+3A_J^2\sigma_jZ_j+3A_J\sigma_j^2Z_j^2+\sigma_j^3Z_j^3.
$$

Take expectations using independence.

The second and fourth terms vanish because
the corresponding odd Gaussian moments
are zero.

The third term also vanishes because

$$
\mathbb E[A_J]=0.
$$

Therefore,

$$
\mathbb E[(X_j-\mu_j)^3]=\mathbb E[A_J^3].
$$

Expanding the categorical expectation establishes
the result.

**Q.E.D.**

### Theorem 19.2 — Fourth Central Moment

$$
\mathbb E[(X_j-\mu_j)^4]=\mathbb E[A_J^4]+6\sigma_j^2\mathbb E[A_J^2]+3\sigma_j^4.
$$

### Proof

Expand the fourth power using the binomial
identity.

Independence permits separating historical
and Gaussian expectations.

Terms containing odd Gaussian moments vanish.

The remaining terms are

$$
\mathbb E[A_J^4]+6\sigma_j^2\mathbb E[A_J^2]\mathbb E[Z_j^2]+\sigma_j^4\mathbb E[Z_j^4].
$$

Substituting the standard Gaussian moments
gives

$$
\mathbb E[(X_j-\mu_j)^4]=\mathbb E[A_J^4]+6\sigma_j^2\mathbb E[A_J^2]+3\sigma_j^4.
$$

**Q.E.D.**

### Mathematical Interpretation

Higher-order characteristics of the complete
observation population depend on the distribution
of historical mean vectors, even though
the conditional measurement noise is Gaussian.

---

## 20. Independent Synthetic Entities

Assume independently generated historical indices
and Gaussian noise vectors:

$$
(J_1,Z_1),\ldots,(J_n,Z_n).
$$

Each pair possesses the same joint distribution.

### Theorem 20.1 — Independent and Identically Distributed Observations

The generated complete observation vectors

$$
X_1,\ldots,X_n
$$

are independent and identically distributed
according to the prior predictive Gaussian
mixture.

### Proof

Each observation is a measurable function
of its own independent generating pair:

$$
X_i=m_{J_i}+BZ_i.
$$

Measurable functions of independent random
variables remain independent.

Because the generating pairs have identical
distributions and use the same transformation,
the resulting observation distributions
are identical.

Their common distribution is the Gaussian
mixture established in Theorem 10.1.

**Q.E.D.**

### Corollary 20.1 — Joint Population Sample Density

$$
f(x_1,\ldots,x_n)=\prod_{i=1}^{n}\left[\sum_h\pi_hL_h(x_i)\right].
$$

### Important Distinction

This population sample density differs from

$$
\sum_h\pi_h\prod_{i=1}^{n}L_h(x_i),
$$

which represents repeated observations
generated from one shared latent history.

The first model draws a separate historical
label for each entity.

The second model draws one historical label
and reuses it for every measurement.

RBIA's ordinary `simulate` function implements
the first construction.

---

## 21. Historical Sample Counts

Define the number of entities generated under
history h by

$$
N_h=\sum_{i=1}^{n}Y_{ih}.
$$

### Theorem 21.1 — Multinomial Historical Counts

$$
(N_1,\ldots,N_K)\sim\mathrm{Multinomial}(n;\pi_1,\ldots,\pi_K).
$$

### Proof

Let the nonnegative integer counts be

$$
n_1,\ldots,n_K
$$

with

$$
\sum_hn_h=n.
$$

Any specific ordered historical label sequence
containing those counts has probability

$$
\prod_h\pi_h^{n_h}.
$$

The number of ordered sequences with those
same counts is

$$
\frac{n!}{n_1!\cdots n_K!}.
$$

Summing their equal probabilities gives

$$
P(N_1=n_1,\ldots,N_K=n_K)=\frac{n!}{n_1!\cdots n_K!}\prod_h\pi_h^{n_h}.
$$

This is the multinomial probability mass
function.

Zero-probability coordinates are interpreted
using the usual empty-product convention.

**Q.E.D.**

### Corollary 21.1 — Marginal Historical Count Distribution

For each history,

$$
N_h\sim\mathrm{Binomial}(n,\pi_h).
$$

### Corollary 21.2 — Expected Historical Count

$$
\mathbb E[N_h]=n\pi_h.
$$

### Corollary 21.3 — Historical Count Variance

$$
\mathrm{Var}(N_h)=n\pi_h(1-\pi_h).
$$

### Corollary 21.4 — Cross-History Count Covariance

For distinct histories,

$$
\mathrm{Cov}(N_h,N_g)=-n\pi_h\pi_g.
$$

These identities follow by summing the
independent entity-level categorical
indicator moments.

---

## 22. Probability of Sampling Rare Histories

### Theorem 22.1 — Probability of Complete Historical Absence

For a specified history h,

$$
P(N_h=0)=(1-\pi_h)^n.
$$

### Proof

Each independent categorical draw excludes
history h with probability one minus pi-h.

For all n draws to exclude that history,
the independent probabilities multiply:

$$
P(N_h=0)=\prod_{i=1}^{n}(1-\pi_h).
$$

Therefore,

$$
P(N_h=0)=(1-\pi_h)^n.
$$

**Q.E.D.**

### Corollary 22.1 — Probability of At Least One Historical Occurrence

$$
P(N_h\geq1)=1-(1-\pi_h)^n.
$$

### Theorem 22.2 — Required Sample Count for Rare-History Coverage

Suppose

$$
0<\pi_h<1
$$

and a desired probability of failing to
sample history h is at most delta, where

$$
0<\delta<1.
$$

Then the minimum required positive sample
count is

$$
n_{\min}=\left\lceil\frac{\log\delta}{\log(1-\pi_h)}\right\rceil.
$$

**Equation (13).**

### Proof

Require

$$
(1-\pi_h)^n\leq\delta.
$$

Taking logarithms gives

$$
n\log(1-\pi_h)\leq\log\delta.
$$

Since the logarithm on the left is negative,
division reverses the inequality:

$$
n\geq\frac{\log\delta}{\log(1-\pi_h)}.
$$

The sample count must be an integer.

Taking the ceiling establishes the minimum.

**Q.E.D.**

### Corollary 22.2 — Small-Prior Approximation

For small positive pi-h,

$$
\log(1-\pi_h)=-\pi_h+O(\pi_h^2).
$$

Consequently, before integer rounding,

$$
n_{\min}\approx\frac{-\log\delta}{\pi_h}.
$$

Rare histories may require extremely large
simulation samples even to be observed once.

### Corollary 22.3 — Coverage of Every Supported History

Let

$$
\pi_{\min}=\min_{h\in S_\pi}\pi_h.
$$

By the union bound,

$$
P(\exists h\in S_\pi:N_h=0)\leq\sum_{h\in S_\pi}(1-\pi_h)^n.
$$

Using

$$
1-u\leq e^{-u}
$$

gives

$$
P(\exists h\in S_\pi:N_h=0)\leq s e^{-n\pi_{\min}},
$$

where s is the support cardinality.

Thus a sufficient sample count for obtaining
every supported history with probability
at least one minus delta is

$$
n\geq\frac{\log(s/\delta)}{\pi_{\min}}.
$$

### Numerical Limitation

These statements assume exact categorical sampling.

If a mathematically positive prior weight rounds
to zero in the represented sampling distribution,
the software simulator will not sample that
history.

Increasing the simulation count cannot recover
a probability that has already become zero
in the actual sampling distribution.

---

## 23. Synthetic Missingness Construction

Let r be the desired missingness probability:

$$
0\leq r\leq1.
$$

For every entity and feature, independently
generate an availability indicator

$$
R_{ij}\sim\mathrm{Bernoulli}(1-r).
$$

The observed synthetic entry is defined by

$$
X_{ij}^{\mathrm{obs}}=
\begin{cases}
X_{ij}, & R_{ij}=1,\\
\mathrm{NaN}, & R_{ij}=0.
\end{cases}
$$

**Equation (14).**

Here NaN is the software representation
of an unavailable measurement.

NaN is not treated as a real numerical
observation or a value of zero.

### Definition 23.1 — Observed-Feature Index Set

For entity i,

$$
O_i=\{j:R_{ij}=1\}.
$$

### Proposition 23.1 — Feature Availability

$$
P(R_{ij}=1)=1-r.
$$

### Proposition 23.2 — Feature Missingness

$$
P(R_{ij}=0)=r.
$$

---

## 24. Missing Completely at Random

### Definition 24.1 — MCAR Mechanism

Missingness is Missing Completely at Random
when the observation mask is independent
of the complete data values and relevant
latent variables.

### Theorem 24.1 — RBIA Ideal Synthetic Missingness Is MCAR

Under the stated generative assumptions,

$$
P(R\mid J,X)=P(R).
$$

**Equation (15).**

### Proof

The availability indicators are generated
independently of both the categorical
historical indices and the Gaussian
measurement vectors.

The complete observations are functions
of those indices and Gaussian vectors.

Independence is preserved under measurable
transformations.

Therefore, the observation mask is independent
of the complete observations and historical
indices jointly.

Consequently,

$$
P(R\mid J,X)=P(R).
$$

**Q.E.D.**

### Corollary 24.1 — Historical Independence of the Mask

$$
P(J=h\mid R)=\pi_h
$$

for every realised mask having positive
probability.

### Corollary 24.2 — No Historical Information From the Mask Alone

$$
I(J;R)=0.
$$

### Remark 24.1 — External Missingness

This construction establishes the intended
ideal synthetic missingness mechanism.

It does not establish that missing values
in an external dataset are MCAR.

Real observation availability may depend on
historical conditions, measurement values
or unobserved processes.

Such mechanisms require separate modelling.

---

## 25. Probability of an Observation Mask

For a fixed observed-feature subset

$$
O\subseteq\{1,\ldots,D\},
$$

the features in O are retained while every
remaining feature is missing.

### Theorem 25.1 — Exact Mask Probability

$$
P(O_i=O)=(1-r)^{|O|}r^{D-|O|}.
$$

### Proof

Each retained feature contributes a probability
factor of one minus r.

Each missing feature contributes a factor
of r.

The availability indicators are independent.

Therefore, the probability of the complete
mask is the product of these factors.

There are |O| retained features and D minus
|O| missing features.

Consequently,

$$
P(O_i=O)=(1-r)^{|O|}r^{D-|O|}.
$$

**Q.E.D.**

### Corollary 25.1 — Number of Observed Features

Define

$$
A_i=\sum_{j=1}^{D}R_{ij}.
$$

Then

$$
A_i\sim\mathrm{Binomial}(D,1-r).
$$

Hence,

$$
P(A_i=k)=\binom Dk(1-r)^kr^{D-k}.
$$

### Corollary 25.2 — Expected Observed Features

$$
\mathbb E[A_i]=D(1-r).
$$

### Corollary 25.3 — Availability Variance

$$
\mathrm{Var}(A_i)=Dr(1-r).
$$

### Corollary 25.4 — Completely Observed Entity

$$
P(A_i=D)=(1-r)^D.
$$

### Corollary 25.5 — Completely Missing Entity

$$
P(A_i=0)=r^D.
$$

At the endpoints r equal to zero or one,
the probabilities are interpreted directly
through the Bernoulli construction.

---

## 26. Total Missingness in a Synthetic Dataset

Define the total number of missing entries by

$$
T_n=\sum_{i=1}^{n}\sum_{j=1}^{D}(1-R_{ij}).
$$

### Theorem 26.1 — Dataset Missingness Distribution

$$
T_n\sim\mathrm{Binomial}(nD,r).
$$

### Proof

Every missingness indicator is Bernoulli
with probability r.

All nD indicators are independent.

Their sum therefore follows the binomial
distribution with nD trials and missingness
probability r.

**Q.E.D.**

### Corollary 26.1 — Expected Missing Entries

$$
\mathbb E[T_n]=nDr.
$$

### Corollary 26.2 — Missingness Count Variance

$$
\mathrm{Var}(T_n)=nDr(1-r).
$$

### Definition 26.1 — Empirical Missingness Rate

For positive n,

$$
\widehat r_n=\frac{T_n}{nD}.
$$

### Corollary 26.3 — Unbiased Missingness Estimation

$$
\mathbb E[\widehat r_n]=r.
$$

### Corollary 26.4 — Missingness Estimator Variance

$$
\mathrm{Var}(\widehat r_n)=\frac{r(1-r)}{nD}.
$$

### Corollary 26.5 — Missingness Standard Error

$$
\mathrm{SE}(\widehat r_n)=\sqrt{\frac{r(1-r)}{nD}}.
$$

### Mathematical Interpretation

A finite simulated dataset need not contain
exactly the requested fraction of missing
measurements.

The empirical fraction fluctuates around
the specified probability.

Those fluctuations decrease with the number
of independent feature entries.

---

## 27. Expected Number of Completely Missing Entities

Let

$$
U_i=\mathbf{1}_{\{A_i=0\}}.
$$

Define the number of completely missing
entities by

$$
Q_n=\sum_{i=1}^{n}U_i.
$$

### Theorem 27.1 — Completely Missing Entity Count

$$
Q_n\sim\mathrm{Binomial}(n,r^D).
$$

### Proof

By Corollary 25.5,

$$
P(A_i=0)=r^D.
$$

Therefore, U-i is Bernoulli with probability
r raised to the power D.

Different entity masks are independent.

Consequently, their sum follows the stated
binomial distribution.

**Q.E.D.**

### Corollary 27.1 — Expected Completely Missing Entities

$$
\mathbb E[Q_n]=nr^D.
$$

### Corollary 27.2 — Probability of At Least One Completely Missing Entity

$$
P(Q_n\geq1)=1-(1-r^D)^n.
$$

### Mathematical Interpretation

A moderately high feature-level missingness
probability can produce completely unobserved
entities, particularly when the number of
features is small.

Under ignorable missingness, those entities
must return the historical prior rather than
an artificially concentrated posterior.

---

## 28. Conditional Distribution After Synthetic Missingness

### Theorem 28.1 — Observed-Coordinate Conditional Gaussian Law

For a realised nonempty mask O of positive
probability,

$$
X_O\mid J=h,R=O\sim\mathcal N_{|O|}(m_{h,O},\Sigma_O).
$$

### Proof

The mask is independent of the complete
observation vector and historical index.

Consequently, conditioning on the mask
does not alter the conditional complete-data
distribution.

The complete conditional distribution is

$$
X\mid J=h\sim\mathcal N_D(m_h,\Sigma).
$$

A coordinate projection of a Gaussian
random vector remains Gaussian.

Its projected mean is m-h restricted
to O.

Its projected covariance is the corresponding
principal submatrix of Sigma.

Therefore,

$$
X_O\mid J=h,R=O\sim\mathcal N_{|O|}(m_{h,O},\Sigma_O).
$$

**Q.E.D.**

### Corollary 28.1 — Correct Historical Posterior Under MCAR

$$
P(J=h\mid X_O=x_O,R=O)=\frac{\pi_hL_{h,O}(x_O)}{\sum_g\pi_gL_{g,O}(x_O)}.
$$

### Proof

The joint likelihood of the observed
values and mask factors as

$$
P(R=O)L_{h,O}(x_O).
$$

The mask probability is common to
every candidate history.

It therefore cancels from the Bayesian
posterior normalisation.

The remaining expression is exactly
the observed-coordinate likelihood
posterior.

**Q.E.D.**

### Corollary 28.2 — All-Missing Prior Recovery

For an empty observed-feature set,

$$
P(J=h\mid O=\varnothing)=\pi_h
$$

whenever the empty-mask event has positive
probability.

This agrees with the missing-data inference
derivation in

[Missing-Data Marginalisation](08-missing-data.md).

---

## 29. Strong Law for Historical Sampling Frequencies

Define the empirical historical probability by

$$
\widehat\pi_{h,n}=\frac{N_h}{n}.
$$

### Theorem 29.1 — Almost-Sure Historical Frequency Convergence

For every historical index,

$$
\widehat\pi_{h,n}\longrightarrow\pi_h
$$

almost surely as n approaches infinity.

**Equation (16).**

### Proof

The empirical probability can be written as

$$
\widehat\pi_{h,n}=\frac1n\sum_{i=1}^{n}Y_{ih}.
$$

The historical indicators are independent
and identically distributed Bernoulli
random variables.

Their finite expectation is

$$
\mathbb E[Y_{ih}]=\pi_h.
$$

The strong law of large numbers gives

$$
\frac1n\sum_{i=1}^{n}Y_{ih}\longrightarrow\mathbb E[Y_{1h}]
$$

almost surely.

Substitution yields

$$
\widehat\pi_{h,n}\longrightarrow\pi_h.
$$

**Q.E.D.**

### Corollary 29.1 — Simultaneous Historical Frequency Convergence

Since the historical space is finite,
the almost-sure convergence holds
simultaneously for all K coordinates.

Consequently,

$$
\widehat\pi_n\longrightarrow\pi
$$

almost surely in every norm on the finite
probability space.

### Corollary 29.2 — Empirical Prior Total Variation

$$
D_{\mathrm{TV}}(\widehat\pi_n,\pi)\longrightarrow0
$$

almost surely.

This follows from continuity of the
finite-dimensional total variation metric.

---

## 30. Statistical Properties of the Empirical Historical Prior

### Theorem 30.1 — Unbiasedness

$$
\mathbb E[\widehat\pi_{h,n}]=\pi_h.
$$

### Proof

Using the expected historical count,

$$
\mathbb E[\widehat\pi_{h,n}]=\frac1n\mathbb E[N_h]=\frac{n\pi_h}{n}=\pi_h.
$$

**Q.E.D.**

### Theorem 30.2 — Empirical Prior Covariance

$$
\mathrm{Cov}(\widehat\pi_n)=\frac1n[\mathrm{diag}(\pi)-\pi\pi^\top].
$$

### Proof

The empirical prior is the average of
the independent categorical indicator
vectors:

$$
\widehat\pi_n=\frac1n\sum_{i=1}^{n}Y_i.
$$

Independence gives

$$
\mathrm{Cov}(\widehat\pi_n)=\frac1{n^2}\sum_{i=1}^{n}\mathrm{Cov}(Y_i).
$$

Every categorical covariance matrix
is identical.

Thus,

$$
\mathrm{Cov}(\widehat\pi_n)=\frac1n[\mathrm{diag}(\pi)-\pi\pi^\top].
$$

**Q.E.D.**

### Corollary 30.1 — Coordinate Standard Error

$$
\mathrm{SE}(\widehat\pi_{h,n})=\sqrt{\frac{\pi_h(1-\pi_h)}{n}}.
$$

### Corollary 30.2 — Expected Squared Prior Estimation Error

$$
\mathbb E[\|\widehat\pi_n-\pi\|_2^2]=\frac{1-\|\pi\|_2^2}{n}.
$$

### Proof

The estimator is unbiased.

Its expected squared Euclidean error
therefore equals the trace of its
covariance matrix.

Taking the trace of Theorem 30.2 yields

$$
\mathbb E[\|\widehat\pi_n-\pi\|_2^2]=\frac1n\left(\sum_h\pi_h-\sum_h\pi_h^2\right).
$$

Since the prior is normalised,

$$
\mathbb E[\|\widehat\pi_n-\pi\|_2^2]=\frac{1-\|\pi\|_2^2}{n}.
$$

**Q.E.D.**

---

## 31. Sample Mean Estimation

For complete independent synthetic observations,
define

$$
\bar X_n=\frac1n\sum_{i=1}^{n}X_i.
$$

### Theorem 31.1 — Unbiased Population Mean Estimator

$$
\mathbb E[\bar X_n]=\mu.
$$

### Proof

By linearity,

$$
\mathbb E[\bar X_n]=\frac1n\sum_{i=1}^{n}\mathbb E[X_i].
$$

Every entity has population mean mu.

Therefore,

$$
\mathbb E[\bar X_n]=\frac1n(n\mu)=\mu.
$$

**Q.E.D.**

### Theorem 31.2 — Sample Mean Covariance

$$
\mathrm{Cov}(\bar X_n)=\frac Vn.
$$

### Proof

The observations are independent.

Consequently,

$$
\mathrm{Cov}(\bar X_n)=\frac1{n^2}\sum_{i=1}^{n}\mathrm{Cov}(X_i).
$$

Each observation has covariance V.

Therefore,

$$
\mathrm{Cov}(\bar X_n)=\frac{nV}{n^2}=\frac Vn.
$$

**Q.E.D.**

### Corollary 31.1 — Feature Mean Standard Error

$$
\mathrm{SE}(\bar X_{n,j})=\sqrt{\frac{V_{jj}}n}.
$$

### Theorem 31.3 — Almost-Sure Population Mean Consistency

$$
\bar X_n\longrightarrow\mu
$$

almost surely.

### Proof

Every coordinate has finite expectation
because the observation distribution is
a finite Gaussian mixture.

Apply the strong law of large numbers
to every coordinate.

Since D is finite, the resulting
coordinatewise convergence holds
simultaneously almost surely.

This establishes vector convergence.

**Q.E.D.**

### Corollary 31.2 — Mean-Squared Estimation Error

$$
\mathbb E[\|\bar X_n-\mu\|_2^2]=\frac{\mathrm{tr}(V)}n.
$$

---

## 32. Sample Covariance Estimation

For n at least two, define the complete-data
sample covariance matrix by

$$
S_n=\frac1{n-1}\sum_{i=1}^{n}(X_i-\bar X_n)(X_i-\bar X_n)^\top.
$$

### Theorem 32.1 — Unbiased Sample Covariance

$$
\mathbb E[S_n]=V.
$$

### Proof

Use the centred-sum identity

$$
\sum_{i=1}^{n}(X_i-\bar X_n)(X_i-\bar X_n)^\top=\sum_{i=1}^{n}(X_i-\mu)(X_i-\mu)^\top-n(\bar X_n-\mu)(\bar X_n-\mu)^\top.
$$

This identity follows by expanding each
centred outer product and using

$$
\sum_{i=1}^{n}(X_i-\bar X_n)=0.
$$

Taking expectations, the first term becomes

$$
nV.
$$

The second term becomes

$$
n\mathrm{Cov}(\bar X_n)=n\frac Vn=V.
$$

Therefore,

$$
\mathbb E[(n-1)S_n]=nV-V=(n-1)V.
$$

Dividing by n minus one gives

$$
\mathbb E[S_n]=V.
$$

**Q.E.D.**

### Theorem 32.2 — Almost-Sure Sample Covariance Consistency

$$
S_n\longrightarrow V
$$

almost surely as n approaches infinity.

### Proof

Rewrite the sample covariance as

$$
S_n=\frac n{n-1}\left[\frac1n\sum_{i=1}^{n}X_iX_i^\top-\bar X_n\bar X_n^\top\right].
$$

Every entry of the observation second-moment
matrix has finite expectation.

The strong law therefore gives

$$
\frac1n\sum_{i=1}^{n}X_iX_i^\top\longrightarrow\mathbb E[XX^\top]
$$

almost surely.

The sample mean converges almost surely:

$$
\bar X_n\longrightarrow\mu.
$$

Consequently,

$$
\bar X_n\bar X_n^\top\longrightarrow\mu\mu^\top.
$$

Also,

$$
\frac n{n-1}\longrightarrow1.
$$

Combining these limits,

$$
S_n\longrightarrow\mathbb E[XX^\top]-\mu\mu^\top.
$$

The right-hand side is V.

**Q.E.D.**

### Remark 32.1 — Sample Covariance Under Missingness

The complete-data sample covariance formula
must not be applied directly to arrays
containing NaN values.

Available-pair covariance estimators require
explicit missing-data handling.

They may also fail to produce a positive
semidefinite matrix in finite samples because
different entries can be estimated from
different subsets of observations.

---

## 33. Population Mean Estimation Under MCAR

Consider feature j with retention probability

$$
q=1-r>0.
$$

Define its available observation count by

$$
A_{n,j}=\sum_{i=1}^{n}R_{ij}.
$$

When that count is positive, define the
available-case sample mean by

$$
\widehat\mu_{n,j}=\frac{\sum_{i=1}^{n}R_{ij}X_{ij}}{\sum_{i=1}^{n}R_{ij}}.
$$

In this mathematical expression, X denotes
the underlying complete observation.

In software, missing entries must be excluded
rather than evaluated as zero multiplied
by NaN.

### Theorem 33.1 — Conditional Unbiasedness

Conditional on any fixed nonempty availability
pattern,

$$
\mathbb E[\widehat\mu_{n,j}\mid R_{\cdot j}]=\mu_j.
$$

### Proof

The mask is independent of the complete
observations.

Conditional on the availability pattern,
the selected observations therefore retain
their common population mean.

The average of those selected observations
has expected value mu-j.

**Q.E.D.**

### Corollary 33.1 — Conditional Variance

If the available observation count equals k,
with k positive, then

$$
\mathrm{Var}(\widehat\mu_{n,j}\mid A_{n,j}=k)=\frac{V_{jj}}k.
$$

### Theorem 33.2 — Almost-Sure Available-Case Consistency

For a positive retention probability,

$$
\widehat\mu_{n,j}\longrightarrow\mu_j
$$

almost surely.

### Proof

By independence of the mask and complete
observation,

$$
\mathbb E[R_{ij}X_{ij}]=\mathbb E[R_{ij}]\mathbb E[X_{ij}]=q\mu_j.
$$

The strong law gives

$$
\frac1n\sum_{i=1}^{n}R_{ij}X_{ij}\longrightarrow q\mu_j
$$

almost surely.

Similarly,

$$
\frac1n\sum_{i=1}^{n}R_{ij}\longrightarrow q
$$

almost surely.

Since q is strictly positive, the denominator
is eventually positive almost surely.

Taking the ratio of the two limits gives

$$
\widehat\mu_{n,j}\longrightarrow\frac{q\mu_j}{q}=\mu_j.
$$

**Q.E.D.**

### Boundary Case

If r equals one, every observation of
the feature is missing.

The available-case mean is undefined.

The population mean cannot be estimated
from those unavailable observations alone.

---

## 34. Central Limit Behaviour

### Theorem 34.1 — Historical Frequency Central Limit Theorem

For independent categorical historical sampling,

$$
\sqrt n(\widehat\pi_n-\pi)\xrightarrow{d}\mathcal N_K(0,\mathrm{diag}(\pi)-\pi\pi^\top).
$$

### Proof

The empirical historical distribution is
the mean of independent identically
distributed categorical indicator vectors.

Each vector has finite second moments,
mean pi and covariance

$$
\mathrm{diag}(\pi)-\pi\pi^\top.
$$

The multivariate central limit theorem
therefore applies.

The limiting Gaussian may be degenerate
because the probability coordinates sum
to one.

**Q.E.D.**

### Theorem 34.2 — Population Sample Mean Central Limit Theorem

$$
\sqrt n(\bar X_n-\mu)\xrightarrow{d}\mathcal N_D(0,V).
$$

### Proof

The observations are independent and
identically distributed with finite covariance V.

The multivariate central limit theorem
establishes the stated convergence.

**Q.E.D.**

### Corollary 34.1 — Large-Sample Scalar Mean Approximation

For each feature,

$$
\bar X_{n,j}\approx\mathcal N\left(\mu_j,\frac{V_{jj}}n\right)
$$

for sufficiently large n in the asymptotic
central limit sense.

### Remark 34.1 — Exact Versus Asymptotic Gaussianity

The individual observations generally
follow a non-Gaussian mixture distribution.

Their sample mean becomes approximately
Gaussian asymptotically.

This does not imply that the finite-sample
distribution of the sample mean is
exactly Gaussian.

### Theorem 34.3 — Available-Case Mean Central Limit Theorem

Under MCAR with positive retention probability q,

$$
\sqrt n(\widehat\mu_{n,j}-\mu_j)\xrightarrow{d}\mathcal N\left(0,\frac{V_{jj}}q\right).
$$

### Proof

Rewrite the centred available-case mean as

$$
\sqrt n(\widehat\mu_{n,j}-\mu_j)=\frac{n^{-1/2}\sum_{i=1}^{n}R_{ij}(X_{ij}-\mu_j)}{n^{-1}\sum_{i=1}^{n}R_{ij}}.
$$

The numerator contains independent terms
with mean zero.

Their variance is

$$
\mathbb E[R_{ij}^2(X_{ij}-\mu_j)^2]=qV_{jj},
$$

using independence and the identity

$$
R_{ij}^2=R_{ij}.
$$

The scalar central limit theorem gives
a limiting normal numerator with variance
q times V-jj.

The denominator converges almost surely
to q.

By Slutsky's theorem, the resulting ratio
has limiting variance

$$
\frac{qV_{jj}}{q^2}=\frac{V_{jj}}q.
$$

This establishes the result.

**Q.E.D.**

### Mathematical Interpretation

Independent missingness reduces the effective
amount of information available for estimating
a feature mean.

The asymptotic variance is inflated by the
inverse retention probability.

---

## 35. Finite-Sample Concentration of Historical Frequencies

Let epsilon be strictly positive.

### Theorem 35.1 — Chebyshev Historical Frequency Bound

$$
P(|\widehat\pi_{h,n}-\pi_h|\geq\varepsilon)\leq\frac{\pi_h(1-\pi_h)}{n\varepsilon^2}.
$$

### Proof

By Chebyshev's inequality,

$$
P(|W-\mathbb E[W]|\geq\varepsilon)\leq\frac{\mathrm{Var}(W)}{\varepsilon^2}.
$$

Apply this inequality to the empirical
historical frequency.

Its mean is pi-h and its variance is

$$
\frac{\pi_h(1-\pi_h)}n.
$$

Substitution proves the stated result.

**Q.E.D.**

### Theorem 35.2 — Hoeffding Historical Frequency Bound

For independent categorical draws,

$$
P(|\widehat\pi_{h,n}-\pi_h|\geq\varepsilon)\leq2e^{-2n\varepsilon^2}.
$$

**Equation (17).**

### Proof

Each historical indicator Y-ih takes
values in the interval from zero to one.

Hoeffding's lemma states that for a
random variable W in that interval,

$$
\mathbb E[e^{t(W-\mathbb E[W])}]\leq e^{t^2/8}.
$$

By independence,

$$
\mathbb E\left[e^{t\sum_{i=1}^{n}(Y_{ih}-\pi_h)}\right]\leq e^{nt^2/8}.
$$

For positive t, Markov's inequality gives

$$
P\left(\sum_{i=1}^{n}(Y_{ih}-\pi_h)\geq n\varepsilon\right)\leq e^{-tn\varepsilon+nt^2/8}.
$$

The exponent is minimised at

$$
t=4\varepsilon.
$$

Substitution yields

$$
P(\widehat\pi_{h,n}-\pi_h\geq\varepsilon)\leq e^{-2n\varepsilon^2}.
$$

Apply the same argument to the negative
centred indicators to obtain

$$
P(\widehat\pi_{h,n}-\pi_h\leq-\varepsilon)\leq e^{-2n\varepsilon^2}.
$$

Adding the two tail bounds proves

$$
P(|\widehat\pi_{h,n}-\pi_h|\geq\varepsilon)\leq2e^{-2n\varepsilon^2}.
$$

**Q.E.D.**

### Corollary 35.1 — Simultaneous Historical Frequency Accuracy

By the union bound,

$$
P\left(\max_h|\widehat\pi_{h,n}-\pi_h|\geq\varepsilon\right)\leq2K e^{-2n\varepsilon^2}.
$$

### Corollary 35.2 — Sufficient Simulation Count

To make the preceding failure probability
at most delta, it is sufficient that

$$
n\geq\frac{\log(2K/\delta)}{2\varepsilon^2},
$$

where

$$
0<\delta<1.
$$

### Corollary 35.3 — Missingness Concentration

Since the missingness count contains nD
independent Bernoulli trials,

$$
P(|\widehat r_n-r|\geq\varepsilon)\leq2e^{-2nD\varepsilon^2}.
$$

### Remark 35.1 — Conservative Guarantees

These concentration inequalities provide
upper bounds on ideal finite-sample
deviation probabilities.

They do not specify the exact probability
of deviation for a particular model.

---

## 36. Monte Carlo Estimation

Let g be a measurable function of a generated
historical label, observation and mask.

Define the population quantity

$$
\theta=\mathbb E[g(J,X,R)].
$$

The Monte Carlo estimator is

$$
\widehat\theta_n=\frac1n\sum_{i=1}^{n}g(J_i,X_i,R_i).
$$

### Theorem 36.1 — Monte Carlo Unbiasedness

If g has finite expectation, then

$$
\mathbb E[\widehat\theta_n]=\theta.
$$

### Proof

By linearity of expectation,

$$
\mathbb E[\widehat\theta_n]=\frac1n\sum_{i=1}^{n}\mathbb E[g(J_i,X_i,R_i)].
$$

All independent entities share the same
generating distribution.

Consequently,

$$
\mathbb E[\widehat\theta_n]=\frac1n(n\theta)=\theta.
$$

**Q.E.D.**

### Theorem 36.2 — Monte Carlo Consistency

If

$$
\mathbb E[|g(J,X,R)|]<\infty,
$$

then

$$
\widehat\theta_n\longrightarrow\theta
$$

almost surely.

### Proof

The evaluated quantities are independent
and identically distributed with finite
absolute expectation.

The strong law of large numbers establishes
the result.

**Q.E.D.**

### Theorem 36.3 — Monte Carlo Variance

If g has finite variance, then

$$
\mathrm{Var}(\widehat\theta_n)=\frac{\mathrm{Var}(g(J,X,R))}{n}.
$$

### Corollary 36.1 — Monte Carlo Standard Error

$$
\mathrm{SE}(\widehat\theta_n)=\frac{\sqrt{\mathrm{Var}(g(J,X,R))}}{\sqrt n}.
$$

### Mathematical Interpretation

The ordinary Monte Carlo standard error
decreases proportionally to the inverse
square root of the sample count.

Reducing the standard error by a factor
of ten ordinarily requires one hundred
times as many independent simulated entities.

---

## 37. Synthetic Historical Recovery Accuracy

Let the correct Bayesian posterior for each
generated observation be

$$
p_h(X_i,R_i)=P(J_i=h\mid X_{i,O_i},R_i).
$$

Define a maximum-posterior classifier by

$$
\widehat J_i\in\mathrm{argmax}_hp_h(X_i,R_i).
$$

Assume a fixed measurable tie-breaking rule.

### Definition 37.1 — Recovery Indicator

$$
A_i=\mathbf{1}_{\{\widehat J_i=J_i\}}.
$$

### Definition 37.2 — Empirical Historical Recovery Accuracy

$$
\widehat a_n=\frac1n\sum_{i=1}^{n}A_i.
$$

### Theorem 37.1 — Population Bayes-Optimal Recovery Accuracy

$$
a^\ast=\mathbb E\left[\max_hp_h(X,R)\right].
$$

### Proof

Conditional on the available observation,
the selected MAP history has the largest
posterior probability.

Its conditional probability of correctness is

$$
P(\widehat J=J\mid X_O,R)=p_{\widehat J}(X,R).
$$

By definition,

$$
p_{\widehat J}(X,R)=\max_hp_h(X,R).
$$

Taking expectations establishes

$$
a^\ast=\mathbb E[\max_hp_h(X,R)].
$$

**Q.E.D.**

### Corollary 37.1 — Population Recovery Error

$$
R^\ast=1-\mathbb E[\max_hp_h(X,R)].
$$

### Theorem 37.2 — Recovery Accuracy Consistency

Under the fixed correctly specified generative
model and independent entity generation,

$$
\widehat a_n\longrightarrow a^\ast
$$

almost surely.

### Proof

The recovery indicators are independent
and identically distributed Bernoulli
random variables.

Their expectation is the population
classification accuracy.

The strong law gives the stated convergence.

**Q.E.D.**

### Corollary 37.2 — Accuracy Sampling Variance

$$
\mathrm{Var}(\widehat a_n)=\frac{a^\ast(1-a^\ast)}n.
$$

### Remark 37.1 — General Classifiers

The empirical accuracy convergence result
also holds for a fixed measurable classifier
that is not Bayes optimal.

In that case, the limiting accuracy is
the population performance of that classifier,
not necessarily a-star.

---

## 38. Synthetic Calibration and Scoring

Under the correct mathematical generative model,

$$
p_h(X,R)=P(J=h\mid X_O,R).
$$

### Theorem 38.1 — Population Calibration

$$
\mathbb E[\mathbf{1}_{\{J=h\}}\mid p(X,R)]=p_h(X,R).
$$

### Proof

By conditional probability,

$$
\mathbb E[\mathbf{1}_{\{J=h\}}\mid X_O,R]=p_h(X,R).
$$

The posterior is a measurable function of
the available evidence.

Apply the law of iterated expectation:

$$
\mathbb E[\mathbf{1}_{\{J=h\}}\mid p(X,R)]=\mathbb E[p_h(X,R)\mid p(X,R)].
$$

The right-hand side equals the corresponding
posterior coordinate.

Therefore,

$$
\mathbb E[\mathbf{1}_{\{J=h\}}\mid p(X,R)]=p_h(X,R).
$$

**Q.E.D.**

### Corollary 38.1 — Population Prior Recovery

$$
\mathbb E[p_h(X,R)]=\pi_h.
$$

### Corollary 38.2 — Synthetic Logarithmic Risk

For the exact posterior,

$$
\mathbb E[-\log p_J(X,R)]=\mathsf H(J\mid X_O,R).
$$

### Corollary 38.3 — Synthetic Multiclass Brier Risk

$$
\mathbb E[\|p(X,R)-Y\|_2^2]=1-\mathbb E[\|p(X,R)\|_2^2].
$$

### Corollary 38.4 — Improvement Over Prior-Only Brier Forecast

$$
\mathbb E[\|\pi-Y\|_2^2]-\mathbb E[\|p(X,R)-Y\|_2^2]=\mathbb E[\|p(X,R)-\pi\|_2^2]\geq0.
$$

These results follow from the proper scoring
and conditional probability identities
established in

[Information Theory](12-information.md).

### Remark 38.1 — Population Optimality Versus Finite-Sample Performance

The exact posterior minimises expected
logarithmic and Brier loss under the
correct model.

A particular finite simulation sample
need not exhibit lower empirical loss
than every alternative forecast.

Finite-sample fluctuations remain possible.

### Remark 38.2 — Synthetic Validation Scope

Simulation using the same model for
generation and inference can establish
model-relative recovery and implementation
coherence.

It does not independently establish
external historical validity.

---

## 39. Independent Entities Versus Shared Historical Evidence

Two different generative constructions
must be distinguished.

### Construction A — Independent Historical Entities

For each entity i, independently draw

$$
J_i\sim\mathrm{Categorical}(\pi).
$$

Then generate

$$
X_i\mid J_i=h\sim\mathcal N_D(m_h,\Sigma).
$$

The posterior for entity i is

$$
P(J_i=h\mid X_i=x_i).
$$

### Construction B — Repeated Measurements of One History

Draw one shared historical index:

$$
J\sim\mathrm{Categorical}(\pi).
$$

Conditional on that same index, generate

$$
X_1,\ldots,X_n\mid J=h
$$

independently according to the corresponding
Gaussian law.

The desired posterior is

$$
P(J=h\mid X_1=x_1,\ldots,X_n=x_n).
$$

### Theorem 39.1 — Independent Entity Posterior Factorisation

Under Construction A,

$$
P(J_1=h_1,\ldots,J_n=h_n\mid X_1=x_1,\ldots,X_n=x_n)=\prod_{i=1}^{n}P(J_i=h_i\mid X_i=x_i).
$$

### Proof

The joint historical-observation density
factorises by independence:

$$
f(h_1,\ldots,h_n,x_1,\ldots,x_n)=\prod_{i=1}^{n}\pi_{h_i}L_{h_i}(x_i).
$$

The marginal observation density is

$$
f(x_1,\ldots,x_n)=\prod_{i=1}^{n}\sum_g\pi_gL_g(x_i).
$$

Taking their ratio yields

$$
\prod_{i=1}^{n}\frac{\pi_{h_i}L_{h_i}(x_i)}{\sum_g\pi_gL_g(x_i)}.
$$

Every factor is the corresponding
row-specific Bayesian posterior.

**Q.E.D.**

### Mathematical Interpretation

Additional independent entities improve
estimation of population characteristics.

They do not automatically increase the
amount of evidence concerning the latent
history of an earlier independent entity.

The shared-history model is a different
probabilistic construction.

---

## 40. Repeated-Observation Bayesian Posterior

**Status: Derived theoretical extension.**

Assume n conditionally independent observations
of one shared historical hypothesis.

For a fixed observation mask, let the
conditional density be L-h.

### Theorem 40.1 — Joint Historical Posterior

$$
p_h^{(n)}=\frac{\pi_h\prod_{i=1}^{n}L_h(x_i)}{\sum_g\pi_g\prod_{i=1}^{n}L_g(x_i)}.
$$

**Equation (18).**

### Proof

Conditional independence gives

$$
f(x_1,\ldots,x_n\mid J=h)=\prod_{i=1}^{n}L_h(x_i).
$$

Multiplying by the historical prior gives
the joint historical-observation density:

$$
f(h,x_1,\ldots,x_n)=\pi_h\prod_{i=1}^{n}L_h(x_i).
$$

Marginalising over the historical label gives

$$
f(x_1,\ldots,x_n)=\sum_g\pi_g\prod_{i=1}^{n}L_g(x_i).
$$

Applying Bayes' theorem establishes the
stated posterior.

**Q.E.D.**

### Corollary 40.1 — Repeated Evidence Log Scores

Define

$$
u_h^{(n)}=\log\pi_h+\sum_{i=1}^{n}\log L_h(x_i)
$$

for positively supported histories.

Then

$$
p_h^{(n)}=\frac{e^{u_h^{(n)}}}{\sum_{g\in S_\pi}e^{u_g^{(n)}}}.
$$

Zero-prior histories retain zero posterior
probability.

### Remark 40.1 — Prior Must Be Applied Once

The historical prior appears once in the
joint repeated-observation posterior.

It is not multiplied into the likelihood
independently for every measurement of
the same latent history.

Multiplying independently calculated
single-observation posteriors without
correcting for repeated prior factors
generally produces an incorrect result.

---

## 41. Correction of Prior Duplication

Suppose single-observation posteriors are

$$
p_h^{(i)}=\frac{\pi_hL_h(x_i)}{Z_i}.
$$

Assume a common positive support and exact
probability arithmetic.

### Theorem 41.1 — Correct Posterior Pooling Identity

For supported histories,

$$
p_h^{(1:n)}=\frac{\pi_h^{1-n}\prod_{i=1}^{n}p_h^{(i)}}{\sum_{g\in S_\pi}\pi_g^{1-n}\prod_{i=1}^{n}p_g^{(i)}}.
$$

**Equation (19).**

### Proof

Multiplying the individual posteriors gives

$$
\prod_{i=1}^{n}p_h^{(i)}=\frac{\pi_h^n\prod_{i=1}^{n}L_h(x_i)}{\prod_{i=1}^{n}Z_i}.
$$

Multiply by

$$
\pi_h^{1-n}.
$$

The result is

$$
\pi_h^{1-n}\prod_{i=1}^{n}p_h^{(i)}=\frac{\pi_h\prod_{i=1}^{n}L_h(x_i)}{\prod_{i=1}^{n}Z_i}.
$$

The denominator on the right is common
to every history.

Normalising over histories removes that
common factor.

The resulting distribution is exactly
the repeated-observation posterior from
Theorem 40.1.

**Q.E.D.**

### Remark 41.1 — Numerical Reliability

This identity is mathematical.

Multiplying small represented posterior
probabilities may cause underflow.

If a positive exact posterior coordinate
has already rounded to zero, the lost
likelihood information cannot necessarily
be recovered from the displayed probability.

A reliable repeated-evidence implementation
should preferably accumulate appropriate
log-likelihood contrasts rather than
multiply rounded posterior arrays.

RBIA v0.1.3 does not expose this pooling
procedure as a dedicated public operation.

---

## 42. Sample Mean Sufficiency for Repeated Gaussian Observations

Assume conditionally independent repeated
measurements of one shared history.

Every observation uses the same fixed
nonempty feature mask and covariance.

Write the projected historical mean as
m-h and the shared covariance as Sigma.

Define

$$
\bar x_n=\frac1n\sum_{i=1}^{n}x_i.
$$

### Theorem 42.1 — Gaussian Quadratic Decomposition

For every candidate history,

$$
\sum_{i=1}^{n}(x_i-m_h)^\top\Sigma^{-1}(x_i-m_h)=\sum_{i=1}^{n}(x_i-\bar x_n)^\top\Sigma^{-1}(x_i-\bar x_n)+n(\bar x_n-m_h)^\top\Sigma^{-1}(\bar x_n-m_h).
$$

**Equation (20).**

### Proof

Write

$$
x_i-m_h=(x_i-\bar x_n)+(\bar x_n-m_h).
$$

Substitute this decomposition into the
quadratic form.

For each observation, the expansion
contains the within-sample quadratic
term, the historical mean quadratic
term and a cross term.

Summing the cross terms gives

$$
2\left[\sum_{i=1}^{n}(x_i-\bar x_n)\right]^\top\Sigma^{-1}(\bar x_n-m_h).
$$

By the definition of the sample mean,

$$
\sum_{i=1}^{n}(x_i-\bar x_n)=0.
$$

Therefore, the complete cross contribution
vanishes.

The remaining terms give exactly the
stated decomposition.

**Q.E.D.**

### Theorem 42.2 — Posterior Sufficiency of the Sample Mean

The repeated Gaussian posterior depends
on the observation sequence only through
its sample mean and known observation count.

Specifically,

$$
p_h^{(n)}=\frac{\pi_h\exp[-n(\bar x_n-m_h)^\top\Sigma^{-1}(\bar x_n-m_h)/2]}{\sum_g\pi_g\exp[-n(\bar x_n-m_g)^\top\Sigma^{-1}(\bar x_n-m_g)/2]}.
$$

**Equation (21).**

### Proof

The joint Gaussian likelihood contains
the sum of historical squared residual
distances.

By Theorem 42.1, this sum separates into
a within-sample term independent of the
candidate history and a sample-mean term
that depends on the candidate history.

The common within-sample factor cancels
from posterior normalisation.

The remaining candidate-dependent factors
give the stated posterior.

**Q.E.D.**

### Corollary 42.1 — Effective Measurement Covariance

Conditional on one shared history,

$$
\bar X_n\mid J=h\sim\mathcal N_D\left(m_h,\frac{\Sigma}{n}\right).
$$

For diagonal measurement covariance, the
effective standard deviations are

$$
\sigma_{j,\mathrm{eff}}=\frac{\sigma_j}{\sqrt n}.
$$

### Remark 42.1 — Conditions of Sufficiency

This exact reduction requires:

- One shared latent historical hypothesis.
- A fixed common observation mask.
- Identical historical mean vectors across measurements.
- Shared known measurement covariance.
- Conditional independence of measurement noise.

It does not generally apply to independent
entities with different latent histories.

---

## 43. Posterior Odds Under Repeated Observations

Consider two positively supported candidate
histories H-a and H-b.

### Theorem 43.1 — Additive Logarithmic Evidence

$$
\log\frac{p_b^{(n)}}{p_a^{(n)}}=\log\frac{\pi_b}{\pi_a}+\sum_{i=1}^{n}\log\frac{L_b(X_i)}{L_a(X_i)}.
$$

**Equation (22).**

### Proof

From the repeated-observation posterior,

$$
\frac{p_b^{(n)}}{p_a^{(n)}}=\frac{\pi_b\prod_{i=1}^{n}L_b(X_i)}{\pi_a\prod_{i=1}^{n}L_a(X_i)}.
$$

The common posterior normalisation cancels.

Separating the factors gives

$$
\frac{p_b^{(n)}}{p_a^{(n)}}=\frac{\pi_b}{\pi_a}\prod_{i=1}^{n}\frac{L_b(X_i)}{L_a(X_i)}.
$$

Taking logarithms gives the stated
additive representation.

**Q.E.D.**

### Mathematical Interpretation

The prior contributes one fixed log-odds
term.

Every independent repeated observation
contributes an additional log-likelihood
ratio.

Under correct specification, the mean
direction of this accumulating evidence
favours the true distinguishable history.

---

## 44. Expected Logarithmic Evidence Under the True History

Assume H-a is the true historical hypothesis.

Define the per-observation competing
log-likelihood ratio by

$$
W_i=\log\frac{L_b(X_i)}{L_a(X_i)}.
$$

### Theorem 44.1 — Expected Competing Log-Likelihood Ratio

$$
\mathbb E_a[W_i]=-D_{\mathrm{KL}}(L_a\Vert L_b).
$$

### Proof

By definition of expectation under history a,

$$
\mathbb E_a[W_i]=\int L_a(x)\log\frac{L_b(x)}{L_a(x)}\,dx.
$$

Using

$$
\log\frac{L_b(x)}{L_a(x)}=-\log\frac{L_a(x)}{L_b(x)},
$$

we obtain

$$
\mathbb E_a[W_i]=-\int L_a(x)\log\frac{L_a(x)}{L_b(x)}\,dx.
$$

The integral is the relative entropy from
L-a to L-b.

Consequently,

$$
\mathbb E_a[W_i]=-D_{\mathrm{KL}}(L_a\Vert L_b).
$$

**Q.E.D.**

### Corollary 44.1 — Gaussian Expected Evidence

For shared Gaussian covariance,

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\frac12d_{ab}^2.
$$

Therefore,

$$
\mathbb E_a[W_i]=-\frac12d_{ab}^2.
$$

This connects statistical convergence
directly to the Mahalanobis separation
derived in

[Practical Distinguishability](10-distinguishability.md).

---

## 45. Strong Law for Repeated Historical Log-Odds

### Theorem 45.1 — Almost-Sure Log-Odds Convergence Rate

Suppose observations are conditionally
independent and identically distributed
under the true history H-a.

Assume both compared histories have
strictly positive prior probabilities
and that

$$
\mathbb E_a\left[\left|\log\frac{L_b(X)}{L_a(X)}\right|\right]<\infty.
$$

Then

$$
\frac1n\log\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow-D_{\mathrm{KL}}(L_a\Vert L_b)
$$

almost surely under the true history.

**Equation (23).**

### Proof

Divide the additive log-odds identity
by n:

$$
\frac1n\log\frac{p_b^{(n)}}{p_a^{(n)}}=\frac1n\log\frac{\pi_b}{\pi_a}+\frac1n\sum_{i=1}^{n}W_i.
$$

The prior log-odds are fixed and finite.

Consequently,

$$
\frac1n\log\frac{\pi_b}{\pi_a}\longrightarrow0.
$$

The variables W-i are independent and
identically distributed with finite
absolute expectation.

By the strong law of large numbers,

$$
\frac1n\sum_{i=1}^{n}W_i\longrightarrow\mathbb E_a[W_1]
$$

almost surely.

The expected evidence identity gives

$$
\mathbb E_a[W_1]=-D_{\mathrm{KL}}(L_a\Vert L_b).
$$

Substituting establishes the result.

**Q.E.D.**

### Corollary 45.1 — Gaussian Log-Odds Exponent

Under the shared nondegenerate Gaussian
observation model,

$$
\frac1n\log\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow-\frac12d_{ab}^2
$$

almost surely.

The required absolute integrability holds
because the Gaussian log-likelihood ratio
is an affine function of a Gaussian
observation and therefore has finite
absolute expectation.

---

## 46. Posterior Consistency for Distinguishable Histories

### Theorem 46.1 — Almost-Sure Posterior Consistency

Assume:

1. The true history H-a belongs to the candidate space.
2. Its prior probability is strictly positive.
3. The conditional observation laws are correctly specified.
4. Repeated observations concern one shared history.
5. The observations are conditionally independent and identically distributed.
6. The historical parameters and observation mask remain fixed.
7. Every positively supported competing history is distinguishable from H-a.
8. The log-likelihood ratios satisfy the required integrability conditions.

Then

$$
p_a^{(n)}\longrightarrow1
$$

almost surely.

**Equation (24).**

### Proof

For any positively supported competitor b,
distinguishability gives

$$
D_{\mathrm{KL}}(L_a\Vert L_b)>0.
$$

By Theorem 45.1,

$$
\frac1n\log\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow-D_{\mathrm{KL}}(L_a\Vert L_b)<0.
$$

Therefore,

$$
\log\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow-\infty.
$$

Exponentiation gives

$$
\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow0.
$$

The candidate space is finite.

Hence these convergence statements hold
simultaneously for every positively
supported competitor, almost surely.

Posterior normalisation implies

$$
p_a^{(n)}+\sum_{b\neq a}p_b^{(n)}=1.
$$

Divide by the strictly positive probability
of the true supported history:

$$
1+\sum_{b\neq a}\frac{p_b^{(n)}}{p_a^{(n)}}=\frac1{p_a^{(n)}}.
$$

Rearranging,

$$
p_a^{(n)}=\frac1{1+\sum_{b\neq a}p_b^{(n)}/p_a^{(n)}}.
$$

Every competing ratio converges to zero.

Zero-prior competitors contribute exactly zero.

Consequently,

$$
p_a^{(n)}\longrightarrow1.
$$

**Q.E.D.**

### Corollary 46.1 — Competing Posterior Probabilities

For every competing history,

$$
p_b^{(n)}\longrightarrow0
$$

almost surely.

### Corollary 46.2 — Eventual MAP Correctness

Under the stated assumptions, with
probability one there exists a finite,
sample-path-dependent observation count
after which H-a is the unique MAP history.

### Proof

Almost-sure convergence to one implies
that the true posterior eventually
exceeds one-half.

Whenever

$$
p_a^{(n)}>\frac12,
$$

no other posterior coordinate can equal
or exceed it because all coordinates
sum to one.

Thus the true history is eventually
uniquely MAP.

**Q.E.D.**

### Remark 46.1 — No Deterministic Finite Recovery Guarantee

The consistency theorem is asymptotic.

It does not establish that a particular
fixed number of measurements always
produces the correct historical decision.

---

## 47. Exact Gaussian Distribution of Repeated Log-Odds

Consider two supported histories with
Mahalanobis separation

$$
d=d_{ab}>0.
$$

Define the prior log-odds against the
true history H-a by

$$
c=\log\frac{\pi_b}{\pi_a}.
$$

### Theorem 47.1 — Finite-Sample Competing Log-Odds Distribution

Under the true history H-a,

$$
\log\frac{p_b^{(n)}}{p_a^{(n)}}\sim\mathcal N\left(c-\frac{nd^2}{2},nd^2\right).
$$

**Equation (25).**

### Proof

For a single Gaussian observation with
shared covariance, the competing
log-likelihood ratio satisfies

$$
W_i\mid H_a\sim\mathcal N(-d^2/2,d^2).
$$

This follows from the Gaussian discriminant
distribution established in proof 10.

The repeated observations are conditionally
independent.

Their log-likelihood ratios are therefore
independent Gaussian random variables.

The sum has mean

$$
-\frac{nd^2}{2}
$$

and variance

$$
nd^2.
$$

Adding the constant prior log-odds c
shifts the mean without changing
the variance.

Consequently,

$$
\log\frac{p_b^{(n)}}{p_a^{(n)}}\sim\mathcal N\left(c-\frac{nd^2}{2},nd^2\right).
$$

**Q.E.D.**

### Corollary 47.1 — Probability That One Competitor Matches or Exceeds the True Posterior

$$
P_a(p_b^{(n)}\geq p_a^{(n)})=\Phi\left(\frac{c-nd^2/2}{\sqrt n\,d}\right).
$$

### Proof

The posterior comparison is equivalent to

$$
\log\frac{p_b^{(n)}}{p_a^{(n)}}\geq0.
$$

Standardising the Gaussian random variable
from Theorem 47.1 and applying Gaussian
symmetry yields the stated expression.

**Q.E.D.**

### Corollary 47.2 — Equal-Prior Conditional Error

When the two prior probabilities are equal,

$$
c=0.
$$

Consequently,

$$
P_a(p_b^{(n)}\geq p_a^{(n)})=\Phi\left(-\frac{\sqrt n\,d}{2}\right).
$$

This agrees with the repeated-observation
binary classification formula in proof 10.

---

## 48. Asymptotic Posterior Concentration Rate

Assume the conditions of Theorem 46.1.

Suppose at least one positively supported
competitor exists.

Define the smallest competing relative
entropy by

$$
\kappa_{\min}=\min_{b\in S_\pi,\ b\neq a}D_{\mathrm{KL}}(L_a\Vert L_b).
$$

Under the distinguishability assumption,

$$
\kappa_{\min}>0.
$$

### Theorem 48.1 — Exact Posterior Error-Mass Exponent

$$
\lim_{n\to\infty}-\frac1n\log(1-p_a^{(n)})=\kappa_{\min}
$$

almost surely.

**Equation (26).**

### Proof

Define the competing posterior odds

$$
r_b^{(n)}=\frac{p_b^{(n)}}{p_a^{(n)}}.
$$

Let

$$
T_n=\sum_{b\in S_\pi,\ b\neq a}r_b^{(n)}.
$$

By the posterior normalisation identity,

$$
p_a^{(n)}=\frac1{1+T_n}.
$$

Therefore,

$$
1-p_a^{(n)}=\frac{T_n}{1+T_n}.
$$

For every supported competitor, Theorem
45.1 gives

$$
\frac1n\log r_b^{(n)}\longrightarrow-D_{\mathrm{KL}}(L_a\Vert L_b).
$$

Let B denote the number of supported
competitors.

The positive finite sum satisfies

$$
\max_b r_b^{(n)}\leq T_n\leq B\max_b r_b^{(n)}.
$$

Taking logarithms and dividing by n gives

$$
\max_b\frac1n\log r_b^{(n)}\leq\frac1n\log T_n\leq\frac{\log B}{n}+\max_b\frac1n\log r_b^{(n)}.
$$

Because the candidate set is finite,
the limiting maximum equals the maximum
of the limiting logarithmic rates.

Also,

$$
\frac{\log B}{n}\longrightarrow0.
$$

By the squeeze theorem,

$$
\frac1n\log T_n\longrightarrow-\kappa_{\min}.
$$

Posterior consistency gives

$$
T_n\longrightarrow0.
$$

Taking logarithms in the posterior error
identity,

$$
-\frac1n\log(1-p_a^{(n)})=-\frac1n\log T_n+\frac1n\log(1+T_n).
$$

The second term converges to zero.

The first term converges to kappa-min.

Consequently,

$$
-\frac1n\log(1-p_a^{(n)})\longrightarrow\kappa_{\min}.
$$

**Q.E.D.**

### Corollary 48.1 — Gaussian Posterior Concentration Exponent

Under shared Gaussian covariance,

$$
\kappa_{\min}=\frac12\min_{b\in S_\pi,\ b\neq a}d_{ab}^2.
$$

Thus the almost-sure posterior concentration
rate is controlled by the closest
positively supported competing history
in Mahalanobis geometry.

### Remark 48.1 — Posterior Concentration Versus Classification Error

The exponent derived here describes the
almost-sure decay of incorrect posterior
probability mass under a true history.

It is not the same as the asymptotic
population classification-error exponent.

For equal-prior binary Gaussian
classification, the latter is

$$
\frac18d^2.
$$

The almost-sure posterior error-mass
exponent is

$$
\frac12d^2.
$$

These are different mathematical quantities
because they concern different forms of
uncertainty and averaging.

---

## 49. Posterior Consistency Under Observational Equivalence

Let C-a denote the equivalence class containing
the true history H-a.

Define

$$
C_a=\{h:L_h=L_a\text{ almost everywhere}\}.
$$

Its total prior probability is

$$
\Pi_{C_a}=\sum_{h\in C_a}\pi_h.
$$

Because the true history has positive
prior probability,

$$
\Pi_{C_a}>0.
$$

### Theorem 49.1 — Persistent Within-Class Posterior Odds

For supported histories h and g in
the true equivalence class,

$$
\frac{p_h^{(n)}}{p_g^{(n)}}=\frac{\pi_h}{\pi_g}
$$

almost surely for every n.

### Proof

Equivalent histories possess identical
conditional observation likelihoods,
up to null sets.

Thus, almost surely,

$$
L_h(X_i)=L_g(X_i)
$$

for every repeated observation.

Their joint likelihood products are
therefore equal.

The repeated-observation posterior odds
reduce to

$$
\frac{p_h^{(n)}}{p_g^{(n)}}=\frac{\pi_h}{\pi_g}.
$$

**Q.E.D.**

### Theorem 49.2 — Equivalence-Class Posterior Consistency

Suppose every positively supported history
outside C-a has strictly positive relative
entropy from the true observation law.

Then

$$
P(J\in C_a\mid X_1,\ldots,X_n)\longrightarrow1
$$

almost surely.

### Proof

For every supported competitor b outside
the true equivalence class, Theorem 45.1
establishes

$$
\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow0.
$$

Because

$$
0<p_a^{(n)}\leq1,
$$

we have

$$
p_b^{(n)}\leq\frac{p_b^{(n)}}{p_a^{(n)}}.
$$

Hence every outside-class posterior
probability converges to zero.

The candidate set is finite, so

$$
\sum_{b\notin C_a}p_b^{(n)}\longrightarrow0.
$$

Posterior normalisation gives

$$
P(J\in C_a\mid X_1,\ldots,X_n)=1-\sum_{b\notin C_a}p_b^{(n)}.
$$

Therefore, the true class probability
converges to one.

**Q.E.D.**

### Theorem 49.3 — Limiting Individual Historical Posterior

For histories in the true equivalence class,

$$
p_h^{(n)}\longrightarrow\frac{\pi_h}{\Pi_{C_a}}
$$

almost surely.

For histories outside the true class,

$$
p_h^{(n)}\longrightarrow0.
$$

**Equation (27).**

### Proof

Within the true class, all conditional
likelihood products agree almost surely.

Consequently, the conditional posterior
distribution within the class is exactly

$$
P(J=h\mid J\in C_a,X_1,\ldots,X_n)=\frac{\pi_h}{\Pi_{C_a}}.
$$

Factor the full posterior probability:

$$
p_h^{(n)}=P(J=h\mid J\in C_a,X_1,\ldots,X_n)P(J\in C_a\mid X_1,\ldots,X_n).
$$

The first factor is constant and equals
the normalised internal prior.

The second factor converges to one.

Therefore,

$$
p_h^{(n)}\longrightarrow\frac{\pi_h}{\Pi_{C_a}}.
$$

The outside-class convergence was established
in Theorem 49.2.

**Q.E.D.**

### Mathematical Interpretation

Repeated measurements can identify the
correct observable equivalence class.

They cannot distinguish histories that
generate exactly the same observation laws.

Unlimited observation counts do not
remove structural non-identifiability.

---

## 50. Irreducible Asymptotic Classification Error

Suppose every observable equivalence class
can be identified asymptotically under
the repeated Gaussian observation model.

Let the positive class prior masses be

$$
\Pi_c=\sum_{h\in C_c}\pi_h.
$$

### Theorem 50.1 — Limiting Bayes Classification Error

The limiting model-relative minimum
historical classification risk is

$$
R_\infty^\ast=1-\sum_c\max_{h\in C_c}\pi_h.
$$

**Equation (28).**

### Proof

Conditional on the true equivalence
class C-c, the limiting posterior
is

$$
p_{h\mid c}^{(\infty)}=\frac{\pi_h}{\Pi_c}
$$

for class members.

The maximum limiting posterior coordinate
within that class is

$$
\max_{h\in C_c}\frac{\pi_h}{\Pi_c}.
$$

The limiting conditional optimal
classification accuracy is therefore

$$
a_c^\ast=\frac{\max_{h\in C_c}\pi_h}{\Pi_c}.
$$

Average over positive-prior equivalence
classes:

$$
a_\infty^\ast=\sum_{c:\Pi_c>0}\Pi_ca_c^\ast.
$$

Substitution gives

$$
a_\infty^\ast=\sum_c\max_{h\in C_c}\pi_h.
$$

Passing from finite-observation accuracy
to limiting accuracy is justified by
dominated convergence because the maximum
posterior probability is bounded between
zero and one.

The limiting error is one minus the
limiting accuracy:

$$
R_\infty^\ast=1-\sum_c\max_{h\in C_c}\pi_h.
$$

**Q.E.D.**

### Corollary 50.1 — Uniform Historical Priors

Suppose all K histories have equal
prior probability and the model contains
C distinct observational equivalence classes.

Then

$$
R_\infty^\ast=1-\frac CK.
$$

### Example

Suppose eight equally probable historical
hypotheses form four distinguishable
equivalence classes.

Even with unlimited independent evidence
about one shared history,

$$
R_\infty^\ast=1-\frac48=\frac12.
$$

The maximum asymptotic individual-history
classification accuracy is one-half.

### Scientific Interpretation

This is a structural limitation of the
specified observation model.

It cannot be eliminated through increasing
computational precision, modifying the
posterior normalisation algorithm or
generating more observations under the
same equivalent conditional laws.

---

## 51. Repeated Observations With Independently Varying Masks

**Status: Derived theoretical extension.**

Suppose repeated measurements concern
one shared latent historical hypothesis.

For each measurement, independently
generate a missingness mask using
the MCAR probability r.

The mask may differ between observations.

Define the complete available evidence
for observation i by

$$
V_i=(R_i,X_{i,O_i}).
$$

### Theorem 51.1 — Conditional Evidence Law

For a realised mask O with positive
probability,

$$
f_h(O,x_O)=P(R=O)L_{h,O}(x_O).
$$

The mask probability is the same for
every history.

### Theorem 51.2 — Effective Pairwise Relative Entropy

For histories H-a and H-b,

$$
D_{\mathrm{KL}}(f_a\Vert f_b)=\sum_OP(R=O)D_{\mathrm{KL}}(L_{a,O}\Vert L_{b,O}).
$$

### Proof

The joint evidence densities factor as

$$
f_a(O,x_O)=P(R=O)L_{a,O}(x_O)
$$

and

$$
f_b(O,x_O)=P(R=O)L_{b,O}(x_O).
$$

Their likelihood ratio on a
positive-probability mask is

$$
\frac{f_a(O,x_O)}{f_b(O,x_O)}=\frac{L_{a,O}(x_O)}{L_{b,O}(x_O)}.
$$

Substitute into the relative entropy
definition and sum over masks:

$$
D_{\mathrm{KL}}(f_a\Vert f_b)=\sum_OP(R=O)\int L_{a,O}(x_O)\log\frac{L_{a,O}(x_O)}{L_{b,O}(x_O)}\,dx_O.
$$

The integral for each mask is its
conditional Gaussian relative entropy.

This establishes the stated weighted sum.

**Q.E.D.**

### Theorem 51.3 — Exact MCAR Gaussian Evidence Rate

Under diagonal shared covariance,

$$
D_{\mathrm{KL}}(f_a\Vert f_b)=\frac{1-r}{2}d_{ab,\mathrm{full}}^2.
$$

**Equation (29).**

### Proof

For a fixed observed-feature set,

$$
D_{\mathrm{KL}}(L_{a,O}\Vert L_{b,O})=\frac12\sum_{j\in O}\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

Taking expectation over random masks
gives

$$
D_{\mathrm{KL}}(f_a\Vert f_b)=\frac12\sum_{j=1}^{D}\mathbb E[R_j]\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

Each feature has retention probability
one minus r.

Consequently,

$$
D_{\mathrm{KL}}(f_a\Vert f_b)=\frac{1-r}{2}\sum_{j=1}^{D}\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

The final sum is the complete-data
squared Mahalanobis separation.

Therefore,

$$
D_{\mathrm{KL}}(f_a\Vert f_b)=\frac{1-r}{2}d_{ab,\mathrm{full}}^2.
$$

**Q.E.D.**

### Corollary 51.1 — Repeated Evidence Log-Odds Rate With MCAR

Under the true history,

$$
\frac1n\log\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow-\frac{1-r}{2}d_{ab,\mathrm{full}}^2
$$

almost surely.

This follows from the strong law applied
to the independent and identically
distributed complete available evidence
variables V-i.

The required integrability holds for the
finite collection of Gaussian projected
observation laws.

### Corollary 51.2 — Consistency With Positive Feature Retention

If

$$
r<1
$$

and the complete historical mean vectors
are distinct, the effective pairwise
relative entropy is strictly positive.

Consequently, posterior consistency remains
possible under independently varying MCAR
masks, provided the other consistency
conditions hold.

### Corollary 51.3 — Complete Missingness

If

$$
r=1,
$$

then

$$
D_{\mathrm{KL}}(f_a\Vert f_b)=0
$$

for every historical pair.

No measurement information accumulates.

The posterior remains equal to the prior.

### Remark 51.1 — Fixed Mask Versus Varying Masks

A fixed mask may permanently conceal the
only feature that distinguishes two
historical candidates.

Independently varying masks with positive
retention probabilities may eventually
reveal that feature repeatedly.

The two observation mechanisms therefore
have different structural and asymptotic
consequences.

---

## 52. Posterior Consistency and Measurement Noise

For a fixed pair of histories,

$$
d_{ab}^2=\sum_{j\in O}\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
$$

Suppose every measurement standard
deviation is multiplied by a common
positive constant c.

The transformed squared separation is

$$
d_{ab,\mathrm{new}}^2=\frac{d_{ab}^2}{c^2}.
$$

### Corollary 52.1 — Noise Scaling of Posterior Evidence Rate

The repeated Gaussian log-odds exponent
becomes

$$
\kappa_{\mathrm{new}}=\frac{d_{ab}^2}{2c^2}.
$$

### Corollary 52.2 — Combined Missingness and Noise Scaling

Under independent MCAR missingness,

$$
\kappa_{\mathrm{MCAR,new}}=\frac{(1-r)d_{ab,\mathrm{full}}^2}{2c^2}.
$$

### Mathematical Interpretation

Increasing measurement uncertainty reduces
the rate at which repeated observations
accumulate evidence against distinguishable
competing histories.

Increasing independent missingness also
reduces the average evidence rate.

However, these asymptotic rate identities
do not specify an exact finite observation
count required for a particular realised
posterior confidence.

---

## 53. Failure Conditions for Posterior Consistency

Posterior consistency is conditional on
the assumed generative structure.

Several important failure cases follow.

### Case 53.1 — Zero Prior Probability for the True History

If

$$
\pi_a=0,
$$

then every posterior satisfies

$$
p_a^{(n)}=0.
$$

No amount of evidence can recover an
excluded history within that fixed-prior
model.

### Case 53.2 — True History Missing From the Candidate Space

If the actual historical configuration
is not represented among the candidates,
posterior consistency toward that
configuration is impossible.

The posterior can only distribute mass
among the supplied historical labels.

### Case 53.3 — Incorrect Conditional Likelihood Model

Suppose the actual repeated-observation
law is G rather than one of the assumed
candidate likelihoods.

Under appropriate integrability conditions,
the strong law instead gives

$$
\frac1n\log\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow\mathbb E_G\left[\log\frac{L_b(X)}{L_a(X)}\right].
$$

Where the corresponding relative
entropies from G are finite, the
limiting expression becomes

$$
D_{\mathrm{KL}}(G\Vert L_a)-D_{\mathrm{KL}}(G\Vert L_b).
$$

A uniquely closest positively supported
candidate in relative entropy may receive
asymptotically concentrated posterior mass.

Such concentration does not establish
that the selected historical label
is physically or historically correct.

### Case 53.4 — Observational Equivalence

If competing supported histories induce
identical observation laws, posterior
odds within their equivalence class
remain determined by prior odds.

### Case 53.5 — Incorrect Independence Assumptions

Correlated repeated measurements cannot
generally be represented by multiplying
independent likelihood factors.

Doing so can overstate or otherwise
misrepresent accumulated evidence.

### Case 53.6 — Changing Historical Parameters

If the latent historical state, candidate
means or measurement model change during
the observation sequence, the fixed-law
consistency theorem no longer applies
directly.

### Case 53.7 — Informative Missingness

If the observation mask depends on history
or unobserved measurements, a measurement-only
likelihood may omit relevant evidence.

Posterior consistency under that mechanism
requires an appropriately specified complete
observation law.

---

## 54. Complete Worked Population Example

Consider two historical hypotheses:

$$
m_1=(0,0)^\top
$$

and

$$
m_2=(3,2)^\top.
$$

Let the prior be

$$
\pi=(2/3,1/3)^\top.
$$

Let the measurement standard deviations be

$$
\sigma=(1,1)^\top.
$$

Consequently,

$$
\Sigma=I_2.
$$

This parameter configuration corresponds
to the synthetic calibration and recovery
test in the RBIA simulation test suite.

### 54.1 — Population Mean

$$
\mu=\frac23(0,0)^\top+\frac13(3,2)^\top.
$$

Therefore,

$$
\mu=(1,2/3)^\top.
$$

### 54.2 — Historical Mean Covariance

For a two-component distribution,

$$
C_m=\pi_1\pi_2(m_1-m_2)(m_1-m_2)^\top.
$$

Here,

$$
\pi_1\pi_2=\frac29.
$$

The historical mean difference is

$$
m_1-m_2=(-3,-2)^\top.
$$

Its outer product is

$$
(m_1-m_2)(m_1-m_2)^\top=
\begin{pmatrix}
9&6\\
6&4
\end{pmatrix}.
$$

Multiplying by two-ninths gives

$$
C_m=
\begin{pmatrix}
2&4/3\\
4/3&8/9
\end{pmatrix}.
$$

### 54.3 — Complete Population Covariance

Adding the identity measurement covariance,

$$
V=
\begin{pmatrix}
3&4/3\\
4/3&17/9
\end{pmatrix}.
$$

Although the conditional measurement noise
has zero cross-feature covariance, the
marginal observation population has
positive cross-feature covariance.

### 54.4 — Complete Historical Separation

$$
d^2=\frac{(0-3)^2}{1^2}+\frac{(0-2)^2}{1^2}.
$$

Therefore,

$$
d^2=13.
$$

The complete separation is

$$
d=\sqrt{13}.
$$

### 54.5 — Pairwise Gaussian Relative Entropy

$$
D_{\mathrm{KL}}(L_1\Vert L_2)=\frac{13}{2}=6.5.
$$

### 54.6 — Binary Classification Risk

The prior log-odds favouring history one are

$$
c=\log2.
$$

For complete observations, the exact
minimum expected binary error is

$$
R^\ast=\frac23\Phi\left(-\frac{\sqrt{13}}2-\frac{\log2}{\sqrt{13}}\right)+\frac13\Phi\left(-\frac{\sqrt{13}}2+\frac{\log2}{\sqrt{13}}\right).
$$

Numerically,

$$
R^\ast\approx0.033227220.
$$

The theoretical optimal complete-data
classification accuracy is therefore

$$
a^\ast\approx0.966772780.
$$

This is approximately 96.68 percent.

---

## 55. Worked Missingness and Recovery Example

Continue with the historical model
from Section 54.

Set the independent missingness probability to

$$
r=0.2.
$$

The feature retention probability is

$$
1-r=0.8.
$$

There are four possible observation masks.

| Available features | Mask probability | Squared Mahalanobis separation |
|---|---:|---:|
| Both features | 0.64 | 13 |
| First feature only | 0.16 | 9 |
| Second feature only | 0.16 | 4 |
| Neither feature | 0.04 | 0 |

### 55.1 — Expected Squared Separation

$$
\mathbb E[d_O^2]=0.64(13)+0.16(9)+0.16(4)+0.04(0).
$$

Consequently,

$$
\mathbb E[d_O^2]=10.4.
$$

This agrees with

$$
(1-r)d_{\mathrm{full}}^2=0.8(13)=10.4.
$$

### 55.2 — Conditional Error for Each Mask

Using the unequal-prior binary Gaussian
risk formula from proof 10 gives the
following approximate theoretical errors.

| Available features | Minimum conditional error |
|---|---:|
| Both features | 0.033227220 |
| First feature only | 0.061890765 |
| Second feature only | 0.144952771 |
| Neither feature | 0.333333333 |

For completely missing entities, the
posterior equals the prior.

The optimal decision therefore selects
history one, and the error equals the
prior probability of history two.

### 55.3 — Exact Mask-Averaged Theoretical Risk

The complete model-relative risk is

$$
\overline R^\ast=\sum_OP(O)R^\ast(O).
$$

Using the four mask probabilities,

$$
\overline R^\ast\approx0.64(0.033227220)+0.16(0.061890765)+0.16(0.144952771)+0.04(0.333333333).
$$

Consequently,

$$
\overline R^\ast\approx0.067693720.
$$

### 55.4 — Theoretical Optimal Recovery Accuracy

$$
\overline a^\ast=1-\overline R^\ast.
$$

Numerically,

$$
\overline a^\ast\approx0.932306280.
$$

Thus the ideal model-relative optimal
classification accuracy is approximately

$$
93.23\%.
$$

This is a population expectation, not
a reported result from executing the
RBIA simulation test.

### 55.5 — Expected Completely Missing Entities

For a simulation containing 40,000 entities,

$$
\mathbb E[Q_n]=40000(0.2)^2.
$$

Therefore,

$$
\mathbb E[Q_n]=1600.
$$

### 55.6 — Expected Missing Measurements

The complete data array contains

$$
40000(2)=80000
$$

feature entries.

The expected number of missing entries is

$$
80000(0.2)=16000.
$$

### 55.7 — Repeated-Observation Evidence Rate

In the separate shared-history theoretical
construction, the mask-averaged pairwise
relative entropy is

$$
\kappa_{\mathrm{MCAR}}=\frac{0.8(13)}2=5.2.
$$

This is the asymptotic competing log-odds
decay rate per repeated observation under
the correct true-history law.

It must not be interpreted as an accumulated
evidence rate across independent entities
from the ordinary simulator.

---

## 56. Relationship to the RBIA Implementation

The implemented public simulation function is

`simulate(model, n, *, seed=None, missing_rate=0.0)`.

It returns two arrays:

- Synthetic measurements with shape `(n, D)`.
- Historical generating labels with shape `(n,)`.

The labels contain zero-based historical
candidate indices.

### 56.1 — Parameter Validation

The simulator validates that:

- The observation count is a nonnegative integer.
- The optional seed is a nonnegative integer.
- The missingness probability is a finite scalar.
- The missingness probability lies between zero and one.

Invalid parameters raise appropriate
validation errors.

### 56.2 — Random Generator Construction

The implementation uses NumPy's

`np.random.default_rng(seed)`

to construct a local pseudorandom generator.

It does not intentionally reseed NumPy's
legacy global random state.

### 56.3 — Categorical Historical Sampling

Historical labels are sampled through
the generator's categorical choice
operation using `model.prior`.

This corresponds to the ideal mathematical
construction

$$
J_i\sim\mathrm{Categorical}(\pi).
$$

The actual probabilities used for sampling
are the represented float64 prior values.

### 56.4 — Historical Mean Selection

Each sampled historical index selects its
corresponding expected observation row
from `model.means`.

### 56.5 — Gaussian Noise Generation

The implementation generates standard
Gaussian draws using the local random
generator.

The draws have the same conceptual
shape as the selected mean matrix.

### 56.6 — Measurement Construction

The numerical simulation evaluates

$$
X_{ij}=m_{J_i,j}+\sigma_jZ_{ij}.
$$

Ordinary cases are evaluated using
vectorised float64 arithmetic.

### 56.7 — Difficult Numerical Cases

The implementation detects selected difficult
measurements involving:

- Nonfinite calculated results.
- Severe numerical cancellation.
- Potentially significant underflow.

Those entries are recalculated using exact
rational arithmetic on the represented
floating-point inputs.

The detailed numerical treatment is
described in Section 57.

### 56.8 — Missingness Application

For a positive missingness rate, the
implementation generates uniform random
values and marks entries as NaN when
their draws fall below the specified rate.

In ideal continuous probability arithmetic,

$$
U_{ij}\sim\mathrm{Uniform}(0,1)
$$

and

$$
R_{ij}=\mathbf{1}_{\{U_{ij}\geq r\}}.
$$

Consequently,

$$
P(R_{ij}=0)=r.
$$

### 56.9 — Return Values

The simulator returns the generated
measurements and their generating
historical labels.

It does not automatically perform
posterior inference on those measurements.

Posterior probabilities may subsequently
be calculated using the model's
`predict_proba` method.

---

## 57. Numerical Simulation Analysis

### 57.1 — Ordinary Float64 Calculation

The mathematical expression

$$
x=m+\sigma z
$$

is evaluated using floating-point arithmetic
in ordinary simulation cases.

The intermediate noise contribution is

$$
e=\sigma z.
$$

A conventional floating-point evaluation
may therefore be represented by

$$
\widehat e=\mathrm{fl}(\sigma z)
$$

and

$$
\widehat x=\mathrm{fl}(m+\widehat e).
$$

The multiplication and addition may
introduce separate rounding errors.

### 57.2 — Cancellation Detection

The implementation constructs a scale
based on the magnitudes of the two
contributing terms:

$$
A=\max\{|m|,|\widehat e|\}.
$$

A measurement is selected for difficult-case
recalculation when the represented result
satisfies the cancellation condition

$$
A>0,\qquad|\widehat x|<10^{-6}A,
$$

or when the result is nonfinite.

This is an implementation screening
condition rather than a universal
mathematical error certificate.

### 57.3 — Underflow Detection

Let

$$
\tau=2^{-1022}
$$

denote the smallest positive normal
binary64 value.

The implementation additionally selects
certain measurements when

$$
|\widehat e|<\tau,
$$

the represented Gaussian draw is nonzero,
and

$$
|\widehat x|<\tau.
$$

This detects selected situations where
small intermediate measurement contributions
may lose significant information.

### 57.4 — Exact Rational Representation

Every finite binary64 value is a rational
number of the form

$$
q=k2^e,
$$

where k and e are integers.

Therefore, represented values of m,
sigma and z can be converted into exact
rational numbers.

The difficult-case calculation evaluates

$$
x_{\mathrm{rat}}=m_{\mathrm{rat}}+\sigma_{\mathrm{rat}}z_{\mathrm{rat}}
$$

using rational arithmetic.

### Theorem 57.1 — Elimination of Intermediate Arithmetic Rounding in the Rational Calculation

For fixed finite represented inputs,
the rational expression equals their
exact real-arithmetic sum and product.

### Proof

The rational representations preserve
the exact values of the supplied finite
binary64 numbers.

The product of two rational numbers is
rational and can be evaluated exactly
using integer arithmetic.

The sum of two rational numbers can
likewise be evaluated exactly.

Consequently, the rational evaluation
introduces no intermediate floating-point
rounding into the represented-input
expression.

**Q.E.D.**

### Remark 57.1 — Final Conversion

The rational result is converted back
to float64.

This final conversion may introduce
rounding.

If the conversion overflows, the simulator
raises `FloatingPointError`.

A final value may be representable even
when its ordinary intermediate product
would overflow.

The rational fallback can recover such
selected cases.

### Remark 57.2 — Represented Inputs Versus Ideal Inputs

Exact rational arithmetic preserves the
represented numerical inputs.

It does not recover:

- Precision lost before the inputs reached RBIA.
- The ideal infinite-precision Gaussian draw.
- Exact real probabilities lost during prior representation.
- Unknown physical measurement precision.

### Remark 57.3 — Selective Fallback

The rational arithmetic path is applied
only to entries selected by implementation
screening conditions.

It is not a proof that every ordinary
simulation entry is correctly rounded.

---

## 58. Finite-Precision Sampling and Reproducibility

### 58.1 — Mathematical Categorical Prior

The ideal model uses the exact probability
distribution pi.

### 58.2 — Represented Sampling Prior

The simulator samples using the exposed
float64 prior.

Denote that represented probability array
by

$$
\widehat\pi.
$$

In general, the represented probabilities
may differ from the ideal mathematical
probabilities.

In extreme cases,

$$
\pi_h>0
$$

while

$$
\widehat\pi_h=0.
$$

### 58.3 — Inference and Simulation Distinction

RBIA retains logarithmic information about
positive historical prior weights internally
for inference.

An extremely small positive prior weight
may therefore remain relevant to posterior
calculation even if it is rounded to zero
in the displayed prior array.

The simulator, however, uses the displayed
linear probability representation for
historical sampling.

Consequently, ideal model-relative simulation
and the actual finite-precision sampling
law can differ for extreme prior ratios.

### 58.4 — Pseudorandom Gaussian Draws

The mathematical theory assumes ideal
continuous Gaussian random variables.

A computer pseudorandom generator produces
finite numerical values from an algorithmic
state.

It cannot produce an exact continuous
probability distribution over all real
numbers.

### 58.5 — Reproducibility With a Fixed Seed

Under compatible software versions, the
same numerical inputs, seed and sequence
of random operations are expected to
produce reproducible simulation outputs.

A seed is a deterministic initialisation
parameter for the pseudorandom generator.

It is not a mathematical proof of
independence or distributional exactness.

### 58.6 — Cross-Version Reproducibility

Changes in numerical libraries, random
generation algorithms or software
implementation details may alter the
resulting sequences.

Exact reproducibility across all NumPy
versions and computational environments
is not guaranteed.

### 58.7 — Reusing a Seed

Repeatedly calling the simulator with
the same seed and identical model parameters
can regenerate the same observations.

Those repeated outputs must not be counted
as independent new evidence.

### 58.8 — Overflow Before Missingness

The implementation constructs and
validates difficult simulated measurement
values before applying the missingness mask.

Consequently, numerical failure can occur
even if the affected entry would subsequently
have been marked missing.

The ideal mathematical model assigns
positive probability to arbitrarily large
Gaussian magnitudes.

Finite computer arithmetic cannot represent
all such values.

If experiments discard failed simulation
runs, the retained runs may no longer
follow the unconditional ideal generating
law exactly.

---

## 59. Existing Simulation Verification Coverage

The relevant test file is

[tests/test_simulation.py](../../tests/test_simulation.py).

Its verification coverage includes the
following behaviours.

### 59.1 — Seeded Reproducibility

The same model and seed are used to
generate two synthetic datasets.

The tests compare both the generated
measurements and historical labels.

### 59.2 — Empirical Missingness Frequency

The test suite checks that the empirical
missingness rate is sufficiently close
to the requested probability, allowing
finite-sample variation.

### 59.3 — Historical Sampling Frequency

The test suite checks that empirical
historical label frequencies are sufficiently
close to the specified historical prior.

### 59.4 — Complete Missingness

A missingness probability of one is
tested to ensure that all returned
measurement entries are NaN.

### 59.5 — Empty Simulation

An observation count of zero is tested
to ensure the correct empty measurement
array shape.

### 59.6 — Synthetic Historical Recovery

A fixed two-history model is used to
generate synthetic observations with
known generating labels.

The test checks that posterior MAP
recovery exceeds a specified accuracy
threshold.

### 59.7 — Empirical Calibration

The posterior probabilities of the
second history are divided into fixed
probability intervals.

Within sufficiently populated intervals,
the test compares mean posterior
probabilities against the observed
historical label frequencies.

### 59.8 — Brier Improvement

The test compares posterior probability
forecasts against a prior-only forecast
using the single-coordinate binary
Brier loss.

For a binary probability distribution,
the full two-coordinate Brier loss
used in proof 12 is twice this
single-coordinate quantity.

The comparison ordering is unchanged
by that constant positive scale factor.

### 59.9 — Invalid Simulation Arguments

The tests include invalid observation
counts, invalid seeds, out-of-range
missingness probabilities, NaN missingness
probabilities and nonscalar missingness
inputs.

### 59.10 — Single Historical Candidate

The simulation of a one-history model
is tested to ensure that every returned
historical label is zero.

### Verification Scope

These tests examine specific implemented
behaviours.

They do not constitute a formal proof of
all distributional properties for every
possible floating-point input.

They also do not independently establish
scientific validity on unrelated external
datasets.

---

## 60. Implementation Status of the Mathematical Results

| Mathematical operation or property | Status in RBIA v0.1.3 |
|---|---|
| Historical categorical sampling | Implemented |
| Standard Gaussian pseudorandom generation | Implemented |
| History-conditioned measurement construction | Implemented |
| Feature-specific measurement standard deviations | Implemented |
| Independent synthetic missingness | Implemented |
| Returning known generating historical labels | Implemented |
| Seeded simulation reproducibility | Implemented, subject to environment compatibility |
| Empty simulation support | Implemented |
| Selected exact rational fallback | Implemented |
| Gaussian mixture population law | Derived |
| Population mean | Derived; not a dedicated public diagnostic |
| Population covariance | Derived; not a dedicated public diagnostic |
| Historical covariance rank bounds | Derived |
| Higher-order population moments | Derived |
| Multinomial count properties | Derived |
| Rare-history coverage requirements | Derived |
| Missingness count distributions | Derived |
| Sample moment estimation | Derived external procedure |
| Monte Carlo concentration bounds | Derived |
| Population posterior calibration | Model-relative mathematical property |
| Empirical recovery evaluation | Covered by verification tests |
| Shared-history likelihood pooling | Derived theoretical extension |
| Sample mean sufficiency for repeated evidence | Derived theoretical extension |
| Almost-sure posterior consistency | Derived theoretical result |
| Posterior concentration exponent | Derived theoretical result |
| Equivalence-class consistency | Derived theoretical result |
| Irreducible asymptotic classification risk | Derived theoretical result |
| Varying-mask repeated evidence analysis | Derived theoretical extension |

The distinction between implemented operations
and derived mathematical properties is essential.

The proof library establishes the theoretical
framework without asserting that every result
has a dedicated software implementation.

---

## 61. Mathematical Boundary Conditions

| Condition | Mathematical consequence |
|---|---|
| No simulated entities | Empty output arrays; empirical averages undefined |
| One positively supported history | Every ideal categorical draw selects that history |
| Zero prior probability | History is never sampled in the ideal categorical law |
| Rare positive historical probability | Large simulation samples may be required for coverage |
| Equal supported historical means | Marginal observation distribution is Gaussian |
| Distinct supported historical means | Marginal observation distribution is generally a nontrivial Gaussian mixture |
| Shared diagonal conditional covariance | Conditional feature independence |
| Historical variation across features | Marginal cross-feature dependence may arise |
| Zero missingness | Every generated feature is retained |
| Complete missingness | Every generated feature is unavailable |
| Completely missing entity | Posterior equals prior under the ignorable mechanism |
| Positive feature retention | Available-case mean estimation is consistent under MCAR |
| Independent entity count increases | Population sample estimates converge |
| Shared-history observation count increases | Evidence accumulates about one latent history |
| Correctly specified distinguishable history | Almost-sure posterior consistency |
| Observationally equivalent histories | Internal posterior odds remain prior-dependent |
| Multiple supported histories within the true equivalence class | Irreducible historical ambiguity |
| Zero true-history prior | Posterior cannot recover the excluded history |
| True history absent from model | Exact recovery of that history is impossible |
| Increasing measurement noise | Reduced Gaussian evidence accumulation rate |
| Increasing independent missingness | Reduced average repeated-observation evidence rate |
| Correlated measurements | Independent evidence pooling may be invalid |
| Positive ideal prior rounded to zero | Actual simulator cannot sample that represented zero-probability history |
| Repeated identical seeded output | Must not be treated as independent new evidence |
| Numerical overflow | Simulation may fail rather than return a valid complete dataset |

These consequences remain conditional on
their respective mathematical assumptions.

---

## 62. Summary of Principal Mathematical Results

### 62.1 — Historical Sampling

$$
J_i\sim\mathrm{Categorical}(\pi).
$$

### 62.2 — Synthetic Measurement Construction

$$
X_i=m_{J_i}+BZ_i.
$$

### 62.3 — Conditional Gaussian Distribution

$$
X_i\mid J_i=h\sim\mathcal N_D(m_h,\Sigma).
$$

### 62.4 — Marginal Observation Distribution

$$
f_X(x)=\sum_h\pi_hL_h(x).
$$

### 62.5 — Population Mean

$$
\mu=\sum_h\pi_hm_h.
$$

### 62.6 — Population Covariance

$$
V=\Sigma+\sum_h\pi_h(m_h-\mu)(m_h-\mu)^\top.
$$

### 62.7 — Historical Covariance Factorisation

$$
C_m=M^\top[\mathrm{diag}(\pi)-\pi\pi^\top]M.
$$

### 62.8 — Historical Covariance Rank Bound

$$
\mathrm{rank}(C_m)\leq\min\{D,|S_\pi|-1\}.
$$

### 62.9 — Mixture Moment-Generating Function

$$
M_X(t)=e^{t^\top\Sigma t/2}\sum_h\pi_he^{t^\top m_h}.
$$

### 62.10 — Historical Count Distribution

$$
(N_1,\ldots,N_K)\sim\mathrm{Multinomial}(n;\pi).
$$

### 62.11 — Probability of Missing a Historical Candidate

$$
P(N_h=0)=(1-\pi_h)^n.
$$

### 62.12 — Rare-History Coverage Requirement

For a positive prior below one,

$$
n_{\min}=\left\lceil\frac{\log\delta}{\log(1-\pi_h)}\right\rceil.
$$

### 62.13 — MCAR Availability Indicators

$$
R_{ij}\sim\mathrm{Bernoulli}(1-r).
$$

### 62.14 — Observation Mask Probability

$$
P(O_i=O)=(1-r)^{|O|}r^{D-|O|}.
$$

### 62.15 — Completely Missing Entity Probability

$$
P(O_i=\varnothing)=r^D.
$$

### 62.16 — Expected Dataset Missingness

$$
\mathbb E[T_n]=nDr.
$$

### 62.17 — Missingness Rate Variance

$$
\mathrm{Var}(\widehat r_n)=\frac{r(1-r)}{nD}.
$$

### 62.18 — Historical Frequency Consistency

$$
\widehat\pi_{h,n}\longrightarrow\pi_h
$$

almost surely.

### 62.19 — Sample Mean Consistency

$$
\bar X_n\longrightarrow\mu
$$

almost surely.

### 62.20 — Sample Covariance Consistency

$$
S_n\longrightarrow V
$$

almost surely.

### 62.21 — Sample Mean Central Limit Theorem

$$
\sqrt n(\bar X_n-\mu)\xrightarrow{d}\mathcal N_D(0,V).
$$

### 62.22 — Historical Frequency Concentration

$$
P(|\widehat\pi_{h,n}-\pi_h|\geq\varepsilon)\leq2e^{-2n\varepsilon^2}.
$$

### 62.23 — Monte Carlo Convergence

Under finite absolute expectation,

$$
\frac1n\sum_{i=1}^{n}g(J_i,X_i,R_i)\longrightarrow\mathbb E[g(J,X,R)]
$$

almost surely.

### 62.24 — Model-Relative Optimal Recovery Accuracy

$$
a^\ast=\mathbb E[\max_hp_h(X,R)].
$$

### 62.25 — Repeated-Observation Posterior

$$
p_h^{(n)}=\frac{\pi_h\prod_{i=1}^{n}L_h(x_i)}{\sum_g\pi_g\prod_{i=1}^{n}L_g(x_i)}.
$$

### 62.26 — Repeated Gaussian Effective Covariance

$$
\bar X_n\mid J=h\sim\mathcal N_D(m_h,\Sigma/n).
$$

### 62.27 — Repeated Historical Log-Odds

$$
\log\frac{p_b^{(n)}}{p_a^{(n)}}=\log\frac{\pi_b}{\pi_a}+\sum_{i=1}^{n}\log\frac{L_b(X_i)}{L_a(X_i)}.
$$

### 62.28 — Almost-Sure Log-Odds Convergence

$$
\frac1n\log\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow-D_{\mathrm{KL}}(L_a\Vert L_b).
$$

### 62.29 — Gaussian Evidence Rate

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\frac12d_{ab}^2.
$$

### 62.30 — Almost-Sure Historical Posterior Consistency

Under the stated assumptions,

$$
p_a^{(n)}\longrightarrow1.
$$

### 62.31 — Posterior Error-Mass Concentration Exponent

$$
-\frac1n\log(1-p_a^{(n)})\longrightarrow\min_{b\in S_\pi,\ b\neq a}D_{\mathrm{KL}}(L_a\Vert L_b)
$$

almost surely when at least one supported
distinguishable competitor exists.

### 62.32 — Equivalence-Class Limiting Posterior

$$
p_h^{(\infty)}=
\begin{cases}
\pi_h/\Pi_{C_a},&h\in C_a,\\
0,&h\notin C_a.
\end{cases}
$$

### 62.33 — Irreducible Asymptotic Classification Risk

$$
R_\infty^\ast=1-\sum_c\max_{h\in C_c}\pi_h.
$$

### 62.34 — Independent MCAR Evidence Rate

$$
D_{\mathrm{KL}}(f_a\Vert f_b)=\frac{1-r}{2}d_{ab,\mathrm{full}}^2.
$$

### 62.35 — Combined Noise and Missingness Evidence Rate

For a common positive noise-scaling factor c,

$$
\kappa_{\mathrm{MCAR,new}}=\frac{(1-r)d_{ab,\mathrm{full}}^2}{2c^2}.
$$

These results establish the mathematical
relationship between synthetic generation,
statistical estimation, measurement
availability and historical posterior
convergence.

---

## 63. Mathematical and Scientific Limitations

Generative simulation and posterior consistency
do not independently establish:

- That the supplied historical candidates contain
  the actual historical configuration.
- That the historical prior probabilities are
  scientifically correct.
- That the candidate expected observation vectors
  describe a real physical process.
- That the exponential forward model is
  empirically valid.
- That event signatures, strengths, ages or
  decay parameters are correctly specified.
- That the Gaussian measurement model is
  appropriate for an external dataset.
- That real measurement errors are independent.
- That real missingness is MCAR.
- That finite simulation samples reproduce
  exact population frequencies.
- That seeded reproducibility establishes
  distributional exactness.
- That ideal categorical sampling probabilities
  are preserved under every finite-precision
  representation.
- That every synthetic Gaussian observation
  is representable in float64 arithmetic.
- That the exact rational fallback makes
  every ordinary numerical result correctly
  rounded.
- That independent entities can be pooled
  as repeated observations of one history.
- That posterior consistency applies when
  the true history is omitted from the model.
- That posterior consistency applies to
  histories with zero prior probability.
- That observational equivalence can be
  eliminated by increasing sample count.
- That posterior concentration proves
  historical or causal correctness.
- That a high synthetic recovery accuracy
  guarantees external recovery accuracy.
- That internal calibration guarantees
  calibration on real-world observations.
- That RBIA possesses dedicated public
  implementations of all derived estimators.
- That RBIA outperforms competing inference
  methods.

Synthetic recovery experiments are controlled
tests under specified generating assumptions.

They are valuable for verifying mathematical
coherence, expected statistical behaviour
and numerical implementation properties.

They do not replace independent empirical
validation.

---

## 64. Conclusion

The generative direction of Reverse Bayesian
Imprinting Analysis is defined by categorical
historical sampling followed by Gaussian
measurement generation:

$$
J_i\sim\mathrm{Categorical}(\pi)
$$

and

$$
X_i=m_{J_i}+BZ_i.
$$

The resulting marginal observation population
is a Gaussian mixture with mean

$$
\mu=\sum_h\pi_hm_h
$$

and covariance

$$
V=\Sigma+\sum_h\pi_h(m_h-\mu)(m_h-\mu)^\top.
$$

This covariance decomposition distinguishes
measurement variability from historical
variability.

Independent synthetic missingness is constructed
through Bernoulli availability indicators:

$$
R_{ij}\sim\mathrm{Bernoulli}(1-r).
$$

Under the ideal generating assumptions,
this mechanism is Missing Completely at
Random.

Independent synthetic entities permit
consistent estimation of historical
frequencies, population moments, recovery
accuracy and other model-relative
statistical quantities.

A separate repeated-observation model
permits historical evidence to accumulate
about one shared latent hypothesis.

Its posterior odds satisfy

$$
\log\frac{p_b^{(n)}}{p_a^{(n)}}=\log\frac{\pi_b}{\pi_a}+\sum_{i=1}^{n}\log\frac{L_b(X_i)}{L_a(X_i)}.
$$

Under the true history, the strong law
of large numbers establishes

$$
\frac1n\log\frac{p_b^{(n)}}{p_a^{(n)}}\longrightarrow-D_{\mathrm{KL}}(L_a\Vert L_b).
$$

For shared Gaussian covariance,

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\frac12d_{ab}^2.
$$

Consequently, distinguishable supported
historical hypotheses can be rejected
asymptotically under the correctly
specified repeated-observation model.

When the true supported history is
distinguishable from every supported
competitor,

$$
p_a^{(n)}\longrightarrow1
$$

almost surely.

However, observationally equivalent
histories cannot be distinguished
through repeated observations governed
by the same conditional laws.

Their limiting internal posterior
probabilities remain proportional
to their prior probabilities.

This establishes a precise mathematical
distinction between:

- Population simulation.
- Historical sampling.
- Statistical estimation.
- Historical evidence accumulation.
- Practical distinguishability.
- Structural identifiability.
- Posterior consistency.
- Irreducible historical uncertainty.
- Numerical implementation accuracy.
- External scientific validity.

RBIA v0.1.3 implements the independent
entity simulation construction.

The repeated-evidence results provide
additional mathematical foundations
for analysing the limits and possible
extensions of historical Bayesian inference.

Established mathematical principles
from probability theory, Gaussian mixture
models, Monte Carlo estimation and
Bayesian asymptotic theory are applied
to the RBIA framework.

No claim is made that these established
principles are original discoveries
of RBIA.

---

## Mathematical References

The mathematical disciplines underlying
this document include:

- Categorical probability distributions.
- Multinomial sampling.
- Multivariate Gaussian probability theory.
- Gaussian mixture distributions.
- Conditional probability.
- Laws of total expectation and covariance.
- Moment-generating functions.
- Characteristic functions.
- Missing-data probability theory.
- Bernoulli and binomial distributions.
- Monte Carlo estimation.
- Strong laws of large numbers.
- Central limit theorems.
- Slutsky's theorem.
- Chebyshev's inequality.
- Hoeffding's concentration inequality.
- Bayesian decision theory.
- Kullback-Leibler divergence.
- Posterior consistency.
- Bayesian asymptotic theory.
- Observational equivalence.
- Numerical floating-point arithmetic.
- Rational arithmetic.
- Pseudorandom number generation.

Suggested mathematical references:

- Patrick Billingsley,
  Probability and Measure.

- Rick Durrett,
  Probability: Theory and Examples.

- George Casella and Roger L. Berger,
  Statistical Inference.

- A. W. van der Vaart,
  Asymptotic Statistics.

- Christian P. Robert and George Casella,
  Monte Carlo Statistical Methods.

- Art B. Owen,
  Monte Carlo Theory, Methods and Examples.

- Roderick J. A. Little and Donald B. Rubin,
  Statistical Analysis with Missing Data.

- Wassily Hoeffding,
  Probability Inequalities for Sums of Bounded Random Variables,
  Journal of the American Statistical Association, 1963.

- Thomas M. Cover and Joy A. Thomas,
  Elements of Information Theory.

- David Goldberg,
  What Every Computer Scientist Should Know About
  Floating-Point Arithmetic,
  ACM Computing Surveys, 1991.

- Nicholas J. Higham,
  Accuracy and Stability of Numerical Algorithms.

These established mathematical disciplines
provide the foundations for interpreting
synthetic historical simulation and
statistical consistency within RBIA.

---

## Relevant Source and Documentation Files

- [Simulation implementation](../../src/rbia/simulation.py)
- [Simulation verification tests](../../tests/test_simulation.py)
- [Historical inference implementation](../../src/rbia/inference.py)
- [Public API](../api.md)
- [Verification report](../verification.md)
- [External empirical audit](../empirical.md)

---

## Navigation

- [Return to Mathematical Foundations — Section 13](../theory.md#13-generative-simulation-and-posterior-consistency)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 12 — Information Theory and Posterior Uncertainty](12-information.md)
- [Next: 14 — Logarithmic Transformations](14-log-space.md)
