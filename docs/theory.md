
# Mathematical Foundations of RBIA

**Reverse Bayesian Imprinting Analysis — Mathematical Specification for Version 0.1.3**

This document develops the mathematical foundations of Reverse Bayesian Imprinting Analysis (RBIA) as a finite Bayesian inverse problem. Each numbered section establishes the mathematical formulation, definitions, assumptions and principal results, with direct references to complete mathematical derivations and proofs.

The [original mathematical foundations](theory-original.md) are preserved for continuity. The [mathematical proof index](proofs/README.md) provides an alternative route through the formal mathematics.

The following distinctions apply throughout:

- **Implemented:** Mathematics directly implemented in RBIA v0.1.3.
- **Derived:** Mathematical consequences of the specified model and its assumptions.
- **Extension:** Generalisations not currently implemented.

Unless explicitly stated otherwise, mathematical results are formulated in exact real arithmetic. Computational approximations and numerical constraints are addressed separately.

No claim is made that established Bayesian identities, Gaussian probability theory or standard mathematical results are novel to RBIA.

---

## Contents

1. [Finite historical inverse problem](#1-finite-historical-inverse-problem)
2. [Exponential imprint dynamics](#2-exponential-imprint-dynamics)
3. [Multi-event forward operator](#3-multi-event-forward-operator)
4. [Matrix factorisation and differential sensitivity](#4-matrix-factorisation-and-differential-sensitivity)
5. [Gaussian observation model](#5-gaussian-observation-model)
6. [Bayesian posterior inversion](#6-bayesian-posterior-inversion)
7. [Posterior odds and decision geometry](#7-posterior-odds-and-decision-geometry)
8. [Missing-data marginalisation](#8-missing-data-marginalisation)
9. [Observational equivalence and structural identifiability](#9-observational-equivalence-and-structural-identifiability)
10. [Practical distinguishability and theoretical error](#10-practical-distinguishability-and-theoretical-error)
11. [Prior perturbation and sensitivity](#11-prior-perturbation-and-sensitivity)
12. [Information theory and posterior uncertainty](#12-information-theory-and-posterior-uncertainty)
13. [Generative simulation and posterior consistency](#13-generative-simulation-and-posterior-consistency)
14. [Logarithmic transformations and numerical normalisation](#14-logarithmic-transformations-and-numerical-normalisation)
15. [Finite-precision numerical analysis](#15-finite-precision-numerical-analysis)
16. [Mathematical invariance and computational complexity](#16-mathematical-invariance-and-computational-complexity)
17. [Mathematical extensions and limitations](#17-mathematical-extensions-and-limitations)

---

## 1. Finite Historical Inverse Problem

**Status: Implemented**

Let

$$
K,D,E\in\mathbb N_{>0}
$$

denote the numbers of candidate historical hypotheses, observable features and historical events, respectively.

Define the finite historical hypothesis space

$$
\mathcal H=\{H_1,H_2,\ldots,H_K\}
$$

and the observation space

$$
\mathcal X=\mathbb R^D.
$$

The probability simplex is defined by

$$
\Delta_{K-1}
=
\left\{
p\in[0,1]^K:
\sum_{h=1}^{K}p_h=1
\right\}.
$$

The historical forward operator is

$$
\mathcal F:\mathcal H\longrightarrow\mathcal X
$$

with

$$
\mathcal F(H_h)=m_h.
$$

Here, $m_h$ denotes the expected observation vector associated with historical hypothesis $H_h$.

The stochastic observation model is

$$
X=\mathcal F(H)+\varepsilon.
$$

The inverse problem is to determine a probability distribution over the candidate historical space conditional on an observed feature vector.

Define the Bayesian inverse operator

$$
\mathcal B(x_O)
=
\left(
P(H=H_h\mid X_O=x_O)
\right)_{h=1}^{K}
\in\Delta_{K-1}.
\tag{1}
$$

Here, $O$ denotes the observed-feature indices and $P_O$ denotes the corresponding coordinate projection.

The inverse operator is generally a probability kernel rather than a deterministic inverse function.

Candidate histories are mutually exclusive and exhaustive within the specified model, but need not exhaust the possible histories of the real system.

Each observation row possesses its own latent historical hypothesis. Observed timestamps are not required. The candidate parameters are supplied rather than automatically estimated.

**[Complete mathematical construction and proof of well-posedness](proofs/01-inverse-problem.md)**

---

## 2. Exponential Imprint Dynamics

**Status: Implemented forward law; derived differential equation interpretation**

Let $I_{ej}(t)$ denote the signed measurable imprint of event $e$ on feature $j$ at elapsed time $t$.

Assume first-order autonomous exponential decay:

$$
\frac{dI_{ej}}{dt}
=
-\lambda_e I_{ej},
\qquad
\lambda_e\geq0.
$$

The initial condition is

$$
I_{ej}(0)=s_ea_{ej}.
$$

Here:

- $s_e$ is the nonnegative event strength.
- $a_{ej}$ is the signed event signature.
- $\lambda_e$ is the nonnegative decay parameter.

The unique solution is

$$
\boxed{
I_{ej}(t)=s_ea_{ej}e^{-\lambda_e t}
}
\tag{2}
$$

The exponential attenuation function satisfies the semigroup property

$$
e^{-\lambda_e(t+u)}
=
e^{-\lambda_e t}e^{-\lambda_e u}.
$$

For a nonzero initial imprint and strictly positive decay rate, the imprint half-life satisfies

$$
\boxed{
t_{1/2}=\frac{\ln 2}{\lambda_e}
}
$$

The limiting behaviour is

$$
\lim_{t\to\infty}I_{ej}(t)=0,
\qquad \lambda_e>0.
$$

For persistent imprints,

$$
\lambda_e=0
\implies
I_{ej}(t)=I_{ej}(0).
$$

Exponential decay is a modelling assumption. Its mathematical derivation does not establish that every historical physical process follows this dynamical law.

**[Complete differential equation solution, uniqueness, semigroup and half-life proofs](proofs/02-exponential-dynamics.md)**

---

## 3. Multi-Event Forward Operator

**Status: Implemented**

Define the baseline vector

$$
b\in\mathbb R^D.
$$

Define the signed event signature matrix

$$
A=(a_{ej})\in\mathbb R^{E\times D}.
$$

Define the historical event-strength matrix

$$
S=(s_{he})\in\mathbb R_{\geq0}^{K\times E}
$$

and the candidate event-age matrix

$$
T=(t_{he})\in\mathbb R_{\geq0}^{K\times E}.
$$

The decay vector is

$$
\lambda=(\lambda_1,\ldots,\lambda_E)
\in\mathbb R_{\geq0}^{E}.
$$

Under additive superposition of historical imprints, the expected value of feature $j$ under history $h$ is

$$
\boxed{
m_{hj}
=
b_j+
\sum_{e=1}^{E}
s_{he}a_{ej}
\exp(-\lambda_e t_{he})
}
\tag{3}
$$

The complete historical mean matrix is

$$
M=(m_{hj})\in\mathbb R^{K\times D}.
$$

Boundary conditions include:

$$
s_{he}=0
\implies
s_{he}a_{ej}e^{-\lambda_e t_{he}}=0,
$$

$$
t_{he}=0
\implies
s_{he}a_{ej}e^{-\lambda_e t_{he}}
=s_{he}a_{ej},
$$

and

$$
\lambda_e=0
\implies
s_{he}a_{ej}e^{-\lambda_e t_{he}}
=s_{he}a_{ej}.
$$

Zero strength represents an absent event. Zero decay represents a persistent imprint.

A scalar decay parameter is broadcast across events. Omitted event strengths are assigned unit strength.

Signed signatures permit opposing historical effects. Additive superposition excludes explicit interactions and order-dependent effects between events.

Users may construct the expected observation matrix through `exponential_means` or supply $M$ directly.

**[Complete forward operator derivation, dimensional analysis and boundary condition proofs](proofs/03-forward-operator.md)**

---

## 4. Matrix Factorisation and Differential Sensitivity

**Status: Derived**

Define the diagonal decay matrix

$$
\Lambda
=
\operatorname{diag}
(\lambda_1,\ldots,\lambda_E).
$$

Let $\odot$ denote the Hadamard product and let the exponential act elementwise.

Define the attenuation matrix

$$
W=S\odot\exp(-T\Lambda).
$$

The historical forward operator admits the matrix representation

$$
\boxed{
M=\mathbf1_Kb^\top+WA
}
\tag{4}
$$

or equivalently,

$$
\boxed{
M
=
\mathbf1_Kb^\top+
\left[S\odot\exp(-T\Lambda)\right]A.
}
$$

### 4.1 Rank Bound

Since

$$
M-\mathbf1_Kb^\top=WA,
$$

the rank inequality gives

$$
\operatorname{rank}(WA)
\leq
\min\{
\operatorname{rank}(W),
\operatorname{rank}(A)
\}.
$$

Consequently,

$$
\boxed{
\operatorname{rank}
(M-\mathbf1_Kb^\top)
\leq
\min(K,E,D)
}
\tag{5}
$$

The historical variation is confined to the subspace generated by the event signatures.

Increasing the number of candidate histories does not necessarily increase the number of independently distinguishable historical imprint directions.

### 4.2 Differential Sensitivity

The forward operator has the following analytic partial derivatives:

$$
\frac{\partial m_{hj}}
{\partial s_{he}}
=
a_{ej}e^{-\lambda_e t_{he}},
$$

$$
\frac{\partial m_{hj}}
{\partial t_{he}}
=
-\lambda_e s_{he}a_{ej}
e^{-\lambda_e t_{he}},
$$

$$
\frac{\partial m_{hj}}
{\partial\lambda_e}
=
-t_{he}s_{he}a_{ej}
e^{-\lambda_e t_{he}},
$$

$$
\frac{\partial m_{hj}}
{\partial a_{ej}}
=
s_{he}e^{-\lambda_e t_{he}}.
\tag{6}
$$

These derivatives characterise the sensitivity of the mathematical forward model to its parameters.

They do not constitute an implemented automatic parameter estimation or differentiation API, nor do they describe derivatives of the truncated floating-point implementation.

**[Complete matrix factorisation, rank theorem, Jacobian and null-space derivations](proofs/04-linear-algebra.md)**

---

## 5. Gaussian Observation Model

**Status: Implemented**

Assume that conditional on history $H_h$,

$$
X\mid H_h
\sim
\mathcal N_D(m_h,\Sigma),
$$

where

$$
\Sigma
=
\operatorname{diag}
(\sigma_1^2,\ldots,\sigma_D^2),
\qquad
\sigma_j>0.
\tag{7}
$$

The covariance matrix is shared across all candidate histories.

The determinant is

$$
|\Sigma|
=
\prod_{j=1}^{D}\sigma_j^2.
$$

The inverse covariance matrix is

$$
\Sigma^{-1}
=
\operatorname{diag}
\left(
\sigma_1^{-2},\ldots,\sigma_D^{-2}
\right).
$$

The multivariate Gaussian likelihood is

$$
f(x\mid H_h)
=
\frac{
\exp\left[
-\frac12
(x-m_h)^\top\Sigma^{-1}(x-m_h)
\right]
}{
(2\pi)^{D/2}|\Sigma|^{1/2}
}.
$$

For observed-feature indices $O$, define the squared standardised residual distance

$$
q_h(x_O)
=
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
$$

The observed-data likelihood becomes

$$
\boxed{
L_h(x_O)
=
(2\pi)^{-|O|/2}
\left(
\prod_{j\in O}\sigma_j^{-1}
\right)
\exp\left(-\frac{q_h}{2}\right)
}
\tag{8}
$$

### 5.1 Whitening Transformation

Define

$$
z=\Sigma_O^{-1/2}x_O,
\qquad
\nu_h=\Sigma_O^{-1/2}m_{h,O}.
$$

Then

$$
q_h
=
\left\|z-\nu_h\right\|_2^2.
$$

Thus the squared Mahalanobis distance becomes a squared Euclidean distance under whitening.

The shared diagonal covariance assumption is essential to the current likelihood simplification.

History-dependent covariance and correlated measurement errors are not supported by RBIA v0.1.3.

**[Complete Gaussian density, covariance, factorisation and whitening derivations](proofs/05-gaussian-likelihood.md)**

---

## 6. Bayesian Posterior Inversion

**Status: Implemented**

Let

$$
w_h\geq0,
\qquad
\sum_{h=1}^{K}w_h>0
$$

denote the unnormalised prior weights.

The normalised prior distribution is

$$
\pi_h
=
\frac{w_h}{\sum_{g=1}^{K}w_g}.
$$

For omitted prior weights,

$$
\pi_h=\frac1K.
$$

The marginal evidence density is

$$
f(x_O)
=
\sum_{g=1}^{K}
\pi_gL_g(x_O).
$$

Bayes' theorem gives

$$
P(H_h\mid x_O)
=
\frac{
\pi_hL_h(x_O)
}{
\sum_{g=1}^{K}
\pi_gL_g(x_O)
}.
$$

Since the Gaussian normalisation factors are shared across histories, they cancel.

The resulting fundamental posterior equation is

$$
\boxed{
p_h(x_O)
=
\frac{
\pi_h\exp(-q_h/2)
}{
\sum_{g=1}^{K}
\pi_g\exp(-q_g/2)
}
}
\tag{9}
$$

### 6.1 Posterior Existence

For every finite observed vector and valid model specification,

$$
\sum_{g=1}^{K}
\pi_g\exp(-q_g/2)>0.
$$

Therefore, the density-based posterior formula is well-defined.

### 6.2 Posterior Normalisation

$$
\sum_{h=1}^{K}p_h(x_O)=1.
$$

### 6.3 Posterior Nonnegativity

$$
0\leq p_h(x_O)\leq1.
$$

### 6.4 Prior Scaling Invariance

For any constant $c>0$,

$$
w_h'=cw_h
$$

produces the same normalised prior and posterior distribution in exact arithmetic.

### 6.5 Zero-Prior Exclusion

$$
\pi_h=0
\implies
p_h(x_O)=0.
$$

Consequently, a history assigned zero prior probability cannot acquire positive posterior probability through observational evidence under the specified model.

The posterior is conditional on the supplied finite candidate space. Unlisted histories cannot be recovered.

**[Complete Bayesian derivation and proofs of existence, normalisation, nonnegativity, scaling invariance and prior support](proofs/06-bayes.md)**

---

## 7. Posterior Odds and Decision Geometry

**Status: Derived; likelihood contrasts used by the implementation**

For two candidate histories with positive prior probabilities,

$$
\frac{p_a}{p_b}
=
\frac{\pi_a}{\pi_b}
\exp\left(
\frac{q_b-q_a}{2}
\right).
$$

Taking natural logarithms,

$$
\log\frac{p_a}{p_b}
=
\log\frac{\pi_a}{\pi_b}
+
\frac{q_b-q_a}{2}.
$$

Expanding the Gaussian quadratic forms yields

$$
\boxed{
\log\frac{p_a}{p_b}
=
\log\frac{\pi_a}{\pi_b}
+
(m_{a,O}-m_{b,O})^\top
\Sigma_O^{-1}
\left(
x_O-\frac{m_{a,O}+m_{b,O}}{2}
\right)
}
\tag{10}
$$

The posterior log-odds are affine functions of the observed vector.

### 7.1 Pairwise Decision Boundary

The pairwise boundary satisfies

$$
p_a=p_b.
$$

Equivalently,

$$
(m_{a,O}-m_{b,O})^\top
\Sigma_O^{-1}
\left(
x_O-\frac{m_{a,O}+m_{b,O}}{2}
\right)
=
-\log\frac{\pi_a}{\pi_b}.
$$

For distinct observed means, this defines a hyperplane.

### 7.2 Maximum A Posteriori Decision

The maximum a posteriori decision rule is

$$
\widehat H_{\mathrm{MAP}}
\in
\operatorname*{arg\,max}_{h}
p_h(x_O).
$$

MAP minimises conditional expected zero-one classification loss.

It does not necessarily minimise temporal absolute error or squared error.

For candidate ages $t_h$, the posterior mean

$$
\widehat t_{\mathrm{mean}}
=
\sum_{h=1}^{K}
p_h(x_O)t_h
$$

minimises conditional expected squared temporal error.

A posterior median minimises conditional expected absolute temporal error.

These decision-theoretic results do not constitute continuous historical parameter estimation by RBIA.

**[Complete likelihood-ratio transformations, decision geometry and Bayesian loss-minimisation proofs](proofs/07-decision-theory.md)**

---

## 8. Missing-Data Marginalisation

**Status: Implemented**

Partition the feature index set into observed and unavailable coordinates,

$$
O\cup U=\{1,\ldots,D\},
\qquad
O\cap U=\varnothing.
$$

The complete likelihood is

$$
f(x_O,x_U\mid H_h).
$$

Marginalisation over unavailable coordinates gives

$$
f(x_O\mid H_h)
=
\int_{\mathbb R^{|U|}}
f(x_O,x_U\mid H_h)\,dx_U.
$$

Conditional independence implies

$$
f(x_O,x_U\mid H_h)
=
\prod_{j\in O}f_j(x_j\mid H_h)
\prod_{j\in U}f_j(x_j\mid H_h).
$$

Each marginal Gaussian density integrates to one:

$$
\int_{\mathbb R}
f_j(x_j\mid H_h)\,dx_j=1.
$$

Therefore,

$$
\boxed{
f(x_O\mid H_h)
=
\prod_{j\in O}f_j(x_j\mid H_h)
}
\tag{11}
$$

Missing measurements are marginalised rather than numerically imputed.

### 8.1 Complete Absence of Evidence

When

$$
O=\varnothing,
$$

the empty likelihood product equals one.

Consequently,

$$
\boxed{
P(H_h\mid X_O)=\pi_h
}
$$

### 8.2 Common-Feature Cancellation

Suppose feature $j$ has identical expected values across every history with positive prior probability.

Then its likelihood contribution is identical across those histories and cancels from posterior comparisons.

Such a feature contributes no discriminatory evidence under the specified observation model.

A single supported historical hypothesis receives posterior probability one.

### 8.3 Missingness Assumptions

The marginalisation is appropriate when the missingness mechanism is ignorable for the inference.

More precisely, the missingness likelihood associated with a fixed observed vector and mask must not introduce history-dependent factors that are omitted from the model.

Informative missingness may itself provide historical evidence.

RBIA does not explicitly model that process.

**[Complete marginal integration, empty-evidence, common-feature cancellation and missingness mechanism proofs](proofs/08-missing-data.md)**

---

## 9. Observational Equivalence and Structural Identifiability

**Status: Implemented exact equivalence diagnostic; derived structural analysis**

Define observational equivalence under feature mask $O$ by

$$
\boxed{
H_a\sim_O H_b
\iff
P_Om_a=P_Om_b.
}
\tag{12}
$$

Under the shared Gaussian covariance model,

$$
H_a\sim_O H_b
\iff
\mathcal L(X_O\mid H_a)
=
\mathcal L(X_O\mid H_b).
$$

Observational equivalence satisfies:

- Reflexivity.
- Symmetry.
- Transitivity.

It therefore defines an equivalence relation on the historical hypothesis space.

### 9.1 Posterior Odds of Equivalent Histories

For positive priors,

$$
H_a\sim_O H_b
\implies
\boxed{
\frac{P(H_a\mid x_O)}
{P(H_b\mid x_O)}
=
\frac{\pi_a}{\pi_b}
}.
$$

Observations cannot change the relative odds between equivalent histories.

### 9.2 Equivalence Classes

Let $C\subseteq\mathcal H$ denote a class of equivalent histories.

The posterior probability of the class may update relative to other classes.

However, for a class with positive total prior probability,

$$
P(H_h\mid X_O,H\in C)
=
\frac{\pi_h}
{\sum_{g\in C}\pi_g}.
$$

The internal probability distribution of the equivalence class remains determined by its relative priors.

### 9.3 Null-Space Characterisation

Let $w_h=W_{h,:}^\top$ and let $A_O$ denote the event signature matrix restricted to observed features.

From the forward model,

$$
m_{h,O}=b_O+A_O^\top w_h.
$$

Therefore,

$$
H_a\sim_O H_b
\iff
A_O^\top(w_a-w_b)=0.
$$

Equivalently,

$$
\boxed{
H_a\sim_O H_b
\iff
w_a-w_b\in\ker(A_O^\top)
}
\tag{13}
$$

This establishes the relationship between historical non-identifiability and the null space of the event signature matrix.

### 9.4 Strength-Age Confounding

The transformation

$$
t'=t+\delta,
\qquad
s'=se^{\lambda\delta}
$$

satisfies

$$
s'e^{-\lambda t'}
=
se^{-\lambda t}
$$

whenever the transformed parameters are admissible.

Consequently, different event strengths and elapsed times may generate identical measurable imprints.

The exact equivalence diagnostic groups all candidate histories, including those with zero prior weight.

It does not measure practical near-equivalence.

**[Complete equivalence relation, quotient-class, posterior odds, null-space and parameter confounding proofs](proofs/09-identifiability.md)**

---

## 10. Practical Distinguishability and Theoretical Error

**Status: Derived; not an implemented public diagnostic in v0.1.3**

For two candidate histories, define the squared Mahalanobis separation

$$
d_{ab}^2
=
(m_{a,O}-m_{b,O})^\top
\Sigma_O^{-1}
(m_{a,O}-m_{b,O}).
$$

Equivalently,

$$
d_{ab}
=
\sqrt{
\sum_{j\in O}
\frac{
(m_{aj}-m_{bj})^2
}{
\sigma_j^2
}
}.
$$

### 10.1 Minimum Binary Classification Error

Consider two candidate histories with positive normalised priors

$$
\alpha+\beta=1.
$$

Define

$$
r=\log\frac{\alpha}{\beta}.
$$

For $d_{ab}>0$, the minimum achievable binary zero-one classification risk under the specified model is

$$
\boxed{
R^*
=
\alpha
\Phi\left(
-\frac{d_{ab}}2-\frac{r}{d_{ab}}
\right)
+
\beta
\Phi\left(
-\frac{d_{ab}}2+\frac{r}{d_{ab}}
\right)
}
\tag{14}
$$

Here, $\Phi$ is the standard normal cumulative distribution function.

For equal priors,

$$
\boxed{
R^*=\Phi\left(-\frac{d_{ab}}2\right)
}
$$

When $d_{ab}=0$,

$$
R^*=\min(\alpha,\beta).
$$

### 10.2 Gaussian Likelihood Overlap

Define

$$
\operatorname{OVL}(a,b)
=
\int
\min\{L_a(x),L_b(x)\}\,dx.
$$

For Gaussian distributions with shared covariance,

$$
\boxed{
\operatorname{OVL}(a,b)
=
2\Phi\left(-\frac{d_{ab}}2\right)
}
$$

### 10.3 Gaussian KL Divergence

$$
\boxed{
D_{\mathrm{KL}}(L_a\Vert L_b)
=
\frac12d_{ab}^2
}
$$

### 10.4 Bhattacharyya Distance

$$
\boxed{
D_B(L_a,L_b)
=
\frac18d_{ab}^2
}
\tag{15}
$$

Removing observed features cannot increase the Mahalanobis separation under the shared diagonal covariance model.

These results quantify the distinction between exact observational equivalence and practical historical ambiguity.

The classification error expressions concern binary inference under correctly specified Gaussian distributions. They do not establish multiclass empirical accuracy guarantees.

**[Complete projected-normal, optimal binary error, likelihood overlap, KL divergence and Bhattacharyya distance derivations](proofs/10-distinguishability.md)**

---

## 11. Prior Perturbation and Sensitivity

**Status: Implemented total variation diagnostic; derived differential analysis**

Consider two prior distributions, $\pi$ and $\rho$, with identical historical likelihoods.

Their corresponding posterior distributions are

$$
p_h
=
\frac{\pi_hL_h}
{\sum_g\pi_gL_g}
$$

and

$$
q_h
=
\frac{\rho_hL_h}
{\sum_g\rho_gL_g}.
$$

### 11.1 Total Variation Distance

The posterior total variation distance is

$$
\boxed{
D_{\mathrm{TV}}(p,q)
=
\frac12\sum_{h=1}^{K}
|p_h-q_h|
}
\tag{16}
$$

The equivalent event-based representation is

$$
D_{\mathrm{TV}}(p,q)
=
\sup_{C\subseteq\mathcal H}
|p(C)-q(C)|.
$$

The distance satisfies

$$
0\leq D_{\mathrm{TV}}(p,q)\leq1.
$$

Furthermore,

$$
D_{\mathrm{TV}}(p,q)=0
\iff
p=q.
$$

### 11.2 Posterior Sensitivity Jacobian

On a fixed positive prior support, define the unnormalised logarithmic prior weights

$$
u_h=\log w_h.
$$

Then

$$
p_h
=
\frac{e^{u_h}L_h}
{\sum_g e^{u_g}L_g}.
$$

Differentiation gives

$$
\boxed{
\frac{\partial p_h}
{\partial u_g}
=
p_h(\delta_{hg}-p_g)
}
\tag{17}
$$

The Jacobian matrix is

$$
J
=
\operatorname{diag}(p)-pp^\top.
$$

It satisfies

$$
J\succeq0.
$$

### 11.3 Prior Odds Transformation

For histories supported under both priors,

$$
\log\frac{q_a}{q_b}
-
\log\frac{p_a}{p_b}
=
\log\frac{\rho_a}{\rho_b}
-
\log\frac{\pi_a}{\pi_b}.
$$

Thus a prior perturbation changes posterior log-odds by exactly the corresponding change in prior log-odds.

### 11.4 MAP Stability

Let $a$ denote the unique maximum-posterior history under $p$.

If

$$
p_a-\max_{b\neq a}p_b
>
2D_{\mathrm{TV}}(p,q),
$$

then $a$ remains the unique maximum-posterior history under $q$.

These results quantify sensitivity to specified prior perturbations. Robustness under one alternative prior does not establish robustness under every possible prior.

**[Complete total variation, posterior Jacobian, positive semidefiniteness and MAP stability proofs](proofs/11-prior-sensitivity.md)**

---

## 12. Information Theory and Posterior Uncertainty

**Status: Derived**

Define posterior Shannon entropy by

$$
\mathsf H(p)
=
-\sum_{h=1}^{K}
p_h\log p_h,
$$

with the convention

$$
0\log0=0.
$$

The entropy satisfies

$$
\boxed{
0\leq\mathsf H(p)\leq\log K
}
$$

For $K>1$, normalised entropy is

$$
\mathsf H_{\mathrm{norm}}(p)
=
\frac{\mathsf H(p)}{\log K}.
$$

### 12.1 Posterior-to-Prior KL Divergence

Define

$$
D_{\mathrm{KL}}(p\Vert\pi)
=
\sum_{h:p_h>0}
p_h\log\frac{p_h}{\pi_h}.
$$

Gibbs' inequality establishes

$$
\boxed{
D_{\mathrm{KL}}(p\Vert\pi)\geq0
}
\tag{18}
$$

with equality precisely when the distributions agree.

### 12.2 Mutual Information

Under the correctly specified joint distribution,

$$
\boxed{
\mathbb E_X
\left[
D_{\mathrm{KL}}(p(X)\Vert\pi)
\right]
=
I(H;X)
}
$$

The mutual information also satisfies

$$
\boxed{
I(H;X)
=
\mathsf H(\pi)
-
\mathbb E_X[\mathsf H(p(X))]
}
\tag{19}
$$

Thus observations reduce historical uncertainty in expectation under the model.

Individual posterior entropy need not decrease.

### 12.3 Conditional Calibration

Under the correctly specified generative model,

$$
\boxed{
\mathbb E
\left[
\mathbf1_{\{H=h\}}
\mid p(X)
\right]
=
p_h(X)
}
$$

This is a population-level conditional calibration property.

It does not guarantee empirical calibration when the observation model is misspecified.

### 12.4 Logarithmic Scoring Rule

For true history $H_h$, define

$$
\mathcal L_{\log}(p,h)
=
-\log p_h.
$$

For true class distribution $q$,

$$
\mathbb E_q[\mathcal L_{\log}(p,H)]
=
\mathsf H(q)
+
D_{\mathrm{KL}}(q\Vert p).
$$

The expected logarithmic loss is minimised by $p=q$.

### 12.5 Multiclass Brier Score

Define

$$
\mathcal L_B(p,h)
=
\sum_{g=1}^{K}
\left(
p_g-\mathbf1_{\{g=h\}}
\right)^2.
$$

Then

$$
\mathbb E_q[\mathcal L_B(p,H)]
=
\|p-q\|_2^2+
1-\|q\|_2^2.
$$

The expected Brier loss is likewise minimised by $p=q$.

High posterior confidence or large posterior-to-prior divergence does not independently establish historical correctness.

**[Complete entropy bounds, Gibbs inequality, mutual information, calibration and proper scoring-rule proofs](proofs/12-information.md)**

---

## 13. Generative Simulation and Posterior Consistency

**Status: Implemented simulation; derived probabilistic results**

The generative historical model is

$$
H_i\sim\operatorname{Categorical}(\pi).
$$

Let

$$
Z_i\sim\mathcal N_D(0,I_D).
$$

Synthetic observations are generated by

$$
\boxed{
X_i
=
m_{H_i}
+
\operatorname{diag}(\sigma)Z_i
}
\tag{20}
$$

Conditional on the generating history,

$$
\mathbb E[X_i\mid H_i=h]
=
m_h
$$

and

$$
\operatorname{Cov}(X_i\mid H_i=h)
=
\Sigma.
$$

### 13.1 Marginal Population Mean

By the law of total expectation,

$$
\boxed{
\bar m
=
\mathbb E[X]
=
\sum_{h=1}^{K}\pi_hm_h
}
$$

### 13.2 Marginal Population Covariance

By the law of total covariance,

$$
\boxed{
\operatorname{Cov}(X)
=
\Sigma+
\sum_{h=1}^{K}
\pi_h(m_h-\bar m)(m_h-\bar m)^\top
}
\tag{21}
$$

### 13.3 Synthetic Missingness

For missingness probability $r$,

$$
R_{ij}\sim\operatorname{Bernoulli}(1-r),
$$

independently of the historical label and generated feature values.

The resulting missingness mechanism is Missing Completely at Random (MCAR).

### 13.4 Repeated Independent Evidence

Suppose $X^{(1)},\ldots,X^{(n)}$ are conditionally independent measurements of the same historical hypothesis.

For two positively supported histories,

$$
\log
\frac{
P(H_b\mid X^{(1:n)})
}{
P(H_a\mid X^{(1:n)})
}
=
\log\frac{\pi_b}{\pi_a}
+
\sum_{i=1}^{n}
\log
\frac{L_b(X^{(i)})}{L_a(X^{(i)})}.
$$

If $H_a$ is the true history, the strong law of large numbers gives

$$
\frac1n
\log
\frac{
P(H_b\mid X^{(1:n)})
}{
P(H_a\mid X^{(1:n)})
}
\xrightarrow{\mathrm{a.s.}}
-D_{\mathrm{KL}}(L_a\Vert L_b).
$$

For distinct observed means under the shared Gaussian covariance model,

$$
D_{\mathrm{KL}}(L_a\Vert L_b)>0.
$$

If every competing supported history is distinguishable from the true history, then

$$
\boxed{
P(H_a\mid X^{(1:n)})
\xrightarrow{\mathrm{a.s.}}1
}
$$

This result requires fixed model parameters, a positive true prior, correctly specified likelihoods and conditionally independent repeated measurements of the same history under a fixed observation mask.

RBIA's current row-wise inference API treats rows separately and does not automatically combine repeated observations into a shared latent historical hypothesis.

**[Complete generative distribution, MCAR, total expectation, total covariance and posterior consistency proofs](proofs/13-simulation.md)**

---

## 14. Logarithmic Transformations and Numerical Normalisation

**Status: Implemented**

Define the Gaussian log-likelihood score

$$
\ell_h=-\frac12q_h.
$$

For supported histories, define the centred likelihood contrast

$$
c_h
=
\ell_h-\max_g\ell_g.
$$

Combine the contrast with the logarithmic prior:

$$
z_h=c_h+\log\pi_h.
$$

Let

$$
z_*=\max_g z_g.
$$

The numerically stabilised posterior transformation is

$$
\boxed{
p_h
=
\frac{
\exp(z_h-z_*)
}{
\sum_g\exp(z_g-z_*)
}
}
\tag{22}
$$

### 14.1 Softmax Translation Invariance

For any finite constant $c$,

$$
\operatorname{softmax}(z-c\mathbf1)
=
\operatorname{softmax}(z).
$$

Subtracting the maximum logarithmic score prevents positive exponential overflow during the normalisation stage.

### 14.2 Log-Sum-Exp Transformation

The logarithmic normalisation constant satisfies

$$
\log\sum_h e^{z_h}
=
z_*+
\log\sum_h e^{z_h-z_*}.
$$

### 14.3 Binary Prior Weight Decomposition

For a positive binary floating-point prior weight,

$$
w_h=f_h2^{e_h},
$$

where $f_h$ is its binary mantissa and $e_h$ its exponent.

Therefore,

$$
\log w_h
=
\log f_h+e_h\log2.
$$

Using a reference exponent $e_*$,

$$
u_h
=
\log f_h+(e_h-e_*)\log2.
$$

The normalised logarithmic prior is

$$
\log\pi_h
=
u_h-
\log\sum_g e^{u_g}.
$$

Histories with zero prior weight retain logarithmic prior value $-\infty$.

The implementation centres likelihood scores before adding logarithmic priors and centres the combined scores again before exponentiation.

Neither the linear prior representation nor the final binary64 probability representation can preserve every mathematically positive probability.

**[Complete softmax invariance, log-sum-exp, binary decomposition and prior normalisation derivations](proofs/14-log-space.md)**

---

## 15. Finite-Precision Numerical Analysis

**Status: Implemented numerical safeguards and derived bounds**

The mathematical posterior is defined in exact real arithmetic. Its computational evaluation is subject to binary64 representability, rounding, overflow, underflow and cancellation.

### 15.1 Binary64 Representability

The maximum finite positive binary64 value is

$$
F=(2-2^{-52})2^{1023}.
$$

The minimum positive subnormal value is

$$
\eta=2^{-1074}.
$$

The unit roundoff for round-to-nearest normal arithmetic is

$$
u=2^{-53}.
$$

The maximum possible logarithmic ratio between finite positive binary64 weights satisfies

$$
\boxed{
\log\left(\frac{F}{\eta}\right)
<
2098\log2
<
1455.
}
$$

### 15.2 Adaptive-Precision Forward Construction

The forward operator converts represented binary64 inputs to their exact decimal representations.

It initially evaluates the exponential imprints using 80 significant decimal digits.

For a feature sum

$$
v=\sum_{i=1}^{n}a_i,
$$

define

$$
A_{\max}=\max_i|a_i|.
$$

When $A_{\max}>0$ and

$$
|v|\leq10^{-40}A_{\max},
$$

the affected history is recalculated using 1100 significant decimal digits.

The criterion detects severe cancellation relative to the largest contributing term.

It is a numerical heuristic, not a certified universal rounding-error bound.

### 15.3 Exponential Attenuation Truncation

The implementation treats contributions with

$$
\lambda_e t_{he}\geq2300
$$

as negligible.

An individual discarded contribution has magnitude bounded by

$$
F^2e^{-2300}.
$$

This bound is far below the minimum positive binary64 subnormal.

Accumulation over multiple discarded contributions is examined in the numerical proof document.

### 15.4 Exact Rational Likelihood Contrasts

For ordinary-scale observations, the likelihood calculation uses binary64 squared standardised residuals.

When any supported likelihood score is less than $-2048$ or becomes nonfinite, the affected observation is recalculated using exact rational arithmetic on the represented floating-point inputs.

The squared distance is

$$
q_h
=
\sum_{j\in O}
\left(
\frac{x_j-m_{hj}}{\sigma_j}
\right)^2.
$$

Define

$$
q_*=\min_{g\in S_\pi}q_g,
$$

where $S_\pi$ is the positive prior support.

The exact rational contrast is

$$
\boxed{
c_h=\frac{q_*-q_h}{2}.
}
$$

The fallback converts the clipped contrast

$$
\widetilde c_h
=
\max(-2300,c_h)
$$

to binary64.

### 15.5 Likelihood Contrast Clipping Bound

The largest possible logarithmic prior-weight ratio is less than 1455.

Consequently, a clipped contrast produces a theoretical relative weight bounded by

$$
\exp(-2300+1455)
=
e^{-845}.
$$

Since

$$
e^{-845}<\frac{\eta}{2},
$$

the discarded term cannot itself produce a representable positive binary64 posterior contribution.

This bounds the clipped term relative to a supported best-distance candidate.

It does not establish universally correctly rounded posterior outputs.

### 15.6 Simulation Arithmetic

Synthetic observations are generated using

$$
x_{ij}=m_{H_i,j}+\sigma_jz_{ij}.
$$

Selected difficult calculations involving cancellation, underflow or nonfinite intermediate results are recalculated using exact rational arithmetic before conversion to binary64.

The implementation rejects results outside its supported finite numerical range.

The numerical safeguards prioritise accuracy over throughput for extreme inputs, while final outputs remain finite-precision approximations.

**[Complete binary64 bounds, cancellation analysis, attenuation truncation, rational contrast and simulation arithmetic derivations](proofs/15-numerical-analysis.md)**

---

## 16. Mathematical Invariance and Computational Complexity

**Status: Implemented batching; derived invariance and complexity**

### 16.1 Feature Permutation Invariance

Let $P$ be a feature permutation matrix.

Under the consistent transformations

$$
x'=Px,
$$

$$
m_h'=Pm_h,
$$

and

$$
\Sigma'=P\Sigma P^\top,
$$

the squared Mahalanobis distance is preserved:

$$
(x'-m_h')^\top
(\Sigma')^{-1}
(x'-m_h')
=
(x-m_h)^\top
\Sigma^{-1}
(x-m_h).
$$

Therefore, consistent feature permutations preserve the exact posterior distribution.

### 16.2 History Permutation Equivariance

Let $Q$ be a permutation matrix acting on historical hypotheses.

Under consistent reordering of historical means and priors,

$$
M'=QM,
\qquad
\pi'=Q\pi,
$$

the posterior transforms as

$$
\boxed{
p'=Qp.
}
$$

The historical probability assignment is preserved up to the corresponding column permutation.

### 16.3 Batch Decomposition

Let

$$
X\in\mathbb R^{N\times D}
$$

be partitioned into observation batches

$$
X=
\begin{pmatrix}
X^{(1)}\\
X^{(2)}\\
\vdots\\
X^{(L)}
\end{pmatrix}.
$$

Since inference operates independently on observation rows,

$$
\mathcal B(X)
=
\begin{pmatrix}
\mathcal B(X^{(1)})\\
\mathcal B(X^{(2)})\\
\vdots\\
\mathcal B(X^{(L)})
\end{pmatrix}.
$$

Batching does not alter the mathematical posterior.

### 16.4 Ordinary Inference Complexity

For $N$ observations, $K$ candidate histories, $D$ features and batch size $B$,

$$
\boxed{
T(N,K,D)=O(NKD).
}
$$

The ordinary working-memory requirement, excluding caller-owned input and returned output, is

$$
\boxed{
M_{\mathrm{working}}
=
O(B(K+D)+KD).
}
\tag{23}
$$

The complete posterior matrix requires

$$
O(NK)
$$

output memory.

The `iter_predict_proba` interface yields one posterior batch at a time rather than materialising the full posterior matrix.

Numeric array inputs are sliced before conversion to binary64. Other input types may be materialised before batching.

### 16.5 Forward Construction Complexity

The multi-event forward model requires

$$
O(KED)
$$

contribution operations, together with high-precision exponential evaluations and arithmetic.

### 16.6 Candidate-Space Growth

If each of $E$ events independently has $L$ admissible states, the unrestricted candidate grid contains

$$
K=L^E
$$

possible combinations.

Candidate enumeration may therefore grow combinatorially.

The exact rational inference fallback introduces additional arithmetic bit complexity.

Ordinary-scale benchmarking does not establish worst-case throughput for high-precision forward construction or rational fallback calculations.

**[Complete permutation, invariance, batch decomposition, operation-count and memory-complexity proofs](proofs/16-complexity.md)**

---

## 17. Mathematical Extensions and Limitations

**Status: Extensions; not implemented in RBIA v0.1.3**

The present mathematical framework assumes:

- A finite historical hypothesis space.
- Known historical expected values.
- Shared diagonal Gaussian covariance.
- Fixed prior probabilities.
- Additive exponential imprints when the exponential forward operator is used.
- Ignorable missingness for the specified inference.
- No automatic parameter learning.

The framework admits several possible mathematical generalisations.

### 17.1 History-Dependent Covariance

A generalised observation model may take the form

$$
X\mid H_h
\sim
\mathcal N_D(m_h,\Sigma_h).
$$

The corresponding log-likelihood is

$$
\ell_h
=
-\frac D2\log(2\pi)
-\frac12\log|\Sigma_h|
-\frac12
(x-m_h)^\top
\Sigma_h^{-1}
(x-m_h).
$$

Unlike the shared covariance model, history-dependent determinant terms cannot generally be cancelled from posterior comparisons.

### 17.2 Correlated Measurement Errors

A full covariance matrix would permit

$$
\Sigma_{ij}\neq0,
\qquad i\neq j.
$$

Missing-data marginalisation would then operate through the corresponding observed covariance submatrix.

### 17.3 Parameter Uncertainty

Let $\theta$ denote uncertain forward-model parameters.

A parameter-marginalised likelihood would take the form

$$
p(x_O\mid H_h)
=
\int
p(x_O\mid H_h,\theta)
p(\theta\mid H_h)\,d\theta.
$$

This incorporates parameter uncertainty instead of treating all forward-model parameters as exactly known.

### 17.4 Continuous Historical Inference

For a continuous historical parameter $t$,

$$
p(t\mid x)
=
\frac{
p(x\mid t)p(t)
}{
\int p(x\mid u)p(u)\,du
}.
$$

Continuous inference introduces additional mathematical and computational requirements and lies outside the current finite historical inference API.

### 17.5 Structural Limitations

Distinct histories may induce identical observable probability distributions.

Missing measurements may remove historically informative dimensions.

Correlated measurements may produce overconfident probabilities under an incorrectly specified independence assumption.

A highly concentrated posterior may remain incorrect if the actual history is absent from the candidate hypothesis space.

RBIA does not establish causality, independently discover unknown historical events, learn unknown signatures or automatically infer continuous event times.

**[Complete generalised Gaussian, uncertainty propagation and continuous inverse problem derivations](proofs/17-extensions.md)**

---

## Mathematical and Computational Traceability

| Mathematical component | Implementation | Existing verification |
|---|---|---|
| Exponential imprint dynamics | [models.py](../src/rbia/models.py) | [test_models.py](../tests/test_models.py) |
| Forward operator and numerical precision | [models.py](../src/rbia/models.py) | [test_audit.py](../tests/test_audit.py) |
| Prior construction and input domain | [_validation.py](../src/rbia/_validation.py) | [test_inference.py](../tests/test_inference.py) |
| Bayesian posterior inversion | [inference.py](../src/rbia/inference.py) | [test_inference.py](../tests/test_inference.py) |
| Missing-data marginalisation | [inference.py](../src/rbia/inference.py) | [test_inference.py](../tests/test_inference.py) |
| Exact observational equivalence | [diagnostics.py](../src/rbia/diagnostics.py) | [test_diagnostics.py](../tests/test_diagnostics.py) |
| Prior sensitivity | [diagnostics.py](../src/rbia/diagnostics.py) | [test_diagnostics.py](../tests/test_diagnostics.py) |
| Generative simulation | [simulation.py](../src/rbia/simulation.py) | [test_simulation.py](../tests/test_simulation.py) |
| Numerical safeguards | Core implementation | [test_rebuild.py](../tests/test_rebuild.py) |
| External computational verification | Core implementation | [test_external_audit.py](../tests/test_external_audit.py) |
| Independent high-precision evaluation | Core implementation | [numerical_audit.py](../benchmarks/numerical_audit.py) |
| External empirical evaluation | [Empirical documentation](empirical.md) | [empirical_audit.py](../benchmarks/empirical_audit.py) |

Automated tests provide evidence concerning the computational implementation.

Mathematical proofs establish consequences of explicitly stated assumptions.

Neither establishes the universal empirical validity of those assumptions.

The initial external empirical audit identifies probability miscalibration under correlated measurements. External calibration and independent empirical validation remain necessary before real-world decision-making.

---

## Mathematical Proof Library

The complete mathematical derivations and proofs are available in the following documents.

1. [Finite historical inverse problem](proofs/01-inverse-problem.md)
2. [Exponential dynamics](proofs/02-exponential-dynamics.md)
3. [Historical forward operator](proofs/03-forward-operator.md)
4. [Linear algebra and differential sensitivity](proofs/04-linear-algebra.md)
5. [Gaussian likelihood and whitening](proofs/05-gaussian-likelihood.md)
6. [Bayesian posterior inversion](proofs/06-bayes.md)
7. [Posterior odds and decision theory](proofs/07-decision-theory.md)
8. [Missing-data marginalisation](proofs/08-missing-data.md)
9. [Observational equivalence and identifiability](proofs/09-identifiability.md)
10. [Practical distinguishability](proofs/10-distinguishability.md)
11. [Prior sensitivity and perturbation](proofs/11-prior-sensitivity.md)
12. [Information theory and calibration](proofs/12-information.md)
13. [Simulation and posterior consistency](proofs/13-simulation.md)
14. [Logarithmic numerical transformations](proofs/14-log-space.md)
15. [Finite-precision numerical analysis](proofs/15-numerical-analysis.md)
16. [Mathematical invariance and complexity](proofs/16-complexity.md)
17. [Mathematical extensions](proofs/17-extensions.md)

[Complete proof index](proofs/README.md)

---

## References

- Gelman et al., [Bayesian Workflow](https://arxiv.org/abs/2011.01808).
- Talts et al., [Validating Bayesian Inference Algorithms with Simulation-Based Calibration](https://arxiv.org/abs/1804.06788).
- [Scientific Python Development Guide](https://learn.scientific-python.org/development/).

## Additional Documentation

- [Original mathematical foundations](theory-original.md)
- [Public API and numerical constraints](api.md)
- [Verification report](verification.md)
- [External empirical audit](empirical.md)
- [RBIA repository README](../README.md)

---

The mathematical specification of RBIA establishes a finite probabilistic inverse problem over explicitly defined historical hypotheses.

Its theoretical properties are conditional on the specified historical candidate space, prior measure, observation likelihood and identifiability assumptions.

The finite posterior computation is standard Bayesian inference. Formal mathematical correctness does not independently establish empirical superiority, universal historical reconstruction or mathematical novelty.
