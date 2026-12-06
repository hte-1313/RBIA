
# 12 — Information Theory and Posterior Uncertainty

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 12](../theory.md#12-information-theory-and-posterior-uncertainty)
- [Mathematical proof index](README.md)
- [Previous: Prior perturbation and sensitivity](11-prior-sensitivity.md)
- [Next: Generative simulation](13-simulation.md)

---

## 1. Purpose and Mathematical Scope

Reverse Bayesian Imprinting Analysis represents historical
reconstruction through probability distributions over
specified candidate historical hypotheses.

A posterior probability distribution describes the
remaining uncertainty concerning the latent historical
configuration after incorporating available observations.

Information theory provides the mathematical framework
for quantifying this uncertainty and determining how
much information the observations supply about history.

This document develops:

- Shannon entropy.
- Entropy bounds and equality conditions.
- Normalised historical uncertainty.
- Entropy concavity and strict concavity.
- Joint and conditional entropy.
- Relative entropy and Gibbs' inequality.
- Posterior-to-prior information divergence.
- Pointwise information density.
- Expected information gain.
- Mutual information.
- Conditional mutual information.
- Information chain rules.
- Data-processing inequalities.
- Information loss from feature removal.
- Information-theoretic consequences of observational equivalence.
- Irreducible historical uncertainty.
- Gaussian information bounds.
- Repeated-observation information accumulation.
- Fano's inequality.
- Information-theoretic classification limitations.
- Posterior calibration.
- Conditional probability coherence.
- Predictive reliability.
- Strictly proper scoring rules.
- Logarithmic loss.
- Multiclass Brier scores.
- Scoring-rule regret.
- Uncertainty, resolution and reliability decompositions.
- Empirical evaluation principles.
- Numerical and scientific limitations.

The mathematical results are derived from explicitly
specified probability models.

RBIA v0.1.3 does not expose entropy, mutual information,
calibration or scoring rules as dedicated public
diagnostic functions.

These quantities may be evaluated externally using
the appropriate model distributions and posterior
probabilities.

Established mathematical results are applied to RBIA
without claiming independent novelty for those results.

Unless explicitly stated otherwise, all derivations
concern exact mathematical arithmetic.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| H | Latent historical random variable |
| Hₕ | Candidate historical hypothesis h |
| X | Available observational evidence |
| Xₒ | Observed-coordinate random vector |
| O | Observed-feature index set |
| R | Random observation-availability mask |
| π | Historical prior probability distribution |
| p(x) | Historical posterior distribution at observation x |
| q | Reference or true class probability distribution |
| Lₕ(x) | Conditional observation density under history h |
| fπ(x) | Prior predictive observation density |
| Sπ | Positive historical prior support |
| s | Cardinality of the positive support |
| H(p) | Shannon entropy of probability vector p |
| H(H) | Entropy of the latent historical variable |
| H(H given X) | Conditional historical entropy |
| I(H; X) | Mutual information between history and observations |
| KL | Kullback-Leibler divergence |
| C | Observational equivalence class or class-valued variable |
| dₐᵦ | Pairwise Mahalanobis separation |
| Σ | Shared Gaussian measurement covariance |
| Φ | Standard Gaussian cumulative distribution function |
| Pe | Expected historical classification error |
| Llog | Logarithmic loss |
| LB | Multiclass Brier loss |
| Q | Random probability forecast vector |
| Y | Historical one-hot indicator vector |

The mathematical notation distinguishes the latent
historical random variable from the Shannon entropy
functional.

The entropy functional is denoted by

$$
\mathsf H.
$$

Natural logarithms are used throughout.

Information quantities calculated using natural
logarithms are measured in nats.

Division by the natural logarithm of two converts
nats into bits.

---

## 3. Fundamental Mathematical Assumptions

### Assumption 3.1 — Finite Historical Hypothesis Space

Let

$$
\mathcal H=\{H_1,\ldots,H_K\},\qquad K\geq1.
$$

The historical hypotheses are mutually exclusive
candidate labels within the specified model.

### Assumption 3.2 — Historical Prior Distribution

The historical prior satisfies

$$
\pi_h\geq0,\qquad\sum_{h=1}^{K}\pi_h=1.
$$

Define its positive support by

$$
S_\pi=\{h:\pi_h>0\}.
$$

The support cardinality is

$$
s=|S_\pi|.
$$

Since the prior is normalised,

$$
1\leq s\leq K.
$$

### Assumption 3.3 — Conditional Observation Laws

For each historical hypothesis, assume a conditional
observation probability law possessing density
L-h with respect to a common dominating measure.

Consequently,

$$
L_h(x)\geq0
$$

and

$$
\int L_h(x)\,dx=1.
$$

The integral notation may also represent integration
with respect to a suitable general dominating measure.

### Assumption 3.4 — Gaussian RBIA Model

For a fixed nonempty observation mask, the current
RBIA observation model is

$$
X_O\mid H=H_h\sim\mathcal N_{|O|}(m_{h,O},\Sigma_O).
$$

The shared covariance is diagonal:

$$
\Sigma_O=\mathrm{diag}(\sigma_j^2:j\in O).
$$

Every measurement standard deviation is finite
and strictly positive.

Consequently, every finite observation has a
strictly positive finite conditional likelihood.

### Assumption 3.5 — Correct Bayesian Posterior

The posterior is calculated using the same prior
and conditional laws that define the generative
joint probability distribution.

This assumption is essential for the population
calibration and expected information identities.

### Assumption 3.6 — Interpretation of Available Evidence

When observation availability is random, the symbol X
may represent the complete available evidence,
including the observation mask.

Information-theoretic identities remain valid when
the posterior is the correct conditional distribution
given that complete evidence.

Ignoring an informative missingness mechanism can
invalidate the interpretation of the calculated
posterior as the correct conditional distribution.

See [Missing-Data Marginalisation](08-missing-data.md).

---

## 4. Joint, Marginal and Posterior Probability Laws

The joint historical-observation density is

$$
f(h,x)=\pi_hL_h(x).
$$

The marginal observation density is

$$
f_\pi(x)=\sum_{h=1}^{K}\pi_hL_h(x).
$$

### Proposition 4.1 — Normalisation of the Predictive Density

$$
\int f_\pi(x)\,dx=1.
$$

### Proof

By finite linearity of integration,

$$
\int f_\pi(x)\,dx=\sum_h\pi_h\int L_h(x)\,dx.
$$

Each conditional density integrates to one.

Therefore,

$$
\int f_\pi(x)\,dx=\sum_h\pi_h=1.
$$

**Q.E.D.**

### Proposition 4.2 — Historical Posterior Distribution

Whenever the predictive density is positive,

$$
p_h(x)=\frac{\pi_hL_h(x)}{f_\pi(x)}.
$$

Under the nondegenerate Gaussian RBIA model,
the denominator is positive for every finite
available observation.

### Fundamental Identity

Multiplying the posterior by the predictive
density gives

$$
f_\pi(x)p_h(x)=\pi_hL_h(x).
$$

**Equation (1).**

This identity will be used throughout the
information-theoretic derivations.

---

## 5. Shannon Entropy

### Definition 5.1 — Entropy of a Finite Distribution

For a finite probability vector p, define its
Shannon entropy by

$$
\mathsf H(p)=-\sum_{h=1}^{K}p_h\log p_h.
$$

**Equation (2).**

Use the convention

$$
0\log0=0.
$$

### Justification of the Boundary Convention

For a positive real variable t,

$$
\lim_{t\to0^+}t\log t=0.
$$

To establish the limit, substitute

$$
t=e^{-u}.
$$

As t approaches zero, u approaches positive infinity.

Then

$$
t\log t=-ue^{-u}.
$$

The exponential denominator grows faster than
the linear numerator.

Consequently,

$$
\lim_{u\to\infty}(-ue^{-u})=0.
$$

Thus the entropy summand possesses a continuous
extension to zero.

### Definition 5.2 — Historical Prior Entropy

$$
\mathsf H(H)=\mathsf H(\pi)=-\sum_h\pi_h\log\pi_h.
$$

### Definition 5.3 — Realised Posterior Entropy

For a fixed observation x,

$$
\mathsf H(p(x))=-\sum_hp_h(x)\log p_h(x).
$$

This is the uncertainty remaining within the
candidate historical space after incorporating
that particular observation.

---

## 6. Nonnegativity of Entropy

### Theorem 6.1 — Entropy Lower Bound

For every finite probability distribution,

$$
\mathsf H(p)\geq0.
$$

### Proof

Every positive probability satisfies

$$
0<p_h\leq1.
$$

Therefore,

$$
\log p_h\leq0.
$$

Multiplying by negative p-h gives

$$
-p_h\log p_h\geq0.
$$

Zero coordinates contribute zero by convention.

Every entropy summand is therefore nonnegative.

Their sum is nonnegative.

**Q.E.D.**

### Theorem 6.2 — Zero Entropy Characterisation

$$
\mathsf H(p)=0
$$

if and only if p is a point-mass distribution.

### Proof

If p assigns probability one to one history
and zero to every other history, then every
entropy summand equals zero.

Conversely, suppose the entropy is zero.

Because all entropy summands are nonnegative,
every summand must equal zero.

For a positive coordinate,

$$
-p_h\log p_h=0
$$

requires

$$
\log p_h=0.
$$

Hence,

$$
p_h=1.
$$

Since the coordinates sum to one, all remaining
coordinates must equal zero.

Thus p is a point mass.

**Q.E.D.**

### Mathematical Interpretation

Zero entropy represents complete probability
concentration on a specified candidate history.

It does not establish that the selected candidate
is the actual historical configuration outside
the assumed model.

---

## 7. Kullback-Leibler Divergence

### Definition 7.1 — Relative Entropy

For finite probability distributions p and q,
define

$$
D_{\mathrm{KL}}(p\Vert q)=\sum_{h:p_h>0}p_h\log\frac{p_h}{q_h}.
$$

If a coordinate satisfies

$$
p_h>0,\qquad q_h=0,
$$

the divergence is defined to be positive infinity.

Coordinates for which p-h equals zero contribute
zero.

### Remark 7.1 — Directionality

In general,

$$
D_{\mathrm{KL}}(p\Vert q)\neq D_{\mathrm{KL}}(q\Vert p).
$$

Relative entropy is directional.

It must not generally be described as a metric.

---

## 8. Fundamental Logarithmic Inequality

### Lemma 8.1

For every positive real number t,

$$
\log t\leq t-1.
$$

Equality holds precisely when t equals one.

### Proof

Define

$$
g(t)=t-1-\log t.
$$

Its first derivative is

$$
g'(t)=1-\frac1t.
$$

Its second derivative is

$$
g''(t)=\frac1{t^2}>0.
$$

Therefore, g is strictly convex over the
positive real line.

Its unique stationary point satisfies

$$
1-\frac1t=0.
$$

Hence,

$$
t=1.
$$

At that point,

$$
g(1)=1-1-\log1=0.
$$

Strict convexity establishes that this is
the unique global minimum.

Consequently,

$$
g(t)\geq0.
$$

Rearranging gives

$$
\log t\leq t-1.
$$

**Q.E.D.**

---

## 9. Gibbs' Inequality

### Theorem 9.1 — Nonnegativity of Relative Entropy

For any finite probability distributions,

$$
D_{\mathrm{KL}}(p\Vert q)\geq0.
$$

**Equation (3).**

Equality holds if and only if

$$
p=q.
$$

### Proof

If q assigns zero probability to any positive
coordinate of p, the divergence is infinite
and therefore nonnegative.

Assume otherwise.

For every positive coordinate of p, apply
Lemma 8.1 with

$$
t=\frac{q_h}{p_h}.
$$

This gives

$$
\log\frac{q_h}{p_h}\leq\frac{q_h}{p_h}-1.
$$

Multiplying by negative p-h reverses the inequality:

$$
p_h\log\frac{p_h}{q_h}\geq p_h-q_h.
$$

Summing over the positive support of p gives

$$
D_{\mathrm{KL}}(p\Vert q)\geq\sum_{h:p_h>0}(p_h-q_h).
$$

Since p is normalised,

$$
D_{\mathrm{KL}}(p\Vert q)\geq1-\sum_{h:p_h>0}q_h.
$$

The sum on the right is at most one.

Therefore,

$$
D_{\mathrm{KL}}(p\Vert q)\geq0.
$$

For equality to hold, the logarithmic inequality
must be an equality for every positive coordinate
of p.

Consequently,

$$
q_h=p_h
$$

on that support.

Since these probabilities already sum to one,
q must equal zero outside the support.

Hence p equals q.

Conversely, substituting q equal to p gives

$$
D_{\mathrm{KL}}(p\Vert p)=\sum_hp_h\log1=0.
$$

**Q.E.D.**

### Corollary 9.1 — Strict Positivity for Distinct Distributions

If p and q are distinct and their relative
entropy is finite, then

$$
D_{\mathrm{KL}}(p\Vert q)>0.
$$

---

## 10. Maximum Entropy

### Theorem 10.1 — Finite-Space Entropy Upper Bound

For every probability distribution over K
candidate histories,

$$
\mathsf H(p)\leq\log K.
$$

**Equation (4).**

Equality holds precisely for the uniform distribution.

### Proof

Define the uniform distribution U by

$$
U_h=\frac1K.
$$

The relative entropy from p to U is

$$
D_{\mathrm{KL}}(p\Vert U)=\sum_{h:p_h>0}p_h\log\frac{p_h}{1/K}.
$$

Using logarithmic identities,

$$
D_{\mathrm{KL}}(p\Vert U)=\sum_hp_h\log p_h+\sum_hp_h\log K.
$$

The second sum equals log K because p is normalised.

Therefore,

$$
D_{\mathrm{KL}}(p\Vert U)=\log K-\mathsf H(p).
$$

By Gibbs' inequality,

$$
\log K-\mathsf H(p)\geq0.
$$

Consequently,

$$
\mathsf H(p)\leq\log K.
$$

Equality holds if and only if the relative entropy
equals zero.

By Theorem 9.1, this occurs precisely when p
equals U.

**Q.E.D.**

### Corollary 10.1 — Complete Entropy Bounds

$$
0\leq\mathsf H(p)\leq\log K.
$$

### Corollary 10.2 — Support-Adjusted Entropy Bound

If p possesses exactly s positive coordinates,

$$
\mathsf H(p)\leq\log s.
$$

### Proof

Restrict the distribution to its positive support.

The omitted zero coordinates contribute no entropy.

Apply Theorem 10.1 to the resulting s-coordinate
probability distribution.

**Q.E.D.**

### Corollary 10.3 — RBIA Posterior Entropy Bound

Under strictly positive Gaussian likelihoods,
posterior support equals prior support.

Therefore,

$$
\mathsf H(p(x))\leq\log|S_\pi|.
$$

---

## 11. Normalised Entropy and Effective Historical Uncertainty

### Definition 11.1 — Candidate-Normalised Entropy

For K greater than one, define

$$
\mathsf H_{\mathrm{norm}}(p)=\frac{\mathsf H(p)}{\log K}.
$$

### Proposition 11.1 — Normalised Entropy Bounds

$$
0\leq\mathsf H_{\mathrm{norm}}(p)\leq1.
$$

### Proof

Divide the entropy bounds by the strictly
positive quantity log K.

**Q.E.D.**

### Definition 11.2 — Support-Normalised Entropy

For a positive support containing s greater
than one histories, define

$$
\mathsf H_{\mathrm{support}}(p)=\frac{\mathsf H(p)}{\log s}.
$$

Candidate-normalised entropy measures uncertainty
relative to every supplied candidate.

Support-normalised entropy measures uncertainty
relative to the positively supported candidates.

These are different normalisation conventions.

### Boundary Case

For K equal to one, entropy is zero, but
candidate-normalised entropy would require division
by zero.

The ratio is therefore undefined unless an explicit
application convention is introduced.

The same issue applies to support-normalised
entropy when s equals one.

### Definition 11.3 — Effective Number of Historical Hypotheses

Define

$$
K_{\mathrm{eff}}(p)=e^{\mathsf H(p)}.
$$

This quantity is sometimes called entropy-based
perplexity or effective support size.

### Proposition 11.2 — Effective Support Bounds

$$
1\leq K_{\mathrm{eff}}(p)\leq s.
$$

### Proof

The support-adjusted entropy bounds are

$$
0\leq\mathsf H(p)\leq\log s.
$$

Exponentiation preserves these inequalities:

$$
1\leq e^{\mathsf H(p)}\leq s.
$$

**Q.E.D.**

### Mathematical Interpretation

A distribution with effective support size two
has the same Shannon entropy as a uniform
distribution over two histories.

It need not actually assign positive probability
to exactly two histories.

---

## 12. Entropy Concavity

### Theorem 12.1 — Concavity of Shannon Entropy

Let p and q be finite probability distributions.

For every mixing parameter t satisfying

$$
0\leq t\leq1,
$$

we have

$$
\mathsf H(tp+(1-t)q)\geq t\mathsf H(p)+(1-t)\mathsf H(q).
$$

### Proof

Define

$$
g(u)=-u\log u.
$$

For positive u, the second derivative is

$$
g''(u)=-\frac1u<0.
$$

Thus g is strictly concave on the positive
real line.

Its continuous extension to zero is strictly
concave on the nonnegative real line.

Consequently, for each coordinate,

$$
g(tp_h+(1-t)q_h)\geq tg(p_h)+(1-t)g(q_h).
$$

Summing over the historical coordinates gives

$$
\mathsf H(tp+(1-t)q)\geq t\mathsf H(p)+(1-t)\mathsf H(q).
$$

**Q.E.D.**

### Corollary 12.1 — Strict Concavity

If p differs from q and

$$
0<t<1,
$$

then

$$
\mathsf H(tp+(1-t)q)>t\mathsf H(p)+(1-t)\mathsf H(q).
$$

At least one probability coordinate differs
between the distributions, producing a strict
concavity inequality for that coordinate.

### Mathematical Interpretation

Combining distinct probability distributions
introduces uncertainty associated with not
knowing which component distribution generated
the historical state.

This concavity property is fundamental to
expected posterior entropy reduction.

---

## 13. Joint and Conditional Entropy

Consider two finite random variables U and V.

### Definition 13.1 — Joint Entropy

$$
\mathsf H(U,V)=-\sum_{u,v}P(U=u,V=v)\log P(U=u,V=v).
$$

### Definition 13.2 — Conditional Entropy

$$
\mathsf H(U\mid V)=\sum_vP(V=v)\mathsf H(U\mid V=v).
$$

Terms associated with zero-probability conditioning
events are omitted.

### Theorem 13.1 — Entropy Chain Rule

$$
\mathsf H(U,V)=\mathsf H(V)+\mathsf H(U\mid V).
$$

### Proof

For positive joint probability,

$$
P(U=u,V=v)=P(V=v)P(U=u\mid V=v).
$$

Taking logarithms gives

$$
\log P(U=u,V=v)=\log P(V=v)+\log P(U=u\mid V=v).
$$

Substituting into the joint entropy definition,

$$
\mathsf H(U,V)=-\sum_{u,v}P(u,v)\log P(v)-\sum_{u,v}P(u,v)\log P(u\mid v).
$$

The first sum equals the marginal entropy of V.

The second sum equals the conditional entropy
of U given V.

Consequently,

$$
\mathsf H(U,V)=\mathsf H(V)+\mathsf H(U\mid V).
$$

**Q.E.D.**

### Definition 13.3 — Conditional Historical Entropy

For a finite historical variable H and a potentially
continuous observation X, define

$$
\mathsf H(H\mid X)=\int f_\pi(x)\mathsf H(p(x))\,dx.
$$

Equivalently,

$$
\mathsf H(H\mid X)=\mathbb E_X[\mathsf H(p(X))].
$$

**Equation (5).**

### Remark 13.1 — Discrete Historical Entropy

Although the observation vector may be continuous,
the historical variable remains finite.

The conditional historical entropy is therefore
the expected entropy of a finite probability
distribution.

It must not be confused with the differential
entropy of the continuous measurement vector.

---

## 14. Posterior-to-Prior Relative Entropy

### Definition 14.1 — Realised Information Divergence

For a realised observation x, define

$$
G(x)=D_{\mathrm{KL}}(p(x)\Vert\pi).
$$

Explicitly,

$$
G(x)=\sum_{h:p_h(x)>0}p_h(x)\log\frac{p_h(x)}{\pi_h}.
$$

**Equation (6).**

This quantity is commonly interpreted as the
information gain or Bayesian surprise associated
with the realised posterior.

### Proposition 14.1 — Nonnegativity

$$
G(x)\geq0.
$$

### Proof

Apply Gibbs' inequality to the posterior and
prior probability distributions.

**Q.E.D.**

### Proposition 14.2 — Zero Information Divergence

$$
G(x)=0\iff p(x)=\pi.
$$

This follows directly from the equality condition
in Gibbs' inequality.

### Theorem 14.1 — Likelihood Representation

For an observation with positive predictive density,

$$
G(x)=\sum_{h:p_h(x)>0}p_h(x)\log L_h(x)-\log f_\pi(x).
$$

### Proof

Bayes' theorem gives

$$
\frac{p_h(x)}{\pi_h}=\frac{L_h(x)}{f_\pi(x)}
$$

for every positive posterior coordinate.

Taking logarithms,

$$
\log\frac{p_h(x)}{\pi_h}=\log L_h(x)-\log f_\pi(x).
$$

Multiply by the posterior probability and sum:

$$
G(x)=\sum_hp_h(x)\log L_h(x)-\sum_hp_h(x)\log f_\pi(x).
$$

The final logarithmic factor is independent
of the historical index.

Since the posterior sums to one,

$$
G(x)=\sum_hp_h(x)\log L_h(x)-\log f_\pi(x).
$$

The sums are restricted to positive posterior
coordinates wherever logarithms require it.

**Q.E.D.**

### Corollary 14.1 — Finite Posterior-to-Prior Divergence

Define the smallest positive prior probability by

$$
\pi_{\min}=\min_{h\in S_\pi}\pi_h.
$$

Then

$$
0\leq G(x)\leq-\log\pi_{\min}.
$$

### Proof

Rewrite the divergence as

$$
G(x)=\sum_hp_h(x)\log p_h(x)-\sum_hp_h(x)\log\pi_h.
$$

The first sum is nonpositive.

On the positive support,

$$
-\log\pi_h\leq-\log\pi_{\min}.
$$

Therefore,

$$
G(x)\leq-\sum_hp_h(x)\log\pi_h\leq-\log\pi_{\min}.
$$

**Q.E.D.**

### Remark 14.1 — Information Gain Is Not Necessarily Bounded by Log K

The realised posterior-to-prior divergence
can exceed log K when the prior is nonuniform.

The upper bound depends on the smallest positive
prior probability.

Expected information gain, by contrast, is
bounded by the prior entropy.

---

## 15. Pointwise Historical Information Density

### Definition 15.1 — Information Density

For a positively supported historical hypothesis
and observation with positive conditional density,
define

$$
i(h;x)=\log\frac{L_h(x)}{f_\pi(x)}.
$$

By Bayes' theorem,

$$
i(h;x)=\log\frac{p_h(x)}{\pi_h}.
$$

**Equation (7).**

### Proposition 15.1 — Interpretation of the Sign

If

$$
i(h;x)>0,
$$

then

$$
p_h(x)>\pi_h.
$$

If

$$
i(h;x)<0,
$$

then

$$
p_h(x)<\pi_h.
$$

If the information density is zero, the
historical probability remains unchanged.

### Proof

The natural logarithm is strictly increasing
and equals zero at one.

Therefore, the sign of the logarithmic probability
ratio determines whether the ratio is greater
than, smaller than or equal to one.

**Q.E.D.**

### Proposition 15.2 — Conditional Mean Information Density

$$
\mathbb E[i(H;X)\mid X=x]=G(x).
$$

### Proof

Conditional on X equal to x, the historical
variable has distribution p(x).

Therefore,

$$
\mathbb E[i(H;X)\mid X=x]=\sum_hp_h(x)\log\frac{p_h(x)}{\pi_h}.
$$

This is the posterior-to-prior relative entropy.

**Q.E.D.**

### Mathematical Interpretation

Information density associated with a particular
historical outcome can be negative.

Its posterior-weighted conditional mean remains
nonnegative by Gibbs' inequality.

These two quantities must not be confused.

---

## 16. Prior Predictive Posterior Averaging

### Theorem 16.1 — Mean Posterior Equals Prior

Under the correctly specified generative model,

$$
\mathbb E_X[p_h(X)]=\pi_h.
$$

**Equation (8).**

### Proof

By the fundamental identity,

$$
f_\pi(x)p_h(x)=\pi_hL_h(x).
$$

Integrating both sides gives

$$
\int f_\pi(x)p_h(x)\,dx=\pi_h\int L_h(x)\,dx.
$$

The conditional density integrates to one.

Consequently,

$$
\int f_\pi(x)p_h(x)\,dx=\pi_h.
$$

The left-hand side is the expected posterior
probability.

**Q.E.D.**

### Alternative Conditional Expectation Proof

Let

$$
Y_h=\mathbf{1}_{\{H=H_h\}}.
$$

Since the posterior is the correct conditional
probability,

$$
p_h(X)=\mathbb E[Y_h\mid X].
$$

The law of iterated expectation gives

$$
\mathbb E[p_h(X)]=\mathbb E[Y_h]=\pi_h.
$$

### Corollary 16.1 — Historical Quantity Averaging

For any finite real-valued historical quantity g,

$$
\mathbb E_X[\mathbb E[g(H)\mid X]]=\mathbb E_\pi[g(H)].
$$

This follows from linearity and the law of
iterated expectation.

### Mathematical Interpretation

Bayesian updating redistributes historical probability
according to individual observations.

Averaging the updated distributions over observations
generated by the same model recovers the original
prior distribution.

This is an internal probability-coherence property.

---

## 17. Mutual Information

### Definition 17.1 — Historical Mutual Information

Define the mutual information between H and X by

$$
I(H;X)=D_{\mathrm{KL}}(P_{H,X}\Vert P_H\otimes P_X).
$$

In density form,

$$
I(H;X)=\sum_{h:\pi_h>0}\int\pi_hL_h(x)\log\frac{\pi_hL_h(x)}{\pi_hf_\pi(x)}\,dx.
$$

Cancelling the positive prior coordinate gives

$$
I(H;X)=\sum_{h:\pi_h>0}\pi_h\int L_h(x)\log\frac{L_h(x)}{f_\pi(x)}\,dx.
$$

**Equation (9).**

### Theorem 17.1 — Nonnegativity of Mutual Information

$$
I(H;X)\geq0.
$$

### Proof

Mutual information is the relative entropy
between the joint historical-observation law
and the product of its marginals.

The integral form of Gibbs' inequality establishes
nonnegativity.

The integral inequality follows from the same
pointwise logarithmic inequality used in
Theorem 9.1, followed by integration instead
of finite summation.

**Q.E.D.**

### Theorem 17.2 — Independence Characterisation

$$
I(H;X)=0
$$

if and only if H and X are independent.

### Proof

Relative entropy vanishes precisely when its two
probability laws agree, up to null sets.

Therefore,

$$
I(H;X)=0\iff P_{H,X}=P_H\otimes P_X.
$$

The latter equality is exactly the definition
of independence.

**Q.E.D.**

### Corollary 17.1 — Conditional Likelihood Characterisation

Historical mutual information equals zero if
and only if

$$
L_h(x)=f_\pi(x)
$$

almost everywhere for every positively supported
history.

Equivalently, all positively supported histories
possess the same conditional observation law.

---

## 18. Expected Information Gain Identity

### Theorem 18.1 — Expected Posterior-to-Prior Divergence

Under the correctly specified generative model,

$$
\mathbb E_X[D_{\mathrm{KL}}(p(X)\Vert\pi)]=I(H;X).
$$

**Equation (10).**

### Proof

Expand the expectation:

$$
\mathbb E_X[D_{\mathrm{KL}}(p(X)\Vert\pi)]=\int f_\pi(x)\sum_{h:p_h(x)>0}p_h(x)\log\frac{p_h(x)}{\pi_h}\,dx.
$$

Use Bayes' theorem:

$$
\frac{p_h(x)}{\pi_h}=\frac{L_h(x)}{f_\pi(x)}.
$$

Also use the fundamental joint-density identity:

$$
f_\pi(x)p_h(x)=\pi_hL_h(x).
$$

Substituting gives

$$
\mathbb E_X[D_{\mathrm{KL}}(p(X)\Vert\pi)]=\sum_{h:\pi_h>0}\int\pi_hL_h(x)\log\frac{L_h(x)}{f_\pi(x)}\,dx.
$$

The right-hand side is precisely the mutual
information defined in Equation (9).

**Q.E.D.**

### Corollary 18.1 — Mean Information Density

$$
I(H;X)=\mathbb E_{H,X}[i(H;X)].
$$

### Mathematical Interpretation

The expected amount by which Bayesian observations
change the historical probability distribution
is quantified by mutual information when
information gain is measured using posterior-to-prior
relative entropy.

This expectation must be taken under the same
generative model used to construct the posterior.

---

## 19. Mutual Information as Expected Entropy Reduction

### Theorem 19.1 — Historical Entropy Identity

$$
I(H;X)=\mathsf H(\pi)-\mathbb E_X[\mathsf H(p(X))].
$$

**Equation (11).**

### Proof

By Theorem 18.1,

$$
I(H;X)=\mathbb E_X\left[\sum_hp_h(X)\log\frac{p_h(X)}{\pi_h}\right].
$$

Expand the logarithmic ratio:

$$
I(H;X)=\mathbb E_X\left[\sum_hp_h(X)\log p_h(X)\right]-\sum_{h:\pi_h>0}\mathbb E_X[p_h(X)]\log\pi_h.
$$

The first term is negative expected posterior
entropy:

$$
\mathbb E_X\left[\sum_hp_h(X)\log p_h(X)\right]=-\mathbb E_X[\mathsf H(p(X))].
$$

By Theorem 16.1,

$$
\mathbb E_X[p_h(X)]=\pi_h.
$$

Consequently,

$$
-\sum_h\mathbb E_X[p_h(X)]\log\pi_h=-\sum_h\pi_h\log\pi_h=\mathsf H(\pi).
$$

Combining the expressions establishes

$$
I(H;X)=\mathsf H(\pi)-\mathbb E_X[\mathsf H(p(X))].
$$

**Q.E.D.**

### Corollary 19.1 — Conditional Entropy Representation

$$
I(H;X)=\mathsf H(H)-\mathsf H(H\mid X).
$$

### Corollary 19.2 — Expected Posterior Entropy Cannot Exceed Prior Entropy

By nonnegativity of mutual information,

$$
\mathbb E_X[\mathsf H(p(X))]\leq\mathsf H(\pi).
$$

### Alternative Proof Using Jensen's Inequality

Shannon entropy is concave.

Consequently,

$$
\mathbb E_X[\mathsf H(p(X))]\leq\mathsf H(\mathbb E_X[p(X)]).
$$

Prior predictive averaging gives

$$
\mathbb E_X[p(X)]=\pi.
$$

Substitution yields

$$
\mathbb E_X[\mathsf H(p(X))]\leq\mathsf H(\pi).
$$

### Corollary 19.3 — Mutual Information Bounds

$$
0\leq I(H;X)\leq\mathsf H(\pi)\leq\log s\leq\log K.
$$

**Equation (12).**

The upper bound follows from nonnegativity
of conditional historical entropy.

### Corollary 19.4 — Exact Historical Recoverability

The equality

$$
I(H;X)=\mathsf H(\pi)
$$

holds precisely when

$$
\mathsf H(H\mid X)=0.
$$

This occurs precisely when the posterior is a
point mass almost surely.

In that situation, the historical state is
determined by the available observation with
probability one under the specified model.

---

## 20. Strict Information Limits Under Gaussian Measurement Noise

Assume at least two positively supported histories
and a fixed nonempty observation mask.

Every finite observation has strictly positive
likelihood under every candidate Gaussian
distribution.

### Theorem 20.1 — Strictly Positive Remaining Uncertainty

$$
\mathsf H(H\mid X_O)>0.
$$

### Proof

Positive likelihoods preserve positive prior support.

Consequently, every finite observation produces
at least two positive posterior coordinates.

The posterior therefore cannot be a point mass.

By Theorem 6.2,

$$
\mathsf H(p(x_O))>0
$$

for every finite observation.

Gaussian observations are finite almost surely.

The expected value of this strictly positive
bounded entropy is therefore strictly positive.

Hence,

$$
\mathsf H(H\mid X_O)>0.
$$

**Q.E.D.**

### Corollary 20.1 — Finite Gaussian Information Bound

For at least two positively supported histories,

$$
I(H;X_O)<\mathsf H(\pi).
$$

### Theorem 20.2 — Positive Information From Distinct Supported Means

Under shared nondegenerate Gaussian covariance,
mutual information is positive if and only if
at least two positively supported histories
have different observed mean vectors.

### Proof

By Corollary 17.1, mutual information is zero
precisely when all supported conditional
observation laws are identical.

Under shared Gaussian covariance, two such
laws are identical precisely when their means
are identical.

This equivalence was established in

[Structural Identifiability](09-identifiability.md).

The result follows.

**Q.E.D.**

### Combined Result

If at least two positively supported Gaussian
histories possess distinct observed means,

$$
0<I(H;X_O)<\mathsf H(\pi).
$$

Thus the observations contain genuine historical
information while retaining strictly positive
historical uncertainty.

---

## 21. Individual Observations Need Not Reduce Entropy

Expected entropy reduction does not imply that
every individual observation reduces entropy.

### Counterexample 21.1 — Increased Historical Uncertainty

Consider two historical hypotheses with prior

$$
\pi=(0.9,0.1)^\top.
$$

Suppose a realised observation produces the
likelihood ratio

$$
\frac{L_1(x)}{L_2(x)}=\frac19.
$$

The posterior odds are

$$
\frac{p_1(x)}{p_2(x)}=\frac{0.9}{0.1}\frac19=1.
$$

Consequently,

$$
p(x)=(0.5,0.5)^\top.
$$

The prior entropy is

$$
\mathsf H(\pi)=-0.9\log0.9-0.1\log0.1.
$$

The posterior entropy is

$$
\mathsf H(p(x))=\log2.
$$

By strict maximum entropy of the uniform
distribution,

$$
\mathsf H(p(x))>\mathsf H(\pi).
$$

Thus the particular observation increases
historical uncertainty.

### Gaussian Realisability

Consider scalar Gaussian histories with means

$$
m_1=0,\qquad m_2=1
$$

and shared standard deviation

$$
\sigma=1.
$$

Their log-likelihood ratio is

$$
\log\frac{L_1(x)}{L_2(x)}=\frac12-x.
$$

Choose

$$
x=\frac12+\log9.
$$

Then

$$
\log\frac{L_1(x)}{L_2(x)}=-\log9.
$$

This gives the required likelihood ratio.

By continuity, an open interval of nearby observations
also increases entropy relative to the prior.

That interval has positive Gaussian probability.

### Mathematical Interpretation

An observation can contradict a strong prior
preference without providing enough evidence to
establish a clear alternative.

The result may be increased posterior uncertainty.

This is consistent with Bayesian probability
and does not contradict expected entropy reduction.

---

## 22. Uniform Priors and Realised Entropy Reduction

### Theorem 22.1 — Uniform-Prior Information Identity

If the prior is uniform over s supported histories,
then

$$
D_{\mathrm{KL}}(p(x)\Vert\pi)=\log s-\mathsf H(p(x)).
$$

### Proof

Within the positive support,

$$
\pi_h=\frac1s.
$$

Substituting into relative entropy,

$$
D_{\mathrm{KL}}(p(x)\Vert\pi)=\sum_hp_h(x)\log\frac{p_h(x)}{1/s}.
$$

Expanding the logarithm,

$$
D_{\mathrm{KL}}(p(x)\Vert\pi)=\sum_hp_h(x)\log p_h(x)+\log s.
$$

The first sum equals negative posterior entropy.

Therefore,

$$
D_{\mathrm{KL}}(p(x)\Vert\pi)=\log s-\mathsf H(p(x)).
$$

**Q.E.D.**

### Corollary 22.1 — Pointwise Entropy Nonincrease Under Uniform Priors

Since the uniform prior maximises entropy,

$$
\mathsf H(p(x))\leq\mathsf H(\pi).
$$

This inequality holds for every observation.

### Remark 22.1 — Nonuniform Prior Case

For nonuniform priors, the realised entropy reduction

$$
\mathsf H(\pi)-\mathsf H(p(x))
$$

does not generally equal

$$
D_{\mathrm{KL}}(p(x)\Vert\pi).
$$

The former may be negative.

The latter is always nonnegative.

Their expectations coincide under the correctly
specified joint model.

---

## 23. Conditional Mutual Information

Consider two sources of available evidence X and Z.

### Definition 23.1 — Conditional Historical Mutual Information

Define

$$
I(H;Z\mid X)=\mathsf H(H\mid X)-\mathsf H(H\mid X,Z).
$$

### Theorem 23.1 — Conditional Information Gain Representation

$$
I(H;Z\mid X)=\mathbb E_{X,Z}\left[D_{\mathrm{KL}}(P(H\mid X,Z)\Vert P(H\mid X))\right].
$$

**Equation (13).**

### Proof

Write

$$
p_h(X,Z)=P(H=H_h\mid X,Z)
$$

and

$$
p_h(X)=P(H=H_h\mid X).
$$

By the law of iterated conditional expectation,

$$
\mathbb E[p_h(X,Z)\mid X]=p_h(X).
$$

Expand the expected relative entropy:

$$
\mathbb E_{X,Z}\left[\sum_hp_h(X,Z)\log\frac{p_h(X,Z)}{p_h(X)}\right].
$$

The first logarithmic term equals

$$
-\mathsf H(H\mid X,Z).
$$

For the second term, conditioning on X gives

$$
\mathbb E[p_h(X,Z)\log p_h(X)\mid X]=p_h(X)\log p_h(X)
$$

where positive coordinates are considered.

If p-h of X equals zero, the more detailed
posterior coordinate is also zero almost surely
conditional on X.

Therefore, the second logarithmic contribution
equals

$$
\mathsf H(H\mid X).
$$

Combining both contributions yields

$$
I(H;Z\mid X)=\mathsf H(H\mid X)-\mathsf H(H\mid X,Z).
$$

**Q.E.D.**

### Corollary 23.1 — Nonnegativity

$$
I(H;Z\mid X)\geq0.
$$

### Corollary 23.2 — Additional Evidence Reduces Expected Conditional Entropy

$$
\mathsf H(H\mid X,Z)\leq\mathsf H(H\mid X).
$$

### Corollary 23.3 — Conditionally Uninformative Evidence

$$
I(H;Z\mid X)=0
$$

if and only if the additional evidence does not
change the conditional historical distribution,
almost surely:

$$
P(H\mid X,Z)=P(H\mid X).
$$

This is equivalent to conditional independence
of H and Z given X.

---

## 24. Mutual Information Chain Rule

### Theorem 24.1 — Two-Source Information Chain Rule

$$
I(H;X,Z)=I(H;X)+I(H;Z\mid X).
$$

**Equation (14).**

### Proof

By the entropy representation,

$$
I(H;X,Z)=\mathsf H(H)-\mathsf H(H\mid X,Z).
$$

Add and subtract the conditional entropy given X:

$$
I(H;X,Z)=\mathsf H(H)-\mathsf H(H\mid X)+\mathsf H(H\mid X)-\mathsf H(H\mid X,Z).
$$

The first difference is

$$
I(H;X).
$$

The second difference is

$$
I(H;Z\mid X).
$$

Therefore,

$$
I(H;X,Z)=I(H;X)+I(H;Z\mid X).
$$

**Q.E.D.**

### Corollary 24.1 — Multiple Evidence Sources

For observations X-1 through X-n,

$$
I(H;X_1,\ldots,X_n)=\sum_{i=1}^{n}I(H;X_i\mid X_1,\ldots,X_{i-1}).
$$

For the first term, the conditioning sequence
is empty.

### Proof

Apply the two-source chain rule repeatedly.

**Q.E.D.**

### Remark 24.1 — Information Is Not Generally Additive Without Conditioning

In general,

$$
I(H;X_1,\ldots,X_n)\neq\sum_{i=1}^{n}I(H;X_i).
$$

Different measurements may contain redundant
historical information.

The conditional terms in the chain rule account
for information already available from earlier
observations.

---

## 25. Data-Processing Inequality

Suppose Z is generated from X through a
transformation or statistical channel.

Assume the Markov relationship

$$
H\longrightarrow X\longrightarrow Z.
$$

This means that Z is conditionally independent
of H given X.

### Theorem 25.1 — Historical Data-Processing Inequality

$$
I(H;Z)\leq I(H;X).
$$

**Equation (15).**

### Proof

The mutual information chain rule gives

$$
I(H;X,Z)=I(H;X)+I(H;Z\mid X).
$$

By conditional independence,

$$
I(H;Z\mid X)=0.
$$

Consequently,

$$
I(H;X,Z)=I(H;X).
$$

Applying the chain rule in the opposite order,

$$
I(H;X,Z)=I(H;Z)+I(H;X\mid Z).
$$

Equating both expressions gives

$$
I(H;X)=I(H;Z)+I(H;X\mid Z).
$$

Since conditional mutual information is
nonnegative,

$$
I(H;Z)\leq I(H;X).
$$

**Q.E.D.**

### Corollary 25.1 — Equality Condition

Under the stated Markov relationship,

$$
I(H;Z)=I(H;X)
$$

if and only if

$$
I(H;X\mid Z)=0.
$$

Thus the transformation preserves all historical
information precisely when the remaining details
of X provide no further information about H
after conditioning on Z.

### Mathematical Interpretation

Processing observations cannot manufacture new
historical information when the processing uses
only those observations and independent randomness.

A transformation can preserve existing information
or discard part of it.

It cannot exceed the information contained in
its original input.

---

## 26. Posterior Probabilities as an Information-Preserving Statistic

Let

$$
P=p(X)
$$

denote the random vector of correctly calculated
posterior historical probabilities.

### Theorem 26.1 — Posterior Information Sufficiency

$$
I(H;P)=I(H;X).
$$

### Proof

Since P is a deterministic function of X,

$$
H\longrightarrow X\longrightarrow P
$$

forms a Markov chain.

By the law of iterated conditional expectation,

$$
P(H=H_h\mid P)=\mathbb E[P(H=H_h\mid X)\mid P].
$$

The conditional probability inside the expectation
is p-h of X.

Because this coordinate is itself a component
of P,

$$
P(H=H_h\mid P)=P_h.
$$

Thus conditioning on P produces the same
historical probability vector as conditioning
on the complete observation X.

Consequently,

$$
\mathsf H(H\mid P)=\mathbb E[\mathsf H(P)].
$$

Also,

$$
\mathsf H(H\mid X)=\mathbb E[\mathsf H(P)].
$$

Hence,

$$
\mathsf H(H\mid P)=\mathsf H(H\mid X).
$$

Subtracting both sides from prior entropy gives

$$
I(H;P)=I(H;X).
$$

**Q.E.D.**

### Remark 26.1 — Model-Specific Sufficiency

The exact posterior preserves information about
the finite latent historical variable under
the specified probability model.

It need not preserve information about:

- Alternative candidate spaces.
- Unknown physical parameters.
- Model misspecification.
- Other scientific quantities not represented by H.

Finite-precision rounding of the posterior may
also discard information present in its exact
mathematical representation.

### Corollary 26.1 — MAP Compression

If

$$
\widehat H=\mathrm{MAP}(P)
$$

is a deterministic maximum-posterior decision with
a specified tie-breaking rule, then

$$
I(H;\widehat H)\leq I(H;P)=I(H;X).
$$

A single historical label cannot generally preserve
all information represented by a complete
posterior probability distribution.

---

## 27. Information Loss From Feature Removal

Consider two fixed observed-feature sets satisfying

$$
O_1\subseteq O_2.
$$

The smaller observation vector is a deterministic
projection of the larger observation vector.

### Theorem 27.1 — Information Monotonicity Under Feature Inclusion

$$
I(H;X_{O_1})\leq I(H;X_{O_2}).
$$

### Proof

The smaller feature vector can be obtained
from the larger feature vector through coordinate
projection.

Therefore,

$$
H\longrightarrow X_{O_2}\longrightarrow X_{O_1}
$$

is a Markov chain.

Applying the data-processing inequality gives
the stated result.

**Q.E.D.**

### Corollary 27.1 — Expected Entropy Monotonicity

$$
\mathsf H(H\mid X_{O_2})\leq\mathsf H(H\mid X_{O_1}).
$$

### Corollary 27.2 — Exact Additional Feature Information

Let

$$
A=O_2\setminus O_1.
$$

Then

$$
I(H;X_{O_2})-I(H;X_{O_1})=I(H;X_A\mid X_{O_1}).
$$

### Remark 27.1 — Redundant Features

Adding a feature does not necessarily supply
strictly positive historical information.

If the feature is conditionally independent
of H given the existing observed features,
its additional conditional mutual information
equals zero.

### Remark 27.2 — Realised Versus Expected Uncertainty

Although additional features cannot increase
expected conditional historical entropy, a
particular realised additional measurement may
increase posterior entropy.

The monotonicity theorem is an expected
information statement.

---

## 28. Information Under Random Missingness

Let R denote a random observation-availability mask.

The complete available evidence is

$$
Z=(R,X_R).
$$

### Theorem 28.1 — Missingness Information Decomposition

$$
I(H;R,X_R)=I(H;R)+I(H;X_R\mid R).
$$

### Proof

Apply the mutual information chain rule to
the mask R and its associated observed values.

**Q.E.D.**

### Corollary 28.1 — Independent Missingness

Suppose the observation mask is independent
of both the latent history and complete
measurement vector.

Then

$$
I(H;R)=0.
$$

Consequently,

$$
I(H;R,X_R)=I(H;X_R\mid R).
$$

### Theorem 28.2 — Mask-Averaged Historical Information

Under the stated independent missingness mechanism,

$$
I(H;R,X_R)=\sum_OP(R=O)I(H;X_O).
$$

### Proof

Conditional mutual information averages the
mutual information associated with each
conditioning state.

Independence of the mask from H and X
ensures that conditioning on a realised mask
does not change the historical prior or
the complete conditional measurement laws.

Therefore, the conditional information associated
with a mask O is the ordinary information
between H and the fixed coordinate vector X-O.

Averaging over mask probabilities establishes
the result.

**Q.E.D.**

### Corollary 28.2 — Complete-Measurement Upper Bound

$$
I(H;R,X_R)\leq I(H;X).
$$

Each fixed-mask information quantity is at most
the complete-measurement information.

Their probability-weighted average therefore
satisfies the same upper bound.

### Corollary 28.3 — Complete Missingness

If every feature is unavailable and the mask
contains no historical information, then

$$
I(H;R,X_R)=0.
$$

The posterior equals the prior and

$$
\mathsf H(H\mid R,X_R)=\mathsf H(\pi).
$$

### Remark 28.1 — Informative Observation Masks

If missingness depends on history, the mask
itself may contain historical information.

In that case,

$$
I(H;R)>0
$$

is possible.

A measurement-only likelihood that omits this
dependence does not necessarily represent the
correct complete-evidence posterior.

---

## 29. Observational Equivalence and Information

Let C denote the equivalence class containing
the latent historical hypothesis.

The equivalence classes are constructed using
equality of the available conditional observation
laws.

See [Structural Identifiability](09-identifiability.md).

### Definition 29.1 — Equivalence-Class Prior Mass

For each equivalence class C-c,

$$
\Pi_c=\sum_{h:H_h\in C_c}\pi_h.
$$

### Definition 29.2 — Internal Class Distribution

For a class with positive prior mass, define

$$
\pi_{h\mid c}=\frac{\pi_h}{\Pi_c}
$$

for histories belonging to that class.

### Theorem 29.1 — Conditional Independence Within Equivalence Classes

$$
H\longrightarrow C\longrightarrow X
$$

forms a Markov chain.

### Proof

Every historical hypothesis within the same
equivalence class possesses the same conditional
observation law.

Consequently, after the equivalence class is
specified, the conditional observation law no
longer depends on the individual historical
label within that class.

Therefore, H and X are conditionally independent
given C.

This is precisely the stated Markov property.

**Q.E.D.**

### Theorem 29.2 — All Observable Historical Information Is Class Information

$$
I(H;X)=I(C;X).
$$

**Equation (16).**

### Proof

Because C is a deterministic function of H,
the data-processing inequality gives

$$
I(C;X)\leq I(H;X).
$$

Conversely, Theorem 29.1 establishes the
Markov chain

$$
H\longrightarrow C\longrightarrow X.
$$

The data-processing inequality applied to this
chain gives

$$
I(H;X)\leq I(C;X).
$$

Both inequalities together establish equality.

**Q.E.D.**

### Mathematical Interpretation

The available measurements contain information
about which observable equivalence class generated
them.

They contain no additional information
distinguishing members of the same class.

---

## 30. Irreducible Historical Entropy

### Theorem 30.1 — Historical Entropy Decomposition

Because C is determined by H,

$$
\mathsf H(H)=\mathsf H(C)+\mathsf H(H\mid C).
$$

### Proof

The joint entropy satisfies

$$
\mathsf H(H,C)=\mathsf H(H)+\mathsf H(C\mid H).
$$

Since C is a deterministic function of H,

$$
\mathsf H(C\mid H)=0.
$$

Therefore,

$$
\mathsf H(H,C)=\mathsf H(H).
$$

Applying the entropy chain rule in the
opposite order gives

$$
\mathsf H(H,C)=\mathsf H(C)+\mathsf H(H\mid C).
$$

Equating the two expressions establishes
the result.

**Q.E.D.**

### Theorem 30.2 — Exact Remaining Uncertainty Decomposition

$$
\mathsf H(H\mid X)=\mathsf H(C\mid X)+\mathsf H(H\mid C).
$$

**Equation (17).**

### Proof

By Theorem 19.1,

$$
\mathsf H(H\mid X)=\mathsf H(H)-I(H;X).
$$

Using Theorem 30.1,

$$
\mathsf H(H)=\mathsf H(C)+\mathsf H(H\mid C).
$$

Using Theorem 29.2,

$$
I(H;X)=I(C;X).
$$

Substitution gives

$$
\mathsf H(H\mid X)=\mathsf H(C)+\mathsf H(H\mid C)-I(C;X).
$$

The class entropy identity gives

$$
\mathsf H(C)-I(C;X)=\mathsf H(C\mid X).
$$

Therefore,

$$
\mathsf H(H\mid X)=\mathsf H(C\mid X)+\mathsf H(H\mid C).
$$

**Q.E.D.**

### Corollary 30.1 — Irreducible Entropy Lower Bound

Since conditional class entropy is nonnegative,

$$
\mathsf H(H\mid X)\geq\mathsf H(H\mid C).
$$

### Corollary 30.2 — Structural Information Upper Bound

$$
I(H;X)\leq\mathsf H(C).
$$

### Corollary 30.3 — Explicit Irreducible Entropy

$$
\mathsf H(H\mid C)=\sum_{c:\Pi_c>0}\Pi_c\mathsf H(\pi_{\cdot\mid c}).
$$

Equivalently,

$$
\mathsf H(H\mid C)=-\sum_{c:\Pi_c>0}\sum_{h\in C_c}\pi_h\log\frac{\pi_h}{\Pi_c}.
$$

Zero-probability terms are interpreted using
the standard entropy convention.

### Corollary 30.4 — Uniform Historical Priors

Suppose the prior is uniform over all K
historical hypotheses.

Let each equivalence class have cardinality r-c.

Then

$$
\Pi_c=\frac{r_c}{K}.
$$

The internal distribution is uniform over
the r-c members of the class.

Consequently,

$$
\mathsf H(H\mid C)=\sum_c\frac{r_c}{K}\log r_c.
$$

**Equation (18).**

### Mathematical Interpretation

Historical uncertainty contains two components:

1. Uncertainty about which observable equivalence
   class generated the measurements.

2. Uncertainty about the individual history
   within that equivalence class.

The second component cannot be removed through
repeated observations governed by the same
observationally equivalent probability laws.

---

## 31. Worked Structural Information Limit

Consider four historical hypotheses with equal
prior probabilities:

$$
\pi=(1/4,1/4,1/4,1/4)^\top.
$$

Suppose they form two observational equivalence
classes:

$$
C_1=\{H_1,H_2\}
$$

and

$$
C_2=\{H_3,H_4\}.
$$

### 31.1 — Original Historical Entropy

$$
\mathsf H(H)=\log4.
$$

### 31.2 — Equivalence-Class Entropy

Both classes have prior probability one-half.

Therefore,

$$
\mathsf H(C)=\log2.
$$

### 31.3 — Internal Historical Entropy

Each equivalence class contains two equally
probable histories.

Consequently,

$$
\mathsf H(H\mid C)=\frac12\log2+\frac12\log2=\log2.
$$

### 31.4 — Maximum Observable Historical Information

By Corollary 30.2,

$$
I(H;X)\leq\log2.
$$

Measured in bits,

$$
\frac{I(H;X)}{\log2}\leq1.
$$

### 31.5 — Minimum Remaining Historical Uncertainty

$$
\mathsf H(H\mid X)\geq\log2.
$$

Thus at least one bit of historical uncertainty
remains even if the observable class becomes
perfectly known.

### Conclusion

The prior contains two bits of historical
uncertainty.

The observation model can resolve at most one
bit because the remaining bit represents
structurally invisible distinctions.

This is an information-theoretic expression
of historical non-identifiability.

---

## 32. Pairwise Gaussian Information Bounds

Under the shared Gaussian covariance model,
define the pairwise squared Mahalanobis separation

$$
d_{hg,O}^2=(m_{h,O}-m_{g,O})^\top\Sigma_O^{-1}(m_{h,O}-m_{g,O}).
$$

The pairwise Gaussian relative entropy is

$$
D_{\mathrm{KL}}(L_h\Vert L_g)=\frac12d_{hg,O}^2.
$$

This was derived in

[Practical Distinguishability](10-distinguishability.md).

### Theorem 32.1 — Mixture Relative Entropy Upper Bound

For each positively supported history,

$$
D_{\mathrm{KL}}(L_h\Vert f_\pi)\leq\sum_g\pi_gD_{\mathrm{KL}}(L_h\Vert L_g).
$$

### Proof

The predictive density is

$$
f_\pi(x)=\sum_g\pi_gL_g(x).
$$

The function negative logarithm is convex.

Therefore, Jensen's inequality gives

$$
-\log\left(\sum_g\pi_gL_g(x)\right)\leq-\sum_g\pi_g\log L_g(x).
$$

Add log L-h to both sides:

$$
\log\frac{L_h(x)}{f_\pi(x)}\leq\sum_g\pi_g\log\frac{L_h(x)}{L_g(x)}.
$$

Multiply by the nonnegative density L-h
and integrate.

The left-hand side becomes the divergence
from L-h to the predictive mixture.

The right-hand side becomes the weighted
sum of pairwise divergences.

**Q.E.D.**

### Theorem 32.2 — Pairwise Gaussian Mutual Information Upper Bound

$$
I(H;X_O)\leq\frac12\sum_{h,g}\pi_h\pi_gd_{hg,O}^2.
$$

**Equation (19).**

### Proof

Mutual information satisfies

$$
I(H;X_O)=\sum_h\pi_hD_{\mathrm{KL}}(L_h\Vert f_\pi).
$$

Applying Theorem 32.1 yields

$$
I(H;X_O)\leq\sum_{h,g}\pi_h\pi_gD_{\mathrm{KL}}(L_h\Vert L_g).
$$

Substitute the shared-covariance Gaussian
relative entropy identity:

$$
D_{\mathrm{KL}}(L_h\Vert L_g)=\frac12d_{hg,O}^2.
$$

Therefore,

$$
I(H;X_O)\leq\frac12\sum_{h,g}\pi_h\pi_gd_{hg,O}^2.
$$

**Q.E.D.**

### Corollary 32.1 — Binary Historical Information Bound

For two histories with prior probabilities
alpha and beta,

$$
I(H;X_O)\leq\alpha\beta d_{ab,O}^2.
$$

### Proof

The diagonal pairwise distances equal zero.

The two off-diagonal distances are equal.

Consequently,

$$
\frac12\sum_{h,g}\pi_h\pi_gd_{hg,O}^2=\frac12(2\alpha\beta d_{ab,O}^2).
$$

Simplifying establishes the result.

**Q.E.D.**

### Remark 32.1 — Information Saturation

The pairwise separation bound may exceed
the historical prior entropy.

A valid combined upper bound is

$$
I(H;X_O)\leq\min\left\{\mathsf H(\pi),\frac12\sum_{h,g}\pi_h\pi_gd_{hg,O}^2\right\}.
$$

The pairwise expression is an upper bound.

It is not an exact formula for mutual information
of a general Gaussian mixture.

---

## 33. Historical Mean Covariance and Information

Define the prior-weighted mean of the candidate
historical means by

$$
\bar m_O=\sum_h\pi_hm_{h,O}.
$$

Define the covariance of historical expected
observations by

$$
C_m=\sum_h\pi_h(m_{h,O}-\bar m_O)(m_{h,O}-\bar m_O)^\top.
$$

### Theorem 33.1 — Pairwise Separation Covariance Identity

$$
\frac12\sum_{h,g}\pi_h\pi_gd_{hg,O}^2=\mathrm{tr}(\Sigma_O^{-1}C_m).
$$

### Proof

Let M and M-prime be independent random
historical mean vectors drawn according to
the prior distribution.

Then

$$
\mathbb E[M]=\mathbb E[M']=\bar m_O.
$$

Their covariances both equal C-m.

Independence gives

$$
\mathbb E[(M-M')(M-M')^\top]=2C_m.
$$

The expected squared Mahalanobis separation is

$$
\mathbb E[(M-M')^\top\Sigma_O^{-1}(M-M')]=\sum_{h,g}\pi_h\pi_gd_{hg,O}^2.
$$

Using the trace identity for a quadratic form,

$$
\mathbb E[(M-M')^\top\Sigma_O^{-1}(M-M')]=\mathrm{tr}\left(\Sigma_O^{-1}\mathbb E[(M-M')(M-M')^\top]\right).
$$

Substituting the covariance expression gives

$$
\sum_{h,g}\pi_h\pi_gd_{hg,O}^2=2\mathrm{tr}(\Sigma_O^{-1}C_m).
$$

Dividing by two establishes the identity.

**Q.E.D.**

### Corollary 33.1 — Noise-Weighted Historical Variation Bound

$$
I(H;X_O)\leq\mathrm{tr}(\Sigma_O^{-1}C_m).
$$

Under diagonal covariance,

$$
I(H;X_O)\leq\sum_{j\in O}\frac{\mathrm{Var}_\pi(m_{Hj})}{\sigma_j^2}.
$$

### Mathematical Interpretation

Historical information is constrained by the
variation in historical expected observations
relative to the measurement noise.

If every supported history has the same
expected value on every observed feature,
the historical mean covariance is zero
and the information bound becomes zero.

---

## 34. Gaussian Maximum-Entropy Information Bound

This section establishes a stronger covariance-based
upper bound for the shared Gaussian observation model.

Let

$$
d=|O|\geq1.
$$

Define the differential entropy of a continuous
density f by

$$
h_{\mathrm{diff}}(f)=-\int f(x)\log f(x)\,dx.
$$

Differential entropy is distinct from the finite
historical Shannon entropy.

### Lemma 34.1 — Gaussian Maximum Differential Entropy

Let Z be a continuous random vector with
finite mean, positive-definite covariance V
and finite differential entropy.

Then

$$
h_{\mathrm{diff}}(Z)\leq\frac12\log\left((2\pi e)^d\det V\right).
$$

Equality holds precisely when Z has the
Gaussian distribution with that mean and covariance.

### Proof

Let g be the Gaussian density with the same
mean and covariance as Z.

The logarithm of g is a constant minus a
quadratic form.

Because Z and g have the same first and
second moments,

$$
\mathbb E_Z[\log g(Z)]=\mathbb E_g[\log g(Z)].
$$

Relative entropy satisfies

$$
D_{\mathrm{KL}}(f_Z\Vert g)=-h_{\mathrm{diff}}(Z)-\mathbb E_Z[\log g(Z)].
$$

Using equality of the expected Gaussian
log densities,

$$
D_{\mathrm{KL}}(f_Z\Vert g)=h_{\mathrm{diff}}(g)-h_{\mathrm{diff}}(Z).
$$

By Gibbs' inequality,

$$
h_{\mathrm{diff}}(Z)\leq h_{\mathrm{diff}}(g).
$$

For a Gaussian vector,

$$
h_{\mathrm{diff}}(g)=\frac12\log\left((2\pi e)^d\det V\right).
$$

This follows by integrating its log density
and using the fact that the expected
noise-standardised quadratic form equals d.

Equality holds precisely when the relative
entropy vanishes, which requires f-Z to
equal g almost everywhere.

**Q.E.D.**

### Theorem 34.1 — Gaussian Covariance Information Bound

For the shared-covariance Gaussian historical model,

$$
I(H;X_O)\leq\frac12\log\det\left(I+\Sigma_O^{-1/2}C_m\Sigma_O^{-1/2}\right).
$$

**Equation (20).**

### Proof

The law of total covariance gives

$$
\mathrm{Cov}(X_O)=\mathbb E[\mathrm{Cov}(X_O\mid H)]+\mathrm{Cov}(\mathbb E[X_O\mid H]).
$$

The conditional covariance is shared:

$$
\mathbb E[\mathrm{Cov}(X_O\mid H)]=\Sigma_O.
$$

The covariance of the conditional mean is C-m.

Therefore,

$$
\mathrm{Cov}(X_O)=\Sigma_O+C_m.
$$

Mutual information may be expressed as

$$
I(H;X_O)=h_{\mathrm{diff}}(X_O)-h_{\mathrm{diff}}(X_O\mid H).
$$

This identity follows directly by expanding
the conditional-to-marginal log-density ratio.

Every conditional Gaussian distribution has
the same covariance.

Consequently,

$$
h_{\mathrm{diff}}(X_O\mid H)=\frac12\log\left((2\pi e)^d\det\Sigma_O\right).
$$

By Lemma 34.1,

$$
h_{\mathrm{diff}}(X_O)\leq\frac12\log\left((2\pi e)^d\det(\Sigma_O+C_m)\right).
$$

The finite Gaussian mixture has finite covariance
and finite differential entropy, so the lemma
applies.

Subtracting the conditional differential entropy
gives

$$
I(H;X_O)\leq\frac12\log\frac{\det(\Sigma_O+C_m)}{\det\Sigma_O}.
$$

Factor the total covariance as

$$
\Sigma_O+C_m=\Sigma_O^{1/2}(I+\Sigma_O^{-1/2}C_m\Sigma_O^{-1/2})\Sigma_O^{1/2}.
$$

Taking determinants,

$$
\det(\Sigma_O+C_m)=\det\Sigma_O\det(I+\Sigma_O^{-1/2}C_m\Sigma_O^{-1/2}).
$$

Substitution establishes the claimed bound.

**Q.E.D.**

### Corollary 34.1 — Spectral Information Bound

Let the eigenvalues of

$$
A=\Sigma_O^{-1/2}C_m\Sigma_O^{-1/2}
$$

be

$$
\lambda_1,\ldots,\lambda_d\geq0.
$$

Then

$$
I(H;X_O)\leq\frac12\sum_{j=1}^{d}\log(1+\lambda_j).
$$

### Corollary 34.2 — Trace Refinement

Using

$$
\log(1+\lambda_j)\leq\lambda_j,
$$

we obtain

$$
I(H;X_O)\leq\frac12\mathrm{tr}(\Sigma_O^{-1}C_m).
$$

This improves the pairwise-divergence trace
bound from Section 33 by a factor of two.

### Corollary 34.3 — Binary Gaussian Bound

For two histories,

$$
C_m=\alpha\beta\Delta\Delta^\top,
$$

where

$$
\Delta=m_{a,O}-m_{b,O}.
$$

The whitened historical covariance has at most
one nonzero eigenvalue, equal to

$$
\alpha\beta d_{ab,O}^2.
$$

Therefore,

$$
I(H;X_O)\leq\frac12\log(1+\alpha\beta d_{ab,O}^2).
$$

### Combined Historical Information Bound

$$
I(H;X_O)\leq\min\left\{\mathsf H(C),\frac12\log\det(I+\Sigma_O^{-1/2}C_m\Sigma_O^{-1/2})\right\}.
$$

The first term captures structural historical
ambiguity.

The second captures noise-weighted historical
variation.

Neither expression should generally be
treated as the exact Gaussian mixture
mutual information.

---

## 35. Increasing Gaussian Measurement Noise

Consider two shared Gaussian measurement systems
with the same historical means.

Let the first covariance be Sigma-one and
the second covariance be Sigma-two.

Assume

$$
\Sigma_2-\Sigma_1\succeq0.
$$

### Theorem 35.1 — Information Cannot Increase Under Additional Independent Gaussian Noise

$$
I(H;X_2)\leq I(H;X_1).
$$

### Proof

Let

$$
X_1=m_H+\varepsilon_1,
$$

where the conditional measurement noise is
Gaussian with covariance Sigma-one and independent
of H.

Construct independent Gaussian noise eta with
zero mean and covariance

$$
\Sigma_2-\Sigma_1.
$$

Define

$$
X_2=X_1+\eta.
$$

Conditional on H, the resulting random vector
has mean m-H.

Its covariance is

$$
\Sigma_1+(\Sigma_2-\Sigma_1)=\Sigma_2.
$$

Thus X-two possesses the required second
measurement law.

Because the added noise is independent,
we have the Markov relationship

$$
H\longrightarrow X_1\longrightarrow X_2.
$$

Applying the data-processing inequality gives

$$
I(H;X_2)\leq I(H;X_1).
$$

**Q.E.D.**

### Corollary 35.1 — Common Noise Scaling

Increasing all measurement standard deviations
by a common factor greater than one cannot
increase historical mutual information.

### Remark 35.1 — Meaning of the Result

The theorem concerns expected information under
the two specified observation models.

It does not establish a pointwise ordering
between posterior entropy values calculated
from different realised noisy measurements.

---

## 36. Repeated Observations of One Shared History

**Status: Derived theoretical analysis; repeated
evidence pooling is not a public RBIA operation.**

Suppose observations

$$
X_1,\ldots,X_n
$$

are conditionally independent and identically
distributed given one latent historical
hypothesis H.

Define

$$
\mathcal F_n=\sigma(X_1,\ldots,X_n).
$$

The posterior after n observations is

$$
p_h^{(n)}=P(H=H_h\mid\mathcal F_n).
$$

### Theorem 36.1 — Posterior Martingale Property

$$
\mathbb E[p_h^{(n+1)}\mid\mathcal F_n]=p_h^{(n)}.
$$

### Proof

By conditional probability,

$$
p_h^{(n+1)}=\mathbb E[\mathbf{1}_{\{H=H_h\}}\mid\mathcal F_{n+1}].
$$

Since

$$
\mathcal F_n\subseteq\mathcal F_{n+1},
$$

the tower property gives

$$
\mathbb E[p_h^{(n+1)}\mid\mathcal F_n]=\mathbb E[\mathbf{1}_{\{H=H_h\}}\mid\mathcal F_n].
$$

The final expression equals p-h after n
observations.

**Q.E.D.**

### Theorem 36.2 — Posterior Entropy Supermartingale

$$
\mathbb E[\mathsf H(p^{(n+1)})\mid\mathcal F_n]\leq\mathsf H(p^{(n)}).
$$

### Proof

Shannon entropy is concave.

Conditional Jensen's inequality gives

$$
\mathbb E[\mathsf H(p^{(n+1)})\mid\mathcal F_n]\leq\mathsf H(\mathbb E[p^{(n+1)}\mid\mathcal F_n]).
$$

By Theorem 36.1,

$$
\mathbb E[p^{(n+1)}\mid\mathcal F_n]=p^{(n)}.
$$

Substituting proves the result.

**Q.E.D.**

### Corollary 36.1 — Expected Entropy Decreases With Observation Count

$$
\mathbb E[\mathsf H(p^{(n+1)})]\leq\mathbb E[\mathsf H(p^{(n)})].
$$

### Corollary 36.2 — Monotone Bounded Information Accumulation

Define

$$
I_n=I(H;X_1,\ldots,X_n).
$$

Then

$$
0\leq I_n\leq I_{n+1}\leq\mathsf H(\pi).
$$

Therefore, the information sequence converges
to a finite limit.

### Remark 36.1 — Conditional Independence Is Not Required for the Martingale Identity

The martingale and entropy-supermartingale
properties hold for coherent Bayesian
conditioning on nested information sets.

Conditional independence is required for
the particular repeated Gaussian likelihood
construction and consistency results considered
here, not for the tower property itself.

---

## 37. Asymptotic Historical Information and Equivalence Classes

Assume the finite Gaussian candidate model
is correctly specified.

Suppose repeated observations concern the same
latent history and are conditionally independent
with a fixed observation model.

The posterior consistency theorem in

[Structural Identifiability](09-identifiability.md)

establishes that the posterior concentrates
on the true observational equivalence class.

Within that class, the posterior probabilities
converge to the normalised internal prior.

### Theorem 37.1 — Limiting Conditional Historical Entropy

$$
\lim_{n\to\infty}\mathsf H(H\mid X_1,\ldots,X_n)=\mathsf H(H\mid C).
$$

### Proof

Let C-star denote the true equivalence class.

The limiting posterior satisfies

$$
p_h^{(n)}\longrightarrow\frac{\pi_h}{\Pi_{C^\ast}}
$$

for histories in C-star.

For histories outside C-star,

$$
p_h^{(n)}\longrightarrow0.
$$

The Shannon entropy functional is continuous
on the finite probability simplex.

Consequently,

$$
\mathsf H(p^{(n)})\longrightarrow\mathsf H(\pi_{\cdot\mid C^\ast})
$$

almost surely.

Every posterior entropy is bounded by log K.

Therefore, the dominated convergence theorem
permits taking expectations:

$$
\lim_{n\to\infty}\mathbb E[\mathsf H(p^{(n)})]=\mathbb E[\mathsf H(\pi_{\cdot\mid C^\ast})].
$$

Averaging over the true class distribution gives

$$
\mathbb E[\mathsf H(\pi_{\cdot\mid C^\ast})]=\sum_c\Pi_c\mathsf H(\pi_{\cdot\mid c}).
$$

The right-hand side is

$$
\mathsf H(H\mid C).
$$

This establishes the result.

**Q.E.D.**

### Theorem 37.2 — Limiting Historical Mutual Information

$$
\lim_{n\to\infty}I(H;X_1,\ldots,X_n)=\mathsf H(C).
$$

**Equation (21).**

### Proof

By the mutual information entropy identity,

$$
I(H;X_1,\ldots,X_n)=\mathsf H(H)-\mathsf H(H\mid X_1,\ldots,X_n).
$$

Applying Theorem 37.1 gives

$$
\lim_{n\to\infty}I(H;X_1,\ldots,X_n)=\mathsf H(H)-\mathsf H(H\mid C).
$$

The historical entropy decomposition establishes

$$
\mathsf H(H)-\mathsf H(H\mid C)=\mathsf H(C).
$$

Thus the limiting mutual information equals
the entropy of the observable equivalence
class variable.

**Q.E.D.**

### Corollary 37.1 — Fully Identifiable Supported Model

If each observational equivalence class
contains exactly one positively supported
history, then

$$
\mathsf H(H\mid C)=0.
$$

Consequently,

$$
I_n\longrightarrow\mathsf H(H).
$$

### Corollary 37.2 — Non-Identifiable Supported Model

If a positive-prior equivalence class contains
multiple positively supported histories, then

$$
\mathsf H(H\mid C)>0.
$$

Therefore,

$$
\lim_{n\to\infty}I_n<\mathsf H(H).
$$

Unlimited correctly modelled observations
cannot resolve every historical distinction.

### Remark 37.1 — Independent Entity Rows

These repeated-evidence results concern one
shared latent historical variable.

Ordinary RBIA input rows are evaluated as
separate entities.

Their posterior distributions must not be
automatically pooled as repeated evidence
about one shared history.

---

## 38. Information-Theoretic Classification Limits

Let

$$
\widehat H=\delta(X)
$$

be any measurable classifier returning one
candidate historical label.

Define the historical classification error by

$$
P_e=P(\widehat H\neq H).
$$

### Definition 38.1 — Binary Entropy Function

For a probability t, define

$$
h_2(t)=-t\log t-(1-t)\log(1-t).
$$

The same zero-log-zero convention applies
at both endpoints.

Despite the subscript 2, this expression
uses natural logarithms and is measured in nats.

### Definition 38.2 — Classification Error Indicator

Define

$$
E=\mathbf{1}_{\{\widehat H\neq H\}}.
$$

Then E is Bernoulli with success probability P-e.

Consequently,

$$
\mathsf H(E)=h_2(P_e).
$$

---

## 39. Fano's Inequality

### Theorem 39.1 — Finite Historical Fano Inequality

For K at least two,

$$
\mathsf H(H\mid X)\leq h_2(P_e)+P_e\log(K-1).
$$

**Equation (22).**

### Proof

The error indicator E is determined by H and X,
because the classifier is a deterministic
function of X.

Therefore,

$$
\mathsf H(E\mid H,X)=0.
$$

Applying the conditional entropy chain rule,

$$
\mathsf H(H,E\mid X)=\mathsf H(H\mid X)+\mathsf H(E\mid H,X).
$$

Thus,

$$
\mathsf H(H,E\mid X)=\mathsf H(H\mid X).
$$

Applying the chain rule in the other order,

$$
\mathsf H(H,E\mid X)=\mathsf H(E\mid X)+\mathsf H(H\mid E,X).
$$

Consequently,

$$
\mathsf H(H\mid X)=\mathsf H(E\mid X)+\mathsf H(H\mid E,X).
$$

Conditioning cannot increase expected entropy:

$$
\mathsf H(E\mid X)\leq\mathsf H(E)=h_2(P_e).
$$

When E equals zero, the true history equals
the classifier's selected history.

Hence,

$$
\mathsf H(H\mid E=0,X)=0.
$$

When E equals one, the true history must
belong to one of the remaining K minus one
candidate labels.

The finite-space entropy bound therefore gives

$$
\mathsf H(H\mid E=1,X)\leq\log(K-1).
$$

Averaging over the error indicator,

$$
\mathsf H(H\mid E,X)\leq P_e\log(K-1).
$$

Combining the two bounds establishes

$$
\mathsf H(H\mid X)\leq h_2(P_e)+P_e\log(K-1).
$$

**Q.E.D.**

### Corollary 39.1 — Mutual Information Form

Using

$$
\mathsf H(H\mid X)=\mathsf H(\pi)-I(H;X),
$$

Fano's inequality becomes

$$
\mathsf H(\pi)-I(H;X)\leq h_2(P_e)+P_e\log(K-1).
$$

### Corollary 39.2 — Simplified Multiclass Error Lower Bound

Since binary entropy is at most log two,

$$
\mathsf H(\pi)-I(H;X)\leq\log2+P_e\log(K-1).
$$

For K greater than two,

$$
P_e\geq\max\left\{0,\frac{\mathsf H(\pi)-I(H;X)-\log2}{\log(K-1)}\right\}.
$$

### Corollary 39.3 — Uniform-Prior Fano Bound

Under uniform priors,

$$
\mathsf H(\pi)=\log K.
$$

A commonly used weaker form is

$$
P_e\geq1-\frac{I(H;X)+\log2}{\log K}.
$$

### Proof

Use

$$
\log(K-1)\leq\log K
$$

in the preceding Fano inequality.

Then rearrange.

The resulting lower bound may be negative,
in which case the universal lower bound
of zero is stronger.

**Q.E.D.**

### Remark 39.1 — Binary Case

For K equal to two,

$$
\log(K-1)=0.
$$

Fano's original inequality remains valid:

$$
\mathsf H(H\mid X)\leq h_2(P_e).
$$

The simplified expression dividing by log
of K minus one must not be used in this case.

For a Bayes-optimal binary classifier,
the error lies between zero and one-half.

On that interval, binary entropy is increasing,
so the inequality can be inverted using the
appropriate inverse branch.

### Mathematical Interpretation

Reliable historical classification requires
sufficient information to reduce the initial
historical uncertainty.

Fano's inequality establishes a general
information-theoretic limitation that applies
independently of the classification algorithm.

---

## 40. Information Requirements for Target Historical Accuracy

Suppose a classifier must achieve expected
historical error no greater than epsilon.

Assume

$$
0\leq\varepsilon\leq1-\frac1K.
$$

### Theorem 40.1 — Necessary Information Requirement

If

$$
P_e\leq\varepsilon,
$$

then

$$
I(H;X)\geq\mathsf H(\pi)-h_2(\varepsilon)-\varepsilon\log(K-1).
$$

**Equation (23).**

### Proof

Fano's inequality gives

$$
I(H;X)\geq\mathsf H(\pi)-h_2(P_e)-P_e\log(K-1).
$$

Define

$$
g(t)=h_2(t)+t\log(K-1).
$$

For interior t,

$$
g'(t)=\log\frac{(1-t)(K-1)}{t}.
$$

This derivative is nonnegative whenever

$$
t\leq1-\frac1K.
$$

Therefore, g is nondecreasing over the
specified error interval.

Since P-e is at most epsilon,

$$
g(P_e)\leq g(\varepsilon).
$$

Substituting into Fano's inequality establishes
the required information lower bound.

**Q.E.D.**

### Corollary 40.1 — Impossibility From Structural Information Limits

If the maximum information available through
the observation model satisfies

$$
\mathsf H(C)<\mathsf H(\pi)-h_2(\varepsilon)-\varepsilon\log(K-1),
$$

then the target historical error cannot be
achieved under that model.

### Proof

The structural information theorem gives

$$
I(H;X)\leq\mathsf H(C).
$$

The target error requirement gives

$$
I(H;X)\geq\mathsf H(\pi)-h_2(\varepsilon)-\varepsilon\log(K-1).
$$

Under the stated strict inequality, these
two conditions are incompatible.

**Q.E.D.**

### Remark 40.1 — Necessary Versus Sufficient Conditions

The information requirement is necessary.

Meeting the required mutual information bound
does not by itself guarantee that the target
classification error is achievable.

Fano's inequality is a general limitation,
not an exact multiclass error formula.

---

## 41. Posterior Entropy and Maximum Historical Probability

Let

$$
p_{\max}=\max_hp_h.
$$

### Theorem 41.1 — Entropy Lower Bound Through Maximum Probability

$$
\mathsf H(p)\geq-\log p_{\max}.
$$

### Proof

For every positive probability coordinate,

$$
p_h\leq p_{\max}.
$$

Therefore,

$$
-\log p_h\geq-\log p_{\max}.
$$

Multiply by p-h and sum:

$$
-\sum_hp_h\log p_h\geq-\log p_{\max}\sum_hp_h.
$$

Since the distribution is normalised,

$$
\mathsf H(p)\geq-\log p_{\max}.
$$

**Q.E.D.**

### Corollary 41.1 — Maximum Probability Lower Bound

$$
p_{\max}\geq e^{-\mathsf H(p)}.
$$

### Corollary 41.2 — Conditional MAP Error Upper Bound

The conditional zero-one loss of a MAP
decision is

$$
e_{\mathrm{MAP}}(p)=1-p_{\max}.
$$

Therefore,

$$
e_{\mathrm{MAP}}(p)\leq1-e^{-\mathsf H(p)}.
$$

### Corollary 41.3 — Expected MAP Error Upper Bound

Let R-star denote the model-relative minimum
expected historical classification error.

Then

$$
R^\ast\leq1-e^{-\mathsf H(H\mid X)}.
$$

### Proof

Taking expectations of the conditional error
bound gives

$$
R^\ast\leq1-\mathbb E[e^{-\mathsf H(p(X))}].
$$

The function

$$
g(t)=e^{-t}
$$

is convex.

Jensen's inequality therefore establishes

$$
\mathbb E[e^{-\mathsf H(p(X))}]\geq e^{-\mathbb E[\mathsf H(p(X))]}.
$$

By the definition of conditional historical
entropy,

$$
\mathbb E[\mathsf H(p(X))]=\mathsf H(H\mid X).
$$

Substitution proves the result.

**Q.E.D.**

### Remark 41.1 — Entropy and Classification Error Are Different

Entropy measures uncertainty across the entire
historical probability distribution.

MAP classification error depends only on the
largest posterior probability.

Two distributions may have the same MAP
probability but different entropies.

---

## 42. Conditional Historical Calibration

Let

$$
Y_h=\mathbf{1}_{\{H=H_h\}}
$$

be the indicator of the true historical class.

The exact Bayesian posterior is

$$
p_h(X)=\mathbb E[Y_h\mid X].
$$

### Theorem 42.1 — Full-Vector Conditional Calibration

Under the correctly specified generative model,

$$
\mathbb E[Y_h\mid p(X)]=p_h(X).
$$

**Equation (24).**

### Proof

The posterior vector is a measurable function
of the available evidence X.

Consequently, the sigma-algebra generated by
the posterior is contained in the sigma-algebra
generated by X.

By the law of iterated conditional expectation,

$$
\mathbb E[Y_h\mid p(X)]=\mathbb E[\mathbb E[Y_h\mid X]\mid p(X)].
$$

The inner conditional expectation is

$$
\mathbb E[Y_h\mid X]=p_h(X).
$$

Therefore,

$$
\mathbb E[Y_h\mid p(X)]=\mathbb E[p_h(X)\mid p(X)].
$$

Because p-h of X is measurable with respect
to the complete posterior vector,

$$
\mathbb E[p_h(X)\mid p(X)]=p_h(X).
$$

This proves the calibration identity.

**Q.E.D.**

### Corollary 42.1 — Classwise Calibration

$$
\mathbb E[Y_h\mid p_h(X)]=p_h(X).
$$

### Proof

Apply the tower property to Theorem 42.1
and condition only on the h-th posterior
coordinate.

**Q.E.D.**

### Mathematical Interpretation

Among model-generated cases receiving a particular
historical probability, the conditional frequency
of the corresponding historical class equals
that probability.

This is a population probability identity.

It is not a statement that every finite
sample must exhibit exact observed frequencies.

---

## 43. Calibration of Historical Events and MAP Confidence

Let C be any subset of candidate historical
hypotheses.

Define its posterior probability by

$$
p_C(X)=\sum_{h\in C}p_h(X).
$$

### Theorem 43.1 — Historical Event Calibration

$$
\mathbb E[\mathbf{1}_{\{H\in C\}}\mid p_C(X)]=p_C(X).
$$

### Proof

The event indicator satisfies

$$
\mathbf{1}_{\{H\in C\}}=\sum_{h\in C}Y_h.
$$

Taking conditional expectation given X,

$$
\mathbb E[\mathbf{1}_{\{H\in C\}}\mid X]=\sum_{h\in C}p_h(X)=p_C(X).
$$

Condition again on p-C of X and apply
the tower property.

**Q.E.D.**

### Definition 43.1 — MAP Confidence

Let

$$
\widehat h(X)\in\mathrm{argmax}_hp_h(X)
$$

be a measurable MAP selection using a
specified deterministic tie-breaking rule.

Define its confidence by

$$
c(X)=\max_hp_h(X).
$$

### Theorem 43.2 — MAP Confidence Calibration

$$
\mathbb E[\mathbf{1}_{\{H=H_{\widehat h(X)}\}}\mid c(X)]=c(X).
$$

### Proof

Conditional on X, the selected history
is fixed.

Its probability of being correct is

$$
P(H=H_{\widehat h(X)}\mid X)=p_{\widehat h(X)}(X).
$$

By the MAP definition,

$$
p_{\widehat h(X)}(X)=c(X).
$$

Applying the law of iterated expectation
conditional on c gives

$$
\mathbb E[\mathbf{1}_{\{H=H_{\widehat h(X)}\}}\mid c(X)]=c(X).
$$

**Q.E.D.**

### Remark 43.1 — Model Calibration Versus Empirical Calibration

These theorems require that the supplied posterior
be the true conditional probability distribution
under the relevant generative law.

An externally misspecified historical model
may produce probabilities that are not
empirically calibrated.

Internal Bayesian normalisation alone does not
establish external calibration.

---

## 44. Calibration Does Not Establish Historical Informativeness

Consider a forecast that ignores every observation
and always returns the true historical prior:

$$
Q(X)=\pi.
$$

### Proposition 44.1 — Constant Prior Forecast Calibration

$$
\mathbb E[Y_h\mid Q]=Q_h.
$$

### Proof

The forecast Q is constant.

Conditioning on it provides no additional
information.

Therefore,

$$
\mathbb E[Y_h\mid Q]=\mathbb E[Y_h]=\pi_h.
$$

Since

$$
Q_h=\pi_h,
$$

the forecast is calibrated.

**Q.E.D.**

### Proposition 44.2 — Zero Forecast Information

Because Q is constant,

$$
I(H;Q)=0.
$$

### Mathematical Interpretation

A forecast can be perfectly calibrated while
containing no observation-specific historical
information.

Calibration must therefore be distinguished from:

- Discriminatory power.
- Information gain.
- Posterior concentration.
- Historical resolution.
- Structural identifiability.

A scientifically useful probability forecast
should be assessed using multiple complementary
properties rather than calibration alone.

---

## 45. Proper Historical Scoring Rules

Let q represent the true conditional historical
probability distribution.

Let p represent a reported probability forecast.

A scoring rule is interpreted here as a loss
function, so lower scores are preferable.

### Definition 45.1 — Expected Scoring Loss

For a scoring loss S,

$$
R_q(p)=\sum_hq_hS(p,h).
$$

### Definition 45.2 — Proper Scoring Rule

A scoring rule is proper if

$$
R_q(q)\leq R_q(p)
$$

for every valid forecast p and true
distribution q.

### Definition 45.3 — Strictly Proper Scoring Rule

A scoring rule is strictly proper if equality
is possible only when

$$
p=q.
$$

### Mathematical Interpretation

A strictly proper scoring rule rewards the
reporting of the true conditional probability
distribution in expectation.

It discourages systematic overstatement or
understatement of historical confidence under
the assumed scoring objective.

---

## 46. Logarithmic Scoring Rule

### Definition 46.1 — Logarithmic Loss

For a realised true history H-h, define

$$
\mathcal L_{\log}(p,h)=-\log p_h.
$$

If the true history is assigned zero forecast
probability, the loss is positive infinity.

### Theorem 46.1 — Expected Logarithmic Loss Decomposition

$$
\mathbb E_q[\mathcal L_{\log}(p,H)]=\mathsf H(q)+D_{\mathrm{KL}}(q\Vert p).
$$

**Equation (25).**

### Proof

By definition,

$$
\mathbb E_q[\mathcal L_{\log}(p,H)]=-\sum_{h:q_h>0}q_h\log p_h.
$$

Add and subtract the true-distribution logarithmic
term:

$$
-\sum_hq_h\log p_h=-\sum_hq_h\log q_h+\sum_hq_h\log\frac{q_h}{p_h}.
$$

The first sum equals Shannon entropy.

The second equals relative entropy.

Consequently,

$$
\mathbb E_q[\mathcal L_{\log}(p,H)]=\mathsf H(q)+D_{\mathrm{KL}}(q\Vert p).
$$

If p assigns zero probability to any true
positive coordinate, both the expected
logarithmic loss and the divergence are
infinite.

The identity remains valid in the extended
real sense.

**Q.E.D.**

### Theorem 46.2 — Strict Propriety of Logarithmic Loss

The expected logarithmic loss is uniquely
minimised by

$$
p=q.
$$

### Proof

By Gibbs' inequality,

$$
D_{\mathrm{KL}}(q\Vert p)\geq0.
$$

The entropy of q is independent of the
reported forecast p.

Therefore, expected loss is minimised precisely
when the divergence vanishes.

This occurs if and only if p equals q.

**Q.E.D.**

### Corollary 46.1 — Minimum Expected Logarithmic Loss

$$
\min_p\mathbb E_q[\mathcal L_{\log}(p,H)]=\mathsf H(q).
$$

### Corollary 46.2 — Logarithmic Scoring Regret

$$
R_q(p)-R_q(q)=D_{\mathrm{KL}}(q\Vert p).
$$

Thus relative entropy measures the excess
expected logarithmic loss caused by using
an incorrect probability forecast.

---

## 47. Bayesian Posterior Optimality Under Logarithmic Loss

Let Q(X) be any measurable probability
forecast based on the available observation.

Let p(X) be the correct Bayesian posterior.

### Theorem 47.1 — Minimum Population Logarithmic Risk

$$
\mathbb E[-\log Q_H(X)]=\mathsf H(H\mid X)+\mathbb E_X[D_{\mathrm{KL}}(p(X)\Vert Q(X))].
$$

### Proof

Condition on X.

The true historical class distribution is
p(X).

Apply Theorem 46.1 with

$$
q=p(X)
$$

and reported forecast Q(X).

This gives

$$
\mathbb E[-\log Q_H(X)\mid X]=\mathsf H(p(X))+D_{\mathrm{KL}}(p(X)\Vert Q(X)).
$$

Taking expectations over X yields

$$
\mathbb E[-\log Q_H(X)]=\mathbb E[\mathsf H(p(X))]+\mathbb E_X[D_{\mathrm{KL}}(p(X)\Vert Q(X))].
$$

The first expectation equals conditional
historical entropy.

**Q.E.D.**

### Corollary 47.1 — Bayesian Forecast Optimality

The exact posterior uniquely minimises expected
logarithmic loss among observation-based
probability forecasts, up to observation
events of probability zero.

### Corollary 47.2 — Prior-Only Forecast Risk

For the constant forecast

$$
Q(X)=\pi,
$$

the expected logarithmic loss is

$$
\mathbb E[-\log\pi_H]=\mathsf H(\pi).
$$

### Theorem 47.2 — Mutual Information Equals Expected Log-Loss Improvement

$$
\mathsf H(\pi)-\mathsf H(H\mid X)=I(H;X).
$$

Equivalently,

$$
\mathbb E[-\log\pi_H]-\mathbb E[-\log p_H(X)]=I(H;X).
$$

**Equation (26).**

### Mathematical Interpretation

Mutual information is precisely the expected
improvement in optimal logarithmic prediction
loss obtained by using the observations
instead of the prior alone.

This connects information theory directly
to probabilistic historical prediction.

---

## 48. Multiclass Brier Score

### Definition 48.1 — Historical Indicator Vector

For true historical class h, define

$$
e_h=(\mathbf{1}_{\{g=h\}})_{g=1}^{K}.
$$

This vector contains one at the true historical
coordinate and zero elsewhere.

### Definition 48.2 — Multiclass Brier Loss

$$
\mathcal L_B(p,h)=\sum_{g=1}^{K}(p_g-\mathbf{1}_{\{g=h\}})^2.
$$

Equivalently,

$$
\mathcal L_B(p,h)=\|p-e_h\|_2^2.
$$

**Equation (27).**

### Remark 48.1 — Normalisation Convention

This document uses the unnormalised sum over
all K class coordinates.

Some software and references divide by the
number of classes or use only one coordinate
in binary classification.

Those conventions produce differently scaled
numerical scores.

---

## 49. Brier Score Bounds

### Theorem 49.1 — Universal Brier Loss Range

For every valid probability forecast and
realised historical class,

$$
0\leq\mathcal L_B(p,h)\leq2.
$$

### Proof

The score is a sum of squared real numbers,
so it is nonnegative.

Expand the squared Euclidean distance:

$$
\|p-e_h\|_2^2=\|p\|_2^2+\|e_h\|_2^2-2p^\top e_h.
$$

Since

$$
\|e_h\|_2^2=1
$$

and

$$
p^\top e_h=p_h,
$$

we obtain

$$
\mathcal L_B(p,h)=\|p\|_2^2+1-2p_h.
$$

Every probability coordinate is at most one,
so

$$
p_g^2\leq p_g.
$$

Summing gives

$$
\|p\|_2^2\leq1.
$$

Also,

$$
p_h\geq0.
$$

Consequently,

$$
\mathcal L_B(p,h)\leq1+1=2.
$$

**Q.E.D.**

### Corollary 49.1 — Perfect Forecast

$$
\mathcal L_B(p,h)=0
$$

if and only if

$$
p=e_h.
$$

### Corollary 49.2 — Maximally Incorrect Forecast

For K at least two, the upper bound of two
is attained when all forecast probability is
assigned to one incorrect history.

### Boundary Case

For K equal to one, every valid forecast
assigns probability one to the only candidate.

The Brier loss is always zero.

---

## 50. Expected Brier Loss and Strict Propriety

### Theorem 50.1 — Brier Loss Decomposition

If the true historical class distribution is q,

$$
\mathbb E_q[\mathcal L_B(p,H)]=\|p-q\|_2^2+1-\|q\|_2^2.
$$

**Equation (28).**

### Proof

From the expanded Brier loss,

$$
\mathcal L_B(p,h)=\|p\|_2^2+1-2p_h.
$$

Taking expectation under q,

$$
\mathbb E_q[\mathcal L_B(p,H)]=\|p\|_2^2+1-2\sum_hq_hp_h.
$$

Recognise the inner product:

$$
\mathbb E_q[\mathcal L_B(p,H)]=\|p\|_2^2+1-2p^\top q.
$$

Add and subtract the squared norm of q:

$$
\mathbb E_q[\mathcal L_B(p,H)]=\|p\|_2^2-2p^\top q+\|q\|_2^2+1-\|q\|_2^2.
$$

The first three terms form the squared
Euclidean distance:

$$
\|p-q\|_2^2=\|p\|_2^2-2p^\top q+\|q\|_2^2.
$$

Therefore,

$$
\mathbb E_q[\mathcal L_B(p,H)]=\|p-q\|_2^2+1-\|q\|_2^2.
$$

**Q.E.D.**

### Theorem 50.2 — Strict Propriety of Brier Loss

The expected Brier loss is uniquely minimised by

$$
p=q.
$$

### Proof

The term

$$
1-\|q\|_2^2
$$

does not depend on the reported forecast p.

The remaining squared distance is nonnegative
and equals zero precisely when p equals q.

Thus the true probability forecast is the
unique minimiser.

**Q.E.D.**

### Corollary 50.1 — Minimum Expected Brier Loss

$$
\min_p\mathbb E_q[\mathcal L_B(p,H)]=1-\|q\|_2^2.
$$

### Corollary 50.2 — Brier Scoring Regret

$$
R_q(p)-R_q(q)=\|p-q\|_2^2.
$$

### Relationship to Logarithmic Scoring

Logarithmic scoring regret is relative entropy.

Brier scoring regret is squared Euclidean
probability distance.

Both scoring rules are strictly proper,
but they penalise forecast errors differently.

---

## 51. Bayesian Posterior Optimality Under Brier Loss

Let

$$
Y=(Y_1,\ldots,Y_K)^\top
$$

be the one-hot historical indicator vector.

The exact posterior satisfies

$$
p(X)=\mathbb E[Y\mid X].
$$

Let Q(X) be any measurable probability
forecast based on X.

### Theorem 51.1 — Population Brier Risk Decomposition

$$
\mathbb E[\|Q(X)-Y\|_2^2]=\mathbb E[\|Q(X)-p(X)\|_2^2]+\mathbb E[1-\|p(X)\|_2^2].
$$

### Proof

Condition on X.

The true conditional class distribution is p(X).

Applying Theorem 50.1 gives

$$
\mathbb E[\|Q(X)-Y\|_2^2\mid X]=\|Q(X)-p(X)\|_2^2+1-\|p(X)\|_2^2.
$$

Taking expectations proves the result.

**Q.E.D.**

### Alternative Orthogonality Proof

Write

$$
Q-Y=(Q-p)+(p-Y).
$$

Expanding the squared norm gives

$$
\|Q-Y\|_2^2=\|Q-p\|_2^2+\|p-Y\|_2^2+2(Q-p)^\top(p-Y).
$$

Because Q and p are measurable functions
of X,

$$
\mathbb E[(Q-p)^\top(p-Y)\mid X]=(Q-p)^\top\mathbb E[p-Y\mid X].
$$

The conditional mean satisfies

$$
\mathbb E[p-Y\mid X]=0.
$$

Therefore, the expected cross term vanishes.

This establishes the orthogonal decomposition.

### Corollary 51.1 — Bayesian Brier Optimality

The correct posterior minimises expected
Brier loss among all forecasts based
on the available observation.

The minimiser is unique up to observation
events of probability zero.

---

## 52. Brier Uncertainty, Resolution and Reliability

Consider an arbitrary random probability forecast Q.

Define its calibrated conditional class distribution by

$$
r(Q)=\mathbb E[Y\mid Q].
$$

Let the marginal historical distribution be

$$
\pi=\mathbb E[Y].
$$

### Definition 52.1 — Uncertainty

$$
\mathrm{UNC}=1-\|\pi\|_2^2.
$$

### Definition 52.2 — Resolution

$$
\mathrm{RES}=\mathbb E[\|r(Q)-\pi\|_2^2].
$$

### Definition 52.3 — Reliability Error

$$
\mathrm{REL}=\mathbb E[\|Q-r(Q)\|_2^2].
$$

### Theorem 52.1 — Multiclass Brier Decomposition

$$
\mathbb E[\|Q-Y\|_2^2]=\mathrm{UNC}-\mathrm{RES}+\mathrm{REL}.
$$

**Equation (29).**

### Proof

Conditioning on Q and applying the expected
Brier decomposition gives

$$
\mathbb E[\|Q-Y\|_2^2]=\mathbb E[\|Q-r(Q)\|_2^2]+1-\mathbb E[\|r(Q)\|_2^2].
$$

The first term is reliability error.

By the tower property,

$$
\mathbb E[r(Q)]=\pi.
$$

Expand the resolution quantity:

$$
\mathbb E[\|r(Q)-\pi\|_2^2]=\mathbb E[\|r(Q)\|_2^2]-2\pi^\top\mathbb E[r(Q)]+\|\pi\|_2^2.
$$

Substitute the mean identity:

$$
\mathrm{RES}=\mathbb E[\|r(Q)\|_2^2]-\|\pi\|_2^2.
$$

Consequently,

$$
\mathbb E[\|r(Q)\|_2^2]=\mathrm{RES}+\|\pi\|_2^2.
$$

Returning to the expected Brier loss,

$$
\mathbb E[\|Q-Y\|_2^2]=\mathrm{REL}+1-\mathrm{RES}-\|\pi\|_2^2.
$$

Recognising the uncertainty term establishes

$$
\mathbb E[\|Q-Y\|_2^2]=\mathrm{UNC}-\mathrm{RES}+\mathrm{REL}.
$$

**Q.E.D.**

### Mathematical Interpretation

Uncertainty represents the intrinsic variability
of the historical class distribution.

Resolution measures how strongly the conditional
historical probabilities associated with forecasts
depart from the marginal prior.

Reliability error measures disagreement between
reported probabilities and the actual
conditional class frequencies associated
with those forecasts.

### Corollary 52.1 — Correct Bayesian Posterior

For

$$
Q=p(X),
$$

conditional calibration gives

$$
r(Q)=Q.
$$

Therefore,

$$
\mathrm{REL}=0.
$$

The expected Brier loss becomes

$$
\mathbb E[\|p(X)-Y\|_2^2]=\mathrm{UNC}-\mathrm{RES}.
$$

### Corollary 52.2 — Prior-Only Forecast

For the constant forecast

$$
Q=\pi,
$$

we have

$$
\mathrm{REL}=0,\qquad\mathrm{RES}=0.
$$

Its expected Brier loss therefore equals the
intrinsic uncertainty:

$$
\mathbb E[\|\pi-Y\|_2^2]=1-\|\pi\|_2^2.
$$

---

## 53. Brier Information Gain

Define the improvement in optimal Brier risk
obtained through observational evidence by

$$
G_B=(1-\|\pi\|_2^2)-\mathbb E[1-\|p(X)\|_2^2].
$$

### Theorem 53.1 — Squared-Probability Information Gain

$$
G_B=\mathbb E[\|p(X)-\pi\|_2^2].
$$

**Equation (30).**

### Proof

Simplifying the definition gives

$$
G_B=\mathbb E[\|p(X)\|_2^2]-\|\pi\|_2^2.
$$

Expand the squared difference:

$$
\mathbb E[\|p(X)-\pi\|_2^2]=\mathbb E[\|p(X)\|_2^2]-2\pi^\top\mathbb E[p(X)]+\|\pi\|_2^2.
$$

Prior predictive averaging gives

$$
\mathbb E[p(X)]=\pi.
$$

Substitution yields

$$
\mathbb E[\|p(X)-\pi\|_2^2]=\mathbb E[\|p(X)\|_2^2]-\|\pi\|_2^2.
$$

This equals G-B.

**Q.E.D.**

### Corollary 53.1 — Nonnegative Brier Information Gain

$$
G_B\geq0.
$$

### Corollary 53.2 — Zero Brier Information Gain

$$
G_B=0
$$

if and only if

$$
p(X)=\pi
$$

almost surely.

### Mathematical Interpretation

Logarithmic scoring measures observation-induced
improvement using expected relative entropy.

Brier scoring measures observation-induced
improvement using expected squared probability
displacement.

Both are valid information-related quantities,
but their numerical scales and geometries differ.

---

## 54. Covariance Decomposition of Historical Uncertainty

The historical indicator vector has covariance

$$
\mathrm{Cov}(Y)=\mathrm{diag}(\pi)-\pi\pi^\top.
$$

Conditional on X, its covariance is

$$
\mathrm{Cov}(Y\mid X)=\mathrm{diag}(p(X))-p(X)p(X)^\top.
$$

### Theorem 54.1 — Historical Total Covariance Identity

$$
\mathrm{diag}(\pi)-\pi\pi^\top=\mathbb E[\mathrm{diag}(p(X))-p(X)p(X)^\top]+\mathrm{Cov}(p(X)).
$$

### Proof

The law of total covariance establishes

$$
\mathrm{Cov}(Y)=\mathbb E[\mathrm{Cov}(Y\mid X)]+\mathrm{Cov}(\mathbb E[Y\mid X]).
$$

Since

$$
\mathbb E[Y\mid X]=p(X),
$$

substitution gives

$$
\mathrm{Cov}(Y)=\mathbb E[\mathrm{Cov}(Y\mid X)]+\mathrm{Cov}(p(X)).
$$

Substitute the categorical covariance
representations.

**Q.E.D.**

### Corollary 54.1 — Positive Semidefinite Uncertainty Reduction

Define

$$
J_\pi=\mathrm{diag}(\pi)-\pi\pi^\top
$$

and

$$
J_p(X)=\mathrm{diag}(p(X))-p(X)p(X)^\top.
$$

Then

$$
J_\pi-\mathbb E[J_p(X)]=\mathrm{Cov}(p(X))\succeq0.
$$

### Corollary 54.2 — Expected Prior Sensitivity Connection

The posterior sensitivity Jacobian with respect
to relative logarithmic prior weights is

$$
J_p(X)=\mathrm{diag}(p(X))-p(X)p(X)^\top.
$$

This matrix was derived in

[Prior Perturbation and Sensitivity](11-prior-sensitivity.md).

Its prior-predictive expectation is bounded
above by the prior categorical covariance
in the positive semidefinite order.

### Corollary 54.3 — Brier Information Trace

Taking the trace of the covariance identity gives

$$
G_B=\mathrm{tr}(\mathrm{Cov}(p(X))).
$$

### Mathematical Interpretation

The information supplied by observations can be
represented not only through entropy reduction
but also through a matrix decomposition of
historical probability uncertainty.

This establishes a direct relationship between
information theory, categorical covariance,
Brier scoring and prior sensitivity.

It remains an expected model-relative identity,
not a guarantee of pointwise robustness against
every possible prior perturbation.

---

## 55. Worked Historical Probability and Scoring Example

Consider three candidate histories with uniform
prior probabilities:

$$
\pi=(1/3,1/3,1/3)^\top.
$$

Suppose a realised observation produces
posterior probabilities

$$
p=(0.8,0.15,0.05)^\top.
$$

### 55.1 — Prior Entropy

$$
\mathsf H(\pi)=\log3.
$$

### 55.2 — Posterior Entropy

$$
\mathsf H(p)=-0.8\log0.8-0.15\log0.15-0.05\log0.05.
$$

Numerically,

$$
\mathsf H(p)\approx0.612869452.
$$

### 55.3 — Normalised Posterior Entropy

$$
\mathsf H_{\mathrm{norm}}(p)=\frac{0.612869452}{\log3}\approx0.5579.
$$

### 55.4 — Realised Posterior-to-Prior Information Divergence

Because the prior is uniform,

$$
D_{\mathrm{KL}}(p\Vert\pi)=\log3-\mathsf H(p).
$$

Numerically,

$$
D_{\mathrm{KL}}(p\Vert\pi)\approx0.485742836.
$$

This is a realised information divergence
measured in nats.

It must not be identified with the complete
model's mutual information without averaging
over the predictive observation distribution.

### 55.5 — Conditional MAP Error

The first history possesses the largest
posterior probability.

The conditional MAP classification error is

$$
1-0.8=0.2.
$$

### 55.6 — Logarithmic Loss if History One Is True

$$
\mathcal L_{\log}(p,1)=-\log0.8\approx0.223143551.
$$

### 55.7 — Logarithmic Loss if History Three Is True

$$
\mathcal L_{\log}(p,3)=-\log0.05\approx2.995732274.
$$

### 55.8 — Brier Loss if History One Is True

$$
\mathcal L_B(p,1)=(0.8-1)^2+0.15^2+0.05^2.
$$

Therefore,

$$
\mathcal L_B(p,1)=0.04+0.0225+0.0025=0.065.
$$

### 55.9 — Brier Loss if History Three Is True

$$
\mathcal L_B(p,3)=0.8^2+0.15^2+(0.05-1)^2.
$$

Consequently,

$$
\mathcal L_B(p,3)=0.64+0.0225+0.9025=1.565.
$$

### 55.10 — Conditional Expected Brier Loss

If p is the true conditional historical
distribution,

$$
R_p(p)=1-\|p\|_2^2.
$$

The squared norm is

$$
\|p\|_2^2=0.64+0.0225+0.0025=0.665.
$$

Therefore,

$$
R_p(p)=0.335.
$$

### Conclusion

Posterior entropy measures uncertainty before
the true historical outcome is revealed.

Scoring losses evaluate the reported probabilities
against a particular realised outcome.

Expected proper scoring loss averages those
outcome-specific losses under the relevant
true class distribution.

These are related but distinct mathematical
objects.

---

## 56. Empirical Evaluation of Historical Probability Forecasts

Suppose an evaluation dataset contains N
entities with externally established historical
labels

$$
h_1,\ldots,h_N
$$

and corresponding predicted historical
probability distributions

$$
p^{(1)},\ldots,p^{(N)}.
$$

Assume

$$
N\geq1.
$$

### Definition 56.1 — Empirical Mean Logarithmic Loss

$$
\widehat R_{\log}=-\frac1N\sum_{i=1}^{N}\log p_{h_i}^{(i)}.
$$

### Definition 56.2 — Empirical Mean Brier Loss

$$
\widehat R_B=\frac1N\sum_{i=1}^{N}\sum_{g=1}^{K}(p_g^{(i)}-\mathbf{1}_{\{g=h_i\}})^2.
$$

### Definition 56.3 — Empirical Classification Accuracy

Let

$$
\widehat h_i\in\mathrm{argmax}_gp_g^{(i)}
$$

using a specified tie-breaking rule.

Then

$$
\widehat{\mathrm{Acc}}=\frac1N\sum_{i=1}^{N}\mathbf{1}_{\{\widehat h_i=h_i\}}.
$$

### Definition 56.4 — Empirical Mean Posterior Entropy

$$
\widehat{\mathsf H}=\frac1N\sum_{i=1}^{N}\mathsf H(p^{(i)}).
$$

### Definition 56.5 — Empirical Mean Posterior-to-Prior Divergence

For a fixed prior used across the observations,

$$
\widehat I=\frac1N\sum_{i=1}^{N}D_{\mathrm{KL}}(p^{(i)}\Vert\pi).
$$

### Important Interpretation

The quantity labelled I-hat is a Monte Carlo
estimator of model mutual information only
when the observations are sampled from the
corresponding prior predictive distribution
and the posteriors are calculated correctly.

For an arbitrary external dataset, it is
an average posterior-to-prior divergence.

It must not automatically be described as
an estimate of the model's mutual information.

---

## 57. Monte Carlo Convergence of Information Estimates

Assume observations

$$
X_1,\ldots,X_N
$$

are independent and identically distributed
under the correctly specified prior predictive
law.

Define

$$
G_i=D_{\mathrm{KL}}(p(X_i)\Vert\pi).
$$

### Theorem 57.1 — Consistency of Monte Carlo Mutual Information

$$
\frac1N\sum_{i=1}^{N}G_i\longrightarrow I(H;X)
$$

almost surely as N tends to infinity.

### Proof

Each G-i is a measurable function of an
independent identically distributed observation.

Consequently, the G-i variables are independent
and identically distributed.

By the finite-support bound,

$$
0\leq G_i\leq-\log\pi_{\min}.
$$

Their expected absolute value is finite.

The strong law of large numbers therefore
establishes

$$
\frac1N\sum_{i=1}^{N}G_i\longrightarrow\mathbb E[G_1]
$$

almost surely.

By Theorem 18.1,

$$
\mathbb E[G_1]=I(H;X).
$$

Substitution establishes the result.

**Q.E.D.**

### Theorem 57.2 — Consistency of Mean Posterior Entropy

$$
\frac1N\sum_{i=1}^{N}\mathsf H(p(X_i))\longrightarrow\mathsf H(H\mid X)
$$

almost surely.

### Proof

Every posterior entropy is bounded between
zero and log K.

The strong law of large numbers therefore
applies to the independent identically
distributed entropy values.

Their expectation is conditional historical
entropy by definition.

**Q.E.D.**

### Corollary 57.1 — Alternative Mutual Information Estimator

$$
\mathsf H(\pi)-\frac1N\sum_{i=1}^{N}\mathsf H(p(X_i))\longrightarrow I(H;X)
$$

almost surely.

### Remark 57.1 — Finite-Sample Differences

The average posterior-to-prior divergence
and the prior-entropy-minus-average-posterior-entropy
estimators have the same population expectation
under the correct model.

They need not be numerically identical
for a particular finite sample when the
prior is nonuniform.

The divergence-based estimator is always
nonnegative in exact arithmetic.

The entropy-difference estimator may be
negative in a finite sample.

### Remark 57.2 — Simulation Precision

RBIA's simulation routine uses the represented
float64 prior for historical sampling.

For extreme prior weights, that represented
sampling distribution may differ from the
ideal exact mathematical prior.

The theoretical consistency statements assume
sampling from the stated generative law.

Numerical deviations must be considered
when interpreting implementation-based
Monte Carlo experiments.

See [Generative Simulation](13-simulation.md).

---

## 58. Empirical Calibration Diagnostics

Consider a particular historical class h.

For a probability interval B, define the
evaluation indices

$$
A_B=\{i:p_h^{(i)}\in B\}.
$$

Assume the interval contains at least
one evaluation observation.

### Definition 58.1 — Mean Forecast Probability

$$
\widehat p_B=\frac1{|A_B|}\sum_{i\in A_B}p_h^{(i)}.
$$

### Definition 58.2 — Observed Historical Frequency

$$
\widehat f_B=\frac1{|A_B|}\sum_{i\in A_B}\mathbf{1}_{\{h_i=h\}}.
$$

### Definition 58.3 — Empirical Calibration Difference

$$
\widehat c_B=|\widehat f_B-\widehat p_B|.
$$

### Theorem 58.1 — Population Bin Calibration Identity

For a correctly calibrated forecast and
any measurable probability interval B of
positive probability,

$$
\mathbb E[Y_h\mid p_h(X)\in B]=\mathbb E[p_h(X)\mid p_h(X)\in B].
$$

### Proof

Classwise calibration gives

$$
\mathbb E[Y_h\mid p_h(X)]=p_h(X).
$$

Condition on the event that the forecast
probability lies in B.

The tower property yields

$$
\mathbb E[Y_h\mid p_h(X)\in B]=\mathbb E[p_h(X)\mid p_h(X)\in B].
$$

**Q.E.D.**

### Corollary 58.1 — Independent-Sample Bin Consistency

Under independent identically distributed
evaluation observations and a fixed bin
of positive population probability, the
empirical calibration difference converges
almost surely to zero for a correctly
calibrated forecast.

This follows by applying the strong law
to the bin-membership indicator, the
bin-weighted historical indicator and
the bin-weighted forecast probability,
then taking the appropriate ratios.

### Remark 58.1 — Finite-Sample Calibration Uncertainty

Finite datasets may exhibit nonzero calibration
differences even when the model is calibrated
at the population level.

Small bins can have substantial sampling
variability.

Calibration diagnostics should therefore
report bin sizes and appropriate statistical
uncertainty.

### Remark 58.2 — Evaluation Independence

Externally evaluated predictions should not
be assessed solely on the same historical
labels used to construct or optimise the
model.

Independent evaluation is needed to assess
generalisation and avoid misleading
in-sample performance.

---

## 59. Numerical Considerations

### 59.1 — Zero Probability in Entropy

The mathematical expression

$$
0\log0=0
$$

is a continuous-extension convention.

An ordinary floating-point calculation may
instead evaluate zero multiplied by
negative infinity as an invalid numerical
operation.

Entropy calculations must explicitly handle
zero probability coordinates.

### 59.2 — Positive Probability Underflow

An exact positive posterior probability may
round to zero in float64 arithmetic.

The represented entropy can therefore
differ from the exact mathematical entropy.

### 59.3 — Logarithmic Loss Under Underflow

If an exact positive probability is rounded
to zero, taking its logarithm produces
negative infinity in extended arithmetic.

The resulting numerical log-loss may be
infinite even though the exact mathematical
loss is finite.

This distinction is important when evaluating
extreme Gaussian observations.

### 59.4 — Prior Logarithms

RBIA exposes normalised logarithmic prior
weights through the `log_prior` property.

These logarithmic weights preserve information
about positive prior inputs that may round
to zero in the displayed `prior` array.

External relative entropy calculations should
account for this difference where relevant.

### 59.5 — Posterior-to-Prior Relative Entropy

The expression

$$
p_h\log\frac{p_h}{\pi_h}
$$

should not necessarily be evaluated by
first constructing the probability ratio.

Where accurate logarithmic probabilities
are available, the equivalent expression

$$
p_h(\log p_h-\log\pi_h)
$$

can avoid ratio overflow.

The current RBIA public API does not expose
a dedicated exact log-posterior output or
relative entropy diagnostic.

### 59.6 — Probability Clipping

Replacing forecast probabilities by positive
floors can prevent infinite numerical
logarithmic losses.

However, clipping changes the forecast
being evaluated.

Any such transformation and subsequent
normalisation must be disclosed.

A clipped logarithmic score is not necessarily
the score of the original probability forecast.

### 59.7 — Near-Zero Relative Entropy

Mathematical relative entropy is nonnegative.

Finite-precision evaluation may produce small
negative values because of cancellation
or probability normalisation error.

Such values must not be interpreted as
genuine negative information divergence.

### 59.8 — Numerical Evaluation of Gaussian Information Bounds

The covariance information bound

$$
\frac12\log\det(I+\Sigma_O^{-1/2}C_m\Sigma_O^{-1/2})
$$

should not necessarily be evaluated by
constructing a determinant directly.

Suitable matrix factorisations, logarithmic
determinants or eigenvalue-based methods
can improve numerical behaviour.

Extreme scaling and ill-conditioning
still require separate numerical analysis.

### 59.9 — Normalised Entropy

Normalised entropy requires a strictly
positive normalising logarithm.

The cases K equal to one and s equal to
one require explicit handling.

### 59.10 — Exact Versus Represented Information

The mathematical proofs establish identities
and inequalities for exact probability
distributions.

They do not establish that arbitrary
external floating-point evaluations of
those expressions are correctly rounded.

See

[Logarithmic Transformations](14-log-space.md)

and

[Finite-Precision Numerical Analysis](15-numerical-analysis.md).

---

## 60. Relationship to RBIA v0.1.3

The current implementation provides the model
components required to define the historical
information quantities mathematically:

- Finite candidate historical hypotheses.
- Historical expected observation vectors.
- Shared Gaussian measurement standard deviations.
- Prior probability weights.
- Normalised logarithmic prior weights.
- Bayesian posterior probabilities.
- Missing-feature marginalisation.
- Exact represented-mean equivalence diagnostics.
- Prior sensitivity diagnostics.
- Model-based generative simulation.

### Implementation Status

| Mathematical quantity or operation | Status in RBIA v0.1.3 |
|---|---|
| Historical prior distribution | Implemented |
| Gaussian posterior inference | Implemented |
| Logarithmic prior representation | Implemented |
| Missing-data marginalisation | Implemented |
| Shannon entropy | Derived; not a public diagnostic |
| Normalised entropy | Derived; not implemented |
| Effective historical support | Derived; not implemented |
| Posterior-to-prior KL divergence | Derived; not implemented |
| Mutual information | Derived; not implemented |
| Conditional mutual information | Derived; not implemented |
| Data-processing analysis | Derived |
| Gaussian covariance information bounds | Derived; not implemented |
| Structural entropy lower bounds | Derived; not implemented |
| Fano classification bounds | Derived; not implemented |
| Population posterior calibration | Mathematical property under correct specification |
| Empirical calibration evaluation | External evaluation procedure |
| Logarithmic scoring | Derived; not implemented |
| Multiclass Brier scoring | Derived; not implemented |
| Brier resolution and reliability analysis | Derived; not implemented |
| Monte Carlo information estimation | Derived external procedure |
| Repeated-observation information accumulation | Derived theoretical extension |

The mathematical availability of a derived
quantity does not imply that the current
software exposes a dedicated operation
for calculating that quantity.

### Relevant Source and Documentation Files

- [Historical inference implementation](../../src/rbia/inference.py)
- [Historical diagnostic implementation](../../src/rbia/diagnostics.py)
- [Public API](../api.md)
- [Verification report](../verification.md)
- [External empirical audit](../empirical.md)
- [Generative simulation mathematics](13-simulation.md)

---

## 61. Mathematical Boundary Conditions

| Condition | Mathematical consequence |
|---|---|
| One candidate history | Historical entropy equals zero |
| One positively supported history | Exact posterior remains a point mass |
| Uniform prior over K histories | Maximum prior entropy equals log K |
| Uniform posterior over s supported histories | Maximum support-adjusted entropy equals log s |
| Exact point-mass posterior | Posterior entropy equals zero |
| Positive Gaussian likelihoods with multiple supported histories | Exact finite-observation posterior entropy is positive |
| Identical supported observation laws | Mutual information equals zero |
| Distinct supported Gaussian observed means | Positive mutual information |
| Posterior equals prior | Realised posterior-to-prior divergence equals zero |
| Nonuniform prior | Individual observations may increase entropy |
| Uniform supported prior | No individual posterior entropy can exceed prior entropy |
| Informative observations under correct model | Expected posterior entropy decreases |
| Additional conditionally uninformative evidence | Conditional mutual information equals zero |
| Removing observed features | Mutual information cannot increase |
| Additional independent measurement noise | Mutual information cannot increase |
| Complete ignorable missingness | Posterior equals prior |
| Observational equivalence | Individual historical information is limited to class information |
| Multiple supported histories within an equivalence class | Positive irreducible conditional entropy |
| Correct posterior probabilities | Population conditional calibration |
| Constant true-prior forecast | Calibration without observation-specific information |
| Forecast assigns zero to positive true class | Infinite expected logarithmic loss |
| Forecast equals true distribution | Minimum expected logarithmic and Brier losses |
| Arbitrary finite probability forecast | Multiclass Brier loss lies between zero and two |
| Numerical probability underflow | Represented information may differ from exact information |
| Misspecified generative model | External calibration and information interpretation require independent validation |

All statements remain conditional on their
respective mathematical assumptions.

---

## 62. Summary of Principal Mathematical Results

### 62.1 — Shannon Entropy

$$
\mathsf H(p)=-\sum_hp_h\log p_h.
$$

### 62.2 — Entropy Bounds

$$
0\leq\mathsf H(p)\leq\log|S_p|\leq\log K.
$$

### 62.3 — Normalised Entropy

For K greater than one,

$$
\mathsf H_{\mathrm{norm}}(p)=\frac{\mathsf H(p)}{\log K}.
$$

### 62.4 — Effective Historical Support

$$
K_{\mathrm{eff}}(p)=e^{\mathsf H(p)}.
$$

### 62.5 — Gibbs' Inequality

$$
D_{\mathrm{KL}}(p\Vert q)\geq0.
$$

### 62.6 — Posterior-to-Prior Relative Entropy

$$
D_{\mathrm{KL}}(p(X)\Vert\pi)=\sum_{h:p_h(X)>0}p_h(X)\log\frac{p_h(X)}{\pi_h}.
$$

### 62.7 — Historical Information Density

$$
i(h;x)=\log\frac{L_h(x)}{f_\pi(x)}=\log\frac{p_h(x)}{\pi_h}.
$$

### 62.8 — Prior Predictive Posterior Averaging

$$
\mathbb E_X[p_h(X)]=\pi_h.
$$

### 62.9 — Mutual Information

$$
I(H;X)=\sum_h\pi_hD_{\mathrm{KL}}(L_h\Vert f_\pi).
$$

### 62.10 — Expected Information Gain

$$
I(H;X)=\mathbb E_X[D_{\mathrm{KL}}(p(X)\Vert\pi)].
$$

### 62.11 — Expected Entropy Reduction

$$
I(H;X)=\mathsf H(\pi)-\mathbb E_X[\mathsf H(p(X))].
$$

### 62.12 — Mutual Information Bounds

$$
0\leq I(H;X)\leq\mathsf H(\pi).
$$

### 62.13 — Conditional Information Gain

$$
I(H;Z\mid X)=\mathbb E_{X,Z}[D_{\mathrm{KL}}(P(H\mid X,Z)\Vert P(H\mid X))].
$$

### 62.14 — Information Chain Rule

$$
I(H;X,Z)=I(H;X)+I(H;Z\mid X).
$$

### 62.15 — Data-Processing Inequality

For the Markov relationship from H through X
to Z,

$$
I(H;Z)\leq I(H;X).
$$

### 62.16 — Exact Posterior Sufficiency

$$
I(H;p(X))=I(H;X).
$$

### 62.17 — Feature Inclusion Information

$$
O_1\subseteq O_2\implies I(H;X_{O_1})\leq I(H;X_{O_2}).
$$

### 62.18 — Observational Equivalence Information

$$
I(H;X)=I(C;X).
$$

### 62.19 — Irreducible Historical Entropy

$$
\mathsf H(H\mid X)=\mathsf H(C\mid X)+\mathsf H(H\mid C).
$$

### 62.20 — Structural Historical Information Upper Bound

$$
I(H;X)\leq\mathsf H(C).
$$

### 62.21 — Gaussian Pairwise Information Bound

$$
I(H;X_O)\leq\frac12\sum_{h,g}\pi_h\pi_gd_{hg,O}^2.
$$

### 62.22 — Gaussian Covariance Information Bound

$$
I(H;X_O)\leq\frac12\log\det(I+\Sigma_O^{-1/2}C_m\Sigma_O^{-1/2}).
$$

### 62.23 — Posterior Martingale

$$
\mathbb E[p_h^{(n+1)}\mid\mathcal F_n]=p_h^{(n)}.
$$

### 62.24 — Entropy Supermartingale

$$
\mathbb E[\mathsf H(p^{(n+1)})\mid\mathcal F_n]\leq\mathsf H(p^{(n)}).
$$

### 62.25 — Limiting Observable Historical Information

Under the stated repeated-observation consistency
assumptions,

$$
I(H;X_1,\ldots,X_n)\longrightarrow\mathsf H(C).
$$

### 62.26 — Fano's Inequality

$$
\mathsf H(H\mid X)\leq h_2(P_e)+P_e\log(K-1).
$$

### 62.27 — Necessary Information for Target Error

Under the stated error-range conditions,

$$
I(H;X)\geq\mathsf H(\pi)-h_2(\varepsilon)-\varepsilon\log(K-1).
$$

### 62.28 — Entropy and Maximum Probability

$$
\max_hp_h\geq e^{-\mathsf H(p)}.
$$

### 62.29 — Conditional Calibration

$$
\mathbb E[\mathbf{1}_{\{H=H_h\}}\mid p(X)]=p_h(X).
$$

### 62.30 — Expected Logarithmic Loss

$$
\mathbb E_q[\mathcal L_{\log}(p,H)]=\mathsf H(q)+D_{\mathrm{KL}}(q\Vert p).
$$

### 62.31 — Expected Brier Loss

$$
\mathbb E_q[\mathcal L_B(p,H)]=\|p-q\|_2^2+1-\|q\|_2^2.
$$

### 62.32 — Brier Decomposition

$$
\mathbb E[\|Q-Y\|_2^2]=\mathrm{UNC}-\mathrm{RES}+\mathrm{REL}.
$$

### 62.33 — Expected Brier Improvement

$$
G_B=\mathbb E[\|p(X)-\pi\|_2^2].
$$

### 62.34 — Historical Covariance Decomposition

$$
J_\pi-\mathbb E[J_p(X)]=\mathrm{Cov}(p(X))\succeq0.
$$

### 62.35 — Monte Carlo Information Consistency

Under the stated independent sampling conditions,

$$
\frac1N\sum_{i=1}^{N}D_{\mathrm{KL}}(p(X_i)\Vert\pi)\longrightarrow I(H;X)
$$

almost surely.

These mathematical results establish complementary
descriptions of historical uncertainty,
historical information and probabilistic
forecast quality.

---

## 63. Mathematical and Scientific Limitations

The information-theoretic analysis does not
independently establish:

- That the supplied candidate historical space
  contains the true historical configuration.
- That the prior probabilities correctly represent
  external historical frequencies.
- That the forward model accurately describes
  the underlying physical process.
- That historical event signatures are correct.
- That exponential attenuation is empirically valid.
- That Gaussian measurement uncertainty is
  correctly specified.
- That missingness is ignorable.
- That observations establish historical causation.
- That low posterior entropy implies historical
  correctness.
- That high posterior confidence establishes
  the adequacy of the model.
- That large posterior-to-prior divergence
  proves correct historical reconstruction.
- That mutual information measures information
  about histories omitted from the candidate space.
- That individual observations must reduce entropy.
- That every additional observation supplies
  independent historical information.
- That structural non-identifiability can be
  removed by increasing sample size alone.
- That calibrated forecasts necessarily possess
  strong discriminatory power.
- That internal Bayesian calibration guarantees
  external empirical calibration.
- That a finite calibration dataset must
  exhibit exact probability frequencies.
- That one proper scoring rule captures every
  scientific aspect of historical inference.
- That theoretical error bounds are exact
  empirical performance predictions.
- That mathematically valid information quantities
  are automatically calculated accurately
  in floating-point arithmetic.
- That RBIA possesses dedicated implementations
  of every derived theoretical result.
- That RBIA outperforms alternative statistical
  inference methods.

All information quantities are relative to
the specified historical probability model.

A mathematically coherent probability model
may still be empirically incorrect.

Information theory quantifies the uncertainty
and evidence relationships within the model.

It does not independently validate the model's
physical or historical assumptions.

---

## 64. Conclusion

Reverse Bayesian Imprinting Analysis represents
historical uncertainty through finite posterior
probability distributions.

Shannon entropy quantifies that uncertainty:

$$
\mathsf H(p)=-\sum_hp_h\log p_h.
$$

Relative entropy quantifies changes between
probability distributions:

$$
D_{\mathrm{KL}}(p\Vert\pi)=\sum_{h:p_h>0}p_h\log\frac{p_h}{\pi_h}.
$$

Mutual information establishes the expected
historical information supplied by available
observations:

$$
I(H;X)=\mathbb E_X[D_{\mathrm{KL}}(p(X)\Vert\pi)].
$$

Equivalently,

$$
I(H;X)=\mathsf H(\pi)-\mathsf H(H\mid X).
$$

These identities establish that observations
reduce historical uncertainty in expectation
under the correctly specified probability model.

However, historical information is fundamentally
limited by observational equivalence.

If C denotes the observable historical
equivalence class, then

$$
I(H;X)=I(C;X)\leq\mathsf H(C).
$$

The remaining historical uncertainty decomposes as

$$
\mathsf H(H\mid X)=\mathsf H(C\mid X)+\mathsf H(H\mid C).
$$

The first term may decrease through additional
informative measurements.

The second term represents irreducible internal
historical ambiguity under the same observation
model.

Information theory therefore establishes
fundamental limits on historical reconstruction
that cannot be removed through computational
precision alone.

Correctly specified Bayesian posterior
probabilities also satisfy conditional
calibration:

$$
\mathbb E[\mathbf{1}_{\{H=H_h\}}\mid p(X)]=p_h(X).
$$

Their optimality as probabilistic forecasts
is established by strictly proper logarithmic
and Brier scoring rules.

The mathematical development establishes
relationships between:

- Historical prior uncertainty.
- Realised posterior uncertainty.
- Expected observational information.
- Gaussian measurement precision.
- Historical identifiability.
- Irreducible ambiguity.
- Classification limitations.
- Posterior calibration.
- Predictive resolution.
- Proper probabilistic scoring.
- Historical forecast reliability.
- Model-based empirical evaluation.

The essential distinction is between uncertainty
within a specified historical model and uncertainty
about whether that model is scientifically correct.

RBIA quantifies the former.

Establishing the latter requires independent
historical evidence, empirical testing, model
comparison and scientific validation.

Established mathematical principles from
information theory, probability theory, statistical
decision theory and convex analysis are applied
here to the RBIA historical inverse framework.

No claim is made that these established
principles are original discoveries of RBIA.

---

## Mathematical References

The mathematical disciplines underlying this
document include:

- Shannon information theory.
- Discrete probability entropy.
- Differential entropy.
- Relative entropy.
- Gibbs' inequality.
- Jensen's inequality.
- Convex analysis.
- Mutual information.
- Conditional information theory.
- Data-processing inequalities.
- Gaussian maximum-entropy principles.
- Statistical sufficiency.
- Markov chains.
- Conditional expectation.
- Martingale theory.
- Information-theoretic classification bounds.
- Fano's inequality.
- Statistical decision theory.
- Proper scoring rules.
- Forecast calibration.
- Forecast resolution and reliability.
- Categorical covariance.
- Monte Carlo estimation.
- The strong law of large numbers.

Suggested mathematical references:

- Claude E. Shannon,
  A Mathematical Theory of Communication,
  Bell System Technical Journal, 1948.

- Solomon Kullback and Richard A. Leibler,
  On Information and Sufficiency,
  Annals of Mathematical Statistics, 1951.

- Thomas M. Cover and Joy A. Thomas,
  Elements of Information Theory.

- Robert M. Fano,
  Transmission of Information:
  A Statistical Theory of Communications.

- David J. C. MacKay,
  Information Theory, Inference, and Learning Algorithms.

- Glenn W. Brier,
  Verification of Forecasts Expressed in Terms
  of Probability,
  Monthly Weather Review, 1950.

- Allan H. Murphy,
  A New Vector Partition of the Probability Score,
  Journal of Applied Meteorology, 1973.

- Tilmann Gneiting and Adrian E. Raftery,
  Strictly Proper Scoring Rules, Prediction,
  and Estimation,
  Journal of the American Statistical Association, 2007.

- James O. Berger,
  Statistical Decision Theory and Bayesian Analysis.

- Stephen Boyd and Lieven Vandenberghe,
  Convex Optimization.

- Patrick Billingsley,
  Probability and Measure.

- A. W. van der Vaart,
  Asymptotic Statistics.

These established mathematical subjects provide
the theoretical foundations for interpreting
information, uncertainty and probabilistic
historical forecasts within RBIA.

---

## Navigation

- [Return to Mathematical Foundations — Section 12](../theory.md#12-information-theory-and-posterior-uncertainty)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 11 — Prior Perturbation and Sensitivity](11-prior-sensitivity.md)
- [Next: 13 — Generative Simulation](13-simulation.md)
