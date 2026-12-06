
# 11 — Prior Perturbation, Posterior Sensitivity and Mathematical Robustness

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 11](../theory.md#11-prior-perturbation-and-sensitivity)
- [Mathematical proof index](README.md)
- [Previous: Practical distinguishability](10-distinguishability.md)
- [Next: Information theory](12-information.md)

---

## 1. Purpose and Mathematical Scope

Bayesian historical reconstruction depends on both
the supplied historical prior distribution and the
conditional observation likelihoods.

Consequently, changing prior assumptions may change
the inferred historical probabilities even when the
observed measurements and historical forward model
remain unchanged.

The mathematical objective of prior sensitivity
analysis is to quantify this dependence and establish
conditions under which historical inference remains
stable.

This document develops:

- Finite probability simplex geometry.
- Prior and posterior probability transformations.
- Total variation distance.
- Equivalent event-based distance representations.
- Maximal coupling interpretations.
- Support preservation and support changes.
- Exact posterior reweighting identities.
- Prior and posterior odds transformations.
- Differential posterior sensitivity.
- Softmax Jacobians and Hessians.
- Positive semidefinite sensitivity matrices.
- Eigenvalue, rank and kernel characterisations.
- Log-partition convexity.
- Global Lipschitz continuity.
- Likelihood-dependent perturbation inequalities.
- Sharp logarithmic prior perturbation bounds.
- Relative entropy under prior perturbations.
- Necessary and sufficient MAP stability conditions.
- Exact distances to classification decision boundaries.
- Worst-case robustness under bounded perturbations.
- Sensitivity amplification and attenuation.
- Historical equivalence and prior dependence.
- Missing measurements and prior sensitivity.
- Expected sensitivity under the generative model.
- Numerical and implementation limitations.

RBIA v0.1.3 implements a posterior total variation
diagnostic through the public function
`prior_sensitivity`.

The differential analysis, optimisation results and
worst-case robustness theorems developed below are
derived mathematical properties.

They are not additional implemented public diagnostics.

All mathematical results concern exact real arithmetic
unless explicitly stated otherwise.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| H | Latent historical random variable |
| Hₕ | Candidate historical hypothesis h |
| X | Observable random vector |
| x | Realised observation |
| O | Observed-feature index set |
| π | Original normalised historical prior |
| ρ | Alternative normalised historical prior |
| p | Posterior under the original prior |
| q | Posterior under the alternative prior |
| w | Unnormalised positive prior weights |
| u | Logarithmic prior weights |
| v | Logarithmic prior perturbation |
| Lₕ | Conditional likelihood of history h |
| Zπ | Evidence under the original prior |
| Zρ | Evidence under the alternative prior |
| Sπ | Positive support of the original prior |
| Sρ | Positive support of the alternative prior |
| TV | Total variation distance |
| J | Posterior sensitivity Jacobian |
| F | Log-partition function |
| δₕᵍ | Kronecker delta |
| M | Largest conditional likelihood |
| m | Smallest conditional likelihood |
| κ | Likelihood condition ratio |
| γ | Posterior classification margin |
| ε | Perturbation radius or error tolerance |
| KL | Kullback-Leibler divergence |

In this document, q denotes an alternative posterior
distribution rather than a squared residual distance.

The symbol rho denotes an alternative prior rather
than a missingness probability.

All logarithms are natural logarithms.

---

## 3. Fundamental Mathematical Assumptions

### Assumption 3.1 — Finite Historical Hypothesis Space

Let

$$
\mathcal H=\{H_1,\ldots,H_K\},\qquad K\geq1.
$$

The hypotheses represent distinct candidate labels.

Their observable probability distributions need not
be distinct.

### Assumption 3.2 — Fixed Observation Model

For each candidate history, let

$$
L_h(x)=f_{X\mid H_h}(x).
$$

The same conditional observation likelihoods are
used under both prior distributions.

The comparison therefore changes only prior
assumptions.

Historical means, measurement uncertainty,
observations, feature availability and candidate
ordering remain fixed.

### Assumption 3.3 — Positive Finite Likelihoods

For the fixed observation under consideration,

$$
0<L_h(x)<\infty
$$

for every candidate history.

This condition holds in exact arithmetic for finite
observations under the nondegenerate Gaussian
measurement model implemented by RBIA.

For an empty observation mask, the marginal
measurement likelihood equals one for every history.

### Assumption 3.4 — Valid Prior Distributions

The original prior satisfies

$$
\pi_h\geq0,\qquad\sum_{h=1}^{K}\pi_h=1.
$$

The alternative prior satisfies

$$
\rho_h\geq0,\qquad\sum_{h=1}^{K}\rho_h=1.
$$

Each distribution possesses at least one positively
supported history.

### Assumption 3.5 — Ignorable Missingness

Where incomplete measurements are considered,
the likelihood is the marginal measurement
likelihood established in

[Missing-Data Marginalisation](08-missing-data.md).

The analysis assumes a fixed mask or an appropriate
ignorable missingness mechanism.

### Assumption 3.6 — Exact Mathematical Probabilities

Mathematical statements concerning positive support,
strict inequalities and probability equality refer
to exact probabilities.

Finite-precision representations may differ from
their exact mathematical values.

---

## 4. The Historical Probability Simplex

### Definition 4.1 — Probability Simplex

Define the finite probability simplex by

$$
\Delta^{K-1}=\left\{p\in\mathbb R^K:p_h\geq0,\ \sum_{h=1}^{K}p_h=1\right\}.
$$

Every valid historical prior and posterior belongs
to this simplex.

### Proposition 4.1 — Convexity

The probability simplex is convex.

### Proof

Let p and q belong to the simplex.

For any scalar t satisfying

$$
0\leq t\leq1,
$$

define

$$
r=tp+(1-t)q.
$$

Each coordinate of r is nonnegative because it
is a nonnegative weighted sum of nonnegative
coordinates.

Furthermore,

$$
\sum_hr_h=t\sum_hp_h+(1-t)\sum_hq_h.
$$

Since both p and q are normalised,

$$
\sum_hr_h=t+(1-t)=1.
$$

Therefore, r also belongs to the probability simplex.

**Q.E.D.**

### Definition 4.2 — Positive Support

For any probability distribution p, define

$$
S_p=\{h:p_h>0\}.
$$

The support identifies the candidate histories
receiving strictly positive probability.

### Definition 4.3 — Relative Interior of a Support Face

For a nonempty support set S, define

$$
\Delta_S^\circ=\{p\in\Delta^{K-1}:p_h>0\text{ for }h\in S,\ p_h=0\text{ otherwise}\}.
$$

Logarithmic prior differentiation is performed
within a fixed positive support face.

This avoids taking logarithms of zero prior
probabilities.

---

## 5. Bayesian Posterior Transformation

For a fixed likelihood vector, define the evidence
under the original prior by

$$
Z_\pi=\sum_{h=1}^{K}\pi_hL_h.
$$

Similarly, define

$$
Z_\rho=\sum_{h=1}^{K}\rho_hL_h.
$$

The posterior distributions are

$$
p_h=\frac{\pi_hL_h}{Z_\pi}
$$

and

$$
q_h=\frac{\rho_hL_h}{Z_\rho}.
$$

### Definition 5.1 — Bayesian Updating Operator

Define the operator

$$
T_L:\Delta^{K-1}\longrightarrow\Delta^{K-1}
$$

by

$$
[T_L(\pi)]_h=\frac{\pi_hL_h}{\sum_g\pi_gL_g}.
$$

The original and alternative posteriors are therefore

$$
p=T_L(\pi),\qquad q=T_L(\rho).
$$

### Theorem 5.1 — Well-Defined Bayesian Transformation

Under strictly positive finite likelihoods, the
operator T-L is well-defined on the entire
probability simplex.

### Proof

Every prior coordinate is nonnegative, and at least
one coordinate is strictly positive.

Every likelihood is strictly positive.

Consequently,

$$
0<Z_\pi<\infty.
$$

Each posterior coordinate is therefore nonnegative
and finite.

Their sum is

$$
\sum_h[T_L(\pi)]_h=\frac{\sum_h\pi_hL_h}{Z_\pi}=1.
$$

Thus the posterior belongs to the simplex.

**Q.E.D.**

---

## 6. Preservation of Prior Support

### Theorem 6.1 — Exact Support Preservation

Under strictly positive likelihoods,

$$
p_h>0\iff\pi_h>0.
$$

Consequently,

$$
S_p=S_\pi.
$$

Similarly,

$$
S_q=S_\rho.
$$

### Proof

If the prior coordinate equals zero, then

$$
p_h=\frac{0\cdot L_h}{Z_\pi}=0.
$$

Conversely, if the prior coordinate is strictly
positive, both the likelihood and evidence
denominator are strictly positive.

Therefore,

$$
p_h=\frac{\pi_hL_h}{Z_\pi}>0.
$$

Both implications have been established.

**Q.E.D.**

### Corollary 6.1 — Excluded Histories Cannot Be Recovered by Updating

A history assigned zero prior probability retains
zero posterior probability under every finite
observation in the specified Gaussian model.

### Remark 6.1 — Exclusion Is Not Evidence

A zero prior removes a history from posterior
consideration by assumption.

It does not establish that the observations have
disproved that history.

### Remark 6.2 — Numerical Support

RBIA internally retains logarithmic weights for
positive prior inputs.

An extremely small positive probability may
nevertheless round to zero in an exposed
float64 probability array.

A displayed zero is therefore not universally
equivalent to exact mathematical exclusion.

---

## 7. Invertibility of Bayesian Updating

### Theorem 7.1 — Inverse Prior Recovery

For fixed strictly positive finite likelihoods,
the original prior can be recovered from its
exact posterior by

$$
\pi_h=\frac{p_h/L_h}{\sum_g p_g/L_g}.
$$

**Equation (1).**

### Proof

Starting from

$$
p_h=\frac{\pi_hL_h}{Z_\pi},
$$

divide by the positive likelihood:

$$
\frac{p_h}{L_h}=\frac{\pi_h}{Z_\pi}.
$$

Summing over all histories gives

$$
\sum_g\frac{p_g}{L_g}=\frac1{Z_\pi}\sum_g\pi_g.
$$

Since the prior is normalised,

$$
\sum_g\frac{p_g}{L_g}=\frac1{Z_\pi}.
$$

Dividing the first identity by the second gives

$$
\frac{p_h/L_h}{\sum_g p_g/L_g}=\pi_h.
$$

**Q.E.D.**

### Corollary 7.1 — Bijectivity

The Bayesian updating operator is a bijection
of the probability simplex onto itself.

Its inverse is

$$
T_L^{-1}=T_{1/L},
$$

where the reciprocal likelihood vector is defined
coordinatewise.

### Corollary 7.2 — Equality of Posteriors

For fixed strictly positive likelihoods,

$$
T_L(\pi)=T_L(\rho)\iff\pi=\rho.
$$

### Corollary 7.3 — Composition of Independent Evidence Updates

For two positive likelihood vectors L and G,

$$
T_G(T_L(\pi))=T_{G\odot L}(\pi),
$$

where the symbol denotes coordinatewise multiplication.

### Proof

The second update gives

$$
[T_G(T_L(\pi))]_h=\frac{G_h\pi_hL_h/Z_\pi}{\sum_gG_g\pi_gL_g/Z_\pi}.
$$

The common normalisation factor cancels.

Consequently,

$$
[T_G(T_L(\pi))]_h=\frac{\pi_hG_hL_h}{\sum_g\pi_gG_gL_g}.
$$

This is the update using the coordinatewise product.

**Q.E.D.**

### Mathematical Interpretation

Bayesian updating does not mathematically erase
differences between distinct priors at a fixed
finite observation with strictly positive
likelihoods.

Those differences may become arbitrarily small,
but exact equality of the resulting posteriors
requires equality of the normalised priors.

This conclusion does not extend automatically
to rounded numerical probability arrays.

---

## 8. Total Variation Distance

### Definition 8.1 — Finite Total Variation Distance

For two probability distributions p and q, define

$$
D_{\mathrm{TV}}(p,q)=\frac12\sum_{h=1}^{K}|p_h-q_h|.
$$

**Equation (2).**

This is the mathematical quantity calculated by
the RBIA prior sensitivity diagnostic.

### Theorem 8.1 — Nonnegativity

$$
D_{\mathrm{TV}}(p,q)\geq0.
$$

### Proof

Every absolute coordinate difference is nonnegative.

Their sum is therefore nonnegative.

**Q.E.D.**

### Theorem 8.2 — Identity of Indiscernibles

$$
D_{\mathrm{TV}}(p,q)=0\iff p=q.
$$

### Proof

If p equals q, every coordinate difference is zero.

Conversely, if the total variation distance is
zero, the sum of nonnegative absolute differences
equals zero.

Each absolute difference must therefore equal zero.

Thus every coordinate of p equals the corresponding
coordinate of q.

**Q.E.D.**

### Theorem 8.3 — Symmetry

$$
D_{\mathrm{TV}}(p,q)=D_{\mathrm{TV}}(q,p).
$$

### Proof

For each coordinate,

$$
|p_h-q_h|=|q_h-p_h|.
$$

Summing establishes the equality.

**Q.E.D.**

### Theorem 8.4 — Triangle Inequality

For three probability distributions,

$$
D_{\mathrm{TV}}(p,r)\leq D_{\mathrm{TV}}(p,q)+D_{\mathrm{TV}}(q,r).
$$

### Proof

The scalar triangle inequality gives

$$
|p_h-r_h|\leq|p_h-q_h|+|q_h-r_h|.
$$

Sum over all coordinates and multiply by one-half.

The resulting expression is the stated inequality.

**Q.E.D.**

### Corollary 8.1 — Metric Structure

Total variation is a genuine metric on the finite
probability simplex.

---

## 9. Equivalent Probability-Mass Representations

Let

$$
d_h=p_h-q_h.
$$

Because both distributions are normalised,

$$
\sum_hd_h=0.
$$

Define

$$
A_+=\{h:d_h>0\}
$$

and

$$
A_-=\{h:d_h<0\}.
$$

### Theorem 9.1 — Positive and Negative Mass Balance

$$
D_{\mathrm{TV}}(p,q)=\sum_{h\in A_+}(p_h-q_h).
$$

Equivalently,

$$
D_{\mathrm{TV}}(p,q)=\sum_{h\in A_-}(q_h-p_h).
$$

### Proof

From zero total coordinate difference,

$$
\sum_{h\in A_+}d_h=-\sum_{h\in A_-}d_h.
$$

The absolute-difference sum can therefore be written

$$
\sum_h|d_h|=\sum_{h\in A_+}d_h-\sum_{h\in A_-}d_h.
$$

The two terms on the right are equal.

Consequently,

$$
\sum_h|d_h|=2\sum_{h\in A_+}d_h.
$$

Dividing by two proves the first representation.

The negative-mass representation follows from
the same balance identity.

**Q.E.D.**

### Mathematical Interpretation

Total variation represents the total probability
mass that must be redistributed to transform
one finite distribution into the other.

A total variation distance of 0.20 means that
20 percent of the total probability mass must
be reassigned.

It does not mean that every posterior coordinate
changes by 20 percentage points.

---

## 10. Event-Based Total Variation Representation

For a subset C of candidate histories, define

$$
p(C)=\sum_{h\in C}p_h
$$

and

$$
q(C)=\sum_{h\in C}q_h.
$$

### Theorem 10.1 — Maximum Event Probability Difference

$$
D_{\mathrm{TV}}(p,q)=\max_{C\subseteq\mathcal H}|p(C)-q(C)|.
$$

**Equation (3).**

Because the hypothesis space is finite, the
supremum is attained.

### Proof

For every historical subset C,

$$
p(C)-q(C)=\sum_{h\in C}d_h.
$$

Adding any negative coordinate difference cannot
increase this sum.

Excluding a positive coordinate difference cannot
increase it either.

Consequently,

$$
p(C)-q(C)\leq\sum_{h\in A_+}d_h.
$$

By Theorem 9.1,

$$
p(C)-q(C)\leq D_{\mathrm{TV}}(p,q).
$$

Interchanging p and q establishes

$$
q(C)-p(C)\leq D_{\mathrm{TV}}(p,q).
$$

Therefore,

$$
|p(C)-q(C)|\leq D_{\mathrm{TV}}(p,q).
$$

Choosing C to contain precisely the positive
difference coordinates gives

$$
p(A_+)-q(A_+)=D_{\mathrm{TV}}(p,q).
$$

Thus the upper bound is attained.

**Q.E.D.**

### Corollary 10.1 — Individual Historical Probability Bound

For every candidate history,

$$
|p_h-q_h|\leq D_{\mathrm{TV}}(p,q).
$$

### Corollary 10.2 — Historical Group Probability Bound

For any specified historical event or group of
candidate hypotheses,

$$
|p(C)-q(C)|\leq D_{\mathrm{TV}}(p,q).
$$

This makes total variation directly relevant to
changes in probabilities of aggregated historical
claims.

---

## 11. Total Variation and Probability Overlap

### Theorem 11.1 — Overlap Representation

$$
D_{\mathrm{TV}}(p,q)=1-\sum_h\min\{p_h,q_h\}.
$$

**Equation (4).**

### Proof

For nonnegative real numbers a and b,

$$
|a-b|=a+b-2\min\{a,b\}.
$$

Applying this identity coordinatewise gives

$$
\sum_h|p_h-q_h|=\sum_hp_h+\sum_hq_h-2\sum_h\min\{p_h,q_h\}.
$$

Both distributions sum to one.

Therefore,

$$
\sum_h|p_h-q_h|=2-2\sum_h\min\{p_h,q_h\}.
$$

Dividing by two establishes the result.

**Q.E.D.**

### Corollary 11.1 — Exact Bounds

$$
0\leq D_{\mathrm{TV}}(p,q)\leq1.
$$

### Corollary 11.2 — Maximum Distance

$$
D_{\mathrm{TV}}(p,q)=1\iff S_p\cap S_q=\varnothing.
$$

### Proof

The overlap sum is zero precisely when every
coordinatewise minimum equals zero.

For nonnegative probabilities, this occurs precisely
when no coordinate is positive in both distributions.

**Q.E.D.**

### Corollary 11.3 — Disjoint Historical Priors

Under strictly positive likelihoods,

$$
D_{\mathrm{TV}}(T_L(\pi),T_L(\rho))=1\iff S_\pi\cap S_\rho=\varnothing.
$$

This follows from exact support preservation.

### Remark 11.1 — Shared Support

When two priors possess at least one common
positively supported history, their exact posterior
total variation distance is strictly less than one.

A numerical value rounded to one does not necessarily
establish mathematically disjoint support.

---

## 12. Coupling Interpretation of Total Variation

### Definition 12.1 — Coupling

A coupling of p and q is a joint distribution
of two historical random variables U and V
whose marginal distributions are p and q.

### Theorem 12.1 — Minimum Coupling Disagreement

Over all possible couplings,

$$
D_{\mathrm{TV}}(p,q)=\min P(U\neq V).
$$

### Proof of the Lower Bound

For every historical coordinate,

$$
P(U=H_h,V=H_h)\leq\min\{p_h,q_h\}.
$$

Summing gives

$$
P(U=V)\leq\sum_h\min\{p_h,q_h\}.
$$

Consequently,

$$
P(U\neq V)\geq1-\sum_h\min\{p_h,q_h\}.
$$

By Theorem 11.1,

$$
P(U\neq V)\geq D_{\mathrm{TV}}(p,q).
$$

### Proof of Attainability

Define the shared probability mass by

$$
c_h=\min\{p_h,q_h\}.
$$

Let

$$
C=\sum_hc_h.
$$

Allocate joint probability c-h to the event

$$
U=V=H_h.
$$

The remaining marginal masses are

$$
p_h'=p_h-c_h,\qquad q_h'=q_h-c_h.
$$

Both residual distributions have total mass

$$
1-C.
$$

They have disjoint positive supports because at
least one of the residual coordinates is zero
for every historical index.

If C equals one, the two distributions are identical
and the construction is complete.

Otherwise, define the remaining joint mass by

$$
P_{\mathrm{res}}(U=H_a,V=H_b)=\frac{p_a'q_b'}{1-C}.
$$

Summing over the second coordinate recovers p-prime.

Summing over the first coordinate recovers q-prime.

Because the residual supports are disjoint, every
residual pair has unequal historical labels.

The complete coupling therefore satisfies

$$
P(U\neq V)=1-C.
$$

By Theorem 11.1, this equals total variation.

The lower bound is attained.

**Q.E.D.**

### Mathematical Interpretation

Total variation is the smallest possible disagreement
probability between historical draws from two
posterior distributions when their joint sampling
arrangement can be chosen optimally.

It is not necessarily the disagreement probability
under independent sampling.

---

## 13. Sensitivity of Historical Expected Quantities

Let g be a real-valued historical quantity with

$$
g_{\min}\leq g(H_h)\leq g_{\max}.
$$

Examples include event counts, bounded event strengths,
age categories or specified historical losses.

### Theorem 13.1 — Bounded Expectation Perturbation

$$
|\mathbb E_p[g]-\mathbb E_q[g]|\leq(g_{\max}-g_{\min})D_{\mathrm{TV}}(p,q).
$$

**Equation (5).**

### Proof

If g is constant, both expectations are identical.

Otherwise, define the rescaled quantity

$$
f(H_h)=\frac{g(H_h)-g_{\min}}{g_{\max}-g_{\min}}.
$$

Then

$$
0\leq f(H_h)\leq1.
$$

The expectation difference is

$$
\mathbb E_p[f]-\mathbb E_q[f]=\sum_hf(H_h)(p_h-q_h).
$$

The positive coordinate contributions are at most
the corresponding positive probability differences.

The negative contributions cannot increase the sum.

Therefore,

$$
\mathbb E_p[f]-\mathbb E_q[f]\leq D_{\mathrm{TV}}(p,q).
$$

Interchanging p and q gives the reverse bound.

Hence,

$$
|\mathbb E_p[f]-\mathbb E_q[f]|\leq D_{\mathrm{TV}}(p,q).
$$

Undoing the rescaling proves the theorem.

**Q.E.D.**

### Corollary 13.1 — Historical Event Probabilities

For an event indicator taking values zero and one,

$$
|P_p(C)-P_q(C)|\leq D_{\mathrm{TV}}(p,q).
$$

### Corollary 13.2 — Expected Historical Age

If a scalar historical age is defined for every
candidate and lies within a finite range,

$$
|\mathbb E_p[t]-\mathbb E_q[t]|\leq(t_{\max}-t_{\min})D_{\mathrm{TV}}(p,q).
$$

### Example

Suppose candidate historical ages range from zero
to 100 years.

If posterior total variation equals 0.05, then
the difference between posterior expected ages
cannot exceed five years.

This is a worst-case mathematical bound.

The actual difference may be smaller.

---

## 14. Exact Posterior Reweighting Under Alternative Priors

First suppose the alternative prior assigns
positive probability only to histories supported
by the original prior:

$$
S_\rho\subseteq S_\pi.
$$

For each originally supported history, define

$$
r_h=\frac{\rho_h}{\pi_h}.
$$

The ratio may equal zero if the alternative prior
excludes an originally supported history.

### Theorem 14.1 — Posterior Reweighting Identity

For histories in the original support,

$$
q_h=\frac{p_hr_h}{\sum_{g\in S_\pi}p_gr_g}.
$$

**Equation (6).**

### Proof

The alternative posterior is

$$
q_h=\frac{\rho_hL_h}{Z_\rho}.
$$

Using the prior ratio,

$$
\rho_h=r_h\pi_h.
$$

Consequently,

$$
q_h=\frac{r_h\pi_hL_h}{Z_\rho}.
$$

The original posterior satisfies

$$
\pi_hL_h=p_hZ_\pi.
$$

Substituting gives

$$
q_h=\frac{r_hp_hZ_\pi}{Z_\rho}.
$$

The evidence ratio is

$$
\frac{Z_\rho}{Z_\pi}=\sum_{g\in S_\pi}r_g\frac{\pi_gL_g}{Z_\pi}.
$$

Therefore,

$$
\frac{Z_\rho}{Z_\pi}=\sum_{g\in S_\pi}p_gr_g.
$$

Substitution establishes Equation (6).

Outside the original support, both posteriors
equal zero under the assumed support inclusion.

**Q.E.D.**

### Remark 14.1 — Support Expansion

If the alternative prior assigns positive probability
to a history excluded by the original prior, the
ratio rho-h divided by pi-h is undefined.

The reweighting identity cannot recover newly
supported histories from the original posterior
alone.

The original likelihood model must be retained
and Bayesian inference recomputed using the
alternative prior.

The RBIA diagnostic correctly constructs an
alternative model rather than assuming the
original support remains unchanged.

---

## 15. Exact Total Variation Under Prior Reweighting

Define the posterior expectation of the prior
ratio by

$$
\bar r=\sum_{h\in S_\pi}p_hr_h.
$$

Since the alternative prior is valid and its
support is contained in the original support,

$$
\bar r>0.
$$

### Theorem 15.1 — Exact Relative Reweighting Sensitivity

$$
D_{\mathrm{TV}}(p,q)=\frac1{2\bar r}\sum_{h\in S_\pi}p_h|r_h-\bar r|.
$$

**Equation (7).**

### Proof

By Theorem 14.1,

$$
q_h=\frac{p_hr_h}{\bar r}.
$$

Therefore,

$$
q_h-p_h=p_h\left(\frac{r_h}{\bar r}-1\right).
$$

Taking absolute values,

$$
|q_h-p_h|=\frac{p_h}{\bar r}|r_h-\bar r|.
$$

Sum over the original positive support and
multiply by one-half.

This gives the stated result.

**Q.E.D.**

### Corollary 15.1 — Constant Reweighting

If all prior ratios are identical, the original
and alternative normalised priors are equal.

Their posterior total variation distance is zero.

### Mathematical Interpretation

Posterior sensitivity is determined not merely by
the size of changes in prior weights, but by how
those changes vary across histories receiving
posterior probability.

The exact expression is a normalised mean absolute
deviation of the prior reweighting factors.

---

## 16. Exact Prior-Odds Transformation

Consider histories a and b supported by both
prior distributions.

### Theorem 16.1 — Posterior Odds Perturbation

$$
\frac{q_a/q_b}{p_a/p_b}=\frac{\rho_a/\rho_b}{\pi_a/\pi_b}.
$$

### Proof

The original posterior odds satisfy

$$
\frac{p_a}{p_b}=\frac{\pi_aL_a}{\pi_bL_b}.
$$

The alternative posterior odds satisfy

$$
\frac{q_a}{q_b}=\frac{\rho_aL_a}{\rho_bL_b}.
$$

Taking the ratio of these two expressions cancels
the common likelihood ratio:

$$
\frac{q_a/q_b}{p_a/p_b}=\frac{\rho_a}{\rho_b}\frac{\pi_b}{\pi_a}.
$$

This is the required identity.

**Q.E.D.**

### Corollary 16.1 — Logarithmic Prior-Odds Perturbation

$$
\log\frac{q_a}{q_b}-\log\frac{p_a}{p_b}=\log\frac{\rho_a}{\rho_b}-\log\frac{\pi_a}{\pi_b}.
$$

**Equation (8).**

### Corollary 16.2 — Measurement Independence of Log-Odds Change

For fixed original and alternative priors, the
change in pairwise posterior log-odds is independent
of the observed measurement.

### Remark 16.1 — Probabilities Versus Odds

Although the change in posterior log-odds is
independent of the measurement, the change in
individual posterior probabilities generally is not.

The nonlinear transformation from odds to
probabilities depends on the original posterior
distribution.

---

## 17. Logarithmic Prior Parameterisation

Fix a nonempty positive support S.

For each history in S, define a positive
unnormalised prior weight w-h.

Introduce the logarithmic weight

$$
u_h=\log w_h.
$$

Then

$$
w_h=e^{u_h}.
$$

The normalised prior is

$$
\pi_h=\frac{e^{u_h}}{\sum_{g\in S}e^{u_g}}.
$$

Substitution into Bayes' theorem cancels the
prior normalisation constant, giving

$$
p_h(u)=\frac{e^{u_h}L_h}{\sum_{g\in S}e^{u_g}L_g}.
$$

### Definition 17.1 — Historical Logarithmic Score

$$
z_h=u_h+\log L_h.
$$

Consequently,

$$
p_h(u)=\frac{e^{z_h}}{\sum_{g\in S}e^{z_g}}.
$$

This is a softmax transformation of the
historical log scores.

### Proposition 17.1 — Common-Shift Invariance

For every real constant c,

$$
p(u+c\mathbf{1})=p(u).
$$

### Proof

Adding c to every logarithmic weight multiplies
every unnormalised posterior weight by e to
the power c.

This factor appears in both numerator and
denominator and cancels.

**Q.E.D.**

### Mathematical Interpretation

Only relative logarithmic prior weights are
identifiable through their normalised probability
distribution.

A common multiplicative scaling of all positive
prior weights has no mathematical effect on
historical inference.

---

## 18. Posterior Sensitivity Jacobian

Define

$$
Z(u)=\sum_{g\in S}e^{u_g}L_g.
$$

The posterior coordinate is

$$
p_h(u)=\frac{e^{u_h}L_h}{Z(u)}.
$$

### Theorem 18.1 — Coordinatewise Posterior Derivative

For supported histories h and g,

$$
\frac{\partial p_h}{\partial u_g}=p_h(\delta_{hg}-p_g).
$$

**Equation (9).**

Here the Kronecker delta equals one when the
indices coincide and zero otherwise.

### Proof

Differentiate the numerator:

$$
\frac{\partial}{\partial u_g}(e^{u_h}L_h)=\delta_{hg}e^{u_h}L_h.
$$

Differentiate the normalisation denominator:

$$
\frac{\partial Z}{\partial u_g}=e^{u_g}L_g.
$$

The quotient rule gives

$$
\frac{\partial p_h}{\partial u_g}=\frac{\delta_{hg}e^{u_h}L_hZ-e^{u_h}L_he^{u_g}L_g}{Z^2}.
$$

Separate the two terms:

$$
\frac{\partial p_h}{\partial u_g}=\delta_{hg}\frac{e^{u_h}L_h}{Z}-\frac{e^{u_h}L_h}{Z}\frac{e^{u_g}L_g}{Z}.
$$

Recognising the posterior coordinates,

$$
\frac{\partial p_h}{\partial u_g}=\delta_{hg}p_h-p_hp_g.
$$

Factoring p-h proves the result.

**Q.E.D.**

### Corollary 18.1 — Own-Weight Sensitivity

$$
\frac{\partial p_h}{\partial u_h}=p_h(1-p_h).
$$

### Corollary 18.2 — Cross-Weight Sensitivity

For distinct supported histories,

$$
\frac{\partial p_h}{\partial u_g}=-p_hp_g.
$$

### Corollary 18.3 — Historical Probability Monotonicity

Increasing one supported history's logarithmic
prior weight increases its posterior probability
whenever another history is also supported.

The same perturbation decreases every other
supported posterior coordinate.

### Corollary 18.4 — Maximum Own-Weight Derivative

Since

$$
p_h(1-p_h)=\frac14-(p_h-\frac12)^2,
$$

we obtain

$$
0\leq\frac{\partial p_h}{\partial u_h}\leq\frac14.
$$

The upper bound is attained precisely when the
posterior probability equals one-half.

---

## 19. Matrix Representation of Posterior Sensitivity

Let the number of supported histories be

$$
s=|S|.
$$

Define the Jacobian matrix by

$$
J_{hg}=\frac{\partial p_h}{\partial u_g}.
$$

### Theorem 19.1 — Posterior Sensitivity Matrix

$$
J=\mathrm{diag}(p)-pp^\top.
$$

**Equation (10).**

### Proof

The diagonal entries of the right-hand side are

$$
p_h-p_h^2.
$$

The off-diagonal entries are

$$
-p_hp_g.
$$

These coincide with Theorem 18.1.

Therefore, the two matrices are identical.

**Q.E.D.**

### Corollary 19.1 — Symmetry

$$
J^\top=J.
$$

### Corollary 19.2 — Zero Row Sums

$$
J\mathbf{1}=0.
$$

### Proof

Since the posterior coordinates sum to one,

$$
J\mathbf{1}=\mathrm{diag}(p)\mathbf{1}-p(p^\top\mathbf{1}).
$$

The first term equals p.

The scalar in the second term equals one.

Consequently,

$$
J\mathbf{1}=p-p=0.
$$

**Q.E.D.**

### Corollary 19.3 — Zero Column Sums

By symmetry,

$$
\mathbf{1}^\top J=0^\top.
$$

Thus first-order posterior perturbations preserve
the total probability mass.

---

## 20. Positive Semidefiniteness of the Jacobian

### Theorem 20.1 — Positive Semidefinite Sensitivity

$$
J\succeq0.
$$

Equivalently, for every real vector v,

$$
v^\top Jv\geq0.
$$

### Proof

Substitute the matrix representation:

$$
v^\top Jv=v^\top\mathrm{diag}(p)v-v^\top pp^\top v.
$$

Expanding gives

$$
v^\top Jv=\sum_hp_hv_h^2-\left(\sum_hp_hv_h\right)^2.
$$

Define

$$
\bar v=\sum_hp_hv_h.
$$

Then

$$
\sum_hp_h(v_h-\bar v)^2=\sum_hp_hv_h^2-2\bar v\sum_hp_hv_h+\bar v^2\sum_hp_h.
$$

Using normalisation and the definition of the
weighted mean,

$$
\sum_hp_h(v_h-\bar v)^2=\sum_hp_hv_h^2-\bar v^2.
$$

Therefore,

$$
v^\top Jv=\sum_hp_h(v_h-\bar v)^2.
$$

Every summand is nonnegative.

Consequently,

$$
v^\top Jv\geq0.
$$

**Q.E.D.**

### Corollary 20.1 — Variance Representation

If H is distributed according to p, then

$$
v^\top Jv=\mathrm{Var}_p(v_H).
$$

### Alternative Pairwise Representation

$$
v^\top Jv=\frac12\sum_{h,g}p_hp_g(v_h-v_g)^2.
$$

### Proof

Expand the pairwise squared difference:

$$
(v_h-v_g)^2=v_h^2+v_g^2-2v_hv_g.
$$

Summing against p-h times p-g and dividing
by two gives

$$
\frac12\sum_{h,g}p_hp_g(v_h-v_g)^2=\sum_hp_hv_h^2-\left(\sum_hp_hv_h\right)^2.
$$

This equals the quadratic form established above.

**Q.E.D.**

---

## 21. Kernel and Rank of the Sensitivity Matrix

### Theorem 21.1 — Exact Jacobian Kernel

On a fixed support containing s positive
posterior coordinates,

$$
\ker(J)=\mathrm{span}\{\mathbf{1}\}.
$$

### Proof

Common-shift invariance establishes

$$
J\mathbf{1}=0.
$$

Hence every constant vector belongs to the kernel.

Conversely, suppose

$$
Jv=0.
$$

Then

$$
v^\top Jv=0.
$$

By Theorem 20.1,

$$
\sum_hp_h(v_h-\bar v)^2=0.
$$

Every supported posterior probability is
strictly positive.

Every squared deviation is nonnegative.

Consequently, each squared deviation must vanish:

$$
v_h=\bar v
$$

for every supported history.

Thus v is constant over the support.

The kernel therefore consists exactly of
constant vectors.

**Q.E.D.**

### Corollary 21.1 — Rank

By the rank-nullity theorem,

$$
\mathrm{rank}(J)=s-1.
$$

### Corollary 21.2 — Positive Definiteness on Relative Log-Weight Directions

For any nonzero vector satisfying

$$
\mathbf{1}^\top v=0,
$$

we have

$$
v^\top Jv>0.
$$

This follows because a nonzero zero-sum vector
cannot be constant.

### Remark 21.1 — Full Candidate Representation

If the Jacobian is embedded in the full K-dimensional
candidate space with zero rows and columns for
unsupported histories, its rank remains s minus one.

Its kernel additionally contains every coordinate
direction corresponding to an unsupported history.

Ordinary finite logarithmic perturbations do not
activate zero prior coordinates.

---

## 22. Covariance Interpretation

Define the random historical indicator vector

$$
Y=(\mathbf{1}_{\{H=H_1\}},\ldots,\mathbf{1}_{\{H=H_s\}})^\top.
$$

Assume H is distributed according to the
supported posterior p.

### Theorem 22.1 — Sensitivity as Categorical Covariance

$$
J=\mathrm{Cov}_p(Y).
$$

### Proof

The expectation of the indicator vector is

$$
\mathbb E_p[Y]=p.
$$

Because exactly one historical indicator equals
one in each outcome,

$$
\mathbb E_p[YY^\top]=\mathrm{diag}(p).
$$

By the definition of covariance,

$$
\mathrm{Cov}_p(Y)=\mathbb E_p[YY^\top]-\mathbb E_p[Y]\mathbb E_p[Y]^\top.
$$

Substitution gives

$$
\mathrm{Cov}_p(Y)=\mathrm{diag}(p)-pp^\top=J.
$$

**Q.E.D.**

### Mathematical Interpretation

The sensitivity of posterior probabilities to
logarithmic prior weights is exactly the covariance
matrix of the categorical historical distribution.

Posterior uncertainty and prior sensitivity are
therefore directly connected.

---

## 23. Trace and Total Local Sensitivity

### Theorem 23.1 — Jacobian Trace

$$
\mathrm{tr}(J)=1-\sum_hp_h^2.
$$

### Proof

By linearity of the trace,

$$
\mathrm{tr}(J)=\mathrm{tr}(\mathrm{diag}(p))-\mathrm{tr}(pp^\top).
$$

The first trace equals

$$
\sum_hp_h=1.
$$

The second trace equals

$$
\sum_hp_h^2.
$$

Subtracting proves the result.

**Q.E.D.**

### Corollary 23.1 — Trace Bounds

$$
0\leq\mathrm{tr}(J)\leq1-\frac1s.
$$

### Proof

By the Cauchy-Schwarz inequality,

$$
\left(\sum_hp_h\right)^2\leq s\sum_hp_h^2.
$$

Since the posterior is normalised,

$$
\sum_hp_h^2\geq\frac1s.
$$

Substituting into the trace identity gives the
upper bound.

Nonnegativity follows from positive semidefiniteness.

**Q.E.D.**

### Corollary 23.2 — Uniform Posterior Maximum

The upper trace bound is attained precisely when

$$
p_h=\frac1s
$$

for every supported history.

### Remark 23.1 — Concentrated Historical Probability

As the posterior approaches a point mass, the
Jacobian trace approaches zero.

This establishes decreasing local logarithmic
prior sensitivity near a completely concentrated
posterior.

It does not establish robustness to arbitrary
support changes or unbounded prior perturbations.

---

## 24. Spectral Bounds

### Theorem 24.1 — Universal Eigenvalue Bound

Every eigenvalue of the posterior sensitivity
Jacobian satisfies

$$
0\leq\lambda_i(J)\leq\frac12.
$$

**Equation (11).**

### Proof

Positive semidefiniteness establishes the lower bound.

For any row h, the diagonal entry is

$$
J_{hh}=p_h(1-p_h).
$$

The sum of the absolute off-diagonal entries is

$$
\sum_{g\neq h}|J_{hg}|=p_h\sum_{g\neq h}p_g.
$$

Because the posterior is normalised,

$$
\sum_{g\neq h}|J_{hg}|=p_h(1-p_h).
$$

By the Gershgorin circle theorem, every eigenvalue
belongs to at least one interval

$$
[0,2p_h(1-p_h)].
$$

Since

$$
p_h(1-p_h)\leq\frac14,
$$

every eigenvalue satisfies

$$
\lambda_i(J)\leq\frac12.
$$

**Q.E.D.**

### Corollary 24.1 — Spectral Norm Bound

Because J is symmetric and positive semidefinite,

$$
\|J\|_2\leq\frac12.
$$

### Corollary 24.2 — Sharpness

Consider two equally probable histories:

$$
p=(1/2,1/2)^\top.
$$

Their sensitivity matrix is

$$
J=\frac14\begin{pmatrix}1&-1\\-1&1\end{pmatrix}.
$$

Its eigenvalues are zero and one-half.

Consequently, the universal constant one-half
cannot be reduced.

### Corollary 24.3 — Uniform Multiclass Spectrum

For a uniform distribution over s supported histories,

$$
J=\frac1sI-\frac1{s^2}\mathbf{1}\mathbf{1}^\top.
$$

The eigenvalue associated with the constant vector
is zero.

Every direction orthogonal to the constant vector
has eigenvalue one divided by s.

Thus the nonzero eigenvalue has multiplicity
s minus one.

---

## 25. A Lower Spectral Bound on Relative Directions

Let

$$
p_{\min}=\min_{h\in S}p_h>0.
$$

### Theorem 25.1 — Relative-Direction Quadratic Bound

For every zero-sum vector v,

$$
v^\top Jv\geq p_{\min}\|v\|_2^2.
$$

### Proof

The weighted variance representation gives

$$
v^\top Jv=\sum_hp_h(v_h-\bar v)^2.
$$

Because every supported probability is at least
p-min,

$$
v^\top Jv\geq p_{\min}\sum_h(v_h-\bar v)^2.
$$

Expand the unweighted squared sum:

$$
\sum_h(v_h-\bar v)^2=\sum_hv_h^2-2\bar v\sum_hv_h+s\bar v^2.
$$

Since v has zero coordinate sum,

$$
\sum_h(v_h-\bar v)^2=\|v\|_2^2+s\bar v^2.
$$

The final term is nonnegative.

Consequently,

$$
v^\top Jv\geq p_{\min}\|v\|_2^2.
$$

**Q.E.D.**

### Corollary 25.1 — Nonzero Eigenvalue Interval

For at least two supported histories, the
nonzero eigenvalues satisfy

$$
p_{\min}\leq\lambda_i(J)\leq\frac12.
$$

### Remark 25.1 — Near-Boundary Conditioning

As the smallest supported posterior probability
approaches zero, the lower bound may approach zero.

The inverse relationship between probabilities and
relative logarithmic weights can therefore become
poorly conditioned near the boundary of the
probability simplex.

---

## 26. Log-Partition Function and Convexity

### Definition 26.1 — Log-Partition Function

$$
F(u)=\log\left(\sum_{h\in S}e^{u_h}L_h\right).
$$

### Theorem 26.1 — Gradient of the Log-Partition Function

$$
\nabla F(u)=p(u).
$$

### Proof

Differentiating with respect to u-h gives

$$
\frac{\partial F}{\partial u_h}=\frac{e^{u_h}L_h}{\sum_ge^{u_g}L_g}.
$$

The right-hand side is exactly the posterior
probability p-h.

**Q.E.D.**

### Theorem 26.2 — Hessian of the Log-Partition Function

$$
\nabla^2F(u)=J(u)=\mathrm{diag}(p)-pp^\top.
$$

### Proof

The gradient of F is the posterior vector.

Differentiating that gradient produces the
posterior sensitivity Jacobian established in
Theorem 19.1.

**Q.E.D.**

### Corollary 26.1 — Convexity

Since the Hessian is positive semidefinite at
every finite logarithmic weight vector,

$$
F(u)\text{ is convex}.
$$

### Corollary 26.2 — Strict Convexity After Removing Common Shifts

Restrict the logarithmic weight vector to the
zero-sum subspace.

On that subspace, the Hessian is positive
definite in every nonzero direction.

Consequently, F is strictly convex on the
zero-sum subspace.

### Remark 26.1 — Common-Shift Direction

The log-partition function itself satisfies

$$
F(u+c\mathbf{1})=F(u)+c.
$$

It is affine along the common-shift direction.

Therefore, it is not strictly convex over the
entire unrestricted logarithmic weight space.

---

## 27. Second-Order Posterior Sensitivity

### Theorem 27.1 — Posterior Coordinate Hessian

For supported historical indices h, g and k,

$$
\frac{\partial^2p_h}{\partial u_k\partial u_g}=p_h(\delta_{hk}-p_k)(\delta_{hg}-p_g)-p_hp_g(\delta_{gk}-p_k).
$$

**Equation (12).**

### Proof

The first derivative is

$$
\frac{\partial p_h}{\partial u_g}=p_h(\delta_{hg}-p_g).
$$

Differentiate with respect to u-k.

Using the product rule,

$$
\frac{\partial^2p_h}{\partial u_k\partial u_g}=\frac{\partial p_h}{\partial u_k}(\delta_{hg}-p_g)-p_h\frac{\partial p_g}{\partial u_k}.
$$

Substitute the first-derivative formulas:

$$
\frac{\partial p_h}{\partial u_k}=p_h(\delta_{hk}-p_k)
$$

and

$$
\frac{\partial p_g}{\partial u_k}=p_g(\delta_{gk}-p_k).
$$

This gives the stated second derivative.

**Q.E.D.**

### Corollary 27.1 — Local Taylor Expansion

For a small logarithmic weight perturbation v,

$$
p(u+v)=p(u)+J(u)v+O(\|v\|_2^2).
$$

The expansion holds locally because the softmax
transformation is smooth for all finite
logarithmic weights.

### Remark 27.1 — Local Versus Global Sensitivity

The first-order approximation is useful for
small perturbations.

Large prior changes require either exact posterior
reweighting or an appropriate global perturbation
bound.

---

## 28. Directional Posterior Sensitivity

Consider a logarithmic weight path

$$
u(t)=u+tv.
$$

Let

$$
p(t)=p(u+tv).
$$

### Theorem 28.1 — Posterior Path Derivative

$$
\frac{dp_h(t)}{dt}=p_h(t)\left(v_h-\sum_gp_g(t)v_g\right).
$$

### Proof

By the chain rule,

$$
\frac{dp_h(t)}{dt}=\sum_g\frac{\partial p_h}{\partial u_g}v_g.
$$

Substitute the Jacobian entries:

$$
\frac{dp_h(t)}{dt}=\sum_gp_h(t)(\delta_{hg}-p_g(t))v_g.
$$

Factor out p-h:

$$
\frac{dp_h(t)}{dt}=p_h(t)\left(v_h-\sum_gp_g(t)v_g\right).
$$

**Q.E.D.**

### Corollary 28.1 — Historical Expected Quantity Derivative

For a fixed real-valued historical quantity g,

$$
\frac{d}{dt}\mathbb E_{p(t)}[g]=\mathrm{Cov}_{p(t)}(g_H,v_H).
$$

### Proof

Differentiate the finite expectation:

$$
\frac{d}{dt}\mathbb E_{p(t)}[g]=\sum_hg_hp_h(t)(v_h-\mathbb E_{p(t)}[v]).
$$

Expanding gives

$$
\frac{d}{dt}\mathbb E_{p(t)}[g]=\mathbb E_{p(t)}[gv]-\mathbb E_{p(t)}[g]\mathbb E_{p(t)}[v].
$$

The right-hand side is the covariance.

**Q.E.D.**

### Corollary 28.2 — Monotonicity of the Perturbation Quantity

Taking g equal to v gives

$$
\frac{d}{dt}\mathbb E_{p(t)}[v]=\mathrm{Var}_{p(t)}(v)\geq0.
$$

Exponential reweighting in favour of larger
v-values increases their posterior expectation.

---

## 29. Global Euclidean Lipschitz Continuity

### Theorem 29.1 — Global Log-Weight Perturbation Bound

For two finite logarithmic weight vectors on
the same positive support,

$$
\|p(u+v)-p(u)\|_2\leq\frac12\|v\|_2.
$$

**Equation (13).**

### Proof

Along the straight-line perturbation path,

$$
p(u+v)-p(u)=\int_0^1J(u+tv)v\,dt.
$$

Taking Euclidean norms and applying the integral
triangle inequality gives

$$
\|p(u+v)-p(u)\|_2\leq\int_0^1\|J(u+tv)v\|_2\,dt.
$$

By the induced matrix norm inequality,

$$
\|J(u+tv)v\|_2\leq\|J(u+tv)\|_2\|v\|_2.
$$

The universal spectral bound establishes

$$
\|J(u+tv)\|_2\leq\frac12.
$$

Consequently,

$$
\|p(u+v)-p(u)\|_2\leq\int_0^1\frac12\|v\|_2\,dt.
$$

Evaluating the integral proves the result.

**Q.E.D.**

### Corollary 29.1 — Shift-Adjusted Bound

Because common logarithmic shifts do not affect
the posterior,

$$
\|p(u+v)-p(u)\|_2\leq\frac12\min_{c\in\mathbb R}\|v-c\mathbf{1}\|_2.
$$

The minimising constant is the arithmetic mean
of the supported perturbation coordinates.

### Remark 29.1 — Sharpness

The coefficient one-half is sharp.

The binary equal-posterior Jacobian possesses an
eigenvalue of one-half, so arbitrarily small
perturbations in the corresponding relative
weight direction approach this local ratio.

---

## 30. Logarithmic Perturbation Oscillation

### Definition 30.1 — Oscillation of a Perturbation

For a finite logarithmic perturbation vector v,
define

$$
\mathrm{osc}(v)=\max_hv_h-\min_hv_h.
$$

Oscillation measures the largest difference
between logarithmic weight changes.

It is invariant under adding the same constant
to every coordinate.

### Theorem 30.1 — Linear Total Variation Bound

For a fixed positive support,

$$
D_{\mathrm{TV}}(p(u),p(u+v))\leq\frac14\mathrm{osc}(v).
$$

### Proof

The directional derivative satisfies

$$
\frac{dp_h(t)}{dt}=p_h(t)(v_h-\mathbb E_{p(t)}[v]).
$$

Consequently,

$$
\frac12\sum_h\left|\frac{dp_h(t)}{dt}\right|=\frac12\mathbb E_{p(t)}|v-\mathbb E_{p(t)}[v]|.
$$

For any bounded real random variable V,
the Cauchy-Schwarz inequality gives

$$
\mathbb E|V-\mathbb E[V]|\leq\sqrt{\mathrm{Var}(V)}.
$$

If V takes values in an interval of length R,
its variance is at most

$$
\frac{R^2}{4}.
$$

To establish this variance bound, let V lie
between a and b.

The pointwise inequality

$$
(V-a)(b-V)\geq0
$$

implies

$$
\mathbb E[V^2]\leq(a+b)\mathbb E[V]-ab.
$$

Writing its mean as mu gives

$$
\mathrm{Var}(V)\leq(b-\mu)(\mu-a)\leq\frac{(b-a)^2}{4}.
$$

Therefore,

$$
\frac12\sum_h\left|\frac{dp_h(t)}{dt}\right|\leq\frac14\mathrm{osc}(v).
$$

Integrate along the path from zero to one and
apply the triangle inequality.

This yields the stated total variation bound.

**Q.E.D.**

### Remark 30.1 — Stronger Nonlinear Bound

The next section establishes a sharper bounded
expression that remains informative even for
large logarithmic perturbations.

---

## 31. Sharp Global Bound for Multiplicative Prior Perturbations

Suppose the original and alternative priors
have the same positive support.

Let their positive reweighting factors satisfy

$$
0<a\leq r_h\leq b<\infty.
$$

### Theorem 31.1 — Sharp Relative-Reweighting Bound

$$
D_{\mathrm{TV}}(p,q)\leq\frac{\sqrt b-\sqrt a}{\sqrt b+\sqrt a}.
$$

**Equation (14).**

### Proof

Let R be a random variable taking the value
r-h with probability p-h.

Define

$$
\mu=\mathbb E_p[R].
$$

Because R lies between a and b,

$$
a\leq\mu\leq b.
$$

If a equals b, all reweighting factors are
identical and the distance is zero.

Assume therefore that a is strictly smaller
than b.

By Theorem 15.1,

$$
D_{\mathrm{TV}}(p,q)=\frac{\mathbb E_p|R-\mu|}{2\mu}.
$$

The function

$$
r\longmapsto|r-\mu|
$$

is convex.

For every r in the interval from a to b,
convexity bounds its value by the straight
line joining its endpoint values:

$$
|r-\mu|\leq\frac{b-r}{b-a}(\mu-a)+\frac{r-a}{b-a}(b-\mu).
$$

Taking expectations and using the mean of R,

$$
\mathbb E_p|R-\mu|\leq\frac{2(b-\mu)(\mu-a)}{b-a}.
$$

Consequently,

$$
D_{\mathrm{TV}}(p,q)\leq\frac{(b-\mu)(\mu-a)}{\mu(b-a)}.
$$

Expand the numerator and divide by mu:

$$
\frac{(b-\mu)(\mu-a)}{\mu(b-a)}=\frac{a+b-\mu-ab/\mu}{b-a}.
$$

By the arithmetic-geometric mean inequality,

$$
\mu+\frac{ab}{\mu}\geq2\sqrt{ab}.
$$

Thus,

$$
D_{\mathrm{TV}}(p,q)\leq\frac{a+b-2\sqrt{ab}}{b-a}.
$$

Factor the numerator and denominator:

$$
a+b-2\sqrt{ab}=(\sqrt b-\sqrt a)^2.
$$

Also,

$$
b-a=(\sqrt b-\sqrt a)(\sqrt b+\sqrt a).
$$

Cancelling the positive common factor gives

$$
D_{\mathrm{TV}}(p,q)\leq\frac{\sqrt b-\sqrt a}{\sqrt b+\sqrt a}.
$$

**Q.E.D.**

### Theorem 31.2 — Sharpness of the Bound

The bound is attained by a two-point reweighting
distribution supported at a and b with mean

$$
\mu=\sqrt{ab}.
$$

### Proof

Choose the probability of the upper reweighting
factor to be

$$
P(R=b)=\frac{\sqrt{ab}-a}{b-a}.
$$

The remaining probability is assigned to a.

Both probabilities are valid because the geometric
mean lies between a and b.

The resulting expectation equals the geometric mean.

Since the reweighting distribution is supported
only at the endpoints, the convex interpolation
inequality in the preceding proof is an equality.

The arithmetic-geometric mean inequality is also
an equality because

$$
\mu=\frac{ab}{\mu}=\sqrt{ab}.
$$

Consequently, the complete bound is attained.

**Q.E.D.**

### Remark 31.1 — Normalised Prior Ratios

The construction can be realised through positive
prior weights.

A common positive scaling of every reweighting
factor does not change the resulting posterior.

Normalising the alternative prior therefore
does not alter the ratio between the largest
and smallest reweighting factors or the
attainable posterior distance.

---

## 32. Sharp Logarithmic Prior Perturbation Bound

Suppose the logarithmic weights change from
u to u plus v.

The corresponding multiplicative weight factors are

$$
r_h=e^{v_h}.
$$

Let

$$
R=\mathrm{osc}(v).
$$

### Theorem 32.1 — Global Hyperbolic-Tangent Bound

$$
D_{\mathrm{TV}}(p(u),p(u+v))\leq\tanh\left(\frac R4\right).
$$

**Equation (15).**

### Proof

The smallest and largest multiplicative factors are

$$
a=e^{\min_hv_h},\qquad b=e^{\max_hv_h}.
$$

By Theorem 31.1,

$$
D_{\mathrm{TV}}(p,q)\leq\frac{\sqrt{b/a}-1}{\sqrt{b/a}+1}.
$$

Since

$$
\frac ba=e^R,
$$

we obtain

$$
D_{\mathrm{TV}}(p,q)\leq\frac{e^{R/2}-1}{e^{R/2}+1}.
$$

The hyperbolic tangent satisfies

$$
\tanh(z)=\frac{e^{2z}-1}{e^{2z}+1}.
$$

Taking z equal to R divided by four proves the
stated inequality.

**Q.E.D.**

### Corollary 32.1 — Uniform Coordinate Perturbation Bound

If every logarithmic prior weight changes by
at most epsilon in absolute value,

$$
|v_h|\leq\varepsilon,
$$

then

$$
\mathrm{osc}(v)\leq2\varepsilon.
$$

Consequently,

$$
D_{\mathrm{TV}}(p,q)\leq\tanh(\varepsilon/2).
$$

### Corollary 32.2 — Small-Perturbation Behaviour

Since

$$
\tanh(z)\leq z
$$

for every nonnegative z,

$$
D_{\mathrm{TV}}(p,q)\leq\frac14\mathrm{osc}(v).
$$

This recovers the linear global bound of
Theorem 30.1.

### Corollary 32.3 — Prior-Ratio Condition Number

Define the relative perturbation ratio

$$
\kappa_r=\frac{\max_hr_h}{\min_hr_h}.
$$

Then

$$
D_{\mathrm{TV}}(p,q)\leq\frac{\sqrt{\kappa_r}-1}{\sqrt{\kappa_r}+1}.
$$

### Remark 32.1 — Support Restriction

These results require positive reweighting factors
on a common support.

They cannot be applied directly when a previously
supported history is assigned zero prior weight
or a previously excluded history is activated.

### Mathematical Interpretation

The sharp global bound depends only on relative
prior-weight changes.

It is independent of the particular fixed
Gaussian observation and its likelihood vector.

It therefore provides a rigorous worst-case
robustness statement over all observations
satisfying the positive-likelihood assumptions.

---

## 33. Prior-to-Posterior Total Variation Amplification

Consider arbitrary original and alternative priors,
including priors with different positive supports.

For the fixed observed likelihood vector, define

$$
m=\min_hL_h,\qquad M=\max_hL_h.
$$

Under the assumptions of this document,

$$
0<m\leq M<\infty.
$$

Define the likelihood condition ratio by

$$
\kappa=\frac Mm.
$$

### Theorem 33.1 — Likelihood-Dependent Lipschitz Bound

$$
D_{\mathrm{TV}}(T_L(\pi),T_L(\rho))\leq\kappa D_{\mathrm{TV}}(\pi,\rho).
$$

**Equation (16).**

### Proof

Let A be any subset of candidate histories.

The two posterior event probabilities are

$$
p(A)=\frac{\sum_{h\in A}\pi_hL_h}{Z_\pi}
$$

and

$$
q(A)=\frac{\sum_{h\in A}\rho_hL_h}{Z_\rho}.
$$

Using the normalisation identity for q,

$$
\sum_h\rho_hL_h(\mathbf{1}_A(h)-q(A))=0.
$$

Consequently,

$$
p(A)-q(A)=\frac{\sum_h(\pi_h-\rho_h)L_h(\mathbf{1}_A(h)-q(A))}{Z_\pi}.
$$

Define

$$
g_h=L_h(\mathbf{1}_A(h)-q(A)).
$$

For histories in A,

$$
0\leq g_h\leq M(1-q(A)).
$$

For histories outside A,

$$
-Mq(A)\leq g_h\leq0.
$$

Therefore, the range of g is at most M.

The bounded expectation perturbation theorem
gives

$$
\left|\sum_h(\pi_h-\rho_h)g_h\right|\leq M D_{\mathrm{TV}}(\pi,\rho).
$$

The evidence denominator satisfies

$$
Z_\pi=\sum_h\pi_hL_h\geq m.
$$

Consequently,

$$
|p(A)-q(A)|\leq\frac MmD_{\mathrm{TV}}(\pi,\rho).
$$

Taking the maximum over all historical subsets
and applying the event-based total variation
representation proves the result.

**Q.E.D.**

### Corollary 33.1 — Bounded Posterior Distance

Combining the preceding inequality with the
universal upper bound gives

$$
D_{\mathrm{TV}}(p,q)\leq\min\{1,\kappa D_{\mathrm{TV}}(\pi,\rho)\}.
$$

### Corollary 33.2 — Evidence-Dependent Refinement

The proof also establishes

$$
D_{\mathrm{TV}}(p,q)\leq\frac{M}{Z_\pi}D_{\mathrm{TV}}(\pi,\rho).
$$

Interchanging the original and alternative
priors gives

$$
D_{\mathrm{TV}}(p,q)\leq\frac{M}{\max\{Z_\pi,Z_\rho\}}D_{\mathrm{TV}}(\pi,\rho).
$$

### Corollary 33.3 — Reverse Bound

Apply Theorem 33.1 to the inverse updating
operator with reciprocal likelihoods.

Its condition ratio is also kappa.

Therefore,

$$
D_{\mathrm{TV}}(\pi,\rho)\leq\kappa D_{\mathrm{TV}}(p,q).
$$

Equivalently,

$$
\frac1\kappa D_{\mathrm{TV}}(\pi,\rho)\leq D_{\mathrm{TV}}(p,q).
$$

### Combined Two-Sided Bound

$$
\frac1\kappa D_{\mathrm{TV}}(\pi,\rho)\leq D_{\mathrm{TV}}(p,q)\leq\min\{1,\kappa D_{\mathrm{TV}}(\pi,\rho)\}.
$$

**Equation (17).**

### Remark 33.1 — Likelihood Scaling Invariance

Multiplying every historical likelihood by the
same positive constant leaves the condition
ratio unchanged.

The bound therefore applies to relative
likelihood representations as well as
normalised Gaussian densities.

### Remark 33.2 — Sharpness of the Lipschitz Constant

Consider two histories with relative likelihoods

$$
L_1=\kappa,\qquad L_2=1.
$$

Let the prior probability of the first history
change from zero to epsilon.

The prior total variation distance is epsilon.

The corresponding posterior distance is

$$
\frac{\kappa\varepsilon}{1+(\kappa-1)\varepsilon}.
$$

Dividing by the prior distance gives

$$
\frac{\kappa}{1+(\kappa-1)\varepsilon}.
$$

As epsilon approaches zero, this ratio approaches
kappa.

Thus the universal likelihood-dependent coefficient
cannot generally be reduced.

---

## 34. No Universal Contraction Under Bayesian Updating

Bayesian updating is not generally a contraction
in total variation distance.

A small change in prior probability may produce
either a larger or a smaller change in posterior
probability.

### Worked Example 34.1 — Amplification

Consider two candidate histories with relative
likelihoods

$$
L_1=100,\qquad L_2=1.
$$

Let their original prior distribution be

$$
\pi=(0.001,0.999)^\top.
$$

Let the alternative prior be

$$
\rho=(0.002,0.998)^\top.
$$

The prior total variation distance is

$$
D_{\mathrm{TV}}(\pi,\rho)=0.001.
$$

The original posterior probability of the first
history is

$$
p_1=\frac{0.001(100)}{0.001(100)+0.999}.
$$

Numerically,

$$
p_1\approx0.090991811.
$$

The alternative posterior probability is

$$
q_1=\frac{0.002(100)}{0.002(100)+0.998}.
$$

Numerically,

$$
q_1\approx0.166944908.
$$

For binary distributions, total variation equals
the absolute difference in either corresponding
probability coordinate.

Consequently,

$$
D_{\mathrm{TV}}(p,q)\approx0.075953097.
$$

The posterior distance is approximately 75.95
times the prior distance.

### Worked Example 34.2 — Attenuation

Retain the same likelihood ratio.

Choose

$$
\pi=(0.5,0.5)^\top
$$

and

$$
\rho=(0.75,0.25)^\top.
$$

The prior distance is

$$
D_{\mathrm{TV}}(\pi,\rho)=0.25.
$$

The corresponding first-history posterior
probabilities are

$$
p_1=\frac{100}{101}
$$

and

$$
q_1=\frac{300}{301}.
$$

Therefore,

$$
D_{\mathrm{TV}}(p,q)=\frac{200}{30401}\approx0.006578731.
$$

The posterior probability difference is much
smaller than the prior probability difference.

### Conclusion

The same relative likelihood vector can amplify
one prior perturbation and attenuate another.

The effect depends on the original probability
distribution and the direction of perturbation.

Therefore, Bayesian updating must not be described
as universally reducing prior sensitivity.

---

## 35. Binary Prior Sensitivity in Closed Form

For two historical hypotheses, let the original
prior probability of history a be alpha.

Let its alternative prior probability be beta.

Define the positive likelihood ratio

$$
B=\frac{L_a}{L_b}.
$$

The posterior probability associated with a
generic prior probability t is

$$
f(t)=\frac{Bt}{1+(B-1)t}.
$$

### Theorem 35.1 — Exact Binary Posterior Difference

$$
f(\beta)-f(\alpha)=\frac{B(\beta-\alpha)}{[1+(B-1)\alpha][1+(B-1)\beta]}.
$$

### Proof

Subtract the two rational expressions:

$$
f(\beta)-f(\alpha)=\frac{B\beta}{1+(B-1)\beta}-\frac{B\alpha}{1+(B-1)\alpha}.
$$

Using a common denominator, the numerator is

$$
B\beta[1+(B-1)\alpha]-B\alpha[1+(B-1)\beta].
$$

The terms containing alpha times beta cancel.

The remaining numerator is

$$
B(\beta-\alpha).
$$

This establishes the formula.

**Q.E.D.**

### Corollary 35.1 — Exact Binary Total Variation

$$
D_{\mathrm{TV}}(p,q)=\frac{B|\beta-\alpha|}{[1+(B-1)\alpha][1+(B-1)\beta]}.
$$

### Theorem 35.2 — Binary Probability-Scale Derivative

$$
f'(t)=\frac{B}{[1+(B-1)t]^2}.
$$

### Proof

Apply the quotient rule:

$$
f'(t)=\frac{B[1+(B-1)t]-Bt(B-1)}{[1+(B-1)t]^2}.
$$

The terms containing t cancel.

The remaining numerator is B.

**Q.E.D.**

### Corollary 35.2 — Maximum Binary Probability-Scale Sensitivity

Over the complete unit interval,

$$
\max_{0\leq t\leq1}f'(t)=\max\{B,1/B\}.
$$

If B is greater than one, the derivative is
largest at t equal to zero.

If B is smaller than one, the derivative is
largest at t equal to one.

### Remark 35.1 — Dependence on Parameterisation

A sensitivity derivative with respect to an ordinary
prior probability is different from a derivative
with respect to logarithmic prior odds.

The former may be arbitrarily large as the
likelihood ratio increases.

The latter possesses a universal bound.

---

## 36. Binary Log-Odds Sensitivity

Define the logarithmic prior odds by

$$
u=\log\frac{\alpha}{1-\alpha},
$$

where alpha lies strictly between zero and one.

The posterior probability of history a is

$$
p(u)=\frac1{1+e^{-(u+\log B)}}.
$$

### Theorem 36.1 — Logistic Sensitivity

$$
\frac{dp}{du}=p(1-p).
$$

### Proof

Differentiating the logistic expression gives

$$
\frac{dp}{du}=\frac{e^{-(u+\log B)}}{[1+e^{-(u+\log B)}]^2}.
$$

The posterior complement is

$$
1-p=\frac{e^{-(u+\log B)}}{1+e^{-(u+\log B)}}.
$$

Multiplying p by its complement reproduces the
derivative.

**Q.E.D.**

### Corollary 36.1 — Maximum Sensitivity at Posterior Ambiguity

$$
\max_u\frac{dp}{du}=\frac14.
$$

The maximum occurs at

$$
u+\log B=0,
$$

which is exactly the posterior tie condition.

### Corollary 36.2 — Extreme Posterior Concentration

As the posterior probability approaches zero
or one,

$$
\frac{dp}{du}\longrightarrow0.
$$

### Mathematical Interpretation

Moderate changes in prior log-odds have their
largest local effect when the combined historical
evidence and prior odds are near a decision tie.

They have smaller local effects when the posterior
is already strongly concentrated.

This result does not imply that arbitrarily
large prior changes cannot reverse a concentrated
posterior.

---

## 37. Relative Entropy Under Logarithmic Prior Perturbations

Assume a common positive support.

Let

$$
p=p(u),\qquad q=p(u+v).
$$

### Definition 37.1 — Posterior Relative Entropy

$$
D_{\mathrm{KL}}(p\Vert q)=\sum_hp_h\log\frac{p_h}{q_h}.
$$

### Theorem 37.1 — Log-Partition Representation

$$
D_{\mathrm{KL}}(p(u)\Vert p(u+v))=F(u+v)-F(u)-p(u)^\top v.
$$

**Equation (18).**

### Proof

The posterior logarithms satisfy

$$
\log p_h(u)=u_h+\log L_h-F(u).
$$

Similarly,

$$
\log p_h(u+v)=u_h+v_h+\log L_h-F(u+v).
$$

Subtracting gives

$$
\log\frac{p_h(u)}{p_h(u+v)}=F(u+v)-F(u)-v_h.
$$

Multiply by p-h and sum over the support.

Because the posterior is normalised,

$$
D_{\mathrm{KL}}(p(u)\Vert p(u+v))=F(u+v)-F(u)-\sum_hp_h(u)v_h.
$$

This proves the stated representation.

**Q.E.D.**

### Mathematical Interpretation

Posterior relative entropy is the Bregman
divergence of the convex log-partition function
with the argument ordering shown above.

### Corollary 37.1 — Local Quadratic Relative Entropy

By the second-order Taylor expansion,

$$
D_{\mathrm{KL}}(p(u)\Vert p(u+v))=\frac12v^\top J(u)v+O(\|v\|_2^3).
$$

Equivalently,

$$
D_{\mathrm{KL}}(p(u)\Vert p(u+v))=\frac12\mathrm{Var}_{p(u)}(v_H)+O(\|v\|_2^3).
$$

### Theorem 37.2 — Global Euclidean Relative Entropy Bound

$$
D_{\mathrm{KL}}(p(u)\Vert p(u+v))\leq\frac14\|v\|_2^2.
$$

### Proof

Define the scalar function

$$
g(t)=F(u+tv).
$$

Its first derivative is

$$
g'(t)=p(u+tv)^\top v.
$$

Its second derivative is

$$
g''(t)=v^\top J(u+tv)v.
$$

Taylor's theorem with integral remainder gives

$$
g(1)-g(0)-g'(0)=\int_0^1(1-t)g''(t)\,dt.
$$

The left-hand side is the relative entropy
established in Theorem 37.1.

By the spectral bound,

$$
g''(t)\leq\frac12\|v\|_2^2.
$$

Consequently,

$$
D_{\mathrm{KL}}(p\Vert q)\leq\frac12\|v\|_2^2\int_0^1(1-t)\,dt.
$$

The integral equals one-half.

This proves the result.

**Q.E.D.**

### Corollary 37.2 — Oscillation-Based Relative Entropy Bound

The weighted variance bound establishes

$$
g''(t)\leq\frac{\mathrm{osc}(v)^2}{4}.
$$

Using the same integral remainder formula gives

$$
D_{\mathrm{KL}}(p\Vert q)\leq\frac{\mathrm{osc}(v)^2}{8}.
$$

### Remark 37.1 — Support Changes

If an alternative prior removes a history
receiving positive original posterior probability,
the divergence from the original posterior
to the alternative posterior becomes infinite.

Total variation remains finite and bounded
between zero and one.

This is one practical reason total variation
is useful for comparing priors with changing
positive support.

---

## 38. Maximum-Posterior Historical Decisions

Let a denote a unique maximum-posterior history
under the original posterior p.

Thus,

$$
p_a>p_b
$$

for every b different from a.

Assume at least two candidate histories exist.

### Definition 38.1 — Posterior Classification Margin

Define

$$
\gamma=p_a-\max_{b\neq a}p_b.
$$

By uniqueness,

$$
\gamma>0.
$$

The margin measures the smallest probability
advantage of the selected history over any
competing candidate.

### Theorem 38.1 — Total Variation MAP Stability

If

$$
D_{\mathrm{TV}}(p,q)<\frac\gamma2,
$$

then a remains the unique maximum-posterior
history under q.

**Equation (19).**

### Proof

The individual coordinate bound gives

$$
q_a\geq p_a-D_{\mathrm{TV}}(p,q).
$$

For every competing history b,

$$
q_b\leq p_b+D_{\mathrm{TV}}(p,q).
$$

Subtracting,

$$
q_a-q_b\geq p_a-p_b-2D_{\mathrm{TV}}(p,q).
$$

Since every pairwise margin is at least gamma,

$$
q_a-q_b\geq\gamma-2D_{\mathrm{TV}}(p,q).
$$

Under the stated strict inequality, the
right-hand side is positive.

Consequently,

$$
q_a>q_b
$$

for every competing history.

Thus a remains the unique MAP history.

**Q.E.D.**

### Remark 38.1 — Strict Inequality Is Necessary for Guaranteed Uniqueness

At equality in the stability threshold, a
posterior tie may occur.

Therefore, replacing the strict inequality
with a non-strict inequality would not
guarantee a unique MAP result.

---

## 39. Exact Total Variation Distance to a MAP Boundary

The previous theorem provides a sufficient
stability condition.

The following result establishes that its
radius is exact when arbitrary posterior
perturbations are permitted.

### Theorem 39.1 — Sharp MAP Stability Radius

Let a be the unique maximum-posterior history
with margin gamma.

Then

$$
\min_{q:\exists b\neq a,\ q_b\geq q_a}D_{\mathrm{TV}}(p,q)=\frac\gamma2.
$$

**Equation (20).**

### Proof of the Lower Bound

Suppose q contains a competing history b
satisfying

$$
q_b\geq q_a.
$$

By Theorem 38.1,

$$
q_a-q_b\geq\gamma-2D_{\mathrm{TV}}(p,q).
$$

Since the left-hand side is nonpositive,

$$
\gamma-2D_{\mathrm{TV}}(p,q)\leq0.
$$

Consequently,

$$
D_{\mathrm{TV}}(p,q)\geq\frac\gamma2.
$$

### Proof of Attainability

Choose a competing history b attaining the
second-largest original posterior probability.

Then

$$
p_a-p_b=\gamma.
$$

Construct q by transferring probability mass
gamma divided by two from history a to
history b:

$$
q_a=p_a-\frac\gamma2
$$

and

$$
q_b=p_b+\frac\gamma2.
$$

All remaining posterior coordinates are unchanged.

The construction remains inside the probability
simplex because the transferred mass is at most
the original probability of history a.

The two modified coordinates satisfy

$$
q_a=q_b=\frac{p_a+p_b}{2}.
$$

Thus the original unique MAP decision is lost.

Only two coordinates change, each by the
same absolute amount.

Therefore,

$$
D_{\mathrm{TV}}(p,q)=\frac12\left(\frac\gamma2+\frac\gamma2\right)=\frac\gamma2.
$$

The lower bound is attained.

**Q.E.D.**

### Corollary 39.1 — Attainability Through Prior Changes

Under strictly positive likelihoods, every valid
posterior distribution corresponds to a unique
valid prior by Theorem 7.1.

Consequently, the boundary posterior constructed
above can be realised by an alternative prior
when arbitrary prior support changes are allowed.

### Remark 39.1 — Restricted Perturbation Families

If prior changes must satisfy additional scientific,
physical or support constraints, the constructed
boundary posterior may not be admissible.

The exact stability radius for that restricted
family may therefore be larger.

---

## 40. Exact MAP Stability Under a Specified Prior Change

The MAP decision depends on the unnormalised
historical posterior scores

$$
s_h=\pi_hL_h.
$$

For the alternative prior, define

$$
s_h'=\rho_hL_h.
$$

### Theorem 40.1 — Necessary and Sufficient MAP Preservation

A history a remains the unique MAP history
under the alternative prior if and only if

$$
\rho_aL_a>\rho_bL_b
$$

for every competing history b.

### Proof

The alternative posterior satisfies

$$
q_h=\frac{\rho_hL_h}{Z_\rho}.
$$

The evidence denominator is common to every
history and strictly positive.

Consequently,

$$
q_a>q_b\iff\rho_aL_a>\rho_bL_b.
$$

Requiring this condition for every competing
history proves both necessity and sufficiency.

**Q.E.D.**

### Corollary 40.1 — Relative Reweighting Criterion

When the original and alternative priors
share the same positive support, history a
remains uniquely optimal precisely when

$$
p_ar_a>p_br_b
$$

for every supported competitor.

### Corollary 40.2 — Logarithmic Stability Criterion

For a finite logarithmic prior perturbation v,

$$
\log\frac{p_a}{p_b}>v_b-v_a
$$

for every supported competing history.

This condition is exact rather than merely
a sufficient norm-based approximation.

---

## 41. Worst-Case MAP Stability Under Bounded Logarithmic Perturbations

Assume at least two positively supported histories.

Let a be the unique original MAP history.

Define the minimum supported log-odds margin by

$$
\eta=\min_{b\in S,\ b\neq a}\log\frac{p_a}{p_b}.
$$

Since a is uniquely optimal,

$$
\eta>0.
$$

Consider all logarithmic prior perturbations
satisfying

$$
\mathrm{osc}(v)\leq R.
$$

### Theorem 41.1 — Exact Oscillation-Based Robustness Condition

History a remains uniquely MAP under every
admissible perturbation if and only if

$$
R<\eta.
$$

**Equation (21).**

### Proof of Sufficiency

For every competitor,

$$
v_b-v_a\leq\mathrm{osc}(v)\leq R.
$$

The revised posterior log-odds satisfy

$$
\log\frac{q_a}{q_b}=\log\frac{p_a}{p_b}+v_a-v_b.
$$

Therefore,

$$
\log\frac{q_a}{q_b}\geq\eta-R.
$$

If R is strictly smaller than eta, the
right-hand side is positive.

Every competing history retains smaller
posterior probability.

Hence a remains uniquely MAP.

### Proof of Necessity

Suppose

$$
R\geq\eta.
$$

Choose a competitor b attaining the minimum
original log-odds margin.

Construct a perturbation satisfying

$$
v_a=0,\qquad v_b=\eta,
$$

with every other supported perturbation
coordinate equal to zero.

Its oscillation is eta and therefore does
not exceed R.

The revised pairwise log-odds become

$$
\log\frac{q_a}{q_b}=\eta-\eta=0.
$$

Consequently,

$$
q_a=q_b.
$$

The original history is no longer uniquely
MAP.

Thus robustness under every admissible
perturbation requires R to be strictly
smaller than eta.

**Q.E.D.**

### Corollary 41.1 — Uniform Logarithmic Weight Perturbations

If the admissible family is

$$
\|v\|_\infty\leq\varepsilon,
$$

then unique MAP preservation under every
admissible perturbation holds precisely when

$$
2\varepsilon<\eta.
$$

### Proof

Every admissible perturbation has oscillation
at most twice epsilon.

Conversely, the maximum adverse pairwise change
of twice epsilon is attained by setting the
selected history's perturbation to negative
epsilon and a competitor's perturbation to
positive epsilon.

The result follows from Theorem 41.1.

**Q.E.D.**

### Remark 41.1 — Single Supported History

When only one history is positively supported,
every finite logarithmic perturbation on that
fixed support leaves its posterior probability
equal to one.

The supported pairwise margin is then unnecessary.

---

## 42. Exact Robustness Radius in Prior Total Variation

Posterior total variation stability measures
perturbations after Bayesian updating.

A different question is how much the original
prior must change before its MAP decision
can be lost.

Assume K is at least two.

Let a be the unique original MAP history.

Define

$$
s_h=\pi_hL_h.
$$

For each competitor b, define the positive
unnormalised score margin

$$
g_{ab}=\pi_aL_a-\pi_bL_b.
$$

### Theorem 42.1 — Pairwise Prior Robustness Radius

The minimum prior total variation perturbation
required to make competitor b at least as
probable as history a is

$$
\varepsilon_{ab}=\frac{\pi_aL_a-\pi_bL_b}{L_a+L_b}.
$$

**Equation (22).**

### Proof of the Lower Bound

Let rho be an alternative prior satisfying

$$
D_{\mathrm{TV}}(\pi,\rho)=\varepsilon.
$$

By the individual probability bound,

$$
\rho_a\geq\pi_a-\varepsilon
$$

and

$$
\rho_b\leq\pi_b+\varepsilon.
$$

Multiply by the corresponding positive
likelihoods and subtract:

$$
\rho_aL_a-\rho_bL_b\geq\pi_aL_a-\pi_bL_b-\varepsilon(L_a+L_b).
$$

For competitor b to attain or exceed a,
the left-hand side must be nonpositive.

Therefore,

$$
\varepsilon(L_a+L_b)\geq\pi_aL_a-\pi_bL_b.
$$

Dividing by the positive likelihood sum gives

$$
\varepsilon\geq\frac{\pi_aL_a-\pi_bL_b}{L_a+L_b}.
$$

### Proof of Attainability

Let

$$
\delta=\frac{\pi_aL_a-\pi_bL_b}{L_a+L_b}.
$$

Since the original score margin is positive,

$$
\delta>0.
$$

Furthermore,

$$
\delta\leq\pi_a.
$$

Transfer probability mass delta from the
originally selected history to competitor b:

$$
\rho_a=\pi_a-\delta
$$

and

$$
\rho_b=\pi_b+\delta.
$$

All other prior coordinates remain unchanged.

The resulting prior is valid because no
negative probability is introduced and
the total mass remains one.

The new score difference is

$$
\rho_aL_a-\rho_bL_b=g_{ab}-\delta(L_a+L_b).
$$

By the definition of delta, this equals zero.

The competitor therefore ties history a.

The prior total variation distance is exactly
the transferred mass delta.

Thus the lower bound is attained.

**Q.E.D.**

### Theorem 42.2 — Exact Multiclass Prior Robustness Radius

$$
\varepsilon_{\mathrm{MAP}}=\min_{b\neq a}\frac{\pi_aL_a-\pi_bL_b}{L_a+L_b}.
$$

**Equation (23).**

### Proof

The original unique MAP history is lost precisely
when at least one competitor attains or exceeds
its revised score.

For each competitor, Theorem 42.1 establishes
the exact minimum perturbation needed to
reach that boundary.

Taking the minimum over all competitors gives
the nearest decision boundary in prior total
variation distance.

**Q.E.D.**

### Corollary 42.1 — Robust Prior Neighbourhood

For every alternative prior satisfying

$$
D_{\mathrm{TV}}(\pi,\rho)<\varepsilon_{\mathrm{MAP}},
$$

the original MAP history remains uniquely optimal.

At the boundary radius, a tie or loss of
the original unique MAP decision is possible.

### Remark 42.1 — Support Changes Are Permitted

This theorem considers the complete probability
simplex.

It permits transferring positive mass to a
previously excluded historical hypothesis.

Under a fixed-support restriction, competitors
outside that support must be excluded from
the boundary optimisation.

### Remark 42.2 — Scaling Invariance

Multiplying every likelihood by the same
positive constant does not alter the robustness
radius.

The common scaling cancels from both numerator
and denominator.

### Implementation Status

The exact prior robustness radius is a derived
mathematical result.

RBIA v0.1.3 does not currently calculate it
through a public diagnostic.

---

## 43. Worked Exact Prior Robustness Example

Consider three candidate historical hypotheses
with prior probabilities

$$
\pi=(0.5,0.3,0.2)^\top.
$$

Let their relative likelihoods be

$$
L=(2,1,0.5)^\top.
$$

### 43.1 — Original Historical Scores

The unnormalised posterior scores are

$$
s=(1,0.3,0.1)^\top.
$$

The first history is uniquely MAP.

The evidence normalisation factor is

$$
Z_\pi=1.4.
$$

Consequently,

$$
p=\left(\frac57,\frac3{14},\frac1{14}\right)^\top.
$$

### 43.2 — Posterior-Space Stability Radius

The largest competing posterior probability is

$$
p_2=\frac3{14}.
$$

The posterior margin is

$$
\gamma=\frac57-\frac3{14}=\frac12.
$$

The exact posterior total variation boundary
radius is therefore

$$
\frac\gamma2=\frac14.
$$

### 43.3 — Prior Boundary Against History Two

By Theorem 42.1,

$$
\varepsilon_{12}=\frac{0.5(2)-0.3(1)}{2+1}.
$$

Therefore,

$$
\varepsilon_{12}=\frac7{30}\approx0.233333333.
$$

### 43.4 — Prior Boundary Against History Three

Similarly,

$$
\varepsilon_{13}=\frac{0.5(2)-0.2(0.5)}{2+0.5}.
$$

Thus,

$$
\varepsilon_{13}=\frac9{25}=0.36.
$$

### 43.5 — Exact Prior Robustness Radius

The smaller boundary is associated with
history two.

Consequently,

$$
\varepsilon_{\mathrm{MAP}}=\frac7{30}.
$$

Every valid alternative prior strictly closer
than this distance preserves history one
as the unique MAP result.

### 43.6 — Constructing the Boundary Prior

Transfer mass seven-thirtieths from the
first history to the second history.

The alternative prior becomes

$$
\rho=\left(\frac4{15},\frac8{15},\frac15\right)^\top.
$$

The revised historical scores are

$$
s'=\left(\frac8{15},\frac8{15},\frac1{10}\right)^\top.
$$

The first two scores are equal.

The revised posterior is

$$
q=\left(\frac{16}{35},\frac{16}{35},\frac3{35}\right)^\top.
$$

Thus the original unique MAP decision has
been replaced by a tie.

The prior perturbation distance is exactly

$$
D_{\mathrm{TV}}(\pi,\rho)=\frac7{30}.
$$

### Mathematical Interpretation

Posterior-space and prior-space stability radii
are different mathematical quantities.

The first measures how far a posterior can
move before its largest coordinate loses
unique optimality.

The second measures how far the prior can
move before Bayesian updating reaches a
classification boundary.

---

## 44. Prior Sensitivity Under Observational Equivalence

Suppose histories a and b are observationally
equivalent under the available measurement model.

Then

$$
L_a(x)=L_b(x)
$$

for every possible available observation.

### Theorem 44.1 — Prior-Determined Internal Odds

For positive prior probabilities,

$$
\frac{p_a(x)}{p_b(x)}=\frac{\pi_a}{\pi_b}.
$$

Under the alternative prior,

$$
\frac{q_a(x)}{q_b(x)}=\frac{\rho_a}{\rho_b}.
$$

### Proof

The common historical likelihood cancels
from the corresponding posterior odds.

**Q.E.D.**

### Corollary 44.1 — Persistent Prior Dependence

Additional independent observations governed by
the same equivalent conditional laws cannot
remove the dependence of internal historical
odds on prior assumptions.

### Theorem 44.2 — Exact Within-Class Probability Distribution

Let C be an observational equivalence class
with positive prior mass.

Define

$$
\Pi_C=\sum_{h\in C}\pi_h.
$$

The conditional posterior within the class is

$$
P_\pi(H_h\mid X=x,H\in C)=\frac{\pi_h}{\Pi_C}.
$$

The corresponding conditional distribution
under the alternative prior is

$$
P_\rho(H_h\mid X=x,H\in C)=\frac{\rho_h}{\sum_{g\in C}\rho_g},
$$

provided the alternative class prior mass is
also positive.

### Mathematical Interpretation

When observations cannot discriminate among
members of an equivalence class, internal
historical uncertainty is controlled entirely
by the specified relative prior probabilities.

See [Structural Identifiability](09-identifiability.md).

---

## 45. Sensitivity Decomposition Across Equivalence Classes

Let the historical space be partitioned into
observational equivalence classes C-c.

Define the original and alternative posterior
class masses by

$$
P_c=\sum_{h\in C_c}p_h,\qquad Q_c=\sum_{h\in C_c}q_h.
$$

For each class with positive posterior mass,
define the corresponding normalised internal
distribution.

### Theorem 45.1 — Aggregation Cannot Increase Total Variation

$$
D_{\mathrm{TV}}(P,Q)\leq D_{\mathrm{TV}}(p,q).
$$

### Proof

For each class,

$$
|P_c-Q_c|=\left|\sum_{h\in C_c}(p_h-q_h)\right|.
$$

By the triangle inequality,

$$
|P_c-Q_c|\leq\sum_{h\in C_c}|p_h-q_h|.
$$

Summing over the partition and dividing by
two gives

$$
D_{\mathrm{TV}}(P,Q)\leq D_{\mathrm{TV}}(p,q).
$$

**Q.E.D.**

### Corollary 45.1 — Stable Class Inference With Unstable Members

It is possible for the posterior equivalence-class
probabilities to remain unchanged while the
individual historical posterior probabilities
change substantially.

### Theorem 45.2 — Exact Sensitivity With Fixed Class Masses

Suppose

$$
P_c=Q_c
$$

for every equivalence class.

For each class of positive mass, define the
internal distributions p-c and q-c.

Then

$$
D_{\mathrm{TV}}(p,q)=\sum_{c:P_c>0}P_cD_{\mathrm{TV}}(p_c,q_c).
$$

### Proof

Within each positive-mass class,

$$
p_h=P_cp_{h\mid c}
$$

and

$$
q_h=P_cq_{h\mid c}.
$$

The contribution of that class to total
variation is

$$
\frac12\sum_{h\in C_c}|p_h-q_h|=\frac{P_c}{2}\sum_{h\in C_c}|p_{h\mid c}-q_{h\mid c}|.
$$

This equals the class mass multiplied by its
internal total variation distance.

Summing over the positive-mass classes
establishes the result.

**Q.E.D.**

### Mathematical Interpretation

The diagnostic may reveal substantial prior
sensitivity at the level of individual historical
labels even when the identifiable observational
classes remain stable.

This distinction is relevant when interpreting
non-identifiable historical models.

---

## 46. Missing Measurements and Prior Sensitivity

Suppose the measurement likelihood is evaluated
using an observed-feature set O.

### Theorem 46.1 — All-Missing Prior Sensitivity

If

$$
O=\varnothing,
$$

then

$$
D_{\mathrm{TV}}(p,q)=D_{\mathrm{TV}}(\pi,\rho).
$$

### Proof

The empty observation likelihood satisfies

$$
L_h=1
$$

for every history.

Consequently,

$$
p_h=\frac{\pi_h}{\sum_g\pi_g}=\pi_h.
$$

Similarly,

$$
q_h=\rho_h.
$$

Substituting into the definition of total
variation proves the result.

**Q.E.D.**

### Corollary 46.1 — Completely Equivalent Measurement Models

If all supported candidate histories possess
the same observed measurement likelihood
under both priors, the posterior distributions
equal their respective priors.

Their sensitivity is exactly the prior
total variation distance.

### Remark 46.1 — Feature Removal Is Not Pointwise Sensitivity Monotone

Removing features reduces available historical
measurement information under the specified model.

However, it does not follow that posterior total
variation between two fixed priors must increase
for every realised observation.

As established in Section 34, likelihoods can
either amplify or attenuate prior differences.

Removing a feature may eliminate an amplifying
or attenuating likelihood contribution.

The resulting posterior sensitivity may therefore
increase or decrease.

### Remark 46.2 — Informative Missingness

If the missingness pattern itself supplies
historical evidence, the likelihood comparison
must include the appropriate missingness factors.

The measurement-only diagnostic does not
automatically measure sensitivity under such
an extended observation model.

---

## 47. Expected Posterior Sensitivity Under the Generative Model

Let the conditional observation distributions
possess densities L-h with respect to a common
dominating measure.

Define the marginal observation densities

$$
f_\pi(x)=\sum_h\pi_hL_h(x)
$$

and

$$
f_\rho(x)=\sum_h\rho_hL_h(x).
$$

The corresponding conditional posterior
distributions are p(x) and q(x).

### Theorem 47.1 — Joint Historical-Observation Total Variation

The total variation distance between the two
joint historical-observation distributions is

$$
D_{\mathrm{TV}}(P_\pi(H,X),P_\rho(H,X))=D_{\mathrm{TV}}(\pi,\rho).
$$

### Proof

The two joint densities are

$$
\pi_hL_h(x)
$$

and

$$
\rho_hL_h(x).
$$

Their total variation distance is

$$
\frac12\sum_h\int|\pi_hL_h(x)-\rho_hL_h(x)|\,dx.
$$

Because likelihood densities are nonnegative,

$$
|\pi_hL_h(x)-\rho_hL_h(x)|=|\pi_h-\rho_h|L_h(x).
$$

Each conditional density integrates to one.

Consequently, the joint distance becomes

$$
\frac12\sum_h|\pi_h-\rho_h|.
$$

This is precisely the prior total variation
distance.

**Q.E.D.**

### Corollary 47.1 — Marginal Observation Contraction

$$
D_{\mathrm{TV}}(f_\pi,f_\rho)\leq D_{\mathrm{TV}}(\pi,\rho).
$$

### Proof

By the triangle inequality,

$$
|f_\pi(x)-f_\rho(x)|\leq\sum_h|\pi_h-\rho_h|L_h(x).
$$

Integrating and multiplying by one-half gives
the stated inequality.

**Q.E.D.**

### Theorem 47.2 — Expected Posterior Sensitivity Bound

Under the original prior predictive observation law,

$$
\mathbb E_{X\sim f_\pi}[D_{\mathrm{TV}}(p(X),q(X))]\leq D_{\mathrm{TV}}(\pi,\rho)+D_{\mathrm{TV}}(f_\pi,f_\rho).
$$

Consequently,

$$
\mathbb E_{X\sim f_\pi}[D_{\mathrm{TV}}(p(X),q(X))]\leq\min\{1,2D_{\mathrm{TV}}(\pi,\rho)\}.
$$

**Equation (24).**

### Proof

Bayes' theorem gives

$$
f_\pi(x)p_h(x)=\pi_hL_h(x)
$$

and

$$
f_\rho(x)q_h(x)=\rho_hL_h(x).
$$

At each observation, write

$$
f_\pi(p_h-q_h)=(\pi_h-\rho_h)L_h+(f_\rho-f_\pi)q_h.
$$

Taking absolute values and applying the
triangle inequality,

$$
f_\pi|p_h-q_h|\leq|\pi_h-\rho_h|L_h+|f_\rho-f_\pi|q_h.
$$

Sum over the historical coordinates.

Using the normalisation of q,

$$
f_\pi\sum_h|p_h-q_h|\leq\sum_h|\pi_h-\rho_h|L_h+|f_\rho-f_\pi|.
$$

Integrate over observations and multiply by
one-half.

The first term integrates to the prior total
variation distance.

The second term integrates to the marginal
observation total variation distance.

This proves the first inequality.

The second follows from Corollary 47.1 and
the universal bound of one.

**Q.E.D.**

### Remark 47.1 — Pointwise Versus Expected Sensitivity

The preceding result is an average under the
specified prior predictive distribution.

It does not contradict the potentially large
pointwise sensitivity amplification established
in Section 34.

A particular observation may be highly sensitive
to prior perturbations even when the expected
sensitivity is small.

---

## 48. Relative Entropy Decomposition Under a Shared Likelihood Model

Assume the original prior support is contained
in the alternative prior support.

This ensures finite prior relative entropy.

### Theorem 48.1 — Prior Relative Entropy Decomposition

$$
D_{\mathrm{KL}}(\pi\Vert\rho)=D_{\mathrm{KL}}(f_\pi\Vert f_\rho)+\mathbb E_{X\sim f_\pi}[D_{\mathrm{KL}}(p(X)\Vert q(X))].
$$

**Equation (25).**

### Proof

The two joint historical-observation densities
are

$$
P_\pi(h,x)=\pi_hL_h(x)
$$

and

$$
P_\rho(h,x)=\rho_hL_h(x).
$$

Their ratio on the positive original support is

$$
\frac{P_\pi(h,x)}{P_\rho(h,x)}=\frac{\pi_h}{\rho_h}.
$$

Consequently, the joint relative entropy is

$$
D_{\mathrm{KL}}(P_\pi\Vert P_\rho)=\sum_{h:\pi_h>0}\int\pi_hL_h(x)\log\frac{\pi_h}{\rho_h}\,dx.
$$

Each conditional density integrates to one.

Hence,

$$
D_{\mathrm{KL}}(P_\pi\Vert P_\rho)=D_{\mathrm{KL}}(\pi\Vert\rho).
$$

Alternatively, factor each joint density into
its observation marginal and historical
posterior:

$$
P_\pi(h,x)=f_\pi(x)p_h(x)
$$

and

$$
P_\rho(h,x)=f_\rho(x)q_h(x).
$$

The logarithmic joint density ratio becomes

$$
\log\frac{P_\pi(h,x)}{P_\rho(h,x)}=\log\frac{f_\pi(x)}{f_\rho(x)}+\log\frac{p_h(x)}{q_h(x)}.
$$

Taking expectation under the original joint
distribution gives the sum of marginal
observation relative entropy and expected
posterior relative entropy.

Equating the two expressions for the joint
divergence proves the theorem.

**Q.E.D.**

### Corollary 48.1 — Expected Relative Entropy Contraction

Since relative entropy is nonnegative,

$$
\mathbb E_{X\sim f_\pi}[D_{\mathrm{KL}}(p(X)\Vert q(X))]\leq D_{\mathrm{KL}}(\pi\Vert\rho).
$$

### Remark 48.1 — Correct Interpretation

This is an expected relative entropy inequality.

It does not establish pointwise contraction
for every possible observation.

The complete information-theoretic foundations
are developed in

[Information Theory](12-information.md).

---

## 49. Expected Decision Risk Under Prior Perturbations

Let the finite decision action space be A.

Assume a bounded nonnegative loss function

$$
0\leq\mathcal L(a,H_h)\leq L_{\max}.
$$

Define the posterior risk of an action by

$$
R_p(a)=\sum_hp_h\mathcal L(a,H_h).
$$

The optimal posterior risk is

$$
R_p^\ast=\min_{a\in\mathcal A}R_p(a).
$$

### Theorem 49.1 — Action Risk Sensitivity

For every fixed action,

$$
|R_p(a)-R_q(a)|\leq L_{\max}D_{\mathrm{TV}}(p,q).
$$

### Proof

Apply the bounded expectation perturbation
theorem to the loss associated with the
specified action.

Its range is at most L-max.

**Q.E.D.**

### Theorem 49.2 — Optimal Risk Sensitivity

$$
|R_p^\ast-R_q^\ast|\leq L_{\max}D_{\mathrm{TV}}(p,q).
$$

### Proof

Let a-p be an optimal action under p.

Then

$$
R_q^\ast\leq R_q(a_p).
$$

By Theorem 49.1,

$$
R_q(a_p)\leq R_p(a_p)+L_{\max}D_{\mathrm{TV}}(p,q).
$$

Since a-p is optimal under p,

$$
R_q^\ast\leq R_p^\ast+L_{\max}D_{\mathrm{TV}}(p,q).
$$

Interchanging p and q gives the reverse
inequality.

Combining them proves the result.

**Q.E.D.**

### Corollary 49.1 — Decision Regret Bound

If a-p is chosen using the original posterior
but performance is evaluated under the
alternative posterior,

$$
0\leq R_q(a_p)-R_q^\ast\leq2L_{\max}D_{\mathrm{TV}}(p,q).
$$

### Proof

Decompose the regret as

$$
R_q(a_p)-R_q^\ast=[R_q(a_p)-R_p(a_p)]+[R_p^\ast-R_q^\ast].
$$

Each bracket is at most

$$
L_{\max}D_{\mathrm{TV}}(p,q).
$$

Adding proves the upper bound.

The lower bound follows from optimality
of R-q-star.

**Q.E.D.**

### Corollary 49.2 — Zero-One Classification Loss

For historical classification with zero-one loss,

$$
L_{\max}=1.
$$

The decision regret bound becomes

$$
R_q(a_p)-R_q^\ast\leq2D_{\mathrm{TV}}(p,q).
$$

### Mathematical Interpretation

Even if the selected historical decision changes,
the consequences of retaining the original
decision can be bounded when the relevant
loss function is bounded.

---

## 50. Complete Worked Prior Sensitivity Example

Consider three historical hypotheses with
original prior probabilities

$$
\pi=(0.5,0.3,0.2)^\top.
$$

Choose alternative prior probabilities

$$
\rho=(0.2,0.5,0.3)^\top.
$$

Let their relative likelihoods be

$$
L=(4,2,1)^\top.
$$

### 50.1 — Original Prior Distance

$$
D_{\mathrm{TV}}(\pi,\rho)=\frac12(0.3+0.2+0.1)=0.3.
$$

### 50.2 — Original Posterior Scores

$$
s=(2,0.6,0.2)^\top.
$$

The evidence factor is

$$
Z_\pi=2.8.
$$

Therefore,

$$
p=\left(\frac57,\frac3{14},\frac1{14}\right)^\top.
$$

Numerically,

$$
p\approx(0.714286,0.214286,0.071429)^\top.
$$

### 50.3 — Alternative Posterior Scores

$$
s'=(0.8,1,0.3)^\top.
$$

The alternative evidence factor is

$$
Z_\rho=2.1.
$$

Consequently,

$$
q=\left(\frac8{21},\frac{10}{21},\frac17\right)^\top.
$$

Numerically,

$$
q\approx(0.380952,0.476190,0.142857)^\top.
$$

### 50.4 — Exact Posterior Total Variation

The coordinate differences are

$$
p-q=\left(\frac13,-\frac{11}{42},-\frac1{14}\right)^\top.
$$

Consequently,

$$
D_{\mathrm{TV}}(p,q)=\frac12\left(\frac13+\frac{11}{42}+\frac1{14}\right).
$$

Simplifying,

$$
D_{\mathrm{TV}}(p,q)=\frac13.
$$

### 50.5 — MAP Comparison

The original MAP history is history one.

The alternative MAP history is history two.

Thus the chosen prior perturbation changes
the most probable historical hypothesis.

### 50.6 — Original Posterior Margin

$$
\gamma=\frac57-\frac3{14}=\frac12.
$$

The exact posterior robustness radius is

$$
\frac\gamma2=\frac14.
$$

The actual posterior perturbation is one-third,
which exceeds that radius.

Therefore, the general stability guarantee
does not apply.

### 50.7 — Likelihood-Dependent Bound

The likelihood condition ratio is

$$
\kappa=\frac41=4.
$$

The general upper bound is

$$
D_{\mathrm{TV}}(p,q)\leq\min\{1,4(0.3)\}=1.
$$

This bound is valid but uninformative for this
particular example.

### 50.8 — Sharp Relative-Reweighting Bound

The prior ratios are

$$
r=\left(\frac25,\frac53,\frac32\right)^\top.
$$

Consequently,

$$
a=\frac25,\qquad b=\frac53.
$$

The relative perturbation ratio is

$$
\kappa_r=\frac{25}{6}.
$$

The sharp reweighting bound gives

$$
D_{\mathrm{TV}}(p,q)\leq\frac{5-\sqrt6}{5+\sqrt6}.
$$

Numerically,

$$
D_{\mathrm{TV}}(p,q)\lesssim0.342374.
$$

The actual distance of one-third lies below
this upper bound.

### Mathematical Interpretation

Different sensitivity bounds can possess
different levels of usefulness.

The exact diagnostic reports the realised
posterior difference.

Global inequalities provide guarantees
for specified perturbation families.

Neither should be confused with the other.

---

## 51. Relationship to the RBIA Implementation

The implemented public diagnostic is

`prior_sensitivity(model, data, alternative_prior, *, batch_size=4096)`.

It compares the posterior distribution produced
under an original historical prior with the
posterior distribution produced under an
alternative prior.

### 51.1 — Alternative Model Construction

The implementation constructs an alternative
`ImprintModel` using the original:

- Expected historical mean vectors.
- Measurement standard deviations.
- Historical names and ordering.

Only the prior weights are replaced.

Thus the diagnostic isolates the effect of
the specified prior change.

### 51.2 — Row-Specific Posterior Calculation

For observation row i, the original posterior is

$$
p_{ih}=\frac{\pi_hL_{ih}}{\sum_g\pi_gL_{ig}}.
$$

The alternative posterior is

$$
q_{ih}=\frac{\rho_hL_{ih}}{\sum_g\rho_gL_{ig}}.
$$

The reported sensitivity is

$$
S_i=\frac12\sum_{h=1}^{K}|p_{ih}-q_{ih}|.
$$

**Equation (26).**

For N observation rows, the returned array
contains N scalar sensitivity values.

### 51.3 — Batch Processing

Both original and alternative posterior
calculations use `iter_predict_proba`.

The corresponding batches are processed
together.

Total variation is calculated separately
for each observation row.

The implementation does not allocate two
complete N-by-K posterior output matrices.

### 51.4 — Numerical Clipping

The implementation clips computed total
variation values to the interval

$$
[0,1].
$$

This corrects minor numerical departures
from the theoretical range.

Clipping does not establish that every
calculated distance is correctly rounded.

It also does not recover probability
differences lost during earlier floating-point
calculations.

### 51.5 — Different Positive Supports

The alternative prior is independently validated
by the model constructor.

Consequently, the diagnostic permits valid
changes in positive prior support.

It is not restricted to the common-support
logarithmic perturbation framework.

### 51.6 — Empty Observation Arrays

When a valid input array contains zero
observation rows, the returned sensitivity
array has shape `(0,)`.

### 51.7 — Diagnostic Scope

The function measures sensitivity to one
specified alternative prior.

It does not search over every possible prior
or independently determine which prior is
scientifically appropriate.

---

## 52. Implementation Verification Examples

### Example 52.1 — Equivalent Historical Means

```python
import numpy as np

from rbia import ImprintModel, prior_sensitivity

model = ImprintModel(
    means=[[0.0], [0.0]],
    noise=1.0,
    prior=[1.0, 3.0],
    names=["a", "b"],
)

data = np.array([
    [0.0],
    [np.nan],
])

result = prior_sensitivity(
    model,
    data,
    alternative_prior=[3.0, 1.0],
)

np.testing.assert_allclose(result, [0.5, 0.5])
```

### Mathematical Explanation

The two histories possess identical measurement
likelihoods.

The original normalised prior is

$$
\pi=(0.25,0.75)^\top.
$$

The alternative prior is

$$
\rho=(0.75,0.25)^\top.
$$

Both measurement likelihoods cancel from their
respective posterior normalisations.

Consequently,

$$
D_{\mathrm{TV}}(p,q)=\frac12(0.5+0.5)=0.5.
$$

The same result holds when the measurement
is unavailable.

### Example 52.2 — Identical Prior

```python
result = prior_sensitivity(
    model,
    [[0.0]],
    alternative_prior=[1.0, 3.0],
)

np.testing.assert_array_equal(result, [0.0])
```

### Mathematical Explanation

Identical normalised priors and identical
likelihoods produce identical mathematical
posterior distributions.

Their total variation distance is zero.

### Example 52.3 — Removal of Prior Support

```python
result = prior_sensitivity(
    model,
    [[0.0]],
    alternative_prior=[1.0, 0.0],
)

np.testing.assert_allclose(result, [0.75])
```

### Mathematical Explanation

The original posterior is

$$
p=(0.25,0.75)^\top.
$$

The alternative posterior is

$$
q=(1,0)^\top.
$$

Consequently,

$$
D_{\mathrm{TV}}(p,q)=\frac12(0.75+0.75)=0.75.
$$

### Example 52.4 — Disjoint Prior Supports

```python
model = ImprintModel(
    means=[[0.0], [1.0]],
    noise=1.0,
    prior=[1.0, 0.0],
)

result = prior_sensitivity(
    model,
    [[0.0], [1.0]],
    alternative_prior=[0.0, 1.0],
)

np.testing.assert_allclose(result, [1.0, 1.0])
```

The two posterior distributions have disjoint
support for every finite observation.

Their exact mathematical total variation
distance equals one.

### Relevant Verification Files

- [Prior sensitivity implementation](../../src/rbia/diagnostics.py)
- [Historical inference implementation](../../src/rbia/inference.py)
- [Diagnostic verification tests](../../tests/test_diagnostics.py)
- [Public API](../api.md)
- [Verification report](../verification.md)

The first three examples correspond to behaviours
covered in the existing diagnostic tests.

The fourth follows directly from the mathematical
support properties and illustrates an additional
verification case.

---

## 53. Implementation Status of the Mathematical Results

| Mathematical operation | Status in RBIA v0.1.3 |
|---|---|
| Alternative prior validation | Implemented |
| Prior normalisation | Implemented |
| Original posterior inference | Implemented |
| Alternative posterior inference | Implemented |
| Row-specific posterior total variation | Implemented |
| Changes in positive prior support | Implemented |
| Batched prior sensitivity calculation | Implemented |
| Numerical clipping of sensitivity | Implemented |
| Logarithmic prior Jacobian | Derived; not a public diagnostic |
| Posterior coordinate Hessian | Derived; not implemented |
| Eigenvalue and spectral bounds | Derived; not implemented |
| Global logarithmic perturbation bounds | Derived; not implemented |
| Sharp multiplicative robustness bound | Derived; not implemented |
| Exact MAP stability radius | Derived; not implemented |
| Exact prior total variation boundary | Derived; not implemented |
| Worst-case prior optimisation | Derived extension |
| Posterior relative entropy diagnostic | Derived; not implemented |
| Prior predictive sensitivity bounds | Derived; not implemented |
| Historical decision regret bounds | Derived; not implemented |

The theoretical results provide mathematical
foundations for understanding and extending
the existing diagnostic.

They must not be interpreted as a list of
currently available public functions.

---

## 54. Numerical Considerations

### 54.1 — Finite-Precision Probabilities

The current implementation exposes posterior
probabilities as float64 values.

Mathematically distinct posterior distributions
may therefore acquire identical numerical
representations.

A calculated total variation distance of zero
does not universally prove exact equality
of the underlying mathematical distributions.

### 54.2 — Positive Prior Underflow

The displayed normalised prior may contain
zeros resulting from rounding of extremely
small positive probabilities.

The model retains logarithmic prior information
internally for inference.

Therefore, numerical support should not be
determined solely by inspecting the displayed
normalised prior array.

### 54.3 — Cancellation in Probability Differences

Total variation evaluates absolute differences
between corresponding probability coordinates.

When two probabilities are extremely close,
their represented difference may lose significant
relative accuracy.

Clipping the final distance does not eliminate
this issue.

### 54.4 — Computing Relative Weight Ratios

Direct evaluation of

$$
r_h=\frac{\rho_h}{\pi_h}
$$

may overflow or underflow when the probabilities
have extreme relative magnitudes.

Logarithmic ratios are often preferable for
external numerical evaluations:

$$
v_h=\log\rho_h-\log\pi_h.
$$

This requires both prior probabilities to
be mathematically positive.

### 54.5 — Stable Evaluation of Perturbation Bounds

The expression

$$
\frac{\sqrt b-\sqrt a}{\sqrt b+\sqrt a}
$$

may be numerically inconvenient when the
reweighting factors have extreme magnitudes.

The equivalent logarithmic representation

$$
\tanh\left(\frac{\mathrm{osc}(v)}4\right)
$$

avoids directly constructing large multiplicative
weight factors.

### 54.6 — Likelihood Condition Ratio

The ratio

$$
\kappa=\frac{\max_hL_h}{\min_hL_h}
$$

may overflow in finite precision.

The mathematical bound remains valid for
positive exact likelihoods.

An external implementation should preferably
work with likelihood log differences:

$$
\log\kappa=\max_h\log L_h-\min_h\log L_h.
$$

### 54.7 — Exact MAP Prior Boundary

The expression

$$
\frac{\pi_aL_a-\pi_bL_b}{L_a+L_b}
$$

is invariant under common likelihood scaling.

For numerical evaluation, the likelihoods
can therefore be rescaled by an appropriate
positive common factor.

However, cancellation remains possible when
the original MAP score margin is extremely
small.

### 54.8 — Mathematical Versus Numerical Stability

A theorem establishing continuity or
bounded perturbation sensitivity in exact
arithmetic does not independently establish
numerical stability for every floating-point
implementation.

The numerical foundations are developed in

[Logarithmic Transformations](14-log-space.md)

and

[Finite-Precision Numerical Analysis](15-numerical-analysis.md).

---

## 55. Mathematical Boundary Conditions

| Condition | Exact mathematical consequence |
|---|---|
| Identical normalised priors | Identical posteriors |
| Identical posteriors with fixed positive likelihoods | Identical normalised priors |
| Positive prior weight | Positive exact posterior probability |
| Zero prior weight | Zero posterior probability |
| Common positive prior scaling | No posterior change |
| Common logarithmic weight shift | No posterior change |
| Disjoint prior supports | Posterior total variation equals one |
| Shared positive support | Posterior total variation strictly below one |
| Completely equivalent likelihoods | Posterior sensitivity equals prior sensitivity |
| Empty observation mask | Posterior sensitivity equals prior sensitivity |
| One supported history | Zero logarithmic sensitivity on that fixed support |
| Uniform supported posterior | Maximum Jacobian trace |
| Posterior concentration near a point mass | Small local logarithmic sensitivity |
| Binary posterior probability of one-half | Maximum own-log-weight sensitivity |
| Nonconstant relative log-weight perturbation | Nonzero exact posterior change |
| Small prior perturbation with extreme likelihood ratio | Potentially large posterior amplification |
| Perturbation below half the posterior MAP margin | Guaranteed unique MAP preservation |
| Perturbation equal to half the MAP margin | A posterior decision tie is attainable |
| Logarithmic oscillation below the minimum log-odds margin | Guaranteed MAP preservation over the specified family |
| Prior perturbation below the exact prior robustness radius | Guaranteed unique MAP preservation |
| Removal of positive support | Relative entropy may become infinite |
| Finite probability rounding | Represented support and equality may differ from exact arithmetic |

All statements remain conditional on their
respective mathematical assumptions.

---

## 56. Summary of Principal Mathematical Results

### 56.1 — Posterior Total Variation

$$
D_{\mathrm{TV}}(p,q)=\frac12\sum_h|p_h-q_h|.
$$

### 56.2 — Event-Based Representation

$$
D_{\mathrm{TV}}(p,q)=\max_{C\subseteq\mathcal H}|p(C)-q(C)|.
$$

### 56.3 — Probability Overlap

$$
D_{\mathrm{TV}}(p,q)=1-\sum_h\min\{p_h,q_h\}.
$$

### 56.4 — Inverse Bayesian Transformation

$$
\pi_h=\frac{p_h/L_h}{\sum_gp_g/L_g}.
$$

### 56.5 — Exact Posterior Reweighting

$$
q_h=\frac{p_hr_h}{\sum_gp_gr_g}.
$$

This requires the alternative support to be
contained in the original support.

### 56.6 — Exact Reweighting Sensitivity

$$
D_{\mathrm{TV}}(p,q)=\frac{\mathbb E_p|r-\mathbb E_p[r]|}{2\mathbb E_p[r]}.
$$

### 56.7 — Prior-Odds Perturbation

$$
\log\frac{q_a}{q_b}-\log\frac{p_a}{p_b}=\log\frac{\rho_a}{\rho_b}-\log\frac{\pi_a}{\pi_b}.
$$

### 56.8 — Posterior Sensitivity Jacobian

$$
\frac{\partial p_h}{\partial u_g}=p_h(\delta_{hg}-p_g).
$$

### 56.9 — Matrix Representation

$$
J=\mathrm{diag}(p)-pp^\top.
$$

### 56.10 — Positive Semidefiniteness

$$
v^\top Jv=\mathrm{Var}_p(v_H)\geq0.
$$

### 56.11 — Jacobian Kernel

On a fixed positive support,

$$
\ker(J)=\mathrm{span}\{\mathbf{1}\}.
$$

### 56.12 — Jacobian Rank

$$
\mathrm{rank}(J)=|S|-1.
$$

### 56.13 — Spectral Norm Bound

$$
\|J\|_2\leq\frac12.
$$

### 56.14 — Global Euclidean Continuity

$$
\|p(u+v)-p(u)\|_2\leq\frac12\|v\|_2.
$$

### 56.15 — Sharp Multiplicative Perturbation Bound

For positive reweighting factors between a and b,

$$
D_{\mathrm{TV}}(p,q)\leq\frac{\sqrt b-\sqrt a}{\sqrt b+\sqrt a}.
$$

### 56.16 — Sharp Logarithmic Perturbation Bound

$$
D_{\mathrm{TV}}(p(u),p(u+v))\leq\tanh\left(\frac{\mathrm{osc}(v)}4\right).
$$

### 56.17 — Likelihood-Dependent Two-Sided Bound

$$
\frac1\kappa D_{\mathrm{TV}}(\pi,\rho)\leq D_{\mathrm{TV}}(p,q)\leq\min\{1,\kappa D_{\mathrm{TV}}(\pi,\rho)\}.
$$

### 56.18 — MAP Stability Condition

$$
p_a-\max_{b\neq a}p_b>2D_{\mathrm{TV}}(p,q).
$$

### 56.19 — Exact Posterior MAP Stability Radius

$$
\varepsilon_{\mathrm{post}}=\frac12\left(p_a-\max_{b\neq a}p_b\right).
$$

### 56.20 — Exact Prior MAP Stability Radius

$$
\varepsilon_{\mathrm{MAP}}=\min_{b\neq a}\frac{\pi_aL_a-\pi_bL_b}{L_a+L_b}.
$$

### 56.21 — Exact Logarithmic MAP Robustness Condition

For a common positive support and perturbation
oscillation at most R,

$$
R<\min_{b\in S,\ b\neq a}\log\frac{p_a}{p_b}
$$

is necessary and sufficient for preserving
the original unique MAP history under every
admissible perturbation.

### 56.22 — Local Relative Entropy

$$
D_{\mathrm{KL}}(p(u)\Vert p(u+v))=\frac12v^\top J(u)v+O(\|v\|_2^3).
$$

### 56.23 — Expected Posterior Sensitivity Bound

$$
\mathbb E_{X\sim f_\pi}[D_{\mathrm{TV}}(p(X),q(X))]\leq\min\{1,2D_{\mathrm{TV}}(\pi,\rho)\}.
$$

### 56.24 — Relative Entropy Decomposition

$$
D_{\mathrm{KL}}(\pi\Vert\rho)=D_{\mathrm{KL}}(f_\pi\Vert f_\rho)+\mathbb E_{f_\pi}[D_{\mathrm{KL}}(p(X)\Vert q(X))].
$$

### 56.25 — Bounded Historical Quantity Sensitivity

$$
|\mathbb E_p[g]-\mathbb E_q[g]|\leq(g_{\max}-g_{\min})D_{\mathrm{TV}}(p,q).
$$

### 56.26 — Historical Decision Regret Bound

$$
R_q(a_p)-R_q^\ast\leq2L_{\max}D_{\mathrm{TV}}(p,q).
$$

These expressions establish complementary
local, global, exact and worst-case measures
of historical prior sensitivity.

---

## 57. Mathematical and Scientific Limitations

The prior sensitivity diagnostic does not
independently establish:

- That the original historical prior is correct.
- That the alternative historical prior is correct.
- That either prior accurately represents empirical
  historical frequencies.
- That the candidate historical space is complete.
- That the supplied historical likelihoods are correct.
- That measurement uncertainties are accurately
  specified.
- That a small sensitivity value guarantees
  historically correct reconstruction.
- That posterior concentration establishes model
  adequacy.
- That one alternative prior represents every
  scientifically plausible prior.
- That Bayesian updating universally reduces
  prior sensitivity.
- That robustness under small prior changes implies
  robustness under changes in likelihood assumptions.
- That local derivative bounds apply directly to
  discontinuous changes in positive support.
- That a stable MAP label implies a stable
  posterior distribution.
- That a stable posterior distribution implies
  structural identifiability.
- That an exact mathematical perturbation bound
  is automatically evaluated accurately in finite
  precision.
- That prior sensitivity constitutes causal
  validation of historical events.

A low sensitivity value establishes agreement
between the posterior distributions generated
by the specific priors being compared.

It does not establish universal robustness.

A high sensitivity value indicates that the
specified prior assumptions materially affect
the historical probabilities.

It does not independently establish which
prior distribution should be preferred.

---

## 58. Conclusion

Historical Bayesian inference necessarily combines
conditional measurement likelihoods with prior
historical assumptions.

The RBIA prior sensitivity diagnostic measures
the resulting dependence through total variation:

$$
D_{\mathrm{TV}}(p,q)=\frac12\sum_h|p_h-q_h|.
$$

This distance has an exact interpretation as
the maximum probability difference assigned
to any subset of historical hypotheses.

The local response of posterior probabilities
to logarithmic prior perturbations is governed
by the sensitivity matrix

$$
J=\mathrm{diag}(p)-pp^\top.
$$

This matrix is symmetric, positive semidefinite
and equal to the covariance matrix of the
categorical historical indicator vector.

Its nonzero eigenvalues are bounded above
by one-half.

The sharp global common-support logarithmic
perturbation bound is

$$
D_{\mathrm{TV}}(p(u),p(u+v))\leq\tanh\left(\frac{\mathrm{osc}(v)}4\right).
$$

The exact posterior distance to the loss of
a unique MAP decision is

$$
\varepsilon_{\mathrm{post}}=\frac12\left(p_a-\max_{b\neq a}p_b\right).
$$

The corresponding exact prior-space robustness
radius is

$$
\varepsilon_{\mathrm{MAP}}=\min_{b\neq a}\frac{\pi_aL_a-\pi_bL_b}{L_a+L_b}.
$$

These results establish several fundamental
properties of historical inference:

- Posterior sensitivity can be measured as an
  exact probability distance.
- Positive likelihoods preserve prior support.
- Bayesian updating is invertible when the
  likelihood vector is fixed and strictly positive.
- Prior odds transform posterior odds exactly.
- Local logarithmic sensitivity is controlled
  by posterior uncertainty.
- Relative prior perturbations possess sharp
  global sensitivity bounds.
- Bayesian updating can amplify or attenuate
  probability-scale prior perturbations.
- Classification stability can be characterised
  through exact decision-boundary distances.
- Observational equivalence creates persistent
  dependence on internal historical priors.
- Prior sensitivity must be distinguished from
  structural identifiability and empirical validity.

The current RBIA implementation provides
a direct, model-relative measurement of
sensitivity to specified alternative priors.

The additional mathematical results establish
a broader theoretical framework for analysing
historical probability robustness.

Established mathematical principles from
probability theory, convex analysis, matrix
analysis and Bayesian statistics are applied
to RBIA without claiming independent novelty
for those principles.

---

## Mathematical References

The mathematical disciplines underlying this
document include:

- Finite probability simplex geometry.
- Total variation distance.
- Probability coupling theory.
- Bayesian posterior transformations.
- Logarithmic probability parameterisations.
- Softmax differentiation.
- Matrix calculus.
- Positive semidefinite matrices.
- Categorical covariance matrices.
- Spectral analysis.
- Gershgorin circle theorem.
- Convex log-partition functions.
- Bregman divergences.
- Lipschitz continuity.
- Robust Bayesian analysis.
- Statistical decision theory.
- Relative entropy.
- Probability measure perturbation theory.

Suggested references:

- David Blackwell and M. A. Girshick,
  Theory of Games and Statistical Decisions.

- James O. Berger,
  Statistical Decision Theory and Bayesian Analysis.

- James O. Berger,
  An Overview of Robust Bayesian Analysis,
  TEST, 1994.

- Stephen Boyd and Lieven Vandenberghe,
  Convex Optimization.

- Roger A. Horn and Charles R. Johnson,
  Matrix Analysis.

- Thomas M. Cover and Joy A. Thomas,
  Elements of Information Theory.

- George Casella and Roger L. Berger,
  Statistical Inference.

- Andrew Gelman and colleagues,
  Bayesian Data Analysis.

- A. W. van der Vaart,
  Asymptotic Statistics.

- Torgny Lindvall,
  Lectures on the Coupling Method.

- Lawrence D. Brown,
  Fundamentals of Statistical Exponential Families
  with Applications in Statistical Decision Theory.

These established mathematical subjects provide
the foundations for evaluating prior sensitivity
and posterior robustness within the specified
RBIA historical inverse framework.

---

## Navigation

- [Return to Mathematical Foundations — Section 11](../theory.md#11-prior-perturbation-and-sensitivity)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 10 — Practical Distinguishability](10-distinguishability.md)
- [Next: 12 — Information Theory](12-information.md)
