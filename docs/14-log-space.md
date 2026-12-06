
# 14 — Logarithmic Transformations and Numerical Normalisation

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 14](../theory.md#14-logarithmic-transformations-and-numerical-normalisation)
- [Mathematical proof index](README.md)
- [Previous: Generative simulation and posterior consistency](13-simulation.md)
- [Next: Finite-precision numerical analysis](15-numerical-analysis.md)

---

## 1. Purpose and Mathematical Scope

Bayesian historical inference requires the multiplication
of prior probabilities by conditional observation
likelihoods, followed by normalisation over the
candidate historical space.

For Gaussian observation models, these likelihoods
can differ by hundreds or thousands of orders
of magnitude.

Direct probability-space evaluation may therefore
produce numerical overflow, underflow or the loss
of meaningful differences between competing
historical hypotheses.

Reverse Bayesian Imprinting Analysis addresses
these problems through logarithmic probability
representations, centred likelihood contrasts,
stable posterior normalisation and selective
exact rational arithmetic.

This document establishes:

- Logarithmic representations of positive weights.
- Extended-real representations of zero probabilities.
- Exact equivalence between linear and logarithmic
  Bayesian inference.
- Softmax transformations.
- Translation invariance of posterior probabilities.
- Log-sum-exp identities and inequalities.
- Stable logarithmic addition.
- Logarithmic prior normalisation.
- Binary mantissa and exponent decomposition.
- Prior support preservation.
- Likelihood contrast preservation.
- Two-stage posterior score centring.
- Cancellation of common Gaussian likelihood terms.
- Exact rational likelihood contrasts.
- Numerical overflow prevention.
- Exponential underflow limitations.
- Binary64 representability bounds.
- Mathematical justification of the likelihood
  contrast clipping threshold.
- Perturbation stability of logarithmic normalisation.
- Log-partition derivatives.
- Softmax Jacobian and covariance structure.
- Entropy and convex duality.
- Stable binary posterior calculations.
- Implementation correspondence.
- Numerical verification examples.
- Scientific and computational limitations.

The core logarithmic normalisation procedure is
implemented in RBIA v0.1.3.

Additional mathematical identities and analytical
bounds are derived theoretical properties.

Unless explicitly stated otherwise, the proofs concern
exact real arithmetic rather than finite-precision
software calculations.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| Hₕ | Candidate historical hypothesis h |
| O | Observed-feature index set |
| x | Realised observation vector |
| mₕ | Expected observation vector under history h |
| σⱼ | Measurement standard deviation of feature j |
| wₕ | Unnormalised historical prior weight |
| πₕ | Normalised historical prior probability |
| Sπ | Positive historical prior support |
| s | Cardinality of the positive support |
| qₕ | Squared standardised residual distance |
| Lₕ | Conditional observation likelihood |
| ℓₕ | Gaussian log-likelihood score without common constants |
| cₕ | Centred log-likelihood contrast |
| zₕ | Combined logarithmic posterior score |
| z* | Maximum combined logarithmic score |
| pₕ | Normalised posterior probability |
| F | Log-partition function |
| J | Softmax Jacobian |
| fₕ | Binary mantissa of a positive prior weight |
| eₕ | Binary exponent of a positive prior weight |
| e* | Reference binary exponent |
| uₕ | Relative logarithmic prior weight |
| η | Smallest positive binary64 subnormal value |
| τ | Smallest positive binary64 normal value |
| Bmax | Largest finite positive binary64 value |
| ε | Numerical or mathematical perturbation magnitude |
| TV | Total variation distance |

All logarithms are natural logarithms.

The mathematical historical indices use one-based
notation.

The Python implementation uses zero-based
candidate indices.

---

## 3. Fundamental Mathematical Assumptions

### Assumption 3.1 — Finite Historical Space

Let

$$
\mathcal H=\{H_1,\ldots,H_K\},\qquad K\geq1.
$$

The historical hypothesis space is finite and nonempty.

### Assumption 3.2 — Valid Prior Weights

The supplied unnormalised prior weights satisfy

$$
0\leq w_h<\infty.
$$

At least one prior weight is strictly positive:

$$
\sum_{h=1}^{K}w_h>0.
$$

The mathematical normalised prior is

$$
\pi_h=\frac{w_h}{\sum_{g=1}^{K}w_g}.
$$

### Assumption 3.3 — Positive Historical Support

Define

$$
S_\pi=\{h:w_h>0\}.
$$

Equivalently, in exact arithmetic,

$$
S_\pi=\{h:\pi_h>0\}.
$$

Its cardinality is

$$
s=|S_\pi|\geq1.
$$

### Assumption 3.4 — Finite Gaussian Observation Parameters

Every candidate mean coordinate is finite.

Every available observation coordinate is finite.

Every measurement standard deviation satisfies

$$
0<\sigma_j<\infty.
$$

### Assumption 3.5 — Shared Measurement Covariance

The conditional Gaussian measurement covariance
is diagonal and shared across candidate histories.

Consequently, the Gaussian normalisation factors
are identical for every history when evaluated
on the same observed-feature set.

### Assumption 3.6 — Missing-Data Treatment

Unavailable measurements are excluded from
the likelihood calculation under the specified
ignorable missingness assumptions.

See [Missing-Data Marginalisation](08-missing-data.md).

### Assumption 3.7 — Mathematical and Numerical Distinction

All mathematical likelihoods for finite observations
under the nondegenerate Gaussian model are strictly
positive.

A floating-point representation of such a likelihood
may nevertheless equal zero because of underflow.

Exact mathematical positivity and represented
numerical positivity must therefore be distinguished.

---

## 4. Logarithmic Representation of Positive Weights

### Definition 4.1 — Logarithmic Weight

For a positive real number w, define

$$
u=\log w.
$$

The corresponding linear weight is recovered by

$$
w=e^u.
$$

### Proposition 4.1 — Product Transformation

For positive real numbers a and b,

$$
\log(ab)=\log a+\log b.
$$

### Proof

Let

$$
a=e^u,\qquad b=e^v.
$$

Then

$$
ab=e^{u+v}.
$$

Taking the natural logarithm gives

$$
\log(ab)=u+v=\log a+\log b.
$$

**Q.E.D.**

### Proposition 4.2 — Ratio Transformation

For positive real numbers a and b,

$$
\log\frac ab=\log a-\log b.
$$

### Proof

Using exponential representations,

$$
\frac ab=\frac{e^u}{e^v}=e^{u-v}.
$$

Taking logarithms establishes the identity.

**Q.E.D.**

### Proposition 4.3 — Order Preservation

For positive real numbers,

$$
a>b\iff\log a>\log b.
$$

### Proof

The derivative of the logarithm is

$$
\frac{d}{dx}\log x=\frac1x>0
$$

throughout its positive domain.

The logarithm is therefore strictly increasing.

Strictly increasing transformations preserve
the ordering of their arguments.

**Q.E.D.**

### Mathematical Interpretation

Products of very small probabilities become
sums of finite logarithmic quantities.

Relative probability ratios become differences
between logarithmic quantities.

This makes logarithmic representations particularly
suitable for Gaussian likelihoods and Bayesian
posterior calculations.

---

## 5. Extended-Real Representation of Zero Probability

The natural logarithm is not defined as an
ordinary real-valued function at zero.

However,

$$
\lim_{w\to0^+}\log w=-\infty.
$$

This motivates the extended-real convention

$$
\log0=-\infty.
$$

The corresponding exponential convention is

$$
e^{-\infty}=0.
$$

### Definition 5.1 — Extended Logarithmic Weight

For a nonnegative weight w, define

$$
u(w)=\begin{cases}\log w,&w>0,\\-\infty,&w=0.\end{cases}
$$

### Proposition 5.1 — Recovery of Nonnegative Weights

Under the extended exponential convention,

$$
e^{u(w)}=w
$$

for every finite nonnegative weight.

### Proof

If w is positive, the result follows because
the exponential and logarithm are inverse
functions.

If w equals zero, then

$$
e^{u(0)}=e^{-\infty}=0.
$$

Both cases establish the result.

**Q.E.D.**

### Remark 5.1 — Undefined Extended-Real Operations

The expressions

$$
-\infty-(-\infty)
$$

and

$$
0/0
$$

are not valid ordinary arithmetic operations.

A stable logarithmic normalisation algorithm must
therefore ensure that its centring reference
is finite.

RBIA satisfies this requirement mathematically
by requiring at least one positive prior weight
and a nonempty supported historical space.

---

## 6. Bayesian Inference in Probability Space

For a fixed realised observation x, let

$$
L_h(x)=f_{X\mid H_h}(x)
$$

denote the conditional observation density.

Bayes' theorem gives

$$
p_h(x)=\frac{\pi_hL_h(x)}{\sum_{g=1}^{K}\pi_gL_g(x)}.
$$

**Equation (1).**

Using the unnormalised prior weights,

$$
\pi_h=\frac{w_h}{\sum_gw_g}.
$$

Substituting into Equation (1) gives

$$
p_h(x)=\frac{w_hL_h(x)/\sum_gw_g}{\sum_jw_jL_j(x)/\sum_gw_g}.
$$

The common prior normalisation factor cancels.

Consequently,

$$
p_h(x)=\frac{w_hL_h(x)}{\sum_{g=1}^{K}w_gL_g(x)}.
$$

**Equation (2).**

### Proposition 6.1 — Prior Weight Scaling Invariance

For every positive constant a, replacing all
prior weights by

$$
w_h'=aw_h
$$

leaves the exact posterior unchanged.

### Proof

The transformed posterior is

$$
p_h'=\frac{aw_hL_h}{\sum_gaw_gL_g}.
$$

Cancelling the positive common factor gives

$$
p_h'=\frac{w_hL_h}{\sum_gw_gL_g}=p_h.
$$

**Q.E.D.**

### Remark 6.1 — Finite-Precision Scaling

The mathematical invariance requires the scaled
weights to represent the intended common
multiplication exactly.

Scaling numerical inputs may introduce rounding,
overflow or underflow before RBIA receives them.

Consequently, mathematical scaling invariance
does not imply unrestricted bitwise numerical
invariance.

---

## 7. Logarithmic Bayesian Scores

For positively supported histories, define

$$
a_h=\log w_h
$$

and

$$
b_h=\log L_h(x).
$$

The combined logarithmic score is

$$
z_h=a_h+b_h.
$$

For unsupported histories, define

$$
z_h=-\infty.
$$

### Theorem 7.1 — Exact Logarithmic Bayesian Representation

The Bayesian posterior satisfies

$$
p_h(x)=\frac{e^{z_h}}{\sum_{g=1}^{K}e^{z_g}}.
$$

**Equation (3).**

### Proof

For each positively supported history,

$$
e^{z_h}=e^{\log w_h+\log L_h(x)}.
$$

Using the exponential product identity,

$$
e^{z_h}=w_hL_h(x).
$$

For unsupported histories,

$$
e^{z_h}=e^{-\infty}=0=w_hL_h(x).
$$

Substituting into Equation (2) establishes

$$
p_h(x)=\frac{e^{z_h}}{\sum_ge^{z_g}}.
$$

**Q.E.D.**

### Corollary 7.1 — Normalised Logarithmic Prior Representation

The same posterior is obtained using

$$
z_h=\log\pi_h+\log L_h(x).
$$

This follows because normalising the prior
subtracts one common logarithmic constant
from every supported score.

### Mathematical Interpretation

Bayesian posterior inference is equivalent to
normalising exponentials of additive
logarithmic scores.

This transformation is commonly called
the softmax transformation.

---

## 8. Softmax Transformation

### Definition 8.1 — Softmax Domain

Define the admissible extended score domain by

$$
\mathcal Z_K=\{z\in(\mathbb R\cup\{-\infty\})^K:\max_hz_h\in\mathbb R\}.
$$

Every admissible vector has at least one
finite coordinate.

Positive infinity and undefined numerical
values are excluded.

### Definition 8.2 — Softmax

For an admissible score vector z, define

$$
\mathrm{softmax}(z)_h=\frac{e^{z_h}}{\sum_ge^{z_g}}.
$$

### Theorem 8.1 — Probability Normalisation

For every admissible score vector,

$$
\mathrm{softmax}(z)_h\geq0
$$

and

$$
\sum_h\mathrm{softmax}(z)_h=1.
$$

### Proof

Every exponential term is nonnegative.

At least one score is finite, so at least
one exponential is strictly positive.

The denominator is therefore strictly
positive and finite in exact arithmetic.

Each normalised coordinate is nonnegative.

Summing over all coordinates gives

$$
\sum_h\frac{e^{z_h}}{\sum_ge^{z_g}}=\frac{\sum_he^{z_h}}{\sum_ge^{z_g}}=1.
$$

**Q.E.D.**

### Corollary 8.1 — Probability Simplex Membership

$$
\mathrm{softmax}(z)\in\Delta^{K-1}.
$$

### Corollary 8.2 — Coordinate Bounds

For every coordinate,

$$
0\leq\mathrm{softmax}(z)_h\leq1.
$$

### Corollary 8.3 — Exact Support Preservation

$$
\mathrm{softmax}(z)_h>0\iff z_h\in\mathbb R.
$$

This equivalence concerns exact arithmetic.

Finite-precision exponentiation may round
small positive results to zero.

---

## 9. Softmax Translation Invariance

### Theorem 9.1 — Common-Shift Invariance

For any admissible score vector z and any
finite real constant c,

$$
\mathrm{softmax}(z-c\mathbf{1}_K)=\mathrm{softmax}(z).
$$

**Equation (4).**

### Proof

For every coordinate,

$$
\mathrm{softmax}(z-c\mathbf{1}_K)_h=\frac{e^{z_h-c}}{\sum_ge^{z_g-c}}.
$$

Using the exponential product identity,

$$
\frac{e^{z_h-c}}{\sum_ge^{z_g-c}}=\frac{e^{-c}e^{z_h}}{e^{-c}\sum_ge^{z_g}}.
$$

The factor e to the power negative c
is strictly positive.

It therefore cancels:

$$
\frac{e^{-c}e^{z_h}}{e^{-c}\sum_ge^{z_g}}=\frac{e^{z_h}}{\sum_ge^{z_g}}.
$$

This is the original softmax coordinate.

The identity holds for every coordinate,
including negative-infinity entries.

**Q.E.D.**

### Corollary 9.1 — Irrelevance of Common Log-Likelihood Constants

Adding or subtracting a common finite
constant from every historical log-likelihood
does not alter the mathematical posterior.

### Corollary 9.2 — Gaussian Normalisation Cancellation

Common Gaussian likelihood normalisation terms
may be omitted when calculating posterior
probabilities under shared covariance.

### Corollary 9.3 — Prior Normalisation Cancellation

The posterior is unchanged whether the
combined logarithmic scores use normalised
logarithmic prior probabilities or
unnormalised logarithmic prior weights.

### Mathematical Interpretation

The posterior depends on relative logarithmic
scores rather than their absolute common
level.

This property is the mathematical basis
of the RBIA score-centring procedure.

---

## 10. Softmax Equivalence and Score Identifiability

Consider two admissible score vectors z and y
with the same finite-coordinate support S.

### Theorem 10.1 — Equality of Softmax Distributions

The following statements are equivalent:

1. The two softmax distributions are identical.
2. All corresponding pairwise score differences
   are identical on the supported coordinates.
3. The supported score vectors differ only
   by a common additive constant.

### Proof

Let

$$
p=\mathrm{softmax}(z)
$$

and

$$
q=\mathrm{softmax}(y).
$$

For any supported coordinates a and b,

$$
\frac{p_a}{p_b}=e^{z_a-z_b}.
$$

Similarly,

$$
\frac{q_a}{q_b}=e^{y_a-y_b}.
$$

If p equals q, the corresponding probability
ratios agree.

Taking logarithms gives

$$
z_a-z_b=y_a-y_b.
$$

Thus all pairwise score differences agree.

Now fix one supported reference coordinate b.

Rearranging the preceding equality gives

$$
z_a-y_a=z_b-y_b
$$

for every supported coordinate a.

Therefore, there exists one finite constant c
such that

$$
z_h=y_h+c
$$

throughout the support.

Conversely, common-shift invariance establishes
that such a constant difference produces
identical softmax distributions.

All three statements are equivalent.

**Q.E.D.**

### Corollary 10.1 — Canonical Normalised Logarithmic Representation

For a strictly positive probability vector p,
the scores

$$
z_h=\log p_h
$$

satisfy

$$
\mathrm{softmax}(z)=p.
$$

Moreover,

$$
\log\sum_he^{z_h}=0.
$$

### Corollary 10.2 — Unique Maximum-Centred Representation

Every admissible softmax equivalence class
has a unique representation whose largest
supported score equals zero.

It is obtained by subtracting the maximum
score from every coordinate.

### Mathematical Interpretation

Absolute logarithmic scores contain a redundant
common-shift degree of freedom.

Posterior probabilities identify only
relative supported scores.

This is a mathematical property of
normalised probability representations.

It is distinct from the physical historical
identifiability analysis in proof 09.

---

## 11. Maximum-Centred Softmax

Let

$$
z_\ast=\max_hz_h.
$$

By admissibility, this maximum is finite.

Define the centred scores by

$$
\widetilde z_h=z_h-z_\ast.
$$

### Theorem 11.1 — Stable Maximum-Centred Softmax

$$
p_h=\frac{e^{z_h-z_\ast}}{\sum_ge^{z_g-z_\ast}}.
$$

**Equation (5).**

### Proof

Apply Theorem 9.1 using the common shift

$$
c=z_\ast.
$$

**Q.E.D.**

### Theorem 11.2 — Centred Score Bounds

For every coordinate,

$$
\widetilde z_h\leq0.
$$

At least one supported coordinate satisfies

$$
\widetilde z_h=0.
$$

### Proof

By the definition of the maximum,

$$
z_h\leq z_\ast.
$$

Subtracting the finite maximum yields

$$
z_h-z_\ast\leq0.
$$

Since the historical space is finite,
at least one coordinate attains the maximum.

For that coordinate,

$$
z_h-z_\ast=0.
$$

**Q.E.D.**

### Corollary 11.1 — Exponential Bounds

For every coordinate,

$$
0\leq e^{\widetilde z_h}\leq1.
$$

At least one exponential equals one.

### Theorem 11.3 — Normalisation Denominator Bounds

Let

$$
S=\sum_ge^{\widetilde z_g}.
$$

Then

$$
1\leq S\leq s\leq K.
$$

### Proof

At least one exponential equals one,
so the sum is at least one.

Every supported exponential is at most one,
and unsupported exponentials equal zero.

There are s supported coordinates.

Therefore,

$$
S\leq s.
$$

Combining the inequalities proves the result.

**Q.E.D.**

### Corollary 11.2 — No Positive Exponential Overflow

The exact arguments passed to the centred
exponential transformation are nonpositive.

Their exponentials cannot exceed one.

Consequently, positive exponential overflow
is eliminated at this normalisation stage.

### Remark 11.1 — Scope of the Guarantee

This guarantee concerns exponentiation of
valid centred scores.

It does not establish that earlier
residual calculations, prior calculations
or floating-point score differences
were evaluated accurately.

---

## 12. Log-Sum-Exp Transformation

### Definition 12.1 — Log-Sum-Exp Function

For an admissible logarithmic score vector,
define

$$
F(z)=\log\sum_{h=1}^{K}e^{z_h}.
$$

### Theorem 12.1 — Stable Log-Sum-Exp Identity

Let

$$
z_\ast=\max_hz_h.
$$

Then

$$
F(z)=z_\ast+\log\sum_he^{z_h-z_\ast}.
$$

**Equation (6).**

### Proof

Factor the largest exponential term
from the sum:

$$
\sum_he^{z_h}=e^{z_\ast}\sum_he^{z_h-z_\ast}.
$$

Taking logarithms gives

$$
\log\sum_he^{z_h}=\log e^{z_\ast}+\log\sum_he^{z_h-z_\ast}.
$$

Since

$$
\log e^{z_\ast}=z_\ast,
$$

the result follows.

**Q.E.D.**

### Theorem 12.2 — Log-Sum-Exp Bounds

$$
z_\ast\leq F(z)\leq z_\ast+\log s.
$$

**Equation (7).**

### Proof

By Theorem 11.3,

$$
1\leq\sum_he^{z_h-z_\ast}\leq s.
$$

The logarithm is increasing, so

$$
0\leq\log\sum_he^{z_h-z_\ast}\leq\log s.
$$

Adding z-star establishes the stated
inequalities.

**Q.E.D.**

### Corollary 12.1 — Single Supported Coordinate

When exactly one coordinate is finite,

$$
F(z)=z_\ast.
$$

### Corollary 12.2 — Equal Supported Scores

If all supported scores equal z-star,

$$
F(z)=z_\ast+\log s.
$$

### Corollary 12.3 — Lower-Bound Strictness

If at least two supported coordinates
are finite, then

$$
F(z)>z_\ast.
$$

This follows because the centred
exponential sum is strictly greater
than one.

### Mathematical Interpretation

Log-sum-exp is a smooth approximation to
the maximum when restricted to finite scores.

The difference between log-sum-exp and
the maximum is bounded by the logarithm
of the support cardinality.

---

## 13. Stable Logarithmic Addition

For two finite logarithmic quantities a and b,
define

$$
\mathrm{logaddexp}(a,b)=\log(e^a+e^b).
$$

### Theorem 13.1 — Stable Two-Term Logarithmic Addition

$$
\mathrm{logaddexp}(a,b)=\max\{a,b\}+\log(1+e^{-|a-b|}).
$$

**Equation (8).**

### Proof

Let

$$
m=\max\{a,b\}.
$$

Then

$$
e^a+e^b=e^m(e^{a-m}+e^{b-m}).
$$

One centred exponent is zero.

The other is

$$
-|a-b|.
$$

Consequently,

$$
e^a+e^b=e^m(1+e^{-|a-b|}).
$$

Taking logarithms gives

$$
\log(e^a+e^b)=m+\log(1+e^{-|a-b|}).
$$

**Q.E.D.**

### Extended-Real Boundary Conditions

For finite a,

$$
\mathrm{logaddexp}(a,-\infty)=a.
$$

Also,

$$
\mathrm{logaddexp}(-\infty,-\infty)=-\infty.
$$

The final identity follows from the extended
representation of the logarithm of zero.

It must be handled without evaluating
the undefined difference between two
negative infinities.

### Proposition 13.1 — Mathematical Associativity

For admissible extended logarithmic quantities,

$$
\mathrm{logaddexp}(\mathrm{logaddexp}(a,b),c)=\mathrm{logaddexp}(a,\mathrm{logaddexp}(b,c)).
$$

### Proof

Both expressions equal

$$
\log(e^a+e^b+e^c)
$$

under the stated extended-real conventions.

**Q.E.D.**

### Corollary 13.1 — Reduction Over Multiple Weights

Repeated logarithmic addition gives

$$
\log\sum_he^{z_h}.
$$

This establishes the mathematical basis
of a log-add-exp reduction.

### Remark 13.1 — Implementation

The prior normalisation routine in RBIA uses
NumPy's `logaddexp.reduce` operation after
centring relative logarithmic prior weights.

Floating-point reductions need not exhibit
exact mathematical associativity.

Different reduction orders can introduce
small numerical differences.

---

## 14. Normalised Logarithmic Probabilities

Let z be an admissible score vector.

Define its normalised logarithmic probabilities by

$$
v_h=z_h-F(z).
$$

### Theorem 14.1 — Log-Probability Identity

$$
v_h=\log p_h,
$$

where

$$
p_h=\mathrm{softmax}(z)_h.
$$

### Proof

For a supported coordinate,

$$
p_h=\frac{e^{z_h}}{\sum_ge^{z_g}}.
$$

Taking logarithms gives

$$
\log p_h=z_h-\log\sum_ge^{z_g}.
$$

By the definition of F,

$$
\log p_h=z_h-F(z)=v_h.
$$

Unsupported coordinates retain the value
negative infinity.

**Q.E.D.**

### Theorem 14.2 — Stable Normalised Log-Probability Formula

$$
\log p_h=(z_h-z_\ast)-\log\sum_ge^{z_g-z_\ast}.
$$

**Equation (9).**

### Proof

Substitute the stable log-sum-exp identity
into Theorem 14.1:

$$
\log p_h=z_h-z_\ast-\log\sum_ge^{z_g-z_\ast}.
$$

Rearranging establishes the result.

**Q.E.D.**

### Corollary 14.1 — Log-Probability Upper Bound

For every supported history,

$$
\log p_h\leq0.
$$

### Corollary 14.2 — Normalised Log-Sum-Exp

$$
\log\sum_he^{v_h}=0.
$$

### Remark 14.1 — Numerical Advantage of the Centred Form

Constructing a large absolute log-partition
value and then subtracting it from a
similarly large score may lose small
differences through cancellation.

The centred representation avoids that
unnecessary reconstruction of the common
absolute score level.

### Implementation Scope

RBIA stores the logarithmic prior and
internally uses logarithmic posterior scores.

Version 0.1.3 does not expose a dedicated
public method returning the complete
normalised log-posterior array.

The identity in Equation (9) is therefore
a mathematical property and potential
external calculation, not an additional
public API operation.

---

## 15. Direct Prior Normalisation and Its Numerical Limitations

The mathematical prior is

$$
\pi_h=\frac{w_h}{W},
$$

where

$$
W=\sum_gw_g.
$$

### Proposition 15.1 — Mathematical Validity

For finite nonnegative weights with at least
one positive coordinate,

$$
0<W<\infty.
$$

Therefore, the normalised prior is valid
in exact real arithmetic.

### Numerical Problem 15.1 — Overflow of the Prior Sum

Consider two weights

$$
w_1=w_2=10^{308}.
$$

Their exact sum is

$$
W=2\times10^{308}.
$$

This exceeds the largest finite positive
binary64 value.

Direct floating-point summation may therefore
produce infinity.

Nevertheless, the correct normalised prior is

$$
\pi=(1/2,1/2)^\top.
$$

The mathematical probabilities are entirely
well-defined.

The numerical difficulty is introduced by
the intermediate summation.

### Numerical Problem 15.2 — Underflow During Relative Scaling

Consider

$$
w_1=10^{-300},\qquad w_2=10^{300}.
$$

Their exact ratio is

$$
\frac{w_1}{w_2}=10^{-600}.
$$

This positive real number lies below the
representable binary64 range.

Direct division may therefore produce zero.

However, the logarithmic ratio is

$$
\log\frac{w_1}{w_2}=-600\log10.
$$

Numerically,

$$
-600\log10\approx-1381.551055796.
$$

The logarithmic ratio remains representable
as an ordinary finite binary64 value.

### Mathematical Interpretation

A probability ratio may be too small to
represent directly while its logarithm
remains easily representable.

Discarding the small probability before
combining it with measurement evidence
can permanently eliminate a historically
relevant candidate.

---

## 16. Binary Floating-Point Decomposition

Every positive finite binary64 number can
be decomposed into a binary mantissa
and integer exponent.

### Definition 16.1 — Binary Decomposition

For a positive represented weight w-h,
write

$$
w_h=f_h2^{e_h},
$$

where

$$
\frac12\leq f_h<1
$$

and e-h is an integer.

This is the convention used by the
`frexp` operation.

### Theorem 16.1 — Existence of the Decomposition

Every positive finite real weight possesses
a unique decomposition of this form.

### Proof

For any positive real weight, define

$$
e_h=\lfloor\log_2w_h\rfloor+1.
$$

By the definition of the floor function,

$$
2^{e_h-1}\leq w_h<2^{e_h}.
$$

Divide by the positive factor

$$
2^{e_h}.
$$

This yields

$$
\frac12\leq w_h2^{-e_h}<1.
$$

Define

$$
f_h=w_h2^{-e_h}.
$$

Then

$$
w_h=f_h2^{e_h}.
$$

To establish uniqueness, suppose

$$
f2^e=g2^k
$$

with both mantissas lying in the interval
from one-half inclusive to one exclusive.

Then

$$
\frac fg=2^{k-e}.
$$

The ratio f divided by g lies strictly
between one-half and two.

The only integer power of two in that
open interval is one.

Consequently,

$$
k=e
$$

and therefore

$$
f=g.
$$

The decomposition exists and is unique.

**Q.E.D.**

### Remark 16.1 — Numerical Construction

The proof establishes the mathematical
decomposition.

It does not recommend computing the exponent
through a rounded logarithm and floor
operation.

RBIA obtains the binary decomposition directly
using NumPy's `frexp`, avoiding that
unnecessary numerical procedure.

---

## 17. Logarithmic Binary Decomposition

### Theorem 17.1 — Binary Logarithmic Identity

For every positive represented prior weight,

$$
\log w_h=\log f_h+e_h\log2.
$$

**Equation (10).**

### Proof

The binary decomposition gives

$$
w_h=f_h2^{e_h}.
$$

Taking logarithms,

$$
\log w_h=\log(f_h2^{e_h}).
$$

Using the product and power identities,

$$
\log w_h=\log f_h+\log(2^{e_h}).
$$

Therefore,

$$
\log w_h=\log f_h+e_h\log2.
$$

**Q.E.D.**

### Corollary 17.1 — Mantissa Logarithm Bounds

Because

$$
\frac12\leq f_h<1,
$$

we obtain

$$
-\log2\leq\log f_h<0.
$$

### Mathematical Interpretation

The mantissa logarithm remains within
a small fixed interval.

Large differences between the magnitudes
of represented prior weights are
carried primarily by their binary
exponents.

This decomposition avoids directly
forming extreme weight ratios.

---

## 18. Reference-Exponent Normalisation

Let

$$
e_\ast=\max_{h\in S_\pi}e_h.
$$

For every supported history, define

$$
u_h=\log f_h+(e_h-e_\ast)\log2.
$$

For unsupported histories, define

$$
u_h=-\infty.
$$

### Theorem 18.1 — Relative Logarithmic Weight Representation

For every supported history,

$$
u_h=\log w_h-e_\ast\log2.
$$

### Proof

By Theorem 17.1,

$$
\log w_h=\log f_h+e_h\log2.
$$

Subtract the common reference value:

$$
\log w_h-e_\ast\log2=\log f_h+(e_h-e_\ast)\log2.
$$

The right-hand side is the definition
of u-h.

**Q.E.D.**

### Corollary 18.1 — Exponential Relative Weight

$$
e^{u_h}=w_h2^{-e_\ast}.
$$

This is an exact mathematical identity.

The implementation does not need to
construct the possibly nonrepresentable
factor two raised to the negative
reference exponent.

### Theorem 18.2 — Relative Logarithmic Score Bounds

For every supported history,

$$
u_h<0.
$$

Moreover,

$$
-\log2\leq\max_hu_h<0.
$$

### Proof

By definition of the reference exponent,

$$
e_h-e_\ast\leq0.
$$

The logarithm of the mantissa is
strictly negative.

Therefore,

$$
u_h=\log f_h+(e_h-e_\ast)\log2<0.
$$

At least one supported history has
binary exponent equal to the reference
exponent.

For that history,

$$
u_h=\log f_h.
$$

The mantissa logarithm lies between
negative log two and zero.

Consequently, the largest relative
logarithmic weight lies in the stated
interval.

**Q.E.D.**

### Mathematical Interpretation

Reference-exponent normalisation constructs
bounded-above logarithmic weights without
forming the original prior sum or
dividing extreme numerical weights.

The removed reference term is common
to all histories and therefore has
no effect on the normalised prior.

---

## 19. Stable Logarithmic Prior Normalisation

### Theorem 19.1 — Normalised Logarithmic Prior

For each supported history,

$$
\log\pi_h=u_h-\log\sum_{g\in S_\pi}e^{u_g}.
$$

**Equation (11).**

### Proof

The relative weight representation gives

$$
e^{u_h}=w_h2^{-e_\ast}.
$$

Summing over the support,

$$
\sum_ge^{u_g}=2^{-e_\ast}\sum_gw_g.
$$

Therefore,

$$
\frac{e^{u_h}}{\sum_ge^{u_g}}=\frac{w_h2^{-e_\ast}}{2^{-e_\ast}\sum_gw_g}.
$$

Cancelling the common positive factor,

$$
\frac{e^{u_h}}{\sum_ge^{u_g}}=\frac{w_h}{\sum_gw_g}=\pi_h.
$$

Taking logarithms establishes

$$
\log\pi_h=u_h-\log\sum_ge^{u_g}.
$$

**Q.E.D.**

### Theorem 19.2 — Additional Maximum Centring

Let

$$
u_\ast=\max_hu_h.
$$

Define

$$
v_h=u_h-u_\ast.
$$

Then

$$
\log\pi_h=v_h-\log\sum_ge^{v_g}.
$$

### Proof

The softmax transformation is invariant
under a common finite score shift.

Consequently, u and v generate the
same normalised prior.

Applying the normalised logarithmic
probability identity to v gives the
result.

**Q.E.D.**

### Corollary 19.1 — Zero Prior Weight Representation

If

$$
w_h=0,
$$

then

$$
\log\pi_h=-\infty.
$$

### Corollary 19.2 — Uniform Prior

If no prior weights are supplied, RBIA
uses the uniform historical prior:

$$
\pi_h=\frac1K.
$$

Its logarithmic representation is

$$
\log\pi_h=-\log K.
$$

### Corollary 19.3 — Single Supported Prior

If exactly one prior weight is positive,
its normalised logarithmic probability
equals zero.

Every unsupported logarithmic probability
equals negative infinity.

### Implementation Correspondence

The `log_prior` function in `_validation.py`
performs the following operations:

1. Validate nonnegative prior weights.
2. Require at least one positive weight.
3. Obtain binary mantissas and exponents.
4. Subtract the largest supported binary exponent.
5. Construct relative logarithmic weights.
6. Centre those weights around their maximum.
7. Apply a logarithmic addition reduction.
8. Return normalised logarithmic prior values.

This procedure avoids directly summing
extremely large original prior weights.

---

## 20. Exact Historical Support Versus Represented Linear Support

### Theorem 20.1 — Exact Logarithmic Support Preservation

For every valid finite nonnegative prior
weight,

$$
w_h>0\iff\log\pi_h\in\mathbb R.
$$

### Proof

A positive finite weight has a finite
logarithm.

The exact normalisation denominator
is positive and finite.

Consequently, the logarithm of its
normalised positive probability is finite.

A zero weight produces zero mathematical
prior probability and is represented
by negative infinity in logarithmic
space.

The stated equivalence follows.

**Q.E.D.**

### Represented Linear Prior

RBIA exposes the linear prior through
exponentiation of the stored logarithmic
prior:

$$
\widehat\pi_h=\mathrm{fl}(e^{\widehat{\log\pi_h}}).
$$

Here the notation fl denotes floating-point
evaluation.

For sufficiently negative finite logarithmic
values, the represented exponential may
round to zero.

Consequently, the following situation is possible:

$$
w_h>0,\qquad\widehat\pi_h=0.
$$

At the same time,

$$
\widehat{\log\pi_h}\in\mathbb R.
$$

### Mathematical Interpretation

The represented linear prior can lose
small positive probabilities that remain
available in logarithmic form.

RBIA determines the supported histories
using finite logarithmic prior values,
rather than relying solely on the
represented linear prior.

This distinction permits sufficiently
strong observation evidence to favour
a history whose displayed linear prior
has underflowed to zero.

### Remark 20.1 — Simulation Distinction

The inference engine uses the stored
logarithmic prior.

The simulation function samples using
the represented linear prior.

Consequently, simulation and inference
can differ from the same ideal
mathematical model under extreme prior
weight ratios.

See [Generative Simulation](13-simulation.md).

---

## 21. Gaussian Log-Likelihood Scores

For an observed-feature set O, define

$$
q_h(x)=\sum_{j\in O}\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
$$

The conditional Gaussian likelihood is

$$
L_h(x_O)=\prod_{j\in O}\frac1{\sqrt{2\pi}\sigma_j}\exp\left[-\frac12\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2\right].
$$

### Theorem 21.1 — Gaussian Log-Likelihood Decomposition

$$
\log L_h(x_O)=-\frac{|O|}{2}\log(2\pi)-\sum_{j\in O}\log\sigma_j-\frac12q_h(x).
$$

### Proof

Apply the logarithm to the product
representation of the Gaussian likelihood.

The product becomes a sum of
coordinatewise logarithms.

For each observed coordinate,

$$
\log L_{hj}(x_j)=-\frac12\log(2\pi)-\log\sigma_j-\frac12\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
$$

Summing over observed features establishes
the stated expression.

**Q.E.D.**

### Definition 21.1 — Common Gaussian Log-Normalisation Term

Define

$$
C_O=-\frac{|O|}{2}\log(2\pi)-\sum_{j\in O}\log\sigma_j.
$$

This term is independent of the
historical candidate index because
the measurement covariance is shared.

### Definition 21.2 — Reduced Gaussian Log-Likelihood Score

Define

$$
\ell_h=-\frac12q_h.
$$

Then

$$
\log L_h=C_O+\ell_h.
$$

### Theorem 21.2 — Reduced-Score Posterior

$$
p_h=\frac{\pi_he^{\ell_h}}{\sum_g\pi_ge^{\ell_g}}.
$$

**Equation (12).**

### Proof

Bayes' theorem gives

$$
p_h=\frac{\pi_he^{C_O+\ell_h}}{\sum_g\pi_ge^{C_O+\ell_g}}.
$$

Extracting and cancelling the common
factor e to the power C-O yields
the reduced-score representation.

**Q.E.D.**

### Remark 21.1 — Scope of Common-Term Cancellation

The Gaussian normalisation term may be
omitted for posterior comparisons across
histories using the same observation
mask and shared covariance.

It cannot generally be omitted when
calculating absolute marginal observation
densities or comparing models with
different measurement covariance
structures.

---

## 22. Cancellation of Historically Uninformative Features

Let S-pi denote the supported historical space.

Suppose an observed feature j satisfies

$$
m_{hj}=a_j
$$

for every supported history.

### Theorem 22.1 — Common Feature Cancellation

Removing feature j from the likelihood
calculation leaves the exact historical
posterior unchanged.

### Proof

The conditional Gaussian contribution of
feature j is

$$
L_{hj}(x_j)=\frac1{\sqrt{2\pi}\sigma_j}\exp\left[-\frac12\left(\frac{x_j-a_j}{\sigma_j}\right)^2\right].
$$

This expression is independent of h
on the supported historical space.

Denote the common positive value by

$$
A_j(x_j).
$$

The complete observed likelihood factors as

$$
L_h(x_O)=A_j(x_j)L_h(x_{O\setminus\{j\}}).
$$

The posterior becomes

$$
p_h=\frac{\pi_hA_j(x_j)L_h(x_{O\setminus\{j\}})}{\sum_g\pi_gA_j(x_j)L_g(x_{O\setminus\{j\}})}.
$$

The common factor cancels.

Therefore,

$$
p_h=\frac{\pi_hL_h(x_{O\setminus\{j\}})}{\sum_g\pi_gL_g(x_{O\setminus\{j\}})}.
$$

This is the posterior calculated without
the historically uninformative feature.

**Q.E.D.**

### Corollary 22.1 — Effective Informative Feature Set

Define

$$
I_\pi=\{j:\exists h,g\in S_\pi,\ m_{hj}\neq m_{gj}\}.
$$

The posterior can be calculated using
the reduced observed-feature set

$$
O_{\mathrm{eff}}=O\cap I_\pi.
$$

### Corollary 22.2 — All Features Uninformative

If

$$
O_{\mathrm{eff}}=\varnothing,
$$

then

$$
p_h=\pi_h.
$$

### Numerical Interpretation

A common feature may contribute an
extremely large squared residual to
every historical likelihood.

Although this contribution contains no
relative historical information, evaluating
it can introduce overflow or obscure
smaller informative likelihood differences.

Removing it before residual calculation
eliminates that unnecessary source of
numerical difficulty.

### Implementation Correspondence

RBIA constructs an internal informative
feature mask by comparing represented
candidate means across the supported
historical space.

Missing features and historically
uninformative features are excluded
from posterior residual calculations.

This mask is defined relative to the
current positive prior support.

Changing the prior support can change
which features are informative.

---

## 23. Centred Gaussian Likelihood Contrasts

For supported histories, define

$$
\ell_\ast=\max_{g\in S_\pi}\ell_g.
$$

The centred likelihood contrast is

$$
c_h=\ell_h-\ell_\ast.
$$

### Theorem 23.1 — Squared-Distance Contrast Identity

Let

$$
q_{\min}=\min_{g\in S_\pi}q_g.
$$

Then

$$
c_h=\frac{q_{\min}-q_h}{2}.
$$

**Equation (13).**

### Proof

By definition,

$$
\ell_h=-\frac12q_h.
$$

Multiplication by a negative constant
reverses ordering.

Consequently,

$$
\ell_\ast=-\frac12q_{\min}.
$$

Substitution gives

$$
c_h=-\frac12q_h+\frac12q_{\min}.
$$

Rearranging proves the identity.

**Q.E.D.**

### Corollary 23.1 — Contrast Bounds

For every supported history,

$$
c_h\leq0.
$$

At least one supported history satisfies

$$
c_h=0.
$$

### Corollary 23.2 — Relative Likelihood Representation

$$
e^{c_h}=\frac{L_h}{\max_{g\in S_\pi}L_g}.
$$

### Proof

The complete Gaussian log-likelihood is

$$
\log L_h=C_O+\ell_h.
$$

Its supported maximum is

$$
\max_g\log L_g=C_O+\ell_\ast.
$$

Their difference is c-h.

Exponentiating establishes the relative
likelihood identity.

**Q.E.D.**

### Corollary 23.3 — Pairwise Contrast Preservation

For any supported histories a and b,

$$
c_a-c_b=\ell_a-\ell_b.
$$

### Proof

Subtract the centred scores:

$$
c_a-c_b=(\ell_a-\ell_\ast)-(\ell_b-\ell_\ast).
$$

The common centring term cancels.

**Q.E.D.**

### Mathematical Interpretation

Centring likelihoods around the best-fitting
supported history preserves all exact
relative likelihood ratios.

The best-fitting history under likelihood
alone need not be the maximum-posterior
history after incorporating the prior.

---

## 24. Two-Stage Bayesian Score Centring

The RBIA posterior calculation uses two
successive centring operations.

### Stage 1 — Likelihood Centring

For supported histories,

$$
c_h=\ell_h-\max_{g\in S_\pi}\ell_g.
$$

### Stage 2 — Prior Combination

Define

$$
z_h=c_h+\log\pi_h.
$$

For unsupported histories,

$$
z_h=-\infty.
$$

### Stage 3 — Combined Score Centring

Let

$$
z_\ast=\max_gz_g.
$$

Define

$$
\widetilde z_h=z_h-z_\ast.
$$

### Stage 4 — Posterior Normalisation

The posterior is

$$
p_h=\frac{e^{\widetilde z_h}}{\sum_ge^{\widetilde z_g}}.
$$

### Theorem 24.1 — Exact Equivalence of Two-Stage Centring

The resulting posterior equals

$$
p_h=\frac{\pi_hL_h}{\sum_g\pi_gL_g}.
$$

**Equation (14).**

### Proof

The combined score is

$$
z_h=\ell_h-\ell_\ast+\log\pi_h.
$$

Exponentiating,

$$
e^{z_h}=e^{-\ell_\ast}\pi_he^{\ell_h}.
$$

Normalising over histories cancels
the common likelihood centring factor:

$$
\frac{e^{z_h}}{\sum_ge^{z_g}}=\frac{\pi_he^{\ell_h}}{\sum_g\pi_ge^{\ell_g}}.
$$

The reduced Gaussian likelihood posterior
equals the complete Bayesian posterior
by Theorem 21.2.

The second centring operation subtracts
one common finite constant from every
combined logarithmic score.

By softmax translation invariance, it
does not alter the resulting posterior.

Consequently,

$$
p_h=\frac{\pi_hL_h}{\sum_g\pi_gL_g}.
$$

**Q.E.D.**

### Remark 24.1 — Why Two Centring Operations Are Used

The first centring operation separates
relative measurement evidence from the
absolute scale of the Gaussian residual
scores.

This helps preserve the influence of
logarithmic priors before they are added.

The second centring operation makes the
largest combined logarithmic score equal
to zero, ensuring that at least one
posterior exponential equals one.

This prevents the complete set of
posterior weights from underflowing
simultaneously.

### Remark 24.2 — Mathematical Versus Numerical Equivalence

In exact arithmetic, one final centring
operation would be sufficient to obtain
the correct softmax distribution.

The earlier likelihood centring operation
is valuable because finite-precision
addition may lose small prior contributions
when combined with very large absolute
likelihood scores.

However, centring cannot recover likelihood
differences already lost during an earlier
floating-point calculation.

---

## 25. Loss of Prior Information Through Absolute Score Addition

Consider two histories possessing equal
log-likelihood scores

$$
\ell_1=\ell_2=-10^{20}.
$$

Let their prior probabilities be

$$
\pi_1=\frac14,\qquad\pi_2=\frac34.
$$

The correct posterior equals the prior
because the likelihoods are identical.

### Direct Logarithmic Combination

The absolute combined scores are

$$
z_1=-10^{20}+\log(1/4)
$$

and

$$
z_2=-10^{20}+\log(3/4).
$$

Their exact difference is

$$
z_2-z_1=\log3.
$$

However, the spacing between adjacent
binary64 numbers around the magnitude
of ten raised to the twentieth power
is much larger than this score difference.

The two floating-point additions may
therefore produce the same represented
value.

Subsequent normalisation could then
incorrectly produce equal posterior
probabilities.

### Likelihood-Centred Combination

First centre the identical likelihoods:

$$
c_1=c_2=0.
$$

Then combine with logarithmic prior
probabilities:

$$
z_1=\log(1/4),\qquad z_2=\log(3/4).
$$

The relevant difference remains

$$
z_2-z_1=\log3.
$$

Normalisation therefore preserves the
correct historical odds.

### Mathematical Result

The exact posterior is

$$
p=(1/4,3/4)^\top.
$$

### Implementation Remark

RBIA additionally removes features whose
expected means are identical across
supported histories.

This provides a further safeguard in
cases where equal likelihood contributions
arise from historically uninformative
features.

The present example illustrates the
general numerical motivation for
centring likelihood scores before
adding logarithmic priors.

---

## 26. Pairwise Posterior Log-Odds

### Theorem 26.1 — Log-Odds Decomposition

For supported histories a and b,

$$
\log\frac{p_a}{p_b}=\log\frac{\pi_a}{\pi_b}+\ell_a-\ell_b.
$$

**Equation (15).**

### Proof

The reduced posterior representation gives

$$
p_a=\frac{\pi_ae^{\ell_a}}{Z}
$$

and

$$
p_b=\frac{\pi_be^{\ell_b}}{Z}.
$$

Taking their ratio,

$$
\frac{p_a}{p_b}=\frac{\pi_a}{\pi_b}e^{\ell_a-\ell_b}.
$$

Taking logarithms proves the result.

**Q.E.D.**

### Corollary 26.1 — Squared Residual Representation

Since

$$
\ell_a-\ell_b=\frac{q_b-q_a}{2},
$$

we obtain

$$
\log\frac{p_a}{p_b}=\log\frac{\pi_a}{\pi_b}+\frac{q_b-q_a}{2}.
$$

### Corollary 26.2 — Centred Contrast Representation

$$
\log\frac{p_a}{p_b}=\log\pi_a-\log\pi_b+c_a-c_b.
$$

### Corollary 26.3 — Combined Score Representation

$$
\log\frac{p_a}{p_b}=z_a-z_b.
$$

### Mathematical Interpretation

Every pairwise posterior comparison is
determined by two quantities:

- Relative logarithmic prior preference.
- Relative logarithmic measurement evidence.

Absolute likelihood magnitudes and
common normalisation constants do
not determine the posterior odds.

---

## 27. Historical Ranking and Maximum-Posterior Decisions

### Theorem 27.1 — Softmax Order Preservation

For any admissible score vector,

$$
z_a>z_b\iff p_a>p_b.
$$

The equality relation is also preserved:

$$
z_a=z_b\iff p_a=p_b.
$$

### Proof

The exponential function is strictly
increasing on finite real values.

All posterior coordinates share the
same positive normalisation denominator.

Therefore, their ordering equals the
ordering of their corresponding
exponential weights.

The extended negative-infinity convention
also preserves comparisons against
finite supported scores.

**Q.E.D.**

### Corollary 27.1 — MAP Score Equivalence

$$
\mathrm{argmax}_hp_h=\mathrm{argmax}_hz_h.
$$

### Corollary 27.2 — Gaussian MAP Criterion

The MAP set is equivalently

$$
\mathrm{argmax}_{h\in S_\pi}\left(\log\pi_h-\frac12q_h\right).
$$

### Corollary 27.3 — Uniform Prior Classification

Under equal prior probabilities across
the supported historical space,

$$
\mathrm{argmax}_{h\in S_\pi}p_h=\mathrm{argmin}_{h\in S_\pi}q_h.
$$

### Remark 27.1 — Finite-Precision Ranking

Two distinct exact scores can round
to the same represented value.

Similarly, two distinct exact posterior
probabilities can round to the same
binary64 probability.

Exact order preservation therefore does
not imply that every numerical near-tie
will be resolved correctly.

---

## 28. Binary Bayesian Posterior in Logarithmic Form

Consider two supported candidate histories.

Define their combined log-odds by

$$
\delta=z_a-z_b.
$$

### Theorem 28.1 — Logistic Posterior Representation

$$
p_a=\frac1{1+e^{-\delta}}.
$$

**Equation (16).**

### Proof

The binary softmax posterior is

$$
p_a=\frac{e^{z_a}}{e^{z_a}+e^{z_b}}.
$$

Divide numerator and denominator
by the positive quantity e to the
power z-a:

$$
p_a=\frac1{1+e^{z_b-z_a}}.
$$

Since

$$
z_b-z_a=-\delta,
$$

the result follows.

**Q.E.D.**

### Corollary 28.1 — Complementary Posterior

$$
p_b=\frac1{1+e^\delta}.
$$

### Theorem 28.2 — Stable Piecewise Logistic Evaluation

The mathematically equivalent expression

$$
p_a=\begin{cases}\dfrac1{1+e^{-\delta}},&\delta\geq0,\\[6pt]\dfrac{e^\delta}{1+e^\delta},&\delta<0\end{cases}
$$

uses only nonpositive exponential
arguments.

### Proof

For nonnegative delta, the exponent
negative delta is nonpositive.

For negative delta, multiply numerator
and denominator of the ordinary logistic
representation by e to the power delta.

This gives

$$
\frac1{1+e^{-\delta}}=\frac{e^\delta}{1+e^\delta}.
$$

The exponential argument delta is
negative in this branch.

Thus both branches avoid positive
exponential overflow.

**Q.E.D.**

### Remark 28.1 — Implementation Scope

RBIA does not require a separate public
binary logistic inference routine.

Its general maximum-centred softmax
procedure includes the binary case.

The piecewise logistic formula provides
an equivalent analytical representation.

---

## 29. Extreme Prior Weights Can Be Overcome by Evidence

Consider two candidate histories with

$$
m_a=0,\qquad m_b=100.
$$

Let the measurement standard deviation be

$$
\sigma=1.
$$

Suppose the unnormalised prior weights are

$$
w_a=10^{-300},\qquad w_b=10^{300}.
$$

Observe

$$
x=0.
$$

### 29.1 — Logarithmic Prior Odds

The prior log-odds favouring history a are

$$
\log\frac{\pi_a}{\pi_b}=\log\frac{w_a}{w_b}.
$$

Consequently,

$$
\log\frac{\pi_a}{\pi_b}=-600\log10.
$$

Numerically,

$$
\log\frac{\pi_a}{\pi_b}\approx-1381.551055796.
$$

### 29.2 — Gaussian Residual Distances

For history a,

$$
q_a=0.
$$

For history b,

$$
q_b=10000.
$$

The log-likelihood ratio favouring history a is

$$
\ell_a-\ell_b=\frac{10000-0}{2}=5000.
$$

### 29.3 — Combined Posterior Log-Odds

$$
\log\frac{p_a}{p_b}=5000-600\log10.
$$

Numerically,

$$
\log\frac{p_a}{p_b}\approx3618.448944204.
$$

### 29.4 — Exact Posterior

$$
p_a=\frac1{1+e^{-3618.448944204\ldots}}.
$$

The exact mathematical probability is
strictly less than one but extremely
close to one.

The competing posterior remains strictly
positive in exact arithmetic.

### 29.5 — Represented Posterior

At binary64 precision, the resulting
probability vector is represented as

$$
\widehat p=(1,0)^\top.
$$

### Mathematical Interpretation

The original linear prior probability
of history a is approximately ten raised
to the negative six hundredth power.

That probability cannot be represented
directly in binary64.

Its logarithmic prior weight remains
finite.

Sufficiently strong measurement evidence
can therefore overcome the extreme
prior preference.

Had the prior been prematurely treated
as exactly zero, such recovery would
have been impossible.

### Verification Correspondence

This example corresponds to the existing
`test_large_prior_ratio_can_be_overcome`
verification case in

[tests/test_inference.py](../../tests/test_inference.py).

---

## 30. Exact Pairwise Gaussian Contrast Algebra

Consider two supported historical mean vectors.

The squared residual difference is

$$
q_b-q_a=\sum_{j\in O}\frac{(x_j-m_{bj})^2-(x_j-m_{aj})^2}{\sigma_j^2}.
$$

### Theorem 30.1 — Difference-of-Squares Contrast Identity

$$
q_b-q_a=\sum_{j\in O}\frac{(m_{aj}-m_{bj})(2x_j-m_{aj}-m_{bj})}{\sigma_j^2}.
$$

**Equation (17).**

### Proof

For one feature, use

$$
A^2-B^2=(A-B)(A+B).
$$

Set

$$
A=x_j-m_{bj}
$$

and

$$
B=x_j-m_{aj}.
$$

Then

$$
A-B=m_{aj}-m_{bj}
$$

and

$$
A+B=2x_j-m_{aj}-m_{bj}.
$$

Consequently,

$$
(x_j-m_{bj})^2-(x_j-m_{aj})^2=(m_{aj}-m_{bj})(2x_j-m_{aj}-m_{bj}).
$$

Divide by the positive measurement
variance and sum over observed
features.

This establishes the result.

**Q.E.D.**

### Corollary 30.1 — Affine Log-Likelihood Ratio

$$
\ell_a-\ell_b=\sum_{j\in O}\frac{(m_{aj}-m_{bj})x_j}{\sigma_j^2}-\frac12\sum_{j\in O}\frac{m_{aj}^2-m_{bj}^2}{\sigma_j^2}.
$$

### Mathematical Interpretation

The pairwise Gaussian log-likelihood
ratio is an affine function of the
available observation vector.

Common quadratic observation terms
cancel exactly.

### Remark 30.1 — Numerical Evaluation

Algebraically equivalent expressions
can have substantially different
floating-point behaviour.

The difference-of-squares representation
may avoid some forms of cancellation,
but can introduce other overflow or
rounding problems.

RBIA's difficult-case implementation
uses exact rational squared-distance
calculations followed by exact
relative contrast construction.

It does not rely exclusively on
the expanded affine formula.

---

## 31. Catastrophic Cancellation in Gaussian Scores

Consider historical means

$$
m_1=(0,0)^\top
$$

and

$$
m_2=(1,-1)^\top.
$$

Let

$$
\sigma=(1,1)^\top
$$

and observe

$$
x=(R,R)^\top.
$$

### 31.1 — Squared Distance to History One

$$
q_1=R^2+R^2=2R^2.
$$

### 31.2 — Squared Distance to History Two

$$
q_2=(R-1)^2+(R+1)^2.
$$

Expand both terms:

$$
q_2=(R^2-2R+1)+(R^2+2R+1).
$$

Consequently,

$$
q_2=2R^2+2.
$$

### 31.3 — Exact Distance Difference

$$
q_2-q_1=(2R^2+2)-2R^2=2.
$$

The corresponding log-likelihood
difference is

$$
\ell_1-\ell_2=1.
$$

### 31.4 — Exact Posterior Under Equal Priors

$$
p_1=\frac1{1+e^{-1}}.
$$

Numerically,

$$
p_1\approx0.731058578630.
$$

Similarly,

$$
p_2\approx0.268941421370.
$$

### 31.5 — Large-Magnitude Observation

Set

$$
R=10^{150}.
$$

The individual squared distances are
approximately

$$
2\times10^{300}.
$$

Their exact difference remains two.

Ordinary binary64 arithmetic cannot
generally preserve a difference of
two between numbers of that magnitude.

Even the preliminary residual operations
R minus one and R plus one may
round back to the same represented
value R.

### 31.6 — Consequence of Lost Contrasts

If both represented squared distances
become identical, ordinary softmax
normalisation may produce

$$
\widehat p=(1/2,1/2)^\top.
$$

That would discard the genuine
relative likelihood information.

### Mathematical Interpretation

Stable exponentiation alone cannot
repair likelihood contrasts already
destroyed during residual or
squared-distance calculation.

The numerical problem arises before
posterior normalisation.

### Implementation Verification

RBIA addresses this difficult case
through exact rational likelihood
contrast calculations.

The existing `test_ill_conditioned_near_tie_is_resolved`
test checks this mathematical example.

---

## 32. Exact Rational Likelihood Contrast Construction

Every finite binary64 value is a rational
number with denominator equal to a
power of two when written in a suitable
integer-over-integer representation.

Let

$$
x_j^{\mathrm{rat}},\qquad m_{hj}^{\mathrm{rat}},\qquad \sigma_j^{\mathrm{rat}}
$$

denote exact rational representations
of the validated floating-point inputs.

### Definition 32.1 — Exact Represented-Input Residual

$$
r_{hj}^{\mathrm{rat}}=\frac{x_j^{\mathrm{rat}}-m_{hj}^{\mathrm{rat}}}{\sigma_j^{\mathrm{rat}}}.
$$

### Definition 32.2 — Exact Represented-Input Squared Distance

$$
q_h^{\mathrm{rat}}=\sum_{j\in O_{\mathrm{eff}}}(r_{hj}^{\mathrm{rat}})^2.
$$

### Theorem 32.1 — Exactness of Rational Squared Distances

For finite represented observation values,
finite represented means and positive
represented measurement standard deviations,
the rational squared-distance expression
can be evaluated without intermediate
floating-point rounding.

### Proof

Every represented input is rational.

The difference of two rational numbers
is rational.

Division by a nonzero rational number
produces another rational number.

The square of a rational number is
rational.

A finite sum of rational numbers
is rational.

Exact rational arithmetic evaluates
these operations through integer
arithmetic rather than rounding every
intermediate result to binary64.

Consequently, the calculated squared
distance equals the exact mathematical
expression evaluated on the represented
inputs.

**Q.E.D.**

### Theorem 32.2 — Exact Relative Contrast Before Conversion

Define

$$
q_{\min}^{\mathrm{rat}}=\min_{g\in S_\pi}q_g^{\mathrm{rat}}.
$$

Then the exact represented-input
likelihood contrast is

$$
c_h^{\mathrm{rat}}=\frac{q_{\min}^{\mathrm{rat}}-q_h^{\mathrm{rat}}}{2}.
$$

This contrast can be constructed
without first converting the potentially
enormous absolute squared distances
back to binary64.

### Mathematical Interpretation

Even when individual squared distances
exceed the representable float64 range,
their relative difference may remain
small and mathematically significant.

Exact rational evaluation allows that
difference to be constructed before
finite-precision conversion.

### Remark 32.1 — Scope of Exactness

The rational arithmetic preserves the
represented input values.

It cannot recover:

- Physical precision absent from the measurements.
- Earlier rounding in historical mean construction.
- Information lost before numerical validation.
- Exact transcendental quantities replaced by
  floating-point approximations.

Furthermore, the final contrast conversion,
logarithmic prior addition, exponentiation
and normalisation remain finite-precision
operations.

---

## 33. Difficult-Row Detection in RBIA

The ordinary inference branch first calculates
Gaussian scores using vectorised float64
arithmetic.

For supported histories, the ideal score is

$$
\ell_h=-\frac12q_h.
$$

The implementation flags an observation row
for exact rational contrast recalculation
when at least one supported score satisfies

$$
\widehat\ell_h<-2048
$$

or when at least one supported score
is nonfinite.

### Proposition 33.1 — Exact-Arithmetic Interpretation of the Threshold

In exact real arithmetic,

$$
\ell_h<-2048
$$

is equivalent to

$$
q_h>4096.
$$

### Proof

Substitute

$$
\ell_h=-q_h/2.
$$

Then

$$
-\frac12q_h<-2048.
$$

Multiplying by negative two reverses
the inequality:

$$
q_h>4096.
$$

**Q.E.D.**

### Remark 33.1 — Numerical Predicate

The implemented condition is evaluated
on the represented floating-point score.

It is therefore a numerical screening
condition rather than an exact test
of the ideal residual distance.

### Remark 33.2 — Role of the Threshold

The threshold identifies rows containing
large or nonfinite absolute Gaussian
scores where ordinary score subtraction
may be unreliable.

For such rows, RBIA recalculates
relative contrasts using rational
arithmetic.

### Remark 33.3 — No Universal Error Certificate

The threshold is not a proof that
every row remaining in the ordinary
floating-point branch is accurately
evaluated.

Smaller residual distances can still
produce numerical cancellation,
rounding errors or ambiguous near-ties.

The numerical analysis in proof 15
addresses this distinction in greater
detail.

---

## 34. Binary64 Representation Limits

The IEEE binary64 format uses a finite
set of representable real values.

### Definition 34.1 — Largest Finite Positive Value

$$
B_{\max}=(2-2^{-52})2^{1023}.
$$

Numerically,

$$
B_{\max}\approx1.7976931348623157\times10^{308}.
$$

In particular,

$$
B_{\max}<2^{1024}.
$$

### Definition 34.2 — Smallest Positive Normal Value

$$
\tau=2^{-1022}.
$$

Numerically,

$$
\tau\approx2.2250738585072014\times10^{-308}.
$$

### Definition 34.3 — Smallest Positive Subnormal Value

$$
\eta=2^{-1074}.
$$

Numerically,

$$
\eta\approx4.9406564584124654\times10^{-324}.
$$

### Definition 34.4 — Unit Roundoff

Under round-to-nearest arithmetic,
the conventional binary64 unit roundoff is

$$
u=2^{-53}.
$$

This quantity characterises ordinary
relative rounding error away from
overflow and problematic underflow.

### Remark 34.1 — Subnormal Values

Subnormal numbers allow representable
positive values smaller than the
smallest normal value.

They provide gradual underflow rather
than an immediate transition from
the smallest normal number to zero.

Their relative precision decreases
near zero.

### Remark 34.2 — Numerical Environment

The rounding interpretations below
assume ordinary IEEE binary64 behaviour
with gradual underflow and round-to-nearest
semantics.

Different numerical environments or
nonstandard execution settings require
separate consideration.

---

## 35. Maximum Logarithmic Prior Ratio for Binary64 Weights

Let a and b be strictly positive finite
represented binary64 prior weights.

Then

$$
\eta\leq a,b\leq B_{\max}.
$$

### Theorem 35.1 — Universal Represented Prior Ratio Bound

$$
\left|\log\frac ab\right|<2098\log2.
$$

**Equation (18).**

### Proof

The largest possible ratio between two
positive finite represented weights
is bounded by

$$
\frac ab\leq\frac{B_{\max}}{\eta}.
$$

Using

$$
B_{\max}<2^{1024}
$$

and

$$
\eta=2^{-1074},
$$

we obtain

$$
\frac{B_{\max}}{\eta}<\frac{2^{1024}}{2^{-1074}}.
$$

Therefore,

$$
\frac{B_{\max}}{\eta}<2^{2098}.
$$

Taking logarithms yields

$$
\log\frac ab<2098\log2.
$$

Interchanging a and b gives the
corresponding lower bound.

Consequently,

$$
\left|\log\frac ab\right|<2098\log2.
$$

**Q.E.D.**

### Numerical Value

$$
2098\log2\approx1454.222784815.
$$

Therefore, a convenient weaker bound is

$$
\left|\log\frac ab\right|<1455.
$$

### Corollary 35.1 — Normalised Prior Odds Bound

For two supported histories,

$$
\frac{\pi_a}{\pi_b}=\frac{w_a}{w_b}.
$$

Consequently,

$$
\left|\log\frac{\pi_a}{\pi_b}\right|<2098\log2.
$$

The bound does not require the normalised
linear prior probabilities themselves
to remain representable.

### Remark 35.1 — Relative Versus Absolute Logarithmic Priors

The theorem bounds the difference between
two normalised logarithmic prior
probabilities.

It does not establish that the absolute
value of every individual normalised
logarithmic prior is below 1455.

Absolute normalised values also depend
on the total number and magnitude
of the other supported prior weights.

---

## 36. Exponential Underflow Thresholds

Consider the exponential of a nonpositive
logarithmic score.

### Definition 36.1 — Smallest Normal Exponential Scale

The logarithm of the smallest normal
binary64 value is

$$
\log\tau=-1022\log2.
$$

Numerically,

$$
\log\tau\approx-708.396418532.
$$

### Definition 36.2 — Smallest Subnormal Exponential Scale

$$
\log\eta=-1074\log2.
$$

Numerically,

$$
\log\eta\approx-744.440071921.
$$

### Theorem 36.1 — Ideal Round-to-Nearest Zero Threshold

Suppose the exact exponential result is
rounded directly to the nearest binary64
value with ties resolved to even.

If

$$
z< -1075\log2,
$$

then

$$
\mathrm{round}_{64}(e^z)=0.
$$

### Proof

The smallest positive represented
binary64 value is eta.

The midpoint between zero and eta is

$$
\frac{\eta}{2}=2^{-1075}.
$$

Every positive exact value strictly
below that midpoint rounds to zero
under nearest rounding.

If

$$
z<-1075\log2,
$$

then the monotonicity of the exponential
gives

$$
e^z<e^{-1075\log2}=2^{-1075}.
$$

Thus,

$$
e^z<\frac{\eta}{2}.
$$

The exact exponential therefore rounds
to zero.

**Q.E.D.**

### Numerical Value

$$
-1075\log2\approx-745.133219102.
$$

### Remark 36.1 — Actual Exponential Implementations

The threshold above describes ideal
rounding of the exact exponential value.

A numerical library's exponential
implementation need not be correctly
rounded for every possible argument.

The precise behaviour near the
underflow transition can depend on
the numerical environment.

### Mathematical Interpretation

Maximum centring eliminates positive
exponential overflow.

It does not eliminate the possibility
that extremely negative relative scores
produce represented zeros.

Such zeros may be unavoidable in a
finite-precision output representation.

---

## 37. Exact Rational Contrast Clipping

The difficult-case RBIA implementation constructs
exact rational centred likelihood contrasts.

Before converting those contrasts back to
float64, it applies the lower bound

$$
\widetilde c_h=\max\{-2300,c_h^{\mathrm{rat}}\}.
$$

**Equation (19).**

### Proposition 37.1 — Clipped Contrast Range

Every clipped contrast satisfies

$$
-2300\leq\widetilde c_h\leq0.
$$

### Proof

Every exact centred likelihood contrast
is nonpositive.

Taking the maximum of that contrast
and negative 2300 ensures that the
result is at least negative 2300.

Both arguments of the maximum are
nonpositive.

Therefore, the result cannot exceed zero.

**Q.E.D.**

### Corollary 37.1 — Maximum Preservation

At least one supported exact likelihood
contrast equals zero.

Clipping leaves that contrast unchanged.

Consequently,

$$
\max_{h\in S_\pi}\widetilde c_h=0.
$$

### Mathematical Interpretation

A rational likelihood contrast can possess
a magnitude far exceeding the representable
binary64 range.

The clipping operation bounds its
magnitude before conversion.

Clipping is not an exact probability
invariance.

It deliberately replaces sufficiently
negative contrasts with a finite
lower threshold.

The following sections quantify the
mathematical justification and limitations
of that approximation.

---

## 38. Mathematical Justification of the Negative 2300 Threshold

Let a be a supported history attaining the
best likelihood:

$$
c_a=0.
$$

Consider another supported history h
whose exact likelihood contrast satisfies

$$
c_h\leq-2300.
$$

After clipping,

$$
\widetilde c_h=-2300.
$$

The corresponding combined logarithmic
posterior score is

$$
\widetilde z_h=\widetilde c_h+\log\pi_h.
$$

The reference history has combined score

$$
z_a=\log\pi_a.
$$

### Theorem 38.1 — Clipped Relative Posterior Weight Bound

For finite positive binary64 prior weights,

$$
\widetilde z_h-z_a<-2300+2098\log2.
$$

**Equation (20).**

### Proof

By substitution,

$$
\widetilde z_h-z_a=-2300+\log\frac{\pi_h}{\pi_a}.
$$

The normalised prior odds equal the
original prior weight ratio.

By Theorem 35.1,

$$
\log\frac{\pi_h}{\pi_a}<2098\log2.
$$

Consequently,

$$
\widetilde z_h-z_a<-2300+2098\log2.
$$

**Q.E.D.**

### Numerical Bound

$$
-2300+2098\log2\approx-845.777215185.
$$

In particular,

$$
\widetilde z_h-z_a<-845.
$$

### Theorem 38.2 — Relative Weight Below Half the Smallest Subnormal

$$
e^{\widetilde z_h-z_a}<\frac{\eta}{2}.
$$

### Proof

From Theorem 38.1,

$$
\widetilde z_h-z_a<-845.
$$

Also,

$$
-845<-1075\log2.
$$

Therefore,

$$
e^{\widetilde z_h-z_a}<e^{-1075\log2}.
$$

Since

$$
e^{-1075\log2}=2^{-1075}=\frac{\eta}{2},
$$

the result follows.

**Q.E.D.**

### Corollary 38.1 — Final Maximum-Centred Exponential Bound

Let

$$
\widetilde z_\ast=\max_g\widetilde z_g.
$$

Because the maximum is at least the
reference history's score,

$$
\widetilde z_\ast\geq z_a.
$$

Consequently,

$$
\widetilde z_h-\widetilde z_\ast\leq\widetilde z_h-z_a.
$$

Therefore,

$$
e^{\widetilde z_h-\widetilde z_\ast}<\frac{\eta}{2}.
$$

### Mathematical Interpretation

Even the greatest possible relative
prior advantage between finite positive
binary64 input weights cannot compensate
for a likelihood contrast of negative 2300
sufficiently to produce a representable
individual maximum-centred exponential
under ideal nearest rounding.

The threshold includes a substantial
margin below the ideal binary64
exponential underflow boundary.

### Important Limitation

This theorem does not establish that
the complete numerical posterior is
correctly rounded.

It establishes a bound on individual
clipped relative weights under the
specified mathematical assumptions.

Errors in score construction, logarithmic
prior evaluation, exponential evaluation
and final normalisation remain separate
considerations.

---

## 39. Total Variation Effect of Likelihood Contrast Clipping

This section quantifies the mathematical
difference introduced by replacing
very negative likelihood contrasts
with the clipping threshold.

Let the original nonnegative posterior
weights be

$$
a_h=\pi_he^{c_h}.
$$

Let the clipped weights be

$$
b_h=\pi_he^{\widetilde c_h}.
$$

Since

$$
\widetilde c_h\geq c_h,
$$

we have

$$
b_h\geq a_h.
$$

Define

$$
A=\sum_ha_h
$$

and

$$
E=\sum_h(b_h-a_h).
$$

The original posterior is

$$
p_h=\frac{a_h}{A}.
$$

The clipped posterior is

$$
q_h=\frac{b_h}{A+E}.
$$

### Theorem 39.1 — General Nonnegative Weight Perturbation Bound

$$
D_{\mathrm{TV}}(p,q)\leq\frac{E}{A+E}.
$$

**Equation (21).**

### Proof

If E equals zero, the weight vectors
agree and the total variation distance
equals zero.

Assume E is positive.

Define a probability distribution by

$$
r_h=\frac{b_h-a_h}{E}.
$$

Every coordinate is nonnegative and

$$
\sum_hr_h=1.
$$

Now write

$$
b_h=a_h+Er_h.
$$

The clipped posterior becomes

$$
q_h=\frac{a_h+Er_h}{A+E}.
$$

Substituting

$$
a_h=Ap_h
$$

gives

$$
q_h=\frac{A}{A+E}p_h+\frac{E}{A+E}r_h.
$$

Subtracting p-h,

$$
q_h-p_h=\frac{E}{A+E}(r_h-p_h).
$$

Taking absolute values and summing,

$$
D_{\mathrm{TV}}(p,q)=\frac{E}{A+E}D_{\mathrm{TV}}(p,r).
$$

Since total variation is at most one,

$$
D_{\mathrm{TV}}(p,q)\leq\frac{E}{A+E}.
$$

**Q.E.D.**

### Theorem 39.2 — Explicit Binary64 Prior-Based Clipping Bound

Let T denote the set of supported
histories whose likelihood contrasts
are strictly below negative 2300.

Let

$$
t=|T|.
$$

Then

$$
D_{\mathrm{TV}}(p,q)\leq\frac{t\theta}{1+t\theta},
$$

where

$$
\theta=e^{-2300+2098\log2}.
$$

**Equation (22).**

### Proof

Choose a best-likelihood supported history a.

Because its contrast equals zero,

$$
a_a=\pi_a.
$$

Consequently,

$$
A\geq\pi_a.
$$

For every actually clipped history,

$$
0\leq b_h-a_h\leq\pi_he^{-2300}.
$$

Therefore,

$$
E\leq\sum_{h\in T}\pi_he^{-2300}.
$$

Dividing by A and using the reference
weight lower bound,

$$
\frac EA\leq\sum_{h\in T}\frac{\pi_h}{\pi_a}e^{-2300}.
$$

Each prior ratio is strictly less than

$$
e^{2098\log2}.
$$

Hence,

$$
\frac EA\leq t\theta.
$$

The function

$$
g(v)=\frac{v}{1+v}
$$

is increasing for nonnegative v.

Applying Theorem 39.1 gives

$$
D_{\mathrm{TV}}(p,q)\leq\frac{E/A}{1+E/A}\leq\frac{t\theta}{1+t\theta}.
$$

**Q.E.D.**

### Corollary 39.1 — Simpler Clipping Bound

Since

$$
\frac{v}{1+v}\leq v
$$

for nonnegative v,

$$
D_{\mathrm{TV}}(p,q)\leq te^{-2300+2098\log2}.
$$

### Remark 39.1 — Aggregate Versus Individual Weight

The bound accounts explicitly for the
number of clipped supported histories.

An individual probability smaller than
the binary64 representation threshold
does not logically establish that an
arbitrary aggregate of such probabilities
is also negligible.

### Remark 39.2 — Correct Rounding Is a Stronger Requirement

Even a mathematically tiny perturbation
can change the rounded representation
of another probability if that probability
lies sufficiently close to a rounding
boundary.

Consequently, a small clipping error
bound is not a universal proof of
correct rounding for the final
posterior array.

---

## 40. General Sufficient Contrast-Clipping Threshold

Consider a clipping magnitude T greater
than zero.

Define

$$
\widetilde c_h=\max\{-T,c_h\}.
$$

Suppose positive prior log-odds satisfy
the uniform bound

$$
\log\frac{\pi_h}{\pi_a}\leq B.
$$

### Theorem 40.1 — Sufficient Individual Underflow Threshold

If

$$
T>B+1075\log2,
$$

then every clipped history has
maximum-centred relative exponential
strictly below half the smallest
positive binary64 subnormal value.

### Proof

For a clipped history, its combined
score relative to a best-likelihood
reference is at most

$$
-T+B.
$$

Under the stated threshold condition,

$$
-T+B<-1075\log2.
$$

The maximum combined score is at
least the reference score.

Thus the final centred score is
also strictly below negative 1075
times log two.

Exponentiating gives

$$
e^{\widetilde z_h-\widetilde z_\ast}<2^{-1075}=\frac{\eta}{2}.
$$

**Q.E.D.**

### Corollary 40.1 — Binary64 Prior-Based Sufficient Threshold

Using

$$
B=2098\log2,
$$

a sufficient clipping magnitude is

$$
T>3173\log2.
$$

Numerically,

$$
3173\log2\approx2199.356003917.
$$

The implemented clipping magnitude
of 2300 satisfies this condition.

### Remark 40.1 — Threshold Selection Scope

This establishes one sufficient
mathematical bound.

It does not establish that 2300 is
the uniquely optimal implementation
threshold.

It also does not replace empirical
numerical verification.

### Remark 40.2 — Different Probability Representations

If RBIA were extended to accept
arbitrary-precision prior weights,
the binary64 input prior-ratio bound
would no longer apply directly.

The clipping threshold would require
reconsideration under the new
representation assumptions.

---

## 41. Log-Sum-Exp Translation and Monotonicity Properties

### Theorem 41.1 — Log-Partition Translation Identity

For finite c,

$$
F(z+c\mathbf{1})=F(z)+c.
$$

### Proof

$$
F(z+c\mathbf{1})=\log\sum_he^{z_h+c}.
$$

Factor the common exponential:

$$
F(z+c\mathbf{1})=\log\left(e^c\sum_he^{z_h}\right).
$$

Taking logarithms of the product gives

$$
F(z+c\mathbf{1})=c+F(z).
$$

**Q.E.D.**

### Theorem 41.2 — Coordinatewise Monotonicity

If two admissible score vectors satisfy

$$
z_h\leq y_h
$$

for every coordinate, then

$$
F(z)\leq F(y).
$$

### Proof

The exponential function preserves
coordinatewise ordering:

$$
e^{z_h}\leq e^{y_h}.
$$

Summation preserves the inequality:

$$
\sum_he^{z_h}\leq\sum_he^{y_h}.
$$

Both sums are strictly positive.

Applying the increasing logarithm proves
the result.

**Q.E.D.**

### Mathematical Interpretation

The log-partition function changes
predictably under common shifts and
coordinatewise score perturbations.

These properties provide global
stability bounds without requiring
differential approximations.

---

## 42. Global Log-Sum-Exp Stability

Consider two finite score vectors z and y
on the same fixed support.

Define their maximum coordinate perturbation by

$$
\varepsilon=\|z-y\|_\infty.
$$

### Theorem 42.1 — Global Maximum-Norm Lipschitz Bound

$$
|F(z)-F(y)|\leq\|z-y\|_\infty.
$$

**Equation (23).**

### Proof

By the definition of epsilon,

$$
y_h-\varepsilon\leq z_h\leq y_h+\varepsilon
$$

for every supported coordinate.

By coordinatewise monotonicity,

$$
F(y-\varepsilon\mathbf{1})\leq F(z)\leq F(y+\varepsilon\mathbf{1}).
$$

Using log-partition translation,

$$
F(y)-\varepsilon\leq F(z)\leq F(y)+\varepsilon.
$$

Consequently,

$$
|F(z)-F(y)|\leq\varepsilon.
$$

**Q.E.D.**

### Corollary 42.1 — Sharpness

The coefficient one cannot be reduced
universally.

For

$$
z=y+c\mathbf{1},
$$

we have

$$
|F(z)-F(y)|=|c|=\|z-y\|_\infty.
$$

### Corollary 42.2 — Log-Posterior Stability

Let

$$
p=\mathrm{softmax}(z),\qquad q=\mathrm{softmax}(y).
$$

Then

$$
|\log p_h-\log q_h|\leq2\|z-y\|_\infty
$$

for every supported coordinate.

### Proof

The normalised logarithmic probabilities
satisfy

$$
\log p_h=z_h-F(z)
$$

and

$$
\log q_h=y_h-F(y).
$$

Subtracting and applying the triangle
inequality gives

$$
|\log p_h-\log q_h|\leq|z_h-y_h|+|F(z)-F(y)|.
$$

Each term is bounded by epsilon.

Consequently,

$$
|\log p_h-\log q_h|\leq2\varepsilon.
$$

**Q.E.D.**

### Remark 42.1 — Fixed Support Requirement

Ordinary finite score perturbations cannot
activate a negative-infinity coordinate.

Changes in historical support require
separate treatment.

See [Prior Perturbation and Sensitivity](11-prior-sensitivity.md).

---

## 43. Shift-Invariant Score Perturbation Bounds

Let y be a perturbed finite score vector:

$$
y=z+v.
$$

Define the score perturbation oscillation by

$$
R=\max_hv_h-\min_hv_h.
$$

### Theorem 43.1 — Exact Posterior Reweighting

If

$$
p=\mathrm{softmax}(z)
$$

and

$$
q=\mathrm{softmax}(z+v),
$$

then

$$
q_h=\frac{p_he^{v_h}}{\sum_gp_ge^{v_g}}.
$$

### Proof

By definition,

$$
q_h=\frac{e^{z_h+v_h}}{\sum_ge^{z_g+v_g}}.
$$

Divide numerator and denominator
by the original exponential sum

$$
\sum_ge^{z_g}.
$$

This gives

$$
q_h=\frac{p_he^{v_h}}{\sum_gp_ge^{v_g}}.
$$

**Q.E.D.**

### Theorem 43.2 — Log-Probability Perturbation Bound

For every supported coordinate,

$$
|\log q_h-\log p_h|\leq R.
$$

**Equation (24).**

### Proof

Let

$$
a=\min_hv_h,\qquad b=\max_hv_h.
$$

Then

$$
e^a\leq e^{v_h}\leq e^b.
$$

Taking the p-weighted average gives

$$
e^a\leq\sum_gp_ge^{v_g}\leq e^b.
$$

Applying the logarithm,

$$
a\leq\log\sum_gp_ge^{v_g}\leq b.
$$

By Theorem 43.1,

$$
\log q_h-\log p_h=v_h-\log\sum_gp_ge^{v_g}.
$$

Both quantities on the right lie
between a and b.

Their absolute difference is therefore
at most

$$
b-a=R.
$$

**Q.E.D.**

### Corollary 43.1 — Relative Probability Bound

$$
e^{-R}\leq\frac{q_h}{p_h}\leq e^R.
$$

### Mathematical Interpretation

A common error added to every score
has zero oscillation and produces
no exact posterior change.

Differences between score errors,
rather than their common absolute
component, determine the resulting
probability perturbation.

---

## 44. Sharp Total Variation Stability of Softmax

Under the fixed-support perturbation
construction of Section 43,

$$
q_h=\frac{p_he^{v_h}}{\sum_gp_ge^{v_g}}.
$$

### Theorem 44.1 — Global Oscillation Bound

$$
D_{\mathrm{TV}}(p,q)\leq\tanh\left(\frac{R}{4}\right).
$$

**Equation (25).**

### Proof

Define the positive reweighting factors by

$$
r_h=e^{v_h}.
$$

Their minimum and maximum are

$$
a=e^{\min_hv_h}
$$

and

$$
b=e^{\max_hv_h}.
$$

The sharp multiplicative reweighting
bound established in

[Prior Perturbation and Sensitivity](11-prior-sensitivity.md)

gives

$$
D_{\mathrm{TV}}(p,q)\leq\frac{\sqrt b-\sqrt a}{\sqrt b+\sqrt a}.
$$

Divide numerator and denominator
by the positive quantity square
root of a:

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

Recognising the hyperbolic tangent
identity gives

$$
D_{\mathrm{TV}}(p,q)\leq\tanh(R/4).
$$

**Q.E.D.**

### Corollary 44.1 — Uniform Score Error Bound

If

$$
|v_h|\leq\varepsilon
$$

for every supported history, then

$$
R\leq2\varepsilon.
$$

Consequently,

$$
D_{\mathrm{TV}}(p,q)\leq\tanh(\varepsilon/2).
$$

### Corollary 44.2 — Linear Perturbation Bound

Because

$$
\tanh t\leq t
$$

for nonnegative t,

$$
D_{\mathrm{TV}}(p,q)\leq R/4.
$$

### Mathematical Interpretation

The softmax transformation possesses
a global robustness bound with respect
to bounded relative logarithmic score
errors.

This result applies to perturbations
in either likelihood scores or
logarithmic prior scores, provided
the support remains fixed.

### Numerical Limitation

The theorem requires an independently
established bound on the actual score
errors.

RBIA does not expose a universal
a posteriori error certificate supplying
such a bound for every numerical
calculation.

---

## 45. Stability of Historical Decisions Under Score Errors

Suppose a is the unique largest
original supported score.

Define the score margin by

$$
\gamma_z=z_a-\max_{b\in S_\pi,\ b\neq a}z_b.
$$

Assume at least two supported histories.

By uniqueness,

$$
\gamma_z>0.
$$

Let the perturbed scores be

$$
y_h=z_h+v_h.
$$

### Theorem 45.1 — Score-Based MAP Stability

If

$$
\mathrm{osc}(v)<\gamma_z,
$$

then a remains the unique maximum
score and therefore the unique
MAP history.

### Proof

For any supported competing history b,

$$
y_a-y_b=z_a-z_b+v_a-v_b.
$$

The original pairwise margin satisfies

$$
z_a-z_b\geq\gamma_z.
$$

Also,

$$
v_a-v_b\geq-\mathrm{osc}(v).
$$

Consequently,

$$
y_a-y_b\geq\gamma_z-\mathrm{osc}(v).
$$

Under the stated strict inequality,
the right-hand side is positive.

Therefore,

$$
y_a>y_b
$$

for every supported competitor.

The original unique MAP history is
preserved.

**Q.E.D.**

### Corollary 45.1 — Uniform Numerical Score Error

If

$$
|v_h|\leq\varepsilon
$$

for every supported coordinate, then
a sufficient MAP stability condition is

$$
2\varepsilon<\gamma_z.
$$

### Remark 45.1 — Sharpness

For unrestricted fixed-support perturbations
with bounded oscillation, the threshold
is exact.

A perturbation equal to the smallest
score margin can create a tie between
the selected history and its closest
competitor.

### Mathematical Interpretation

A numerical posterior can change
slightly without changing the historical
MAP decision.

Conversely, a near-tie in logarithmic
scores may make the selected history
sensitive to small numerical perturbations.

Probability stability and classification
stability must therefore be evaluated
separately.

---

## 46. Differential Structure of Log-Sum-Exp

Restrict attention to finite scores on
a fixed positive support S.

Define

$$
F(z)=\log\sum_{h\in S}e^{z_h}.
$$

Let

$$
p_h=\frac{e^{z_h}}{\sum_ge^{z_g}}.
$$

### Theorem 46.1 — Gradient Identity

$$
\nabla F(z)=p.
$$

**Equation (26).**

### Proof

Differentiating with respect to z-h,

$$
\frac{\partial F}{\partial z_h}=\frac{e^{z_h}}{\sum_ge^{z_g}}.
$$

The right-hand side is the corresponding
softmax probability.

Therefore,

$$
\frac{\partial F}{\partial z_h}=p_h.
$$

Collecting the coordinates yields the
gradient identity.

**Q.E.D.**

### Mathematical Interpretation

The posterior probability vector is
the gradient of the logarithmic
normalisation function with respect
to its historical scores.

This establishes a direct connection
between Bayesian posterior normalisation
and convex analysis.

---

## 47. Softmax Jacobian

### Theorem 47.1 — Coordinatewise Softmax Derivative

$$
\frac{\partial p_h}{\partial z_g}=p_h(\delta_{hg}-p_g).
$$

### Proof

Define

$$
Z=\sum_je^{z_j}.
$$

Then

$$
p_h=\frac{e^{z_h}}Z.
$$

Applying the quotient rule gives

$$
\frac{\partial p_h}{\partial z_g}=\frac{\delta_{hg}e^{z_h}Z-e^{z_h}e^{z_g}}{Z^2}.
$$

Separate the terms:

$$
\frac{\partial p_h}{\partial z_g}=\delta_{hg}\frac{e^{z_h}}Z-\frac{e^{z_h}}Z\frac{e^{z_g}}Z.
$$

Recognising the softmax coordinates gives

$$
\frac{\partial p_h}{\partial z_g}=\delta_{hg}p_h-p_hp_g.
$$

Factoring p-h proves the result.

**Q.E.D.**

### Theorem 47.2 — Matrix Jacobian Representation

$$
J(z)=\mathrm{diag}(p)-pp^\top.
$$

**Equation (27).**

### Proof

The diagonal entries of the Jacobian are

$$
p_h-p_h^2.
$$

Its off-diagonal entries are

$$
-p_hp_g.
$$

These are exactly the entries of the
stated matrix representation.

**Q.E.D.**

### Corollary 47.1 — Common-Shift Null Direction

$$
J(z)\mathbf{1}=0.
$$

### Proof

Using posterior normalisation,

$$
J\mathbf{1}=\mathrm{diag}(p)\mathbf{1}-p(p^\top\mathbf{1}).
$$

Consequently,

$$
J\mathbf{1}=p-p=0.
$$

**Q.E.D.**

### Corollary 47.2 — Own-Score Sensitivity

$$
\frac{\partial p_h}{\partial z_h}=p_h(1-p_h).
$$

Since

$$
p_h(1-p_h)\leq\frac14,
$$

the maximum own-score derivative is one-quarter.

### Corollary 47.3 — Cross-Score Sensitivity

For distinct supported histories,

$$
\frac{\partial p_h}{\partial z_g}=-p_hp_g.
$$

Increasing one supported logarithmic score
increases its own probability and
decreases every other supported probability.

---

## 48. Convexity and Covariance Structure

### Theorem 48.1 — Log-Sum-Exp Hessian

$$
\nabla^2F(z)=\mathrm{diag}(p)-pp^\top.
$$

### Proof

The gradient of F is p.

Differentiating that gradient gives
the softmax Jacobian established
in Theorem 47.2.

**Q.E.D.**

### Theorem 48.2 — Positive Semidefiniteness

For every real vector v,

$$
v^\top\nabla^2F(z)v\geq0.
$$

### Proof

Using the Hessian representation,

$$
v^\top\nabla^2F(z)v=\sum_hp_hv_h^2-\left(\sum_hp_hv_h\right)^2.
$$

This is the variance of a discrete
random variable taking the value
v-h with probability p-h.

Consequently,

$$
v^\top\nabla^2F(z)v=\mathrm{Var}_p(v_H)\geq0.
$$

**Q.E.D.**

### Corollary 48.1 — Convexity

The log-sum-exp function is convex
on the finite supported score space.

### Corollary 48.2 — Strict Convexity After Removing Common Shifts

On the zero-sum relative-score subspace,

$$
\mathbf{1}^\top z=0,
$$

the log-sum-exp function is strictly
convex whenever at least two histories
are positively supported.

This follows because the variance
quadratic form is strictly positive
for every nonconstant nonzero direction.

### Corollary 48.3 — Categorical Covariance

Let Y be a one-hot random historical
indicator vector distributed according
to p.

Then

$$
\mathrm{Cov}(Y)=\nabla^2F(z).
$$

### Relationship to Earlier Proofs

The same matrix structure appears in:

- [Prior Perturbation and Sensitivity](11-prior-sensitivity.md).
- [Information Theory](12-information.md).
- [Generative Simulation](13-simulation.md).

It connects posterior normalisation,
categorical uncertainty and
logarithmic sensitivity.

---

## 49. Spectral and Euclidean Stability

### Theorem 49.1 — Softmax Jacobian Spectral Bound

Every eigenvalue of the softmax Jacobian
satisfies

$$
0\leq\lambda_i(J)\leq\frac12.
$$

### Proof

Positive semidefiniteness establishes
the lower bound.

The diagonal entry in row h is

$$
J_{hh}=p_h(1-p_h).
$$

The sum of the absolute off-diagonal
entries in that row is

$$
\sum_{g\neq h}|J_{hg}|=p_h\sum_{g\neq h}p_g.
$$

Because probabilities sum to one,

$$
\sum_{g\neq h}|J_{hg}|=p_h(1-p_h).
$$

The Gershgorin circle theorem therefore
places every real eigenvalue in at
least one interval of the form

$$
[0,2p_h(1-p_h)].
$$

Since

$$
p_h(1-p_h)\leq\frac14,
$$

every eigenvalue is at most one-half.

**Q.E.D.**

### Theorem 49.2 — Global Euclidean Softmax Bound

For two finite score vectors on the
same support,

$$
\|\mathrm{softmax}(z+v)-\mathrm{softmax}(z)\|_2\leq\frac12\|v\|_2.
$$

**Equation (28).**

### Proof

Along the straight-line score path,

$$
p(z+v)-p(z)=\int_0^1J(z+tv)v\,dt.
$$

Taking Euclidean norms gives

$$
\|p(z+v)-p(z)\|_2\leq\int_0^1\|J(z+tv)v\|_2\,dt.
$$

By the induced matrix norm inequality,

$$
\|J(z+tv)v\|_2\leq\|J(z+tv)\|_2\|v\|_2.
$$

The spectral bound yields

$$
\|J(z+tv)\|_2\leq\frac12.
$$

Consequently,

$$
\|p(z+v)-p(z)\|_2\leq\frac12\|v\|_2.
$$

**Q.E.D.**

### Corollary 49.1 — Sharpness

The coefficient one-half is sharp.

For two equally probable histories,

$$
p=(1/2,1/2)^\top.
$$

The Jacobian has eigenvalues zero
and one-half.

Arbitrarily small perturbations in the
corresponding nonconstant direction
approach the limiting ratio of one-half.

---

## 50. Entropy Representation of Log-Sum-Exp

Let z be a finite score vector on
a fixed support.

Let

$$
p=\mathrm{softmax}(z).
$$

The Shannon entropy of a probability
distribution q is

$$
\mathsf H(q)=-\sum_hq_h\log q_h.
$$

### Theorem 50.1 — Log-Partition Entropy Identity

$$
F(z)=p^\top z+\mathsf H(p).
$$

**Equation (29).**

### Proof

The normalised logarithmic posterior is

$$
\log p_h=z_h-F(z).
$$

Multiply by p-h and sum:

$$
\sum_hp_h\log p_h=\sum_hp_hz_h-F(z)\sum_hp_h.
$$

Since the posterior is normalised,

$$
\sum_hp_h\log p_h=p^\top z-F(z).
$$

Multiplying by negative one gives

$$
\mathsf H(p)=F(z)-p^\top z.
$$

Rearranging proves the result.

**Q.E.D.**

### Mathematical Interpretation

The log-partition function combines:

1. The posterior-weighted mean logarithmic score.
2. The entropy of the posterior distribution.

This identity connects logarithmic
normalisation with the information-theoretic
analysis established in proof 12.

---

## 51. Variational Characterisation of Softmax

Let the admissible probability distributions
be restricted to the fixed score support.

### Theorem 51.1 — Entropy-Regularised Variational Identity

$$
F(z)=\max_{q\in\Delta_S}\left\{q^\top z+\mathsf H(q)\right\}.
$$

**Equation (30).**

The unique maximiser is

$$
q=\mathrm{softmax}(z).
$$

### Proof

Let

$$
p=\mathrm{softmax}(z).
$$

For every supported coordinate,

$$
\log p_h=z_h-F(z).
$$

Consider the relative entropy from q
to p:

$$
D_{\mathrm{KL}}(q\Vert p)=\sum_{h:q_h>0}q_h\log\frac{q_h}{p_h}.
$$

Expand the logarithmic ratio:

$$
D_{\mathrm{KL}}(q\Vert p)=\sum_hq_h\log q_h-\sum_hq_h\log p_h.
$$

Substitute the normalised log-score
identity:

$$
D_{\mathrm{KL}}(q\Vert p)=\sum_hq_h\log q_h-\sum_hq_hz_h+F(z)\sum_hq_h.
$$

The probability vector q is normalised.

Therefore,

$$
D_{\mathrm{KL}}(q\Vert p)=-\mathsf H(q)-q^\top z+F(z).
$$

Rearrange:

$$
q^\top z+\mathsf H(q)=F(z)-D_{\mathrm{KL}}(q\Vert p).
$$

By Gibbs' inequality,

$$
D_{\mathrm{KL}}(q\Vert p)\geq0.
$$

Consequently,

$$
q^\top z+\mathsf H(q)\leq F(z).
$$

Equality holds precisely when

$$
q=p.
$$

Thus the maximum is F(z), attained
uniquely by the softmax distribution.

**Q.E.D.**

### Corollary 51.1 — Relative Entropy Optimality Gap

$$
F(z)-[q^\top z+\mathsf H(q)]=D_{\mathrm{KL}}(q\Vert p).
$$

### Mathematical Interpretation

The softmax distribution uniquely
maximises the sum of expected
logarithmic score and Shannon entropy.

This is an exact variational identity.

It does not mean that RBIA modifies
Bayes' theorem by introducing an
independently chosen regularisation
parameter.

The identity characterises the same
Bayesian normalisation transformation.

---

## 52. Bregman Divergence of the Log-Partition Function

Consider two finite score vectors z and y
on the same support.

Define

$$
p=\mathrm{softmax}(z)
$$

and

$$
q=\mathrm{softmax}(y).
$$

### Theorem 52.1 — Relative Entropy as a Log-Partition Divergence

$$
D_{\mathrm{KL}}(p\Vert q)=F(y)-F(z)-p^\top(y-z).
$$

**Equation (31).**

### Proof

The normalised logarithmic probabilities
are

$$
\log p_h=z_h-F(z)
$$

and

$$
\log q_h=y_h-F(y).
$$

Their difference is

$$
\log\frac{p_h}{q_h}=z_h-y_h-F(z)+F(y).
$$

Multiply by p-h and sum over the
supported historical space:

$$
D_{\mathrm{KL}}(p\Vert q)=p^\top(z-y)-F(z)\sum_hp_h+F(y)\sum_hp_h.
$$

Since the posterior is normalised,

$$
D_{\mathrm{KL}}(p\Vert q)=p^\top(z-y)-F(z)+F(y).
$$

Rearranging proves the result.

**Q.E.D.**

### Corollary 52.1 — Bregman Divergence Representation

Because

$$
\nabla F(z)=p,
$$

we obtain

$$
D_{\mathrm{KL}}(p\Vert q)=F(y)-F(z)-\nabla F(z)^\top(y-z).
$$

### Corollary 52.2 — Local Quadratic Approximation

For a small perturbation v,

$$
D_{\mathrm{KL}}(p(z)\Vert p(z+v))=\frac12v^\top J(z)v+O(\|v\|_2^3).
$$

### Proof

Apply the third-order remainder form
of Taylor's theorem to the smooth
log-partition function:

$$
F(z+v)=F(z)+\nabla F(z)^\top v+\frac12v^\top\nabla^2F(z)v+O(\|v\|_2^3).
$$

Substitute into Theorem 52.1.

The constant and linear terms cancel.

Using

$$
\nabla^2F(z)=J(z)
$$

gives the stated approximation.

**Q.E.D.**

### Corollary 52.3 — Global Relative Entropy Bound

Using the universal Hessian spectral
bound,

$$
D_{\mathrm{KL}}(p(z)\Vert p(z+v))\leq\frac14\|v\|_2^2.
$$

This follows from Taylor's theorem
with integral remainder and the
bound

$$
\|J(z+tv)\|_2\leq\frac12.
$$

### Mathematical Interpretation

Relative entropy between two softmax
distributions is the convexity gap
of the log-partition function.

The local geometry of that gap is
determined by the categorical
covariance matrix.

---

## 53. Common Gaussian Constants and Marginal Evidence

The full Gaussian conditional likelihood
contains the common observation-dependent
normalisation term

$$
\log L_h=C_O+\ell_h.
$$

The prior predictive observation density is

$$
f_\pi(x_O)=\sum_h\pi_hL_h(x_O).
$$

### Theorem 53.1 — Full Log-Evidence Representation

$$
\log f_\pi(x_O)=C_O+\log\sum_he^{\log\pi_h+\ell_h}.
$$

### Proof

Substitute the complete likelihood:

$$
f_\pi(x_O)=\sum_h\pi_he^{C_O+\ell_h}.
$$

Extract the common factor:

$$
f_\pi(x_O)=e^{C_O}\sum_he^{\log\pi_h+\ell_h}.
$$

Taking logarithms establishes the result.

**Q.E.D.**

### Corollary 53.1 — Centred Log-Evidence

Using

$$
\ell_h=\ell_\ast+c_h,
$$

we obtain

$$
\log f_\pi(x_O)=C_O+\ell_\ast+\log\sum_he^{\log\pi_h+c_h}.
$$

### Mathematical Interpretation

Posterior probabilities can discard
common likelihood constants because
they cancel during normalisation.

Absolute marginal observation evidence
cannot generally discard those constants.

### Remark 53.1 — Uninformative Features

When historically uninformative observed
features are omitted from posterior
inference, their common likelihood
contributions must be restored if
calculating the full marginal density
of the original observed vector.

### Remark 53.2 — Clipped Contrasts

Clipped likelihood contrasts do not
represent every original exact absolute
likelihood value.

Recovering full model evidence therefore
requires retaining the appropriate
unclipped likelihood information and
common factors.

### Implementation Scope

RBIA v0.1.3 exposes posterior probabilities.

It does not provide a dedicated public
method for absolute marginal log-evidence,
Bayes factors between complete models
or model evidence optimisation.

---

## 54. Repeated Evidence in Logarithmic Space

**Status: Derived theoretical extension.**

Suppose conditionally independent repeated
measurements concern one shared historical
hypothesis.

The repeated-observation posterior is

$$
p_h^{(n)}=\frac{\pi_h\prod_{i=1}^{n}L_h(x_i)}{\sum_g\pi_g\prod_{i=1}^{n}L_g(x_i)}.
$$

### Theorem 54.1 — Repeated Logarithmic Score

Define

$$
z_h^{(n)}=\log\pi_h+\sum_{i=1}^{n}\log L_h(x_i).
$$

Then

$$
p^{(n)}=\mathrm{softmax}(z^{(n)}).
$$

### Proof

Exponentiating the combined score gives

$$
e^{z_h^{(n)}}=\pi_h\prod_{i=1}^{n}L_h(x_i).
$$

Normalising these exponential weights
produces exactly the repeated-observation
Bayesian posterior.

**Q.E.D.**

### Corollary 54.1 — Per-Observation Common-Shift Cancellation

For any finite observation-specific
constants a-i, define

$$
c_{ih}=\log L_h(x_i)-a_i.
$$

Then

$$
p^{(n)}=\mathrm{softmax}\left(\log\pi+\sum_{i=1}^{n}c_i\right).
$$

### Proof

The transformed combined score equals
the original combined score minus
the common constant

$$
\sum_{i=1}^{n}a_i.
$$

Softmax translation invariance therefore
preserves the posterior.

**Q.E.D.**

### Remark 54.1 — Prior Applied Once

The historical logarithmic prior appears
once in the combined repeated score.

Adding complete single-observation
posterior log scores without correcting
repeated prior contributions generally
changes the intended mathematical model.

### Remark 54.2 — Clipping Across Repeated Evidence

The single-observation clipping argument
does not automatically justify clipping
each independent log-likelihood contribution
before accumulating repeated evidence.

Evidence from later observations may
favour a history that was strongly
disfavoured by earlier observations.

Premature clipping can alter the
eventual accumulated log-likelihood
ratio.

A repeated-evidence implementation
requires a separate numerical design.

### Implementation Scope

RBIA's ordinary row-wise inference API
treats observation rows as separate
entities.

It does not automatically accumulate
their scores as repeated evidence
about one latent historical hypothesis.

See [Generative Simulation](13-simulation.md).

---

## 55. Complete Worked Logarithmic Normalisation Example

Consider three historical hypotheses with
unnormalised prior weights

$$
w=(3,1,0)^\top.
$$

The mathematical prior is

$$
\pi=(3/4,1/4,0)^\top.
$$

Suppose their Gaussian squared residual
distances are

$$
q=(4,0,1)^\top.
$$

### 55.1 — Supported Historical Space

The supported histories are

$$
S_\pi=\{1,2\}.
$$

History three is excluded by its
zero prior weight.

### 55.2 — Gaussian Log-Likelihood Scores

For supported histories,

$$
\ell_1=-2,\qquad\ell_2=0.
$$

The unsupported score is represented
as negative infinity.

### 55.3 — First Centring Operation

The largest supported likelihood
score is zero.

Therefore,

$$
c_1=-2,\qquad c_2=0.
$$

### 55.4 — Logarithmic Prior

$$
\log\pi_1=\log(3/4)
$$

and

$$
\log\pi_2=\log(1/4).
$$

History three retains negative infinity.

### 55.5 — Combined Logarithmic Scores

$$
z_1=-2+\log(3/4).
$$

Numerically,

$$
z_1\approx-2.287682072.
$$

For history two,

$$
z_2=\log(1/4).
$$

Numerically,

$$
z_2\approx-1.386294361.
$$

### 55.6 — Second Centring Operation

The largest combined score is z-two.

Therefore,

$$
\widetilde z_1=z_1-z_2=-2+\log3.
$$

Numerically,

$$
\widetilde z_1\approx-0.901387711.
$$

Also,

$$
\widetilde z_2=0.
$$

### 55.7 — Exponential Weights

$$
e^{\widetilde z_1}=3e^{-2}
$$

and

$$
e^{\widetilde z_2}=1.
$$

The unsupported exponential equals zero.

### 55.8 — Posterior Normalisation

The denominator is

$$
Z=1+3e^{-2}.
$$

The first posterior probability is

$$
p_1=\frac{3e^{-2}}{1+3e^{-2}}.
$$

The second posterior probability is

$$
p_2=\frac1{1+3e^{-2}}.
$$

The third posterior probability is

$$
p_3=0.
$$

Numerically,

$$
p\approx(0.288765405772,\ 0.711234594228,\ 0)^\top.
$$

### 55.9 — Posterior Odds Verification

The posterior odds favouring history
two over history one are

$$
\frac{p_2}{p_1}=\frac{e^2}{3}.
$$

Taking logarithms,

$$
\log\frac{p_2}{p_1}=2-\log3.
$$

This equals the likelihood advantage
of two minus the logarithmic prior
advantage of history one.

### Conclusion

The posterior favours history two despite
the original prior favouring history one.

Both centring operations preserve the
mathematically correct Bayesian
probabilities.

---

## 56. Worked Distant-Candidate Contrast Example

Consider three historical mean vectors:

$$
m_1=(0,0)^\top,
$$

$$
m_2=(R,0)^\top,
$$

and

$$
m_3=(R,1)^\top.
$$

Let

$$
R=10^{10}.
$$

Assume unit measurement standard deviations
and equal historical prior probabilities.

Observe

$$
x=(R,0)^\top.
$$

### 56.1 — Squared Residual Distances

$$
q_1=R^2=10^{20}.
$$

For history two,

$$
q_2=0.
$$

For history three,

$$
q_3=1.
$$

### 56.2 — Exact Centred Likelihood Scores

The minimum squared distance is zero.

Therefore,

$$
c_1=-\frac{10^{20}}2,
$$

$$
c_2=0,
$$

and

$$
c_3=-\frac12.
$$

### 56.3 — Relative Odds Between Nearby Histories

Because histories two and three have
equal prior weights,

$$
\log\frac{p_2}{p_3}=c_2-c_3=\frac12.
$$

Consequently,

$$
\frac{p_2}{p_3}=e^{1/2}.
$$

### 56.4 — Exact Conditional Probability Within the Nearby Pair

$$
P(H_2\mid X=x,H\in\{H_2,H_3\})=\frac1{1+e^{-1/2}}.
$$

Numerically,

$$
P(H_2\mid X=x,H\in\{H_2,H_3\})\approx0.622459331202.
$$

The complementary conditional probability is

$$
P(H_3\mid X=x,H\in\{H_2,H_3\})\approx0.377540668798.
$$

### 56.5 — Represented Full Posterior

The first history's exact posterior
probability is positive but far below
binary64 resolution.

The represented posterior is approximately

$$
\widehat p=(0,\ 0.622459331202,\ 0.377540668798)^\top.
$$

### Mathematical Interpretation

An extremely distant historical candidate
must not destroy the relative likelihood
difference between nearby competing
candidates.

The exact rational contrast procedure
preserves the meaningful distinction
between histories two and three before
final probability conversion.

### Verification Correspondence

This example corresponds to the existing

`test_distant_anchor_does_not_erase_close_candidate_odds`

verification case in

[tests/test_inference.py](../../tests/test_inference.py).

---

## 57. Complete Implementation Correspondence

The logarithmic Bayesian calculation is
implemented principally in:

- [Prior validation and normalisation](../../src/rbia/_validation.py)
- [Historical posterior inference](../../src/rbia/inference.py)

The mathematical procedure corresponds
to the following implementation stages.

### 57.1 — Prior Validation

Require a prior weight vector of the
correct historical dimension.

Require every weight to be finite
and nonnegative.

Require at least one strictly positive
weight.

### 57.2 — Logarithmic Prior Construction

Construct a normalised logarithmic
prior through binary mantissa-exponent
decomposition and logarithmic reduction.

Unsupported histories receive negative
infinity.

### 57.3 — Supported History Identification

Determine the positive supported
historical indices using finite
logarithmic prior values.

### 57.4 — Informative Feature Identification

Identify features with different
represented expected means across
supported histories.

Common features do not contribute
to posterior discrimination.

### 57.5 — Observation Validation

Permit NaN values as explicit missing
measurements.

Reject infinite observation values
and other invalid numerical inputs.

### 57.6 — Effective Observation Mask

Combine measurement availability with
historical informativeness.

Only available informative coordinates
contribute to the posterior residual
calculation.

### 57.7 — Single Supported History Shortcut

If exactly one history is supported,
return probability one for that
history and zero elsewhere.

No likelihood comparison is required.

### 57.8 — Ordinary Gaussian Score Calculation

For each supported history, calculate

$$
\widehat\ell_h=-\frac12\sum_{j\in O_{\mathrm{eff}}}\widehat r_{hj}^2
$$

using vectorised floating-point operations.

### 57.9 — Difficult-Row Detection

Identify rows containing supported
scores below negative 2048 or
nonfinite supported scores.

### 57.10 — Exact Rational Contrast Fallback

For selected rows:

1. Convert represented inputs into exact
   rational quantities.
2. Calculate rational squared residual distances.
3. Determine the smallest supported distance.
4. Construct relative rational likelihood contrasts.
5. Clip contrasts below negative 2300.
6. Convert the bounded contrasts back to float64.

### 57.11 — Likelihood Score Centring

Subtract each row's maximum supported
likelihood score.

For fallback rows, the exact rational
contrast construction has already
established a maximum contrast of zero.

The common centring operation remains
mathematically valid.

### 57.12 — Prior Combination

Add the stored normalised logarithmic
prior to the centred likelihood scores.

### 57.13 — Combined Score Centring

Subtract the maximum combined score
from each observation row.

### 57.14 — Exponentiation

Exponentiate the centred posterior scores.

Positive exponential overflow is
avoided by the nonpositive score
construction.

Underflow is permitted for sufficiently
small relative weights.

### 57.15 — Final Probability Normalisation

Divide each exponential weight by
the sum of the corresponding row's
exponential weights.

### 57.16 — Output Representation

Return a float64 posterior probability
array with one column per candidate
history and one row per observation.

The probabilities sum to one within
ordinary floating-point precision.

Exact mathematical probability
normalisation does not imply that
every numerical row sum is bitwise
equal to one.

---

## 58. Existing Numerical Verification Coverage

The relevant verification file is

[tests/test_inference.py](../../tests/test_inference.py).

The existing tests cover several
important logarithmic inference
properties.

### 58.1 — Analytical Bayesian Calculation

`test_hand_calculation`

Checks a two-history Gaussian posterior
against an analytical probability
formula.

### 58.2 — Independent Scalar Reference

`test_independent_reference`

Compares vectorised RBIA inference
against a separate scalar logarithmic
Bayesian implementation over multiple
generated datasets.

### 58.3 — Missing Data and Zero Prior

`test_missing_and_zero_prior`

Checks prior recovery for completely
missing observations and preservation
of exact zero-prior exclusion.

### 58.4 — Equivalent Historical Likelihoods

`test_equivalent_histories_preserve_prior_odds`

Checks that histories with identical
conditional likelihoods retain their
relative prior odds.

### 58.5 — Extreme Likelihoods and Prior Weights

`test_extreme_likelihoods_and_weights`

Checks stable posterior behaviour under
extreme observations and highly unequal
prior weights.

### 58.6 — Distant Candidate Contrast Preservation

`test_distant_anchor_does_not_erase_close_candidate_odds`

Checks that a very distant historical
candidate does not destroy the meaningful
likelihood difference between two
nearby candidates.

### 58.7 — Recovery Despite Extreme Prior Disadvantage

`test_large_prior_ratio_can_be_overcome`

Checks that sufficiently strong likelihood
evidence can favour a mathematically
positive history even when its linear
prior representation underflows.

### 58.8 — Numerical Overflow Handling

`test_numerical_overflow_is_not_silent`

Checks a case containing an extremely
large historical mean difference.

### 58.9 — Unobserved Extreme Features

`test_unobserved_extreme_features_do_not_overflow`

Checks that unavailable extreme feature
values do not contaminate the posterior
calculation.

### 58.10 — Single Supported History

`test_single_supported_history`

Checks that the only positively
supported candidate receives probability
one regardless of the observation.

### 58.11 — Strict Numerical Error Settings

`test_strict_numpy_error_settings`

Checks selected extreme prior and
likelihood calculations under strict
NumPy floating-point error handling.

### 58.12 — Ill-Conditioned Near-Tie Resolution

`test_ill_conditioned_near_tie_is_resolved`

Checks a case where enormous squared
residual distances possess a small
but important exact difference.

### Verification Scope

These tests provide concrete verification
of selected numerical behaviours.

They do not prove correct rounding
for every possible combination of
valid represented inputs.

The mathematical theorems and
implementation tests serve
complementary purposes.

---

## 59. Numerical Error Propagation

The exact reduced Bayesian score is

$$
z_h=c_h+\log\pi_h.
$$

Suppose the computed score is

$$
\widehat z_h=z_h+\delta_h.
$$

Here delta-h represents the combined
score error arising from numerical
operations.

### Theorem 59.1 — Conditional Posterior Error Bound

Suppose:

1. The supported historical space is unchanged.
2. Every computed supported score is finite.
3. The score errors satisfy a known oscillation bound.
4. Posterior normalisation itself is performed exactly
   on those computed scores.

Then

$$
D_{\mathrm{TV}}(\mathrm{softmax}(z),\mathrm{softmax}(\widehat z))\leq\tanh\left(\frac{\mathrm{osc}(\delta)}4\right).
$$

### Proof

Apply Theorem 44.1 with the
score perturbation vector

$$
v=\delta.
$$

**Q.E.D.**

### Remark 59.1 — Final Normalisation Error

Let the exact softmax of the computed
scores be

$$
q=\mathrm{softmax}(\widehat z).
$$

Let the actual represented posterior
be p-hat.

If p-hat is a valid normalised
probability vector, the total variation
triangle inequality gives

$$
D_{\mathrm{TV}}(p,\widehat p)\leq D_{\mathrm{TV}}(p,q)+D_{\mathrm{TV}}(q,\widehat p).
$$

The first term measures propagated
score construction error.

The second measures final numerical
normalisation error.

When represented probabilities do
not sum exactly to one, the half
L1 difference remains a useful
numerical discrepancy measure, but
its probability-metric interpretation
requires the appropriate normalisation.

### Remark 59.2 — Sources of Score Error

Potential score errors include:

- Prior weight conversion errors.
- Logarithm evaluation errors.
- Historical mean approximation errors.
- Residual subtraction errors.
- Standardisation errors.
- Squared residual rounding errors.
- Summation errors.
- Likelihood contrast conversion errors.
- Explicit clipping approximations.
- Combined logarithmic score rounding.

The logarithmic normalisation procedure
does not remove every preceding error.

### Mathematical Interpretation

A posterior error analysis requires
both an understanding of the softmax
transformation and a numerical bound
on the errors entering that transformation.

The existence of a stable normalisation
formula is not a universal accuracy
certificate.

---

## 60. Implementation Status of the Mathematical Results

| Mathematical operation or property | Status in RBIA v0.1.3 |
|---|---|
| Nonnegative prior weight validation | Implemented |
| Binary mantissa-exponent decomposition | Implemented |
| Logarithmic prior normalisation | Implemented |
| Log-add-exp prior reduction | Implemented |
| Negative-infinity zero-prior representation | Implemented |
| Positive logarithmic support identification | Implemented |
| Gaussian reduced log-likelihood scores | Implemented |
| Common Gaussian normalisation cancellation | Implemented |
| Common-feature omission | Implemented |
| Missing-feature omission | Implemented |
| Single supported history shortcut | Implemented |
| Likelihood score centring | Implemented |
| Logarithmic prior combination | Implemented |
| Combined posterior score centring | Implemented |
| Stable posterior exponentiation | Implemented |
| Row-wise posterior normalisation | Implemented |
| Difficult-row numerical screening | Implemented |
| Exact rational likelihood contrast fallback | Implemented |
| Negative 2300 contrast clipping | Implemented |
| Dedicated public log-posterior output | Not implemented |
| Public absolute marginal log-evidence | Not implemented |
| Softmax equivalence characterisation | Derived |
| Log-sum-exp Lipschitz bounds | Derived |
| Logarithmic score perturbation bounds | Derived |
| Sharp total variation stability | Derived |
| Exact MAP score robustness radius | Derived |
| Binary64 prior-ratio bound | Derived |
| Individual clipping weight bound | Derived |
| Aggregate clipping error bound | Derived |
| General clipping threshold condition | Derived |
| Softmax Jacobian | Derived; not a public diagnostic |
| Log-partition Hessian | Derived |
| Entropy variational characterisation | Derived |
| Bregman divergence identities | Derived |
| Repeated logarithmic evidence accumulation | Derived theoretical extension |
| Universal posterior rounding certificate | Not established |

This distinction prevents mathematical
properties from being misrepresented as
additional software functionality.

---

## 61. Mathematical Boundary Conditions

| Condition | Mathematical consequence |
|---|---|
| One positive prior weight | Posterior probability one for that history |
| Zero prior weight | Logarithmic prior equals negative infinity |
| Positive prior weight | Finite exact logarithmic prior |
| Common positive prior scaling | Exact posterior unchanged |
| Common finite logarithmic score shift | Exact posterior unchanged |
| Equal supported likelihoods | Posterior equals prior |
| Equal supported combined scores | Uniform supported posterior |
| No informative observed features | Posterior equals prior |
| Maximum-centred score | Every relative exponential is at most one |
| At least one finite score | Normalisation denominator is strictly positive |
| All scores negative infinity | Softmax undefined |
| Extremely negative relative score | Positive exact probability may round to zero |
| Strong evidence against extreme prior odds | A positive-prior history may become dominant |
| Extremely large absolute residuals | Relative likelihood calculations may require special handling |
| Lost score difference before normalisation | Softmax cannot reconstruct the lost information |
| Exact rational contrast calculation | Preserves represented-input rational differences before conversion |
| Clipped likelihood contrast | Exact likelihood modified by a bounded approximation |
| Fixed-support bounded score perturbation | Global total variation stability bound |
| Score perturbation below MAP margin | Unique historical decision preserved |
| Common score perturbation | No exact posterior change |
| History-specific covariance | Gaussian normalisation terms may not cancel |
| Absolute marginal evidence calculation | Common likelihood terms must be retained |
| Numerical near-tie | Exact ordering may differ from represented ordering |

All mathematical consequences remain
conditional on their respective
assumptions.

---

## 62. Summary of Principal Mathematical Results

### 62.1 — Logarithmic Bayesian Posterior

$$
p_h=\frac{e^{z_h}}{\sum_ge^{z_g}}.
$$

### 62.2 — Softmax Translation Invariance

$$
\mathrm{softmax}(z-c\mathbf{1})=\mathrm{softmax}(z).
$$

### 62.3 — Stable Maximum-Centred Posterior

$$
p_h=\frac{e^{z_h-z_\ast}}{\sum_ge^{z_g-z_\ast}}.
$$

### 62.4 — Centred Denominator Bounds

$$
1\leq\sum_ge^{z_g-z_\ast}\leq s.
$$

### 62.5 — Stable Log-Sum-Exp Identity

$$
F(z)=z_\ast+\log\sum_he^{z_h-z_\ast}.
$$

### 62.6 — Log-Sum-Exp Bounds

$$
z_\ast\leq F(z)\leq z_\ast+\log s.
$$

### 62.7 — Stable Logarithmic Addition

$$
\mathrm{logaddexp}(a,b)=\max\{a,b\}+\log(1+e^{-|a-b|}).
$$

### 62.8 — Normalised Logarithmic Probability

$$
\log p_h=(z_h-z_\ast)-\log\sum_ge^{z_g-z_\ast}.
$$

### 62.9 — Binary Prior Decomposition

$$
w_h=f_h2^{e_h}.
$$

### 62.10 — Logarithmic Binary Weight

$$
\log w_h=\log f_h+e_h\log2.
$$

### 62.11 — Reference-Exponent Relative Weight

$$
u_h=\log f_h+(e_h-e_\ast)\log2.
$$

### 62.12 — Normalised Logarithmic Prior

$$
\log\pi_h=u_h-\log\sum_{g\in S_\pi}e^{u_g}.
$$

### 62.13 — Gaussian Reduced Log-Likelihood Score

$$
\ell_h=-\frac12q_h.
$$

### 62.14 — Centred Likelihood Contrast

$$
c_h=\ell_h-\max_{g\in S_\pi}\ell_g.
$$

### 62.15 — Squared-Distance Contrast

$$
c_h=\frac{q_{\min}-q_h}{2}.
$$

### 62.16 — Combined Bayesian Score

$$
z_h=c_h+\log\pi_h.
$$

### 62.17 — Pairwise Posterior Log-Odds

$$
\log\frac{p_a}{p_b}=\log\frac{\pi_a}{\pi_b}+\frac{q_b-q_a}{2}.
$$

### 62.18 — Binary Logistic Posterior

$$
p_a=\frac1{1+e^{-(z_a-z_b)}}.
$$

### 62.19 — Exact Gaussian Contrast Identity

$$
q_b-q_a=\sum_{j\in O}\frac{(m_{aj}-m_{bj})(2x_j-m_{aj}-m_{bj})}{\sigma_j^2}.
$$

### 62.20 — Maximum Binary64 Prior Log-Ratio

$$
\left|\log\frac{w_a}{w_b}\right|<2098\log2.
$$

### 62.21 — Implemented Contrast Clipping

$$
\widetilde c_h=\max\{-2300,c_h^{\mathrm{rat}}\}.
$$

### 62.22 — Clipped Relative Score Bound

$$
\widetilde z_h-z_a<-2300+2098\log2.
$$

### 62.23 — Individual Clipped Exponential Bound

$$
e^{\widetilde z_h-\widetilde z_\ast}<2^{-1075}.
$$

### 62.24 — Aggregate Clipping Perturbation Bound

$$
D_{\mathrm{TV}}(p,q)\leq\frac{t\theta}{1+t\theta},
$$

where

$$
\theta=e^{-2300+2098\log2}.
$$

### 62.25 — General Sufficient Clipping Threshold

Under the stated relative prior
log-odds bound B,

$$
T>B+1075\log2.
$$

### 62.26 — Log-Sum-Exp Stability

$$
|F(z)-F(y)|\leq\|z-y\|_\infty.
$$

### 62.27 — Log-Probability Perturbation

$$
|\log q_h-\log p_h|\leq\mathrm{osc}(v).
$$

### 62.28 — Global Softmax Total Variation Bound

$$
D_{\mathrm{TV}}(p,q)\leq\tanh\left(\frac{\mathrm{osc}(v)}4\right).
$$

### 62.29 — MAP Score Robustness

For a unique original MAP history a,

$$
\mathrm{osc}(v)<z_a-\max_{b\in S_\pi,\ b\neq a}z_b
$$

guarantees preservation of the original
unique MAP history.

### 62.30 — Log-Partition Gradient

$$
\nabla F(z)=p.
$$

### 62.31 — Log-Partition Hessian

$$
\nabla^2F(z)=\mathrm{diag}(p)-pp^\top.
$$

### 62.32 — Softmax Jacobian

$$
\frac{\partial p_h}{\partial z_g}=p_h(\delta_{hg}-p_g).
$$

### 62.33 — Jacobian Spectral Bound

$$
0\leq\lambda_i(J)\leq\frac12.
$$

### 62.34 — Euclidean Softmax Stability

$$
\|\mathrm{softmax}(z+v)-\mathrm{softmax}(z)\|_2\leq\frac12\|v\|_2.
$$

### 62.35 — Log-Partition Entropy Identity

$$
F(z)=p^\top z+\mathsf H(p).
$$

### 62.36 — Entropy Variational Characterisation

$$
F(z)=\max_{q\in\Delta_S}\{q^\top z+\mathsf H(q)\}.
$$

### 62.37 — Bregman Divergence Identity

$$
D_{\mathrm{KL}}(p(z)\Vert p(y))=F(y)-F(z)-p(z)^\top(y-z).
$$

### 62.38 — Full Gaussian Log-Evidence

$$
\log f_\pi(x_O)=C_O+\ell_\ast+\log\sum_he^{\log\pi_h+c_h}.
$$

### 62.39 — Repeated Logarithmic Bayesian Score

Under the stated shared-history
conditional independence assumptions,

$$
z_h^{(n)}=\log\pi_h+\sum_{i=1}^{n}\log L_h(x_i).
$$

These results establish the mathematical
structure underlying RBIA's stable
logarithmic probability calculations.

---

## 63. Numerical and Scientific Limitations

The logarithmic inference construction
does not independently establish:

- That every valid numerical posterior is
  correctly rounded.
- That finite-precision logarithms are exact.
- That all exponential evaluations are
  correctly rounded.
- That every probability remains representable
  in binary64 arithmetic.
- That every positive mathematical prior is
  preserved in the exposed linear prior.
- That a displayed zero posterior necessarily
  represents exact historical exclusion.
- That a displayed posterior of one represents
  mathematically absolute historical certainty.
- That score centring repairs information lost
  during previous residual calculations.
- That ordinary residual calculations are
  universally accurate below the difficult-row
  threshold.
- That the exact rational fallback evaluates
  every part of Bayesian inference exactly.
- That exact represented-input arithmetic
  reconstructs unavailable physical precision.
- That clipping is mathematically identical
  to retaining the original likelihood contrasts.
- That negligible individual clipped weights
  imply a universal correct-rounding guarantee.
- That a low total variation perturbation bound
  independently certifies the actual numerical
  score errors.
- That the candidate historical model is
  scientifically complete.
- That the prior probabilities accurately represent
  real historical frequencies.
- That the Gaussian measurement model is
  empirically appropriate.
- That the inferred historical probabilities
  establish historical causation.
- That mathematical posterior stability proves
  structural identifiability.
- That numerical correctness guarantees external
  empirical validity.
- That RBIA provides every theoretical
  mathematical operation derived in this document.

The numerical procedure improves the
reliability of Bayesian inference under
the specified probability model.

It does not independently establish
the scientific validity of that model.

Mathematical correctness, numerical
accuracy and external historical validity
remain distinct requirements.

---

## 64. Conclusion

Reverse Bayesian Imprinting Analysis
calculates historical posterior probabilities
through logarithmic Bayesian scores.

The underlying Gaussian measurement
score is

$$
\ell_h=-\frac12q_h.
$$

Relative likelihood information is
represented by

$$
c_h=\ell_h-\max_{g\in S_\pi}\ell_g.
$$

The logarithmic prior is combined with
that relative measurement evidence:

$$
z_h=c_h+\log\pi_h.
$$

The final posterior is calculated using
maximum-centred softmax normalisation:

$$
p_h=\frac{e^{z_h-z_\ast}}{\sum_ge^{z_g-z_\ast}}.
$$

Softmax translation invariance establishes
that both centring operations preserve
the exact Bayesian posterior before
numerical approximations are introduced.

Binary mantissa-exponent decomposition
allows logarithmic prior weights to
remain meaningful even when their
relative linear probabilities fall
outside the representable binary64
range.

Selective exact rational arithmetic
preserves important Gaussian likelihood
contrasts in difficult numerical cases
before bounded conversion to floating-point
scores.

The likelihood clipping magnitude of
2300 is supported by the finite
binary64 prior-ratio bound

$$
\left|\log\frac{w_a}{w_b}\right|<2098\log2.
$$

Under the stated mathematical conditions,
a clipped history's individual relative
posterior exponential lies below half
the smallest positive binary64 subnormal
value.

The global stability of the softmax
transformation is characterised by

$$
D_{\mathrm{TV}}(p,q)\leq\tanh\left(\frac{\mathrm{osc}(v)}4\right).
$$

Its differential structure is governed
by the categorical covariance matrix

$$
J=\mathrm{diag}(p)-pp^\top.
$$

The associated log-partition function
also provides the entropy variational
identity

$$
F(z)=\max_{q\in\Delta_S}\{q^\top z+\mathsf H(q)\}.
$$

These mathematical results establish
connections between:

- Bayesian posterior normalisation.
- Logarithmic probability representations.
- Prior support preservation.
- Relative Gaussian measurement evidence.
- Numerical overflow and underflow.
- Exact rational contrast construction.
- Probability perturbation stability.
- Historical decision robustness.
- Convex log-partition functions.
- Categorical covariance.
- Entropy and information theory.

The principal numerical distinction
is that preserving relative likelihood
information is more important for
posterior inference than representing
every absolute likelihood magnitude.

RBIA's logarithmic implementation
is designed around this principle.

Nevertheless, finite-precision arithmetic,
selective fallback conditions and
explicit clipping approximations
require separate numerical analysis.

That analysis is developed further in

[Finite-Precision Numerical Analysis](15-numerical-analysis.md).

Established mathematical principles
from probability theory, numerical
analysis, convex analysis and
information theory are applied here
to the RBIA framework.

No claim is made that these established
principles are original discoveries
of RBIA.

---

## Mathematical References

The mathematical disciplines underlying
this document include:

- Bayesian probability theory.
- Extended-real arithmetic.
- Logarithmic probability transformations.
- Softmax normalisation.
- Log-sum-exp transformations.
- Log-partition functions.
- Gaussian likelihood theory.
- Floating-point arithmetic.
- Binary mantissa-exponent decomposition.
- Numerical cancellation.
- Overflow and underflow analysis.
- Exact rational arithmetic.
- Matrix calculus.
- Positive semidefinite matrices.
- Gershgorin circle theorem.
- Lipschitz continuity.
- Probability perturbation theory.
- Convex analysis.
- Shannon entropy.
- Relative entropy.
- Bregman divergences.
- Entropy variational principles.

Suggested mathematical references:

- Nicholas J. Higham,
  Accuracy and Stability of Numerical Algorithms.

- David Goldberg,
  What Every Computer Scientist Should Know About
  Floating-Point Arithmetic,
  ACM Computing Surveys, 1991.

- IEEE Standard for Floating-Point Arithmetic,
  IEEE 754-2019.

- Pierre Blanchard, Desmond J. Higham and
  Nicholas J. Higham,
  Accurately Computing the Log-Sum-Exp and
  Softmax Functions,
  IMA Journal of Numerical Analysis, 2021.

- Stephen Boyd and Lieven Vandenberghe,
  Convex Optimization.

- Roger A. Horn and Charles R. Johnson,
  Matrix Analysis.

- Thomas M. Cover and Joy A. Thomas,
  Elements of Information Theory.

- Lawrence D. Brown,
  Fundamentals of Statistical Exponential Families
  with Applications in Statistical Decision Theory.

- James O. Berger,
  Statistical Decision Theory and Bayesian Analysis.

- George Casella and Roger L. Berger,
  Statistical Inference.

Relevant numerical documentation:

- [NumPy frexp](https://numpy.org/doc/stable/reference/generated/numpy.frexp.html)
- [NumPy logaddexp](https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html)
- [NumPy finfo](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html)
- [NumPy errstate](https://numpy.org/doc/stable/reference/generated/numpy.errstate.html)
- [Python rational arithmetic](https://docs.python.org/3/library/fractions.html)

These established mathematical and numerical
subjects provide the theoretical foundations
for stable posterior normalisation within RBIA.

---

## Relevant Source and Documentation Files

- [Prior validation and logarithmic normalisation](../../src/rbia/_validation.py)
- [Historical posterior inference](../../src/rbia/inference.py)
- [Inference verification tests](../../tests/test_inference.py)
- [Public API](../api.md)
- [Verification report](../verification.md)
- [External empirical audit](../empirical.md)

---

## Navigation

- [Return to Mathematical Foundations — Section 14](../theory.md#14-logarithmic-transformations-and-numerical-normalisation)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 13 — Generative Simulation and Posterior Consistency](13-simulation.md)
- [Next: 15 — Finite-Precision Numerical Analysis](15-numerical-analysis.md)
