
# 15 — Finite-Precision Numerical Analysis

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 15](../theory.md#15-finite-precision-numerical-analysis)
- [Mathematical proof index](README.md)
- [Previous: Logarithmic transformations and numerical normalisation](14-log-space.md)
- [Next: Mathematical invariance and computational complexity](16-complexity.md)

---

## 1. Purpose and Mathematical Scope

Reverse Bayesian Imprinting Analysis defines
historical inference using mathematical operations
over real numbers.

A computer implementation, however, evaluates
those operations using finite numerical
representations.

The difference between exact mathematical
arithmetic and finite-precision computation
introduces several potential sources of error:

- Input representation error.
- Arithmetic rounding.
- Intermediate overflow.
- Intermediate underflow.
- Subnormal precision loss.
- Catastrophic cancellation.
- Loss of relative likelihood contrasts.
- Numerical probability saturation.
- Approximation of transcendental functions.
- Accumulation of rounding errors.
- Loss of historical distinctions through rounding.

RBIA v0.1.3 incorporates several numerical
safeguards intended to mitigate these problems.

This document establishes the mathematical
foundations of those safeguards.

The analysis covers:

- IEEE 754 binary64 representation.
- Exact representation of binary floating-point values.
- Unit roundoff and machine epsilon.
- Absolute and relative rounding-error bounds.
- Numerical conditioning.
- Forward and backward numerical error.
- Error accumulation in finite sums.
- Exponential attenuation sensitivity.
- Exact decimal conversion.
- Adaptive Decimal precision.
- Severe cancellation detection.
- Exponential attenuation truncation.
- Bounds on discarded historical contributions.
- Exact rational Gaussian likelihood contrasts.
- Difficult-row detection.
- Prior-ratio representability.
- Likelihood contrast clipping.
- Posterior error propagation.
- Numerical historical decision stability.
- Exact rational simulation arithmetic.
- Numerical reproducibility.
- Correct-rounding limitations.
- Implementation verification.

The numerical safeguards discussed here are
implemented in RBIA v0.1.3.

The mathematical error bounds and stability
theorems are derived analytical results.

They must not be interpreted as a universal
certification of every numerical output.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| E | Number of potential historical events |
| N | Number of independent observed entities |
| F | Largest finite positive binary64 value |
| η | Smallest positive binary64 subnormal value |
| τ | Smallest positive binary64 normal value |
| u | Binary64 unit roundoff |
| εmach | Machine epsilon at one |
| fl | Floating-point evaluation operator |
| RN | Round-to-nearest operation |
| δ | Relative numerical error |
| γₙ | Accumulated floating-point error factor |
| P | Decimal working precision |
| uₚ | Decimal unit roundoff |
| bⱼ | Baseline expected feature value |
| aₑⱼ | Signed event signature |
| sₕₑ | Nonnegative event strength |
| λₑ | Nonnegative event decay rate |
| tₕₑ | Nonnegative event age |
| dₕₑ | Exponential attenuation exponent |
| Aₕₑ | Residual event amplitude |
| mₕⱼ | Exact expected historical feature value |
| m̂ₕⱼ | Numerically represented historical mean |
| v | Exact finite arithmetic sum |
| v̂ | Computed finite arithmetic sum |
| Amax | Largest absolute contributing term |
| κ | Condition number |
| qₕ | Squared standardised residual distance |
| ℓₕ | Reduced Gaussian log-likelihood score |
| cₕ | Centred Gaussian likelihood contrast |
| zₕ | Combined logarithmic posterior score |
| pₕ | Exact posterior probability |
| p̂ₕ | Numerically represented posterior probability |
| TV | Total variation distance |

A hat denotes a numerical approximation where
the distinction is relevant.

All logarithms are natural logarithms unless
another base is explicitly indicated.

---

## 3. Fundamental Numerical Assumptions

### Assumption 3.1 — Represented Inputs

The implementation operates on validated
finite real-valued numerical inputs represented
using binary64 arithmetic.

Unavailable observation values may be represented
explicitly using NaN.

NaN is not treated as a numerical measurement.

### Assumption 3.2 — Positive Measurement Noise

Every measurement standard deviation satisfies

$$
0<\sigma_j<\infty.
$$

### Assumption 3.3 — Valid Historical Parameters

Event strengths, ages and decay rates are
finite and nonnegative:

$$
s_{he}\geq0,\qquad t_{he}\geq0,\qquad\lambda_e\geq0.
$$

Event signatures and baseline values may
be signed.

### Assumption 3.4 — Floating-Point Environment

The standard rounding-error analysis assumes
round-to-nearest arithmetic, with ties resolved
to even.

Gradual underflow is assumed where subnormal
representation is considered.

The conventional relative-error model is applied
only when its representability assumptions hold.

### Assumption 3.5 — Mathematical Reference

Unless otherwise stated, the exact numerical
reference is the real-arithmetic expression
evaluated on the validated represented inputs.

This distinction matters because the supplied
binary64 values may already approximate
external physical or mathematical quantities.

Exact calculation on represented inputs does
not reconstruct unavailable original precision.

### Assumption 3.6 — Conditional Error Bounds

An analytical bound on arithmetic error
requires its stated assumptions concerning
rounding, intermediate representability,
operation count and conditioning.

The existence of a numerical safeguard does
not establish that every such assumption
holds for every input.

---

## 4. Binary64 Floating-Point Representation

The binary64 floating-point format contains:

- One sign bit.
- Eleven exponent bits.
- Fifty-two explicitly stored fraction bits.

Normal finite values possess an implicit
leading significand bit.

Their effective significand precision is
therefore 53 binary digits.

### Definition 4.1 — Normal Binary64 Value

A nonzero normal binary64 value has the form

$$
x=(-1)^s2^e(1+f2^{-52}),
$$

where

$$
s\in\{0,1\},
$$

$$
-1022\leq e\leq1023,
$$

and

$$
0\leq f\leq2^{52}-1.
$$

### Definition 4.2 — Subnormal Binary64 Value

A nonzero subnormal binary64 value has the form

$$
x=(-1)^sf2^{-1074},
$$

where

$$
1\leq f\leq2^{52}-1.
$$

Subnormal values do not possess the implicit
leading significand bit used by normal values.

They permit gradual representation of values
approaching zero.

---

## 5. Largest Finite Binary64 Value

### Theorem 5.1 — Maximum Finite Positive Value

The largest finite positive binary64 value is

$$
F=(2-2^{-52})2^{1023}.
$$

**Equation (1).**

### Proof

The largest permitted normal exponent is

$$
e=1023.
$$

The largest stored fraction is

$$
f=2^{52}-1.
$$

Substituting into the normal representation,

$$
F=2^{1023}[1+(2^{52}-1)2^{-52}].
$$

Simplifying the significand,

$$
1+(2^{52}-1)2^{-52}=2-2^{-52}.
$$

Therefore,

$$
F=(2-2^{-52})2^{1023}.
$$

**Q.E.D.**

### Corollary 5.1 — Simpler Upper Bound

$$
F<2^{1024}.
$$

### Numerical Value

$$
F\approx1.7976931348623157\times10^{308}.
$$

This is the maximum finite positive value
reported by the ordinary binary64
floating-point format.

---

## 6. Smallest Positive Binary64 Values

### Definition 6.1 — Smallest Positive Normal Value

$$
\tau=2^{-1022}.
$$

Numerically,

$$
\tau\approx2.2250738585072014\times10^{-308}.
$$

### Definition 6.2 — Smallest Positive Subnormal Value

$$
\eta=2^{-1074}.
$$

**Equation (2).**

Numerically,

$$
\eta\approx4.9406564584124654\times10^{-324}.
$$

### Proposition 6.1 — Normal-to-Subnormal Scale Ratio

$$
\frac{\tau}{\eta}=2^{52}.
$$

### Proof

Substitute the definitions:

$$
\frac{\tau}{\eta}=\frac{2^{-1022}}{2^{-1074}}.
$$

Using exponent subtraction,

$$
\frac{\tau}{\eta}=2^{52}.
$$

**Q.E.D.**

### Mathematical Interpretation

The binary64 format contains positive
representable values substantially smaller
than the smallest normal value.

However, the spacing between adjacent
subnormal numbers remains constant:

$$
\Delta_{\mathrm{subnormal}}=\eta.
$$

Consequently, their relative precision
decreases as their magnitude approaches zero.

---

## 7. Exact Rational Representation of Binary64 Values

### Theorem 7.1 — Finite Binary64 Values Are Dyadic Rationals

Every finite binary64 value can be expressed as

$$
x=k2^e,
$$

where k and e are integers.

### Proof

For a normal value,

$$
x=(-1)^s2^e(1+f2^{-52}).
$$

Rewrite the significand:

$$
1+f2^{-52}=(2^{52}+f)2^{-52}.
$$

Consequently,

$$
x=(-1)^s(2^{52}+f)2^{e-52}.
$$

The coefficient is an integer.

Subnormal values already possess the form

$$
x=(-1)^sf2^{-1074}.
$$

Zero can be represented by choosing k
equal to zero.

Therefore, every finite binary64 value
has an integer-times-power-of-two
representation.

**Q.E.D.**

### Corollary 7.1 — Rational Representation

For every finite binary64 value x,
there exist integers a and b, with b
strictly positive, such that

$$
x=\frac ab.
$$

The denominator may be chosen as a
power of two.

### Mathematical Significance

Finite binary64 inputs can be converted
into exact rational objects without
introducing additional approximation.

This property is fundamental to RBIA's
difficult-case inference and simulation
fallback procedures.

---

## 8. Exact Decimal Representation of Binary64 Inputs

### Theorem 8.1 — Finite Decimal Expansion

Every finite binary64 value possesses
an exact terminating decimal expansion.

### Proof

By Theorem 7.1, every finite binary64
value is a dyadic rational.

For a negative binary exponent, write

$$
x=\frac{k}{2^n},
$$

where n is a nonnegative integer.

Multiply numerator and denominator
by five raised to the power n:

$$
x=\frac{k5^n}{2^n5^n}.
$$

Since

$$
2^n5^n=10^n,
$$

we obtain

$$
x=k5^n10^{-n}.
$$

This expression possesses a terminating
decimal expansion.

Nonnegative binary exponents produce
integer values and therefore also
possess terminating decimal expansions.

**Q.E.D.**

### Implementation Correspondence

RBIA converts validated binary64 inputs
using

`Decimal.from_float(float(v))`.

This preserves the exact represented
binary64 value as a Decimal object.

For example, the ordinary binary64
representation of the decimal quantity
0.1 is exactly

```text
0.1000000000000000055511151231257827021181583404541015625
```

Converting that represented value into
an exact Decimal object preserves
this full value.

It does not replace it with the
mathematical rational number one-tenth.

### Remark 8.1 — Conversion Versus Subsequent Arithmetic

Exact Decimal construction does not
imply that every later Decimal
operation is exact.

Subsequent arithmetic is governed by
the active Decimal working precision
and rounding context.

The exponential of a nonzero rational
argument generally requires approximation.

---

## 9. Machine Epsilon and Unit Roundoff

### Definition 9.1 — Machine Epsilon

The distance between one and the next
larger binary64 value is

$$
\varepsilon_{\mathrm{mach}}=2^{-52}.
$$

Numerically,

$$
\varepsilon_{\mathrm{mach}}\approx2.220446049250313\times10^{-16}.
$$

### Definition 9.2 — Unit Roundoff

Under ordinary round-to-nearest arithmetic,
the conventional binary64 unit roundoff is

$$
u=2^{-53}.
$$

**Equation (3).**

Numerically,

$$
u\approx1.1102230246251565\times10^{-16}.
$$

### Relationship

$$
u=\frac{\varepsilon_{\mathrm{mach}}}{2}.
$$

### Remark 9.1 — Terminological Distinction

Machine epsilon and unit roundoff
are related but distinct quantities.

Some references use machine epsilon
to refer directly to unit roundoff.

This document explicitly distinguishes
the spacing above one from its
half-spacing rounding scale.

---

## 10. Absolute Rounding Error

Let RN denote rounding an exact real
number to the nearest binary64 value,
with ties resolved to even.

### Definition 10.1 — Absolute Rounding Error

For an exact value x, define

$$
e_{\mathrm{abs}}=|\mathrm{RN}(x)-x|.
$$

### Proposition 10.1 — Half-Spacing Rounding Bound

Suppose x lies between two adjacent
finite representable values a and b.

Then

$$
|\mathrm{RN}(x)-x|\leq\frac{b-a}{2}.
$$

### Proof

The interval between a and b has
length

$$
b-a.
$$

Every point in that interval lies
within half the interval length of
at least one endpoint.

Nearest rounding selects such an
endpoint.

Consequently, the absolute rounding
error cannot exceed

$$
\frac{b-a}{2}.
$$

**Q.E.D.**

### Corollary 10.1 — Subnormal Absolute Error Bound

Within the subnormal interval,
including its boundary with zero,

$$
|\mathrm{RN}(x)-x|\leq\frac{\eta}{2}.
$$

This follows because adjacent
subnormal values have spacing eta.

### Remark 10.1 — Overflow Boundary

The proposition assumes that the exact
value lies between suitable finite
representable endpoints.

Overflow requires separate treatment.

---

## 11. Relative Floating-Point Error Model

### Definition 11.1 — Relative Error

For a nonzero exact quantity x,

$$
e_{\mathrm{rel}}=\frac{|\mathrm{fl}(x)-x|}{|x|}.
$$

### Theorem 11.1 — Conventional Normal-Arithmetic Model

For a correctly rounded elementary
arithmetic operation whose exact result
remains in the applicable normal
representable range,

$$
\mathrm{fl}(x\circ y)=(x\circ y)(1+\delta),
$$

where

$$
|\delta|\leq u.
$$

**Equation (4).**

The operator may represent addition,
subtraction, multiplication or division,
subject to mathematical validity and
the stated numerical assumptions.

### Proof

Let the nonzero exact result be r.

Within a normal binary exponent interval,

$$
2^e\leq|r|<2^{e+1}.
$$

The spacing between consecutive
binary64 numbers in that interval is

$$
2^{e-52}.
$$

Nearest rounding gives absolute error
bounded by half this spacing:

$$
|\mathrm{RN}(r)-r|\leq2^{e-53}.
$$

Because

$$
|r|\geq2^e,
$$

the relative error satisfies

$$
\frac{|\mathrm{RN}(r)-r|}{|r|}\leq\frac{2^{e-53}}{2^e}=2^{-53}.
$$

Define

$$
\delta=\frac{\mathrm{RN}(r)-r}{r}.
$$

Then

$$
\mathrm{RN}(r)=r(1+\delta)
$$

with

$$
|\delta|\leq u.
$$

**Q.E.D.**

### Remark 11.1 — Zero Results

If an exact operation produces zero
and no invalid operation occurs,
zero is exactly representable.

### Remark 11.2 — Underflow

The conventional relative bound
does not apply uniformly to results
near zero in the subnormal range.

Absolute rounding-error bounds must
then be considered.

### Remark 11.3 — Transcendental Functions

The arithmetic model above does not
automatically prove the same error
bound for every implementation of
the logarithm or exponential.

Those operations require appropriate
library-specific accuracy assumptions
or independent numerical verification.

---

## 12. Rounding to Zero and Probability Underflow

### Theorem 12.1 — Ideal Zero-Rounding Condition

Under round-to-nearest binary64
arithmetic, a positive exact value x
satisfying

$$
0<x<\frac{\eta}{2}
$$

rounds to zero.

### Proof

The two smallest nonnegative
representable values are zero and eta.

Their midpoint is

$$
\frac{\eta}{2}.
$$

Every positive value below that
midpoint is closer to zero than
to eta.

Nearest rounding therefore selects
zero.

**Q.E.D.**

### Corollary 12.1 — Binary64 Exponential Underflow Scale

If

$$
z<-1075\log2,
$$

then

$$
e^z<\frac{\eta}{2}.
$$

### Proof

Exponentiation preserves ordering:

$$
e^z<e^{-1075\log2}=2^{-1075}.
$$

Since

$$
2^{-1075}=\frac{\eta}{2},
$$

the result follows.

**Q.E.D.**

### Numerical Value

$$
-1075\log2\approx-745.133219101941.
$$

### Mathematical Interpretation

An exact positive probability may be
too small to represent in binary64.

Its numerical representation can
therefore equal zero even though
its mathematical probability is
strictly positive.

This distinction is essential when
interpreting historical posterior
probabilities.

---

## 13. Probability Saturation Near One

Let

$$
p=1-\epsilon,
$$

where epsilon is positive and small.

The next binary64 value below one is

$$
1-2^{-53}.
$$

### Theorem 13.1 — Rounding of Near-Unit Probabilities

Under ideal nearest rounding, if

$$
0<\epsilon<2^{-54},
$$

then

$$
\mathrm{RN}(1-\epsilon)=1.
$$

### Proof

The midpoint between one and its
immediate predecessor is

$$
1-2^{-54}.
$$

If epsilon is smaller than two
raised to the negative fifty-fourth
power, the exact probability lies
above this midpoint.

It is therefore closer to one
than to the preceding represented
value.

Nearest rounding selects one.

**Q.E.D.**

### Remark 13.1 — Algorithmic Saturation

A numerical posterior normalisation
procedure may also produce one
through intermediate rounding of
the normalisation denominator.

The theorem concerns ideal direct
rounding of the exact probability.

It does not establish the precise
saturation boundary of every numerical
algorithm.

### Scientific Interpretation

A displayed posterior probability
of one need not establish that the
exact mathematical posterior equals
one.

It does not establish unconditional
historical certainty.

---

## 14. Numerical Conditioning

Numerical conditioning describes the
sensitivity of a mathematical problem
to perturbations in its inputs.

It must be distinguished from the
numerical stability of a particular
algorithm used to solve that problem.

### Definition 14.1 — Scalar Relative Condition Number

For a differentiable scalar function f,
with nonzero input and output, define

$$
\kappa_f(x)=\left|\frac{xf'(x)}{f(x)}\right|.
$$

### Theorem 14.1 — First-Order Relative Sensitivity

For a sufficiently small relative
input perturbation delta,

$$
\frac{f(x(1+\delta))-f(x)}{f(x)}=\frac{xf'(x)}{f(x)}\delta+o(|\delta|).
$$

### Proof

Differentiability gives

$$
f(x+x\delta)=f(x)+f'(x)x\delta+o(|x\delta|).
$$

Subtract f(x) and divide by the
nonzero quantity f(x).

The stated first-order expansion
follows.

**Q.E.D.**

### Corollary 14.1 — Condition Number Interpretation

To first order, the relative output
error is controlled by the relative
input error multiplied by the
condition number.

A large condition number indicates
that even small input perturbations
can produce substantial relative
output changes.

### Remark 14.1 — Conditioning Is Not Algorithmic Failure

An intrinsically ill-conditioned
mathematical problem can remain
sensitive even when evaluated using
a numerically stable algorithm.

Increasing arithmetic precision
can mitigate computational error.

It cannot eliminate genuine
scientific uncertainty in the
underlying inputs.

---

## 15. Forward Error and Backward Error

Consider a mathematical problem

$$
y=f(x).
$$

Let the numerical algorithm produce

$$
\widehat y.
$$

### Definition 15.1 — Forward Error

The absolute forward error is

$$
E_{\mathrm{forward}}=|\widehat y-f(x)|.
$$

Where the exact output is nonzero,
the relative forward error is

$$
E_{\mathrm{forward,rel}}=\frac{|\widehat y-f(x)|}{|f(x)|}.
$$

### Definition 15.2 — Backward Error

A backward error describes a perturbation
to the input for which the computed
result is exact.

Specifically, seek a perturbation
Delta-x satisfying

$$
\widehat y=f(x+\Delta x).
$$

The magnitude of Delta-x measures
the required input modification.

### Mathematical Interpretation

Forward error measures the discrepancy
between computed and exact outputs.

Backward error measures how much
the original inputs would need
to change to explain the computed
output exactly.

An algorithm can possess a small
backward error while producing a
large relative forward error on an
ill-conditioned problem.

### RBIA Interpretation

Numerical accuracy of the forward
imprint operator and scientific
accuracy of its historical inputs
are separate issues.

A highly accurate evaluation of
incorrectly specified historical
parameters remains scientifically
incorrect.

---

## 16. Accumulation of Multiplicative Rounding Errors

Suppose n numerical operations introduce
relative errors satisfying

$$
|\delta_i|\leq u.
$$

Assume

$$
nu<1.
$$

### Definition 16.1 — Standard Accumulated Error Factor

$$
\gamma_n=\frac{nu}{1-nu}.
$$

### Lemma 16.1 — Product Error Bound

$$
\prod_{i=1}^{n}(1+\delta_i)=1+\theta_n,
$$

where

$$
|\theta_n|\leq\gamma_n.
$$

**Equation (5).**

### Proof

Because each error lies between
negative u and positive u,

$$
(1-u)^n\leq\prod_{i=1}^{n}(1+\delta_i)\leq(1+u)^n.
$$

Bernoulli's inequality gives

$$
(1-u)^n\geq1-nu.
$$

For the upper bound, use the
binomial expansion:

$$
(1+u)^n=\sum_{k=0}^{n}\binom nk u^k.
$$

Since

$$
\binom nk\leq n^k,
$$

we obtain

$$
(1+u)^n\leq\sum_{k=0}^{n}(nu)^k.
$$

The finite geometric sum is bounded
by the convergent infinite sum:

$$
\sum_{k=0}^{n}(nu)^k\leq\frac1{1-nu}.
$$

Consequently,

$$
1-nu\leq\prod_{i=1}^{n}(1+\delta_i)\leq\frac1{1-nu}.
$$

Subtracting one gives

$$
-nu\leq\theta_n\leq\frac{nu}{1-nu}.
$$

Since gamma-n is at least nu,

$$
|\theta_n|\leq\gamma_n.
$$

**Q.E.D.**

### Corollary 16.1 — Small Error Approximation

When nu is much smaller than one,

$$
\gamma_n=nu+O(n^2u^2).
$$

### Remark 16.1 — Scope

These bounds require the ordinary
relative-error model to apply to
the relevant operations.

They do not automatically cover
overflow, invalid operations,
arbitrary transcendental approximations
or problematic underflow.

---

## 17. Error Bounds for Finite Summation

Let

$$
v=\sum_{i=1}^{n}a_i.
$$

Suppose the terms are represented
exactly at the beginning of the
summation procedure.

Assume sequential floating-point
addition, with no problematic
intermediate overflow or underflow.

### Theorem 17.1 — Sequential Summation Error Bound

For n at least two, assuming

$$
(n-1)u<1,
$$

the computed sum satisfies

$$
|\widehat v-v|\leq\gamma_{n-1}\sum_{i=1}^{n}|a_i|.
$$

**Equation (6).**

### Proof

Each sequential addition introduces
one relative rounding factor under
the conventional numerical model.

Expanding the recursively computed
sum expresses every original term
as its exact value multiplied by a
product of at most n minus one
rounding factors.

Consequently, the computed sum can
be represented as

$$
\widehat v=\sum_{i=1}^{n}a_i(1+\theta_i),
$$

where

$$
|\theta_i|\leq\gamma_{n-1}.
$$

Subtract the exact sum:

$$
\widehat v-v=\sum_{i=1}^{n}a_i\theta_i.
$$

Apply the triangle inequality:

$$
|\widehat v-v|\leq\sum_{i=1}^{n}|a_i||\theta_i|.
$$

Using the common error bound,

$$
|\widehat v-v|\leq\gamma_{n-1}\sum_{i=1}^{n}|a_i|.
$$

**Q.E.D.**

### Corollary 17.1 — Largest-Term Bound

Define

$$
A_{\max}=\max_i|a_i|.
$$

Since

$$
\sum_i|a_i|\leq nA_{\max},
$$

we obtain

$$
|\widehat v-v|\leq n\gamma_{n-1}A_{\max}.
$$

### Remark 17.1 — Summation Algorithms

Pairwise summation, compensated
summation and exact accumulators
possess different error structures.

The bound established here applies
to the stated sequential summation
model.

It must not automatically be
identified with the precise operation
order of every NumPy reduction.

---

## 18. Conditioning of Signed Superposition

Consider a nonzero exact sum

$$
v=\sum_{i=1}^{n}a_i.
$$

### Definition 18.1 — Summation Condition Number

$$
\kappa_{\mathrm{sum}}=\frac{\sum_i|a_i|}{|v|}.
$$

**Equation (7).**

### Theorem 18.1 — Minimum Summation Condition Number

$$
\kappa_{\mathrm{sum}}\geq1.
$$

### Proof

By the triangle inequality,

$$
\left|\sum_ia_i\right|\leq\sum_i|a_i|.
$$

Since the exact sum is nonzero,
divide both sides by its absolute
value:

$$
1\leq\frac{\sum_i|a_i|}{|v|}.
$$

**Q.E.D.**

### Theorem 18.2 — Sensitivity to Componentwise Term Errors

Suppose the terms are perturbed according
to

$$
\widehat a_i=a_i(1+\delta_i),
$$

with

$$
|\delta_i|\leq\epsilon.
$$

Then their exact perturbed sum satisfies

$$
\frac{|\sum_i\widehat a_i-v|}{|v|}\leq\epsilon\kappa_{\mathrm{sum}}.
$$

### Proof

Subtract the original sum:

$$
\sum_i\widehat a_i-v=\sum_ia_i\delta_i.
$$

By the triangle inequality,

$$
|\sum_i\widehat a_i-v|\leq\epsilon\sum_i|a_i|.
$$

Divide by the nonzero absolute sum:

$$
\frac{|\sum_i\widehat a_i-v|}{|v|}\leq\epsilon\frac{\sum_i|a_i|}{|v|}.
$$

The final ratio is the summation
condition number.

**Q.E.D.**

### Corollary 18.1 — Relative Summation Rounding Error

Combining Theorem 17.1 with the
condition number definition,

$$
\frac{|\widehat v-v|}{|v|}\leq\gamma_{n-1}\kappa_{\mathrm{sum}}.
$$

### Mathematical Interpretation

When positive and negative historical
imprints nearly cancel, the final
expected feature value may be much
smaller than its contributing terms.

The summation condition number can
then become extremely large.

Consequently, high relative accuracy
in each individual contribution
does not necessarily guarantee high
relative accuracy in the resulting
historical mean.

---

## 19. Catastrophic Cancellation

Consider two positive quantities
whose difference is small:

$$
v=a-b.
$$

Suppose their numerical representations
are

$$
\widehat a=a(1+\delta_a)
$$

and

$$
\widehat b=b(1+\delta_b).
$$

### Theorem 19.1 — Error Amplification Under Subtraction

If the final subtraction is evaluated
exactly on the perturbed operands,
then

$$
\widehat v-v=a\delta_a-b\delta_b.
$$

If both relative operand errors
are bounded by epsilon, then

$$
|\widehat v-v|\leq\epsilon(|a|+|b|).
$$

For a nonzero exact difference,

$$
\frac{|\widehat v-v|}{|v|}\leq\epsilon\frac{|a|+|b|}{|a-b|}.
$$

### Proof

The computed difference is

$$
\widehat v=\widehat a-\widehat b.
$$

Substitute the perturbed operands:

$$
\widehat v=a(1+\delta_a)-b(1+\delta_b).
$$

Expanding gives

$$
\widehat v=(a-b)+(a\delta_a-b\delta_b).
$$

Subtracting the original difference
establishes the first identity.

The absolute and relative error
bounds follow from the triangle
inequality.

**Q.E.D.**

### Remark 19.1 — Origin of the Error

Cancellation does not necessarily mean
that the final subtraction itself
is inaccurately rounded.

It can expose or amplify approximation
errors already present in its operands.

### Example

Suppose the exact operands are

$$
a=10^{20}+1,\qquad b=10^{20}.
$$

Their exact difference is

$$
a-b=1.
$$

If both operands are first rounded to
the same binary64 representation,
their subsequent difference becomes zero.

No later arithmetic can reconstruct
the lost distinction without retaining
additional information about the
original operands.

### RBIA Significance

This issue arises in two important
parts of the historical inference
framework:

1. Signed superposition of historical
   event contributions.

2. Differences between large Gaussian
   squared residual distances.

These operations require more than
stable final normalisation.

They require preservation of the
meaningful differences before the
final result is formed.

---

## 20. Sterbenz's Lemma and the Limits of Exact Subtraction

### Lemma 20.1 — Sterbenz's Lemma

For finite floating-point numbers x
and y of the same sign, with suitable
gradual-underflow support, subtraction
is exact when their positive magnitudes
satisfy

$$
\frac y2\leq x\leq2y.
$$

Here x and y are written as
nonnegative magnitudes.

### Interpretation

If two represented floating-point
numbers are sufficiently close,
their difference can be exactly
representable.

This is an established result of
floating-point arithmetic.

It explains why cancellation should
not automatically be described as
an error introduced by subtraction
itself.

The primary problem may be that the
operands were rounded before the
subtraction occurred.

### Example

Suppose two exact quantities possess
a small difference but both round to
the same represented number.

Subtracting those represented numbers
may be perfectly exact:

$$
\widehat a-\widehat b=0.
$$

Nevertheless,

$$
a-b\neq0.
$$

Exact subtraction of approximate
operands does not recover their
original exact difference.

### Relationship to RBIA

The rational likelihood fallback
constructs squared distances directly
from exact rational representations
of the original validated inputs.

It does not merely subtract
previously rounded squared-distance
values at higher precision.

This distinction is mathematically
essential.

---

## 21. Exact Forward Imprint Operator

The mathematical historical forward
operator is

$$
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

**Equation (8).**

Define the nonnegative attenuation
exponent by

$$
d_{he}=\lambda_et_{he}.
$$

Define the residual event amplitude by

$$
A_{he}=s_{he}e^{-d_{he}}.
$$

Then

$$
m_{hj}=b_j+\sum_{e=1}^{E}A_{he}a_{ej}.
$$

### Numerical Structure

Evaluating this expression requires:

- Multiplication of decay rates and ages.
- Exponential attenuation.
- Multiplication by event strength.
- Multiplication by signed event signatures.
- Summation with the baseline.
- Conversion into the final numerical representation.

Each stage can introduce error.

The mathematical analysis must therefore
consider the entire sequence rather
than only the final summation.

---

## 22. Magnitude Bounds for Historical Contributions

Every finite validated binary64 input
has absolute magnitude at most F.

Consequently,

$$
0\leq s_{he}\leq F,
$$

$$
|a_{ej}|\leq F,
$$

and

$$
0\leq e^{-d_{he}}\leq1.
$$

For finite nonnegative attenuation
exponents, the exponential is strictly
positive in exact arithmetic.

### Theorem 22.1 — Individual Historical Contribution Bound

$$
|s_{he}a_{ej}e^{-d_{he}}|\leq F^2.
$$

### Proof

Using nonnegative strength and
attenuation,

$$
|s_{he}a_{ej}e^{-d_{he}}|=s_{he}|a_{ej}|e^{-d_{he}}.
$$

Every factor is bounded as stated.

Therefore,

$$
s_{he}|a_{ej}|e^{-d_{he}}\leq F\cdot F\cdot1=F^2.
$$

**Q.E.D.**

### Corollary 22.1 — Forward Mean Magnitude Bound

$$
|m_{hj}|\leq F+EF^2.
$$

### Proof

Apply the triangle inequality to
the forward operator.

The baseline contributes at most F.

Each of the E event contributions
contributes at most F squared.

Summing gives the result.

**Q.E.D.**

### Remark 22.1 — Bound Versus Representability

These are exact mathematical
magnitude bounds.

The bound F squared is much larger
than the largest finite binary64
value.

Consequently, individual contributions
or intermediate sums may exceed
binary64 range even when the final
signed mean is representable.

---

## 23. Exponential Attenuation Sensitivity

Consider a scalar event contribution

$$
g=s a e^{-d},
$$

where

$$
d=\lambda t.
$$

Assume the event strength and
signature are nonzero.

### Theorem 23.1 — Attenuation Exponent Derivative

$$
\frac{\partial g}{\partial d}=-g.
$$

### Proof

Differentiate with respect to d:

$$
\frac{\partial}{\partial d}(sae^{-d})=-sae^{-d}.
$$

The right-hand side equals negative g.

**Q.E.D.**

### Theorem 23.2 — Exact Exponent Perturbation Identity

If the exponent is perturbed by Delta-d,

$$
\frac{g(d+\Delta d)}{g(d)}=e^{-\Delta d}.
$$

### Proof

The perturbed contribution is

$$
g(d+\Delta d)=sae^{-(d+\Delta d)}.
$$

Factor the exponential:

$$
g(d+\Delta d)=sae^{-d}e^{-\Delta d}.
$$

Recognising the original contribution,

$$
g(d+\Delta d)=g(d)e^{-\Delta d}.
$$

Divide by the nonzero original
contribution.

**Q.E.D.**

### Corollary 23.1 — Relative Exponent Error Bound

$$
\left|\frac{g(d+\Delta d)-g(d)}{g(d)}\right|\leq e^{|\Delta d|}-1.
$$

### Proof

The exact relative difference is

$$
|e^{-\Delta d}-1|.
$$

For every real Delta-d,

$$
|e^{-\Delta d}-1|\leq e^{|\Delta d|}-1.
$$

This establishes the result.

**Q.E.D.**

### Corollary 23.2 — Small Perturbation Approximation

For sufficiently small absolute
exponent perturbations,

$$
e^{-\Delta d}-1=-\Delta d+O((\Delta d)^2).
$$

Thus the first-order relative
contribution error is controlled
by the absolute attenuation
exponent error.

---

## 24. Sensitivity to Historical Age and Decay Rate

The attenuation exponent is

$$
d=\lambda t.
$$

Suppose both parameters are perturbed:

$$
\widehat\lambda=\lambda+\Delta\lambda,
$$

$$
\widehat t=t+\Delta t.
$$

### Theorem 24.1 — Exact Product Perturbation

$$
\widehat d-d=t\Delta\lambda+\lambda\Delta t+\Delta\lambda\Delta t.
$$

### Proof

Expand the perturbed product:

$$
\widehat d=(\lambda+\Delta\lambda)(t+\Delta t).
$$

Multiplication gives

$$
\widehat d=\lambda t+t\Delta\lambda+\lambda\Delta t+\Delta\lambda\Delta t.
$$

Subtract d equal to lambda times t.

**Q.E.D.**

### Corollary 24.1 — Absolute Exponent Error Bound

$$
|\widehat d-d|\leq t|\Delta\lambda|+\lambda|\Delta t|+|\Delta\lambda\Delta t|.
$$

### Corollary 24.2 — Relative Parameter Perturbation

For positive age and decay rate,
suppose

$$
\widehat\lambda=\lambda(1+\delta_\lambda)
$$

and

$$
\widehat t=t(1+\delta_t).
$$

Then

$$
\widehat d=d(1+\delta_\lambda)(1+\delta_t).
$$

Consequently,

$$
\widehat d-d=d(\delta_\lambda+\delta_t+\delta_\lambda\delta_t).
$$

If both relative parameter errors
are bounded by epsilon,

$$
|\widehat d-d|\leq d(2\epsilon+\epsilon^2).
$$

### Mathematical Interpretation

The effect of relative age and
decay-rate uncertainty depends on
the magnitude of their product.

Numerical evaluation and scientific
parameter uncertainty therefore
interact through the exponential
attenuation exponent.

---

## 25. Premature Exponential Underflow

Consider the historical contribution

$$
g=sae^{-d}.
$$

A direct binary64 calculation might
first evaluate

$$
\widehat r=\mathrm{fl}(e^{-d}).
$$

If the attenuation factor underflows
to zero, subsequent multiplication
produces zero regardless of the
strength or signature magnitudes.

### Counterexample 25.1 — Representable Final Contribution

Let

$$
s=10^{300},\qquad a=1,\qquad d=800.
$$

The attenuation factor satisfies

$$
e^{-800}<2^{-1075}.
$$

Therefore, it rounds to zero under
ideal direct binary64 rounding.

However, the complete mathematical
contribution is

$$
g=10^{300}e^{-800}.
$$

Using logarithmic identities,

$$
g=e^{300\log10-800}.
$$

Numerically,

$$
g\approx3.667874584178\times10^{-48}.
$$

This result lies well inside the
normal binary64 range.

### Conclusion

Underflow of an intermediate factor
does not imply underflow of the
complete mathematical contribution.

### Counterexample 25.2 — Large Signed Signature

Let

$$
s=1,\qquad a=-10^{300},\qquad d=800.
$$

The complete contribution is

$$
g=-10^{300}e^{-800}.
$$

Numerically,

$$
g\approx-3.667874584178\times10^{-48}.
$$

Premature binary64 evaluation of
the attenuation factor would erase
this representable negative imprint.

### Implementation Correspondence

The Decimal forward calculation
retains these intermediate exponential
values within its wider numerical
exponent range.

The existing forward-model tests
include both large-strength and
large-signature versions of this
numerical problem.

---

## 26. Intermediate Overflow With a Representable Final Sum

Consider a signed forward operator
with baseline

$$
b=1.
$$

Let two event strengths be

$$
s_1=s_2=10^{308}.
$$

Let their signatures be

$$
a_1=10^{308},\qquad a_2=-10^{308}.
$$

Assume zero attenuation exponents:

$$
d_1=d_2=0.
$$

The exact mathematical mean is

$$
m=1+10^{308}10^{308}-10^{308}10^{308}.
$$

Consequently,

$$
m=1+10^{616}-10^{616}=1.
$$

### Numerical Problem

Each individual event contribution
has magnitude approximately

$$
10^{616}.
$$

This exceeds binary64 range.

Direct binary64 multiplication may
therefore produce positive and
negative infinity.

Their subsequent combination is
undefined.

### Additional Precision Problem

Even an arithmetic system that
supports the magnitude of ten
raised to the six hundred and
sixteenth power can lose the
baseline of one if its significand
precision is insufficient.

A sufficiently wide exponent range
alone is therefore not enough.

Sufficient working precision is
also required.

### Mathematical Interpretation

A numerically valid final result may
require both:

1. Intermediate exponent-range capacity.
2. Preservation of small contributions
   across severe signed cancellation.

RBIA's adaptive Decimal forward
construction is designed to address
both problems.

---

## 27. Decimal Working Precision

Let P denote the number of significant
decimal digits used in a working
arithmetic context.

For ordinary round-to-nearest
decimal arithmetic, the conventional
unit roundoff is

$$
u_P=\frac12\,10^{1-P}.
$$

### Proposition 27.1 — Unit Roundoff at 80 Digits

For

$$
P=80,
$$

the decimal unit roundoff is

$$
u_{80}=5\times10^{-80}.
$$

### Proposition 27.2 — Unit Roundoff at 1100 Digits

For

$$
P=1100,
$$

the decimal unit roundoff is

$$
u_{1100}=5\times10^{-1100}.
$$

### Corollary 27.1 — Precision Escalation Factor

$$
\frac{u_{80}}{u_{1100}}=10^{1020}.
$$

### Proof

Substitute the two unit roundoff
values:

$$
\frac{5\times10^{-80}}{5\times10^{-1100}}=10^{1020}.
$$

**Q.E.D.**

### Remark 27.1 — Meaning of Significant Digits

A working precision of 80 decimal
digits means 80 significant digits
in ordinary context-rounded operations.

It does not mean 80 digits after
the decimal point.

The distinction matters when
historical contributions span large
differences in magnitude.

### Remark 27.2 — Operation Accuracy

These unit roundoff quantities
describe the conventional nearest-
rounding model under the appropriate
representability assumptions.

They must not be interpreted as
complete error bounds for the
entire forward expression.

---

## 28. Decimal Arithmetic Context in RBIA

The internal `_decimal_row` routine
uses an isolated Decimal context
with:

| Context parameter | Implemented value |
|---|---|
| Initial working precision | 80 significant digits |
| Escalated working precision | 1100 significant digits |
| Rounding mode | ROUND_HALF_EVEN |
| Minimum context exponent | -999999 |
| Maximum context exponent | 999999 |
| Invalid operation trap | Enabled |
| Division by zero trap | Enabled |
| Overflow trap | Enabled |

The context is constructed using
Python's `localcontext` mechanism.

### Mathematical Significance

The local context provides controlled
working precision and exponent-range
parameters for the forward calculation.

External changes to the ordinary
Decimal context do not determine
these explicitly configured settings.

### Remark 28.1 — Decimal Exponent Range

The configured Decimal exponent range
is substantially wider than binary64.

It permits many intermediate
quantities that cannot be represented
as ordinary float64 values.

However, the Decimal arithmetic
remains finite precision.

### Remark 28.2 — Final Conversion

The completed expected means are
converted back to binary64.

Therefore, the returned historical
mean matrix does not retain 80 or
1100 decimal digits.

Those precisions are used internally
to improve the numerical evaluation
before the final conversion.

---

## 29. Forward-Model Term Construction Error

Consider one retained event contribution

$$
g=sae^{-d},
$$

where

$$
d=\lambda t.
$$

Assume a Decimal working precision P
and the applicable relative-error
model.

Let the calculated exponent be

$$
\widehat d=d(1+\delta_d),
$$

with

$$
|\delta_d|\leq u_P.
$$

Suppose the calculated exponential
satisfies

$$
\widehat r=e^{-\widehat d}(1+\delta_r),
$$

with

$$
|\delta_r|\leq u_P.
$$

Assume the subsequent two multiplications
introduce errors delta-one and
delta-two satisfying

$$
|\delta_1|,|\delta_2|\leq u_P.
$$

The represented contribution becomes

$$
\widehat g=sae^{-\widehat d}(1+\delta_r)(1+\delta_1)(1+\delta_2).
$$

### Theorem 29.1 — Conditional Relative Contribution Error

For a nonzero retained contribution
and

$$
3u_P<1,
$$

the following conditional bound holds:

$$
\left|\frac{\widehat g-g}{g}\right|\leq e^{du_P}(1+\gamma_3^{(P)})-1,
$$

where

$$
\gamma_3^{(P)}=\frac{3u_P}{1-3u_P}.
$$

**Equation (9).**

### Proof

Divide the represented contribution
by the exact contribution:

$$
\frac{\widehat g}{g}=e^{-(\widehat d-d)}(1+\delta_r)(1+\delta_1)(1+\delta_2).
$$

By the exponent rounding assumption,

$$
|\widehat d-d|\leq du_P.
$$

Consequently,

$$
e^{-du_P}\leq e^{-(\widehat d-d)}\leq e^{du_P}.
$$

The multiplicative rounding factor
satisfies

$$
\left|\prod_{i=1}^{3}(1+\delta_i)-1\right|\leq\gamma_3^{(P)},
$$

where the three factors include
the exponential approximation and
the two subsequent multiplications.

Combining the upper bounds gives

$$
\frac{\widehat g}{g}\leq e^{du_P}(1+\gamma_3^{(P)}).
$$

The corresponding lower bound cannot
produce a larger absolute deviation
from one than the stated upper
error bound.

This follows from

$$
|AB-1|\leq|A-1|+|A||B-1|
$$

with

$$
A=e^{-(\widehat d-d)}
$$

and

$$
B=\prod_{i=1}^{3}(1+\delta_i).
$$

Therefore,

$$
\left|\frac{\widehat g-g}{g}\right|\leq(e^{du_P}-1)+e^{du_P}\gamma_3^{(P)}.
$$

Simplifying yields

$$
\left|\frac{\widehat g-g}{g}\right|\leq e^{du_P}(1+\gamma_3^{(P)})-1.
$$

**Q.E.D.**

### First-Order Interpretation

When the rounding quantities are small,

$$
e^{du_P}(1+\gamma_3^{(P)})-1\approx(d+3)u_P.
$$

### Scope

The theorem applies to retained terms
under the stated arithmetic assumptions.

It excludes changes in retention
caused by crossing the attenuation
truncation boundary.

It also excludes external uncertainty
in the represented historical
parameters.

---

## 30. Conditional Forward Sum Error Bound

Let the exact feature mean be

$$
m=b+\sum_{e=1}^{E}g_e.
$$

Let the calculated retained contributions
be

$$
\widehat g_e=g_e+\Delta g_e.
$$

Assume the baseline is represented
exactly in the working arithmetic
before its participation in the sum.

Let the numerical sum introduce
a summation error Delta-sum.

Then

$$
\widehat m=b+\sum_e\widehat g_e+\Delta_{\mathrm{sum}}.
$$

### Theorem 30.1 — Forward Error Decomposition

$$
\widehat m-m=\sum_e\Delta g_e+\Delta_{\mathrm{sum}}.
$$

Consequently,

$$
|\widehat m-m|\leq\sum_e|\Delta g_e|+|\Delta_{\mathrm{sum}}|.
$$

### Proof

Subtract the exact forward mean:

$$
\widehat m-m=\sum_e(\widehat g_e-g_e)+\Delta_{\mathrm{sum}}.
$$

Using the definition of the term
errors gives the first identity.

The absolute bound follows from
the triangle inequality.

**Q.E.D.**

### Corollary 30.1 — Addition of Truncation Error

Suppose the set T contains terms
discarded by the attenuation threshold.

For those terms, the calculated
contribution equals zero.

Their contribution error is therefore

$$
\Delta g_e=-g_e.
$$

A complete forward error bound
may consequently be decomposed into

$$
|\widehat m-m|\leq E_{\mathrm{retained}}+E_{\mathrm{truncation}}+E_{\mathrm{sum}}.
$$

If final binary64 conversion is
also included,

$$
|\widehat m_{64}-m|\leq E_{\mathrm{retained}}+E_{\mathrm{truncation}}+E_{\mathrm{sum}}+E_{\mathrm{conversion}}.
$$

**Equation (10).**

### Mathematical Interpretation

Different error mechanisms require
different analytical treatment.

A guarantee about discarded
contributions is not automatically
a guarantee about retained-term
accuracy, cancellation or final
binary64 rounding.

---

## 31. Adaptive Cancellation Detection

RBIA first evaluates each candidate
historical mean vector using
80 significant decimal digits.

For each feature, let the computed
contributing terms be

$$
\widehat a_1,\ldots,\widehat a_n.
$$

These terms include the baseline
and all calculated event
contributions.

Define their computed sum by

$$
\widehat v=\sum_{i=1}^{n}\widehat a_i.
$$

Define the largest contributing
magnitude by

$$
\widehat A_{\max}=\max_i|\widehat a_i|.
$$

The implementation flags a feature
as numerically uncertain when

$$
\widehat A_{\max}>0
$$

and

$$
|\widehat v|\leq10^{-40}\widehat A_{\max}.
$$

**Equation (11).**

If any feature within a historical
row triggers this condition, the
entire historical row is recalculated
using 1100 significant decimal digits.

### Mathematical Interpretation

The criterion detects sums whose
result is extremely small relative
to at least one contributing term.

The small residual may arise from
cancellation between signed
historical contributions.

The implementation uses this
comparison as an adaptive precision
heuristic.

---

## 32. Relationship Between the Cancellation Criterion and Conditioning

Consider an exact nonzero finite
sum

$$
v=\sum_ia_i.
$$

Let

$$
A_{\max}=\max_i|a_i|>0.
$$

### Theorem 32.1 — Largest-Term Conditioning Bounds

$$
\frac{A_{\max}}{|v|}\leq\kappa_{\mathrm{sum}}\leq\frac{nA_{\max}}{|v|}.
$$

### Proof

By the definition of the largest
absolute term,

$$
A_{\max}\leq\sum_i|a_i|\leq nA_{\max}.
$$

Divide every term by the positive
quantity absolute v.

Using the summation condition
number definition establishes the
result.

**Q.E.D.**

### Corollary 32.1 — Severe Exact Cancellation

If the exact sum satisfies

$$
0<|v|\leq10^{-40}A_{\max},
$$

then

$$
\kappa_{\mathrm{sum}}\geq10^{40}.
$$

### Proof

The lower condition-number bound
gives

$$
\kappa_{\mathrm{sum}}\geq\frac{A_{\max}}{|v|}.
$$

The stated cancellation condition
implies

$$
\frac{A_{\max}}{|v|}\geq10^{40}.
$$

Combining the inequalities proves
the result.

**Q.E.D.**

### Corollary 32.2 — Exact Zero Sum

If

$$
v=0
$$

while at least one contributing
term is nonzero, the conventional
relative condition number is
undefined because its denominator
equals zero.

Such cancellation requires absolute
error analysis.

### Important Implementation Distinction

The actual RBIA test uses computed
Decimal terms and a computed sum,
rather than unknown exact values.

Therefore, the implemented condition
is not an exact evaluation of the
mathematical condition number.

It is a practical numerical indicator.

---

## 33. Mathematical Motivation for 1100-Digit Precision

The largest possible individual
historical contribution is bounded by

$$
F^2<2^{2048}.
$$

The smallest positive binary64
subnormal value is

$$
\eta=2^{-1074}.
$$

### Theorem 33.1 — Historical Contribution Dynamic-Range Bound

$$
\frac{F^2}{\eta}<2^{3122}.
$$

### Proof

Using the upper bound on F squared,

$$
\frac{F^2}{\eta}<\frac{2^{2048}}{2^{-1074}}.
$$

Combining exponents gives

$$
\frac{F^2}{\eta}<2^{3122}.
$$

**Q.E.D.**

### Corollary 33.1 — Decimal Order-of-Magnitude Bound

Taking the base-ten logarithm,

$$
\log_{10}\frac{F^2}{\eta}<3122\log_{10}2.
$$

Numerically,

$$
3122\log_{10}2\approx939.815646463.
$$

Thus the magnitude range between
a largest individual represented-input
historical product and the smallest
positive binary64 subnormal spans
fewer than approximately 940
decimal orders of magnitude.

### Corollary 33.2 — Half-Subnormal Scale

Relative to half the smallest
positive binary64 subnormal,

$$
\frac{F^2}{\eta/2}<2^{3123}.
$$

Therefore,

$$
\log_{10}\frac{F^2}{\eta/2}<3123\log_{10}2.
$$

Numerically,

$$
3123\log_{10}2\approx940.116676459.
$$

### Mathematical Interpretation

The escalated working precision of
1100 significant decimal digits
exceeds this approximately 940-digit
individual-term magnitude span.

This provides a substantial numerical
margin for many difficult cancellation
cases involving represented binary64
inputs.

### Important Limitation

The dynamic-range argument alone
does not establish universal correct
rounding.

Additional factors include:

- The number of contributing events.
- Intermediate accumulation magnitude.
- Transcendental approximation errors.
- Context-rounded attenuation exponents.
- Proximity to a final rounding boundary.
- The possibility of exceptionally small
  exact residuals after cancellation.
- Whether the initial cancellation
  heuristic detects the difficult case.

The implementation performs one
precision escalation to 1100 digits.

It does not continue increasing
precision until an independently
certified output interval is obtained.

---

## 34. Why a Fixed High Precision Is Not a Universal Certificate

Consider an exact mathematical
quantity x lying arbitrarily close
to a rounding boundary between
two adjacent binary64 values.

Let the boundary be b.

Suppose a numerical approximation
satisfies

$$
|\widehat x-x|\leq\epsilon.
$$

### Proposition 34.1 — Rounding Boundary Sensitivity

If

$$
|x-b|\leq\epsilon,
$$

the error bound alone may be
insufficient to determine which
side of the rounding boundary
contains the exact value.

### Proof

The numerical uncertainty interval is

$$
[x-\epsilon,x+\epsilon].
$$

If the distance between x and
the boundary b is no greater
than epsilon, that interval
contains or touches the boundary.

The interval may therefore contain
values on both sides of the
rounding boundary.

A single rounded result cannot
then be certified solely from
the stated error magnitude.

**Q.E.D.**

### Corollary 34.1 — Small Absolute Error Is Not Correct Rounding

Even an extremely small absolute
error can produce an incorrectly
rounded output when the exact
quantity lies sufficiently close
to a representable rounding boundary.

### Remark 34.1 — Precision Escalation

Using 1100 decimal digits can
substantially reduce numerical
error.

Nevertheless, a fixed precision
without a certified enclosing
interval is not a universal proof
of correct rounding.

### Remark 34.2 — Repeated Uncertainty

The second `_decimal_row` evaluation
also returns an uncertainty flag.

The current forward implementation
does not perform an additional
precision escalation based on that
second flag.

This is an implementation limitation,
not a contradiction of the mathematical
forward model.

---

## 35. Exponential Attenuation Truncation

The exact historical contribution
is

$$
g_{hej}=s_{he}a_{ej}e^{-d_{he}},
$$

where

$$
d_{he}=\lambda_et_{he}.
$$

RBIA treats an event amplitude as
zero when its computed Decimal
attenuation exponent is at least
2300.

Zero-strength events are also
assigned zero amplitude.

The truncation rule avoids
evaluating extremely small exponential
attenuation terms that cannot
produce a meaningful individual
binary64 contribution under the
represented-input magnitude bounds.

### Mathematical Rule

For an exact attenuation exponent
satisfying

$$
d_{he}\geq2300,
$$

define the ideal truncated
contribution by

$$
\widetilde g_{hej}=0.
$$

### Remark 35.1 — Implemented Comparison

The actual implementation evaluates
the attenuation exponent using
the active Decimal context.

The comparison against 2300 is
therefore performed on a rounded
Decimal product.

The exact threshold analysis below
must be distinguished from the
actual numerical comparison.

---

## 36. Individual Attenuation Truncation Bound

### Theorem 36.1 — Maximum Discarded Event Contribution

Suppose the exact attenuation
exponent satisfies

$$
d_{he}\geq2300.
$$

Then

$$
|g_{hej}|\leq F^2e^{-2300}.
$$

**Equation (12).**

### Proof

The contribution magnitude is

$$
|g_{hej}|=s_{he}|a_{ej}|e^{-d_{he}}.
$$

Because the input values are
finite binary64 quantities,

$$
s_{he}\leq F
$$

and

$$
|a_{ej}|\leq F.
$$

Since the exponential function
decreases with a nonnegative
attenuation exponent,

$$
e^{-d_{he}}\leq e^{-2300}.
$$

Combining the inequalities gives

$$
|g_{hej}|\leq F^2e^{-2300}.
$$

**Q.E.D.**

### Corollary 36.1 — Simpler Binary Upper Bound

Since

$$
F<2^{1024},
$$

we obtain

$$
F^2e^{-2300}<2^{2048}e^{-2300}.
$$

### Corollary 36.2 — Decimal Magnitude Bound

Taking the base-ten logarithm
of the simpler bound,

$$
\log_{10}(2^{2048}e^{-2300})=2048\log_{10}2-\frac{2300}{\log10}.
$$

Numerically,

$$
2048\log_{10}2-\frac{2300}{\log10}\approx-382.367877258.
$$

Therefore,

$$
F^2e^{-2300}<4.29\times10^{-383}.
$$

This is far smaller than the smallest
positive binary64 subnormal value.

---

## 37. Proof That an Individually Truncated Contribution Rounds to Zero

### Theorem 37.1 — Individual Zero-Rounding Bound

For finite binary64 strengths and
signatures and an exact attenuation
exponent of at least 2300,

$$
|g_{hej}|<\frac{\eta}{2}.
$$

**Equation (13).**

### Proof

By Theorem 36.1,

$$
|g_{hej}|\leq F^2e^{-2300}.
$$

Using the simpler upper bound,

$$
|g_{hej}|<2^{2048}e^{-2300}.
$$

To compare this expression with
half the smallest subnormal, require

$$
2^{2048}e^{-2300}<2^{-1075}.
$$

Taking logarithms,

$$
2048\log2-2300<-1075\log2.
$$

Rearranging gives

$$
3123\log2<2300.
$$

Numerically,

$$
3123\log2\approx2164.698644889.
$$

Therefore,

$$
3123\log2<2300.
$$

The required inequality follows.

Consequently,

$$
|g_{hej}|<2^{-1075}=\frac{\eta}{2}.
$$

**Q.E.D.**

### Corollary 37.1 — Ideal Individual Rounding

Under ideal round-to-nearest
binary64 conversion,

$$
\mathrm{RN}(g_{hej})=0
$$

for every such individual discarded
contribution.

For a negative exact contribution,
the resulting representation may
carry a negative zero sign.

### Important Limitation

Individual zero rounding does not
automatically establish that omitting
the contribution before summation
preserves the correctly rounded
complete historical mean.

The aggregate truncation error
and the proximity of the final
sum to a rounding boundary must
also be considered.

---

## 38. General Sufficient Attenuation Threshold

Suppose a forward implementation
uses attenuation threshold T.

Assume finite binary64 strengths
and signatures.

For an exact exponent satisfying

$$
d\geq T,
$$

the contribution magnitude obeys

$$
|g|\leq F^2e^{-T}.
$$

### Theorem 38.1 — Sufficient Individual Underflow Threshold

A sufficient condition for every
such contribution to lie below
half the smallest positive binary64
subnormal is

$$
T>3123\log2.
$$

**Equation (14).**

### Proof

Because

$$
F^2<2^{2048},
$$

it is sufficient that

$$
2^{2048}e^{-T}<2^{-1075}.
$$

Taking logarithms,

$$
2048\log2-T<-1075\log2.
$$

Rearranging,

$$
T>3123\log2.
$$

**Q.E.D.**

### Numerical Evaluation

$$
3123\log2\approx2164.698644889.
$$

The implemented threshold is

$$
T=2300.
$$

The difference between the
implemented threshold and this
sufficient theoretical threshold is

$$
2300-3123\log2\approx135.301355111.
$$

### Mathematical Interpretation

The attenuation threshold of 2300
includes a substantial logarithmic
margin beyond the sufficient
individual zero-rounding threshold.

It is not necessary to assert that
2300 is the uniquely optimal
threshold.

The mathematical result establishes
a sufficient magnitude condition.

---

## 39. Aggregate Attenuation Truncation Error

Let T denote the set of discarded
event contributions for a particular
historical feature.

Let

$$
r=|T|.
$$

Assume each discarded exact exponent
is at least 2300.

The exact contribution omitted from
the feature sum is

$$
E_T=\sum_{e\in T}g_e.
$$

### Theorem 39.1 — Aggregate Absolute Omission Bound

$$
|E_T|\leq rF^2e^{-2300}.
$$

**Equation (15).**

### Proof

By the triangle inequality,

$$
|E_T|\leq\sum_{e\in T}|g_e|.
$$

Every discarded contribution satisfies

$$
|g_e|\leq F^2e^{-2300}.
$$

There are r such contributions.

Therefore,

$$
|E_T|\leq rF^2e^{-2300}.
$$

**Q.E.D.**

### Corollary 39.1 — Event-Count Upper Bound

Because the number of discarded
events cannot exceed the total
number of events,

$$
r\leq E.
$$

Consequently,

$$
|E_T|\leq EF^2e^{-2300}.
$$

### Corollary 39.2 — Sufficient Aggregate Half-Subnormal Condition

A sufficient condition for the
aggregate omitted magnitude to
lie below half the smallest
subnormal is

$$
r2^{2048}e^{-2300}<2^{-1075}.
$$

For positive r, taking logarithms
gives

$$
\log r<2300-3123\log2.
$$

Numerically,

$$
\log r<135.301355111.
$$

The sufficient bound permits
an enormous number of discarded
events, far beyond ordinary
in-memory candidate-model sizes.

### Remark 39.1 — Signed Cancellation Among Discarded Terms

Discarded contributions may themselves
have opposing signs.

Their actual combined omission
can therefore be much smaller
than the absolute sum bound.

The theorem deliberately uses
a conservative worst-case bound.

### Remark 39.2 — Correct-Rounding Limitation

An aggregate omission smaller
than half the smallest subnormal
does not universally guarantee
that the rounded complete sum
is unchanged.

An arbitrarily small perturbation
can affect rounding when the
unperturbed sum lies sufficiently
close to a rounding boundary.

---

## 40. Rounded Attenuation Threshold Analysis

The implementation constructs the
attenuation exponent using Decimal
multiplication:

$$
\widehat d=\mathrm{fl}_P(\lambda t).
$$

It discards the event when

$$
\widehat d\geq2300.
$$

However, the mathematical exponent
is

$$
d=\lambda t.
$$

### Theorem 40.1 — Conditional Exact Exponent Lower Bound

Assume the product is evaluated
under the conventional Decimal
relative-error model:

$$
\widehat d=d(1+\delta),
$$

where

$$
|\delta|\leq u_P.
$$

If

$$
\widehat d\geq2300,
$$

then

$$
d\geq\frac{2300}{1+u_P}.
$$

### Proof

Since

$$
1+\delta\leq1+u_P,
$$

we have

$$
\widehat d\leq d(1+u_P).
$$

Combining with the truncation
condition,

$$
2300\leq d(1+u_P).
$$

Division by the positive factor
establishes

$$
d\geq\frac{2300}{1+u_P}.
$$

**Q.E.D.**

### Corollary 40.1 — Rounded-Threshold Magnitude Bound

Under the same assumptions,

$$
|g|\leq F^2\exp\left(-\frac{2300}{1+u_P}\right).
$$

### Corollary 40.2 — Preservation of the Individual Underflow Margin

It is sufficient that

$$
\frac{2300}{1+u_P}>3123\log2.
$$

This inequality holds by a very
large margin for both implemented
Decimal working precisions of
80 and 1100 digits.

### Remark 40.1 — Boundary Classification

A true exponent lying just below
2300 may round to 2300.

Consequently, the implementation
does not necessarily select the
exact same set of discarded
events as an ideal exact comparison.

The conditional bound above
accounts for the rounded product
under the stated arithmetic
assumptions.

### Remark 40.2 — No Universal Certificate

This analysis strengthens the
magnitude justification of the
implemented threshold.

It does not provide an unconditional
certificate covering every arithmetic
operation in the final forward
calculation.

---

## 41. Complete Adaptive Forward Arithmetic Procedure

For each candidate historical row,
the implementation performs the
following operations.

### Stage 1 — Input Validation

Validate the baseline, signatures,
ages, decay rates and strengths.

Require compatible dimensions and
finite numerical values.

Require nonnegative ages, decay rates
and strengths.

### Stage 2 — Exact Decimal Conversion

Convert the represented binary64
values into exact Decimal objects.

### Stage 3 — Initial Working Context

Evaluate the row using 80 significant
decimal digits.

### Stage 4 — Attenuation Exponents

Calculate each event's attenuation
exponent as

$$
\widehat d_e=\mathrm{fl}_{80}(\lambda_et_{he}).
$$

### Stage 5 — Residual Event Amplitudes

For retained events, calculate the
Decimal approximation to

$$
A_e=s_{he}e^{-d_e}.
$$

For zero-strength events or events
whose computed attenuation exponent
is at least 2300, assign zero amplitude.

### Stage 6 — Signed Feature Contributions

Calculate

$$
g_{ej}=A_ea_{ej}.
$$

### Stage 7 — Feature Summation

Construct the expected feature value

$$
m_{hj}=b_j+\sum_eg_{ej}.
$$

### Stage 8 — Cancellation Screening

Compare each computed feature sum
against its largest contributing
term.

If any feature satisfies the
severe cancellation condition,
flag the complete historical row.

### Stage 9 — Precision Escalation

Recalculate the flagged row using
1100 significant decimal digits.

This repeats the amplitude and
feature calculations from the
original exact Decimal input
representations.

### Stage 10 — Final Binary64 Conversion

Convert the resulting Decimal
feature means into float64.

### Stage 11 — Finite Output Validation

Reject nonfinite final mean values
rather than allowing them to enter
the Gaussian inference model.

### Mathematical Interpretation

The high-precision computation is
performed before the final binary64
conversion.

This avoids unnecessary loss of
information caused by converting
each intermediate historical
contribution to binary64 separately.

---

## 42. Worked Adaptive Precision Example

Consider the forward model

$$
m=1+F_0^2-F_0^2,
$$

where F-zero denotes the exact
binary64 representation of the
supplied value \(10^{308}\).

The exact mathematical result on
those represented inputs is

$$
m=1.
$$

### Initial Precision Behaviour

The individual products have
magnitude approximately

$$
10^{616}.
$$

At 80 significant decimal digits,
the baseline can be lost when
added to the first large product.

The large opposing products may
then cancel, producing a computed
residual of zero.

The largest contributing magnitude
is approximately

$$
A_{\max}\approx10^{616}.
$$

The severe cancellation comparison
is therefore satisfied:

$$
0\leq10^{-40}A_{\max}.
$$

### Escalated Precision Behaviour

The 1100-digit calculation provides
enough working precision for this
particular represented-input example
to preserve the baseline of one
across the large opposing terms.

The resulting binary64 output is

$$
\widehat m=1.
$$

### Verification Example

```python
from rbia import exponential_means

result = exponential_means(
    baseline=[1.0],
    signatures=[[1e308], [-1e308]],
    ages=[[0.0, 0.0]],
    decay=0.0,
    strengths=[[1e308, 1e308]],
)

print(result)
```

Expected output:

```text
[[1.]]
```

### Mathematical Interpretation

This example demonstrates the
importance of preserving a small
baseline across intermediate event
contributions that exceed binary64
range.

It establishes one concrete
numerical recovery case.

It is not a proof that every
possible cancelling exponential
sum is correctly rounded.

---

## 43. Gaussian Squared Residual Arithmetic

For a supported historical hypothesis,
the ideal reduced Gaussian score is

$$
\ell_h=-\frac12q_h,
$$

where

$$
q_h=\sum_{j\in O'}\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
$$

The effective observed-feature set
O-prime excludes unavailable features
and features whose means are common
across supported historical hypotheses.

The ordinary implementation evaluates
standardised residuals using binary64
arithmetic.

The numerical sequence involves:

1. Observation-minus-mean subtraction.
2. Division by the measurement standard
   deviation.
3. Squaring.
4. Summation.
5. Multiplication by negative one-half.

### Potential Difficulties

Each stage may encounter:

- Loss of small mean distinctions.
- Overflow of residual differences.
- Overflow during standardisation.
- Overflow during squaring.
- Underflow of small squared residuals.
- Loss of small terms during summation.
- Cancellation when comparing scores.

Stable logarithmic probability
normalisation cannot repair score
information already lost at this
stage.

---

## 44. Conditional Ordinary Squared-Distance Error Bound

Consider d available informative
features.

Define

$$
r_j=\frac{x_j-m_j}{\sigma_j}.
$$

The exact squared residual distance is

$$
q=\sum_{j=1}^{d}r_j^2.
$$

Assume the subtraction, division,
squaring and summation satisfy
the conventional binary64
relative-error model.

Assume no problematic overflow
or underflow.

### Theorem 44.1 — Conditional Residual Error

The computed standardised residual
can be expressed as

$$
\widehat r_j=r_j(1+\theta_{j,2}),
$$

where

$$
|\theta_{j,2}|\leq\gamma_2.
$$

### Proof

The initial subtraction produces

$$
\widehat a_j=(x_j-m_j)(1+\delta_{j,1}).
$$

The subsequent division gives

$$
\widehat r_j=\frac{\widehat a_j}{\sigma_j}(1+\delta_{j,2}).
$$

Substitute the represented subtraction:

$$
\widehat r_j=r_j(1+\delta_{j,1})(1+\delta_{j,2}).
$$

The product rounding lemma establishes
the result.

**Q.E.D.**

### Theorem 44.2 — Conditional Squared Residual Error

Under the same assumptions, the
computed squared residual satisfies

$$
\widehat{r_j^2}=r_j^2(1+\theta_{j,5}),
$$

with

$$
|\theta_{j,5}|\leq\gamma_5.
$$

### Proof

Before the final multiplication
rounding,

$$
\widehat r_j^2=r_j^2(1+\delta_{j,1})^2(1+\delta_{j,2})^2.
$$

The multiplication introduces one
additional relative rounding factor.

Thus the computed squared residual
contains five relative rounding
factors.

Applying the product rounding
lemma gives the result.

**Q.E.D.**

### Theorem 44.3 — Conditional Sequential Distance Bound

For a sequential sum of d squared
residuals, assuming

$$
(d+4)u<1,
$$

we obtain

$$
|\widehat q-q|\leq\gamma_{d+4}q.
$$

**Equation (16).**

### Proof

Each squared residual contains
at most five rounding factors.

Each term can acquire at most
d minus one additional rounding
factors through sequential
summation.

Consequently, each original
nonnegative squared residual
is multiplied by at most d
plus four rounding factors.

Therefore,

$$
\widehat q=\sum_{j=1}^{d}r_j^2(1+\theta_j),
$$

with

$$
|\theta_j|\leq\gamma_{d+4}.
$$

Subtract q:

$$
\widehat q-q=\sum_jr_j^2\theta_j.
$$

Since the squared residuals are
nonnegative,

$$
|\widehat q-q|\leq\gamma_{d+4}\sum_jr_j^2.
$$

The final sum equals q.

**Q.E.D.**

### Scope

This is a conditional analytical
bound for the stated operation
and summation model.

It is not a universal certified
bound on NumPy's implementation
for arbitrary inputs or reduction
orders.

---

## 45. Conditioning of Gaussian Likelihood Contrasts

Consider two supported histories
with exact squared distances

$$
q_a,\qquad q_b.
$$

Their reduced Gaussian log-likelihood
difference is

$$
\Delta\ell=\ell_a-\ell_b=\frac{q_b-q_a}{2}.
$$

Suppose the computed distances are

$$
\widehat q_a=q_a+\epsilon_a
$$

and

$$
\widehat q_b=q_b+\epsilon_b.
$$

### Theorem 45.1 — Contrast Error Identity

If the final contrast subtraction
is evaluated exactly on the
computed distances, then

$$
\widehat{\Delta\ell}-\Delta\ell=\frac{\epsilon_b-\epsilon_a}{2}.
$$

### Proof

The represented contrast is

$$
\widehat{\Delta\ell}=\frac{\widehat q_b-\widehat q_a}{2}.
$$

Substitute the perturbed distances:

$$
\widehat{\Delta\ell}=\frac{q_b-q_a+\epsilon_b-\epsilon_a}{2}.
$$

Subtract the original contrast.

**Q.E.D.**

### Corollary 45.1 — Absolute Contrast Error

$$
|\widehat{\Delta\ell}-\Delta\ell|\leq\frac{|\epsilon_a|+|\epsilon_b|}{2}.
$$

### Corollary 45.2 — Relative Contrast Conditioning

If the squared-distance errors
satisfy

$$
|\epsilon_a|\leq\epsilon q_a
$$

and

$$
|\epsilon_b|\leq\epsilon q_b,
$$

then for a nonzero contrast,

$$
\frac{|\widehat{\Delta\ell}-\Delta\ell|}{|\Delta\ell|}\leq\epsilon\frac{q_a+q_b}{|q_b-q_a|}.
$$

### Definition 45.1 — Distance-Contrast Condition Number

$$
\kappa_{\mathrm{contrast}}=\frac{q_a+q_b}{|q_b-q_a|}.
$$

**Equation (17).**

### Mathematical Interpretation

Two squared residual distances
may each be calculated with a
small relative error.

Nevertheless, their difference
can possess a large relative
error when the two distances
are close compared with their
absolute magnitudes.

This is the numerical motivation
for exact rational relative
likelihood calculations.

---

## 46. Cancellation of Common Historical Features

Suppose a feature has the same
expected value for every positively
supported history:

$$
m_{hj}=a_j
$$

for all supported h.

Its squared residual contribution is

$$
r_j^2=\left(\frac{x_j-a_j}{\sigma_j}\right)^2.
$$

This term is independent of the
historical hypothesis.

### Theorem 46.1 — Exact Contrast Cancellation

Removing such a feature from every
supported squared-distance calculation
preserves every exact pairwise
Gaussian log-likelihood contrast.

### Proof

Write each complete squared distance
as

$$
q_h=q_h'+r_j^2.
$$

For any two supported histories,

$$
q_b-q_a=(q_b'+r_j^2)-(q_a'+r_j^2).
$$

The common residual contribution
cancels:

$$
q_b-q_a=q_b'-q_a'.
$$

Consequently,

$$
\ell_a-\ell_b=\frac{q_b'-q_a'}2.
$$

The exact likelihood contrast
is preserved.

**Q.E.D.**

### Corollary 46.1 — Posterior Preservation

Because the posterior depends on
relative likelihood scores and
prior probabilities, removing the
common feature leaves the exact
posterior unchanged.

### Numerical Significance

The omitted feature can otherwise
contribute a very large common
squared residual.

Evaluating it unnecessarily may
increase overflow risk and the
loss of meaningful differences
between histories.

### Scope

The cancellation applies to posterior
comparisons under shared measurement
covariance.

It does not mean the feature can
be omitted from every absolute
marginal observation-density
calculation.

---

## 47. Difficult-Row Screening

RBIA initially evaluates reduced
Gaussian likelihood scores using
vectorised binary64 arithmetic.

An observation row is selected
for exact rational recalculation
if any supported score satisfies

$$
\widehat\ell_h<-2048
$$

or is nonfinite.

### Proposition 47.1 — Exact-Arithmetic Threshold Interpretation

Under exact arithmetic,

$$
\ell_h<-2048
$$

is equivalent to

$$
q_h>4096.
$$

### Proof

By definition,

$$
\ell_h=-q_h/2.
$$

Thus,

$$
-q_h/2<-2048.
$$

Multiplying by negative two
reverses the inequality:

$$
q_h>4096.
$$

**Q.E.D.**

### Remark 47.1 — Threshold Predicate

The actual screening condition
uses represented numerical scores.

It is not an exact mathematical
test of the ideal squared distance.

### Remark 47.2 — Scope of the Heuristic

Large or nonfinite scores trigger
the rational fallback.

However, small or moderate absolute
scores can still contain meaningful
differences lost through rounding.

The threshold is therefore not
a universal near-tie detector.

### Remark 47.3 — Ordinary Branch Accuracy

The condition

$$
\widehat\ell_h\geq-2048
$$

does not imply that the computed
score is exact.

It also does not imply that
every competing likelihood
contrast is correctly rounded.

---

## 48. Exact Rational Gaussian Distances

Let the validated represented
inputs be converted into exact
rational numbers.

For each observed informative
feature, define

$$
x_j^{\mathrm{rat}},\qquad m_{hj}^{\mathrm{rat}},\qquad\sigma_j^{\mathrm{rat}}.
$$

The rational standardised
residual is

$$
r_{hj}^{\mathrm{rat}}=\frac{x_j^{\mathrm{rat}}-m_{hj}^{\mathrm{rat}}}{\sigma_j^{\mathrm{rat}}}.
$$

The rational squared distance is

$$
q_h^{\mathrm{rat}}=\sum_{j\in O'}(r_{hj}^{\mathrm{rat}})^2.
$$

**Equation (18).**

### Theorem 48.1 — Rational Closure

The squared-distance expression
is rational whenever its inputs
are finite rational values and
its noise denominators are
nonzero.

### Proof

The rational numbers are closed
under subtraction.

They are closed under division
by nonzero rational numbers.

They are closed under multiplication,
including squaring.

They are closed under finite
addition.

Each operation in the squared-distance
expression therefore produces
a rational number.

**Q.E.D.**

### Corollary 48.1 — Exact Represented-Input Evaluation

An exact rational arithmetic
implementation can evaluate
the squared-distance expression
without intermediate floating-point
rounding.

### Implementation Correspondence

RBIA uses Python's `Fraction`
representation for selected
difficult observation rows.

This allows exact arithmetic on
the validated represented inputs.

### Remark 48.1 — Denominator Growth

Although the original binary64
inputs are dyadic rationals,
division by a represented positive
noise value can introduce rational
denominators containing factors
other than powers of two.

The sizes of rational numerators
and denominators may grow during
calculation.

Consequently, exact rational
fallback operations can be
substantially more expensive than
ordinary vectorised floating-point
operations.

---

## 49. Exact Rational Centred Likelihood Contrasts

Let

$$
q_\ast^{\mathrm{rat}}=\min_{g\in S_\pi}q_g^{\mathrm{rat}}.
$$

Define

$$
c_h^{\mathrm{rat}}=\frac{q_\ast^{\mathrm{rat}}-q_h^{\mathrm{rat}}}{2}.
$$

**Equation (19).**

### Theorem 49.1 — Exact Relative Gaussian Score

The rational contrast equals
the exact reduced Gaussian score
relative to the best supported
likelihood:

$$
c_h^{\mathrm{rat}}=\ell_h^{\mathrm{exact}}-\max_{g\in S_\pi}\ell_g^{\mathrm{exact}}.
$$

### Proof

The exact reduced Gaussian score
on represented inputs is

$$
\ell_h^{\mathrm{exact}}=-\frac12q_h^{\mathrm{rat}}.
$$

Because negative multiplication
reverses ordering,

$$
\max_g\ell_g^{\mathrm{exact}}=-\frac12q_\ast^{\mathrm{rat}}.
$$

Subtracting gives

$$
\ell_h^{\mathrm{exact}}-\max_g\ell_g^{\mathrm{exact}}=-\frac12q_h^{\mathrm{rat}}+\frac12q_\ast^{\mathrm{rat}}.
$$

This is the definition of the
rational centred likelihood
contrast.

**Q.E.D.**

### Corollary 49.1 — Nonpositive Contrast

$$
c_h^{\mathrm{rat}}\leq0.
$$

### Corollary 49.2 — Maximum Contrast Equals Zero

$$
\max_{h\in S_\pi}c_h^{\mathrm{rat}}=0.
$$

### Corollary 49.3 — Exact Pairwise Difference

For supported histories a and b,

$$
c_a^{\mathrm{rat}}-c_b^{\mathrm{rat}}=\frac{q_b^{\mathrm{rat}}-q_a^{\mathrm{rat}}}{2}.
$$

### Mathematical Interpretation

The absolute rational squared
distances need not be converted
to binary64.

Their meaningful differences can
be calculated first.

This prevents a potentially
representable contrast from
being destroyed by premature
rounding of enormous absolute
distances.

---

## 50. Worked Gaussian Cancellation Example

Consider

$$
m_1=(0,0)^\top,
$$

$$
m_2=(1,-1)^\top,
$$

and unit measurement standard
deviations.

Let

$$
x=(R,R)^\top.
$$

The first squared distance is

$$
q_1=2R^2.
$$

The second squared distance is

$$
q_2=(R-1)^2+(R+1)^2.
$$

Expanding gives

$$
q_2=R^2-2R+1+R^2+2R+1.
$$

Therefore,

$$
q_2=2R^2+2.
$$

The exact squared-distance
difference is

$$
q_2-q_1=2.
$$

The exact likelihood contrast
favouring history one is

$$
\ell_1-\ell_2=1.
$$

Under equal priors, the posterior
probabilities are

$$
p_1=\frac1{1+e^{-1}}
$$

and

$$
p_2=\frac1{1+e}.
$$

Numerically,

$$
p\approx(0.731058578630,\ 0.268941421370)^\top.
$$

### Extreme Observation Magnitude

Choose

$$
R=10^{150}.
$$

The absolute squared distances
are approximately

$$
2\times10^{300}.
$$

Ordinary binary64 arithmetic may
not preserve their difference
of two.

The rational fallback evaluates
the represented-input distances
and their difference before
conversion.

### Verification Example

```python
from rbia import ImprintModel

model = ImprintModel(
    means=[[0, 0], [1, -1]],
    noise=1,
)

result = model.predict_proba(
    [[1e150, 1e150]]
)

print(result)
```

Expected approximate output:

```text
[[0.73105858 0.26894142]]
```

### Mathematical Significance

The absolute magnitudes of the
likelihood scores are irrelevant
to the exact posterior once
their common component cancels.

Preservation of the difference
is the essential numerical
requirement.

---

## 51. Limitation of Threshold-Based Near-Tie Detection

The rational fallback is selected
using absolute computed score
magnitudes and nonfinite-score
detection.

It is not activated by every
possible loss of relative
likelihood information.

### Counterexample Construction

Consider two represented means

$$
m_1=0,\qquad m_2=2^{-49},
$$

with

$$
x=32,\qquad\sigma=1.
$$

The exact squared distances are

$$
q_1=1024
$$

and

$$
q_2=(32-2^{-49})^2.
$$

Expanding the second expression,

$$
q_2=1024-2^{-43}+2^{-98}.
$$

Consequently, the exact
log-likelihood advantage of
history two is

$$
\ell_2-\ell_1=2^{-44}-2^{-99}>0.
$$

Under equal prior probabilities,
history two is therefore the
unique exact MAP history.

However, the subtraction

$$
32-2^{-49}
$$

lies at a binary64 rounding
midpoint and rounds to 32 under
ties-to-even arithmetic.

The represented residuals can
therefore become identical.

Both ordinary represented likelihood
scores then equal

$$
-512.
$$

Neither score is below negative
2048, and both are finite.

The difficult-row criterion
does not require rational
recalculation in this example.

### Mathematical Conclusion

A genuine but sufficiently small
likelihood advantage can be lost
in the ordinary arithmetic branch.

The screening rule mitigates
extreme numerical cases but does
not universally resolve every
near-tie.

### Scientific Interpretation

Near-equal posterior probabilities
should not be interpreted as
providing a robust historical
ordering without considering
numerical and model uncertainty.

This limitation is explicitly
consistent with the absence of
a universal correct-rounding
guarantee in RBIA v0.1.3.

---

## 52. Maximum Representable Prior Log-Ratio

Let a and b be strictly positive
finite binary64 prior weights.

Then

$$
\eta\leq a,b\leq F.
$$

### Theorem 52.1 — Binary64 Prior Log-Ratio Bound

$$
\left|\log\frac ab\right|<2098\log2.
$$

**Equation (20).**

### Proof

The largest possible ratio is
bounded by

$$
\frac ab\leq\frac F\eta.
$$

Using

$$
F<2^{1024}
$$

and

$$
\eta=2^{-1074},
$$

we obtain

$$
\frac F\eta<2^{2098}.
$$

Taking logarithms gives

$$
\log\frac ab<2098\log2.
$$

Interchanging a and b provides
the corresponding lower bound.

Therefore,

$$
\left|\log\frac ab\right|<2098\log2.
$$

**Q.E.D.**

### Numerical Value

$$
2098\log2\approx1454.222784815.
$$

A convenient weaker bound is

$$
\left|\log\frac ab\right|<1455.
$$

### Corollary 52.1 — Normalised Prior Odds

Since

$$
\frac{\pi_a}{\pi_b}=\frac{w_a}{w_b},
$$

the same logarithmic bound
applies to normalised positive
historical prior odds.

### Remark 52.1 — Logarithmic Representation

The normalised linear probabilities
may themselves be too small
to represent.

The corresponding relative
logarithmic prior weights can
remain finite.

This is why RBIA retains its
historical prior representation
in logarithmic space.

---

## 53. Rational Contrast Clipping

The rational contrast may possess
a magnitude greater than the
largest finite binary64 value.

Before converting it into
binary64, the implementation
applies the lower clipping
threshold

$$
\widetilde c_h=\max\{-2300,c_h^{\mathrm{rat}}\}.
$$

**Equation (21).**

### Proposition 53.1 — Clipped Contrast Range

$$
-2300\leq\widetilde c_h\leq0.
$$

### Proof

Every original centred likelihood
contrast is nonpositive.

Taking the maximum with negative
2300 establishes the lower bound.

Both arguments of the maximum
are nonpositive, establishing the
upper bound.

**Q.E.D.**

### Corollary 53.1 — Best-Likelihood Preservation

At least one original rational
contrast equals zero.

Clipping preserves this value.

Therefore,

$$
\max_h\widetilde c_h=0.
$$

### Mathematical Interpretation

Clipping prevents conversion of
an arbitrarily large negative
rational contrast into an
unrepresentable finite binary64
quantity.

It is an explicit numerical
approximation.

It does not preserve every exact
likelihood ratio.

---

## 54. Mathematical Justification of Likelihood Contrast Clipping

Choose a supported history a
attaining the best likelihood.

Then

$$
c_a=0.
$$

Consider a supported history h
whose original likelihood contrast
satisfies

$$
c_h\leq-2300.
$$

After clipping,

$$
\widetilde c_h=-2300.
$$

Its combined score is

$$
\widetilde z_h=-2300+\log\pi_h.
$$

The reference history has score

$$
z_a=\log\pi_a.
$$

### Theorem 54.1 — Clipped Relative Posterior Score Bound

$$
\widetilde z_h-z_a<-2300+2098\log2.
$$

### Proof

Subtract the reference score:

$$
\widetilde z_h-z_a=-2300+\log\frac{\pi_h}{\pi_a}.
$$

By the prior log-ratio bound,

$$
\log\frac{\pi_h}{\pi_a}<2098\log2.
$$

Substituting proves the result.

**Q.E.D.**

### Numerical Bound

$$
-2300+2098\log2\approx-845.777215185.
$$

Consequently,

$$
\widetilde z_h-z_a<-845.
$$

### Theorem 54.2 — Individual Relative Weight Bound

$$
e^{\widetilde z_h-z_a}<\frac{\eta}{2}.
$$

**Equation (22).**

### Proof

The preceding theorem gives

$$
\widetilde z_h-z_a<-845.
$$

Also,

$$
-845<-1075\log2.
$$

Exponentiating,

$$
e^{\widetilde z_h-z_a}<e^{-1075\log2}.
$$

The right-hand side equals

$$
2^{-1075}=\frac{\eta}{2}.
$$

Therefore, the stated bound holds.

**Q.E.D.**

### Corollary 54.1 — Maximum-Centred Exponential

Let

$$
\widetilde z_\ast=\max_g\widetilde z_g.
$$

Since

$$
\widetilde z_\ast\geq z_a,
$$

we have

$$
e^{\widetilde z_h-\widetilde z_\ast}\leq e^{\widetilde z_h-z_a}<\frac{\eta}{2}.
$$

### Corollary 54.2 — Exact Posterior Coordinate Bound

The normalisation denominator
is at least one.

Consequently, the clipped exact
posterior coordinate also satisfies

$$
\widetilde p_h<\frac{\eta}{2}.
$$

The original unclipped coordinate
is no greater than its corresponding
clipped coordinate.

### Mathematical Interpretation

Even the maximum possible relative
prior advantage permitted by
finite positive binary64 input
weights cannot restore an individual
clipped likelihood contribution
to the binary64 representable
probability scale under ideal
nearest rounding.

---

## 55. Distinction Between the Two Numerical Thresholds of 2300

RBIA uses the numerical value
2300 in two mathematically
different contexts.

### Forward Attenuation Threshold

The forward operator truncates
events whose computed attenuation
exponent is at least 2300.

Its mathematical justification
depends on

$$
F^2e^{-2300}<\frac{\eta}{2}.
$$

The largest possible event
strength and signature product
is the relevant compensating
factor.

### Inference Contrast Threshold

The rational likelihood fallback
clips centred contrasts below
negative 2300.

Its mathematical justification
depends on

$$
e^{-2300+2098\log2}<\frac{\eta}{2}.
$$

The largest possible relative
historical prior advantage is
the relevant compensating
factor.

### General Sufficient Thresholds

| Numerical safeguard | Sufficient mathematical threshold |
|---|---|
| Forward attenuation truncation | Greater than \(3123\log2\) |
| Likelihood contrast clipping | Greater than \(3173\log2\) |

Numerically,

$$
3123\log2\approx2164.698644889,
$$

and

$$
3173\log2\approx2199.356003917.
$$

The implemented value of 2300
exceeds both sufficient bounds.

### Mathematical Significance

The two thresholds share a
numerical value but have different
mathematical derivations.

Forward truncation is controlled
by possible historical contribution
magnitudes.

Likelihood clipping is controlled
by possible relative historical
prior weights.

They must not be treated as the
same approximation.

---

## 56. Aggregate Posterior Perturbation From Clipping

Let the original exact posterior
weights be

$$
a_h=\pi_he^{c_h}.
$$

Let the clipped exact weights be

$$
b_h=\pi_he^{\widetilde c_h}.
$$

Because clipping raises very negative
contrasts,

$$
b_h\geq a_h.
$$

Define

$$
A=\sum_ha_h
$$

and

$$
E_c=\sum_h(b_h-a_h).
$$

The corresponding probability
distributions are

$$
p_h=\frac{a_h}{A}
$$

and

$$
\widetilde p_h=\frac{b_h}{A+E_c}.
$$

### Theorem 56.1 — General Clipping Perturbation Bound

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq\frac{E_c}{A+E_c}.
$$

### Proof

If E-c is zero, the distributions
are equal.

Otherwise define

$$
r_h=\frac{b_h-a_h}{E_c}.
$$

This is a probability distribution.

Since

$$
b_h=Ap_h+E_cr_h,
$$

we obtain

$$
\widetilde p_h=\frac{A}{A+E_c}p_h+\frac{E_c}{A+E_c}r_h.
$$

Subtract p-h:

$$
\widetilde p_h-p_h=\frac{E_c}{A+E_c}(r_h-p_h).
$$

Taking total variation,

$$
D_{\mathrm{TV}}(p,\widetilde p)=\frac{E_c}{A+E_c}D_{\mathrm{TV}}(p,r).
$$

Since total variation is at most
one,

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq\frac{E_c}{A+E_c}.
$$

**Q.E.D.**

### Theorem 56.2 — Explicit Aggregate Clipping Bound

Let r denote the number of actually
clipped supported histories.

Define

$$
\theta=e^{-2300+2098\log2}.
$$

Then

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq\frac{r\theta}{1+r\theta}.
$$

**Equation (23).**

### Proof

Choose a supported best-likelihood
history a, whose contrast is zero.

Its unnormalised exact weight is

$$
a_a=\pi_a.
$$

Hence,

$$
A\geq\pi_a.
$$

For each clipped supported history,

$$
b_h-a_h\leq\pi_he^{-2300}.
$$

Consequently,

$$
\frac{E_c}{A}\leq\sum_{h\in T}\frac{\pi_h}{\pi_a}e^{-2300},
$$

where T is the set of actually
clipped histories.

Using the prior log-ratio bound,

$$
\frac{\pi_h}{\pi_a}<e^{2098\log2}.
$$

Therefore,

$$
\frac{E_c}{A}\leq r\theta.
$$

The function

$$
v\mapsto\frac{v}{1+v}
$$

is increasing on the nonnegative
real line.

Applying Theorem 56.1 yields

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq\frac{E_c/A}{1+E_c/A}\leq\frac{r\theta}{1+r\theta}.
$$

**Q.E.D.**

### Remark 56.1 — Exact Distribution Comparison

This bound compares two exact
mathematical probability distributions:
the original distribution and the
distribution obtained after
likelihood clipping.

It does not include subsequent
rounding of the logarithmic priors,
score addition, exponentiation
or final normalisation.

### Remark 56.2 — Correct-Rounding Limitation

Even an extremely small total
variation perturbation does not
universally guarantee identical
rounded output coordinates.

The analysis quantifies clipping
error without overstating numerical
certification.

---

## 57. Stable Posterior Normalisation

Following score construction,
RBIA applies two centring
operations.

For supported histories,

$$
c_h=\ell_h-\max_g\ell_g.
$$

The combined score is

$$
z_h=c_h+\log\pi_h.
$$

Let

$$
z_\ast=\max_gz_g.
$$

The posterior is calculated as

$$
p_h=\frac{e^{z_h-z_\ast}}{\sum_ge^{z_g-z_\ast}}.
$$

### Theorem 57.1 — Normalisation Range

Every centred score satisfies

$$
z_h-z_\ast\leq0.
$$

Therefore,

$$
0\leq e^{z_h-z_\ast}\leq1.
$$

At least one exponential equals
one.

Consequently,

$$
1\leq\sum_ge^{z_g-z_\ast}\leq|S_\pi|.
$$

### Proof

The first inequality follows
from the definition of the
maximum combined score.

Exponentiation preserves ordering.

At least one supported score
attains the maximum and therefore
has a centred value of zero.

Its exponential equals one.

The sum contains at most one
unit of weight per supported
history.

The stated denominator bounds
follow.

**Q.E.D.**

### Mathematical Interpretation

The stable maximum-centred
normalisation prevents positive
exponential overflow and avoids
a mathematical zero denominator.

It does not establish that the
preceding computed scores exactly
equal their intended mathematical
values.

See

[Logarithmic Transformations and Numerical Normalisation](14-log-space.md).

---

## 58. Conditional Posterior Normalisation Rounding Bound

This section separates final
normalisation rounding from
earlier score construction errors.

Let the exact maximum-centred
weights be

$$
a_h=e^{z_h-z_\ast}.
$$

Define

$$
A=\sum_ha_h.
$$

The exact posterior is

$$
p_h=\frac{a_h}{A}.
$$

Suppose the calculated positive
weights satisfy

$$
\widehat a_h=a_h(1+\delta_h),
$$

where

$$
|\delta_h|\leq\epsilon_a<1.
$$

Assume no supported weight is
lost through underflow in this
conditional analysis.

Suppose the calculated denominator
satisfies

$$
\widehat A=\left(\sum_h\widehat a_h\right)(1+\delta_A),
$$

where

$$
|\delta_A|\leq\epsilon_A<1.
$$

Finally, assume the division
satisfies

$$
\widehat p_h=\frac{\widehat a_h}{\widehat A}(1+\delta_{p,h}),
$$

where

$$
|\delta_{p,h}|\leq u.
$$

### Theorem 58.1 — Conditional Relative Posterior Error

For every supported coordinate,

$$
\frac{(1-\epsilon_a)(1-u)}{(1+\epsilon_a)(1+\epsilon_A)}
\leq
\frac{\widehat p_h}{p_h}
\leq
\frac{(1+\epsilon_a)(1+u)}{(1-\epsilon_a)(1-\epsilon_A)}.
$$

**Equation (24).**

### Proof

Because the exact weights are
nonnegative,

$$
(1-\epsilon_a)A\leq\sum_h\widehat a_h\leq(1+\epsilon_a)A.
$$

Combining the denominator
rounding assumption yields

$$
(1-\epsilon_a)(1-\epsilon_A)A\leq\widehat A\leq(1+\epsilon_a)(1+\epsilon_A)A.
$$

The posterior ratio is

$$
\frac{\widehat p_h}{p_h}=(1+\delta_h)\frac{A}{\widehat A}(1+\delta_{p,h}).
$$

Every factor is positive under
the stated assumptions.

Substituting their respective
lower and upper bounds establishes
the result.

**Q.E.D.**

### First-Order Interpretation

For small error bounds, the
relative posterior error is
approximately controlled by

$$
2\epsilon_a+\epsilon_A+u.
$$

### Remark 58.1 — Scope

The theorem requires independent
bounds on the exponential-weight
errors and denominator error.

It also excludes underflowed
supported weights.

Therefore, it is a conditional
numerical analysis result, not a
universal bound on the actual
RBIA implementation.

---

## 59. Posterior Sensitivity to Numerical Score Errors

Suppose the exact combined scores
are

$$
z=(z_1,\ldots,z_s)^\top.
$$

Let the computed finite scores
on the same positive support be

$$
\widehat z=z+\delta.
$$

Define

$$
p=\mathrm{softmax}(z)
$$

and

$$
q=\mathrm{softmax}(\widehat z).
$$

### Definition 59.1 — Numerical Score Error Oscillation

$$
R_\delta=\max_h\delta_h-\min_h\delta_h.
$$

### Theorem 59.1 — Global Score Error Propagation

$$
D_{\mathrm{TV}}(p,q)\leq\tanh\left(\frac{R_\delta}{4}\right).
$$

**Equation (25).**

### Proof

The exact posterior reweighting
identity gives

$$
q_h=\frac{p_he^{\delta_h}}{\sum_gp_ge^{\delta_g}}.
$$

The positive reweighting factors
range between

$$
e^{\min_h\delta_h}
$$

and

$$
e^{\max_h\delta_h}.
$$

The sharp multiplicative
reweighting bound established in
proofs 11 and 14 therefore gives

$$
D_{\mathrm{TV}}(p,q)\leq\frac{e^{R_\delta/2}-1}{e^{R_\delta/2}+1}.
$$

Recognising the hyperbolic tangent
identity,

$$
D_{\mathrm{TV}}(p,q)\leq\tanh(R_\delta/4).
$$

**Q.E.D.**

### Corollary 59.1 — Uniform Absolute Score Error

If

$$
|\delta_h|\leq\epsilon
$$

for every supported history, then

$$
R_\delta\leq2\epsilon.
$$

Consequently,

$$
D_{\mathrm{TV}}(p,q)\leq\tanh(\epsilon/2)\leq\frac{\epsilon}{2}.
$$

### Mathematical Interpretation

Posterior probabilities are sensitive
to differences between numerical
score errors.

A common error added equally to
every supported score does not
alter the exact softmax posterior.

The relative score geometry,
rather than absolute common
score magnitude, controls posterior
perturbation.

---

## 60. Numerical Error Propagation From Historical Mean Construction

Consider one historical mean vector
m-h and its computed approximation

$$
\widehat m_h=m_h+\Delta m_h.
$$

For a fixed observed-feature set,
define the exact standardised
residual vector

$$
r_h=\Sigma_O^{-1/2}(x_O-m_{h,O}).
$$

Define the standardised mean
error vector by

$$
e_h=\Sigma_O^{-1/2}\Delta m_{h,O}.
$$

The residual calculated using the
perturbed mean is

$$
\widetilde r_h=r_h-e_h.
$$

### Theorem 60.1 — Exact Squared-Distance Perturbation

$$
\widetilde q_h-q_h=-2r_h^\top e_h+\|e_h\|_2^2.
$$

**Equation (26).**

### Proof

The perturbed squared distance is

$$
\widetilde q_h=\|r_h-e_h\|_2^2.
$$

Expand the squared norm:

$$
\widetilde q_h=\|r_h\|_2^2-2r_h^\top e_h+\|e_h\|_2^2.
$$

Since

$$
q_h=\|r_h\|_2^2,
$$

subtracting q-h establishes the
result.

**Q.E.D.**

### Corollary 60.1 — Absolute Distance Error Bound

By the Cauchy-Schwarz inequality,

$$
|\widetilde q_h-q_h|\leq2\|r_h\|_2\|e_h\|_2+\|e_h\|_2^2.
$$

### Corollary 60.2 — Log-Likelihood Score Error Bound

Because

$$
\ell_h=-q_h/2,
$$

we obtain

$$
|\widetilde\ell_h-\ell_h|\leq\|r_h\|_2\|e_h\|_2+\frac12\|e_h\|_2^2.
$$

**Equation (27).**

### Corollary 60.3 — Coordinatewise Representation

For diagonal covariance,

$$
|\widetilde\ell_h-\ell_h|\leq\sum_{j\in O}\frac{|x_j-m_{hj}||\Delta m_{hj}|}{\sigma_j^2}+\frac12\sum_{j\in O}\frac{(\Delta m_{hj})^2}{\sigma_j^2}.
$$

### Mathematical Interpretation

The effect of a historical mean
error depends on:

- Its magnitude relative to the
  measurement standard deviation.
- The existing standardised
  residual magnitude.
- The direction of the historical
  mean perturbation.

A small absolute forward-model
error can become significant
when the measurement noise is
extremely small.

High arithmetic precision in
the forward operator must
therefore be interpreted relative
to the measurement model.

---

## 61. Observation and Noise Perturbations

Consider a scalar standardised
residual

$$
r=\frac{x-m}{\sigma}.
$$

Suppose the observation, mean
and noise are perturbed:

$$
\widetilde x=x+\Delta x,
$$

$$
\widetilde m=m+\Delta m,
$$

and

$$
\widetilde\sigma=\sigma(1+\delta_\sigma).
$$

Assume

$$
|\delta_\sigma|<1.
$$

### Theorem 61.1 — Exact Residual Perturbation

$$
\widetilde r-r=\frac{\Delta x-\Delta m}{\sigma(1+\delta_\sigma)}-\frac{r\delta_\sigma}{1+\delta_\sigma}.
$$

### Proof

Substitute the perturbed quantities:

$$
\widetilde r=\frac{x-m+\Delta x-\Delta m}{\sigma(1+\delta_\sigma)}.
$$

Separate the original residual:

$$
\widetilde r=\frac{r}{1+\delta_\sigma}+\frac{\Delta x-\Delta m}{\sigma(1+\delta_\sigma)}.
$$

Subtract r:

$$
\widetilde r-r=r\left(\frac1{1+\delta_\sigma}-1\right)+\frac{\Delta x-\Delta m}{\sigma(1+\delta_\sigma)}.
$$

The expression in parentheses
equals

$$
-\frac{\delta_\sigma}{1+\delta_\sigma}.
$$

Substitution establishes the result.

**Q.E.D.**

### Corollary 61.1 — Absolute Residual Perturbation Bound

$$
|\widetilde r-r|\leq\frac{|\Delta x|+|\Delta m|}{\sigma(1-|\delta_\sigma|)}+\frac{|r||\delta_\sigma|}{1-|\delta_\sigma|}.
$$

### Corollary 61.2 — Squared Residual Perturbation

Writing

$$
\Delta r=\widetilde r-r,
$$

we have

$$
\widetilde r^2-r^2=2r\Delta r+(\Delta r)^2.
$$

Therefore,

$$
|\widetilde r^2-r^2|\leq2|r||\Delta r|+|\Delta r|^2.
$$

### Mathematical Interpretation

Historical inference may become
sensitive to small numerical
or scientific perturbations in
observations, expected means
and measurement noise.

The rational fallback removes
selected arithmetic-rounding
errors.

It does not remove genuine
uncertainty in the supplied
parameters.

---

## 62. Propagation of Forward-Model Error Into the Posterior

Suppose each exact historical
score is

$$
z_h=\log\pi_h+\ell_h.
$$

Let the perturbed historical
means produce score errors
delta-h.

Assume all supported scores
remain finite and the prior
support is unchanged.

Suppose the mean-error bound
from Section 60 gives

$$
|\delta_h|\leq B_h,
$$

where

$$
B_h=\|r_h\|_2\|e_h\|_2+\frac12\|e_h\|_2^2.
$$

Define

$$
B=\max_hB_h.
$$

### Theorem 62.1 — Conditional Forward-to-Posterior Error Bound

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq\tanh(B/2).
$$

**Equation (28).**

### Proof

Every score perturbation satisfies

$$
|\delta_h|\leq B.
$$

Therefore,

$$
\max_h\delta_h-\min_h\delta_h\leq2B.
$$

The global softmax perturbation
theorem gives

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq\tanh\left(\frac{\mathrm{osc}(\delta)}4\right).
$$

Using the oscillation bound,

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq\tanh(B/2).
$$

**Q.E.D.**

### Corollary 62.1 — Linear Forward Error Propagation Bound

Because hyperbolic tangent is
bounded by its nonnegative
argument,

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq B/2.
$$

### Important Scope

This theorem isolates the effect
of historical mean perturbations.

Additional prior, likelihood
arithmetic, clipping and final
normalisation errors require
separate treatment.

### Mathematical Significance

The result provides a formal
connection between numerical
forward-model accuracy and
historical posterior accuracy.

It quantifies how inaccurate
expected imprint vectors can
alter the resulting historical
probability distribution.

---

## 63. Historical Decision Stability Under Numerical Error

Suppose history a possesses the
largest exact combined score,
and that this maximum is unique.

Define the exact score margin

$$
\gamma=z_a-\max_{b\neq a}z_b.
$$

Assume at least two supported
histories.

By uniqueness,

$$
\gamma>0.
$$

Suppose the computed scores are

$$
\widehat z_h=z_h+\delta_h.
$$

### Theorem 63.1 — Numerical MAP Stability

If

$$
\max_h\delta_h-\min_h\delta_h<\gamma,
$$

then history a remains the
unique maximum computed score.

### Proof

For any supported competitor b,

$$
\widehat z_a-\widehat z_b=z_a-z_b+\delta_a-\delta_b.
$$

The exact score difference
satisfies

$$
z_a-z_b\geq\gamma.
$$

The numerical perturbation
difference satisfies

$$
\delta_a-\delta_b\geq-\mathrm{osc}(\delta).
$$

Consequently,

$$
\widehat z_a-\widehat z_b\geq\gamma-\mathrm{osc}(\delta).
$$

The right-hand side is positive
under the stated condition.

Therefore, every competing score
remains strictly smaller.

**Q.E.D.**

### Corollary 63.1 — Uniform Error Condition

If every score error is bounded by

$$
|\delta_h|\leq\epsilon,
$$

a sufficient condition for
preserving the unique MAP
history is

$$
2\epsilon<\gamma.
$$

### Remark 63.1 — Rounded Probability Decisions

The theorem preserves the
maximum of the computed scores.

If a decision is subsequently
made from rounded probabilities,
final normalisation or output
rounding can still introduce
a represented tie.

### Mathematical Interpretation

Numerical probability accuracy
and historical decision robustness
are related but distinct.

A small numerical error can
change the selected history
when the exact historical
score margin is sufficiently
small.

---

## 64. Exact Versus Represented Historical Identifiability

Suppose two mathematical expected
feature vectors are distinct:

$$
m_a\neq m_b.
$$

Their final binary64 representations
may nevertheless coincide:

$$
\widehat m_a=\widehat m_b.
$$

### Proposition 64.1 — Numerical Collapse of Distinct Means

Under a shared Gaussian covariance,
equal represented historical means
produce equal represented-input
conditional Gaussian laws.

### Proof

The Gaussian conditional law
is determined by its mean and
covariance.

If the two represented means
are equal and their covariance
is shared, both represented-input
conditional distributions
have the same parameters.

They therefore define the
same conditional Gaussian law.

**Q.E.D.**

### Corollary 64.1 — Represented Likelihood Equivalence

For every finite observation,

$$
\widehat L_a(x)=\widehat L_b(x)
$$

when both likelihoods are
interpreted as the exact laws
associated with those equal
represented means.

### Corollary 64.2 — Prior Odds Preservation

For supported histories,

$$
\frac{p_a(x)}{p_b(x)}=\frac{\pi_a}{\pi_b}.
$$

### Remark 64.1 — Diagnostic Scope

The `equivalent_histories` diagnostic
in RBIA examines exact equality
of stored float64 mean vectors
over the selected features.

It does not independently determine
whether higher-precision mathematical
forward means were distinct before
conversion.

### Mathematical Interpretation

Numerical representation can
introduce observational equivalence
that was absent from an ideal
higher-precision forward model.

Once two mean vectors have
collapsed into the same represented
values, posterior arithmetic on
those stored values cannot
reconstruct the lost distinction.

This is a numerical limitation
separate from intrinsic physical
non-identifiability.

---

## 65. Numerical Simulation Arithmetic

The ideal synthetic measurement
equation is

$$
x=m+\sigma z,
$$

where z is a standard Gaussian
draw in the mathematical model.

The implementation evaluates
the corresponding expression
on represented numerical values.

Ordinary simulation uses

$$
\widehat e=\mathrm{fl}(\sigma z)
$$

followed by

$$
\widehat x=\mathrm{fl}(m+\widehat e).
$$

### Theorem 65.1 — Conditional Simulation Error Decomposition

Assume the multiplication and
addition satisfy the ordinary
relative-error model:

$$
\widehat e=\sigma z(1+\delta_1)
$$

and

$$
\widehat x=(m+\widehat e)(1+\delta_2),
$$

where

$$
|\delta_1|,|\delta_2|\leq u.
$$

Then

$$
\widehat x-x=\sigma z\delta_1+x\delta_2+\sigma z\delta_1\delta_2.
$$

**Equation (29).**

### Proof

Substitute the calculated noise
contribution:

$$
\widehat x=[m+\sigma z(1+\delta_1)](1+\delta_2).
$$

Recognise the exact measurement:

$$
x=m+\sigma z.
$$

Then

$$
\widehat x=(x+\sigma z\delta_1)(1+\delta_2).
$$

Expand:

$$
\widehat x=x+\sigma z\delta_1+x\delta_2+\sigma z\delta_1\delta_2.
$$

Subtract x.

**Q.E.D.**

### Corollary 65.1 — Conditional Absolute Error Bound

$$
|\widehat x-x|\leq u|\sigma z|+u|x|+u^2|\sigma z|.
$$

### Corollary 65.2 — Conditional Relative Error Bound

For a nonzero exact measurement,

$$
\frac{|\widehat x-x|}{|x|}\leq u+(u+u^2)\frac{|\sigma z|}{|x|}.
$$

### Mathematical Interpretation

When the selected historical mean
and the noise contribution nearly
cancel, the final measurement
can be small compared with the
contributing terms.

The relative numerical error can
then become large despite small
rounding errors in individual
operations.

---

## 66. Simulation Cancellation Detection

The simulation implementation
constructs a numerical scale

$$
A=\max\{|m|,|\widehat e|\}.
$$

It selects a generated entry
for difficult-case recalculation
when its represented result is
nonfinite or when

$$
A>0
$$

and

$$
|\widehat x|<10^{-6}A.
$$

**Equation (30).**

### Mathematical Interpretation

The criterion identifies a final
measurement whose magnitude is
small relative to the largest
contributing term.

### Proposition 66.1 — Exact Conditioning Motivation

Consider an exact nonzero
measurement

$$
x=m+e.
$$

Define

$$
A_{\mathrm{exact}}=\max\{|m|,|e|\}.
$$

If

$$
|x|<10^{-6}A_{\mathrm{exact}},
$$

then the corresponding
two-term summation condition
number satisfies

$$
\kappa_{\mathrm{sum}}>10^6.
$$

### Proof

The condition number is

$$
\kappa_{\mathrm{sum}}=\frac{|m|+|e|}{|x|}.
$$

Since

$$
|m|+|e|\geq A_{\mathrm{exact}},
$$

we obtain

$$
\kappa_{\mathrm{sum}}\geq\frac{A_{\mathrm{exact}}}{|x|}.
$$

The cancellation condition implies

$$
\frac{A_{\mathrm{exact}}}{|x|}>10^6.
$$

Therefore,

$$
\kappa_{\mathrm{sum}}>10^6.
$$

**Q.E.D.**

### Scope

The implementation uses represented
quantities rather than the exact
quantities appearing in the
proposition.

Its threshold is a practical
screening rule.

It is not a complete certificate
of ordinary simulation accuracy.

---

## 67. Simulation Underflow Detection

The implementation also detects
selected near-zero calculations.

Let

$$
\tau=2^{-1022}
$$

denote the smallest positive normal
binary64 value.

A simulated entry is additionally
selected for rational recalculation
when the following conditions
hold simultaneously:

$$
|\widehat e|<\tau,
$$

$$
z\neq0,
$$

and

$$
|\widehat x|<\tau.
$$

### Numerical Motivation

A nonzero represented Gaussian
draw multiplied by a small
positive noise standard deviation
may produce a subnormal
contribution or round to zero.

If the resulting observation is
also near zero, the intermediate
underflow error may be significant
relative to the complete
measurement.

The rational fallback recalculates
the complete represented-input
expression before final conversion.

### Remark 67.1 — Selective Detection

This screening condition does not
classify every possible numerical
underflow as difficult.

It specifically targets the
implemented combination of
small noise contribution,
nonzero draw and small resulting
measurement.

---

## 68. Exact Rational Simulation Fallback

For a selected difficult measurement,
RBIA converts the represented
historical mean, noise standard
deviation and Gaussian draw into
exact rational quantities.

The fallback evaluates

$$
x_{\mathrm{rat}}=m_{\mathrm{rat}}+\sigma_{\mathrm{rat}}z_{\mathrm{rat}}.
$$

**Equation (31).**

### Theorem 68.1 — Exact Represented-Input Simulation Expression

For finite represented inputs,
the rational arithmetic expression
equals their exact real-arithmetic
sum and product.

### Proof

Every represented input is a
finite rational number.

The product of the represented
noise standard deviation and
Gaussian draw is rational.

Adding the represented historical
mean produces another rational
number.

Exact rational arithmetic
evaluates these operations
without intermediate floating-point
rounding.

Therefore, the rational result
equals the exact expression
evaluated on the represented
inputs.

**Q.E.D.**

### Corollary 68.1 — Removal of Intermediate Rounding

The selected fallback does not
require the intermediate noise
product to be representable
as binary64.

Only the final conversion of the
complete rational measurement
must produce an accepted finite
binary64 output.

### Remark 68.1 — Final Conversion

The exact rational result is
converted back to a floating-point
value.

This conversion can introduce
rounding.

The implementation converts an
overflow during this final
rational-to-float conversion
into a `FloatingPointError`.

### Remark 68.2 — Ideal Gaussian Draw

The rational fallback preserves
the represented pseudorandom
Gaussian draw.

It does not recover an ideal
infinite-precision continuous
Gaussian random variable.

### Remark 68.3 — Numerical Scope

The exactness guarantee concerns
the represented-input rational
expression.

It does not imply that the
complete simulation procedure
is an exact continuous Gaussian
sampler.

---

## 69. Worked Simulation Intermediate Overflow Example

Consider represented quantities
whose conceptual magnitudes are

$$
m=-10^{308},
$$

$$
\sigma=10^{308},
$$

and

$$
z=2.
$$

The exact expression on these
represented inputs is

$$
x=m+\sigma z.
$$

Because the represented mean is
the negative of the represented
noise magnitude,

$$
x=\sigma.
$$

Thus the final mathematical
measurement is representable.

However, the intermediate
product

$$
\sigma z
$$

has magnitude approximately

$$
2\times10^{308},
$$

which exceeds the ordinary
binary64 finite range.

A direct multiplication can
overflow before the subsequent
cancellation occurs.

### Rational Recovery

The rational fallback evaluates
the complete expression

$$
-\sigma+2\sigma=\sigma
$$

before conversion into binary64.

The final result is finite
and representable.

### Mathematical Interpretation

Intermediate overflow does not
necessarily imply overflow of the
complete mathematical expression.

The rational fallback can recover
selected cases where an ordinary
two-operation calculation fails.

---

## 70. Input Representation and Numerical Validation

The numerical implementation
cannot recover precision lost
before receiving its inputs.

RBIA therefore performs several
validation operations intended
to prevent silent coercion of
unsupported or nonrepresentable
numeric values.

These include checks concerning:

- Real numerical input types.
- Invalid Boolean, complex and
  unsupported object values.
- Infinite values.
- Explicit missing observations.
- Masked-array rejection.
- Integer representability.
- Extended-precision floating-point
  conversion.
- Shape and dimensional consistency.
- Nonnegative historical parameters.
- Positive measurement standard
  deviations.

### Mathematical Example — Integer Representation

Binary64 possesses 53 significant
binary digits.

Every integer with magnitude
at most

$$
2^{53}
$$

is exactly representable.

However, not every larger integer
is representable.

For example,

$$
2^{53}+1
$$

lies between adjacent representable
binary64 values.

### Proposition 70.1 — Irrecoverable Coercion Loss

Suppose two distinct original
input values are converted into
the same represented binary64
value.

A later deterministic computation
using only that represented value
cannot distinguish which original
value was supplied.

### Proof

Both original inputs produce
the same numerical representation.

Every subsequent deterministic
operation receives the same
represented value in either case.

Consequently, the subsequent
calculation is identical unless
additional original-input information
has been retained.

**Q.E.D.**

### Remark 70.1 — Validation Scope

RBIA attempts to detect specified
nonrepresentable inputs before or
during conversion.

It cannot universally detect
information lost by previous
calculations outside the library.

---

## 71. Numerical Reproducibility and Arithmetic Order

Exact real addition is associative:

$$
(a+b)+c=a+(b+c).
$$

Floating-point addition is not
generally associative:

$$
\mathrm{fl}(\mathrm{fl}(a+b)+c)\neq\mathrm{fl}(a+\mathrm{fl}(b+c)).
$$

### Example

Consider the represented values

$$
a=10^{16},\qquad b=-10^{16},\qquad c=1.
$$

One evaluation order gives

$$
(a+b)+c=1.
$$

Another floating-point evaluation
order may first round

$$
b+c
$$

back to b.

It then produces

$$
a+(b+c)=0
$$

in the represented arithmetic.

### Mathematical Interpretation

Equivalent mathematical expressions
can produce different numerical
results because their evaluation
orders introduce different
rounding operations.

### RBIA Consequences

Exact mathematical invariance
under feature or history
permutation does not imply
unrestricted bitwise invariance
of every floating-point reduction.

The implementation's existing
permutation tests examine selected
cases within appropriate numerical
tolerances.

The mathematical invariance
properties are developed further in

[Mathematical Invariance and Computational Complexity](16-complexity.md).

---

## 72. Combined Numerical Error Decomposition

The complete inference pipeline
may be represented conceptually
as

$$
\theta\longrightarrow M\longrightarrow z\longrightarrow p,
$$

where theta denotes historical
forward-model parameters, M
denotes the candidate mean
matrix, z denotes logarithmic
scores and p denotes the
posterior.

The numerical implementation
produces corresponding
approximations.

Define the following intermediate
exact mathematical distributions:

- p-zero: posterior using the ideal
  mathematical inputs.
- p-one: posterior using validated
  represented historical parameters.
- p-two: posterior using the computed
  historical mean matrix.
- p-three: posterior after the explicit
  likelihood clipping approximation.
- p-four: exact softmax of the final
  computed logarithmic scores.

Let p-hat denote the actual
numerically represented posterior
output.

### Theorem 72.1 — Decomposition of Posterior Discrepancy

If all intermediate distributions
and the final comparison output
are valid probability distributions,
then

$$
D_{\mathrm{TV}}(p_0,\widehat p)\leq\sum_{i=0}^{3}D_{\mathrm{TV}}(p_i,p_{i+1})+D_{\mathrm{TV}}(p_4,\widehat p).
$$

**Equation (32).**

### Proof

Repeated application of the total
variation triangle inequality gives

$$
D_{\mathrm{TV}}(p_0,\widehat p)\leq D_{\mathrm{TV}}(p_0,p_1)+D_{\mathrm{TV}}(p_1,\widehat p).
$$

Apply the same inequality to the
remaining discrepancy, inserting
each intermediate distribution.

Continuing through p-four
establishes the stated finite
sum bound.

**Q.E.D.**

### Mathematical Interpretation

The total discrepancy can be
separated into contributions from:

1. Initial input representation.
2. Numerical forward construction.
3. Explicit likelihood clipping.
4. Numerical logarithmic score construction.
5. Final numerical posterior normalisation.

### Remark 72.1 — Output Normalisation

A represented posterior row may
sum to one only within ordinary
floating-point precision.

If it is not exactly normalised,
the half-L1 discrepancy can still
be calculated.

Its strict total variation
probability-metric interpretation
requires valid normalisation.

### Remark 72.2 — No Automatic Numerical Certificate

RBIA v0.1.3 does not return certified
individual values for all the
error terms in this decomposition.

The result establishes an
analytical framework for evaluating
and bounding complete numerical
error.

---

## 73. Correct Rounding Through Certified Intervals

A universal correct-rounding
guarantee requires stronger
information than a fixed working
precision or a small estimated
rounding error.

Suppose a numerical procedure
constructs a certified interval

$$
L\leq x\leq U
$$

containing the exact mathematical
quantity x.

### Theorem 73.1 — Sufficient Correct-Rounding Certificate

If

$$
\mathrm{RN}(L)=\mathrm{RN}(U)=y,
$$

then

$$
\mathrm{RN}(x)=y.
$$

### Proof

Nearest rounding is a monotone
operation over ordered real values,
with a consistently defined
rounding rule at boundaries.

Because

$$
L\leq x\leq U,
$$

we have

$$
\mathrm{RN}(L)\leq\mathrm{RN}(x)\leq\mathrm{RN}(U).
$$

Both endpoint rounded values equal y.

Consequently,

$$
y\leq\mathrm{RN}(x)\leq y.
$$

Therefore,

$$
\mathrm{RN}(x)=y.
$$

**Q.E.D.**

### Potential Numerical Extension

A certified arbitrary-precision
forward implementation could:

1. Construct rigorous lower and upper
   bounds for every relevant operation.
2. Propagate those bounds through
   attenuation and superposition.
3. Refine working precision when the
   enclosing interval crosses a
   binary64 rounding boundary.
4. Return a correctly rounded result
   only after a sufficient certificate
   has been established.

Such a procedure also requires
appropriate treatment of exact
rounding-boundary cases.

### Implementation Status

RBIA v0.1.3 does not implement
this general interval-certification
procedure.

Its adaptive Decimal and rational
arithmetic safeguards substantially
address selected numerical
difficulties without constituting
a complete interval proof system.

---

## 74. Existing Numerical Verification Coverage

The relevant implementation and
verification files include:

- [Forward model](../../src/rbia/models.py)
- [Historical inference](../../src/rbia/inference.py)
- [Numerical input validation](../../src/rbia/_validation.py)
- [Generative simulation](../../src/rbia/simulation.py)
- [Forward-model tests](../../tests/test_models.py)
- [Inference tests](../../tests/test_inference.py)
- [Simulation tests](../../tests/test_simulation.py)
- [Numerical audit](../../benchmarks/numerical_audit.py)

The existing forward-model tests
include the following mathematical
and numerical cases.

### 74.1 — Multi-Event Exponential Calculation

`test_exponential_multi_event`

Checks signed event superposition
against an analytically constructed
forward-model example.

### 74.2 — Zero and Extreme Decay

`test_zero_decay_and_extreme_decay`

Checks persistent imprints at
zero decay and negligible
contributions under extreme
attenuation.

### 74.3 — Large Strength With Small Attenuation

`test_log_domain_strength`

Checks a case where the attenuation
factor alone underflows in
binary64 but its product with
a large event strength remains
representable.

### 74.4 — Large Signed Signature With Small Attenuation

`test_decay_before_large_signature_does_not_underflow`

Checks that premature underflow
does not erase a representable
negative historical contribution.

### 74.5 — Nonrepresentable Final Mean

`test_overflow`

Checks rejection of a final mean
outside the supported finite
binary64 range.

The inference tests additionally
include:

### 74.6 — Extreme Likelihoods and Prior Weights

`test_extreme_likelihoods_and_weights`

Examines numerical posterior
behaviour under extremely unequal
prior weights and large
observations.

### 74.7 — Preservation of Nearby Candidate Odds

`test_distant_anchor_does_not_erase_close_candidate_odds`

Checks that an extremely distant
history does not erase relative
likelihood information between
closer historical candidates.

### 74.8 — Evidence Overcoming Extreme Prior Disadvantage

`test_large_prior_ratio_can_be_overcome`

Checks the importance of retaining
finite logarithmic prior weights
when their represented linear
probabilities underflow.

### 74.9 — Extreme Residual Overflow

`test_numerical_overflow_is_not_silent`

Checks posterior inference in a
case containing extremely large
historical mean differences.

### 74.10 — Missing Extreme Features

`test_unobserved_extreme_features_do_not_overflow`

Checks that extreme unavailable
feature coordinates do not
contaminate the posterior
calculation.

### 74.11 — Single Supported History

`test_single_supported_history`

Checks deterministic posterior
recovery when only one historical
hypothesis has positive prior
weight.

### 74.12 — Strict Floating-Point Error Settings

`test_strict_numpy_error_settings`

Checks selected numerical cases
under strict NumPy arithmetic
error handling.

### 74.13 — Ill-Conditioned Near-Tie Resolution

`test_ill_conditioned_near_tie_is_resolved`

Checks a case where enormous
Gaussian squared distances differ
by a small but significant exact
quantity.

### Verification Scope

These tests provide specific
evidence of implemented behaviour.

They do not exhaust the complete
space of possible binary64
parameter combinations.

Mathematical proofs, numerical
bounds, adversarial examples and
software verification tests
provide complementary evidence.

---

## 75. Recommended Numerical Verification Methodology

A comprehensive numerical assessment
of a historical inference engine
should consider multiple independent
forms of verification.

### 75.1 — Analytical Reference Cases

Construct models with independently
derivable posterior probabilities
and historical forward means.

Compare the implementation against
those mathematical values.

### 75.2 — High-Precision Reference Calculations

Evaluate selected difficult cases
using substantially higher
precision or certified arithmetic.

Compare the resulting numerical
outputs against the ordinary
implementation.

### 75.3 — Adversarial Cancellation Cases

Construct large signed event
contributions whose final sums
are small.

Examine whether the implementation
preserves meaningful residual
quantities.

### 75.4 — Intermediate Overflow Cases

Construct examples where
intermediate products exceed
binary64 range but final results
remain representable.

### 75.5 — Intermediate Underflow Cases

Construct examples where a small
attenuation factor or noise
product underflows individually
but contributes meaningfully to
the final expression.

### 75.6 — Prior Support Extremes

Test prior weights spanning
normal and subnormal binary64
magnitudes.

Distinguish exact zero weights
from positive weights whose
normalised linear representations
underflow.

### 75.7 — Near-Tie Historical Comparisons

Construct candidate likelihood
differences below ordinary
score-resolution scales.

Assess probability error and
historical ranking stability
separately.

### 75.8 — Rounding Boundary Cases

Examine exact reference values
near binary64 rounding midpoints.

These cases are particularly
important when claiming
correct rounding.

### 75.9 — Numerical Permutation Tests

Reorder features, histories and
observation batches consistently.

Assess mathematical correspondence
and numerical discrepancies.

### 75.10 — Error Metrics

Useful comparison metrics include

$$
E_{\mathrm{abs}}=|\widehat x-x|,
$$

$$
E_{\mathrm{rel}}=\frac{|\widehat x-x|}{|x|},
$$

where x is nonzero, and

$$
D_{\mathrm{TV}}(p,\widehat p)=\frac12\sum_h|p_h-\widehat p_h|,
$$

when both arrays are valid
probability distributions.

Numerical ranking changes and
violations of exact support
should also be examined.

### Remark 75.1 — Verification Versus Scientific Validation

These procedures evaluate
numerical reliability under
specified mathematical inputs.

They do not independently
establish the external scientific
validity of the historical model.

---

## 76. Numerical Safeguard Implementation Status

| Numerical operation or property | Status in RBIA v0.1.3 |
|---|---|
| Validated float64 numerical inputs | Implemented |
| Exact Decimal conversion of represented floats | Implemented |
| Isolated Decimal working context | Implemented |
| 80-digit forward working precision | Implemented |
| Severe cancellation screening | Implemented |
| 1100-digit forward precision escalation | Implemented |
| Repeated arbitrary precision escalation | Not implemented |
| Exponential attenuation truncation at 2300 | Implemented |
| Finite final mean validation | Implemented |
| Logarithmic prior normalisation | Implemented |
| Binary mantissa-exponent prior decomposition | Implemented |
| Common-feature omission | Implemented |
| Missing-feature omission | Implemented |
| Ordinary vectorised Gaussian likelihoods | Implemented |
| Difficult-row score threshold of -2048 | Implemented |
| Nonfinite-score detection | Implemented |
| Exact rational squared distances | Implemented for selected rows |
| Exact rational relative likelihood contrasts | Implemented for selected rows |
| Likelihood contrast clipping at -2300 | Implemented |
| Stable maximum-centred posterior normalisation | Implemented |
| Simulation cancellation screening | Implemented |
| Selected simulation underflow detection | Implemented |
| Exact rational simulation expression | Implemented for selected entries |
| Certified interval arithmetic | Not implemented |
| Universal forward error certificate | Not established |
| Universal posterior error certificate | Not established |
| Universal correctly rounded output | Not established |
| Exact continuous Gaussian simulation | Not achievable through finite ordinary numerical representation |

The distinction between implemented
safeguards and derived mathematical
bounds must be maintained.

---

## 77. Numerical Boundary Conditions

| Numerical condition | Mathematical or computational consequence |
|---|---|
| Exact zero prior weight | Historical exclusion through negative-infinity log prior |
| Positive prior below linear probability resolution | Logarithmic prior may remain finite |
| Exact posterior smaller than half the smallest subnormal | Ideal direct nearest rounding produces zero |
| Exact posterior sufficiently close to one | Ideal direct nearest rounding may produce one |
| Normal representable arithmetic | Conventional relative rounding model may apply |
| Subnormal arithmetic | Absolute error bounds become important |
| Intermediate overflow | Final exact expression may nevertheless be representable |
| Intermediate underflow | Final complete contribution may nevertheless be representable |
| Opposing large historical contributions | Severe forward-model cancellation may occur |
| Forward cancellation criterion satisfied | Entire historical row is recalculated at 1100 digits |
| Exact attenuation exponent at least 2300 | Individual discarded contribution lies below the ideal zero-rounding scale |
| Rounded attenuation exponent crosses threshold | Actual truncation set may differ from exact truncation set |
| Large or nonfinite supported Gaussian scores | Rational likelihood fallback is selected |
| Ordinary-scale near-tie | Meaningful likelihood difference may still be rounded away |
| Exact rational likelihood calculation | Represented-input distances are evaluated without intermediate floating-point rounding |
| Rational likelihood contrast below -2300 | Contrast is clipped before binary64 conversion |
| Selected simulation cancellation or underflow | Complete measurement expression is recalculated rationally |
| Final nonrepresentable output | Numerical failure may be raised |
| Distinct ideal means with equal float64 representations | Numerical observational equivalence may arise |
| Small exact historical score margin | Numerical errors may change ranking or produce ties |
| Exact output near a rounding boundary | Very small numerical errors can change the rounded result |
| Certified interval rounds identically at both endpoints | Sufficient condition for correct rounding |

These consequences depend on
the stated mathematical and
implementation conditions.

---

## 78. Summary of Principal Mathematical Results

### 78.1 — Maximum Binary64 Value

$$
F=(2-2^{-52})2^{1023}<2^{1024}.
$$

### 78.2 — Minimum Positive Normal Value

$$
\tau=2^{-1022}.
$$

### 78.3 — Minimum Positive Subnormal Value

$$
\eta=2^{-1074}.
$$

### 78.4 — Binary64 Unit Roundoff

$$
u=2^{-53}.
$$

### 78.5 — Conventional Floating-Point Error Model

$$
\mathrm{fl}(x\circ y)=(x\circ y)(1+\delta),\qquad|\delta|\leq u.
$$

This identity requires its
normal-arithmetic assumptions.

### 78.6 — Accumulated Rounding Factor

$$
\gamma_n=\frac{nu}{1-nu}.
$$

### 78.7 — Conditional Sequential Summation Error

$$
|\widehat v-v|\leq\gamma_{n-1}\sum_i|a_i|.
$$

### 78.8 — Summation Condition Number

$$
\kappa_{\mathrm{sum}}=\frac{\sum_i|a_i|}{|\sum_ia_i|}.
$$

### 78.9 — Conditional Relative Summation Error

$$
\frac{|\widehat v-v|}{|v|}\leq\gamma_{n-1}\kappa_{\mathrm{sum}}.
$$

### 78.10 — Exact Forward Historical Mean

$$
m_{hj}=b_j+\sum_es_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

### 78.11 — Historical Contribution Magnitude Bound

$$
|s_{he}a_{ej}e^{-\lambda_et_{he}}|\leq F^2.
$$

### 78.12 — Attenuation Exponent Perturbation

$$
\frac{g(d+\Delta d)}{g(d)}=e^{-\Delta d}.
$$

### 78.13 — Decimal Unit Roundoff

$$
u_P=\frac12\,10^{1-P}.
$$

### 78.14 — Implemented Adaptive Precision Criterion

$$
\widehat A_{\max}>0,\qquad|\widehat v|\leq10^{-40}\widehat A_{\max}.
$$

### 78.15 — Individual Contribution Dynamic Range

$$
\frac{F^2}{\eta}<2^{3122}.
$$

### 78.16 — Forward Attenuation Truncation Bound

$$
|g|\leq F^2e^{-2300}<\frac{\eta}{2}.
$$

This bound assumes the exact
attenuation exponent is at
least 2300.

### 78.17 — General Sufficient Forward Threshold

$$
T>3123\log2.
$$

### 78.18 — Aggregate Forward Truncation Error

$$
|E_T|\leq rF^2e^{-2300}.
$$

### 78.19 — Rounded Attenuation Product Bound

Under the stated relative-error
model,

$$
\widehat d\geq2300\implies d\geq\frac{2300}{1+u_P}.
$$

### 78.20 — Gaussian Squared Residual Distance

$$
q_h=\sum_{j\in O'}\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
$$

### 78.21 — Conditional Ordinary Distance Error

$$
|\widehat q-q|\leq\gamma_{d+4}q.
$$

This assumes the stated operation
and sequential summation model.

### 78.22 — Gaussian Contrast Condition Number

$$
\kappa_{\mathrm{contrast}}=\frac{q_a+q_b}{|q_b-q_a|}.
$$

### 78.23 — Exact Rational Likelihood Contrast

$$
c_h^{\mathrm{rat}}=\frac{q_\ast^{\mathrm{rat}}-q_h^{\mathrm{rat}}}{2}.
$$

### 78.24 — Binary64 Prior Log-Ratio Bound

$$
\left|\log\frac{w_a}{w_b}\right|<2098\log2<1455.
$$

### 78.25 — Implemented Rational Contrast Clipping

$$
\widetilde c_h=\max\{-2300,c_h^{\mathrm{rat}}\}.
$$

### 78.26 — Individual Clipped Weight Bound

$$
e^{-2300+2098\log2}<\frac{\eta}{2}.
$$

### 78.27 — General Sufficient Contrast Threshold

$$
T>3173\log2.
$$

### 78.28 — Aggregate Clipping Perturbation

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq\frac{r\theta}{1+r\theta},
$$

where

$$
\theta=e^{-2300+2098\log2}.
$$

### 78.29 — Stable Posterior Normalisation

$$
p_h=\frac{e^{z_h-z_\ast}}{\sum_ge^{z_g-z_\ast}}.
$$

### 78.30 — Softmax Score Error Propagation

$$
D_{\mathrm{TV}}(p,q)\leq\tanh\left(\frac{\mathrm{osc}(\delta)}4\right).
$$

### 78.31 — Historical Mean Error Propagation

$$
\widetilde q_h-q_h=-2r_h^\top e_h+\|e_h\|_2^2.
$$

### 78.32 — Historical Mean to Score Error Bound

$$
|\widetilde\ell_h-\ell_h|\leq\|r_h\|_2\|e_h\|_2+\frac12\|e_h\|_2^2.
$$

### 78.33 — Forward-to-Posterior Error Bound

For the stated fixed-support
mean perturbation assumptions,

$$
D_{\mathrm{TV}}(p,\widetilde p)\leq\tanh(B/2).
$$

### 78.34 — Numerical MAP Stability Condition

For a unique original score maximum,

$$
\mathrm{osc}(\delta)<\gamma
$$

preserves that maximum.

### 78.35 — Simulation Arithmetic Error

$$
\widehat x-x=\sigma z\delta_1+x\delta_2+\sigma z\delta_1\delta_2.
$$

### 78.36 — Exact Rational Simulation Expression

$$
x_{\mathrm{rat}}=m_{\mathrm{rat}}+\sigma_{\mathrm{rat}}z_{\mathrm{rat}}.
$$

### 78.37 — Sufficient Correct-Rounding Certificate

If

$$
L\leq x\leq U
$$

and

$$
\mathrm{RN}(L)=\mathrm{RN}(U),
$$

then the common rounded endpoint
value is the correctly rounded
representation of x.

These results establish a coherent
mathematical framework for
interpreting RBIA's numerical
safeguards, their motivations
and their limitations.

---

## 79. Mathematical and Computational Limitations

The numerical analysis does not
establish:

- That every accepted input preserves
  its original external mathematical
  value.
- That every historical forward mean
  is correctly rounded.
- That Decimal arithmetic is exact
  for every transcendental expression.
- That 80 digits are sufficient for
  every ordinary forward-model case.
- That 1100 digits are sufficient for
  every possible cancelling expression.
- That the cancellation heuristic
  detects every inaccurate forward
  result.
- That the second precision evaluation
  provides a certified error interval.
- That the attenuation threshold
  comparison is performed on the
  exact unrounded real product.
- That individually negligible
  discarded contributions always
  produce identical rounded final sums.
- That every ordinary Gaussian
  residual calculation is exact.
- That every meaningful likelihood
  contrast is preserved without
  rational fallback.
- That the negative 2048 screening
  threshold detects every difficult
  near-tie.
- That likelihood contrast clipping
  is an exact mathematical invariance.
- That exact rational distances make
  the complete posterior calculation
  exact.
- That every positive mathematical
  posterior remains representable.
- That a displayed probability of
  zero implies exact exclusion.
- That a displayed probability of
  one implies unconditional historical
  certainty.
- That every computed historical
  ranking is numerically robust.
- That numerical equality of stored
  historical means establishes physical
  equivalence of the original
  configurations.
- That every simulated measurement
  is correctly rounded.
- That finite pseudorandom arithmetic
  produces an exact continuous
  Gaussian distribution.
- That numerical results are bitwise
  identical across every computing
  environment.
- That the implementation supplies
  a universal certified numerical
  error bound.
- That mathematical or numerical
  correctness establishes historical
  causation.
- That the candidate historical space
  is scientifically complete.
- That numerical precision independently
  establishes empirical validity.

These limitations are consistent
with the intended scope of the
current implementation.

RBIA uses targeted numerical
safeguards rather than claiming
a universal arbitrary-precision
or interval-certified inference
engine.

---

## 80. Conclusion

Reverse Bayesian Imprinting Analysis
combines a mathematically specified
historical forward model with
Gaussian Bayesian inversion.

The forward construction is

$$
m_{hj}=b_j+\sum_es_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

The implementation evaluates this
expression using Decimal arithmetic,
initially at 80 significant digits.

When the computed cancellation
criterion

$$
|\widehat v|\leq10^{-40}\widehat A_{\max}
$$

is satisfied for a nonzero
contributing scale, the affected
historical row is recalculated
using 1100 significant digits.

The wide working exponent range
mitigates premature intermediate
overflow and underflow.

The increased precision mitigates
severe signed historical
cancellation.

The forward attenuation threshold
is supported by the mathematical
bound

$$
F^2e^{-2300}<\frac{\eta}{2}.
$$

Selected extreme Gaussian likelihood
calculations are evaluated using
exact rational arithmetic on
represented numerical inputs.

The resulting rational relative
contrast is

$$
c_h^{\mathrm{rat}}=\frac{q_\ast^{\mathrm{rat}}-q_h^{\mathrm{rat}}}{2}.
$$

Before binary64 conversion, the
implementation applies

$$
\widetilde c_h=\max\{-2300,c_h^{\mathrm{rat}}\}.
$$

Its mathematical magnitude
justification follows from the
maximum finite binary64 prior
log-ratio:

$$
\left|\log\frac{w_a}{w_b}\right|<2098\log2.
$$

Even the greatest permitted
relative prior advantage cannot
restore an individually clipped
relative likelihood weight to
the ordinary binary64 probability
scale under ideal nearest rounding.

The final probability transformation
uses stable logarithmic normalisation:

$$
p_h=\frac{e^{z_h-z_\ast}}{\sum_ge^{z_g-z_\ast}}.
$$

The sensitivity of this transformation
to bounded relative score errors
is characterised by

$$
D_{\mathrm{TV}}(p,q)\leq\tanh\left(\frac{\mathrm{osc}(\delta)}4\right).
$$

The numerical analysis additionally
establishes how errors in the
historical forward means propagate
into Gaussian likelihood scores
and posterior probabilities.

Selected difficult synthetic
measurement calculations are
also recalculated using exact
rational arithmetic:

$$
x_{\mathrm{rat}}=m_{\mathrm{rat}}+\sigma_{\mathrm{rat}}z_{\mathrm{rat}}.
$$

These safeguards address several
important computational difficulties:

- Extreme historical parameter magnitudes.
- Premature attenuation underflow.
- Intermediate product overflow.
- Severe signed superposition cancellation.
- Loss of meaningful likelihood contrasts.
- Extreme prior probability ratios.
- Numerical probability saturation.
- Selected simulation arithmetic failures.

Nevertheless, the implementation
remains a finite-precision numerical
system.

Its screening thresholds are
practical numerical heuristics.

Its high-precision calculations
and exact rational fallback do
not constitute a universal
correct-rounding certificate.

The essential distinction is
between:

- Exact mathematical definitions.
- Represented numerical inputs.
- Internal numerical approximation.
- Explicit truncation and clipping.
- Numerical output reliability.
- Statistical model correctness.
- Structural historical identifiability.
- External scientific validity.

Numerical safeguards can improve
the fidelity with which a
specified mathematical model
is evaluated.

They cannot independently
establish that the model
correctly describes the actual
historical system.

Established mathematical principles
from floating-point arithmetic,
numerical analysis, rational
arithmetic, perturbation theory
and probability normalisation
are applied here to the RBIA
framework.

No claim is made that these
established principles are
original discoveries of RBIA.

---

## Mathematical References

The mathematical disciplines underlying
this document include:

- IEEE floating-point arithmetic.
- Binary and decimal number representation.
- Dyadic rational arithmetic.
- Round-to-nearest error analysis.
- Absolute and relative numerical error.
- Numerical conditioning.
- Forward and backward error analysis.
- Floating-point summation.
- Cancellation analysis.
- Arbitrary-precision decimal arithmetic.
- Exact rational arithmetic.
- Exponential function approximation.
- Numerical probability representation.
- Logarithmic normalisation.
- Perturbation inequalities.
- Interval arithmetic.
- Certified correct rounding.

Suggested mathematical references:

- IEEE Standard for Floating-Point Arithmetic,
  IEEE 754-2019.

- Nicholas J. Higham,
  Accuracy and Stability of Numerical Algorithms,
  Second Edition, SIAM, 2002.

- David Goldberg,
  What Every Computer Scientist Should Know About
  Floating-Point Arithmetic,
  ACM Computing Surveys, 1991.

- Pat H. Sterbenz,
  Floating-Point Computation,
  Prentice-Hall, 1974.

- Jean-Michel Muller and collaborators,
  Handbook of Floating-Point Arithmetic,
  Second Edition, Birkhauser, 2018.

- Richard P. Brent and Paul Zimmermann,
  Modern Computer Arithmetic,
  Cambridge University Press, 2010.

- Pierre Blanchard, Desmond J. Higham and
  Nicholas J. Higham,
  Accurately Computing the Log-Sum-Exp and
  Softmax Functions,
  IMA Journal of Numerical Analysis, 2021.

- Lloyd N. Trefethen and David Bau III,
  Numerical Linear Algebra,
  SIAM, 1997.

- Stephen Boyd and Lieven Vandenberghe,
  Convex Optimization,
  Cambridge University Press, 2004.

- Ramon E. Moore, R. Baker Kearfott and
  Michael J. Cloud,
  Introduction to Interval Analysis,
  SIAM, 2009.

### Relevant Numerical Documentation

- [Python Decimal arithmetic](https://docs.python.org/3/library/decimal.html)
- [Python rational arithmetic](https://docs.python.org/3/library/fractions.html)
- [Python floating-point arithmetic tutorial](https://docs.python.org/3/tutorial/floatingpoint.html)
- [NumPy floating-point limits](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html)
- [NumPy binary decomposition](https://numpy.org/doc/stable/reference/generated/numpy.frexp.html)
- [NumPy logarithmic addition](https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html)
- [NumPy floating-point error handling](https://numpy.org/doc/stable/reference/generated/numpy.errstate.html)

---

## Relevant Source and Documentation Files

- [Forward-model implementation](../../src/rbia/models.py)
- [Historical inference implementation](../../src/rbia/inference.py)
- [Numerical validation](../../src/rbia/_validation.py)
- [Simulation implementation](../../src/rbia/simulation.py)
- [Forward-model verification tests](../../tests/test_models.py)
- [Inference verification tests](../../tests/test_inference.py)
- [Simulation verification tests](../../tests/test_simulation.py)
- [Numerical audit script](../../benchmarks/numerical_audit.py)
- [Public API](../api.md)
- [Verification report](../verification.md)
- [External empirical audit](../empirical.md)

---

## Navigation

- [Return to Mathematical Foundations — Section 15](../theory.md#15-finite-precision-numerical-analysis)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 14 — Logarithmic Transformations and Numerical Normalisation](14-log-space.md)
- [Next: 16 — Mathematical Invariance and Computational Complexity](16-complexity.md)
