
# 02 — Mathematical Foundations of Exponential Imprint Dynamics

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 2](../theory.md#2-exponential-imprint-dynamics)
- [Mathematical proof index](README.md)
- [Previous: Finite historical inverse problem](01-inverse-problem.md)
- [Next: Multi-event forward operator](03-forward-operator.md)

---

## 1. Purpose and Mathematical Scope

This document establishes the mathematical properties of the
exponential imprint law underlying the forward operator of
Reverse Bayesian Imprinting Analysis.

The mathematical treatment includes:

- First-order autonomous differential equations.
- Existence and uniqueness of solutions.
- Integrating-factor transformations.
- Separation of variables.
- Exponential attenuation.
- Continuous semigroup properties.
- Characterisation of exponential attenuation.
- Imprint half-life.
- Monotonicity and convexity.
- Asymptotic convergence.
- Differential sensitivity.
- Dimensional consistency.
- Structural parameter confounding.
- Mathematical boundary conditions.

All analytical results are established in exact real arithmetic.

The exponential decay law is a modelling assumption.
The following proofs establish its mathematical consequences,
not its universal validity as a physical law.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| e | Historical event index |
| j | Observable feature index |
| h | Candidate historical hypothesis index |
| t | Nonnegative elapsed time |
| λ | Nonnegative exponential decay rate |
| s | Nonnegative event strength |
| a | Signed event signature |
| I(t) | Remaining historical imprint at elapsed time t |
| I₀ | Initial historical imprint |
| g(t) | Exponential attenuation factor |
| τ | Characteristic decay time |
| t₁/₂ | Imprint half-life |
| E | Number of historical events |
| D | Number of observable features |

Natural logarithms are used throughout.

Elapsed times and decay rates must be expressed in compatible
units so that their product is dimensionless.

---

## 3. Fundamental Modelling Assumptions

### Assumption 3.1 — Nonnegative Elapsed Time

The elapsed time since a historical event satisfies

```math
t\in[0,\infty).
```

Negative elapsed times are outside the current RBIA
forward-model domain.

### Assumption 3.2 — Nonnegative Decay Rate

The exponential decay parameter satisfies

```math
\lambda\in[0,\infty).
```

The decay parameter is constant with respect to elapsed time.

A strictly positive decay rate represents an attenuating imprint.

A zero decay rate represents a persistent imprint.

### Assumption 3.3 — Signed Initial Imprint

Let

```math
s\in[0,\infty)
```

denote the event strength, and let

```math
a\in\mathbb R
```

denote its signed feature-level signature.

The initial imprint is defined by

```math
I_0=sa.
```

The strength is nonnegative, but the imprint itself may be
positive, negative or zero.

### Assumption 3.4 — First-Order Autonomous Dynamics

The instantaneous rate of change of the imprint is assumed
to be proportional to its current signed value:

```math
\frac{dI}{dt}=-\lambda I.
```

The proportionality coefficient is constant.

This assumption defines the exponential imprint model.

### Assumption 3.5 — Initial Condition

The imprint at elapsed time zero is

```math
I(0)=I_0=sa.
```

The resulting initial-value problem is

```math
\frac{dI}{dt}=-\lambda I,\qquad I(0)=I_0.
```

**Equation (1).**

The objective is to determine the unique mathematical solution
for every admissible initial imprint and decay rate.

---

## 4. Differential Equation Solution by Integrating Factors

### Theorem 4.1 — Existence of the Exponential Imprint Solution

For every finite initial imprint and nonnegative constant
decay rate, the function

```math
I(t)=I_0e^{-\lambda t}
```

solves the initial-value problem in Equation (1).

### Proof

Begin with the governing differential equation:

```math
\frac{dI}{dt}=-\lambda I.
```

Rearranging,

```math
\frac{dI}{dt}+\lambda I=0.
```

Introduce the integrating factor

```math
\mu(t)=e^{\lambda t}.
```

Its derivative is

```math
\frac{d\mu}{dt}=\lambda e^{\lambda t}.
```

Multiplying the differential equation by the integrating factor,

```math
e^{\lambda t}\frac{dI}{dt}+\lambda e^{\lambda t}I=0.
```

By the product rule,

```math
\frac{d}{dt}\left(e^{\lambda t}I(t)\right)
=
e^{\lambda t}\frac{dI}{dt}+\lambda e^{\lambda t}I.
```

Consequently,

```math
\frac{d}{dt}\left(e^{\lambda t}I(t)\right)=0.
```

Integrating over the interval from zero to t gives

```math
\int_0^t
\frac{d}{du}\left(e^{\lambda u}I(u)\right)\,du=0.
```

By the fundamental theorem of calculus,

```math
e^{\lambda t}I(t)-e^0I(0)=0.
```

Since

```math
e^0=1,
```

we obtain

```math
e^{\lambda t}I(t)=I(0).
```

Applying the initial condition,

```math
e^{\lambda t}I(t)=I_0.
```

Multiplying by the reciprocal integrating factor gives

```math
I(t)=I_0e^{-\lambda t}.
```

Substituting the definition of the initial imprint,

```math
I_0=sa,
```

yields

```math
I(t)=sae^{-\lambda t}.
```

**Equation (2).**

To verify existence directly, differentiate the proposed solution:

```math
\frac{d}{dt}\left(I_0e^{-\lambda t}\right)
=-\lambda I_0e^{-\lambda t}.
```

Therefore,

```math
\frac{dI}{dt}=-\lambda I.
```

At elapsed time zero,

```math
I(0)=I_0e^0=I_0.
```

Both the differential equation and initial condition are satisfied.

The solution therefore exists for all nonnegative elapsed times.

**Q.E.D.**

---

## 5. Uniqueness of the Exponential Solution

### Theorem 5.1 — Global Uniqueness

The initial-value problem

```math
I'(t)=-\lambda I(t),\qquad I(0)=I_0
```

has exactly one continuously differentiable solution on
the nonnegative time domain.

### Proof

Suppose two continuously differentiable functions,
I₁ and I₂, both satisfy the same differential equation
and initial condition.

Then

```math
I_1'(t)=-\lambda I_1(t)
```

and

```math
I_2'(t)=-\lambda I_2(t).
```

Define their difference by

```math
J(t)=I_1(t)-I_2(t).
```

Differentiating,

```math
J'(t)=I_1'(t)-I_2'(t).
```

Substituting the respective differential equations,

```math
J'(t)=-\lambda I_1(t)+\lambda I_2(t).
```

Factoring,

```math
J'(t)=-\lambda\left(I_1(t)-I_2(t)\right).
```

Therefore,

```math
J'(t)=-\lambda J(t).
```

Both solutions have the same initial condition, so

```math
J(0)=I_1(0)-I_2(0)=I_0-I_0=0.
```

By the integrating-factor transformation,

```math
\frac{d}{dt}\left(e^{\lambda t}J(t)\right)=0.
```

Consequently,

```math
e^{\lambda t}J(t)=J(0)=0.
```

Since

```math
e^{\lambda t}>0
```

for every finite real t,

```math
J(t)=0.
```

Hence,

```math
I_1(t)-I_2(t)=0.
```

Therefore,

```math
I_1(t)=I_2(t)
```

for every nonnegative elapsed time.

The solution is unique.

**Q.E.D.**

### Corollary 5.1 — Unique Zero-Imprint Solution

If the initial imprint is zero,

```math
I_0=0,
```

then the unique solution is

```math
I(t)=0
```

for every nonnegative elapsed time.

An absent initial imprint cannot spontaneously generate
a nonzero imprint under the specified homogeneous
differential equation.

---

## 6. Alternative Derivation by Separation of Variables

### Proposition 6.1 — Separable Differential Equation

For a nonzero initial imprint, the exponential solution
can also be derived by separation of variables.

### Proof

Consider

```math
\frac{dI}{dt}=-\lambda I.
```

When the initial imprint is nonzero, the solution established
in Section 4 is nonzero at every finite elapsed time because
the exponential attenuation factor is strictly positive.

Division by I is therefore valid throughout the finite
time domain.

Rearranging,

```math
\frac{1}{I}\frac{dI}{dt}=-\lambda.
```

Integrating from zero to t,

```math
\int_0^t\frac{I'(u)}{I(u)}\,du
=
-\lambda\int_0^t du.
```

Using the antiderivative of the reciprocal function,

```math
\log|I(t)|-\log|I_0|=-\lambda t.
```

Combining the logarithms,

```math
\log\left|\frac{I(t)}{I_0}\right|=-\lambda t.
```

Exponentiating both sides,

```math
\left|\frac{I(t)}{I_0}\right|=e^{-\lambda t}.
```

The solution is continuous and cannot cross zero at
any finite elapsed time.

It therefore retains the sign of its initial condition.

Consequently,

```math
\frac{I(t)}{I_0}=e^{-\lambda t}.
```

Multiplying by the initial imprint,

```math
I(t)=I_0e^{-\lambda t}.
```

Equivalently,

```math
I(t)=sae^{-\lambda t}.
```

This agrees with the integrating-factor solution.

**Q.E.D.**

### Remark 6.1 — Necessity of the Nonzero Condition

The separation-of-variables derivation requires division
by the imprint.

It is therefore not valid when the imprint is identically zero.

The integrating-factor derivation does not require division
by the imprint and establishes the solution for positive,
negative and zero initial conditions simultaneously.

---

## 7. Exponential Attenuation Operator

### Definition 7.1 — Attenuation Function

Define the exponential attenuation function by

```math
g_\lambda(t)=e^{-\lambda t}.
```

The historical imprint can be written as

```math
I(t)=I_0g_\lambda(t).
```

Define the corresponding evolution operator on the
real-valued imprint space by

```math
U_t(v)=g_\lambda(t)v.
```

Thus,

```math
U_t(v)=e^{-\lambda t}v.
```

### Proposition 7.1 — Attenuation Bounds

For nonnegative elapsed time and nonnegative decay rate,

```math
0<g_\lambda(t)\leq1.
```

### Proof

Since both the decay rate and elapsed time are nonnegative,

```math
\lambda t\geq0.
```

Therefore,

```math
-\lambda t\leq0.
```

The real exponential function is strictly positive
and strictly increasing.

Consequently,

```math
0<e^{-\lambda t}\leq e^0.
```

Since

```math
e^0=1,
```

we obtain

```math
0<g_\lambda(t)\leq1.
```

**Q.E.D.**

### Corollary 7.1 — Initial Attenuation

At elapsed time zero,

```math
g_\lambda(0)=1.
```

Hence,

```math
I(0)=I_0.
```

### Corollary 7.2 — Strict Attenuation

If both the decay rate and elapsed time are strictly positive,

```math
\lambda>0,\qquad t>0,
```

then

```math
0<g_\lambda(t)<1.
```

The magnitude of every nonzero imprint is therefore
strictly smaller than its initial magnitude.

---

## 8. Sign Preservation

### Theorem 8.1 — Preservation of the Initial Imprint Sign

Under exponential attenuation,

```math
\mathrm{sign}(I(t))=\mathrm{sign}(I_0)
```

for every finite nonnegative elapsed time.

### Proof

The exponential imprint solution is

```math
I(t)=I_0e^{-\lambda t}.
```

The attenuation factor satisfies

```math
e^{-\lambda t}>0.
```

Multiplication by a strictly positive scalar preserves
the sign of every real number.

Therefore:

- A positive initial imprint remains positive.
- A negative initial imprint remains negative.
- A zero initial imprint remains zero.

Hence,

```math
\mathrm{sign}(I(t))=\mathrm{sign}(I_0).
```

**Q.E.D.**

### Corollary 8.1 — No Finite-Time Extinction

For a nonzero initial imprint,

```math
I_0\neq0,
```

we have

```math
I(t)\neq0
```

at every finite elapsed time.

The mathematical exponential model approaches zero
asymptotically rather than reaching zero at a finite time.

Finite-precision computation may nevertheless represent
sufficiently small imprints as zero. That is a numerical
effect rather than a property of the exact exponential law.

---

## 9. Magnitude, Monotonicity and Convexity

### Definition 9.1 — Absolute Imprint Magnitude

Define

```math
A(t)=|I(t)|.
```

Since the exponential attenuation factor is positive,

```math
A(t)=|I_0|e^{-\lambda t}.
```

### Theorem 9.1 — Nonincreasing Imprint Magnitude

For every nonnegative decay rate, the absolute imprint
magnitude is nonincreasing with elapsed time.

### Proof

Differentiating the absolute magnitude expression,

```math
A'(t)=-\lambda|I_0|e^{-\lambda t}.
```

Every factor except the leading negative sign
is nonnegative.

Therefore,

```math
A'(t)\leq0.
```

A differentiable function with a nonpositive derivative
throughout an interval is nonincreasing on that interval.

Consequently, for

```math
0\leq t_1\leq t_2,
```

we have

```math
|I(t_2)|\leq|I(t_1)|.
```

**Q.E.D.**

### Corollary 9.1 — Strict Monotonicity

If

```math
\lambda>0,\qquad I_0\neq0,
```

then

```math
A'(t)<0.
```

The imprint magnitude is strictly decreasing.

### Remark 9.1 — Signed Imprint Monotonicity

It is important to distinguish the signed imprint
from its absolute magnitude.

For a positive initial imprint,

```math
I'(t)<0.
```

For a negative initial imprint,

```math
I'(t)>0.
```

In both cases, assuming a strictly positive decay rate,
the signed imprint moves towards zero.

Its magnitude decreases regardless of its initial sign.

### Theorem 9.2 — Convexity of the Imprint Magnitude

The absolute imprint magnitude is a convex function
of elapsed time.

### Proof

From

```math
A(t)=|I_0|e^{-\lambda t},
```

the first derivative is

```math
A'(t)=-\lambda|I_0|e^{-\lambda t}.
```

Differentiating again,

```math
A''(t)=\lambda^2|I_0|e^{-\lambda t}.
```

All factors are nonnegative.

Hence,

```math
A''(t)\geq0.
```

Therefore, the imprint magnitude is convex.

If the decay rate is strictly positive and the initial
imprint is nonzero, then

```math
A''(t)>0,
```

and the magnitude is strictly convex.

**Q.E.D.**

---

## 10. Semigroup Structure of Exponential Dynamics

### Theorem 10.1 — Exponential Semigroup Property

For all nonnegative elapsed times t and u,

```math
g_\lambda(t+u)=g_\lambda(t)g_\lambda(u).
```

### Proof

By definition,

```math
g_\lambda(t+u)=e^{-\lambda(t+u)}.
```

Distributing the decay parameter,

```math
g_\lambda(t+u)=e^{-\lambda t-\lambda u}.
```

Using the exponential identity

```math
e^{x+y}=e^xe^y,
```

we obtain

```math
g_\lambda(t+u)=e^{-\lambda t}e^{-\lambda u}.
```

Applying the definition of the attenuation function,

```math
g_\lambda(t+u)=g_\lambda(t)g_\lambda(u).
```

**Q.E.D.**

### Theorem 10.2 — Evolution Operator Composition

The evolution operators satisfy

```math
U_{t+u}=U_t\circ U_u.
```

### Proof

Let v be an arbitrary initial imprint.

By definition,

```math
U_u(v)=e^{-\lambda u}v.
```

Applying the evolution operator for the additional
elapsed time t,

```math
U_t(U_u(v))
=
e^{-\lambda t}\left(e^{-\lambda u}v\right).
```

By associativity of scalar multiplication,

```math
U_t(U_u(v))
=
e^{-\lambda t}e^{-\lambda u}v.
```

Using Theorem 10.1,

```math
U_t(U_u(v))
=
e^{-\lambda(t+u)}v.
```

The right-hand side is precisely

```math
U_{t+u}(v).
```

Since the equality holds for every initial imprint,

```math
U_{t+u}=U_t\circ U_u.
```

**Q.E.D.**

### Corollary 10.1 — Identity Operator

At elapsed time zero,

```math
U_0(v)=e^0v=v.
```

Therefore,

```math
U_0=\mathrm{Id}.
```

The family of evolution operators constitutes a continuous
one-parameter semigroup on the imprint space.

### Corollary 10.2 — Linear Superposition

For arbitrary real imprints v and w and arbitrary
real coefficients α and β,

```math
U_t(\alpha v+\beta w)
=
\alpha U_t(v)+\beta U_t(w).
```

### Proof

By definition,

```math
U_t(\alpha v+\beta w)
=
e^{-\lambda t}(\alpha v+\beta w).
```

Distributing the attenuation factor gives

```math
U_t(\alpha v+\beta w)
=
\alpha e^{-\lambda t}v+\beta e^{-\lambda t}w.
```

Hence,

```math
U_t(\alpha v+\beta w)
=
\alpha U_t(v)+\beta U_t(w).
```

**Q.E.D.**

This result establishes superposition for components governed
by the same decay rate.

The multi-event RBIA forward model additionally assumes
additive superposition across events that may have
different decay rates.

---

## 11. Characterisation of Exponential Attenuation

### Theorem 11.1 — Continuous Multiplicative Attenuation

Let

```math
g:[0,\infty)\longrightarrow(0,1]
```

be a continuous function satisfying

```math
g(0)=1
```

and

```math
g(t+u)=g(t)g(u)
```

for every pair of nonnegative elapsed times.

Then there exists a unique nonnegative constant λ such that

```math
g(t)=e^{-\lambda t}.
```

### Proof

Since g is strictly positive, define

```math
F(t)=-\log g(t).
```

Because g takes values in the interval from zero
(excluded) to one (included),

```math
F(t)\geq0.
```

Moreover, F is continuous.

Using the multiplicative property,

```math
F(t+u)=-\log g(t+u).
```

Substituting,

```math
F(t+u)=-\log(g(t)g(u)).
```

By the logarithmic product identity,

```math
F(t+u)=-\log g(t)-\log g(u).
```

Therefore,

```math
F(t+u)=F(t)+F(u).
```

This is the additive functional equation on
the nonnegative real numbers.

For a fixed numerical time unit, define

```math
\lambda=F(1).
```

Repeated application of additivity gives, for every
nonnegative integer n,

```math
F(n)=nF(1)=n\lambda.
```

For every positive integer n,

```math
F(1)=nF\left(\frac{1}{n}\right).
```

Consequently,

```math
F\left(\frac{1}{n}\right)=\frac{\lambda}{n}.
```

For every nonnegative rational number m/n,

```math
F\left(\frac{m}{n}\right)
=
mF\left(\frac{1}{n}\right).
```

Substituting,

```math
F\left(\frac{m}{n}\right)
=
\frac{m}{n}\lambda.
```

Therefore, for every nonnegative rational number r,

```math
F(r)=\lambda r.
```

Let t be an arbitrary nonnegative real number.

By density of the rational numbers, there exists a
sequence of nonnegative rational numbers satisfying

```math
r_n\longrightarrow t.
```

By continuity of F,

```math
F(t)=\lim_{n\to\infty}F(r_n).
```

Substituting the rational representation,

```math
F(t)=\lim_{n\to\infty}\lambda r_n.
```

Therefore,

```math
F(t)=\lambda t.
```

Recalling the definition of F,

```math
-\log g(t)=\lambda t.
```

Rearranging,

```math
\log g(t)=-\lambda t.
```

Exponentiating,

```math
g(t)=e^{-\lambda t}.
```

Since F is nonnegative,

```math
\lambda=F(1)\geq0.
```

Finally, if two decay rates produce the same function,
evaluation at one time unit gives

```math
e^{-\lambda_1}=e^{-\lambda_2}.
```

Injectivity of the real exponential function implies

```math
\lambda_1=\lambda_2.
```

The decay rate is therefore unique.

**Q.E.D.**

### Remark 11.1 — Mathematical Significance

The exponential form is not merely an arbitrary algebraic
expression.

It is characterised by continuous, strictly positive,
non-amplifying attenuation satisfying the multiplicative
elapsed-time property.

However, whether a physical historical process satisfies
these assumptions must be established independently.

Processes exhibiting delayed responses, oscillation,
interactions, amplification or time-dependent decay need
not satisfy the RBIA exponential law.

---

## 12. Imprint Half-Life

### Definition 12.1 — Half-Life

For a nonzero initial imprint and strictly positive
decay rate, define the half-life as the elapsed time
at which the imprint magnitude equals one-half of its
initial magnitude:

```math
|I(t_{1/2})|=\frac{|I_0|}{2}.
```

### Theorem 12.1 — Half-Life Formula

The unique positive half-life is

```math
t_{1/2}=\frac{\log2}{\lambda}.
```

### Proof

The absolute imprint magnitude is

```math
|I(t)|=|I_0|e^{-\lambda t}.
```

By the definition of half-life,

```math
|I_0|e^{-\lambda t_{1/2}}=\frac{|I_0|}{2}.
```

Since the initial imprint is nonzero,

```math
|I_0|>0.
```

Dividing both sides by the initial magnitude,

```math
e^{-\lambda t_{1/2}}=\frac{1}{2}.
```

Taking natural logarithms,

```math
-\lambda t_{1/2}=\log\left(\frac{1}{2}\right).
```

Using

```math
\log\left(\frac{1}{2}\right)=-\log2,
```

we obtain

```math
-\lambda t_{1/2}=-\log2.
```

Since the decay rate is strictly positive, division is valid.

Thus,

```math
t_{1/2}=\frac{\log2}{\lambda}.
```

The resulting elapsed time is positive.

Strict monotonicity of the attenuation function guarantees
that no other elapsed time produces the same half-magnitude.

The half-life therefore exists and is unique.

**Q.E.D.**

### Corollary 12.1 — Half-Life Parameterisation

Rearranging the half-life formula gives

```math
\lambda=\frac{\log2}{t_{1/2}}.
```

Substituting this into the exponential imprint law,

```math
I(t)=I_0\exp\left(-\frac{t\log2}{t_{1/2}}\right).
```

Using the relationship between logarithms and powers,

```math
I(t)=I_0\,2^{-t/t_{1/2}}.
```

Hence,

```math
I(t)=I_0\left(\frac{1}{2}\right)^{t/t_{1/2}}.
```

### Corollary 12.2 — Repeated Half-Lives

For every nonnegative integer n,

```math
I(nt_{1/2})=I_0\,2^{-n}.
```

### Proof

Substituting

```math
t=nt_{1/2}
```

into the half-life representation gives

```math
I(nt_{1/2})
=
I_0\,2^{-nt_{1/2}/t_{1/2}}.
```

Cancelling the positive half-life parameter,

```math
I(nt_{1/2})=I_0\,2^{-n}.
```

**Q.E.D.**

### Remark 12.1 — Degenerate Half-Life Cases

If the decay rate is zero and the initial imprint is nonzero,
the imprint remains constant.

There is no finite half-life.

The conventional extended-real representation is

```math
t_{1/2}=+\infty.
```

If the initial imprint is zero, every elapsed time satisfies
the algebraic half-magnitude equation.

A unique physical half-life cannot therefore be defined
from that zero imprint.

---

## 13. General Fractional Attenuation Time

### Theorem 13.1 — Time Required to Reach a Specified Fraction

Let

```math
r\in(0,1]
```

denote a specified remaining fraction of a nonzero
initial imprint.

For a strictly positive decay rate, the unique
elapsed time satisfying

```math
\frac{|I(t_r)|}{|I_0|}=r
```

is

```math
t_r=-\frac{\log r}{\lambda}.
```

### Proof

From the exponential magnitude equation,

```math
\frac{|I(t_r)|}{|I_0|}
=
e^{-\lambda t_r}.
```

Imposing the specified remaining fraction gives

```math
e^{-\lambda t_r}=r.
```

Since r is strictly positive, take natural logarithms:

```math
-\lambda t_r=\log r.
```

Dividing by the strictly positive decay rate,

```math
t_r=-\frac{\log r}{\lambda}.
```

Because the remaining fraction is at most one,

```math
\log r\leq0.
```

Consequently,

```math
t_r\geq0.
```

Uniqueness follows from strict monotonicity of
the attenuation function.

**Q.E.D.**

### Corollary 13.1 — Half-Life as a Special Case

Setting

```math
r=\frac{1}{2}
```

gives

```math
t_{1/2}
=
-\frac{\log(1/2)}{\lambda}
=
\frac{\log2}{\lambda}.
```

### Corollary 13.2 — Characteristic Decay Time

Define the characteristic decay time by

```math
\tau=\frac{1}{\lambda},
\qquad \lambda>0.
```

Then

```math
I(\tau)=I_0e^{-1}.
```

Thus, after one characteristic decay time, the remaining
imprint magnitude is approximately 36.79 percent
of its initial magnitude.

The half-life and characteristic decay time satisfy

```math
t_{1/2}=\tau\log2.
```

---

## 14. Asymptotic Behaviour

### Theorem 14.1 — Asymptotic Imprint Extinction

For a strictly positive decay rate,

```math
\lim_{t\to\infty}I(t)=0.
```

### Proof

Since

```math
\lambda>0,
```

we have

```math
\lambda t\longrightarrow+\infty
```

as elapsed time tends to infinity.

Therefore,

```math
-\lambda t\longrightarrow-\infty.
```

The real exponential satisfies

```math
\lim_{x\to-\infty}e^x=0.
```

Consequently,

```math
\lim_{t\to\infty}e^{-\lambda t}=0.
```

Since the initial imprint is finite,

```math
\lim_{t\to\infty}I_0e^{-\lambda t}
=
I_0\lim_{t\to\infty}e^{-\lambda t}.
```

Hence,

```math
\lim_{t\to\infty}I(t)=0.
```

**Q.E.D.**

### Proposition 14.1 — Persistent Imprint

For a zero decay rate,

```math
\lambda=0,
```

the imprint remains constant:

```math
I(t)=I_0.
```

### Proof

Substituting the zero decay rate into the exponential solution,

```math
I(t)=I_0e^{-0t}.
```

Since

```math
e^0=1,
```

we obtain

```math
I(t)=I_0.
```

**Q.E.D.**

### Proposition 14.2 — Finite Tolerance Extinction

Although a nonzero exponential imprint never reaches
zero at finite elapsed time, its magnitude can become
smaller than any prescribed positive tolerance.

### Proof

Let ε be an arbitrary positive tolerance.

If the initial imprint is zero, the result holds immediately.

Otherwise, suppose

```math
|I_0|>0,\qquad \lambda>0.
```

We require

```math
|I_0|e^{-\lambda t}<\varepsilon.
```

Dividing by the positive initial magnitude,

```math
e^{-\lambda t}<\frac{\varepsilon}{|I_0|}.
```

Taking logarithms,

```math
-\lambda t<\log\left(\frac{\varepsilon}{|I_0|}\right).
```

Dividing by the negative quantity −λ reverses the inequality:

```math
t>\frac{1}{\lambda}
\log\left(\frac{|I_0|}{\varepsilon}\right).
```

Any nonnegative elapsed time satisfying

```math
t>\max\left\{0,\frac{1}{\lambda}
\log\left(\frac{|I_0|}{\varepsilon}\right)\right\}
```

is sufficient.

Such elapsed times always exist.

Therefore, the magnitude can become smaller than
any prescribed positive tolerance.

**Q.E.D.**

This is an exact-arithmetic result. The appropriate
numerical truncation tolerance must separately account
for representability, accumulated contributions and rounding.

---

## 15. Logarithmic Linearisation

### Theorem 15.1 — Linear Representation in Logarithmic Space

For a nonzero initial imprint,

```math
\log\left|\frac{I(t)}{I_0}\right|=-\lambda t.
```

### Proof

The exponential imprint law gives

```math
I(t)=I_0e^{-\lambda t}.
```

Dividing by the nonzero initial imprint,

```math
\frac{I(t)}{I_0}=e^{-\lambda t}.
```

The ratio is strictly positive.

Taking the natural logarithm,

```math
\log\left|\frac{I(t)}{I_0}\right|
=
\log(e^{-\lambda t}).
```

Using the inverse relationship between the exponential
and logarithm functions,

```math
\log\left|\frac{I(t)}{I_0}\right|=-\lambda t.
```

**Q.E.D.**

### Corollary 15.1 — Logarithmic Decay Slope

Differentiating the logarithmic attenuation,

```math
\frac{d}{dt}
\log\left|\frac{I(t)}{I_0}\right|
=
-\lambda.
```

The logarithmic attenuation is linear in elapsed time,
with constant slope equal to the negative decay parameter.

### Remark 15.1 — Statistical Limitations of Logarithmic Transformation

The transformation above applies to the exact underlying
imprint, not directly to arbitrary noisy measurements.

If an observed imprint is

```math
Y=I(t)+\varepsilon,
```

then taking logarithms does not generally preserve the
original additive Gaussian observation model.

The observed value may be zero or possess an unexpected sign.

Consequently, logarithmic linearisation of the exact imprint
does not justify assuming that logarithmically transformed
noisy observations possess independent Gaussian errors.

Parameter calibration must account for the chosen
observation model.

---

## 16. Differential Sensitivity Analysis

Consider the parametric imprint function

```math
I(s,a,\lambda,t)=sae^{-\lambda t}.
```

The following derivatives describe the exact mathematical
forward law.

They are not automatic differentiation functions
implemented in RBIA v0.1.3.

### Proposition 16.1 — Sensitivity to Event Strength

Holding the remaining parameters fixed,

```math
\frac{\partial I}{\partial s}
=
ae^{-\lambda t}.
```

### Proof

Since the signature and attenuation are independent of s,

```math
\frac{\partial}{\partial s}
\left(sae^{-\lambda t}\right)
=
ae^{-\lambda t}
\frac{\partial s}{\partial s}.
```

Since

```math
\frac{\partial s}{\partial s}=1,
```

the required derivative follows.

**Q.E.D.**

### Proposition 16.2 — Sensitivity to the Event Signature

Holding the remaining parameters fixed,

```math
\frac{\partial I}{\partial a}
=
se^{-\lambda t}.
```

### Proof

The imprint is linear in the signature parameter.

Differentiation gives

```math
\frac{\partial}{\partial a}
\left(sae^{-\lambda t}\right)
=
se^{-\lambda t}.
```

**Q.E.D.**

### Proposition 16.3 — Sensitivity to Elapsed Time

Holding the remaining parameters fixed,

```math
\frac{\partial I}{\partial t}
=
-\lambda sae^{-\lambda t}.
```

### Proof

By the chain rule,

```math
\frac{\partial}{\partial t}
e^{-\lambda t}
=
e^{-\lambda t}
\frac{\partial}{\partial t}(-\lambda t).
```

Since λ is constant,

```math
\frac{\partial}{\partial t}(-\lambda t)=-\lambda.
```

Therefore,

```math
\frac{\partial I}{\partial t}
=
-\lambda sae^{-\lambda t}.
```

Equivalently,

```math
\frac{\partial I}{\partial t}=-\lambda I.
```

**Q.E.D.**

### Proposition 16.4 — Sensitivity to the Decay Rate

Holding the remaining parameters fixed,

```math
\frac{\partial I}{\partial\lambda}
=
-tsae^{-\lambda t}.
```

### Proof

By the chain rule,

```math
\frac{\partial}{\partial\lambda}
e^{-\lambda t}
=
e^{-\lambda t}
\frac{\partial}{\partial\lambda}(-\lambda t).
```

Since t is held constant,

```math
\frac{\partial}{\partial\lambda}(-\lambda t)=-t.
```

Consequently,

```math
\frac{\partial I}{\partial\lambda}
=
-tsae^{-\lambda t}.
```

Equivalently,

```math
\frac{\partial I}{\partial\lambda}=-tI.
```

**Q.E.D.**

### Proposition 16.5 — Second Temporal Derivative

The second derivative with respect to elapsed time is

```math
\frac{\partial^2 I}{\partial t^2}
=
\lambda^2I.
```

### Proof

Differentiate the first temporal derivative:

```math
\frac{\partial^2 I}{\partial t^2}
=
\frac{\partial}{\partial t}(-\lambda I).
```

Since the decay rate is constant,

```math
\frac{\partial^2 I}{\partial t^2}
=
-\lambda\frac{\partial I}{\partial t}.
```

Substituting the governing differential equation,

```math
\frac{\partial^2 I}{\partial t^2}
=
-\lambda(-\lambda I).
```

Therefore,

```math
\frac{\partial^2 I}{\partial t^2}
=
\lambda^2I.
```

**Q.E.D.**

### Proposition 16.6 — Second Decay-Rate Derivative

The second derivative with respect to the decay rate is

```math
\frac{\partial^2 I}{\partial\lambda^2}
=
t^2I.
```

### Proof

Starting from

```math
\frac{\partial I}{\partial\lambda}=-tI,
```

differentiate again while holding elapsed time fixed:

```math
\frac{\partial^2 I}{\partial\lambda^2}
=
-t\frac{\partial I}{\partial\lambda}.
```

Substitution gives

```math
\frac{\partial^2 I}{\partial\lambda^2}
=
-t(-tI).
```

Hence,

```math
\frac{\partial^2 I}{\partial\lambda^2}
=
t^2I.
```

**Q.E.D.**

### Remark 16.1 — Parameter-Domain Boundaries

The strength, decay rate and elapsed time are restricted
to nonnegative values.

At a boundary of this domain, the corresponding derivative
can be interpreted as a one-sided derivative or as the
derivative of the smooth mathematical extension.

These analytic derivatives do not describe discontinuities
introduced by finite-precision rounding or numerical
attenuation truncation.

---

## 17. Relative Sensitivity and Historical Information Loss

### Proposition 17.1 — Relative Temporal Sensitivity

For a nonzero imprint,

```math
\frac{1}{I}\frac{\partial I}{\partial t}
=
-\lambda.
```

### Proof

The first temporal derivative is

```math
\frac{\partial I}{\partial t}=-\lambda I.
```

Dividing by the nonzero imprint yields

```math
\frac{1}{I}\frac{\partial I}{\partial t}
=
-\lambda.
```

**Q.E.D.**

### Proposition 17.2 — Relative Decay-Rate Sensitivity

For a nonzero imprint,

```math
\frac{1}{I}\frac{\partial I}{\partial\lambda}
=
-t.
```

### Proof

From Proposition 16.4,

```math
\frac{\partial I}{\partial\lambda}=-tI.
```

Division by the nonzero imprint gives

```math
\frac{1}{I}\frac{\partial I}{\partial\lambda}
=
-t.
```

**Q.E.D.**

### Proposition 17.3 — Absolute Temporal Sensitivity Decays

For a strictly positive decay rate,

```math
\lim_{t\to\infty}
\left|\frac{\partial I}{\partial t}\right|
=
0.
```

### Proof

The absolute temporal derivative is

```math
\left|\frac{\partial I}{\partial t}\right|
=
\lambda|I_0|e^{-\lambda t}.
```

As elapsed time tends to infinity,

```math
e^{-\lambda t}\longrightarrow0.
```

The remaining factors are fixed and finite.

Therefore,

```math
\lim_{t\to\infty}
\left|\frac{\partial I}{\partial t}\right|
=
0.
```

**Q.E.D.**

### Mathematical Interpretation

Although the relative decay rate remains constant,
the absolute change in a sufficiently old imprint
becomes increasingly small.

This can reduce the practical distinguishability
of nearby historical ages when measurement noise
remains nonzero.

That conclusion is quantified through Gaussian
likelihood separation in the dedicated
distinguishability document.

[Practical historical distinguishability proofs](10-distinguishability.md)

---

## 18. Temporal Inversion and Its Limitations

### Theorem 18.1 — Exact Scalar Age Inversion

Suppose the following quantities are known exactly:

- A nonzero initial imprint.
- A strictly positive decay rate.
- A present imprint consistent with the exponential model.

Define the remaining fraction by

```math
r=\frac{I(t)}{I_0}.
```

If

```math
0<r\leq1,
```

then the corresponding nonnegative elapsed time is uniquely
determined by

```math
t=-\frac{1}{\lambda}\log r.
```

### Proof

The exponential model gives

```math
r=e^{-\lambda t}.
```

Taking logarithms,

```math
\log r=-\lambda t.
```

Since the decay rate is strictly positive,

```math
t=-\frac{\log r}{\lambda}.
```

The attenuation function is strictly decreasing and maps
the nonnegative time domain bijectively onto the interval
of strictly positive fractions at most one.

Therefore, the inverse age is unique.

**Q.E.D.**

### Proposition 18.1 — Sensitivity of the Exact Age Inverse

For an admissible nonzero present imprint,

```math
\frac{\partial t}{\partial I}
=
-\frac{1}{\lambda I}.
```

### Proof

The inverse relation is

```math
t=-\frac{1}{\lambda}\log\left|\frac{I}{I_0}\right|.
```

Holding the initial imprint and decay rate fixed,

```math
\frac{\partial t}{\partial I}
=
-\frac{1}{\lambda}
\frac{\partial}{\partial I}
\log|I|.
```

For every nonzero real I,

```math
\frac{\partial}{\partial I}\log|I|
=
\frac{1}{I}.
```

Consequently,

```math
\frac{\partial t}{\partial I}
=
-\frac{1}{\lambda I}.
```

**Q.E.D.**

### Corollary 18.1 — Increasing Inverse Sensitivity

For fixed positive decay rate,

```math
\left|\frac{\partial t}{\partial I}\right|
=
\frac{1}{\lambda|I|}.
```

As the imprint magnitude approaches zero,

```math
\left|\frac{\partial t}{\partial I}\right|
\longrightarrow+\infty.
```

Thus the exact scalar age inverse becomes increasingly
sensitive to small absolute imprint perturbations.

This is an analytical explanation for the difficulty of
recovering sufficiently old historical events from noisy,
attenuated measurements.

### Remark 18.1 — Relationship to RBIA

The scalar inverse formula is a mathematical consequence
of the assumed exponential law.

It requires known initial imprint, known decay rate,
no observation error and an admissible present imprint.

RBIA v0.1.3 does not implement this formula as an automatic
continuous historical age estimator.

Instead, RBIA evaluates posterior probabilities over
explicitly supplied candidate ages.

---

## 19. Strength-Age and Decay-Age Confounding

### Theorem 19.1 — Strength-Age Transformation Invariance

Consider the imprint

```math
I=sae^{-\lambda t}.
```

For any real δ such that the transformed age remains
nonnegative, define

```math
t'=t+\delta
```

and

```math
s'=se^{\lambda\delta}.
```

Then the transformed parameters produce the same imprint:

```math
s'ae^{-\lambda t'}=sae^{-\lambda t}.
```

### Proof

Substituting the transformed strength and age,

```math
s'ae^{-\lambda t'}
=
se^{\lambda\delta}ae^{-\lambda(t+\delta)}.
```

Distributing the decay rate,

```math
s'ae^{-\lambda t'}
=
sae^{\lambda\delta}e^{-\lambda t-\lambda\delta}.
```

Combining the exponential terms,

```math
s'ae^{-\lambda t'}
=
sae^{\lambda\delta-\lambda t-\lambda\delta}.
```

Cancelling the opposing terms,

```math
s'ae^{-\lambda t'}
=
sae^{-\lambda t}.
```

Therefore, the historical imprint is unchanged.

**Q.E.D.**

### Theorem 19.2 — Decay-Age Product Invariance

Let c be an arbitrary positive real constant.

Define the transformed parameters by

```math
\lambda'=c\lambda
```

and

```math
t'=\frac{t}{c}.
```

Then the exponential attenuation is unchanged:

```math
e^{-\lambda't'}=e^{-\lambda t}.
```

### Proof

Substituting,

```math
\lambda't'
=
(c\lambda)\left(\frac{t}{c}\right).
```

Cancelling the positive constant,

```math
\lambda't'=\lambda t.
```

Therefore,

```math
e^{-\lambda't'}=e^{-\lambda t}.
```

**Q.E.D.**

### Mathematical Interpretation

The exponential imprint depends on the combined quantities

```math
se^{-\lambda t}
```

and

```math
\lambda t.
```

Consequently, distinct strengths, ages or decay rates
can produce identical expected observations.

Without independent constraints, these parameters
need not be separately identifiable.

These confounding transformations motivate the explicit
candidate-history construction used by RBIA.

A complete structural identifiability treatment is provided
in the dedicated identifiability document.

[Structural identifiability and observational equivalence proofs](09-identifiability.md)

---

## 20. Dimensional Consistency

### Proposition 20.1 — Dimensionless Exponential Argument

The product of the decay rate and elapsed time
must be dimensionless.

### Proof

The exponential attenuation is

```math
g_\lambda(t)=e^{-\lambda t}.
```

The argument of an exponential function must be dimensionless
in a dimensionally consistent physical equation.

Let T denote the physical dimension of time.

The elapsed time has dimension

```math
[t]=\mathrm{T}.
```

The decay rate must therefore have dimension

```math
[\lambda]=\mathrm{T}^{-1}.
```

Their product has dimension

```math
[\lambda t]
=
[\lambda][t].
```

Substituting,

```math
[\lambda t]
=
\mathrm{T}^{-1}\mathrm{T}.
```

Hence,

```math
[\lambda t]=1.
```

The attenuation factor is dimensionless.

**Q.E.D.**

### Corollary 20.1 — Imprint Units

Because the attenuation is dimensionless,

```math
[I(t)]=[I_0].
```

Since

```math
I_0=sa,
```

we obtain

```math
[I(t)]=[s][a].
```

If event strength is dimensionless, the event signature
has the same physical units as the resulting imprint.

The initial imprint must have units compatible with
the associated baseline feature value.

### Proposition 20.2 — Time-Unit Conversion Invariance

Suppose the numerical value of elapsed time is transformed
according to

```math
t'=ct,
\qquad c>0.
```

The equivalent numerical decay rate must transform as

```math
\lambda'=\frac{\lambda}{c}.
```

Then

```math
e^{-\lambda't'}=e^{-\lambda t}.
```

### Proof

The transformed decay-age product is

```math
\lambda't'
=
\frac{\lambda}{c}(ct).
```

Cancelling c,

```math
\lambda't'=\lambda t.
```

Therefore, the attenuation factors agree.

**Q.E.D.**

For example, changing elapsed times from days to hours
requires multiplication of the numerical age by 24 and
division of the numerical decay rate by 24.

RBIA does not automatically validate physical units.
Consistency of units remains the responsibility of the
model specification.

---

## 21. Multivariate Extension of a Single Event

Let an event possess a signed signature vector

```math
a_e=(a_{e1},\ldots,a_{eD})^\top\in\mathbb R^D.
```

Let the event strength satisfy

```math
s_e\geq0
```

and the decay rate satisfy

```math
\lambda_e\geq0.
```

Define the multivariate imprint by

```math
I_e(t)=s_ea_e e^{-\lambda_e t}.
```

### Theorem 21.1 — Vector-Valued Exponential Dynamics

The unique solution to the vector differential equation

```math
\frac{dI_e}{dt}=-\lambda_e I_e
```

with initial condition

```math
I_e(0)=s_ea_e
```

is

```math
I_e(t)=s_ea_e e^{-\lambda_e t}.
```

### Proof

The vector differential equation is equivalent
to D scalar differential equations:

```math
\frac{dI_{ej}}{dt}=-\lambda_e I_{ej},
\qquad j=1,\ldots,D.
```

Each coordinate has initial condition

```math
I_{ej}(0)=s_ea_{ej}.
```

By Theorems 4.1 and 5.1, each coordinate has the unique solution

```math
I_{ej}(t)=s_ea_{ej}e^{-\lambda_e t}.
```

Assembling the coordinate solutions into a column vector,

```math
I_e(t)=s_ea_e e^{-\lambda_e t}.
```

Since every coordinate solution is unique,
the vector solution is unique.

**Q.E.D.**

### Corollary 21.1 — Multivariate Norm Attenuation

For any norm on the feature vector space,

```math
\|I_e(t)\|
=
e^{-\lambda_e t}\|I_e(0)\|.
```

### Proof

From the vector solution,

```math
I_e(t)=e^{-\lambda_e t}I_e(0).
```

By absolute homogeneity of a norm,

```math
\|cv\|=|c|\|v\|.
```

Since the exponential factor is strictly positive,

```math
\|I_e(t)\|
=
e^{-\lambda_e t}\|I_e(0)\|.
```

**Q.E.D.**

### Corollary 21.2 — Preservation of Signature Direction

For a nonzero initial signature vector and positive
event strength,

```math
\frac{I_e(t)}{\|I_e(t)\|}
=
\frac{I_e(0)}{\|I_e(0)\|}
```

at every finite elapsed time.

The exponential attenuation changes the magnitude
of the individual event imprint but preserves its direction.

This property does not necessarily hold for a sum of events
with different decay rates or opposing signatures.

---

## 22. Connection to the Historical Forward Operator

For candidate history h, event e and feature j,
the event-specific imprint is

```math
I_{hej}
=
s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

Under the additional assumption of additive superposition,
the complete expected observable feature is

```math
m_{hj}
=
b_j+\sum_{e=1}^{E}I_{hej}.
```

Substituting the derived exponential imprint expression,

```math
m_{hj}
=
b_j+
\sum_{e=1}^{E}
s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

This is the exponential forward-model equation
implemented by RBIA's `exponential_means` function.

The exponential differential equation establishes
the evolution of individual event imprints.

The superposition of multiple events is an additional
modelling assumption, developed formally in the
next proof document.

[Complete multi-event forward operator derivation](03-forward-operator.md)

---

## 23. Mathematical Boundary Conditions

| Condition | Exact mathematical consequence |
|---|---|
| Zero elapsed time | Initial imprint remains unattenuated |
| Zero event strength | Zero event contribution |
| Zero event signature | Zero event contribution |
| Zero initial imprint | Unique identically zero solution |
| Zero decay rate | Persistent constant imprint |
| Positive decay rate | Nonincreasing absolute magnitude |
| Positive decay and nonzero imprint | Strictly decreasing absolute magnitude |
| Negative initial imprint | Signed value approaches zero from below |
| Positive initial imprint | Signed value approaches zero from above |
| Finite elapsed time and nonzero initial imprint | Imprint remains mathematically nonzero |
| Infinite elapsed time with positive decay | Imprint converges to zero |
| Infinite elapsed time with zero decay | Imprint remains constant |
| Negative elapsed time | Outside the current RBIA model domain |
| Negative decay rate | Outside the current RBIA model domain |

These statements describe the exact mathematical model.

Computed binary64 values may differ because of rounding,
underflow, cancellation or numerical truncation.

---

## 24. Relationship to Numerical Implementation

RBIA v0.1.3 constructs expected historical measurements
using the exponential forward law.

The implementation evaluates the attenuation and event
contributions through high-precision decimal arithmetic.

For sufficiently large computed decay-age products,
contributions are treated as numerically negligible.

The implementation uses an adaptive precision strategy
to reduce errors arising from severe cancellation.

These numerical procedures do not change the ideal
exponential differential equation.

However, the computed forward operator is a
finite-precision approximation to that ideal operator.

In particular:

- Mathematical nonzero imprints may round to zero.
- Mathematical derivatives need not describe rounding behaviour.
- Extremely small contributions may be omitted numerically.
- Signed contributions from multiple events may cancel.
- Exact analytical identities do not establish universally
  correctly rounded computational results.

The numerical justification and limitations are established
separately in the numerical analysis document.

[Complete finite-precision numerical analysis](15-numerical-analysis.md)

Relevant implementation:

- [Forward-model implementation](../../src/rbia/models.py)
- [Mathematical input validation](../../src/rbia/_validation.py)
- [Forward-model verification tests](../../tests/test_models.py)

---

## 25. Mathematical Limitations

The exponential imprint framework does not independently
establish that historical physical processes obey
first-order autonomous decay.

The current model assumes:

- Constant decay parameters.
- Nonnegative elapsed times.
- No amplification through negative decay rates.
- Fixed event signatures.
- Fixed candidate event strengths.
- Independent exponential attenuation of event contributions.
- Additive combination of multiple event imprints.

The model does not directly represent:

- Time-dependent decay coefficients.
- Oscillatory historical responses.
- Delayed imprint formation.
- Nonlinear event interactions.
- History-dependent signature directions.
- Self-exciting processes.
- Automatic estimation of unknown decay parameters.
- Continuous historical age reconstruction.

These restrictions define the mathematical scope
of the current exponential forward operator.

---

## 26. Conclusion

The exponential imprint equation

```math
I(t)=I_0e^{-\lambda t}
```

has been derived from a first-order autonomous
initial-value problem.

Existence and uniqueness have been established.

The mathematical analysis has additionally established:

- Sign preservation.
- Attenuation bounds.
- Monotonicity and convexity.
- Continuous semigroup properties.
- Characterisation of exponential attenuation.
- Half-life and fractional attenuation times.
- Asymptotic convergence.
- Logarithmic transformations.
- Differential parameter sensitivity.
- Exact scalar temporal inversion.
- Increasing inverse sensitivity at small imprint magnitudes.
- Strength-age and decay-age confounding.
- Dimensional consistency.
- Multivariate exponential dynamics.

The event-specific exponential imprint therefore takes the form

```math
I_{hej}
=
s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

This establishes the mathematical basis for the
multi-event historical forward operator of RBIA.

The derived results are consequences of the specified
assumptions and established mathematical theory.

They do not constitute proof of universal physical validity,
empirical superiority or mathematical novelty.

---

## Navigation

- [Return to Mathematical Foundations — Section 2](../theory.md#2-exponential-imprint-dynamics)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 01 — Finite Historical Inverse Problem](01-inverse-problem.md)
- [Next: 03 — Multi-Event Forward Operator](03-forward-operator.md)
