
# 03 — Mathematical Construction of the Multi-Event Forward Operator

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 3](../theory.md#3-multi-event-forward-operator)
- [Mathematical proof index](README.md)
- [Previous: Exponential imprint dynamics](02-exponential-dynamics.md)
- [Next: Matrix factorisation and differential sensitivity](04-linear-algebra.md)

---

## 1. Purpose and Mathematical Scope

This document establishes the mathematical construction of the
multi-event historical forward operator underlying Reverse
Bayesian Imprinting Analysis.

The preceding document established the exponential dynamics
of an individual historical imprint.

The present document extends that construction to finite
collections of historical events, multiple observable features
and explicitly specified candidate historical hypotheses.

The mathematical treatment includes:

- Formal parameter spaces.
- Event-specific multivariate imprints.
- Additive superposition.
- Construction of the complete forward operator.
- Existence and uniqueness of expected observations.
- Boundary conditions.
- Signed historical contributions.
- Exact cancellation.
- Bounds on historical imprint magnitudes.
- Linearity in selected model parameters.
- Nonlinearity in elapsed times and decay rates.
- Continuity and differentiability.
- Event permutation invariance.
- Feature transformation properties.
- Common temporal evolution.
- Structural historical ambiguity.
- Dimensional consistency.
- Finite-precision computational limitations.

All mathematical results concern exact real arithmetic unless
explicitly stated otherwise.

Additive superposition and independent exponential attenuation
are modelling assumptions. Their mathematical consequences
do not establish their universal physical validity.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| E | Number of historical events |
| D | Number of observable features |
| h | Candidate historical hypothesis index |
| e | Historical event index |
| j | Observable feature index |
| b | Baseline feature vector |
| A | Signed event signature matrix |
| S | Candidate event-strength matrix |
| T | Candidate event-age matrix |
| λ | Event decay-rate vector |
| aₑ | Signature vector associated with event e |
| sₕₑ | Strength of event e under history h |
| tₕₑ | Elapsed time of event e under history h |
| Iₕₑ | Multivariate imprint of event e under history h |
| wₕₑ | Attenuated event strength |
| mₕ | Expected observation vector under history h |
| M | Complete historical mean matrix |
| F | Historical forward operator |

Vectors are treated as column vectors unless explicitly
stated otherwise.

The exponential function acts on scalar arguments unless an
elementwise matrix operation is explicitly defined.

---

## 3. Construction of the Mathematical Parameter Space

### Definition 3.1 — Index Sets

Let the numbers of historical hypotheses, events and observable
features satisfy

```math
K,E,D\in\mathbb N,\qquad K,E,D\geq1.
```

Define the historical index set

```math
\mathcal I_H=\{1,\ldots,K\}.
```

Define the event index set

```math
\mathcal I_E=\{1,\ldots,E\}.
```

Define the feature index set

```math
\mathcal I_D=\{1,\ldots,D\}.
```

Each candidate historical hypothesis belongs to the finite
historical space

```math
\mathcal H=\{H_1,\ldots,H_K\}.
```

### Definition 3.2 — Baseline Feature Vector

The baseline observation vector is

```math
b=(b_1,\ldots,b_D)^\top\in\mathbb R^D.
```

The baseline represents the expected observable feature values
in the absence of all modelled historical event contributions.

Baseline coordinates may be positive, negative or zero.

The baseline is not required to be the zero vector.

### Definition 3.3 — Signed Event Signature Matrix

Define the event signature matrix by

```math
A=(a_{ej})\in\mathbb R^{E\times D}.
```

The signature associated with event e is the column vector

```math
a_e=(a_{e1},\ldots,a_{eD})^\top.
```

Consequently,

```math
a_e=A_{e,:}^\top.
```

The signature describes the signed feature-level effects
associated with a unit-strength, unattenuated occurrence
of the event.

No restriction requires signature coordinates to be nonnegative.

An event may increase some observable features while decreasing
others.

### Definition 3.4 — Candidate Event-Strength Matrix

Define

```math
S=(s_{he})\in\mathbb R_{\geq0}^{K\times E}.
```

Each entry satisfies

```math
s_{he}\geq0.
```

The quantity sₕₑ represents the strength assigned to event e
under candidate history h.

A zero strength represents an absent or inactive event.

The strength is not a probability and is not required
to be bounded above by one.

### Definition 3.5 — Candidate Event-Age Matrix

Define

```math
T=(t_{he})\in\mathbb R_{\geq0}^{K\times E}.
```

Each entry satisfies

```math
t_{he}\geq0.
```

The quantity tₕₑ represents the elapsed time since event e
under candidate history h.

These values are supplied candidate parameters.

They are not observed timestamps and are not automatically
estimated by the forward operator.

### Definition 3.6 — Event Decay-Rate Vector

Define

```math
\lambda=(\lambda_1,\ldots,\lambda_E)^\top.
```

The decay-rate vector satisfies

```math
\lambda\in\mathbb R_{\geq0}^{E}.
```

Each historical event is assigned a nonnegative decay rate.

The rate associated with an event is shared across candidate
histories in the current exponential forward model.

### Definition 3.7 — Complete Parameter Space

The complete mathematical parameter space is

```math
\Theta=\mathbb R^D\times\mathbb R^{E\times D}\times\mathbb R_{\geq0}^{K\times E}\times\mathbb R_{\geq0}^{K\times E}\times\mathbb R_{\geq0}^{E}.
```

A parameter specification is represented by

```math
\theta=(b,A,S,T,\lambda)\in\Theta.
```

The forward construction maps this parameter specification
to a matrix of expected historical observations.

```math
\mathcal M:\Theta\longrightarrow\mathbb R^{K\times D}.
```

**Equation (1).**

This is the exact mathematical parameter space.

The computational implementation additionally requires
inputs and returned means to satisfy its finite numerical
representation constraints.

---

## 4. Fundamental Modelling Assumptions

### Assumption 4.1 — Fixed Baseline

The baseline is shared across all candidate historical hypotheses.

```math
b^{(h)}=b,\qquad h=1,\ldots,K.
```

Differences between candidate mean vectors arise from their
specified historical event contributions.

### Assumption 4.2 — Fixed Event Signatures

Each event possesses a fixed signed signature vector.

The event signature does not independently change with
elapsed time or candidate history.

### Assumption 4.3 — Exponential Event Attenuation

Each event contribution follows the exponential imprint
law established in the preceding mathematical document.

For candidate history h and event e, the initial imprint is

```math
I_{he}(0)=s_{he}a_e.
```

Its subsequent evolution satisfies

```math
\frac{dI_{he}(u)}{du}=-\lambda_e I_{he}(u).
```

Here u is the elapsed-time variable for the individual event.

The unique solution is

```math
I_{he}(u)=s_{he}a_e e^{-\lambda_e u}.
```

See [Exponential Imprint Dynamics](02-exponential-dynamics.md)
for the complete existence and uniqueness proof.

### Assumption 4.4 — Uncoupled Event Dynamics

The differential equation governing one event contribution
does not explicitly depend on another event contribution.

For each event e,

```math
I_{he}'(u)=-\lambda_e I_{he}(u).
```

There are no cross-event interaction terms in this equation.

This is a deterministic dynamical assumption.

It does not imply statistical independence between the
occurrences of historical events.

Candidate histories may encode arbitrary permitted
co-occurrences of events through their supplied strengths
and ages.

### Assumption 4.5 — Additive Superposition

The expected observable vector is obtained by adding the
baseline and all individual historical event contributions.

```math
m_h=b+\sum_{e=1}^{E}I_{he}(t_{he}).
```

This assumption excludes explicit nonlinear interaction
terms between historical event contributions.

The additive construction is not derived from Bayesian
inference. It specifies the forward model to which Bayesian
inference is subsequently applied.

---

## 5. Event-Specific Multivariate Imprints

### Definition 5.1 — Remaining Event Imprint

For candidate history h and event e, define the remaining
event imprint by evaluating the individual exponential
solution at its specified candidate age:

```math
I_{he}=I_{he}(t_{he}).
```

Substituting the exponential solution,

```math
I_{he}=s_{he}a_e e^{-\lambda_e t_{he}}.
```

The contribution to individual observable feature j is

```math
I_{hej}=s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

**Equation (2).**

### Proposition 5.1 — Well-Defined Event Contributions

For every finite admissible mathematical parameter
specification, each event imprint is a finite vector in
the observation space.

### Proof

The signature satisfies

```math
a_e\in\mathbb R^D.
```

The event strength is finite and nonnegative.

The decay-age product satisfies

```math
\lambda_e t_{he}\geq0.
```

Therefore, the attenuation factor satisfies

```math
0<e^{-\lambda_e t_{he}}\leq1.
```

The product

```math
s_{he}e^{-\lambda_e t_{he}}
```

is consequently a finite nonnegative real number.

Multiplication of a finite real vector by a finite real
scalar produces another finite real vector.

Hence,

```math
I_{he}=s_{he}a_e e^{-\lambda_e t_{he}}\in\mathbb R^D.
```

**Q.E.D.**

This proposition concerns exact real arithmetic.

A mathematically finite real value need not be representable
as a finite binary64 floating-point value.

---

## 6. Attenuated Event Strength

### Definition 6.1

Define the remaining or attenuated strength of event e
under candidate history h by

```math
w_{he}=s_{he}e^{-\lambda_e t_{he}}.
```

The event imprint becomes

```math
I_{he}=w_{he}a_e.
```

The coordinate-level representation is

```math
I_{hej}=w_{he}a_{ej}.
```

### Proposition 6.1 — Attenuated Strength Bounds

For every admissible event strength, age and decay rate,

```math
0\leq w_{he}\leq s_{he}.
```

### Proof

The exponential attenuation satisfies

```math
0<e^{-\lambda_e t_{he}}\leq1.
```

Multiplying the inequality by the nonnegative strength
preserves its direction:

```math
0\leq s_{he}e^{-\lambda_e t_{he}}\leq s_{he}.
```

By definition,

```math
w_{he}=s_{he}e^{-\lambda_e t_{he}}.
```

Consequently,

```math
0\leq w_{he}\leq s_{he}.
```

**Q.E.D.**

### Corollary 6.1 — Strict Attenuation

If

```math
s_{he}>0,\qquad \lambda_e>0,\qquad t_{he}>0,
```

then

```math
0<w_{he}<s_{he}.
```

### Corollary 6.2 — Preservation of Active Event Status

For finite mathematical parameters,

```math
w_{he}=0\iff s_{he}=0.
```

### Proof

The exponential attenuation factor is strictly positive
for every finite decay-age product.

Therefore,

```math
s_{he}e^{-\lambda_e t_{he}}=0
```

if and only if

```math
s_{he}=0.
```

**Q.E.D.**

This does not imply that every active event has a nonzero
observable imprint.

An active event may possess an identically zero signature,
or its contribution may be cancelled by other events.

Additionally, finite-precision truncation and underflow
may produce computed zero attenuation for a positive
mathematical strength.

---

## 7. Derivation of the Complete Historical Forward Operator

### Theorem 7.1 — Multi-Event Superposition

Under the individual exponential dynamics and additive
superposition assumptions, the expected observation vector
associated with candidate history h is

```math
m_h=b+\sum_{e=1}^{E}s_{he}a_e e^{-\lambda_e t_{he}}.
```

### Proof

By Assumption 4.5,

```math
m_h=b+\sum_{e=1}^{E}I_{he}(t_{he}).
```

The individual event solution established by exponential
imprint dynamics is

```math
I_{he}(t_{he})=s_{he}a_e e^{-\lambda_e t_{he}}.
```

Substituting every individual solution into the
superposition equation gives

```math
m_h=b+\sum_{e=1}^{E}s_{he}a_e e^{-\lambda_e t_{he}}.
```

Every event contribution belongs to the same observation
vector space.

The finite vector sum is therefore well-defined.

**Q.E.D.**

### Corollary 7.1 — Coordinate-Level Forward Equation

For every historical index h and feature index j,

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}\exp(-\lambda_e t_{he}).
```

**Equation (3).**

### Proof

From Theorem 7.1,

```math
m_h=b+\sum_{e=1}^{E}s_{he}a_e e^{-\lambda_e t_{he}}.
```

Taking coordinate j of both sides yields

```math
(m_h)_j=(b)_j+\sum_{e=1}^{E}s_{he}(a_e)_j e^{-\lambda_e t_{he}}.
```

Using

```math
(m_h)_j=m_{hj},\qquad (b)_j=b_j,\qquad (a_e)_j=a_{ej},
```

we obtain

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

**Q.E.D.**

Equation (3) is the fundamental exponential forward-model
equation implemented by RBIA's `exponential_means` function.

---

## 8. Construction of the Complete Historical Mean Matrix

### Definition 8.1

The complete historical mean matrix is defined by

```math
M=(m_{hj})\in\mathbb R^{K\times D}.
```

Its h-th row contains the transpose of the expected
observation vector under history h:

```math
M_{h,:}=m_h^\top.
```

### Theorem 8.1 — Dimensional Consistency of the Mean Matrix

Given the parameter dimensions

```math
b\in\mathbb R^D,
```

```math
A\in\mathbb R^{E\times D},
```

```math
S,T\in\mathbb R_{\geq0}^{K\times E},
```

and

```math
\lambda\in\mathbb R_{\geq0}^{E},
```

the resulting historical mean matrix has exactly
K rows and D columns.

### Proof

For each historical index

```math
h\in\{1,\ldots,K\},
```

Theorem 7.1 constructs one expected observation vector

```math
m_h\in\mathbb R^D.
```

Each such vector contains exactly D feature coordinates.

There are exactly K candidate historical hypotheses.

Arranging the transposed expected observation vectors as
successive rows therefore produces a matrix with K rows
and D columns.

Consequently,

```math
M\in\mathbb R^{K\times D}.
```

**Q.E.D.**

### Corollary 8.1 — Single-Event Forward Model

When

```math
E=1,
```

the complete forward equation reduces to

```math
m_{hj}=b_j+s_{h1}a_{1j}e^{-\lambda_1t_{h1}}.
```

### Corollary 8.2 — Univariate Forward Model

When

```math
D=1,
```

the expected observation associated with each history
is a scalar.

The historical mean matrix then has shape

```math
M\in\mathbb R^{K\times1}.
```

### Corollary 8.3 — Single Candidate History

When

```math
K=1,
```

the forward operator constructs a single expected
observation vector.

The resulting mean matrix has shape

```math
M\in\mathbb R^{1\times D}.
```

Subsequent Bayesian inference assigns probability one
to that history because it is the only candidate.

---

## 9. Existence and Uniqueness of the Forward Construction

### Theorem 9.1

For every admissible finite mathematical parameter
specification, the exponential forward construction
produces one uniquely determined historical mean matrix.

### Proof

Fix

```math
\theta=(b,A,S,T,\lambda)\in\Theta.
```

For each candidate history h and event e, the parameters
determine a unique exponential attenuation factor:

```math
g_{he}=e^{-\lambda_e t_{he}}.
```

They consequently determine a unique attenuated strength:

```math
w_{he}=s_{he}g_{he}.
```

The corresponding event signature is fixed.

Therefore, each event contribution

```math
I_{he}=w_{he}a_e
```

is uniquely determined.

The baseline vector is also fixed.

The finite sum

```math
m_h=b+\sum_{e=1}^{E}I_{he}
```

therefore determines exactly one mean vector for every
candidate history.

Assembling these uniquely determined vectors gives
exactly one matrix M.

Hence the mathematical forward construction exists and
is single-valued.

**Q.E.D.**

### Remark 9.1 — Forward Uniqueness Does Not Imply Inverse Uniqueness

The theorem establishes uniqueness of the expected
observation matrix given fixed parameters.

It does not establish that a given expected observation
matrix uniquely determines its generating parameters.

Distinct parameter specifications may produce identical
historical means.

Therefore, the forward construction may be well-defined
without being invertible.

---

## 10. Mathematical Boundary Conditions

### Proposition 10.1 — Absent Event

If

```math
s_{he}=0,
```

then

```math
I_{hej}=0
```

for every observable feature j.

### Proof

Substitution gives

```math
I_{hej}=0\cdot a_{ej}e^{-\lambda_e t_{he}}=0.
```

The event contributes nothing to the expected observation.

**Q.E.D.**

### Proposition 10.2 — Zero Event Age

If

```math
t_{he}=0,
```

then

```math
I_{hej}=s_{he}a_{ej}.
```

### Proof

Substituting zero elapsed time,

```math
I_{hej}=s_{he}a_{ej}e^{-\lambda_e\cdot0}.
```

Since

```math
e^0=1,
```

we obtain

```math
I_{hej}=s_{he}a_{ej}.
```

**Q.E.D.**

### Proposition 10.3 — Persistent Event Imprint

If

```math
\lambda_e=0,
```

then

```math
I_{hej}=s_{he}a_{ej}.
```

### Proof

Substituting zero decay,

```math
I_{hej}=s_{he}a_{ej}e^{-0\cdot t_{he}}.
```

Therefore,

```math
I_{hej}=s_{he}a_{ej}.
```

The event contribution is independent of its candidate age.

**Q.E.D.**

### Proposition 10.4 — Zero Feature Signature

If

```math
a_{ej}=0,
```

then

```math
I_{hej}=0.
```

### Proof

Direct substitution gives

```math
I_{hej}=s_{he}\cdot0\cdot e^{-\lambda_e t_{he}}=0.
```

**Q.E.D.**

### Corollary 10.1 — Completely Unobservable Event

If an event possesses an identically zero signature vector,

```math
a_e=0,
```

then

```math
I_{he}=0
```

for every candidate history.

Changing the strength or age of such an event cannot
change the forward-model means.

### Proposition 10.5 — No-Event Historical Hypothesis

Suppose all event strengths vanish under candidate history h:

```math
s_{he}=0,\qquad e=1,\ldots,E.
```

Then

```math
m_h=b.
```

### Proof

Every event contribution vanishes by Proposition 10.1.

Consequently,

```math
m_h=b+\sum_{e=1}^{E}0=b.
```

**Q.E.D.**

### Corollary 10.2 — Equivalent No-Event Histories

If two candidate histories possess zero strengths for
all modelled events, then

```math
m_a=m_b=b.
```

Under the shared Gaussian observation model, their
conditional observation distributions are identical.

The distinction between their labels cannot be resolved
through the modelled observations alone.

---

## 11. Scalar Decay Broadcasting and Default Strengths

### Proposition 11.1 — Shared Scalar Decay

Suppose a single nonnegative decay parameter λ is
assigned to every event.

Define

```math
\lambda_e=\lambda,\qquad e=1,\ldots,E.
```

The forward model becomes

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda t_{he}}.
```

### Proof

Substitute the common decay value into each event term
of Equation (3).

The resulting expression is precisely the stated formula.

**Q.E.D.**

This corresponds to scalar decay broadcasting in
`exponential_means`.

### Proposition 11.2 — Unit-Strength Default

When the event-strength matrix is omitted, RBIA assigns

```math
s_{he}=1
```

for every history and event.

The corresponding mathematical model is

```math
m_{hj}=b_j+\sum_{e=1}^{E}a_{ej}e^{-\lambda_e t_{he}}.
```

### Proof

Substitute unit strength into Equation (3):

```math
m_{hj}=b_j+\sum_{e=1}^{E}1\cdot a_{ej}e^{-\lambda_e t_{he}}.
```

Removing multiplication by one yields the required result.

**Q.E.D.**

### Remark 11.1 — Default Strengths Do Not Represent Absence

Omitting event strengths does not produce a no-event history.

It assigns unit strength to every supplied event in every
candidate history.

An absent event must be explicitly represented by
zero strength.

---

## 12. Signed Historical Contributions

### Proposition 12.1 — Preservation of Signature Sign

For an active event with

```math
s_{he}>0,
```

the sign of its feature-level contribution is identical
to the sign of its corresponding signature coordinate:

```math
\mathrm{sign}(I_{hej})=\mathrm{sign}(a_{ej}).
```

### Proof

By definition,

```math
I_{hej}=s_{he}e^{-\lambda_e t_{he}}a_{ej}.
```

The scalar factor satisfies

```math
s_{he}e^{-\lambda_e t_{he}}>0.
```

Multiplication by a strictly positive scalar preserves sign.

Therefore,

```math
\mathrm{sign}(I_{hej})=\mathrm{sign}(a_{ej}).
```

**Q.E.D.**

### Corollary 12.1 — Positive Historical Contribution

If

```math
s_{he}>0,\qquad a_{ej}>0,
```

then

```math
I_{hej}>0.
```

The event increases the expected feature relative to
what that feature would be without the event, holding
all other contributions fixed.

### Corollary 12.2 — Negative Historical Contribution

If

```math
s_{he}>0,\qquad a_{ej}<0,
```

then

```math
I_{hej}<0.
```

The event decreases the expected feature relative to
what that feature would be without the event, holding
all other contributions fixed.

### Remark 12.1

Event strengths are nonnegative.

Negative effects are represented by signed event signatures,
not by negative strength parameters.

---

## 13. Exact Cancellation of Historical Contributions

### Theorem 13.1 — Cancellation of Opposing Event Effects

Suppose two events e and f under candidate history h satisfy

```math
I_{he}=-I_{hf}.
```

Then their combined contribution is zero.

### Proof

Adding the two event vectors gives

```math
I_{he}+I_{hf}=I_{he}-I_{he}=0.
```

Therefore, their combined contribution to the mean
vector vanishes.

**Q.E.D.**

### Proposition 13.1 — Coordinate-Level Cancellation Condition

Two event contributions cancel on feature j precisely when

```math
w_{he}a_{ej}+w_{hf}a_{fj}=0.
```

Equivalently,

```math
s_{he}a_{ej}e^{-\lambda_e t_{he}}=-s_{hf}a_{fj}e^{-\lambda_f t_{hf}}.
```

### Proof

The combined contribution of the two events is

```math
I_{hej}+I_{hfj}.
```

Substituting the attenuated-strength representation gives

```math
w_{he}a_{ej}+w_{hf}a_{fj}.
```

This expression vanishes if and only if the two terms
are exact negatives of one another.

Substituting the definitions of both attenuated strengths
gives the equivalent exponential expression.

**Q.E.D.**

### Theorem 13.2 — Baseline Recovery Through Cancellation

A candidate history produces the baseline mean exactly if
and only if the sum of all its event contributions is zero:

```math
m_h=b\iff\sum_{e=1}^{E}w_{he}a_e=0.
```

### Proof

The forward equation is

```math
m_h=b+\sum_{e=1}^{E}w_{he}a_e.
```

Subtracting the baseline vector from both sides gives

```math
m_h-b=\sum_{e=1}^{E}w_{he}a_e.
```

Therefore,

```math
m_h=b
```

if and only if

```math
\sum_{e=1}^{E}w_{he}a_e=0.
```

**Q.E.D.**

### Remark 13.1 — Absence Is Not Equivalent to Zero Net Imprint

A mean equal to the baseline does not necessarily establish
that no historical events occurred.

Multiple active events may produce an exactly cancelling
net imprint.

Thus,

```math
m_h=b
```

does not generally imply

```math
s_{he}=0
```

for every event.

This is an important structural limitation of the additive
forward model.

A no-event history and a history containing cancelling
events may be observationally indistinguishable.

### Remark 13.2 — Mathematical and Numerical Cancellation

The cancellation results above concern exact real arithmetic.

In floating-point computation, subtraction or addition of
large opposing contributions may produce substantial
relative error in the remaining small result.

RBIA uses adaptive Decimal precision to mitigate severe
numerical cancellation.

The corresponding numerical analysis is developed in

[Finite-Precision Numerical Analysis](15-numerical-analysis.md).

---

## 14. Bounds on Historical Imprint Magnitudes

### Theorem 14.1 — Coordinate-Level Magnitude Bound

For every candidate history h and observable feature j,

```math
|m_{hj}-b_j|\leq\sum_{e=1}^{E}s_{he}|a_{ej}|e^{-\lambda_e t_{he}}.
```

Furthermore,

```math
|m_{hj}-b_j|\leq\sum_{e=1}^{E}s_{he}|a_{ej}|.
```

### Proof

From the forward model,

```math
m_{hj}-b_j=\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

Taking absolute values,

```math
|m_{hj}-b_j|=\left|\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}\right|.
```

By the triangle inequality,

```math
|m_{hj}-b_j|\leq\sum_{e=1}^{E}|s_{he}a_{ej}e^{-\lambda_e t_{he}}|.
```

Both the strengths and attenuation factors are nonnegative.

Therefore,

```math
|s_{he}a_{ej}e^{-\lambda_e t_{he}}|=s_{he}|a_{ej}|e^{-\lambda_e t_{he}}.
```

Substituting,

```math
|m_{hj}-b_j|\leq\sum_{e=1}^{E}s_{he}|a_{ej}|e^{-\lambda_e t_{he}}.
```

Since every attenuation factor is at most one,

```math
s_{he}|a_{ej}|e^{-\lambda_e t_{he}}\leq s_{he}|a_{ej}|.
```

Summing over events gives

```math
|m_{hj}-b_j|\leq\sum_{e=1}^{E}s_{he}|a_{ej}|.
```

**Q.E.D.**

### Theorem 14.2 — Multivariate Norm Bound

For any norm on the observation vector space,

```math
\|m_h-b\|\leq\sum_{e=1}^{E}s_{he}e^{-\lambda_e t_{he}}\|a_e\|.
```

Consequently,

```math
\|m_h-b\|\leq\sum_{e=1}^{E}s_{he}\|a_e\|.
```

### Proof

The vector forward equation gives

```math
m_h-b=\sum_{e=1}^{E}w_{he}a_e.
```

Applying the triangle inequality,

```math
\|m_h-b\|\leq\sum_{e=1}^{E}\|w_{he}a_e\|.
```

By absolute homogeneity of a norm,

```math
\|w_{he}a_e\|=|w_{he}|\|a_e\|.
```

Since attenuated strengths are nonnegative,

```math
|w_{he}|=w_{he}.
```

Consequently,

```math
\|m_h-b\|\leq\sum_{e=1}^{E}w_{he}\|a_e\|.
```

Substituting the exponential strength representation gives

```math
\|m_h-b\|\leq\sum_{e=1}^{E}s_{he}e^{-\lambda_e t_{he}}\|a_e\|.
```

Using

```math
e^{-\lambda_e t_{he}}\leq1,
```

establishes the final bound.

**Q.E.D.**

### Corollary 14.1 — Bound on the Complete Expected Observation

By the triangle inequality,

```math
\|m_h\|\leq\|b\|+\sum_{e=1}^{E}s_{he}\|a_e\|.
```

This is a bound conditional on the supplied finite
strengths and signatures.

The complete admissible parameter space is not globally
bounded because strengths and signatures are unrestricted
above.

---

## 15. Geometric Structure of Additive Historical Imprints

### Definition 15.1 — Historical Displacement

Define the displacement of the historical mean from the
baseline by

```math
v_h=m_h-b.
```

The displacement satisfies

```math
v_h=\sum_{e=1}^{E}w_{he}a_e.
```

### Theorem 15.1 — Conic Representation

Every historical displacement belongs to the nonnegative
cone generated by the event signature vectors:

```math
v_h\in\mathcal C(A),
```

where

```math
\mathcal C(A)=\left\{\sum_{e=1}^{E}c_ea_e:c_e\geq0\right\}.
```

### Proof

By the forward equation,

```math
v_h=\sum_{e=1}^{E}w_{he}a_e.
```

Proposition 6.1 establishes

```math
w_{he}\geq0.
```

Therefore, vₕ is a nonnegative linear combination of the
signature vectors.

By the definition of the generated cone,

```math
v_h\in\mathcal C(A).
```

**Q.E.D.**

### Corollary 15.1 — Translated Cone

All expected historical observations belong to the
baseline-translated signature cone:

```math
m_h\in b+\mathcal C(A).
```

### Corollary 15.2 — Signature Subspace Containment

Because the nonnegative cone is contained in the linear
span of its generating vectors,

```math
v_h\in\mathrm{span}\{a_1,\ldots,a_E\}.
```

Consequently,

```math
m_h\in b+\mathrm{span}\{a_1,\ldots,a_E\}.
```

The historical mean vectors cannot leave the affine
subspace generated by the baseline and event signatures.

### Remark 15.1 — Finite Candidate Set

The actual RBIA candidate mean set contains only the
explicitly specified historical hypotheses.

It is therefore a finite subset of the translated cone.

The existence of additional points within the cone does
not mean those points correspond to candidate histories
available to the model.

### Remark 15.2 — Conic Rather Than Convex Combination

The attenuated strengths are nonnegative but do not
necessarily satisfy

```math
\sum_{e=1}^{E}w_{he}=1.
```

The event displacement is therefore a conic combination,
not generally a convex combination.

The linear-algebraic consequences of this structure are
developed in

[Matrix Factorisation and Differential Sensitivity](04-linear-algebra.md).

---

## 16. Linearity with Respect to Event Strengths

Fix a candidate history h, baseline, signatures, ages
and decay rates.

Define the baseline-subtracted forward mapping

```math
G_h(s)=\sum_{e=1}^{E}s_ea_e e^{-\lambda_e t_{he}},
```

where

```math
s=(s_1,\ldots,s_E)^\top.
```

### Theorem 16.1 — Strength Additivity

For any admissible nonnegative strength vectors s and r,

```math
G_h(s+r)=G_h(s)+G_h(r).
```

### Proof

By definition,

```math
G_h(s+r)=\sum_{e=1}^{E}(s_e+r_e)a_e e^{-\lambda_e t_{he}}.
```

Distributing each sum,

```math
G_h(s+r)=\sum_{e=1}^{E}s_ea_e e^{-\lambda_e t_{he}}+\sum_{e=1}^{E}r_ea_e e^{-\lambda_e t_{he}}.
```

Recognising the separate forward mappings,

```math
G_h(s+r)=G_h(s)+G_h(r).
```

**Q.E.D.**

### Theorem 16.2 — Strength Homogeneity

For any nonnegative scalar c,

```math
G_h(cs)=cG_h(s).
```

### Proof

Substitution gives

```math
G_h(cs)=\sum_{e=1}^{E}cs_ea_e e^{-\lambda_e t_{he}}.
```

Because c is independent of the event index,

```math
G_h(cs)=c\sum_{e=1}^{E}s_ea_e e^{-\lambda_e t_{he}}.
```

Therefore,

```math
G_h(cs)=cG_h(s).
```

**Q.E.D.**

### Corollary 16.1 — Linear Extension

The same formula defines a linear mapping on the complete
real strength vector space.

However, the admissible RBIA strength domain is restricted
to nonnegative vectors.

On that domain, the mapping preserves addition and
nonnegative scalar multiplication.

The complete expected observation map

```math
m_h(s)=b+G_h(s)
```

is affine in the strength vector.

It is linear only when the baseline is zero.

### Corollary 16.2 — Common Strength Scaling

If every event strength under a candidate history is
multiplied by the same nonnegative constant c, then

```math
m_h'-b=c(m_h-b).
```

Equivalently,

```math
m_h'=b+c(m_h-b).
```

The displacement from the baseline scales linearly.

The baseline itself remains unchanged.

---

## 17. Linearity with Respect to Event Signatures

Fix the strengths, ages, decay rates and baseline.

Define

```math
G_h(A)=\sum_{e=1}^{E}w_{he}a_e.
```

### Theorem 17.1 — Signature Linearity

For arbitrary signature matrices A and B of identical
dimensions and arbitrary real constants α and β,

```math
G_h(\alpha A+\beta B)=\alpha G_h(A)+\beta G_h(B).
```

### Proof

Let aₑ and bₑ denote the respective signature vectors
of event e in the two matrices.

Then

```math
G_h(\alpha A+\beta B)=\sum_{e=1}^{E}w_{he}(\alpha a_e+\beta b_e).
```

Distributing the scalar factors,

```math
G_h(\alpha A+\beta B)=\sum_{e=1}^{E}\alpha w_{he}a_e+\sum_{e=1}^{E}\beta w_{he}b_e.
```

Extracting the constants,

```math
G_h(\alpha A+\beta B)=\alpha\sum_{e=1}^{E}w_{he}a_e+\beta\sum_{e=1}^{E}w_{he}b_e.
```

Therefore,

```math
G_h(\alpha A+\beta B)=\alpha G_h(A)+\beta G_h(B).
```

**Q.E.D.**

### Remark 17.1 — Joint Parameter Dependence

Although the forward displacement is separately linear
in the strengths and signatures, it is not jointly linear
in both parameter collections.

For fixed ages and decay rates, the dependence on
strengths and signatures is bilinear.

For example, scaling both strengths and signatures by
a positive constant c scales the displacement by c squared:

```math
G_h(cS,cA)=c^2G_h(S,A).
```

The distinction between separate linearity and joint
linearity is mathematically important.

---

## 18. Nonlinearity with Respect to Elapsed Time and Decay

For an individual nonzero event contribution,

```math
I(t)=sae^{-\lambda t}.
```

### Proposition 18.1 — Nonlinearity in Elapsed Time

If

```math
sa\neq0,\qquad \lambda>0,
```

the imprint is not an affine function of elapsed time.

### Proof

Differentiate the imprint twice:

```math
\frac{dI}{dt}=-\lambda sae^{-\lambda t}.
```

Differentiating again,

```math
\frac{d^2I}{dt^2}=\lambda^2sae^{-\lambda t}.
```

Under the stated assumptions,

```math
\frac{d^2I}{dt^2}\neq0
```

for every finite elapsed time.

Every twice-differentiable affine function has identically
zero second derivative.

Consequently, the imprint is not affine in elapsed time.

**Q.E.D.**

### Proposition 18.2 — Nonlinearity in Decay Rate

For fixed positive elapsed time and nonzero initial
imprint, the individual event contribution is nonlinear
in the decay rate.

### Proof

Treat the imprint as a function of λ:

```math
I(\lambda)=sae^{-\lambda t}.
```

Differentiating twice,

```math
\frac{\partial^2I}{\partial\lambda^2}=t^2sae^{-\lambda t}.
```

If

```math
t>0,\qquad sa\neq0,
```

the second derivative is nonzero.

Thus the dependence on the decay rate is not affine.

**Q.E.D.**

### Remark 18.1 — Consequences for Parameter Calibration

The model is affine in the baseline, separately linear
in selected strength and signature parameters, and
generally nonlinear in ages and decay rates.

Joint calibration of unknown parameters can therefore
constitute a nonlinear inverse problem.

RBIA v0.1.3 does not automatically perform that calibration.

---

## 19. Continuity and Differentiability

### Theorem 19.1 — Continuity of the Forward Construction

The mathematical forward construction

```math
\mathcal M:\Theta\longrightarrow\mathbb R^{K\times D}
```

is continuous.

### Proof

Each coordinate is

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

Coordinate projections of the parameter space are continuous.

The multiplication operation

```math
(\lambda_e,t_{he})\longmapsto\lambda_e t_{he}
```

is continuous.

The real exponential function is continuous.

Consequently,

```math
(\lambda_e,t_{he})\longmapsto e^{-\lambda_e t_{he}}
```

is continuous.

Products of continuous real-valued functions are continuous.

Therefore,

```math
(s_{he},a_{ej},\lambda_e,t_{he})\longmapsto s_{he}a_{ej}e^{-\lambda_e t_{he}}
```

is continuous.

Finite sums of continuous functions remain continuous.

Adding the baseline preserves continuity.

Thus every coordinate function mₕⱼ is continuous.

Since the output matrix contains finitely many coordinates,
the complete matrix-valued forward construction is continuous.

**Q.E.D.**

### Corollary 19.1 — Sequential Stability

Let a sequence of admissible parameter specifications satisfy

```math
\theta_n\longrightarrow\theta.
```

Then

```math
\mathcal M(\theta_n)\longrightarrow\mathcal M(\theta).
```

### Theorem 19.2 — Smooth Extension

The exact exponential forward equation admits a smooth
extension to the unrestricted real parameter coordinates.

### Proof

The coordinate functions consist exclusively of finite
sums, products and compositions of polynomial functions
and the real exponential function.

Each of these constituent functions is infinitely
differentiable.

Finite sums, products and compositions of infinitely
differentiable functions remain infinitely differentiable.

Therefore, each forward-model coordinate admits an
infinitely differentiable extension.

Consequently, the complete matrix-valued extension
is infinitely differentiable.

**Q.E.D.**

The nonnegative restrictions on strengths, elapsed times
and decay rates remain part of the actual model domain.

Derivatives at domain boundaries may be interpreted
one-sidedly or through the smooth extension.

The detailed Jacobian and differential sensitivity
calculations are developed in

[Matrix Factorisation and Differential Sensitivity](04-linear-algebra.md).

### Remark 19.1 — Mathematical Smoothness and Numerical Behaviour

The smoothness theorem applies to the exact analytical
forward law.

It does not imply that the implemented finite-precision
mapping is differentiable.

Rounding, truncation and adaptive numerical precision
may introduce discontinuities in the computed mapping.

---

## 20. Event Permutation Invariance

### Theorem 20.1

The complete forward model is invariant under consistent
permutation of event indices.

### Proof

Let

```math
\rho:\{1,\ldots,E\}\longrightarrow\{1,\ldots,E\}
```

be a bijection of the event index set.

Define the reordered event parameters by

```math
a'_{ej}=a_{\rho(e),j},
```

```math
s'_{he}=s_{h,\rho(e)},
```

```math
t'_{he}=t_{h,\rho(e)},
```

and

```math
\lambda'_e=\lambda_{\rho(e)}.
```

The reordered forward equation is

```math
m'_{hj}=b_j+\sum_{e=1}^{E}s'_{he}a'_{ej}e^{-\lambda'_e t'_{he}}.
```

Substituting the reordered parameters,

```math
m'_{hj}=b_j+\sum_{e=1}^{E}s_{h,\rho(e)}a_{\rho(e),j}e^{-\lambda_{\rho(e)}t_{h,\rho(e)}}.
```

Because ρ is a bijection, every original event index
appears exactly once in the sum.

Reindexing the finite sum therefore gives

```math
m'_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

The right-hand side is the original expected value.

Hence,

```math
m'_{hj}=m_{hj}
```

for every history and feature.

Consequently,

```math
M'=M.
```

**Q.E.D.**

### Remark 20.1 — Event Index Order Versus Chronological Order

Permuting the event index order does not change the
mathematical forward model when all associated parameters
are permuted consistently.

This does not mean that changing the elapsed time
associated with a specific event leaves the model unchanged.

Event ages can encode chronological differences.

What the additive model does not explicitly encode is
an additional order-dependent interaction between events.

The invariance result is exact in real arithmetic.
Different computational summation orders may introduce
small finite-precision differences.

---

## 21. Baseline Translation and Feature Transformation

### Theorem 21.1 — Baseline Translation

Let c be an arbitrary fixed feature vector and define
a translated baseline

```math
b'=b+c.
```

If all historical event parameters remain unchanged,
then the corresponding expected observation vector is

```math
m_h'=m_h+c.
```

### Proof

The translated forward equation is

```math
m_h'=b+c+\sum_{e=1}^{E}w_{he}a_e.
```

Rearranging,

```math
m_h'=\left(b+\sum_{e=1}^{E}w_{he}a_e\right)+c.
```

By the definition of the original mean vector,

```math
m_h'=m_h+c.
```

**Q.E.D.**

### Corollary 21.1 — Preservation of Pairwise Mean Differences

Under a common baseline translation,

```math
m_a'-m_b'=m_a-m_b.
```

### Proof

Substituting the translated means gives

```math
m_a'-m_b'=(m_a+c)-(m_b+c).
```

Cancelling the common translation,

```math
m_a'-m_b'=m_a-m_b.
```

**Q.E.D.**

### Theorem 21.2 — Linear Feature Transformation

Let

```math
L\in\mathbb R^{D'\times D}
```

be a linear transformation of the feature vector space.

Define

```math
b'=Lb
```

and

```math
a'_e=La_e.
```

The transformed forward model satisfies

```math
m_h'=Lm_h.
```

### Proof

By the transformed forward equation,

```math
m_h'=b'+\sum_{e=1}^{E}w_{he}a'_e.
```

Substituting the transformed baseline and signatures,

```math
m_h'=Lb+\sum_{e=1}^{E}w_{he}La_e.
```

Using linearity of L,

```math
m_h'=L\left(b+\sum_{e=1}^{E}w_{he}a_e\right).
```

Hence,

```math
m_h'=Lm_h.
```

**Q.E.D.**

### Remark 21.1 — Restriction Imposed by the Observation Model

The forward mean transformation is valid for any compatible
linear feature map.

However, transforming Gaussian observations also transforms
their covariance:

```math
\Sigma'=L\Sigma L^\top.
```

Even when the original covariance is diagonal, the
transformed covariance need not be diagonal.

Therefore, arbitrary linear feature transformations do
not necessarily preserve the observation-model assumptions
supported by RBIA v0.1.3.

Forward-model equivariance must be distinguished from
posterior invariance.

---

## 22. Common Temporal Evolution of Multiple Events

Suppose a candidate historical configuration is fixed at
a reference observation time.

Consider an additional elapsed time u during which:

- No new historical events occur.
- Existing event strengths remain fixed.
- Signatures remain fixed.
- Decay rates remain constant.
- The baseline remains constant.

The updated candidate age of every event is

```math
t_{he}(u)=t_{he}+u,\qquad u\geq0.
```

### Definition 22.1 — Evolving Historical Mean

The corresponding expected observation vector is

```math
m_h(u)=b+\sum_{e=1}^{E}s_{he}a_e e^{-\lambda_e(t_{he}+u)}.
```

Using the exponential product identity,

```math
m_h(u)=b+\sum_{e=1}^{E}s_{he}a_e e^{-\lambda_e t_{he}}e^{-\lambda_e u}.
```

Therefore,

```math
m_h(u)=b+\sum_{e=1}^{E}I_{he}e^{-\lambda_e u}.
```

### Theorem 22.1 — Common Temporal Derivative

The derivative of the evolving mean vector is

```math
\frac{dm_h(u)}{du}=-\sum_{e=1}^{E}\lambda_e I_{he}e^{-\lambda_e u}.
```

### Proof

Differentiate the evolving mean equation:

```math
\frac{dm_h(u)}{du}=\frac{db}{du}+\sum_{e=1}^{E}I_{he}\frac{d}{du}e^{-\lambda_e u}.
```

The baseline is constant, so

```math
\frac{db}{du}=0.
```

The individual exponential derivative is

```math
\frac{d}{du}e^{-\lambda_e u}=-\lambda_e e^{-\lambda_e u}.
```

Substitution gives

```math
\frac{dm_h(u)}{du}=-\sum_{e=1}^{E}\lambda_e I_{he}e^{-\lambda_e u}.
```

**Q.E.D.**

### Corollary 22.1 — Common Decay Rate

If every event possesses the same decay rate,

```math
\lambda_e=\lambda,
```

then

```math
m_h(u)-b=e^{-\lambda u}(m_h(0)-b).
```

### Proof

The evolving displacement is

```math
m_h(u)-b=\sum_{e=1}^{E}I_{he}e^{-\lambda u}.
```

Since the attenuation factor is common across events,

```math
m_h(u)-b=e^{-\lambda u}\sum_{e=1}^{E}I_{he}.
```

At the reference observation time,

```math
m_h(0)-b=\sum_{e=1}^{E}I_{he}.
```

Substituting yields

```math
m_h(u)-b=e^{-\lambda u}(m_h(0)-b).
```

**Q.E.D.**

### Corollary 22.2 — Common-Rate Differential Equation

Under a common decay rate, the aggregate mean displacement
satisfies

```math
\frac{dm_h(u)}{du}=-\lambda(m_h(u)-b).
```

Thus a collection of events sharing the same decay rate
can be represented by one aggregate exponentially decaying
displacement.

This simplification does not generally hold when event
decay rates differ.

---

## 23. Asymptotic Behaviour of Multiple Events

### Theorem 23.1 — Convergence to the Baseline

If every event has strictly positive decay rate,

```math
\lambda_e>0,\qquad e=1,\ldots,E,
```

then under the common temporal evolution defined in Section 22,

```math
\lim_{u\to\infty}m_h(u)=b.
```

### Proof

The evolving mean vector is

```math
m_h(u)=b+\sum_{e=1}^{E}I_{he}e^{-\lambda_e u}.
```

For each event,

```math
\lambda_e>0
```

implies

```math
\lim_{u\to\infty}e^{-\lambda_e u}=0.
```

Because the event contribution vectors are fixed and finite,

```math
\lim_{u\to\infty}I_{he}e^{-\lambda_e u}=0.
```

The number of events is finite.

Therefore, the limit may be taken through the finite sum:

```math
\lim_{u\to\infty}m_h(u)=b+\sum_{e=1}^{E}0.
```

Hence,

```math
\lim_{u\to\infty}m_h(u)=b.
```

**Q.E.D.**

### Theorem 23.2 — Persistent Event Limit

Define the persistent-event index set by

```math
\mathcal P=\{e:\lambda_e=0\}.
```

Then

```math
\lim_{u\to\infty}m_h(u)=b+\sum_{e\in\mathcal P}s_{he}a_e.
```

### Proof

Partition the historical event sum into persistent events
and strictly decaying events.

```math
m_h(u)=b+\sum_{e\in\mathcal P}I_{he}e^{-\lambda_e u}+\sum_{e\notin\mathcal P}I_{he}e^{-\lambda_e u}.
```

For persistent events,

```math
\lambda_e=0.
```

Therefore,

```math
I_{he}e^{-\lambda_e u}=s_{he}a_e.
```

For strictly decaying events,

```math
\lim_{u\to\infty}I_{he}e^{-\lambda_e u}=0.
```

Taking limits yields

```math
\lim_{u\to\infty}m_h(u)=b+\sum_{e\in\mathcal P}s_{he}a_e.
```

**Q.E.D.**

### Corollary 23.1 — Asymptotic Historical Ambiguity

If every event decays strictly and no additional events
occur, all candidate mean vectors converge to the same
baseline.

For any two such evolving histories,

```math
\lim_{u\to\infty}(m_a(u)-m_b(u))=0.
```

This follows from the convergence of both mean vectors
to the common baseline.

Under fixed nonzero measurement noise, their Gaussian
likelihood separation consequently tends to zero.

The corresponding theoretical classification limits are
developed in

[Practical Historical Distinguishability](10-distinguishability.md).

---

## 24. Quantitative Temporal Attenuation Bound

### Theorem 24.1 — Minimum-Rate Envelope

Suppose every event has strictly positive decay rate.

Define

```math
\lambda_{\min}=\min_{1\leq e\leq E}\lambda_e.
```

Then

```math
\|m_h(u)-b\|\leq e^{-\lambda_{\min}u}\sum_{e=1}^{E}\|I_{he}\|.
```

### Proof

From the evolving forward equation,

```math
m_h(u)-b=\sum_{e=1}^{E}I_{he}e^{-\lambda_e u}.
```

By the triangle inequality,

```math
\|m_h(u)-b\|\leq\sum_{e=1}^{E}\|I_{he}\|e^{-\lambda_e u}.
```

Since

```math
\lambda_e\geq\lambda_{\min},
```

and

```math
u\geq0,
```

we have

```math
e^{-\lambda_e u}\leq e^{-\lambda_{\min}u}.
```

Therefore,

```math
\|m_h(u)-b\|\leq\sum_{e=1}^{E}\|I_{he}\|e^{-\lambda_{\min}u}.
```

Extracting the common bound gives

```math
\|m_h(u)-b\|\leq e^{-\lambda_{\min}u}\sum_{e=1}^{E}\|I_{he}\|.
```

**Q.E.D.**

### Corollary 24.1 — Sufficient Time to Reach a Baseline Tolerance

Define

```math
C_h=\sum_{e=1}^{E}\|I_{he}\|.
```

For a positive tolerance ε and nonzero Cₕ, any
nonnegative elapsed time satisfying

```math
u>\frac{1}{\lambda_{\min}}\log\left(\frac{C_h}{\varepsilon}\right)
```

guarantees

```math
\|m_h(u)-b\|<\varepsilon.
```

### Proof

By Theorem 24.1,

```math
\|m_h(u)-b\|\leq C_h e^{-\lambda_{\min}u}.
```

It is sufficient to require

```math
C_h e^{-\lambda_{\min}u}<\varepsilon.
```

Dividing by positive Cₕ,

```math
e^{-\lambda_{\min}u}<\frac{\varepsilon}{C_h}.
```

Taking natural logarithms,

```math
-\lambda_{\min}u<\log\left(\frac{\varepsilon}{C_h}\right).
```

Dividing by the negative quantity −λₘᵢₙ reverses
the inequality:

```math
u>\frac{1}{\lambda_{\min}}\log\left(\frac{C_h}{\varepsilon}\right).
```

Therefore, the stated condition is sufficient.

**Q.E.D.**

If Cₕ is zero, every individual reference imprint is zero
and the mean remains equal to the baseline.

The bound is sufficient rather than necessarily sharp.
Cancellation between individual event contributions may
make the actual displacement substantially smaller.

---

## 25. Aggregate Imprints Need Not Decay Monotonically

Although every individual nonzero event imprint decreases
in magnitude under a positive decay rate, the sum of
multiple signed contributions need not decrease monotonically.

### Proposition 25.1 — Counterexample to Aggregate Monotonicity

There exist admissible exponential event contributions
whose aggregate magnitude initially increases.

### Proof

Consider one observable feature, two historical events
and zero baseline.

Let both initial strengths equal one.

Choose signed event signatures

```math
a_1=1,\qquad a_2=-1.
```

Choose positive decay rates

```math
\lambda_1=1,\qquad \lambda_2=2.
```

Let both candidate ages initially be zero.

The aggregate evolving displacement is

```math
v(u)=e^{-u}-e^{-2u}.
```

At elapsed time zero,

```math
v(0)=1-1=0.
```

Differentiating,

```math
v'(u)=-e^{-u}+2e^{-2u}.
```

At elapsed time zero,

```math
v'(0)=-1+2=1.
```

Therefore,

```math
v'(0)>0.
```

For every positive u,

```math
e^{-u}>e^{-2u},
```

so

```math
v(u)>0.
```

The aggregate magnitude therefore increases from zero
over a sufficiently small positive time interval.

Nevertheless,

```math
\lim_{u\to\infty}v(u)=0.
```

Both individual events decrease in absolute magnitude,
but the aggregate displacement initially increases
because their opposing contributions decay at different rates.

Thus aggregate monotonicity does not follow from
individual exponential attenuation.

**Q.E.D.**

### Mathematical Significance

The additive multi-event model may produce nonmonotonic
observable trajectories even though its individual
event components are simple monotone exponential
attenuation processes.

The following properties must therefore be distinguished:

- Monotonic attenuation of individual event magnitudes.
- Monotonicity of individual signed contributions.
- Monotonicity of a complete observable feature.
- Monotonicity of the complete historical displacement norm.

Only the individual attenuation properties follow
unconditionally from the nonnegative exponential
decay assumption.

---

## 26. Structural Historical Ambiguity

### Theorem 26.1 — Equality of Weighted Signature Sums

Two candidate histories possess identical expected
observations if and only if their weighted signature
sums coincide:

```math
m_a=m_b\iff\sum_{e=1}^{E}w_{ae}a_e=\sum_{e=1}^{E}w_{be}a_e.
```

### Proof

The expected observations are

```math
m_a=b+\sum_{e=1}^{E}w_{ae}a_e
```

and

```math
m_b=b+\sum_{e=1}^{E}w_{be}a_e.
```

Subtracting,

```math
m_a-m_b=\sum_{e=1}^{E}w_{ae}a_e-\sum_{e=1}^{E}w_{be}a_e.
```

Therefore,

```math
m_a-m_b=\sum_{e=1}^{E}(w_{ae}-w_{be})a_e.
```

The two mean vectors are identical precisely when
their difference is zero.

Consequently,

```math
m_a=m_b\iff\sum_{e=1}^{E}(w_{ae}-w_{be})a_e=0.
```

Rearranging establishes the required equivalence.

**Q.E.D.**

### Corollary 26.1 — Equal Attenuated Strengths

If

```math
w_{ae}=w_{be}
```

for every event e, then

```math
m_a=m_b.
```

The converse does not generally hold.

Different attenuated-strength vectors can produce
identical means when the signature vectors possess
appropriate linear dependencies.

### Proposition 26.1 — Duplicate Signature Ambiguity

Suppose two events e and f possess identical signature
vectors:

```math
a_e=a_f.
```

Their combined contribution becomes

```math
w_{he}a_e+w_{hf}a_f=(w_{he}+w_{hf})a_e.
```

Consequently, the separate attenuated strengths of these
two events cannot generally be distinguished from their
combined contribution alone.

For example, any two admissible strength allocations
satisfying

```math
w_{ae}+w_{af}=w_{be}+w_{bf}
```

produce identical combined contributions from these events.

### Proposition 26.2 — Signature-Strength Scaling Ambiguity

For any positive constant c, consider the transformation

```math
a'_e=ca_e
```

and

```math
s'_{he}=\frac{s_{he}}{c}
```

for every candidate history.

Then the contribution of event e is unchanged.

### Proof

The transformed event contribution is

```math
I'_{he}=\frac{s_{he}}{c}(ca_e)e^{-\lambda_e t_{he}}.
```

Cancelling the positive scaling factor,

```math
I'_{he}=s_{he}a_e e^{-\lambda_e t_{he}}.
```

Therefore,

```math
I'_{he}=I_{he}.
```

**Q.E.D.**

### Remark 26.1 — Parameter Identifiability

The signature-strength transformation demonstrates
that unknown event signatures and strengths need not
be separately identifiable from their combined
historical imprints.

Additional constraints, normalisation conventions or
independent calibration information may be necessary.

The current RBIA model treats these parameters as supplied.

A comprehensive treatment of historical equivalence,
null-space characterisation and identifiability is
provided in

[Observational Equivalence and Structural Identifiability](09-identifiability.md).

---

## 27. Dimensional Consistency of the Forward Operator

### Proposition 27.1 — Consistent Feature Units

For each observable feature j, every event contribution
must possess the same physical dimension as the
corresponding baseline feature.

Let the physical dimension of feature j be denoted by

```math
[b_j]=U_j.
```

The attenuation factor is dimensionless:

```math
[e^{-\lambda_e t_{he}}]=1.
```

Consequently,

```math
[I_{hej}]=[s_{he}][a_{ej}].
```

For the additive forward equation to be dimensionally
consistent, the required condition is

```math
[s_{he}][a_{ej}]=U_j.
```

### Proof

The coordinate-level forward equation is

```math
m_{hj}=b_j+\sum_{e=1}^{E}I_{hej}.
```

Physical addition requires all terms in the sum to
possess compatible dimensions.

Each event contribution is

```math
I_{hej}=s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

Because the exponential argument is dimensionless,

```math
[I_{hej}]=[s_{he}][a_{ej}].
```

Therefore, dimensional compatibility with the baseline
requires

```math
[s_{he}][a_{ej}]=[b_j].
```

Substituting the feature dimension establishes

```math
[s_{he}][a_{ej}]=U_j.
```

**Q.E.D.**

### Corollary 27.1 — Dimensionless Event Strength

If event strengths are dimensionless,

```math
[s_{he}]=1,
```

then the signature coordinate must possess the
corresponding feature dimension:

```math
[a_{ej}]=U_j.
```

### Proposition 27.2 — Event-Specific Time-Unit Invariance

Suppose the numerical age associated with event e is
rescaled by a positive constant cₑ:

```math
t'_{he}=c_e t_{he}.
```

Transform the corresponding decay rate by

```math
\lambda'_e=\frac{\lambda_e}{c_e}.
```

Then every contribution of that event remains unchanged.

### Proof

The transformed decay-age product is

```math
\lambda'_e t'_{he}=\frac{\lambda_e}{c_e}(c_e t_{he}).
```

Cancelling cₑ,

```math
\lambda'_e t'_{he}=\lambda_e t_{he}.
```

Therefore,

```math
e^{-\lambda'_e t'_{he}}=e^{-\lambda_e t_{he}}.
```

The signature and strength are unchanged.

Consequently,

```math
s_{he}a_{ej}e^{-\lambda'_e t'_{he}}=s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

**Q.E.D.**

This permits equivalent numerical representations using
different compatible time units.

RBIA does not automatically verify physical dimensions
or perform unit conversion.

These remain responsibilities of the model specification.

---

## 28. Complete Worked Mathematical Example

Consider three candidate histories, two historical events
and two observable features.

```math
K=3,\qquad E=2,\qquad D=2.
```

Let the baseline be

```math
b=(10,5)^\top.
```

Define the event signature vectors by

```math
a_1=(4,-2)^\top
```

and

```math
a_2=(-2,6)^\top.
```

Assign decay rates

```math
\lambda_1=\log2,\qquad \lambda_2=0.
```

The first event has a half-life of one time unit.

The second event produces a persistent imprint.

Define the candidate historical configurations:

| History | Event 1 strength | Event 2 strength | Event 1 age | Event 2 age |
|---|---:|---:|---:|---:|
| H₁ | 0 | 0 | 0 | 0 |
| H₂ | 1 | 1 | 1 | 3 |
| H₃ | 2 | 0.5 | 2 | 0 |

### 28.1 — History H₁

Both strengths are zero.

Therefore,

```math
I_{11}=0,\qquad I_{12}=0.
```

The expected observation is

```math
m_1=b=(10,5)^\top.
```

### 28.2 — History H₂

The attenuated strength of event 1 is

```math
w_{21}=1\cdot e^{-(\log2)\cdot1}=\frac{1}{2}.
```

The attenuated strength of event 2 is

```math
w_{22}=1\cdot e^{-0\cdot3}=1.
```

The first event contribution is

```math
I_{21}=\frac{1}{2}(4,-2)^\top=(2,-1)^\top.
```

The second event contribution is

```math
I_{22}=1\cdot(-2,6)^\top=(-2,6)^\top.
```

Adding the baseline and event contributions,

```math
m_2=(10,5)^\top+(2,-1)^\top+(-2,6)^\top.
```

Therefore,

```math
m_2=(10,10)^\top.
```

The two events cancel exactly on the first observable
feature, but not on the second.

### 28.3 — History H₃

The attenuated strength of event 1 is

```math
w_{31}=2e^{-2\log2}.
```

Using

```math
e^{-2\log2}=2^{-2}=\frac{1}{4},
```

we obtain

```math
w_{31}=\frac{1}{2}.
```

The attenuated strength of event 2 is

```math
w_{32}=\frac{1}{2}e^0=\frac{1}{2}.
```

The first contribution is

```math
I_{31}=\frac{1}{2}(4,-2)^\top=(2,-1)^\top.
```

The second contribution is

```math
I_{32}=\frac{1}{2}(-2,6)^\top=(-1,3)^\top.
```

Adding the baseline,

```math
m_3=(10,5)^\top+(2,-1)^\top+(-1,3)^\top.
```

Consequently,

```math
m_3=(11,7)^\top.
```

### 28.4 — Complete Mean Matrix

The resulting mathematical mean matrix has the following
entries:

| History | Feature 1 | Feature 2 |
|---|---:|---:|
| H₁ | 10 | 5 |
| H₂ | 10 | 10 |
| H₃ | 11 | 7 |

Its dimensions are

```math
M\in\mathbb R^{3\times2}.
```

### 28.5 — Interpretation

Histories H₂ and H₃ possess identical remaining
contributions from the first event despite having
different event strengths and ages.

This demonstrates strength-age confounding at the
individual event level.

However, their second event contributions differ.

Consequently,

```math
m_2\neq m_3.
```

Histories H₁ and H₂ possess identical expected values
on feature 1.

```math
m_{11}=m_{21}=10.
```

Their expected values on feature 2 differ:

```math
m_{12}=5,\qquad m_{22}=10.
```

If feature 2 is unavailable, these two histories become
observationally equivalent under the shared Gaussian
observation model.

This example illustrates the relationship between:

- Co-occurring historical events.
- Exponential attenuation.
- Persistent signatures.
- Signed contributions.
- Feature-level cancellation.
- Strength-age confounding.
- Missing-feature identifiability.

The example is a synthetic mathematical construction,
not an empirical validation dataset.

---

## 29. Relationship to the Matrix Representation

Define the attenuated-strength matrix

```math
W=(w_{he})\in\mathbb R_{\geq0}^{K\times E}.
```

Its entries satisfy

```math
w_{he}=s_{he}e^{-\lambda_e t_{he}}.
```

Define the diagonal decay matrix

```math
\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_E).
```

The attenuation matrix can be expressed as

```math
W=S\odot\exp(-T\Lambda),
```

where the exponential acts elementwise and the symbol
⊙ denotes the Hadamard product.

The complete forward construction admits the representation

```math
M=\mathbf{1}_K b^\top+WA.
```

Substituting the attenuation matrix,

```math
M=\mathbf{1}_K b^\top+[S\odot\exp(-T\Lambda)]A.
```

**Equation (4).**

This representation connects exponential imprint dynamics
with finite-dimensional linear algebra.

The complete matrix factorisation proof, rank bounds,
Jacobian construction and null-space consequences are
developed in the following document:

[Matrix Factorisation and Differential Sensitivity](04-linear-algebra.md).

---

## 30. Relationship to the RBIA Implementation

The mathematical forward construction is implemented
by the public function

`exponential_means(baseline, signatures, ages, decay, strengths)`.

Its parameter correspondence is:

| Mathematical quantity | Implementation argument |
|---|---|
| Baseline vector b | `baseline` |
| Signature matrix A | `signatures` |
| Candidate age matrix T | `ages` |
| Decay-rate vector λ | `decay` |
| Candidate strength matrix S | `strengths` |
| Historical mean matrix M | Returned NumPy array |

The implementation enforces:

- A nonempty one-dimensional baseline.
- A nonempty two-dimensional signature matrix.
- Matching signature and baseline feature dimensions.
- A nonempty two-dimensional candidate age matrix.
- Matching age and signature event dimensions.
- Nonnegative candidate ages.
- Nonnegative decay rates.
- A scalar decay rate or one decay rate per event.
- Nonnegative event strengths.
- Strength dimensions identical to the age dimensions.
- Valid finite numerical inputs.
- Finite representable returned mean values.

When no strength matrix is supplied, the implementation
uses an all-ones matrix with the same shape as the
candidate age matrix.

When a scalar decay rate is supplied, that value is
broadcast across every event.

The mathematical forward equation describes the
intended analytical construction.

The software evaluates that construction using Decimal
arithmetic with adaptive precision and returns binary64
floating-point expected observations.

### 30.1 — Computational Evaluation Sequence

For each candidate history, the implementation:

1. Obtains the candidate event ages and strengths.
2. Computes each decay-age product.
3. Computes or truncates the corresponding attenuated strength.
4. Multiplies each attenuated strength by its signature coordinates.
5. Adds the signed event contributions to the baseline.
6. Detects potentially severe numerical cancellation.
7. Recalculates the affected history at higher precision when required.
8. Converts the resulting mean coordinates to binary64.
9. Rejects nonfinite returned means.

### 30.2 — Numerical Precision

The implementation initially evaluates each history
using 80 significant decimal digits.

When the cancellation heuristic is triggered, the
history is recalculated using 1100 significant
decimal digits.

Contributions whose computed decay-age product is at
least 2300 are treated as numerically negligible.

These procedures are numerical safeguards.

They do not constitute a universal guarantee of correctly
rounded forward-model results.

The complete mathematical justification and limitations
of these procedures are developed in

[Finite-Precision Numerical Analysis](15-numerical-analysis.md).

### 30.3 — Independent Mean Specification

The exponential forward construction is optional when
using the inference model.

Users may supply a valid expected observation matrix
directly to `ImprintModel`.

Therefore, the finite Bayesian inference engine is
not restricted to mean matrices constructed through
exponential historical dynamics.

The exponential forward law and the Bayesian inverse
operator are mathematically distinct components.

Relevant source files:

- [Exponential forward-model implementation](../../src/rbia/models.py)
- [Mathematical input validation](../../src/rbia/_validation.py)
- [Historical inference implementation](../../src/rbia/inference.py)
- [Forward-model verification tests](../../tests/test_models.py)

---

## 31. Summary of Mathematical Boundary Conditions

| Condition | Exact mathematical consequence |
|---|---|
| Zero event strength | Event contribution vanishes |
| Zero signature coordinate | Contribution to that feature vanishes |
| Zero signature vector | Event has no observable contribution |
| Zero event age | Initial event contribution is unattenuated |
| Zero decay rate | Event contribution remains persistent |
| All event strengths zero | Expected observation equals baseline |
| Opposing event contributions | Partial or complete cancellation may occur |
| Equal attenuated-strength vectors | Identical expected observations |
| Duplicate signature vectors | Separate event contributions may be confounded |
| Common positive decay rate | Aggregate displacement follows a single exponential |
| Different decay rates | Aggregate displacement need not follow a single exponential |
| Signed contributions with different decay rates | Aggregate magnitude need not decrease monotonically |
| All events decay strictly over additional elapsed time | Expected observations converge to baseline |
| Persistent events remain | Expected observations converge to baseline plus persistent contributions |
| Consistent event permutation | Exact mean matrix remains unchanged |
| Common strength scaling | Baseline displacement scales proportionally |
| Consistent age-decay unit transformation | Exponential attenuation remains unchanged |

All results refer to the exact analytical model.

Computed floating-point values may differ due to
rounding, truncation, cancellation and representability
constraints.

---

## 32. Mathematical Limitations

The current exponential forward model assumes:

- A finite collection of candidate historical hypotheses.
- A finite collection of modelled historical events.
- A fixed common baseline.
- Fixed signed event signatures.
- Supplied nonnegative event strengths.
- Supplied nonnegative elapsed times.
- Fixed event-specific decay rates.
- Independent exponential attenuation dynamics.
- Additive superposition of historical contributions.

The model does not directly implement:

- Nonlinear interactions between historical events.
- Event-triggered changes in other event decay rates.
- History-dependent signature vectors.
- History-dependent baseline vectors within the exponential constructor.
- Time-varying decay coefficients.
- Delayed or oscillatory event responses.
- Automatic discovery of unknown events.
- Automatic estimation of unknown signature matrices.
- Automatic estimation of event strengths or decay parameters.
- Continuous reconstruction of unknown historical ages.

The mathematical structure can represent multiple
co-occurring events.

However, representation of multiple events does not
guarantee that those events can be independently recovered.

Distinct historical configurations may generate the same
expected observation vector.

Additionally, a physically inappropriate forward model
may produce incorrect historical probabilities even when
the subsequent Bayesian computation is mathematically valid.

---

## 33. Conclusion

The complete exponential historical forward operator
has been established as

```math
\mathcal F(H_h)=b+\sum_{e=1}^{E}s_{he}a_e e^{-\lambda_e t_{he}}.
```

Its coordinate-level expression is

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

Its complete matrix representation is

```math
M=\mathbf{1}_K b^\top+[S\odot\exp(-T\Lambda)]A.
```

The mathematical development has established:

- Formal parameter-space construction.
- Existence of individual event contributions.
- Attenuated-strength bounds.
- Additive construction of multivariate historical means.
- Existence and uniqueness of the forward construction.
- Exact mathematical boundary conditions.
- Signed event contributions.
- Exact cancellation properties.
- Coordinate-level and multivariate magnitude bounds.
- Conic and affine-subspace representations.
- Separate linearity in strengths and signatures.
- Nonlinearity in elapsed times and decay rates.
- Continuity and smooth analytical extension.
- Event permutation invariance.
- Feature transformation properties.
- Common temporal evolution.
- Asymptotic convergence and persistent-event limits.
- Quantitative temporal attenuation bounds.
- Failure of unconditional aggregate monotonicity.
- Structural historical ambiguity.
- Dimensional consistency.

The forward operator determines the expected observable
measurements associated with explicitly specified historical
hypotheses.

The subsequent observation model introduces statistical
measurement uncertainty.

Bayesian inversion then assigns posterior probabilities
to the supplied candidate histories.

The mathematical forward construction does not
independently establish physical validity, statistical
identifiability, empirical superiority or novelty of
established mathematical results.

---

## Navigation

- [Return to Mathematical Foundations — Section 3](../theory.md#3-multi-event-forward-operator)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 02 — Exponential Imprint Dynamics](02-exponential-dynamics.md)
- [Next: 04 — Matrix Factorisation and Differential Sensitivity](04-linear-algebra.md)
