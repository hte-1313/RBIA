
# 09 — Observational Equivalence and Structural Identifiability

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 9](../theory.md#9-observational-equivalence-and-structural-identifiability)
- [Mathematical proof index](README.md)
- [Previous: Missing-data marginalisation](08-missing-data.md)
- [Next: Practical distinguishability](10-distinguishability.md)

---

## 1. Purpose and Mathematical Scope

This document establishes the mathematical conditions
under which distinct historical hypotheses can or
cannot be distinguished through observable imprints.

The central question is whether the relationship
between historical configurations and observable
probability distributions is injective.

If two different historical configurations induce
exactly the same observable probability distribution,
no inference procedure based exclusively on those
observations can distinguish them reliably.

This limitation is structural rather than computational.

Increasing numerical precision, increasing computational
resources or collecting additional observations under
the same observationally equivalent model cannot
eliminate that structural ambiguity.

The mathematical development includes:

- Structural identifiability.
- Practical identifiability.
- Global and local parameter identifiability.
- Observational equivalence relations.
- Equivalence classes.
- Quotient spaces.
- Identifiable historical quantities.
- Posterior odds preservation.
- Equivalence-class posterior probabilities.
- Prior-dependent ambiguity.
- Historical classification impossibility.
- Minimum classification risk under equivalence.
- Null-space characterisation.
- Rank-nullity relationships.
- Linear inverse solution families.
- Feasible-domain identifiability.
- Nonnegative parameter constraints.
- Event-signature dependence.
- Strength-age confounding.
- Decay-age confounding.
- Event absence and zero-decay degeneracies.
- Differential identifiability.
- Jacobian rank conditions.
- Fisher information degeneracy.
- Missingness-induced equivalence.
- Identifiability under multiple measurement systems.
- Repeated-observation consistency.
- Asymptotic equivalence-class recovery.
- Historical reconstruction limitations.

The current RBIA implementation includes an exact
observational-equivalence diagnostic for supplied
candidate historical mean vectors.

The broader parameter identifiability results are
derived mathematical properties of the specified
forward model.

They do not constitute an implemented continuous
parameter estimation or identifiability analysis API.

Unless explicitly stated otherwise, mathematical
results concern exact real arithmetic.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| D | Number of observable features |
| E | Number of modelled historical events |
| H | Latent historical random variable |
| Hₕ | Candidate historical hypothesis h |
| X | Complete observation random vector |
| O | Observed-feature index set |
| Pₒ | Observed-coordinate projection operator |
| Xₒ | Observed feature vector |
| mₕ | Historical expected observation vector |
| mₕ,ₒ | Projected historical mean |
| Σ | Shared Gaussian covariance |
| Σₒ | Observed-coordinate covariance |
| πₕ | Historical prior probability |
| pₕ | Historical posterior probability |
| Sπ | Positive prior support |
| Lₕ | Conditional observation likelihood |
| b | Baseline feature vector |
| A | Event signature matrix |
| Aₒ | Event signature matrix restricted to observed features |
| sₑ | Strength of event e |
| tₑ | Elapsed time since event e |
| λₑ | Decay parameter of event e |
| wₑ | Attenuated event strength |
| wₕ | Attenuation vector of history h |
| F | Historical forward operator |
| Θ | Admissible historical parameter space |
| J | Forward-operator Jacobian |
| C | Observational equivalence class |
| Q | Historical quotient space |
| dₐᵦ | Mahalanobis separation between histories |
| ker | Kernel or null space of a linear operator |

The attenuation vector w used in this document
must not be confused with the scalar unnormalised
prior weights introduced in the Bayesian inversion
document.

The symbol for probability law is distinct from
the symbol for statistical decision loss.

Natural logarithms are used throughout.

---

## 3. Fundamental Mathematical Assumptions

### Assumption 3.1 — Finite Historical Space

Let

```math
\mathcal H=\{H_1,\ldots,H_K\},
\qquad K\geq1.
```

The historical hypotheses are distinct model labels
representing mutually exclusive candidate histories.

Distinct labels need not correspond to distinct
observable probability distributions.

### Assumption 3.2 — Historical Forward Operator

Let

```math
\mathcal F:\mathcal H\longrightarrow\mathbb R^D
```

be the historical forward operator.

Its output is the expected observation vector:

```math
\mathcal F(H_h)=m_h.
```

The expected means may be generated through the
exponential forward model or supplied directly.

### Assumption 3.3 — Observed Coordinate Projection

Let

```math
O\subseteq\{1,\ldots,D\}.
```

Define the observed forward operator by

```math
\mathcal F_O=P_O\mathcal F.
```

Consequently,

```math
\mathcal F_O(H_h)=P_Om_h=m_{h,O}.
```

### Assumption 3.4 — Shared Gaussian Covariance

For every historical hypothesis,

```math
X\mid H=H_h
\sim
\mathcal N_D(m_h,\Sigma),
```

where

```math
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2)
```

and

```math
0<\sigma_j<\infty.
```

For a nonempty observation mask,

```math
X_O\mid H=H_h
\sim
\mathcal N_{|O|}(m_{h,O},\Sigma_O).
```

The covariance is shared across candidate histories.

### Assumption 3.5 — Historical Prior

The prior probabilities satisfy

```math
\pi_h\geq0,
\qquad
\sum_{h=1}^{K}\pi_h=1.
```

Define

```math
S_\pi=\{h:\pi_h>0\}.
```

Structural likelihood equivalence is defined independently
of this prior.

Posterior statements involving ratios require positive
prior probabilities for the histories being compared.

### Assumption 3.6 — Observation Availability

The principal equivalence results concern fixed
observation masks or measurement-only inference
under an appropriate ignorable missingness mechanism.

A history-dependent missingness mechanism may supply
additional discriminatory information even when the
available Gaussian measurement distributions are equal.

See

[Missing-Data Marginalisation](08-missing-data.md).

---

## 4. Definition of Structural Identifiability

### Definition 4.1 — Statistical Observational Equivalence

Two historical hypotheses are observationally equivalent
if they induce the same probability distribution on
the available observation space.

Write

```math
H_a\sim_O H_b
```

when

```math
\mathcal L(X_O\mid H_a)
=
\mathcal L(X_O\mid H_b).
```

Here the symbol L denotes the probability law of
the corresponding random variable.

Equality of probability laws means equality of
probabilities for every measurable observation region.

### Definition 4.2 — Structural Identifiability of a History

A candidate history H-a is structurally identifiable
within the supplied candidate model if

```math
\mathcal L(X_O\mid H_a)
=
\mathcal L(X_O\mid H_b)
\implies
a=b.
```

### Definition 4.3 — Global Structural Identifiability

The historical model is globally structurally identifiable
on the candidate space if every distinct pair of histories
induces distinct observable probability laws.

Equivalently,

```math
a\neq b
\implies
\mathcal L(X_O\mid H_a)
\neq
\mathcal L(X_O\mid H_b).
```

### Definition 4.4 — Parameter Identifiability

For a general parameter space Theta, a statistical
model is globally identifiable if

```math
\mathcal L_\theta(X_O)
=
\mathcal L_{\theta'}(X_O)
\implies
\theta=\theta'
```

for every admissible parameter pair.

### Mathematical Interpretation

Structural identifiability concerns whether different
model states can be distinguished in principle
through their complete observable probability laws.

It does not guarantee accurate reconstruction
from a finite number of noisy observations.

---

## 5. Gaussian Observational Equivalence Theorem

### Theorem 5.1 — Equality of Means and Probability Laws

Under the shared nondegenerate Gaussian covariance
model,

```math
H_a\sim_O H_b
\iff
m_{a,O}=m_{b,O}.
```

Equivalently,

```math
H_a\sim_O H_b
\iff
P_Om_a=P_Om_b.
```

**Equation (1).**

### Proof of Sufficiency

Suppose

```math
m_{a,O}=m_{b,O}.
```

The two conditional Gaussian distributions are

```math
X_O\mid H_a
\sim
\mathcal N_{|O|}(m_{a,O},\Sigma_O)
```

and

```math
X_O\mid H_b
\sim
\mathcal N_{|O|}(m_{b,O},\Sigma_O).
```

The means are identical by assumption.

The covariance matrices are identical by model
specification.

A multivariate Gaussian distribution is uniquely
determined by its mean and covariance.

Therefore,

```math
\mathcal L(X_O\mid H_a)
=
\mathcal L(X_O\mid H_b).
```

Hence,

```math
H_a\sim_O H_b.
```

### Proof of Necessity

Suppose

```math
\mathcal L(X_O\mid H_a)
=
\mathcal L(X_O\mid H_b).
```

Identical probability laws have identical expectations
whenever those expectations exist.

Gaussian distributions possess finite expectations.

Consequently,

```math
\mathbb E[X_O\mid H_a]
=
\mathbb E[X_O\mid H_b].
```

By the Gaussian model,

```math
\mathbb E[X_O\mid H_a]=m_{a,O}
```

and

```math
\mathbb E[X_O\mid H_b]=m_{b,O}.
```

Therefore,

```math
m_{a,O}=m_{b,O}.
```

Both implications have been established.

**Q.E.D.**

### Corollary 5.1 — Equality of Conditional Likelihoods

Under the same assumptions,

```math
H_a\sim_O H_b
\iff
L_a(x_O)=L_b(x_O)
```

for every finite observed vector.

### Corollary 5.2 — Complete Observation

When every feature is observed,

```math
H_a\sim_J H_b
\iff
m_a=m_b.
```

### Corollary 5.3 — Empty Observation Mask

When

```math
O=\varnothing,
```

every candidate history induces the same
zero-dimensional measurement probability law.

Consequently,

```math
H_a\sim_\varnothing H_b
```

for every historical pair.

---

## 6. Equivalent Characterisations Through Mahalanobis Distance

For a nonempty observation mask, define

```math
d_{ab,O}^2
=
(m_{a,O}-m_{b,O})^\top
\Sigma_O^{-1}
(m_{a,O}-m_{b,O}).
```

Under diagonal covariance,

```math
d_{ab,O}^2
=
\sum_{j\in O}
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}.
```

### Theorem 6.1 — Zero Separation Characterisation

```math
H_a\sim_O H_b
\iff
d_{ab,O}=0.
```

### Proof

If the projected means are identical, their
difference vector is zero.

Consequently,

```math
d_{ab,O}^2=0.
```

Conversely, suppose

```math
d_{ab,O}^2=0.
```

Every summand in the diagonal covariance
representation is nonnegative.

A finite sum of nonnegative real numbers is zero
if and only if every summand is zero.

Therefore,

```math
\frac{(m_{aj}-m_{bj})^2}{\sigma_j^2}=0
```

for every observed coordinate.

Every noise standard deviation is strictly positive.

Hence,

```math
m_{aj}=m_{bj}
\qquad
\text{for every }j\in O.
```

This implies equality of the projected means.

Theorem 5.1 then establishes observational equivalence.

**Q.E.D.**

### Mathematical Interpretation

Zero Mahalanobis separation represents exact
structural observational equivalence.

Strictly positive Mahalanobis separation represents
distinct observable Gaussian distributions.

However, a positive separation may be arbitrarily
small.

The corresponding histories may therefore be
practically difficult to distinguish.

That quantitative distinction is developed in

[Practical Distinguishability](10-distinguishability.md).

---

## 7. Observational Equivalence as an Equivalence Relation

### Theorem 7.1

The relation

```math
H_a\sim_O H_b
\iff
P_Om_a=P_Om_b
```

is an equivalence relation on the historical space.

### Proof of Reflexivity

Every projected mean equals itself:

```math
P_Om_a=P_Om_a.
```

Therefore,

```math
H_a\sim_O H_a.
```

The relation is reflexive.

### Proof of Symmetry

Suppose

```math
H_a\sim_O H_b.
```

Then

```math
P_Om_a=P_Om_b.
```

Equality is symmetric, so

```math
P_Om_b=P_Om_a.
```

Consequently,

```math
H_b\sim_O H_a.
```

The relation is symmetric.

### Proof of Transitivity

Suppose

```math
H_a\sim_O H_b
```

and

```math
H_b\sim_O H_c.
```

Then

```math
P_Om_a=P_Om_b
```

and

```math
P_Om_b=P_Om_c.
```

By transitivity of vector equality,

```math
P_Om_a=P_Om_c.
```

Therefore,

```math
H_a\sim_O H_c.
```

The relation is transitive.

Since reflexivity, symmetry and transitivity hold,
the relation is an equivalence relation.

**Q.E.D.**

---

## 8. Historical Equivalence Classes

### Definition 8.1 — Equivalence Class

The observational equivalence class of history H-h
is defined by

```math
[H_h]_O
=
\{H_g\in\mathcal H:H_g\sim_O H_h\}.
```

Every member of the class induces the same
available measurement probability law.

### Theorem 8.1 — Partition of the Historical Space

The equivalence classes form a partition of
the historical space.

### Proof

By reflexivity,

```math
H_h\in[H_h]_O.
```

Thus every historical hypothesis belongs to
at least one equivalence class.

Now suppose two equivalence classes have
a common member:

```math
H_c\in[H_a]_O\cap[H_b]_O.
```

Then

```math
H_c\sim_O H_a
```

and

```math
H_c\sim_O H_b.
```

By symmetry and transitivity,

```math
H_a\sim_O H_b.
```

Any member of the equivalence class of H-a is
therefore also equivalent to H-b.

Hence,

```math
[H_a]_O\subseteq[H_b]_O.
```

Repeating the same argument in the opposite
direction gives

```math
[H_b]_O\subseteq[H_a]_O.
```

Consequently,

```math
[H_a]_O=[H_b]_O.
```

Therefore, two equivalence classes are either
identical or disjoint.

Every history belongs to one such class.

The classes form a partition.

**Q.E.D.**

### Corollary 8.1 — Number of Equivalence Classes

Let M-O denote the number of distinct equivalence
classes.

Then

```math
1\leq M_O\leq K.
```

The upper bound is attained precisely when
every class contains one history.

The lower bound is attained precisely when
all candidate histories are observationally
equivalent.

---

## 9. The Historical Quotient Space

### Definition 9.1 — Observational Quotient

Define

```math
\mathcal Q_O=\mathcal H/{\sim_O}.
```

This is the set of observational equivalence classes.

Write

```math
\mathcal Q_O=\{C_1,\ldots,C_{M_O}\}.
```

Define the quotient mapping

```math
q_O:\mathcal H\longrightarrow\mathcal Q_O
```

by

```math
q_O(H_h)=[H_h]_O.
```

### Definition 9.2 — Quotient Forward Operator

Define

```math
\overline{\mathcal F}_O:
\mathcal Q_O\longrightarrow\mathbb R^{|O|}
```

by

```math
\overline{\mathcal F}_O([H_h]_O)=m_{h,O}.
```

### Theorem 9.1 — Well-Defined Quotient Forward Operator

The quotient forward operator is independent
of the representative selected from an
equivalence class.

### Proof

Suppose H-a and H-b belong to the same class.

Then

```math
H_a\sim_O H_b.
```

By Theorem 5.1,

```math
m_{a,O}=m_{b,O}.
```

Therefore,

```math
\overline{\mathcal F}_O([H_a]_O)
=
\overline{\mathcal F}_O([H_b]_O).
```

The output is identical for every representative
of the same class.

Thus the quotient forward operator is well-defined.

**Q.E.D.**

### Theorem 9.2 — Injectivity of the Quotient Forward Operator

The quotient forward operator is injective.

### Proof

Suppose two classes have identical quotient
forward outputs.

Choose representatives H-a and H-b.

Then

```math
\overline{\mathcal F}_O([H_a]_O)
=
\overline{\mathcal F}_O([H_b]_O).
```

By definition,

```math
m_{a,O}=m_{b,O}.
```

Therefore,

```math
H_a\sim_O H_b.
```

Equivalent histories belong to the same class.

Consequently,

```math
[H_a]_O=[H_b]_O.
```

Thus the quotient forward operator is injective.

**Q.E.D.**

### Corollary 9.1 — Forward Operator Factorisation

The observed forward operator factorises as

```math
\mathcal F_O
=
\overline{\mathcal F}_O\circ q_O.
```

### Corollary 9.2 — Bijection Onto the Observable Mean Set

The quotient forward operator defines a bijection
between the quotient space and the set of
distinct projected historical means:

```math
\mathcal Q_O
\longleftrightarrow
\mathcal F_O(\mathcal H).
```

### Mathematical Interpretation

When the original historical forward operator
is non-injective, the quotient construction
removes distinctions that cannot be recovered
from the observable probability laws.

The quotient space is the structurally identifiable
representation of the supplied finite historical model.

This does not imply that the correct quotient class
can be determined without error from one noisy
observation.

---

## 10. Identifiable Historical Quantities

A complete historical configuration may be
non-identifiable while particular historical
quantities remain identifiable.

Let

```math
g:\mathcal H\longrightarrow\mathcal Y
```

be a historical quantity of interest.

Examples include:

- Whether a particular event occurred.
- The number of events.
- A historical age category.
- An accumulated imprint strength.
- A historical parameter shared by several candidates.

### Definition 10.1 — Structural Identifiability of a Quantity

The historical quantity g is structurally
identifiable if observationally equivalent histories
always possess the same value of g.

Formally,

```math
H_a\sim_O H_b
\implies
g(H_a)=g(H_b).
```

### Theorem 10.1 — Quotient Factorisation Criterion

The historical quantity g is structurally identifiable
if and only if there exists a function

```math
\overline g:\mathcal Q_O\longrightarrow\mathcal Y
```

such that

```math
g=\overline g\circ q_O.
```

**Equation (2).**

### Proof of Necessity

Suppose g is structurally identifiable.

Define

```math
\overline g([H_h]_O)=g(H_h).
```

If two histories belong to the same equivalence class,
structural identifiability gives

```math
g(H_a)=g(H_b).
```

Therefore, the definition of the quotient quantity
does not depend on the selected representative.

It is well-defined.

Furthermore,

```math
(\overline g\circ q_O)(H_h)
=
\overline g([H_h]_O)
=
g(H_h).
```

Consequently,

```math
g=\overline g\circ q_O.
```

### Proof of Sufficiency

Suppose such a quotient function exists.

If

```math
H_a\sim_O H_b,
```

then

```math
q_O(H_a)=q_O(H_b).
```

Applying the quotient quantity,

```math
\overline g(q_O(H_a))
=
\overline g(q_O(H_b)).
```

By the factorisation assumption,

```math
g(H_a)=g(H_b).
```

Thus g is structurally identifiable.

**Q.E.D.**

### Corollary 10.1 — Identifiable Event Presence

For a particular historical event, define its
presence indicator by

```math
g_e(H_h)=\mathbf 1_{\{s_{he}>0\}}.
```

Its presence is structurally identifiable precisely
when every observational equivalence class contains
histories with the same event-presence indicator.

### Remark 10.1 — Distinction Between Full and Partial Recovery

Failure to identify the complete historical configuration
does not necessarily imply failure to identify every
historical property.

Scientific investigations should distinguish the
identifiability of the complete latent state from
the identifiability of the particular quantity
being investigated.

---

## 11. Posterior Odds of Equivalent Histories

The historical posterior under the fixed-mask
Gaussian observation model is

```math
p_h(x_O)
=
\frac{\pi_hL_h(x_O)}
{\sum_{g=1}^{K}\pi_gL_g(x_O)}.
```

### Theorem 11.1 — Preservation of Prior Odds

For two positively supported equivalent histories,

```math
H_a\sim_O H_b
\implies
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}.
```

**Equation (3).**

### Proof

Bayesian posterior odds satisfy

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_aL_a(x_O)}
{\pi_bL_b(x_O)}.
```

Observational equivalence implies

```math
L_a(x_O)=L_b(x_O).
```

The Gaussian likelihoods are strictly positive.

Their common factor therefore cancels:

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}.
```

**Q.E.D.**

### Corollary 11.1 — Equal Prior Probabilities

If two equivalent histories have equal priors, then

```math
p_a(x_O)=p_b(x_O)
```

for every available observation.

### Corollary 11.2 — Unequal Prior Probabilities

If equivalent histories satisfy

```math
\pi_a>\pi_b,
```

then

```math
p_a(x_O)>p_b(x_O)
```

for every available observation.

### Remark 11.1 — Prior Preference Is Not Recovered Evidence

An equivalent history may possess a larger
posterior probability than another equivalent history.

However, that relative preference arises entirely
from the specified prior odds.

The available measurement likelihoods provide
no discrimination between them.

---

## 12. Posterior Probabilities of Equivalence Classes

Let

```math
\mathcal Q_O=\{C_1,\ldots,C_{M_O}\}
```

be the historical quotient space.

Define the prior mass of a class by

```math
\Pi_c=\sum_{h:H_h\in C_c}\pi_h.
```

Define the posterior class probability by

```math
P_c(x_O)
=
\sum_{h:H_h\in C_c}p_h(x_O).
```

Every history within a class possesses the same
conditional measurement likelihood.

Denote that common likelihood by

```math
L_{C_c}(x_O).
```

### Theorem 12.1 — Quotient Bayesian Inversion

The posterior class probability satisfies

```math
P_c(x_O)
=
\frac{
\Pi_cL_{C_c}(x_O)
}{
\sum_{d=1}^{M_O}\Pi_dL_{C_d}(x_O)
}.
```

**Equation (4).**

### Proof

By the definition of class posterior probability,

```math
P_c(x_O)
=
\sum_{h:H_h\in C_c}
\frac{\pi_hL_h(x_O)}
{\sum_g\pi_gL_g(x_O)}.
```

The denominator is common to every summand.

Within the class,

```math
L_h(x_O)=L_{C_c}(x_O).
```

Consequently,

```math
P_c(x_O)
=
\frac{
L_{C_c}(x_O)
\sum_{h:H_h\in C_c}\pi_h
}{
\sum_g\pi_gL_g(x_O)
}.
```

The prior sum in the numerator equals Pi-c.

Partitioning the denominator by equivalence classes gives

```math
\sum_g\pi_gL_g(x_O)
=
\sum_{d=1}^{M_O}\Pi_dL_{C_d}(x_O).
```

Substitution establishes the stated expression.

**Q.E.D.**

### Mathematical Interpretation

The equivalence classes themselves constitute
a finite Bayesian model with distinct observable
Gaussian distributions.

The observations may redistribute probability
between classes.

They cannot independently redistribute relative
probability among the members of one class.

---

## 13. Internal Probability Distribution of an Equivalence Class

### Theorem 13.1 — Conditional Prior Preservation

Suppose equivalence class C-c possesses positive
prior mass:

```math
\Pi_c>0.
```

For every history belonging to that class,

```math
P(H=H_h\mid X_O=x_O,H\in C_c)
=
\frac{\pi_h}{\Pi_c}.
```

**Equation (5).**

### Proof

By conditional probability,

```math
P(H=H_h\mid x_O,H\in C_c)
=
\frac{p_h(x_O)}{P_c(x_O)}.
```

The posterior probability of history h is

```math
p_h(x_O)
=
\frac{
\pi_hL_{C_c}(x_O)
}{
\sum_d\Pi_dL_{C_d}(x_O)
}.
```

The class posterior is

```math
P_c(x_O)
=
\frac{
\Pi_cL_{C_c}(x_O)
}{
\sum_d\Pi_dL_{C_d}(x_O)
}.
```

Taking their ratio cancels the common likelihood
and common evidence denominator.

Therefore,

```math
\frac{p_h(x_O)}{P_c(x_O)}
=
\frac{\pi_h}{\Pi_c}.
```

**Q.E.D.**

### Corollary 13.1 — Posterior Factorisation

For a history in a positive-prior class,

```math
p_h(x_O)
=
P_c(x_O)\frac{\pi_h}{\Pi_c}.
```

**Equation (6).**

This decomposes historical inference into:

1. Updating the probability of the equivalence class.
2. Retaining the normalised prior distribution within
   that class.

### Corollary 13.2 — Maximum Possible Individual Probability

For a history in a positive-prior equivalence class,

```math
p_h(x_O)
\leq
\frac{\pi_h}{\Pi_c}.
```

### Proof

Since every class probability satisfies

```math
0\leq P_c(x_O)\leq1,
```

Equation (6) gives

```math
p_h(x_O)
=
P_c(x_O)\frac{\pi_h}{\Pi_c}
\leq
\frac{\pi_h}{\Pi_c}.
```

**Q.E.D.**

### Corollary 13.3 — Equal-Prior Ambiguity Bound

Suppose an equivalence class contains r histories
with equal positive prior probabilities and no
other histories with positive prior probability.

Then every supported member of the class satisfies

```math
p_h(x_O)\leq\frac{1}{r}.
```

Even complete posterior concentration on the
correct equivalence class cannot increase an
individual member's posterior probability above
this bound.

---

## 14. Impossibility of Distinguishing Equivalent Histories

Consider two observationally equivalent histories
with common observable probability law P.

Let

```math
\delta:\mathbb R^{|O|}\longrightarrow\{a,b\}
```

be any measurable decision rule that selects
one of the two historical hypotheses.

### Theorem 14.1 — Binary Historical Discrimination Impossibility

If the two histories are observationally equivalent,
their conditional classification success probabilities
satisfy

```math
P_a(\delta(X_O)=a)
+
P_b(\delta(X_O)=b)
=
1.
```

### Proof

Define the decision region

```math
B_a=\{x_O:\delta(x_O)=a\}.
```

Similarly,

```math
B_b=\{x_O:\delta(x_O)=b\}.
```

Because the rule selects exactly one history,
the two decision regions partition the
observation space.

Observational equivalence gives

```math
P_a(B)=P_b(B)=P(B)
```

for every measurable region B.

Consequently,

```math
P_a(\delta(X_O)=a)=P(B_a)
```

and

```math
P_b(\delta(X_O)=b)=P(B_b).
```

Since the regions partition the space,

```math
P(B_a)+P(B_b)=1.
```

The stated identity follows.

**Q.E.D.**

### Corollary 14.1 — Equal-Prior Classification Accuracy

For a binary model with equal priors,

```math
P(\delta(X_O)=H)=\frac{1}{2}.
```

### Proof

The expected classification accuracy is

```math
\frac{1}{2}P_a(B_a)
+
\frac{1}{2}P_b(B_b).
```

By Theorem 14.1,

```math
P_a(B_a)+P_b(B_b)=1.
```

Therefore, the expected classification accuracy
equals one-half.

**Q.E.D.**

### Corollary 14.2 — Unequal-Prior Classification

Suppose the binary prior probabilities are alpha
and beta, with

```math
\alpha+\beta=1.
```

The maximum achievable expected accuracy is

```math
\mathrm{Acc}^\ast=\max\{\alpha,\beta\}.
```

The minimum achievable error probability is

```math
R^\ast=\min\{\alpha,\beta\}.
```

### Proof

Let

```math
u=P(B_a).
```

Then

```math
P(B_b)=1-u.
```

The expected accuracy is

```math
\mathrm{Acc}(\delta)
=
\alpha u+\beta(1-u).
```

Rearranging,

```math
\mathrm{Acc}(\delta)
=
\beta+(\alpha-\beta)u.
```

Since

```math
0\leq u\leq1,
```

this affine expression is maximised at one of
the interval endpoints.

If alpha is greater than beta, always selecting
history a is optimal.

If beta is greater than alpha, always selecting
history b is optimal.

The maximum accuracy is therefore the larger prior
probability.

The minimum error is one minus that quantity.

**Q.E.D.**

### Remark 14.1 — Algorithm-Independent Limitation

The impossibility result does not depend on the
particular algorithm used for historical inference.

It applies to any measurable decision rule based
exclusively on observations possessing the same
conditional distribution under both histories.

---

## 15. Irreducible Multiclass Ambiguity

For each equivalence class, define its prior mass

```math
\Pi_c=\sum_{h:H_h\in C_c}\pi_h.
```

Define the largest individual prior probability
within that class by

```math
\pi_c^{\max}
=
\max_{h:H_h\in C_c}\pi_h.
```

### Theorem 15.1 — Structural Classification Accuracy Bound

For any historical classifier based exclusively
on the available measurements,

```math
\mathrm{Acc}(\delta)
\leq
\sum_{c=1}^{M_O}\pi_c^{\max}.
```

**Equation (7).**

### Proof

Let B-h denote the observation region in which
the classifier selects history H-h.

The expected classification accuracy is

```math
\mathrm{Acc}(\delta)
=
\sum_{h=1}^{K}\pi_hP_h(B_h).
```

Partition the sum by equivalence classes:

```math
\mathrm{Acc}(\delta)
=
\sum_{c=1}^{M_O}
\sum_{h:H_h\in C_c}
\pi_hP_{C_c}(B_h).
```

Every member of a class possesses the same
conditional observable law P-C-c.

For every member of the class,

```math
\pi_h\leq\pi_c^{\max}.
```

Therefore,

```math
\mathrm{Acc}(\delta)
\leq
\sum_c
\pi_c^{\max}
\sum_{h:H_h\in C_c}P_{C_c}(B_h).
```

The classifier's decision regions are disjoint.

Consequently, the total probability assigned to
the decision regions belonging to one class is
at most one:

```math
\sum_{h:H_h\in C_c}P_{C_c}(B_h)\leq1.
```

Substituting gives

```math
\mathrm{Acc}(\delta)
\leq
\sum_c\pi_c^{\max}.
```

**Q.E.D.**

### Corollary 15.1 — Structural Error Lower Bound

```math
R(\delta)
\geq
1-\sum_c\pi_c^{\max}.
```

Equivalently,

```math
R(\delta)
\geq
\sum_c(\Pi_c-\pi_c^{\max}).
```

**Equation (8).**

### Corollary 15.2 — Uniform Prior Bound

If all K historical hypotheses possess equal
positive priors,

```math
\pi_h=\frac{1}{K},
```

then

```math
\mathrm{Acc}(\delta)\leq\frac{M_O}{K}.
```

Consequently,

```math
R(\delta)\geq1-\frac{M_O}{K}.
```

### Remark 15.1 — Structural Bound Versus Finite-Sample Accuracy

These are structural bounds.

They do not generally equal the classification
accuracy attainable from one noisy observation.

Additional ambiguity between distinct equivalence
classes can reduce the actual attainable accuracy.

The structural bound describes the irreducible
ambiguity remaining even if the correct
equivalence class becomes known.

### Worked Example

Suppose six uniformly weighted historical hypotheses
form three observational equivalence classes.

Then

```math
K=6,
\qquad
M_O=3.
```

The structural classification accuracy bound is

```math
\mathrm{Acc}^\ast\leq\frac{3}{6}=0.5.
```

The irreducible error bound is

```math
R^\ast\geq0.5.
```

Thus even perfect identification of the correct
equivalence class would not permit expected
individual-history classification accuracy
greater than 50 percent.

---

## 16. Exponential Historical Forward Operator

The RBIA exponential historical mean is

```math
m_{hj}
=
b_j+
\sum_{e=1}^{E}
s_{he}a_{ej}e^{-\lambda_et_{he}}.
```

Define the attenuated strength of event e in
history h by

```math
w_{he}=s_{he}e^{-\lambda_et_{he}}.
```

Define the attenuation vector

```math
w_h=(w_{h1},\ldots,w_{hE})^\top.
```

Let the event signature matrix be

```math
A\in\mathbb R^{E\times D}.
```

Then the historical expected observation vector is

```math
m_h=b+A^\top w_h.
```

For a fixed observation mask, define

```math
A_O=AP_O^\top.
```

This restricted event signature matrix has
dimensions

```math
A_O\in\mathbb R^{E\times|O|}.
```

Consequently,

```math
m_{h,O}=b_O+A_O^\top w_h.
```

**Equation (9).**

This representation separates the nonlinear
exponential attenuation process from the
linear superposition of attenuated event signatures.

---

## 17. Null-Space Characterisation of Historical Equivalence

### Theorem 17.1 — Historical Null-Space Equivalence

Two exponential-model histories are observationally
equivalent if and only if

```math
A_O^\top(w_a-w_b)=0.
```

Equivalently,

```math
H_a\sim_O H_b
\iff
w_a-w_b\in\ker(A_O^\top).
```

**Equation (10).**

### Proof

By Theorem 5.1,

```math
H_a\sim_O H_b
\iff
m_{a,O}=m_{b,O}.
```

Using the forward representation,

```math
m_{a,O}=b_O+A_O^\top w_a
```

and

```math
m_{b,O}=b_O+A_O^\top w_b.
```

Subtracting the projected means gives

```math
m_{a,O}-m_{b,O}
=
A_O^\top w_a-A_O^\top w_b.
```

The shared baseline cancels.

By linearity,

```math
m_{a,O}-m_{b,O}
=
A_O^\top(w_a-w_b).
```

Consequently,

```math
m_{a,O}=m_{b,O}
\iff
A_O^\top(w_a-w_b)=0.
```

By the definition of a kernel,

```math
A_O^\top(w_a-w_b)=0
\iff
w_a-w_b\in\ker(A_O^\top).
```

Combining these equivalences establishes the theorem.

**Q.E.D.**

### Corollary 17.1 — Identical Attenuation Vectors

If

```math
w_a=w_b,
```

then the histories are observationally equivalent
under every feature mask.

### Corollary 17.2 — Distinct Equivalent Attenuation Vectors

Distinct attenuation vectors may generate the
same observable means whenever their difference
belongs to a nontrivial kernel direction.

### Mathematical Interpretation

Historical ambiguity can arise at two different
stages of the forward operator.

First, different historical strengths and ages may
produce the same attenuation vector.

Second, different attenuation vectors may produce
the same observable feature vector through linear
signature dependence.

These are distinct mathematical sources of
non-identifiability.

---

## 18. Rank-Nullity and Historical Ambiguity

Define the linear imprint operator

```math
B_O=A_O^\top.
```

Its dimensions are

```math
B_O\in\mathbb R^{|O|\times E}.
```

### Theorem 18.1 — Dimension of the Historical Null Space

```math
\dim\ker(B_O)
=
E-\mathrm{rank}(B_O).
```

### Proof

The operator maps an E-dimensional real vector
space into an observed feature space.

The rank-nullity theorem establishes

```math
\dim(\mathbb R^E)
=
\mathrm{rank}(B_O)+\dim\ker(B_O).
```

Since

```math
\dim(\mathbb R^E)=E,
```

rearranging gives

```math
\dim\ker(B_O)
=
E-\mathrm{rank}(B_O).
```

**Q.E.D.**

### Corollary 18.1 — Feature-Dimension Lower Bound

Since

```math
\mathrm{rank}(B_O)\leq\min(E,|O|),
```

the null-space dimension satisfies

```math
\dim\ker(B_O)
\geq
\max\{0,E-|O|\}.
```

### Corollary 18.2 — Underdetermined Linear Imprint Reconstruction

If

```math
E>|O|,
```

then

```math
\dim\ker(B_O)>0.
```

Therefore, the unrestricted linear attenuation
operator is non-injective.

### Remark 18.1 — Finite Candidate Spaces

The dimension inequality concerns reconstruction
over an unrestricted continuous attenuation space.

It does not prove that a particular finite set
of candidate histories contains equivalent pairs.

A one-dimensional observable feature can distinguish
arbitrarily many discrete candidate means if those
means are all distinct.

The exact finite-candidate condition remains
Theorem 17.1.

---

## 19. Complete Linear Inverse Solution Family

Consider the noiseless observed mean equation

```math
B_Ow=y,
```

where

```math
y=m_O-b_O.
```

Assume at least one solution exists.

Choose a particular solution w-zero satisfying

```math
B_Ow_0=y.
```

### Theorem 19.1 — Affine Solution Set

The complete unrestricted real solution set is

```math
\{w:B_Ow=y\}
=
w_0+\ker(B_O).
```

**Equation (11).**

### Proof

Suppose w is any solution.

Then

```math
B_Ow=y
```

and

```math
B_Ow_0=y.
```

Subtracting,

```math
B_O(w-w_0)=0.
```

Hence,

```math
w-w_0\in\ker(B_O).
```

Therefore, w can be written as

```math
w=w_0+v
```

for some

```math
v\in\ker(B_O).
```

Conversely, suppose

```math
w=w_0+v
```

with v in the kernel.

Then

```math
B_Ow=B_Ow_0+B_Ov.
```

Since

```math
B_Ow_0=y,
\qquad
B_Ov=0,
```

we obtain

```math
B_Ow=y.
```

Thus every solution belongs to the stated affine
set, and every member of that affine set is a
solution.

**Q.E.D.**

### Corollary 19.1 — Dimension of the Solution Family

The affine solution set has dimension

```math
E-\mathrm{rank}(B_O).
```

### Corollary 19.2 — Feasible Historical Solution Set

If attenuation vectors are restricted to a
specified admissible set W, then the feasible
solution family is

```math
\mathcal W\cap
\left(w_0+\ker(B_O)\right).
```

### Remark 19.1 — Noiseless Means Versus Noisy Observations

The solution-family theorem concerns exact
expected observation vectors.

A realised noisy observation need not lie in the
range of the noiseless forward operator.

RBIA evaluates probabilistic likelihoods rather
than requiring exact equality between noisy
observations and candidate means.

---

## 20. Identifiability on a Constrained Attenuation Domain

Let

```math
\mathcal W\subseteq\mathbb R^E
```

denote the admissible attenuation-vector domain.

Define its difference set by

```math
\mathcal W-\mathcal W
=
\{u-v:u,v\in\mathcal W\}.
```

### Theorem 20.1 — Exact Constrained Injectivity Criterion

The restricted imprint operator is injective on W
if and only if

```math
\ker(B_O)
\cap
(\mathcal W-\mathcal W)
\subseteq
\{0\}.
```

**Equation (12).**

For a nonempty domain, the intersection equals
the singleton zero set when the condition holds.

### Proof of Necessity

Suppose the operator is injective on W.

Let

```math
v\in
\ker(B_O)\cap(\mathcal W-\mathcal W).
```

By membership in the difference set, there exist
admissible vectors u and w such that

```math
v=u-w.
```

By membership in the kernel,

```math
B_Ov=0.
```

Consequently,

```math
B_Ou-B_Ow=0.
```

Therefore,

```math
B_Ou=B_Ow.
```

Injectivity on the admissible domain implies

```math
u=w.
```

Hence,

```math
v=0.
```

### Proof of Sufficiency

Suppose the stated intersection contains
no nonzero vector.

Let two admissible attenuation vectors satisfy

```math
B_Ou=B_Ow.
```

Then

```math
B_O(u-w)=0.
```

Thus

```math
u-w\in\ker(B_O).
```

Since both vectors are admissible,

```math
u-w\in\mathcal W-\mathcal W.
```

The intersection condition implies

```math
u-w=0.
```

Therefore,

```math
u=w.
```

The operator is injective on W.

**Q.E.D.**

### Mathematical Interpretation

A nontrivial unrestricted kernel does not automatically
imply ambiguity on every constrained parameter domain.

The decisive question is whether a nonzero kernel
direction connects two admissible historical
attenuation vectors.

---

## 21. Identifiability on the Complete Nonnegative Orthant

Attenuated event strengths are nonnegative:

```math
w\in\mathbb R_{\geq0}^{E}.
```

### Theorem 21.1 — Nonnegative Global Identifiability

The linear imprint operator is injective on the
complete nonnegative orthant if and only if

```math
\mathrm{rank}(B_O)=E.
```

**Equation (13).**

### Proof of Sufficiency

If the operator has full column rank, then

```math
\ker(B_O)=\{0\}.
```

The operator is injective on the complete real
space and therefore on its nonnegative subset.

### Proof of Necessity

Suppose the operator does not have full column rank.

Then there exists a nonzero vector v satisfying

```math
B_Ov=0.
```

Decompose v into its positive and negative parts:

```math
v=v^+-v^-,
```

where

```math
v_e^+=\max\{v_e,0\}
```

and

```math
v_e^-=\max\{-v_e,0\}.
```

Both vectors are nonnegative.

Since v is nonzero,

```math
v^+\neq v^-.
```

However,

```math
B_O(v^+-v^-)=0.
```

Consequently,

```math
B_Ov^+=B_Ov^-.
```

Two distinct nonnegative vectors therefore produce
the same observable mean contribution.

The operator is not injective on the complete
nonnegative orthant.

**Q.E.D.**

### Remark 21.1 — More Restrictive Domains

The theorem assumes that the complete nonnegative
orthant is admissible.

Additional restrictions on event strengths,
co-occurrence, ages or candidate configurations
may remove the particular ambiguous solutions.

Such restrictions must be examined through the
constrained injectivity criterion.

---

## 22. Full-Rank Linear Reconstruction

Suppose

```math
\mathrm{rank}(B_O)=E.
```

Then the matrix

```math
B_O^\top B_O
```

is positive definite.

### Theorem 22.1 — Unique Noiseless Attenuation Recovery

For a consistent noiseless observed mean,

```math
y=B_Ow,
```

the attenuation vector is uniquely determined by

```math
w=
(B_O^\top B_O)^{-1}B_O^\top y.
```

### Proof

Multiply the mean equation by the transpose
of the imprint operator:

```math
B_O^\top y=B_O^\top B_Ow.
```

For every nonzero vector v,

```math
v^\top B_O^\top B_Ov
=
\|B_Ov\|_2^2.
```

Full column rank implies

```math
B_Ov\neq0.
```

Therefore,

```math
v^\top B_O^\top B_Ov>0.
```

The Gram matrix is positive definite and invertible.

Multiplying by its inverse gives

```math
w=
(B_O^\top B_O)^{-1}B_O^\top y.
```

The solution is unique because the operator
is injective.

**Q.E.D.**

### Corollary 22.1 — Noise-Weighted Least Squares

For a positive-definite observed covariance,
the unrestricted minimiser of

```math
(y-B_Ow)^\top
\Sigma_O^{-1}
(y-B_Ow)
```

is

```math
\widehat w
=
(B_O^\top\Sigma_O^{-1}B_O)^{-1}
B_O^\top\Sigma_O^{-1}y.
```

This follows from setting the gradient of the
quadratic objective equal to zero.

Full column rank makes the weighted Gram matrix
positive definite.

### Remark 22.1 — Numerical and Physical Constraints

The displayed inverse formulas are mathematical
identities.

Numerical implementations should generally prefer
appropriate matrix factorisation or linear-system
solving methods over explicit matrix inversion.

The unrestricted least-squares estimate may contain
negative components.

Nonnegative or otherwise constrained estimation
requires an appropriate constrained optimisation
problem.

RBIA v0.1.3 does not implement these continuous
attenuation estimation procedures.

---

## 23. Identifiable Linear Historical Quantities

Consider the unrestricted linear model

```math
y=B_Ow.
```

Let c be a fixed vector in the attenuation space.

Define the scalar historical quantity

```math
g(w)=c^\top w.
```

### Theorem 23.1 — Row-Space Identifiability Criterion

The quantity g is identifiable from the complete
noiseless observable mean if and only if

```math
c\in\mathrm{range}(B_O^\top).
```

Equivalently,

```math
c\perp\ker(B_O).
```

### Proof

Two attenuation vectors generate the same
observable mean precisely when

```math
w'-w\in\ker(B_O).
```

Write

```math
w'=w+v,
\qquad
v\in\ker(B_O).
```

Their historical quantity difference is

```math
g(w')-g(w)
=
c^\top(w+v)-c^\top w.
```

Simplifying,

```math
g(w')-g(w)=c^\top v.
```

The quantity is therefore identical across every
linear inverse solution family if and only if

```math
c^\top v=0
```

for every kernel vector.

This is precisely the condition

```math
c\perp\ker(B_O).
```

By the fundamental theorem of linear algebra,

```math
\ker(B_O)^\perp
=
\mathrm{range}(B_O^\top).
```

The stated equivalence follows.

**Q.E.D.**

### Corollary 23.1 — Direct Observable Representation

If the quantity is identifiable, there exists a
vector u satisfying

```math
c=B_O^\top u.
```

Therefore,

```math
c^\top w
=
u^\top B_Ow
=
u^\top y.
```

The identifiable historical quantity can be
expressed directly as a linear functional of
the noiseless observable mean contribution.

### Remark 23.1 — Constrained Historical Quantities

The row-space criterion applies to the unrestricted
real attenuation space and also to the complete
nonnegative orthant.

On a more restricted domain, additional quantities
may be identifiable because not every kernel
direction is admissible.

---

## 24. Worked Example: Linearly Dependent Event Signatures

Consider two events and two observed features.

Suppose their event signature vectors are identical:

```math
a_1=(1,2)^\top,
\qquad
a_2=(1,2)^\top.
```

Assume a zero baseline.

The expected observable vector is

```math
m=w_1a_1+w_2a_2.
```

Substituting the signatures gives

```math
m=(w_1+w_2)(1,2)^\top.
```

### 24.1 — Historical Attenuation Configurations

Consider three candidate histories:

```math
w_A=(3,0)^\top,
```

```math
w_B=(0,3)^\top,
```

and

```math
w_C=(1,2)^\top.
```

Their expected observation vectors are

```math
m_A=(3,6)^\top,
```

```math
m_B=(3,6)^\top,
```

and

```math
m_C=(3,6)^\top.
```

Therefore,

```math
H_A\sim H_B\sim H_C.
```

### 24.2 — Kernel Direction

Consider the vector

```math
v=(1,-1)^\top.
```

The corresponding change in observable mean is

```math
Bv=a_1-a_2.
```

Since the signatures are identical,

```math
Bv=0.
```

Therefore,

```math
v\in\ker(B).
```

### 24.3 — Identifiable Combined Quantity

The total attenuated strength is

```math
g(w)=w_1+w_2.
```

It is identical across all three histories:

```math
g(w_A)=g(w_B)=g(w_C)=3.
```

Thus the total attenuation is identifiable from
the observable probability law.

The individual event contributions are not.

### Mathematical Interpretation

The observations may identify the combined imprint
without identifying which event produced it.

This is a concrete example of partial historical
identifiability.

---

## 25. Strength-Age Confounding

For one historical event, define the attenuated
strength by

```math
w(s,t)=se^{-\lambda t}.
```

Assume

```math
s\geq0,
\qquad
t\geq0,
\qquad
\lambda\geq0.
```

The event contribution to the observable mean is

```math
wa.
```

### Theorem 25.1 — Strength-Age Invariance

For any real displacement delta satisfying
the admissibility requirements, define

```math
t'=t+\delta
```

and

```math
s'=se^{\lambda\delta}.
```

Then

```math
s'e^{-\lambda t'}
=
se^{-\lambda t}.
```

**Equation (14).**

### Proof

Substitute the transformed parameters:

```math
s'e^{-\lambda t'}
=
se^{\lambda\delta}
e^{-\lambda(t+\delta)}.
```

Expand the exponent:

```math
e^{-\lambda(t+\delta)}
=
e^{-\lambda t}e^{-\lambda\delta}.
```

Consequently,

```math
s'e^{-\lambda t'}
=
se^{\lambda\delta}
e^{-\lambda t}
e^{-\lambda\delta}.
```

The displacement factors cancel:

```math
e^{\lambda\delta}
e^{-\lambda\delta}=1.
```

Therefore,

```math
s'e^{-\lambda t'}
=
se^{-\lambda t}.
```

**Q.E.D.**

### Corollary 25.1 — Continuum of Equivalent Configurations

Suppose

```math
s>0,
\qquad
\lambda>0,
```

and strength and age may vary freely over their
nonnegative domains.

For any fixed positive attenuation value w-zero,
the parameter family

```math
s(t)=w_0e^{\lambda t},
\qquad
t\geq0,
```

satisfies

```math
s(t)e^{-\lambda t}=w_0.
```

Thus infinitely many strength-age pairs produce
the same attenuation value.

### Corollary 25.2 — Inability to Separate Strength and Age

Even if the attenuation vector is perfectly
identifiable, individual event strengths and ages
need not be separately identifiable.

### Remark 25.1 — Physical Admissibility

If event strengths or ages are restricted to
bounded ranges, only transformations remaining
inside those ranges are admissible.

Such constraints can reduce or eliminate some
confounding configurations.

They do not invalidate the invariance identity.

---

## 26. General Strength-Age-Decay Confounding

Allow strength, age and decay to vary:

```math
w(s,t,\lambda)=se^{-\lambda t}.
```

### Theorem 26.1 — Complete Positive-Attenuation Equality

For two strictly positive strengths,

```math
se^{-\lambda t}
=
s'e^{-\lambda't'}
```

if and only if

```math
\log s-\lambda t
=
\log s'-\lambda't'.
```

### Proof

Both attenuation values are strictly positive.

Taking natural logarithms gives

```math
\log(se^{-\lambda t})
=
\log(s'e^{-\lambda't'}).
```

Using logarithmic identities,

```math
\log s-\lambda t
=
\log s'-\lambda't'.
```

Conversely, exponentiating this equality recovers
the original attenuation equality.

**Q.E.D.**

### Corollary 26.1 — Identifiable Composite Parameter

When the positive attenuation w is identifiable,
the composite parameter

```math
\log s-\lambda t
```

is identifiable.

This does not imply separate identifiability of
its individual components.

### Corollary 26.2 — Decay-Age Confounding

For fixed positive strength, equality of attenuation
values is equivalent to

```math
\lambda t=\lambda't'.
```

Thus only the decay-age product is identifiable
from that isolated attenuation value.

### Corollary 26.3 — Scale Transformation

For any positive constant c,

```math
\lambda'=c\lambda
```

and

```math
t'=\frac{t}{c}
```

preserve the product

```math
\lambda't'=\lambda t.
```

Consequently, they preserve the event attenuation.

### Remark 26.1 — Shared Decay Parameters

In the RBIA forward constructor, decay parameters
are event-specific and shared across candidate
histories.

A global rescaling of an event's decay parameter
and the corresponding candidate ages can preserve
the complete attenuation column.

Changing the decay parameter independently for
one history is not part of that fixed shared
model specification.

---

## 27. Boundary Degeneracies

### Theorem 27.1 — Absent-Event Age Non-Identifiability

If an event has zero strength,

```math
s=0,
```

then

```math
w=0
```

for every finite admissible age and decay parameter.

### Proof

Substitution gives

```math
w=0\cdot e^{-\lambda t}=0.
```

Therefore, the event contributes no observable imprint.

Its age and decay parameter cannot be recovered
from that absent event's contribution.

**Q.E.D.**

### Theorem 27.2 — Persistent Imprint Age Non-Identifiability

If

```math
\lambda=0,
```

then

```math
w=se^0=s.
```

Consequently, the attenuation is independent of
the elapsed time.

The event age is not identifiable through this
persistent imprint alone.

### Theorem 27.3 — Zero-Age Decay Non-Identifiability

If

```math
t=0,
```

then

```math
w=se^{-\lambda\cdot0}=s.
```

The event attenuation is independent of its
decay parameter.

Consequently, that zero-age contribution alone
cannot identify the decay parameter.

### Theorem 27.4 — Invisible Event Signature

If the observed signature of an event is zero,

```math
a_{e,O}=0,
```

then its observable contribution is

```math
w_ea_{e,O}=0
```

for every admissible strength, age and decay.

Therefore, those parameters cannot be identified
from that event's contribution to the selected
observed features.

### Remark 27.1 — Absence Versus Numerical Underflow

Under exact real arithmetic, for finite age and decay,

```math
se^{-\lambda t}>0
```

whenever strength is strictly positive.

A sufficiently attenuated positive contribution
may nevertheless underflow or be numerically
truncated to zero in the implementation.

Exact mathematical event absence and numerical
representation as zero must not be treated as
universally equivalent.

---

## 28. Age Recovery Under Known Strength and Decay

Consider an isolated event whose positive
attenuated strength w has been identified.

Suppose its strength and decay are independently
known and strictly positive:

```math
s>0,
\qquad
\lambda>0.
```

### Theorem 28.1 — Unique Conditional Age Recovery

For an admissible attenuation satisfying

```math
0<w\leq s,
```

the unique nonnegative age is

```math
t=\frac{1}{\lambda}\log\frac{s}{w}.
```

**Equation (15).**

### Proof

Start with the attenuation equation:

```math
w=se^{-\lambda t}.
```

Divide by the positive strength:

```math
\frac{w}{s}=e^{-\lambda t}.
```

Taking logarithms,

```math
\log\frac{w}{s}=-\lambda t.
```

Since the decay parameter is positive,

```math
t=-\frac{1}{\lambda}\log\frac{w}{s}.
```

Equivalently,

```math
t=\frac{1}{\lambda}\log\frac{s}{w}.
```

The assumption that w is at most s ensures
the logarithm is nonnegative.

Therefore, the recovered age is admissible.

Uniqueness follows because the exponential attenuation
function is strictly decreasing in t when strength
and decay are positive.

**Q.E.D.**

### Corollary 28.1 — Strength Recovery Under Known Age and Decay

If age and decay are known, then

```math
s=we^{\lambda t}.
```

### Corollary 28.2 — Decay Recovery Under Known Strength and Positive Age

If strength is positive and known, and age is
positive and known, then

```math
\lambda=\frac{1}{t}\log\frac{s}{w}.
```

### Remark 28.1 — Conditional Nature of the Recovery Formulas

These recovery identities assume that the relevant
attenuation has already been identified.

They do not establish that the attenuation itself
can be recovered uniquely from overlapping event
signatures or noisy measurements.

They also depend on the independent validity
of the supplied known parameters.

---

## 29. Sensitivity of Recovered Historical Age

Under the assumptions of Theorem 28.1,

```math
t(w)=\frac{1}{\lambda}\log\frac{s}{w}.
```

### Proposition 29.1 — Attenuation Sensitivity

```math
\frac{dt}{dw}
=
-\frac{1}{\lambda w}.
```

### Proof

Rewrite the age equation as

```math
t(w)=
\frac{\log s-\log w}{\lambda}.
```

Differentiating with respect to w gives

```math
\frac{dt}{dw}
=
-\frac{1}{\lambda w}.
```

**Q.E.D.**

### Corollary 29.1 — Weak-Imprint Ill-Conditioning

For fixed positive decay,

```math
\left|\frac{dt}{dw}\right|
\longrightarrow\infty
```

as the positive attenuation approaches zero.

Consequently, recovering age from an extremely weak
imprint can be highly sensitive to measurement or
estimation error.

### Proposition 29.2 — Exact Age Perturbation Formula

For two positive admissible attenuation values,

```math
t(w')-t(w)
=
\frac{1}{\lambda}\log\frac{w}{w'}.
```

### Corollary 29.2 — Stability Away from Zero

If

```math
w,w'\geq\varepsilon>0,
```

then

```math
|t(w')-t(w)|
\leq
\frac{|w'-w|}{\lambda\varepsilon}.
```

### Proof

By the mean value theorem, there exists a value
xi between w and w-prime such that

```math
t(w')-t(w)
=
-\frac{w'-w}{\lambda\xi}.
```

Since both endpoints are at least epsilon,

```math
\xi\geq\varepsilon.
```

Taking absolute values gives the result.

**Q.E.D.**

### Mathematical Interpretation

An age parameter may be structurally identifiable
under known strength and decay while still being
practically difficult to estimate.

Injectivity alone does not guarantee a
well-conditioned inverse.

---

## 30. Differential Identifiability of the Forward Operator

Consider a continuous historical parameter vector

```math
\theta\in\Theta\subseteq\mathbb R^P.
```

Let the observed forward operator be

```math
\mu_O(\theta)\in\mathbb R^{|O|}.
```

Assume the forward operator is continuously
differentiable on an open neighbourhood of
an interior parameter point.

Define its Jacobian by

```math
J_O(\theta)
=
\frac{\partial\mu_O(\theta)}
{\partial\theta^\top}.
```

The Jacobian has dimensions

```math
J_O(\theta)\in\mathbb R^{|O|\times P}.
```

### Proposition 30.1 — First-Order Historical Perturbation

For a sufficiently small parameter perturbation,

```math
\mu_O(\theta+\Delta\theta)
=
\mu_O(\theta)
+
J_O(\theta)\Delta\theta
+
o(\|\Delta\theta\|_2).
```

This is the first-order differentiability expansion.

### Definition 30.1 — First-Order Invisible Direction

A parameter direction v is first-order invisible if

```math
J_O(\theta)v=0.
```

Such a direction belongs to the local Jacobian kernel.

### Remark 30.1 — Differential Versus Exact Equivalence

A first-order invisible direction does not necessarily
generate an exact continuum of equivalent parameters.

Higher-order terms may distinguish parameter
configurations that are indistinguishable at
first order.

The Jacobian kernel and the exact nonlinear
equivalence set are therefore different objects.

---

## 31. Local Identifiability from Full Jacobian Rank

### Definition 31.1 — Local Injectivity

The forward operator is locally injective at a
parameter point theta-zero if there exists a
neighbourhood containing that point on which
the forward operator is injective.

### Theorem 31.1 — Full-Rank Sufficient Condition

Suppose the forward operator is continuously
differentiable on an open neighbourhood of
theta-zero and

```math
\mathrm{rank}(J_O(\theta_0))=P.
```

Then the forward operator is locally injective
at theta-zero.

### Proof

Full column rank implies that there exists a
selection of P output coordinates whose corresponding
square Jacobian minor is nonsingular.

Let

```math
\widetilde\mu:\Theta\longrightarrow\mathbb R^P
```

denote the forward map restricted to those selected
output coordinates.

Its square Jacobian at theta-zero is invertible.

By the inverse function theorem, the restricted
output map possesses a locally defined inverse
on a sufficiently small neighbourhood.

Consequently, the restricted output map is
locally injective.

If two parameters in that neighbourhood possess
identical complete observed forward outputs,
then they also possess identical restricted outputs.

Local injectivity of the restricted map implies
that the parameters are equal.

Therefore, the complete observed forward operator
is locally injective at theta-zero.

**Q.E.D.**

### Remark 31.1 — Full Rank Is Sufficient, Not Necessary

A rank-deficient Jacobian at an isolated point
does not automatically establish local
non-identifiability.

For example, the scalar function

```math
f(u)=u^3
```

is globally injective.

However,

```math
f'(0)=0.
```

Therefore, its Jacobian is rank deficient at zero
despite injectivity.

### Remark 31.2 — Local Versus Global Identifiability

Local injectivity does not establish global
injectivity.

Different, widely separated parameter regions may
still contain configurations with identical
observable outputs.

Global identifiability requires examination of
the complete admissible parameter space.

### Remark 31.3 — Boundary Points

The inverse function theorem is applied here to
interior points of an open parameter domain
or a suitable smooth extension.

Parameters on nonnegative-domain boundaries
require separate constrained analysis.

---

## 32. Constant-Rank Non-Identifiability

### Theorem 32.1 — Local Solution Manifold

Suppose the continuously differentiable forward
operator has constant Jacobian rank r throughout
a neighbourhood of an interior parameter point.

Assume

```math
r<P.
```

Then the local set of parameters producing the
same forward output has dimension

```math
P-r.
```

### Proof

By the constant rank theorem, suitable local
coordinate transformations put the forward
operator into the form

```math
(u_1,\ldots,u_P)
\longmapsto
(u_1,\ldots,u_r,0,\ldots,0).
```

Fixing the output fixes the first r transformed
parameter coordinates.

The remaining

```math
P-r
```

coordinates remain locally free.

Therefore, the local level set of the forward
operator is a manifold of dimension P minus r.

Since r is strictly less than P, this dimension
is positive.

The local solution set consequently contains
distinct parameters with identical forward outputs.

**Q.E.D.**

### Remark 32.1 — Importance of the Constant-Rank Assumption

The constant-rank assumption cannot be omitted.

Rank deficiency at a single parameter point
does not establish a positive-dimensional exact
solution family.

---

## 33. Exponential Forward-Operator Jacobian

Consider a single historical configuration with
event parameters s, t and fixed lambda.

The observed mean is

```math
\mu_O(s,t)
=
b_O+
\sum_{e=1}^{E}
s_ee^{-\lambda_et_e}a_{e,O}.
```

### Proposition 33.1 — Strength Derivative

```math
\frac{\partial\mu_O}{\partial s_e}
=
e^{-\lambda_et_e}a_{e,O}.
```

### Proposition 33.2 — Age Derivative

```math
\frac{\partial\mu_O}{\partial t_e}
=
-\lambda_es_ee^{-\lambda_et_e}a_{e,O}.
```

### Proposition 33.3 — Decay Derivative

If the decay parameter is treated as variable
in an extended parameter model,

```math
\frac{\partial\mu_O}{\partial\lambda_e}
=
-t_es_ee^{-\lambda_et_e}a_{e,O}.
```

These derivatives follow directly from the
exponential forward equation.

### Theorem 33.1 — Strength-Age Jacobian Dependence

For each event,

```math
\frac{\partial\mu_O}{\partial t_e}
=
-\lambda_es_e
\frac{\partial\mu_O}{\partial s_e}.
```

### Proof

Multiplying the strength derivative by
negative lambda-e times s-e gives

```math
-\lambda_es_e
\frac{\partial\mu_O}{\partial s_e}
=
-\lambda_es_ee^{-\lambda_et_e}a_{e,O}.
```

The right-hand side is precisely the age derivative.

Therefore, the two derivative columns are
linearly dependent.

**Q.E.D.**

### Corollary 33.1 — Rank Bound for Joint Strength-Age Parameters

For a single history with 2E freely varying
strength and age coordinates,

```math
\mathrm{rank}(J_O)
\leq
\mathrm{rank}(A_O)
\leq
\min(E,|O|).
```

### Proof

Every strength and age derivative is a scalar
multiple of one observed event signature.

All Jacobian columns therefore lie within the
linear span of the E observed event signatures.

The dimension of that span equals the rank
of the restricted signature matrix.

This establishes the bound.

**Q.E.D.**

### Mathematical Interpretation

Increasing the number of measured features does
not automatically resolve strength-age confounding.

Even if all attenuated event strengths are
independently observable, the measurement model
may still identify only their composite
attenuation values.

---

## 34. Differential Direction of Exact Strength-Age Invariance

Consider one event with positive strength and
fixed decay.

The exact invariant transformation is

```math
s(\delta)=se^{\lambda\delta}
```

and

```math
t(\delta)=t+\delta.
```

### Theorem 34.1 — Tangent Kernel Direction

The tangent direction of this invariant
parameter curve at delta equal to zero is

```math
v=(\lambda s,1)^\top.
```

It satisfies

```math
J_Ov=0.
```

### Proof

Differentiate the invariant parameter curve:

```math
\frac{ds(\delta)}{d\delta}
=
\lambda se^{\lambda\delta}.
```

At delta equal to zero,

```math
\frac{ds}{d\delta}=\lambda s.
```

Similarly,

```math
\frac{dt}{d\delta}=1.
```

Thus the tangent vector is

```math
v=(\lambda s,1)^\top.
```

Applying the forward Jacobian gives

```math
J_Ov
=
\lambda s
\frac{\partial\mu_O}{\partial s}
+
\frac{\partial\mu_O}{\partial t}.
```

Substitute the derivatives:

```math
J_Ov
=
\lambda se^{-\lambda t}a_O
-
\lambda se^{-\lambda t}a_O.
```

The two terms cancel.

Therefore,

```math
J_Ov=0.
```

**Q.E.D.**

### Mathematical Interpretation

This kernel direction is not merely a first-order
approximation to ambiguity.

It is tangent to an explicitly established exact
invariance family.

The differential and global confounding results
are therefore mathematically consistent.

---

## 35. Fisher Information and Local Identifiability

**Status: Derived continuous-parameter theory;
not an implemented RBIA diagnostic.**

Consider the extended Gaussian observation model

```math
X_O\mid\theta
\sim
\mathcal N_{|O|}(\mu_O(\theta),\Sigma_O),
```

where the covariance is fixed and positive definite.

The log-likelihood, up to a parameter-independent
constant, is

```math
\ell(\theta;x_O)
=
-\frac{1}{2}
(x_O-\mu_O(\theta))^\top
\Sigma_O^{-1}
(x_O-\mu_O(\theta)).
```

### Theorem 35.1 — Parameter Score

The parameter gradient is

```math
\nabla_\theta\ell
=
J_O^\top
\Sigma_O^{-1}
(x_O-\mu_O(\theta)).
```

### Proof

Define the residual

```math
r=x_O-\mu_O(\theta).
```

Its differential is

```math
dr=-J_O\,d\theta.
```

Differentiating the quadratic log-likelihood,

```math
d\ell
=
-\frac{1}{2}
\left[
(dr)^\top\Sigma_O^{-1}r
+
r^\top\Sigma_O^{-1}dr
\right].
```

Since the inverse covariance is symmetric,

```math
d\ell=-r^\top\Sigma_O^{-1}dr.
```

Substituting the residual differential,

```math
d\ell
=
r^\top\Sigma_O^{-1}J_O\,d\theta.
```

Recognising the gradient establishes the formula.

**Q.E.D.**

### Theorem 35.2 — Fisher Information Matrix

The Fisher information matrix for one observation is

```math
\mathcal I_O(\theta)
=
J_O^\top\Sigma_O^{-1}J_O.
```

**Equation (16).**

### Proof

By definition,

```math
\mathcal I_O(\theta)
=
\mathbb E_\theta
[
(\nabla_\theta\ell)
(\nabla_\theta\ell)^\top
].
```

Substitute the score representation:

```math
\mathcal I_O(\theta)
=
J_O^\top\Sigma_O^{-1}
\mathbb E_\theta[rr^\top]
\Sigma_O^{-1}J_O.
```

The Gaussian residual has zero mean and
covariance Sigma-O.

Consequently,

```math
\mathbb E_\theta[rr^\top]=\Sigma_O.
```

Substituting,

```math
\mathcal I_O(\theta)
=
J_O^\top\Sigma_O^{-1}
\Sigma_O
\Sigma_O^{-1}J_O.
```

Simplifying establishes the result.

**Q.E.D.**

### Corollary 35.1 — Positive Semidefiniteness

For every parameter direction v,

```math
v^\top\mathcal I_Ov
=
(J_Ov)^\top\Sigma_O^{-1}(J_Ov).
```

Equivalently,

```math
v^\top\mathcal I_Ov
=
\|\Sigma_O^{-1/2}J_Ov\|_2^2
\geq0.
```

Thus Fisher information is positive semidefinite.

### Theorem 35.3 — Equality of Information and Jacobian Kernels

```math
\ker(\mathcal I_O)
=
\ker(J_O).
```

### Proof

If

```math
J_Ov=0,
```

then directly,

```math
\mathcal I_Ov
=
J_O^\top\Sigma_O^{-1}J_Ov=0.
```

Conversely, if

```math
\mathcal I_Ov=0,
```

then

```math
v^\top\mathcal I_Ov=0.
```

By Corollary 35.1,

```math
\|\Sigma_O^{-1/2}J_Ov\|_2^2=0.
```

The inverse covariance square root is invertible.

Consequently,

```math
J_Ov=0.
```

The kernels coincide.

**Q.E.D.**

### Corollary 35.2 — Fisher Information Rank

```math
\mathrm{rank}(\mathcal I_O)
=
\mathrm{rank}(J_O).
```

### Remark 35.1 — Singular Fisher Information

Exact strength-age confounding produces Jacobian
kernel directions and therefore singular Fisher
information for the corresponding unrestricted
parameter model.

However, Fisher information singularity at an
isolated parameter point does not by itself prove
global or local non-identifiability.

Ordinary inverse-information uncertainty formulas
cannot be applied without checking the required
regularity and nonsingularity conditions.

---

## 36. Repeated Observations and Structural Non-Identifiability

Suppose n conditionally independent observations
concern the same latent history.

For a fixed observation mask, their joint
conditional likelihood is

```math
L_h^{(n)}
=
\prod_{i=1}^{n}L_h(x_O^{(i)}).
```

### Theorem 36.1 — Equivalence Under Arbitrarily Many Observations

If

```math
H_a\sim_O H_b,
```

then the joint conditional probability laws
for any finite number of independent repeated
observations are identical.

### Proof

Observational equivalence implies equality of
the individual measurement likelihoods:

```math
L_a(x_O)=L_b(x_O)
```

for every available observation.

Therefore, for each repeated observation,

```math
L_a(x_O^{(i)})
=
L_b(x_O^{(i)}).
```

Multiplying these equalities over all observations,

```math
\prod_{i=1}^{n}L_a(x_O^{(i)})
=
\prod_{i=1}^{n}L_b(x_O^{(i)}).
```

By conditional independence, these products
are the corresponding joint likelihoods.

Consequently,

```math
L_a^{(n)}=L_b^{(n)}.
```

This holds for every positive integer n.

**Q.E.D.**

### Corollary 36.1 — Repeated-Evidence Odds Preservation

For positively supported equivalent histories,

```math
\frac{p_a^{(n)}}{p_b^{(n)}}
=
\frac{\pi_a}{\pi_b}
```

for every finite observation count.

### Corollary 36.2 — Infinite Observation Sequences

Under the same conditionally independent and
identically distributed generating model, equivalent
histories also induce identical probability laws
on the infinite observation sequence.

This follows because all finite-dimensional
distributions coincide, and those distributions
determine the probability measure on the countable
product observation space.

### Remark 36.1 — Fundamental Impossibility

Unlimited repeated measurements can improve
estimation of an observable mean.

They cannot distinguish latent historical
configurations that induce the same observable law.

A different measurement mechanism, independent
parameter constraint or additional historically
informative variable is required to resolve
that structural ambiguity.

---

## 37. Asymptotic Recovery of an Equivalence Class

**Status: Derived theoretical result; repeated
evidence pooling is not directly implemented
by RBIA v0.1.3.**

Suppose the true historical hypothesis is H-star
and its prior probability is positive.

Let

```math
C^\ast=[H^\ast]_O
```

denote its observational equivalence class.

Assume the repeated observations are conditionally
independent and identically distributed according
to the specified Gaussian observation law of
the true history.

Let

```math
\mu_\ast=m_{\ast,O}.
```

### Theorem 37.1 — Expected Log-Likelihood Contrast

For another historical hypothesis H-b, define

```math
Y_i=
\log
\frac{L_b(X_O^{(i)})}
{L_\ast(X_O^{(i)})}.
```

Then under the true history,

```math
\mathbb E_\ast[Y_i]
=
-\frac{1}{2}d_{\ast b,O}^2.
```

### Proof

Define

```math
\Delta_b=\mu_\ast-m_{b,O}.
```

Under the true history, write

```math
X_O=\mu_\ast+\varepsilon,
```

where

```math
\mathbb E[\varepsilon]=0
```

and

```math
\mathrm{Cov}(\varepsilon)=\Sigma_O.
```

The residual relative to the alternative history is

```math
X_O-m_{b,O}
=
\varepsilon+\Delta_b.
```

Let

```math
Q_O=\Sigma_O^{-1}.
```

The log-likelihood ratio is

```math
Y
=
-\frac{1}{2}
\left[
(\varepsilon+\Delta_b)^\top
Q_O(\varepsilon+\Delta_b)
-
\varepsilon^\top Q_O\varepsilon
\right].
```

Expanding and cancelling the common quadratic term,

```math
Y
=
-\varepsilon^\top Q_O\Delta_b
-
\frac{1}{2}\Delta_b^\top Q_O\Delta_b.
```

Taking expectations eliminates the linear
zero-mean noise contribution.

Consequently,

```math
\mathbb E_\ast[Y]
=
-\frac{1}{2}\Delta_b^\top Q_O\Delta_b.
```

The quadratic expression equals the squared
Mahalanobis separation.

Therefore,

```math
\mathbb E_\ast[Y]
=
-\frac{1}{2}d_{\ast b,O}^2.
```

**Q.E.D.**

### Theorem 37.2 — Exclusion of Distinct Observable Histories

Suppose another supported history does not belong
to the true equivalence class.

Then

```math
\frac{p_b^{(n)}}{p_\ast^{(n)}}
\longrightarrow0
```

almost surely as the observation count increases.

### Proof

The repeated-observation posterior odds satisfy

```math
\log\frac{p_b^{(n)}}{p_\ast^{(n)}}
=
\log\frac{\pi_b}{\pi_\ast}
+
\sum_{i=1}^{n}Y_i.
```

Divide by n:

```math
\frac{1}{n}
\log\frac{p_b^{(n)}}{p_\ast^{(n)}}
=
\frac{1}{n}\log\frac{\pi_b}{\pi_\ast}
+
\frac{1}{n}\sum_{i=1}^{n}Y_i.
```

The first term converges to zero because the
prior odds are fixed and finite.

The Gaussian log-likelihood contrasts are
independent and identically distributed with
finite absolute expectation.

By the strong law of large numbers,

```math
\frac{1}{n}\sum_{i=1}^{n}Y_i
\longrightarrow
-\frac{1}{2}d_{\ast b,O}^2
```

almost surely.

Since the alternative history belongs to a
different equivalence class,

```math
d_{\ast b,O}^2>0.
```

Consequently, the limiting average log-odds
is strictly negative:

```math
\frac{1}{n}
\log\frac{p_b^{(n)}}{p_\ast^{(n)}}
\longrightarrow
-\frac{1}{2}d_{\ast b,O}^2<0.
```

Thus the unscaled log-odds tend to negative
infinity.

Exponentiating establishes

```math
\frac{p_b^{(n)}}{p_\ast^{(n)}}
\longrightarrow0.
```

**Q.E.D.**

### Theorem 37.3 — Equivalence-Class Posterior Consistency

Under the stated assumptions,

```math
P(H\in C^\ast\mid X_O^{(1)},\ldots,X_O^{(n)})
\longrightarrow1
```

almost surely.

For each individual historical hypothesis,

```math
p_h^{(n)}
\longrightarrow
\begin{cases}
\dfrac{\pi_h}{\Pi_{C^\ast}},
& H_h\in C^\ast,\\
0,
& H_h\notin C^\ast.
\end{cases}
```

**Equation (17).**

### Proof

Every supported history outside the true
equivalence class has posterior odds relative
to the true history converging to zero.

Since

```math
p_\ast^{(n)}\leq1,
```

we have

```math
p_b^{(n)}
=
\frac{p_b^{(n)}}{p_\ast^{(n)}}p_\ast^{(n)}
\leq
\frac{p_b^{(n)}}{p_\ast^{(n)}}.
```

Therefore, every supported posterior coordinate
outside the true class converges to zero.

Unsupported histories already possess zero
posterior probability.

There are finitely many candidate histories.

Consequently, their total posterior mass
outside the true class converges to zero.

Since the complete posterior is normalised,

```math
P(C^\ast\mid X_O^{(1)},\ldots,X_O^{(n)})
\longrightarrow1.
```

Within the true class, Theorem 13.1 establishes
preservation of the normalised internal prior.

Thus,

```math
p_h^{(n)}
=
P(C^\ast\mid X_O^{(1)},\ldots,X_O^{(n)})
\frac{\pi_h}{\Pi_{C^\ast}}
```

for every class member.

Taking limits proves the result.

**Q.E.D.**

### Corollary 37.1 — Individual Historical Consistency

If the true equivalence class contains exactly
one positively supported history, then

```math
p_\ast^{(n)}\longrightarrow1.
```

If the true class contains multiple positively
supported histories, the limiting individual
posterior remains distributed according to
their relative prior probabilities.

### Corollary 37.2 — Attainability of the Structural Accuracy Bound

Under the correctly specified finite Gaussian
model and repeated conditionally independent
observations of each entity, the expected accuracy
of a MAP classifier converges to

```math
\sum_{c=1}^{M_O}\pi_c^{\max}.
```

To see this, conditional on the true equivalence
class, the largest posterior coordinate converges
to its largest normalised prior probability.

The limiting conditional maximum is therefore

```math
\frac{\pi_c^{\max}}{\Pi_c}
```

for each class of positive prior mass.

Since maximum posterior probability is bounded
between zero and one, dominated convergence permits
taking expectations.

Weighting each class by its prior probability gives

```math
\sum_{c:\Pi_c>0}
\Pi_c
\frac{\pi_c^{\max}}{\Pi_c}
=
\sum_c\pi_c^{\max}.
```

Thus the irreducible structural classification
bound is asymptotically attained under these
additional assumptions.

### Mathematical Interpretation

Repeated observations resolve ambiguity between
distinct Gaussian equivalence classes in the limit.

They do not resolve ambiguity within an exact
equivalence class.

This is the precise distinction between consistency
of observable-class reconstruction and consistency
of individual historical reconstruction.

---

## 38. Multiple Observation Masks

Consider two fixed observed-coordinate sets

```math
O_1\subseteq O_2.
```

### Theorem 38.1 — Equivalence Refinement

```math
H_a\sim_{O_2}H_b
\implies
H_a\sim_{O_1}H_b.
```

### Proof

Observational equivalence on the larger feature
set means

```math
m_{aj}=m_{bj}
```

for every feature belonging to O-2.

Every feature in O-1 also belongs to O-2.

Consequently, equality holds on O-1.

By the Gaussian equivalence theorem,

```math
H_a\sim_{O_1}H_b.
```

**Q.E.D.**

### Corollary 38.1 — Quotient Class Refinement

Every equivalence class under O-2 is contained
within an equivalence class under O-1.

Therefore, adding observed features can refine
the historical partition.

It cannot merge two previously distinct
equivalence classes.

### Corollary 38.2 — Class Count Monotonicity

```math
M_{O_1}\leq M_{O_2}.
```

### Corollary 38.3 — Feature-Removal Ambiguity

Removing observed features may merge previously
distinct equivalence classes.

This can create structural ambiguity that was
absent from the complete measurement space.

### Remark 38.1 — Informative Missingness

The theorem concerns the Gaussian measurement
laws for fixed coordinate projections.

If the missingness pattern itself supplies
additional information about history, the
complete observed-data equivalence relation
must include that pattern.

---

## 39. Identifiability Through Complementary Measurement Systems

Suppose an entity is examined through several
distinct linear measurement systems.

For measurement system k, let

```math
y_k=B_kw.
```

Assume every measurement system concerns the same
attenuation vector.

Define the combined operator by stacking the
individual operators vertically:

```math
\mathcal B=
\begin{pmatrix}
B_1\\
B_2\\
\vdots\\
B_L
\end{pmatrix}.
```

### Theorem 39.1 — Intersection of Measurement Kernels

```math
\ker(\mathcal B)
=
\bigcap_{k=1}^{L}\ker(B_k).
```

### Proof

A vector v belongs to the kernel of the
combined operator if and only if

```math
\mathcal Bv=0.
```

By the stacked construction, this holds if and
only if

```math
B_kv=0
```

for every measurement system k.

That condition is equivalent to

```math
v\in\ker(B_k)
```

for every k.

Therefore,

```math
v\in\bigcap_{k=1}^{L}\ker(B_k).
```

The two sets are identical.

**Q.E.D.**

### Corollary 39.1 — Combined Identifiability Condition

The unrestricted attenuation vector is identifiable
through the combined measurement system if and
only if

```math
\bigcap_{k=1}^{L}\ker(B_k)=\{0\}.
```

### Corollary 39.2 — Complementary Measurements

Individual measurement systems may each be
non-injective while their combined operator
is injective.

### Worked Example

Consider two attenuation coordinates.

The first measurement system observes

```math
y_1=w_1+w_2.
```

The second measurement system observes

```math
y_2=w_1-w_2.
```

Neither scalar measurement separately identifies
both coordinates.

However, adding the two equations gives

```math
y_1+y_2=2w_1.
```

Subtracting the second equation from the first gives

```math
y_1-y_2=2w_2.
```

Therefore,

```math
w_1=\frac{y_1+y_2}{2},
```

and

```math
w_2=\frac{y_1-y_2}{2}.
```

The combined measurements uniquely determine
both attenuation coordinates.

### Remark 39.1 — Limits of Complementary Measurements

Complementary measurements of the same attenuation
vector may resolve signature-based ambiguity.

They do not necessarily resolve strength-age
confounding if every measurement depends on
strength and age exclusively through the same
attenuation product.

---

## 40. Example of Breaking Strength-Age Confounding

**Status: Hypothetical mathematical extension;
not part of the current RBIA API.**

Suppose a single historical event generates two
independently calibrated attenuation measurements
with distinct known decay parameters.

Assume the measurements have been corrected for
their known signature amplitudes.

Let

```math
u_1=se^{-\lambda_1t}
```

and

```math
u_2=se^{-\lambda_2t},
```

where

```math
s>0,
\qquad
t\geq0,
\qquad
\lambda_1\neq\lambda_2.
```

### Theorem 40.1 — Dual-Decay Parameter Recovery

For consistent positive attenuation measurements,

```math
t=
\frac{\log(u_1/u_2)}
{\lambda_2-\lambda_1}.
```

The strength is then

```math
s=u_1e^{\lambda_1t}.
```

### Proof

Take the ratio of the two attenuation equations:

```math
\frac{u_1}{u_2}
=
\frac{se^{-\lambda_1t}}
{se^{-\lambda_2t}}.
```

The positive strength cancels:

```math
\frac{u_1}{u_2}
=
e^{(\lambda_2-\lambda_1)t}.
```

Taking logarithms,

```math
\log\frac{u_1}{u_2}
=
(\lambda_2-\lambda_1)t.
```

Since the decay parameters differ, division
by their difference is valid.

Consequently,

```math
t=
\frac{\log(u_1/u_2)}
{\lambda_2-\lambda_1}.
```

Substituting the identified age into the first
attenuation equation gives

```math
s=u_1e^{\lambda_1t}.
```

Both parameters are uniquely determined by
the consistent noiseless measurements.

**Q.E.D.**

### Remark 40.1 — Necessary Additional Physical Information

The result requires two genuinely different
known decay responses associated with the same
underlying strength and elapsed time.

The current RBIA exponential constructor assigns
one shared decay parameter per modelled event.

Consequently, this dual-decay construction is an
illustrative extension, not an implemented
feature-dependent decay capability.

### Remark 40.2 — Repeated Measurements with the Same Decay Law

Repeated observations under one fixed decay
response do not automatically break the
strength-age confounding.

The second observation must introduce an
independent parameter relationship rather
than simply repeat the same composite quantity.

### Remark 40.3 — Near-Equal Decay Parameters

Although distinct decay parameters establish
structural identifiability in the noiseless
dual-response model, the recovery formula becomes
sensitive when the difference between decay
parameters approaches zero.

Structural identifiability and numerical conditioning
remain distinct.

---

## 41. Complete Worked Historical Quotient Example

Consider four candidate historical hypotheses
with expected observation vectors

```math
m_A=(1,0)^\top,
```

```math
m_B=(1,0)^\top,
```

```math
m_C=(1,2)^\top,
```

and

```math
m_D=(2,0)^\top.
```

Choose prior probabilities

```math
\pi=(0.1,0.3,0.2,0.4)^\top.
```

The measurement covariance is shared.

### 41.1 — Complete Feature Availability

When both features are observed, the equivalence
classes are

```math
C_1=\{H_A,H_B\},
```

```math
C_2=\{H_C\},
```

and

```math
C_3=\{H_D\}.
```

The quotient space contains three distinct
observable historical classes.

Their prior probabilities are

```math
\Pi_1=0.1+0.3=0.4,
```

```math
\Pi_2=0.2,
```

and

```math
\Pi_3=0.4.
```

### 41.2 — Internal Class Probabilities

Within the first class,

```math
P(H_A\mid C_1,x_O)
=
\frac{0.1}{0.4}
=
0.25.
```

Similarly,

```math
P(H_B\mid C_1,x_O)
=
\frac{0.3}{0.4}
=
0.75.
```

These values remain unchanged for every
available observation.

### 41.3 — Posterior Probability Limits

The individual posterior bounds are

```math
p_A(x_O)\leq0.25
```

and

```math
p_B(x_O)\leq0.75.
```

If repeated correctly modelled observations
establish the first equivalence class with
posterior probability approaching one, then

```math
p_A^{(n)}\longrightarrow0.25
```

and

```math
p_B^{(n)}\longrightarrow0.75.
```

The data cannot resolve the distinction
between H-A and H-B.

### 41.4 — Removal of the Second Feature

Now retain only the first feature.

The projected historical means are

```math
m_{A,O}=1,
\qquad
m_{B,O}=1,
```

```math
m_{C,O}=1,
\qquad
m_{D,O}=2.
```

The new equivalence classes are

```math
C'_1=\{H_A,H_B,H_C\}
```

and

```math
C'_2=\{H_D\}.
```

The first three histories have become
observationally equivalent.

The new first-class prior probability is

```math
\Pi'_1=0.1+0.3+0.2=0.6.
```

Its internal historical distribution is

```math
\left(
\frac{0.1}{0.6},
\frac{0.3}{0.6},
\frac{0.2}{0.6}
\right)^\top.
```

Equivalently,

```math
\left(
\frac{1}{6},
\frac{1}{2},
\frac{1}{3}
\right)^\top.
```

### 41.5 — Structural Classification Accuracy Bounds

With both features observed, the bound is

```math
\mathrm{Acc}^\ast
\leq
0.3+0.2+0.4
=
0.9.
```

With only the first feature observed,

```math
\mathrm{Acc}^\ast
\leq
0.3+0.4
=
0.7.
```

With no features observed,

```math
\mathrm{Acc}^\ast
\leq
\max\{0.1,0.3,0.2,0.4\}
=
0.4.
```

The successive feature removals increase
structural historical ambiguity.

These bounds do not include additional
finite-sample error between distinct
Gaussian equivalence classes.

---

## 42. Worked Strength-Age Confounding Example

Consider one event with a known decay parameter

```math
\lambda=\log2.
```

Choose two historical configurations:

```math
s_A=4,
\qquad
t_A=1,
```

and

```math
s_B=8,
\qquad
t_B=2.
```

### 42.1 — First Historical Attenuation

```math
w_A=4e^{-(\log2)(1)}.
```

Using

```math
e^{-\log2}=\frac{1}{2},
```

we obtain

```math
w_A=4\left(\frac{1}{2}\right)=2.
```

### 42.2 — Second Historical Attenuation

```math
w_B=8e^{-(\log2)(2)}.
```

Using

```math
e^{-2\log2}=\frac{1}{4},
```

we obtain

```math
w_B=8\left(\frac{1}{4}\right)=2.
```

### 42.3 — Equality of Historical Imprints

For any common event signature vector a,

```math
m_A=b+2a
```

and

```math
m_B=b+2a.
```

Consequently,

```math
m_A=m_B.
```

Under the shared Gaussian covariance model,

```math
H_A\sim H_B.
```

### 42.4 — Bayesian Consequence

If the histories possess equal prior probabilities
and are the only supported candidates, then

```math
p_A(x)=p_B(x)=\frac{1}{2}
```

for every finite observation.

The same equality holds after any number
of conditionally independent repeated observations
under the same measurement model.

### Mathematical Interpretation

The older, stronger event and the younger,
weaker event generate the same exact measurable
attenuation.

The resulting ambiguity cannot be resolved
through greater computational precision alone.

The underlying observational model does not
contain information distinguishing the two
historical parameter configurations.

---

## 43. Structural Identifiability Versus Practical Distinguishability

### Structural Non-Identifiability

Two histories are structurally non-identifiable
relative to one another when their observable
probability laws are exactly identical.

Under the shared Gaussian model,

```math
d_{ab,O}=0.
```

### Practical Weak Distinguishability

Two histories may induce distinct observable
probability distributions while remaining
difficult to distinguish from finite data.

In this case,

```math
d_{ab,O}>0,
```

but the separation may be small relative
to measurement uncertainty.

### Proposition 43.1 — Distinct Gaussian Means Have Overlapping Support

Under the nondegenerate Gaussian model, every
finite observed vector possesses strictly positive
likelihood under every candidate history.

Therefore, distinct Gaussian observation laws
still overlap throughout the observed feature space.

### Consequence

Structural identifiability does not establish
perfect classification from one observation.

The histories may be structurally identifiable
but practically difficult to distinguish.

### Example

Suppose two histories have scalar means

```math
m_a=0,
\qquad
m_b=0.01.
```

Let their shared measurement standard deviation be

```math
\sigma=10.
```

Their Mahalanobis separation is

```math
d_{ab}
=
\frac{|0.01-0|}{10}
=
0.001.
```

The means are distinct.

Therefore, they are structurally distinguishable.

However, the separation is extremely small
relative to the measurement uncertainty.

Their finite-observation classification
performance may be almost indistinguishable
from prior-only decision-making.

The exact quantitative analysis is developed in

[Practical Distinguishability](10-distinguishability.md).

---

## 44. Structural Identifiability and Prior Support

The observational equivalence relation is a
property of the conditional measurement laws.

It does not depend on the historical prior.

### Proposition 44.1 — Prior Independence of Structural Equivalence

Changing the prior while holding the historical
means, covariance and observation mask fixed does
not change the observational equivalence classes.

### Proof

The equivalence condition is

```math
H_a\sim_O H_b
\iff
P_Om_a=P_Om_b.
```

The prior probabilities do not appear in this
condition.

Therefore, changing them does not change
the equivalence relation.

**Q.E.D.**

### Remark 44.1 — Posterior Support Restriction

A prior can assign zero probability to one or
more equivalent histories.

This may leave only one positively supported
member within an equivalence class.

Under that restricted prior, the corresponding
member may become the unique posterior
representative of its class.

However, the underlying measurement laws
remain observationally equivalent.

### Remark 44.2 — Exclusion Is Not Identification

Assigning a competing historical hypothesis
zero prior probability does not establish that
observations have distinguished it from another
history.

It removes the competing hypothesis from the
positive posterior support by model specification.

The statistical distinction remains important
when interpreting historical reconstruction results.

---

## 45. Relationship to the RBIA Implementation

The current RBIA public equivalence diagnostic is

`equivalent_histories(model, observed=None)`.

It identifies groups of supplied candidate
histories with exactly equal represented
expected values across selected features.

### 45.1 — Implemented Equivalence Condition

The mathematical condition is

```math
H_a\sim_O H_b
\iff
m_{a,O}=m_{b,O}.
```

The implementation constructs keys from the
selected coordinates of each stored mean vector.

Candidate labels possessing equal keys are
placed into the same group.

### 45.2 — Complete Observation Default

When no observation mask is supplied, every
feature is selected.

The diagnostic therefore compares complete
historical mean vectors.

### 45.3 — Boolean Observation Mask

The optional observed argument is required
to be an appropriately shaped Boolean mask.

True indicates an available feature.

False indicates an unavailable feature.

The implementation validates mask type
and dimensions.

### 45.4 — Empty Observed-Feature Set

If the mask contains no true values, every
projected historical mean becomes the same
empty tuple.

Consequently, all candidate histories belong
to one equivalence class.

If at least two histories are supplied, the
diagnostic returns that complete group.

If only one history exists, the diagnostic
returns no non-singleton group.

### 45.5 — Zero-Prior Historical Candidates

The diagnostic includes every supplied
candidate history.

It does not exclude histories with zero
prior probability.

This is appropriate because the diagnostic
tests structural likelihood equivalence
rather than posterior support.

### 45.6 — Omission of Singleton Classes

The mathematical quotient space contains
every equivalence class, including classes
with only one member.

The public diagnostic returns only groups
containing at least two equivalent histories.

Therefore, an empty diagnostic result means
that no non-singleton equivalence group was
detected among the selected represented means.

It does not mean the historical quotient
space itself is empty.

### 45.7 — Exact Floating-Point Equality

The diagnostic compares stored floating-point
mean values using exact numerical equality.

It does not apply an approximate equality
tolerance.

Consequently:

- Mathematically distinct means may round to
  identical represented values.
- Mathematically equal means constructed through
  different numerical pathways may acquire
  different represented values.
- Very small represented differences can prevent
  grouping even when the histories are practically
  indistinguishable.

The diagnostic therefore characterises exact
equivalence of the represented Gaussian model.

It is not a certified symbolic test of equality
between arbitrary underlying mathematical
forward configurations.

### 45.8 — Scope of the Diagnostic

The current implementation does not automatically:

- Compute null-space bases.
- Determine matrix rank for identifiability analysis.
- Analyse continuous historical parameter domains.
- Construct Jacobian identifiability diagnostics.
- Compute Fisher information matrices.
- Discover equivalent unlisted historical configurations.
- Estimate identifiable parameter combinations.
- Calculate asymptotic structural accuracy bounds.
- Measure near-equivalence through numerical tolerances.
- Resolve missingness-dependent observational ambiguity.

These mathematical developments are available as
theoretical consequences of the specified model.

They are not additional implemented public functions.

---

## 46. Implementation Verification Examples

The following examples illustrate the intended
behaviour of the public equivalence diagnostic.

### Example 46.1 — Complete Feature Equivalence

```python
from rbia import ImprintModel, equivalent_histories

model = ImprintModel(
    means=[
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 2.0],
        [2.0, 0.0],
    ],
    noise=1.0,
    names=["a", "b", "c", "d"],
)

print(equivalent_histories(model))
```

Expected result:

```python
(("a", "b"),)
```

### Example 46.2 — Partial Feature Availability

```python
print(
    equivalent_histories(
        model,
        observed=[True, False],
    )
)
```

Expected result:

```python
(("a", "b", "c"),)
```

### Example 46.3 — Complete Missingness

```python
print(
    equivalent_histories(
        model,
        observed=[False, False],
    )
)
```

Expected result:

```python
(("a", "b", "c", "d"),)
```

### Example 46.4 — Distinct Historical Means

```python
distinct_model = ImprintModel(
    means=[[0.0], [1.0]],
    noise=1.0,
)

print(equivalent_histories(distinct_model))
```

Expected result:

```python
()
```

These examples correspond to the equivalence
properties tested in the existing diagnostic
test definitions.

### Relevant Source Files

- [Historical equivalence diagnostics](../../src/rbia/diagnostics.py)
- [Historical inference implementation](../../src/rbia/inference.py)
- [Diagnostic verification tests](../../tests/test_diagnostics.py)
- [Public API and numerical constraints](../api.md)
- [Verification report](../verification.md)

---

## 47. Mathematical Boundary Conditions

| Condition | Mathematical consequence |
|---|---|
| Distinct projected historical means | Distinct Gaussian probability laws |
| Identical projected historical means | Exact observational equivalence |
| Equivalent histories with positive priors | Posterior odds equal prior odds |
| Equivalent histories with equal positive priors | Equal posterior probabilities |
| All histories observationally equivalent | Measurement-only posterior equals prior |
| Empty observation mask | All measurement laws equivalent |
| Feature removal | Equivalence classes may merge |
| Additional observed features | Existing equivalence classes may refine |
| Nontrivial linear kernel | Unrestricted attenuation operator is non-injective |
| Full column rank | Unrestricted attenuation vector identifiable |
| Restricted admissible parameter domain | Identifiability depends on admissible differences |
| More events than observed dimensions | Nontrivial unrestricted attenuation kernel |
| Identical attenuation vectors | Identical exponential forward outputs |
| Different strengths and ages with equal attenuation | Exact strength-age confounding |
| Zero event strength | Event age and decay invisible through that contribution |
| Zero decay | Age invisible through the persistent imprint |
| Zero event age | Decay invisible through that contribution |
| Zero observed event signature | Event contribution invisible on selected features |
| Known positive strength and decay | Positive attenuation uniquely determines age |
| Attenuation approaching zero | Age recovery becomes increasingly sensitive |
| Full column Jacobian rank at an interior point | Sufficient condition for local injectivity |
| Rank deficiency at an isolated point | Not sufficient by itself to establish non-identifiability |
| Constant deficient Jacobian rank | Positive-dimensional local solution manifold |
| Singular Fisher information | First-order information degeneracy |
| Repeated independent observations of equivalent histories | Structural ambiguity persists |
| Repeated correctly modelled observations of distinct classes | Posterior concentrates on the true equivalence class |
| Zero-prior competing history | Posterior exclusion, not observational discrimination |

All mathematical statements remain conditional on
their respective assumptions.

---

## 48. Summary of Principal Mathematical Results

### 48.1 — Observational Equivalence

```math
H_a\sim_O H_b
\iff
P_Om_a=P_Om_b.
```

### 48.2 — Equality of Observable Probability Laws

```math
H_a\sim_O H_b
\iff
\mathcal L(X_O\mid H_a)
=
\mathcal L(X_O\mid H_b).
```

### 48.3 — Zero Mahalanobis Separation

```math
H_a\sim_O H_b
\iff
d_{ab,O}=0.
```

### 48.4 — Historical Quotient Space

```math
\mathcal Q_O=\mathcal H/{\sim_O}.
```

### 48.5 — Identifiable Historical Quantity

```math
g=\overline g\circ q_O.
```

### 48.6 — Preservation of Prior Odds

```math
\frac{p_a(x_O)}{p_b(x_O)}
=
\frac{\pi_a}{\pi_b}
```

for positively supported equivalent histories.

### 48.7 — Equivalence-Class Posterior

```math
P_c(x_O)
=
\frac{
\Pi_cL_{C_c}(x_O)
}{
\sum_d\Pi_dL_{C_d}(x_O)
}.
```

### 48.8 — Internal Class Distribution

```math
P(H_h\mid x_O,H\in C_c)
=
\frac{\pi_h}{\Pi_c}.
```

### 48.9 — Structural Classification Accuracy Bound

```math
\mathrm{Acc}^\ast
\leq
\sum_c\max_{h:H_h\in C_c}\pi_h.
```

### 48.10 — Structural Error Lower Bound

```math
R^\ast
\geq
1-
\sum_c\max_{h:H_h\in C_c}\pi_h.
```

### 48.11 — Historical Null-Space Characterisation

```math
H_a\sim_O H_b
\iff
w_a-w_b\in\ker(A_O^\top).
```

### 48.12 — Rank-Nullity Relationship

```math
\dim\ker(A_O^\top)
=
E-\mathrm{rank}(A_O).
```

### 48.13 — Complete Linear Solution Family

```math
w=w_0+v,
\qquad
v\in\ker(A_O^\top).
```

### 48.14 — Constrained Injectivity

```math
\ker(B_O)\cap(\mathcal W-\mathcal W)
\subseteq\{0\}.
```

### 48.15 — Strength-Age Confounding

```math
se^{-\lambda t}
=
se^{\lambda\delta}e^{-\lambda(t+\delta)}.
```

### 48.16 — General Positive-Attenuation Equality

```math
\log s-\lambda t
=
\log s'-\lambda't'.
```

### 48.17 — Conditional Age Recovery

```math
t=\frac{1}{\lambda}\log\frac{s}{w}.
```

### 48.18 — Age Sensitivity

```math
\frac{dt}{dw}
=
-\frac{1}{\lambda w}.
```

### 48.19 — Fisher Information

```math
\mathcal I_O(\theta)
=
J_O^\top\Sigma_O^{-1}J_O.
```

### 48.20 — Information Null Space

```math
\ker(\mathcal I_O)=\ker(J_O).
```

### 48.21 — Combined Measurement Null Space

```math
\ker(\mathcal B)
=
\bigcap_{k=1}^{L}\ker(B_k).
```

### 48.22 — Asymptotic Equivalence-Class Recovery

```math
P(C^\ast\mid X_O^{(1)},\ldots,X_O^{(n)})
\longrightarrow1
```

almost surely under the stated repeated-observation
consistency assumptions.

### 48.23 — Limiting Individual Historical Posterior

```math
p_h^{(n)}
\longrightarrow
\begin{cases}
\dfrac{\pi_h}{\Pi_{C^\ast}},
& H_h\in C^\ast,\\
0,
& H_h\notin C^\ast.
\end{cases}
```

These equations establish both the recoverable
and irreducibly ambiguous components of the
specified historical inverse problem.

---

## 49. Mathematical and Scientific Limitations

The identifiability analysis does not independently
establish:

- That the true historical hypothesis belongs
  to the supplied candidate space.
- That the forward operator accurately represents
  the underlying physical process.
- That historical event signatures are known correctly.
- That exponential attenuation is empirically valid.
- That the specified event decomposition is unique.
- That full-rank attenuation recovery implies
  separate strength and age recovery.
- That finite observations identify every
  structurally distinguishable history.
- That small measurement errors produce small
  historical parameter errors.
- That local injectivity implies global injectivity.
- That rank deficiency at one point always
  establishes exact parameter ambiguity.
- That prior exclusion constitutes observational
  evidence.
- That represented floating-point equality
  establishes exact symbolic equality.
- That observations establish historical causation.
- That RBIA resolves unknown-history discovery.
- That increasing computational precision removes
  structural observational equivalence.

The implemented equivalence diagnostic is exact
with respect to the stored numerical mean vectors.

The theoretical identifiability analysis concerns
the explicitly specified mathematical forward model.

Neither establishes the empirical validity
of the model itself.

---

## 50. Conclusion

Reverse Bayesian Imprinting Analysis represents
historical reconstruction as an inverse problem
defined through observable statistical imprints.

The observed historical forward operator is

```math
\mathcal F_O(H_h)=P_Om_h.
```

Under shared Gaussian measurement covariance,
historical observational equivalence satisfies

```math
H_a\sim_O H_b
\iff
\mathcal F_O(H_a)=\mathcal F_O(H_b).
```

This relation partitions the supplied historical
space into observable equivalence classes.

Within each positive-prior equivalence class,
the internal historical probability distribution
remains determined by its relative priors:

```math
P(H_h\mid x_O,H\in C)
=
\frac{\pi_h}{\sum_{g:H_g\in C}\pi_g}.
```

For the exponential forward model,

```math
m_{h,O}=b_O+A_O^\top w_h.
```

Consequently, linear historical ambiguity is
characterised by

```math
w_a-w_b\in\ker(A_O^\top).
```

Additional nonlinear ambiguity arises because
historical strengths, ages and decay parameters
may generate identical attenuation values:

```math
w_e=s_ee^{-\lambda_et_e}.
```

These relationships establish two fundamental
sources of structural historical non-identifiability:

1. Different historical parameters generating the
   same attenuation vector.

2. Different attenuation vectors generating the
   same observable feature vector.

The mathematical development has established:

- Necessary and sufficient Gaussian equivalence
  conditions.
- The historical equivalence relation and its
  quotient space.
- Identifiable historical quantities.
- Exact preservation of internal class prior odds.
- Structural limits on classification accuracy.
- Null-space and rank characterisations.
- Complete linear inverse solution families.
- Constrained-domain identifiability.
- Strength-age-decay confounding.
- Conditional age recovery and sensitivity.
- Jacobian and Fisher information relationships.
- Identifiability refinement through complementary
  observations.
- Asymptotic recovery of observable equivalence classes.
- Irreducible individual-history ambiguity.

A mathematically correct Bayesian inverse
cannot recover historical distinctions that
are absent from the specified observation laws.

The posterior may represent uncertainty over
those distinctions, but the observations
cannot independently resolve them.

This is not a failure of Bayesian probability
or numerical optimisation.

It is a fundamental limitation of inverse
problems with non-injective observational models.

Established mathematical results are applied
to the RBIA framework without claiming independent
novelty for those results.

---

## Mathematical References

The mathematical subjects underlying this
document include:

- Equivalence relations and quotient spaces.
- Injective mappings.
- Finite probability distributions.
- Structural and practical identifiability.
- Linear inverse problems.
- Matrix rank and null spaces.
- The rank-nullity theorem.
- Constrained linear systems.
- Multivariate Gaussian probability laws.
- Bayesian posterior consistency.
- Statistical decision theory.
- Differential calculus.
- The inverse function theorem.
- The constant rank theorem.
- Fisher information.
- The strong law of large numbers.
- Product probability measures.
- Numerical conditioning.

Suggested mathematical references:

- Albert Tarantola,
  Inverse Problem Theory and Methods for Model Parameter Estimation.

- Jari Kaipio and Erkki Somersalo,
  Statistical and Computational Inverse Problems.

- Heinz W. Engl, Martin Hanke and Andreas Neubauer,
  Regularization of Inverse Problems.

- Gilbert Strang,
  Linear Algebra and Its Applications.

- Roger A. Horn and Charles R. Johnson,
  Matrix Analysis.

- John M. Lee,
  Introduction to Smooth Manifolds.

- A. W. van der Vaart,
  Asymptotic Statistics.

- George Casella and Roger L. Berger,
  Statistical Inference.

- Thomas J. Rothenberg,
  Identification in Parametric Models,
  Econometrica, 1971.

- James O. Berger,
  Statistical Decision Theory and Bayesian Analysis.

These established mathematical principles provide
the theoretical foundations for analysing
identifiability within the specified RBIA model.

---

## Navigation

- [Return to Mathematical Foundations — Section 9](../theory.md#9-observational-equivalence-and-structural-identifiability)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 08 — Missing-Data Marginalisation](08-missing-data.md)
- [Next: 10 — Practical Distinguishability](10-distinguishability.md)
