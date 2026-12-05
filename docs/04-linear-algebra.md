
# 04 — Matrix Factorisation, Linear Algebra and Differential Sensitivity

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 4](../theory.md#4-matrix-factorisation-and-differential-sensitivity)
- [Mathematical proof index](README.md)
- [Previous: Multi-event forward operator](03-forward-operator.md)
- [Next: Gaussian observation model](05-gaussian-likelihood.md)

---

## 1. Purpose and Mathematical Scope

This document establishes the linear-algebraic and differential
structure of the exponential historical forward operator
underlying Reverse Bayesian Imprinting Analysis.

The preceding mathematical documents established the individual
exponential imprint law and its additive extension to multiple
historical events.

The present document develops the matrix representation of
that construction and establishes its mathematical consequences.

The principal subjects are:

- Matrix factorisation of the historical forward operator.
- Hadamard products and elementwise exponential transformations.
- Rank inequalities.
- Affine historical subspaces.
- Rank-nullity relationships.
- Kernel-based observational equivalence.
- Injectivity of attenuated-strength mappings.
- Gram matrices and positive semidefiniteness.
- Singular value decomposition.
- Pseudoinverse representations.
- Mathematical conditioning.
- First-order partial derivatives.
- Complete Jacobian construction.
- Matrix differential calculus.
- Second-order and mixed partial derivatives.
- Local sensitivity and perturbation bounds.
- Structural parameter non-identifiability.
- Missing-feature projections.
- Noise-weighted historical geometry.

All mathematical results are formulated in exact real arithmetic.

The analytical derivatives, singular value decompositions,
pseudoinverse constructions and sensitivity bounds developed
here are derived mathematical properties.

They are not additional public computational functions
implemented in RBIA v0.1.3.

No claim is made that established linear-algebraic identities
or differential-calculus results are novel mathematical
theorems of RBIA.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Number of candidate historical hypotheses |
| E | Number of historical events |
| D | Number of observable features |
| h | Historical hypothesis index |
| e | Historical event index |
| j | Observable feature index |
| b | Baseline column vector |
| A | Signed event signature matrix |
| S | Candidate event-strength matrix |
| T | Candidate event-age matrix |
| λ | Event decay-rate vector |
| Λ | Diagonal decay-rate matrix |
| G | Exponential attenuation matrix |
| W | Attenuated-strength matrix |
| M | Historical mean matrix |
| V | Baseline-subtracted historical mean matrix |
| wₕ | Attenuated-strength column vector of history h |
| mₕ | Expected observation column vector of history h |
| J | Jacobian matrix |
| Pₒ | Observed-coordinate projection |
| Σ | Gaussian observation covariance matrix |
| ⊙ | Hadamard product |
| ⊗ | Kronecker product |
| ker | Kernel or null space |
| rank | Matrix rank |

All vectors are treated as column vectors unless explicitly
stated otherwise.

Matrix exponentiation is not used in the forward factorisation.

Every exponential applied to a rectangular matrix is defined
elementwise.

---

## 3. Fundamental Matrix Construction

Let the parameter dimensions satisfy

```math
K,E,D\in\mathbb N,\qquad K,E,D\geq1.
```

The baseline feature vector is

```math
b\in\mathbb R^D.
```

The signed event signature matrix is

```math
A=(a_{ej})\in\mathbb R^{E\times D}.
```

The candidate event-strength matrix is

```math
S=(s_{he})\in\mathbb R_{\geq0}^{K\times E}.
```

The candidate event-age matrix is

```math
T=(t_{he})\in\mathbb R_{\geq0}^{K\times E}.
```

The decay-rate vector is

```math
\lambda=(\lambda_1,\ldots,\lambda_E)^\top\in\mathbb R_{\geq0}^{E}.
```

The complete historical mean matrix is

```math
M=(m_{hj})\in\mathbb R^{K\times D}.
```

Its coordinate-level definition is

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

**Equation (1).**

The objective is to transform Equation (1) into a compact
matrix representation and investigate the resulting
mathematical structure.

---

## 4. Diagonal Representation of Event Decay

### Definition 4.1 — Diagonal Decay Matrix

Define

```math
\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_E).
```

Consequently,

```math
\Lambda\in\mathbb R^{E\times E}.
```

Its entries satisfy

```math
\Lambda_{ef}=\lambda_e\delta_{ef},
```

where the Kronecker delta equals one when its indices agree
and zero otherwise.

### Proposition 4.1 — Decay-Age Matrix Product

The matrix product of the candidate age matrix and the
diagonal decay matrix satisfies

```math
(T\Lambda)_{he}=t_{he}\lambda_e.
```

### Proof

By the definition of matrix multiplication,

```math
(T\Lambda)_{he}=\sum_{f=1}^{E}t_{hf}\Lambda_{fe}.
```

Because the decay matrix is diagonal,

```math
\Lambda_{fe}=\lambda_e\delta_{fe}.
```

Substituting,

```math
(T\Lambda)_{he}=\sum_{f=1}^{E}t_{hf}\lambda_e\delta_{fe}.
```

Every term with f different from e vanishes.

The remaining term is

```math
(T\Lambda)_{he}=t_{he}\lambda_e.
```

Therefore,

```math
(T\Lambda)_{he}=\lambda_e t_{he}.
```

**Q.E.D.**

### Corollary 4.1 — Dimensional Compatibility

The product satisfies

```math
T\Lambda\in\mathbb R^{K\times E}.
```

Each coordinate contains the decay-age product associated
with one event under one historical hypothesis.

When the age and decay parameters use compatible physical
units, every coordinate of this product is dimensionless.

---

## 5. Elementwise Exponential Attenuation

### Definition 5.1 — Elementwise Exponential

For a real matrix C, define its elementwise exponential
by

```math
[\exp(C)]_{he}=\exp(C_{he}).
```

This definition must not be confused with the matrix
exponential defined through matrix powers.

The matrix in this construction need not be square.

### Definition 5.2 — Exponential Attenuation Matrix

Define

```math
G=\exp(-T\Lambda).
```

By Proposition 4.1,

```math
g_{he}=e^{-\lambda_e t_{he}}.
```

Consequently,

```math
G\in\mathbb R^{K\times E}.
```

### Proposition 5.1 — Attenuation Bounds

Every entry of the attenuation matrix satisfies

```math
0<g_{he}\leq1.
```

### Proof

The age and decay parameters are nonnegative.

Therefore,

```math
\lambda_e t_{he}\geq0.
```

Hence,

```math
-\lambda_e t_{he}\leq0.
```

The exponential function is strictly positive and increasing.

Consequently,

```math
0<e^{-\lambda_e t_{he}}\leq e^0=1.
```

Using the definition of the attenuation matrix gives

```math
0<g_{he}\leq1.
```

**Q.E.D.**

These inequalities hold for finite mathematical parameters.

Computed attenuation values may become zero through numerical
underflow or deliberate truncation in the implementation.

---

## 6. Hadamard Factorisation of Attenuated Strengths

### Definition 6.1 — Hadamard Product

For two matrices U and V of identical dimensions,
their Hadamard product is defined coordinatewise by

```math
(U\odot V)_{he}=u_{he}v_{he}.
```

The Hadamard product does not involve summation over
intermediate matrix indices.

### Definition 6.2 — Attenuated-Strength Matrix

Define

```math
W=S\odot G.
```

Substituting the attenuation matrix,

```math
W=S\odot\exp(-T\Lambda).
```

**Equation (2).**

### Theorem 6.1 — Coordinate Representation

Every entry of W satisfies

```math
w_{he}=s_{he}e^{-\lambda_e t_{he}}.
```

### Proof

By the Hadamard product definition,

```math
w_{he}=s_{he}g_{he}.
```

Using the attenuation representation,

```math
g_{he}=e^{-\lambda_e t_{he}},
```

we obtain

```math
w_{he}=s_{he}e^{-\lambda_e t_{he}}.
```

**Q.E.D.**

### Corollary 6.1 — Nonnegative Attenuated Strengths

Since every event strength is nonnegative and every
mathematical attenuation factor is positive,

```math
W\in\mathbb R_{\geq0}^{K\times E}.
```

More precisely, the entrywise inequalities are

```math
0\leq w_{he}\leq s_{he}.
```

For finite mathematical parameters,

```math
w_{he}=0\iff s_{he}=0.
```

Thus the exact attenuation transformation preserves the
zero pattern of the strength matrix.

---

## 7. Complete Matrix Factorisation of the Forward Operator

### Definition 7.1 — Replicated Baseline Matrix

Let

```math
\mathbf 1_K=(1,\ldots,1)^\top\in\mathbb R^K.
```

Define the replicated baseline matrix by

```math
B=\mathbf 1_K b^\top.
```

Its dimensions are

```math
B\in\mathbb R^{K\times D}.
```

Every row of B equals the transpose of the baseline vector.

Hence,

```math
B_{hj}=b_j.
```

### Theorem 7.1 — Fundamental Matrix Factorisation

The complete historical mean matrix satisfies

```math
M=\mathbf 1_K b^\top+WA.
```

Substituting Equation (2),

```math
M=\mathbf 1_K b^\top+[S\odot\exp(-T\Lambda)]A.
```

**Equation (3).**

### Proof

The coordinate-level forward equation is

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

By Theorem 6.1,

```math
s_{he}e^{-\lambda_e t_{he}}=w_{he}.
```

Substituting,

```math
m_{hj}=b_j+\sum_{e=1}^{E}w_{he}a_{ej}.
```

By the definition of matrix multiplication,

```math
(WA)_{hj}=\sum_{e=1}^{E}w_{he}a_{ej}.
```

Furthermore,

```math
(\mathbf 1_K b^\top)_{hj}=b_j.
```

Consequently,

```math
m_{hj}=(\mathbf 1_K b^\top)_{hj}+(WA)_{hj}.
```

The equality holds for every historical index and every
observable feature index.

Therefore, the matrices are equal:

```math
M=\mathbf 1_K b^\top+WA.
```

Finally, substitute

```math
W=S\odot\exp(-T\Lambda)
```

to obtain

```math
M=\mathbf 1_K b^\top+[S\odot\exp(-T\Lambda)]A.
```

**Q.E.D.**

### Corollary 7.1 — Matrix Dimension Verification

The factor dimensions are

```math
(K\times E)(E\times D)=K\times D.
```

Therefore,

```math
WA\in\mathbb R^{K\times D}.
```

The replicated baseline matrix has the same dimensions.

Consequently, their matrix addition is well-defined.

### Remark 7.1 — Mathematical Representation Versus Implementation

Equation (3) is an exact algebraic representation of the
RBIA exponential forward model.

The implementation does not necessarily evaluate this
expression using ordinary binary64 matrix multiplication.

RBIA uses adaptive Decimal arithmetic to mitigate
intermediate overflow and severe cancellation.

Algebraically equivalent computational evaluation orders
need not produce identical floating-point results.

---

## 8. Baseline-Subtracted Historical Mean Matrix

### Definition 8.1 — Historical Displacement Matrix

Define

```math
V=M-\mathbf 1_K b^\top.
```

By Theorem 7.1,

```math
V=WA.
```

**Equation (4).**

The h-th row of V is the transpose of the historical
displacement vector:

```math
v_h=m_h-b.
```

Consequently,

```math
V_{h,:}=v_h^\top.
```

This factorisation separates two mathematical components:

- W specifies the remaining event strengths for each history.
- A specifies the directions of event effects in feature space.

The matrix V contains only the modelled historical
displacements from the baseline.

---

## 9. Rank of the Historical Forward Operator

### Definition 9.1 — Matrix Rank

The rank of a real matrix is the dimension of its image
as a linear transformation.

Equivalently, it is the dimension of its column space
or its row space.

### Lemma 9.1 — Rank Inequality for Matrix Products

For compatible real matrices U and V,

```math
\mathrm{rank}(UV)\leq\min\{\mathrm{rank}(U),\mathrm{rank}(V)\}.
```

### Proof

The image of the composite transformation satisfies

```math
\mathrm{im}(UV)=U(\mathrm{im}(V)).
```

Every vector in the image of UV belongs to the image of U.

Therefore,

```math
\mathrm{im}(UV)\subseteq\mathrm{im}(U).
```

Taking dimensions,

```math
\mathrm{rank}(UV)\leq\mathrm{rank}(U).
```

Furthermore, applying a linear transformation to a vector
space cannot increase its dimension.

Consequently,

```math
\dim U(\mathrm{im}(V))\leq\dim\mathrm{im}(V).
```

Hence,

```math
\mathrm{rank}(UV)\leq\mathrm{rank}(V).
```

Combining the two inequalities gives

```math
\mathrm{rank}(UV)\leq\min\{\mathrm{rank}(U),\mathrm{rank}(V)\}.
```

**Q.E.D.**

### Theorem 9.1 — Fundamental Historical Rank Bound

The baseline-subtracted historical mean matrix satisfies

```math
\mathrm{rank}(M-\mathbf 1_K b^\top)\leq\min(K,E,D).
```

**Equation (5).**

### Proof

By Equation (4),

```math
M-\mathbf 1_K b^\top=WA.
```

Applying Lemma 9.1,

```math
\mathrm{rank}(WA)\leq\min\{\mathrm{rank}(W),\mathrm{rank}(A)\}.
```

The attenuated-strength matrix has dimensions

```math
W\in\mathbb R^{K\times E}.
```

Therefore,

```math
\mathrm{rank}(W)\leq\min(K,E).
```

The signature matrix has dimensions

```math
A\in\mathbb R^{E\times D}.
```

Consequently,

```math
\mathrm{rank}(A)\leq\min(E,D).
```

Combining these bounds,

```math
\mathrm{rank}(WA)\leq\min(K,E,D).
```

Substituting the baseline-subtracted mean matrix proves

```math
\mathrm{rank}(M-\mathbf 1_K b^\top)\leq\min(K,E,D).
```

**Q.E.D.**

### Corollary 9.1 — Rank Bound on the Complete Mean Matrix

The complete mean matrix satisfies

```math
\mathrm{rank}(M)\leq\min(K,D,1+\mathrm{rank}(WA)).
```

### Proof

For any two matrices of identical dimensions,

```math
\mathrm{rank}(C+D)\leq\mathrm{rank}(C)+\mathrm{rank}(D).
```

This follows because the image of their sum is contained
in the sum of their images.

Apply this inequality to

```math
M=\mathbf 1_K b^\top+WA.
```

The baseline matrix is an outer product and has rank
at most one.

Therefore,

```math
\mathrm{rank}(M)\leq1+\mathrm{rank}(WA).
```

Since M has K rows and D columns,

```math
\mathrm{rank}(M)\leq\min(K,D).
```

Combining the inequalities gives the result.

**Q.E.D.**

### Remark 9.1 — Interpretation of the Rank Bound

The rank bound restricts the number of independent
linear directions represented by the historical mean
displacements.

It does not restrict the number of distinct discrete
historical hypotheses to the rank of the matrix.

For example, arbitrarily many distinct mean vectors may
lie on a single affine line.

Low rank does not, by itself, establish observational
equivalence between any particular pair of histories.

---

## 10. Affine Historical Geometry

### Definition 10.1 — Event Signature Subspace

Let

```math
a_e=A_{e,:}^\top\in\mathbb R^D.
```

Define the event signature subspace by

```math
\mathcal S=\mathrm{span}\{a_1,\ldots,a_E\}.
```

Since the signature vectors are the columns of the
transposed signature matrix,

```math
\mathcal S=\mathrm{im}(A^\top).
```

Its dimension is

```math
\dim\mathcal S=\mathrm{rank}(A).
```

### Theorem 10.1 — Affine Subspace Containment

Every historical mean belongs to the affine space

```math
b+\mathcal S.
```

### Proof

For history h,

```math
m_h=b+\sum_{e=1}^{E}w_{he}a_e.
```

The displacement from the baseline is

```math
m_h-b=\sum_{e=1}^{E}w_{he}a_e.
```

The right-hand side is a linear combination of the
signature vectors.

Therefore,

```math
m_h-b\in\mathcal S.
```

Adding the baseline yields

```math
m_h\in b+\mathcal S.
```

**Q.E.D.**

### Corollary 10.1 — Pairwise Historical Differences

For any two historical hypotheses,

```math
m_a-m_b\in\mathcal S.
```

### Proof

Both baseline-subtracted vectors belong to the signature
subspace.

A linear subspace is closed under subtraction.

Therefore,

```math
(m_a-b)-(m_b-b)\in\mathcal S.
```

Cancelling the common baseline gives the result.

**Q.E.D.**

### Corollary 10.2 — Orthogonal Feature Directions

Let

```math
u\in\mathcal S^\perp.
```

Then, for every candidate history,

```math
u^\top m_h=u^\top b.
```

### Proof

Since

```math
m_h-b\in\mathcal S,
```

orthogonality implies

```math
u^\top(m_h-b)=0.
```

Rearranging,

```math
u^\top m_h=u^\top b.
```

**Q.E.D.**

Thus directions orthogonal to the signature subspace have
identical projected expected values across all histories.

This statement concerns mean geometry.

The statistically appropriate discriminatory directions
under Gaussian noise require the noise-weighted geometry
developed later in this document.

---

## 11. Centred Historical Mean Geometry

The baseline-subtracted matrix and the mean-centred matrix
are mathematically different constructions.

### Definition 11.1 — Unweighted Historical Centroid

Define the arithmetic centroid of the candidate means by

```math
\bar m=\frac{1}{K}\sum_{h=1}^{K}m_h.
```

This centroid is not necessarily the prior-weighted
population mean.

Define the centring matrix

```math
C_K=I_K-\frac{1}{K}\mathbf 1_K\mathbf 1_K^\top.
```

### Proposition 11.1 — Centring Matrix Properties

The centring matrix satisfies

```math
C_K^\top=C_K,
```

```math
C_K^2=C_K,
```

and

```math
C_K\mathbf 1_K=0.
```

### Proof

Symmetry follows directly from the definition because
both constituent matrices are symmetric.

For idempotence, define

```math
P=\frac{1}{K}\mathbf 1_K\mathbf 1_K^\top.
```

Then

```math
P^2=\frac{1}{K^2}\mathbf 1_K(\mathbf 1_K^\top\mathbf 1_K)\mathbf 1_K^\top.
```

Since

```math
\mathbf 1_K^\top\mathbf 1_K=K,
```

we obtain

```math
P^2=P.
```

Therefore,

```math
C_K^2=(I_K-P)^2=I_K-2P+P^2=I_K-P=C_K.
```

Finally,

```math
C_K\mathbf 1_K=\mathbf 1_K-\frac{1}{K}\mathbf 1_K K=0.
```

**Q.E.D.**

### Theorem 11.1 — Centred Historical Rank Bound

The mean-centred historical matrix satisfies

```math
C_KM=C_KWA.
```

Furthermore,

```math
\mathrm{rank}(C_KM)\leq\min(K-1,E,D).
```

### Proof

Starting from the forward factorisation,

```math
M=\mathbf 1_K b^\top+WA.
```

Premultiply by the centring matrix:

```math
C_KM=C_K\mathbf 1_K b^\top+C_KWA.
```

By Proposition 11.1,

```math
C_K\mathbf 1_K=0.
```

Consequently,

```math
C_KM=C_KWA.
```

The centring matrix is the orthogonal projection onto the
subspace orthogonal to the all-ones vector.

That subspace has dimension K minus one.

Therefore,

```math
\mathrm{rank}(C_K)=K-1.
```

Repeated application of the matrix product rank inequality
gives

```math
\mathrm{rank}(C_KWA)\leq\min\{\mathrm{rank}(C_K),\mathrm{rank}(W),\mathrm{rank}(A)\}.
```

Using the individual rank bounds establishes

```math
\mathrm{rank}(C_KM)\leq\min(K-1,E,D).
```

**Q.E.D.**

### Mathematical Interpretation

The affine dimension of the finite set of candidate
historical means equals the rank of its centred matrix.

Therefore, the affine dimension cannot exceed

```math
\min(K-1,E,D).
```

This is a stronger geometric statement than simply counting
the number of candidate historical hypotheses.

For a single candidate history, the centred matrix is zero
and its affine dimension is zero.

---

## 12. Kernel and Null-Space Characterisation

### Definition 12.1 — Attenuated-Strength Column Vector

For candidate history h, define

```math
w_h=W_{h,:}^\top\in\mathbb R_{\geq0}^{E}.
```

Here w denotes an attenuated event-strength vector, not
the scalar prior weight used in Bayesian normalisation.

The forward equation becomes

```math
m_h=b+A^\top w_h.
```

**Equation (6).**

### Definition 12.2 — Signature Kernel

Define the kernel of the transposed signature matrix by

```math
\ker(A^\top)=\{v\in\mathbb R^E:A^\top v=0\}.
```

The kernel contains all event-coordinate directions that
produce zero change in the observable mean vector.

### Theorem 12.1 — Exact Mean Equivalence

Two historical hypotheses possess identical expected
observations if and only if the difference between their
attenuated-strength vectors belongs to the signature kernel:

```math
m_a=m_b\iff w_a-w_b\in\ker(A^\top).
```

**Equation (7).**

### Proof

By Equation (6),

```math
m_a=b+A^\top w_a
```

and

```math
m_b=b+A^\top w_b.
```

Subtracting,

```math
m_a-m_b=A^\top w_a-A^\top w_b.
```

By linearity,

```math
m_a-m_b=A^\top(w_a-w_b).
```

Therefore,

```math
m_a=m_b\iff A^\top(w_a-w_b)=0.
```

By the definition of the kernel,

```math
A^\top(w_a-w_b)=0\iff w_a-w_b\in\ker(A^\top).
```

Combining the two equivalences establishes

```math
m_a=m_b\iff w_a-w_b\in\ker(A^\top).
```

**Q.E.D.**

### Corollary 12.1 — Identical Attenuated Strengths

If

```math
w_a=w_b,
```

then

```math
m_a=m_b.
```

### Proof

The difference between the attenuated-strength vectors
is zero.

Every linear transformation maps zero to zero.

Thus,

```math
A^\top(w_a-w_b)=A^\top0=0.
```

Theorem 12.1 gives the result.

**Q.E.D.**

### Corollary 12.2 — Kernel Perturbation Invariance

Let

```math
v\in\ker(A^\top).
```

Suppose the perturbed strength vector remains admissible:

```math
w_h+v\in\mathbb R_{\geq0}^{E}.
```

Then

```math
b+A^\top(w_h+v)=m_h.
```

### Proof

Expanding the transformed mean gives

```math
b+A^\top(w_h+v)=b+A^\top w_h+A^\top v.
```

Since v belongs to the kernel,

```math
A^\top v=0.
```

Therefore,

```math
b+A^\top(w_h+v)=b+A^\top w_h=m_h.
```

**Q.E.D.**

This result establishes the exact invariance of the forward
mean under admissible kernel perturbations.

It does not establish that every such perturbed vector
is present in the finite candidate-history space.

---

## 13. Rank-Nullity and Invisible Historical Directions

### Theorem 13.1 — Rank-Nullity Identity

For the signature transformation

```math
A^\top:\mathbb R^E\longrightarrow\mathbb R^D,
```

the following identity holds:

```math
\dim\ker(A^\top)+\mathrm{rank}(A)=E.
```

**Equation (8).**

### Proof

Let the kernel dimension be r.

Choose a basis of the kernel:

```math
v_1,\ldots,v_r.
```

Extend this basis to a basis of the complete event-coordinate
space:

```math
v_1,\ldots,v_r,v_{r+1},\ldots,v_E.
```

Because the first r basis vectors belong to the kernel,

```math
A^\top v_i=0,\qquad i=1,\ldots,r.
```

The remaining images

```math
A^\top v_{r+1},\ldots,A^\top v_E
```

span the image of the signature transformation.

To establish their linear independence, suppose

```math
\sum_{i=r+1}^{E}c_iA^\top v_i=0.
```

By linearity,

```math
A^\top\left(\sum_{i=r+1}^{E}c_iv_i\right)=0.
```

Thus,

```math
\sum_{i=r+1}^{E}c_iv_i\in\ker(A^\top).
```

The kernel is spanned by the first r basis vectors.

Therefore, there exist coefficients d such that

```math
\sum_{i=r+1}^{E}c_iv_i=\sum_{i=1}^{r}d_iv_i.
```

Because all E basis vectors are linearly independent,
every coefficient in the resulting linear dependence
must vanish.

In particular,

```math
c_i=0,\qquad i=r+1,\ldots,E.
```

The remaining E minus r image vectors are therefore
linearly independent and span the image.

Consequently,

```math
\mathrm{rank}(A^\top)=E-r.
```

Matrix rank is invariant under transposition:

```math
\mathrm{rank}(A^\top)=\mathrm{rank}(A).
```

Hence,

```math
\dim\ker(A^\top)+\mathrm{rank}(A)=E.
```

**Q.E.D.**

### Corollary 13.1 — Excess Event Dimensions

If

```math
E>D,
```

then

```math
\dim\ker(A^\top)\geq E-D>0.
```

### Proof

Since A has D columns,

```math
\mathrm{rank}(A)\leq D.
```

By the rank-nullity identity,

```math
\dim\ker(A^\top)=E-\mathrm{rank}(A).
```

Therefore,

```math
\dim\ker(A^\top)\geq E-D.
```

If E exceeds D, this lower bound is strictly positive.

**Q.E.D.**

### Mathematical Interpretation

When the number of event coordinates exceeds the number
of measured features, the unrestricted linear
attenuated-strength transformation must contain
unobservable directions.

However, a nontrivial kernel does not necessarily imply
that a particular finite collection of supplied histories
contains duplicate expected means.

Discrete restrictions may exclude all relevant ambiguous
parameter configurations.

---

## 14. Injectivity of the Attenuated-Strength Mapping

### Theorem 14.1 — Full Row Rank and Injectivity

The transformation

```math
w\longmapsto b+A^\top w
```

is injective on the complete real event-coordinate space
if and only if

```math
\mathrm{rank}(A)=E.
```

### Proof

First suppose

```math
\mathrm{rank}(A)=E.
```

By rank-nullity,

```math
\dim\ker(A^\top)=E-E=0.
```

Consequently,

```math
\ker(A^\top)=\{0\}.
```

Suppose two strength vectors generate the same mean:

```math
b+A^\top w_1=b+A^\top w_2.
```

Subtracting,

```math
A^\top(w_1-w_2)=0.
```

Therefore,

```math
w_1-w_2\in\ker(A^\top).
```

Since the kernel contains only zero,

```math
w_1-w_2=0.
```

Hence,

```math
w_1=w_2.
```

The transformation is injective.

Conversely, suppose

```math
\mathrm{rank}(A)<E.
```

By rank-nullity, there exists a nonzero vector v such that

```math
A^\top v=0.
```

Choose any real strength vector w.

The two distinct vectors w and w plus v satisfy

```math
b+A^\top(w+v)=b+A^\top w.
```

Therefore, the transformation is not injective.

Both directions of the equivalence have been established.

**Q.E.D.**

### Corollary 14.1 — Necessary Feature Dimension

Full injectivity of the unrestricted attenuated-strength
mapping requires

```math
E\leq D.
```

This condition is necessary but not sufficient.

The signature vectors must additionally be linearly
independent.

### Theorem 14.2 — Injectivity on the Nonnegative Orthant

The transformation

```math
w\longmapsto b+A^\top w
```

is injective on the complete nonnegative orthant if and
only if A has full row rank.

### Proof

Full row rank implies injectivity on the complete real
space by Theorem 14.1.

It therefore implies injectivity on every subset, including
the nonnegative orthant.

Conversely, suppose the rank is less than E.

There exists a nonzero kernel vector v.

Decompose v into its coordinatewise positive and negative
parts:

```math
v=v^+-v^-,
```

where

```math
v_e^+=\max(v_e,0)
```

and

```math
v_e^-=\max(-v_e,0).
```

Both vectors are nonnegative:

```math
v^+,v^-\in\mathbb R_{\geq0}^{E}.
```

Since v is nonzero,

```math
v^+\neq v^-.
```

Moreover,

```math
A^\top(v^+-v^-)=A^\top v=0.
```

Consequently,

```math
A^\top v^+=A^\top v^-.
```

Adding the common baseline,

```math
b+A^\top v^+=b+A^\top v^-.
```

Thus two distinct nonnegative strength vectors produce
the same expected observation.

The transformation is not injective on the complete
nonnegative orthant.

**Q.E.D.**

### Remark 14.1 — Restricted Candidate Histories

Theorem 14.2 concerns the entire nonnegative orthant.

For a restricted finite candidate set, the weaker condition
for injectivity is

```math
A^\top(w_a-w_b)\neq0
```

for every pair of distinct candidate strength vectors.

Consequently, full row rank is sufficient but not
necessary for distinct means on a particular finite grid.

### Remark 14.2 — Strength-Age Confounding Remains

Even when the signature matrix has full row rank,
the recovered attenuated-strength vector does not generally
determine the original strengths and ages separately.

The mapping

```math
(s,t)\longmapsto se^{-\lambda t}
```

may itself be non-injective.

Linear identifiability of the remaining strengths must
therefore be distinguished from identifiability of the
original historical parameters.

---

## 15. Gram Matrices and Positive Semidefiniteness

### Definition 15.1 — Event Signature Gram Matrix

Define

```math
G_A=AA^\top\in\mathbb R^{E\times E}.
```

Its entries are

```math
(G_A)_{ef}=a_e^\top a_f.
```

Thus the Gram matrix records pairwise inner products
between event signature vectors.

### Theorem 15.1 — Positive Semidefiniteness

The event signature Gram matrix is symmetric and positive
semidefinite.

```math
G_A\succeq0.
```

### Proof

First,

```math
G_A^\top=(AA^\top)^\top=AA^\top=G_A.
```

Hence the matrix is symmetric.

Let v be any vector in the event-coordinate space.

Then

```math
v^\top G_Av=v^\top AA^\top v.
```

Rearranging,

```math
v^\top G_Av=(A^\top v)^\top(A^\top v).
```

The right-hand side is a squared Euclidean norm:

```math
v^\top G_Av=\|A^\top v\|_2^2.
```

A squared norm is nonnegative.

Therefore,

```math
v^\top G_Av\geq0.
```

This holds for every v.

Consequently,

```math
G_A\succeq0.
```

**Q.E.D.**

### Corollary 15.1 — Gram Matrix Kernel

The Gram matrix and the transposed signature matrix
have identical kernels:

```math
\ker(AA^\top)=\ker(A^\top).
```

### Proof

If

```math
A^\top v=0,
```

then

```math
AA^\top v=A0=0.
```

Thus,

```math
\ker(A^\top)\subseteq\ker(AA^\top).
```

Conversely, suppose

```math
AA^\top v=0.
```

Multiplying from the left by the transpose of v,

```math
v^\top AA^\top v=0.
```

By Theorem 15.1,

```math
\|A^\top v\|_2^2=0.
```

A Euclidean norm vanishes only for the zero vector.

Therefore,

```math
A^\top v=0.
```

Both kernel inclusions hold, proving equality.

**Q.E.D.**

### Corollary 15.2 — Gram Matrix Rank

By rank-nullity and equality of kernels,

```math
\mathrm{rank}(AA^\top)=\mathrm{rank}(A).
```

### Corollary 15.3 — Positive Definiteness

The Gram matrix is positive definite if and only if
the signature matrix has full row rank:

```math
AA^\top\succ0\iff\mathrm{rank}(A)=E.
```

### Proof

The quadratic form satisfies

```math
v^\top AA^\top v=\|A^\top v\|_2^2.
```

This quantity is strictly positive for every nonzero v
if and only if the kernel of the transposed signature
matrix is trivial.

By rank-nullity, that condition is equivalent to full
row rank.

**Q.E.D.**

---

## 16. Singular Value Decomposition

### Definition 16.1 — Signature Transformation

Write

```math
L=A^\top\in\mathbb R^{D\times E}.
```

Let its rank be

```math
r=\mathrm{rank}(L).
```

By the singular value decomposition theorem, there exist
orthonormal left and right singular vectors such that

```math
L=\sum_{i=1}^{r}\zeta_i u_i v_i^\top,
```

where

```math
\zeta_1\geq\zeta_2\geq\cdots\geq\zeta_r>0.
```

The vectors u belong to the observable feature space.

The vectors v belong to the event-coordinate space.

The quantities ζ are singular values, not Gaussian
measurement standard deviations.

### Theorem 16.1 — Singular Direction Representation

For an arbitrary event-coordinate vector w,

```math
Lw=\sum_{i=1}^{r}\zeta_i(v_i^\top w)u_i.
```

### Proof

Starting from the singular value decomposition,

```math
Lw=\left(\sum_{i=1}^{r}\zeta_i u_i v_i^\top\right)w.
```

Distributing matrix multiplication over the finite sum,

```math
Lw=\sum_{i=1}^{r}\zeta_i u_i(v_i^\top w).
```

Since the inner product is scalar,

```math
Lw=\sum_{i=1}^{r}\zeta_i(v_i^\top w)u_i.
```

**Q.E.D.**

### Corollary 16.1 — Squared Output Norm

The observable displacement norm satisfies

```math
\|Lw\|_2^2=\sum_{i=1}^{r}\zeta_i^2(v_i^\top w)^2.
```

### Proof

Using Theorem 16.1,

```math
\|Lw\|_2^2=\left\|\sum_{i=1}^{r}\zeta_i(v_i^\top w)u_i\right\|_2^2.
```

Expand the inner product:

```math
\|Lw\|_2^2=\sum_{i=1}^{r}\sum_{j=1}^{r}\zeta_i\zeta_j(v_i^\top w)(v_j^\top w)u_i^\top u_j.
```

The left singular vectors are orthonormal:

```math
u_i^\top u_j=\delta_{ij}.
```

Every cross term with distinct indices vanishes.

The remaining terms give

```math
\|Lw\|_2^2=\sum_{i=1}^{r}\zeta_i^2(v_i^\top w)^2.
```

**Q.E.D.**

### Corollary 16.2 — Singular Null Directions

The signature kernel consists precisely of the vectors
orthogonal to every right singular vector associated with
a positive singular value:

```math
\ker(L)=\{w:v_i^\top w=0,\ i=1,\ldots,r\}.
```

This follows from Corollary 16.1 because every retained
singular value is strictly positive.

### Mathematical Interpretation

Each positive singular value measures the magnitude
with which a corresponding unit event-coordinate
direction is mapped into feature space.

Large singular values produce relatively large
observable changes.

Small positive singular values produce relatively
small observable changes.

Zero singular directions produce no observable change.

The rank alone distinguishes exact zero directions from
nonzero directions. Singular values additionally reveal
the relative scale of those observable directions.

The magnitudes of ordinary singular values depend on
the numerical units and scaling of the parameter and
feature coordinates.

---

## 17. Mathematical Conditioning of Historical Inversion

### Theorem 17.1 — Upper Singular Value Bound

For a nonzero signature transformation,

```math
\|Lw\|_2\leq\zeta_1\|w\|_2.
```

### Proof

By Corollary 16.1,

```math
\|Lw\|_2^2=\sum_{i=1}^{r}\zeta_i^2(v_i^\top w)^2.
```

Since

```math
\zeta_i\leq\zeta_1,
```

we obtain

```math
\|Lw\|_2^2\leq\zeta_1^2\sum_{i=1}^{r}(v_i^\top w)^2.
```

The right singular vectors form an orthonormal system.

By Bessel's inequality,

```math
\sum_{i=1}^{r}(v_i^\top w)^2\leq\|w\|_2^2.
```

Hence,

```math
\|Lw\|_2^2\leq\zeta_1^2\|w\|_2^2.
```

Taking nonnegative square roots establishes

```math
\|Lw\|_2\leq\zeta_1\|w\|_2.
```

**Q.E.D.**

### Theorem 17.2 — Lower Singular Value Bound

For vectors in the orthogonal complement of the kernel,

```math
w\in\ker(L)^\perp,
```

we have

```math
\|Lw\|_2\geq\zeta_r\|w\|_2.
```

### Proof

Every vector in the orthogonal complement of the kernel
belongs to the span of the right singular vectors
associated with positive singular values.

Therefore,

```math
\|w\|_2^2=\sum_{i=1}^{r}(v_i^\top w)^2.
```

Using Corollary 16.1,

```math
\|Lw\|_2^2=\sum_{i=1}^{r}\zeta_i^2(v_i^\top w)^2.
```

Since

```math
\zeta_i\geq\zeta_r,
```

we obtain

```math
\|Lw\|_2^2\geq\zeta_r^2\sum_{i=1}^{r}(v_i^\top w)^2.
```

Thus,

```math
\|Lw\|_2^2\geq\zeta_r^2\|w\|_2^2.
```

Taking nonnegative square roots gives the result.

**Q.E.D.**

### Corollary 17.1 — Full-Rank Inverse Stability Bound

If L has full column rank, its kernel is trivial.

Therefore, for any two event-coordinate vectors,

```math
\zeta_E\|w_a-w_b\|_2\leq\|m_a-m_b\|_2\leq\zeta_1\|w_a-w_b\|_2.
```

Equivalently,

```math
\|w_a-w_b\|_2\leq\frac{1}{\zeta_E}\|m_a-m_b\|_2.
```

This establishes a quantitative inverse stability bound
for the unrestricted linear attenuated-strength problem.

### Definition 17.1 — Spectral Condition Number

For a full-column-rank signature transformation, define

```math
\kappa_2(L)=\frac{\zeta_1}{\zeta_E}.
```

The condition number satisfies

```math
\kappa_2(L)\geq1.
```

If the smallest singular value approaches zero while
the largest remains bounded away from zero, then

```math
\kappa_2(L)\longrightarrow+\infty.
```

### Mathematical Interpretation

An injective signature transformation may still be
poorly conditioned.

Small perturbations in observable measurements may
correspond to substantially larger perturbations in
recovered attenuated strengths.

Exact identifiability and numerical stability are
therefore distinct mathematical properties.

For rank-deficient transformations, no inverse exists
on the entire event-coordinate space.

When at least one singular value is positive, the
ratio of the largest to smallest positive singular value
describes conditioning on the identifiable subspace.

These condition numbers depend on the chosen numerical
coordinate scales and are not universal measures of
physical historical uncertainty.

---

## 18. Pseudoinverse Construction

### Definition 18.1 — Moore-Penrose Pseudoinverse

Given the singular value representation

```math
L=\sum_{i=1}^{r}\zeta_i u_i v_i^\top,
```

define

```math
L^+=\sum_{i=1}^{r}\frac{1}{\zeta_i}v_i u_i^\top.
```

When r is zero, the sum is empty and the pseudoinverse
is the zero transformation.

### Proposition 18.1 — Orthogonal Projection Identities

The products satisfy

```math
L^+L=\sum_{i=1}^{r}v_i v_i^\top
```

and

```math
LL^+=\sum_{i=1}^{r}u_i u_i^\top.
```

### Proof

For the first identity,

```math
L^+L=\sum_{i=1}^{r}\sum_{j=1}^{r}\frac{\zeta_j}{\zeta_i}v_i(u_i^\top u_j)v_j^\top.
```

By orthonormality,

```math
u_i^\top u_j=\delta_{ij}.
```

Therefore, only terms with identical indices remain.

Their singular value ratios equal one.

Consequently,

```math
L^+L=\sum_{i=1}^{r}v_i v_i^\top.
```

The second identity follows analogously:

```math
LL^+=\sum_{i=1}^{r}\sum_{j=1}^{r}\frac{\zeta_i}{\zeta_j}u_i(v_i^\top v_j)u_j^\top.
```

Using orthonormality of the right singular vectors,

```math
LL^+=\sum_{i=1}^{r}u_i u_i^\top.
```

**Q.E.D.**

### Corollary 18.1 — Moore-Penrose Conditions

The projection identities imply

```math
LL^+L=L,
```

```math
L^+LL^+=L^+,
```

```math
(LL^+)^\top=LL^+,
```

and

```math
(L^+L)^\top=L^+L.
```

These are the four defining Moore-Penrose conditions.

### Theorem 18.1 — Minimum-Norm Exact Solution

Suppose an observable displacement y belongs to the
image of L.

Then the solution set of

```math
Lw=y
```

is

```math
w=L^+y+v,\qquad v\in\ker(L).
```

Among these solutions, the unique minimum-Euclidean-norm
solution is

```math
w_\ast=L^+y.
```

### Proof

Because y belongs to the image of L,

```math
LL^+y=y.
```

Thus L-plus y is one solution.

If v belongs to the kernel,

```math
L(L^+y+v)=LL^+y+Lv=y.
```

Conversely, if w is any solution, then

```math
L(w-L^+y)=Lw-LL^+y=y-y=0.
```

Hence,

```math
w-L^+y\in\ker(L).
```

The stated affine representation contains exactly
all solutions.

Furthermore, the pseudoinverse solution belongs to
the span of the positive right singular vectors.

It is therefore orthogonal to the kernel.

By the Pythagorean identity,

```math
\|L^+y+v\|_2^2=\|L^+y\|_2^2+\|v\|_2^2.
```

The right-hand side is uniquely minimised when

```math
v=0.
```

Therefore,

```math
w_\ast=L^+y
```

is the unique minimum-norm solution.

**Q.E.D.**

### Corollary 18.2 — Full-Column-Rank Reconstruction

When A has full row rank,

```math
L^+=(L^\top L)^{-1}L^\top.
```

Since

```math
L=A^\top,
```

this becomes

```math
L^+=(AA^\top)^{-1}A.
```

For an exact admissible historical mean,

```math
m_h-b=A^\top w_h,
```

the attenuated-strength vector is therefore

```math
w_h=(AA^\top)^{-1}A(m_h-b).
```

### Proof

Premultiply the forward displacement equation by A:

```math
A(m_h-b)=AA^\top w_h.
```

Full row rank implies that the Gram matrix is positive
definite and therefore invertible.

Multiplying by its inverse gives

```math
w_h=(AA^\top)^{-1}A(m_h-b).
```

**Q.E.D.**

### Remark 18.1 — Mathematical Inversion Versus RBIA Inference

The pseudoinverse results concern an unrestricted linear
inverse problem for attenuated event strengths.

The minimum-norm solution is not guaranteed to be
nonnegative when multiple solutions exist.

It need not correspond to any supplied historical
hypothesis.

Furthermore, arbitrary noisy observations need not
belong to the image of the signature transformation.

RBIA v0.1.3 does not implement pseudoinverse-based
historical parameter estimation.

Its Bayesian inference engine evaluates posterior
probabilities over explicitly supplied candidate means.

---

## 19. First-Order Differential Sensitivity

Consider the exact coordinate-level forward function

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

Define

```math
g_{he}=e^{-\lambda_e t_{he}}
```

and

```math
w_{he}=s_{he}g_{he}.
```

Every derivative below holds with all other independent
parameter coordinates fixed.

### Theorem 19.1 — Baseline Derivative

For a baseline feature index k,

```math
\frac{\partial m_{hj}}{\partial b_k}=\delta_{jk}.
```

### Proof

The baseline contribution to feature j is b-j.

All event terms are independent of the baseline.

Consequently,

```math
\frac{\partial m_{hj}}{\partial b_k}=\frac{\partial b_j}{\partial b_k}.
```

By independence of the baseline coordinates,

```math
\frac{\partial b_j}{\partial b_k}=\delta_{jk}.
```

**Q.E.D.**

### Theorem 19.2 — Event Strength Derivative

For historical index r and event index e,

```math
\frac{\partial m_{hj}}{\partial s_{re}}=\delta_{hr}a_{ej}e^{-\lambda_e t_{he}}.
```

### Proof

The mean corresponding to history h depends on the
strength parameters of that history.

If r differs from h, the derivative vanishes.

If r equals h, only the contribution associated with
event e depends on the selected strength coordinate.

Therefore,

```math
\frac{\partial m_{hj}}{\partial s_{he}}=\frac{\partial}{\partial s_{he}}\left(s_{he}a_{ej}e^{-\lambda_e t_{he}}\right).
```

The signature and attenuation factors are held fixed.

Consequently,

```math
\frac{\partial m_{hj}}{\partial s_{he}}=a_{ej}e^{-\lambda_e t_{he}}.
```

Combining the matching and nonmatching history cases gives

```math
\frac{\partial m_{hj}}{\partial s_{re}}=\delta_{hr}a_{ej}e^{-\lambda_e t_{he}}.
```

**Q.E.D.**

### Theorem 19.3 — Event Age Derivative

For historical index r and event index e,

```math
\frac{\partial m_{hj}}{\partial t_{re}}=-\delta_{hr}\lambda_e s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

### Proof

For matching historical indices, only the contribution
associated with event e depends on its selected age.

Hence,

```math
\frac{\partial m_{hj}}{\partial t_{he}}=s_{he}a_{ej}\frac{\partial}{\partial t_{he}}e^{-\lambda_e t_{he}}.
```

By the chain rule,

```math
\frac{\partial}{\partial t_{he}}e^{-\lambda_e t_{he}}=-\lambda_e e^{-\lambda_e t_{he}}.
```

Therefore,

```math
\frac{\partial m_{hj}}{\partial t_{he}}=-\lambda_e s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

For a different historical index, the derivative is zero.

Combining both cases proves the result.

**Q.E.D.**

### Theorem 19.4 — Event Decay-Rate Derivative

For event index e,

```math
\frac{\partial m_{hj}}{\partial\lambda_e}=-t_{he}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

### Proof

Only the event-e contribution contains the selected
decay parameter.

Therefore,

```math
\frac{\partial m_{hj}}{\partial\lambda_e}=s_{he}a_{ej}\frac{\partial}{\partial\lambda_e}e^{-\lambda_e t_{he}}.
```

Applying the chain rule,

```math
\frac{\partial}{\partial\lambda_e}e^{-\lambda_e t_{he}}=-t_{he}e^{-\lambda_e t_{he}}.
```

Substitution yields

```math
\frac{\partial m_{hj}}{\partial\lambda_e}=-t_{he}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

**Q.E.D.**

### Theorem 19.5 — Event Signature Derivative

For signature coordinate a-e-k,

```math
\frac{\partial m_{hj}}{\partial a_{ek}}=\delta_{jk}s_{he}e^{-\lambda_e t_{he}}.
```

### Proof

The mean of feature j depends only on the signature
coordinates associated with feature j.

When k differs from j, the derivative is zero.

When k equals j,

```math
\frac{\partial m_{hj}}{\partial a_{ej}}=\frac{\partial}{\partial a_{ej}}\left(s_{he}a_{ej}e^{-\lambda_e t_{he}}\right).
```

The event strength and attenuation are independent
of the signature coordinate.

Consequently,

```math
\frac{\partial m_{hj}}{\partial a_{ej}}=s_{he}e^{-\lambda_e t_{he}}.
```

Combining both cases gives the result.

**Q.E.D.**

### Summary of First-Order Derivatives

```math
\frac{\partial m_{hj}}{\partial b_k}=\delta_{jk}.
```

```math
\frac{\partial m_{hj}}{\partial s_{he}}=a_{ej}g_{he}.
```

```math
\frac{\partial m_{hj}}{\partial t_{he}}=-\lambda_e w_{he}a_{ej}.
```

```math
\frac{\partial m_{hj}}{\partial\lambda_e}=-t_{he}w_{he}a_{ej}.
```

```math
\frac{\partial m_{hj}}{\partial a_{ek}}=\delta_{jk}w_{he}.
```

**Equations (9).**

The derivatives apply to the exact analytical forward
operator.

At boundaries of the nonnegative parameter domain,
they may be interpreted through one-sided derivatives
or the smooth extension of the model.

---

## 20. History-Specific Jacobian Matrices

### Definition 20.1 — History-Specific Parameters

For history h, define the strength and age vectors

```math
s_h=(s_{h1},\ldots,s_{hE})^\top
```

and

```math
t_h=(t_{h1},\ldots,t_{hE})^\top.
```

Define the attenuation vector by

```math
g_h=(g_{h1},\ldots,g_{hE})^\top.
```

The attenuated-strength vector is

```math
w_h=s_h\odot g_h.
```

The expected observation is

```math
m_h=b+A^\top w_h.
```

### Theorem 20.1 — Strength Jacobian

The Jacobian of the expected observation vector with
respect to the strength vector is

```math
J_{s_h}=A^\top\mathrm{diag}(g_h).
```

### Proof

The e-th column of the strength Jacobian is

```math
\frac{\partial m_h}{\partial s_{he}}=g_{he}a_e.
```

The e-th column of the matrix

```math
A^\top\mathrm{diag}(g_h)
```

is also

```math
g_{he}a_e.
```

Every corresponding column is identical.

Therefore,

```math
J_{s_h}=A^\top\mathrm{diag}(g_h).
```

**Q.E.D.**

### Theorem 20.2 — Age Jacobian

The Jacobian with respect to the candidate age vector is

```math
J_{t_h}=-A^\top\mathrm{diag}(\lambda\odot w_h).
```

### Proof

By the age derivative established in Theorem 19.3,

```math
\frac{\partial m_h}{\partial t_{he}}=-\lambda_e w_{he}a_e.
```

The e-th column of

```math
-A^\top\mathrm{diag}(\lambda\odot w_h)
```

is precisely

```math
-\lambda_e w_{he}a_e.
```

Equality of every column proves the Jacobian identity.

**Q.E.D.**

### Theorem 20.3 — Decay-Rate Jacobian

The Jacobian with respect to the event decay-rate vector is

```math
J_{\lambda,h}=-A^\top\mathrm{diag}(t_h\odot w_h).
```

### Proof

The e-th column of the decay-rate Jacobian is

```math
\frac{\partial m_h}{\partial\lambda_e}=-t_{he}w_{he}a_e.
```

The corresponding column of the stated matrix expression
is identical.

Hence the matrices agree.

**Q.E.D.**

### Theorem 20.4 — Baseline Jacobian

The Jacobian with respect to the common baseline vector is

```math
J_b=I_D.
```

### Proof

The baseline derivative satisfies

```math
\frac{\partial m_{hj}}{\partial b_k}=\delta_{jk}.
```

These are precisely the entries of the identity matrix.

Therefore,

```math
J_b=I_D.
```

**Q.E.D.**

### Jacobian Dimension Summary

| Jacobian | Dimensions |
|---|---|
| Strength Jacobian | D × E |
| Age Jacobian | D × E |
| Decay-rate Jacobian | D × E |
| Baseline Jacobian | D × D |

The decay-rate vector and baseline are shared parameters
across historical hypotheses.

Their complete model Jacobians must therefore include
their effects on every candidate mean simultaneously.

---

## 21. Rank Bounds of the Parameter Jacobians

### Theorem 21.1 — Strength Jacobian Rank

For finite mathematical ages and decay rates,

```math
\mathrm{rank}(J_{s_h})=\mathrm{rank}(A).
```

### Proof

The strength Jacobian is

```math
J_{s_h}=A^\top\mathrm{diag}(g_h).
```

Every mathematical attenuation coordinate is strictly
positive:

```math
g_{he}>0.
```

Therefore, the diagonal attenuation matrix is invertible.

Multiplication by an invertible square matrix preserves
matrix rank.

Consequently,

```math
\mathrm{rank}(J_{s_h})=\mathrm{rank}(A^\top)=\mathrm{rank}(A).
```

**Q.E.D.**

### Remark 21.1 — Numerical Attenuation

The proof requires strictly positive mathematical
attenuation values.

Numerical underflow or truncation may produce computed
zero values.

The corresponding finite-precision construction need not
preserve this exact rank relationship.

### Theorem 21.2 — Age Jacobian Rank Bound

Define the age-sensitive event index set by

```math
\mathcal E_h^{(t)}=\{e:\lambda_e w_{he}>0\}.
```

Then

```math
\mathrm{rank}(J_{t_h})\leq\min\{\mathrm{rank}(A),|\mathcal E_h^{(t)}|\}.
```

### Proof

The age Jacobian is

```math
J_{t_h}=-A^\top\mathrm{diag}(\lambda\odot w_h).
```

By the matrix product rank inequality,

```math
\mathrm{rank}(J_{t_h})\leq\min\{\mathrm{rank}(A^\top),\mathrm{rank}(\mathrm{diag}(\lambda\odot w_h))\}.
```

The rank of a diagonal matrix equals the number
of its nonzero diagonal entries.

Since all relevant strengths and decay rates are
nonnegative,

```math
\mathrm{rank}(\mathrm{diag}(\lambda\odot w_h))=|\mathcal E_h^{(t)}|.
```

Substituting gives the result.

**Q.E.D.**

### Corollary 21.1 — Age-Insensitive Events

If either

```math
s_{he}=0
```

or

```math
\lambda_e=0,
```

then

```math
\frac{\partial m_h}{\partial t_{he}}=0.
```

This is not merely a local first-order phenomenon.

For these conditions, the exact event contribution is
independent of its age.

A zero signature vector also makes the corresponding
age direction unobservable.

### Theorem 21.3 — Decay-Rate Jacobian Rank Bound

Define

```math
\mathcal E_h^{(\lambda)}=\{e:t_{he}w_{he}>0\}.
```

Then

```math
\mathrm{rank}(J_{\lambda,h})\leq\min\{\mathrm{rank}(A),|\mathcal E_h^{(\lambda)}|\}.
```

### Proof

Apply the same matrix rank argument to

```math
J_{\lambda,h}=-A^\top\mathrm{diag}(t_h\odot w_h).
```

The diagonal matrix has one nonzero entry for every
event belonging to the stated index set.

The result follows.

**Q.E.D.**

### Corollary 21.2 — Decay-Rate-Insensitive Events

At a zero candidate event age,

```math
t_{he}=0,
```

the corresponding decay-rate derivative vanishes:

```math
\frac{\partial m_h}{\partial\lambda_e}=0.
```

At zero age the exponential factor equals one,
independently of the decay parameter.

---

## 22. Complete Matrix Differential

The individual derivative formulas may be assembled into
one differential expression for the complete forward model.

### Definition 22.1 — Parameter Perturbations

Let

```math
db\in\mathbb R^D,
```

```math
dA\in\mathbb R^{E\times D},
```

```math
dS,dT\in\mathbb R^{K\times E},
```

and

```math
d\lambda\in\mathbb R^E
```

denote infinitesimal parameter variations.

Define

```math
d\Lambda=\mathrm{diag}(d\lambda).
```

### Theorem 22.1 — Differential of the Attenuation Matrix

For

```math
G=\exp(-T\Lambda),
```

the complete differential is

```math
dG=-G\odot(dT\Lambda+T\,d\Lambda).
```

### Proof

Define the decay-age matrix

```math
Q=T\Lambda.
```

By the matrix product rule,

```math
dQ=dT\Lambda+T\,d\Lambda.
```

The attenuation matrix satisfies

```math
G=\exp(-Q),
```

where the exponential acts elementwise.

For each coordinate,

```math
dg_{he}=-e^{-q_{he}}dq_{he}.
```

Using

```math
g_{he}=e^{-q_{he}},
```

we obtain

```math
dg_{he}=-g_{he}dq_{he}.
```

Assembling the coordinate differentials gives

```math
dG=-G\odot dQ.
```

Substituting the differential of Q yields

```math
dG=-G\odot(dT\Lambda+T\,d\Lambda).
```

**Q.E.D.**

### Theorem 22.2 — Differential of the Attenuated-Strength Matrix

For

```math
W=S\odot G,
```

the complete differential is

```math
dW=G\odot dS-W\odot(dT\Lambda+T\,d\Lambda).
```

### Proof

The Hadamard product rule gives

```math
dW=dS\odot G+S\odot dG.
```

Substituting Theorem 22.1,

```math
dW=dS\odot G-S\odot G\odot(dT\Lambda+T\,d\Lambda).
```

By commutativity and associativity of the Hadamard product,

```math
S\odot G=W.
```

Therefore,

```math
dW=G\odot dS-W\odot(dT\Lambda+T\,d\Lambda).
```

**Q.E.D.**

### Theorem 22.3 — Complete Forward Differential

The total differential of the historical mean matrix is

```math
dM=\mathbf 1_K(db)^\top+dW\,A+W\,dA.
```

Substituting the differential of W,

```math
dM=\mathbf 1_K(db)^\top+[G\odot dS-W\odot(dT\Lambda+T\,d\Lambda)]A+W\,dA.
```

**Equation (10).**

### Proof

The forward factorisation is

```math
M=\mathbf 1_Kb^\top+WA.
```

The all-ones vector is constant.

Differentiating the replicated baseline gives

```math
d(\mathbf 1_Kb^\top)=\mathbf 1_K(db)^\top.
```

Applying the matrix product rule to the historical
displacement term,

```math
d(WA)=dW\,A+W\,dA.
```

Consequently,

```math
dM=\mathbf 1_K(db)^\top+dW\,A+W\,dA.
```

Substitution of Theorem 22.2 gives

```math
dM=\mathbf 1_K(db)^\top+[G\odot dS-W\odot(dT\Lambda+T\,d\Lambda)]A+W\,dA.
```

**Q.E.D.**

### Corollary 22.1 — Coordinate-Level Total Differential

The total differential of an individual historical mean
coordinate is

```math
dm_{hj}=db_j+\sum_{e=1}^{E}a_{ej}g_{he}\,ds_{he}+\sum_{e=1}^{E}w_{he}\,da_{ej}-\sum_{e=1}^{E}a_{ej}\lambda_e w_{he}\,dt_{he}-\sum_{e=1}^{E}a_{ej}t_{he}w_{he}\,d\lambda_e.
```

This expression combines the first-order sensitivity to
baseline, signatures, strengths, elapsed times and decay rates.

The decay-rate perturbation contributes across every
historical hypothesis because the rate vector is shared.

---

## 23. Fréchet Differentiability and First-Order Approximation

### Definition 23.1 — Complete Parameter Vector

Let θ denote the complete collection of parameter
coordinates:

```math
\theta=(b,A,S,T,\lambda).
```

The number of scalar parameter coordinates is

```math
P=D+ED+2KE+E.
```

Consider the forward transformation

```math
\mathcal M:\Theta\longrightarrow\mathbb R^{K\times D}.
```

### Definition 23.2 — Fréchet Differential

A mapping is Fréchet differentiable at θ if there exists
a linear transformation of parameter perturbations such
that

```math
\mathcal M(\theta+\Delta\theta)=\mathcal M(\theta)+D\mathcal M_\theta[\Delta\theta]+R(\Delta\theta),
```

where

```math
\lim_{\|\Delta\theta\|\to0}\frac{\|R(\Delta\theta)\|_F}{\|\Delta\theta\|}=0.
```

The perturbation norm is any fixed Euclidean norm on the
complete parameter-coordinate space.

The output norm is the Frobenius matrix norm.

### Theorem 23.1 — Fréchet Differentiability

The exact forward operator admits a Fréchet derivative
given by Equation (10).

### Proof

Each coordinate function is

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_e t_{he}}.
```

Every coordinate function is constructed from finite
sums, products and compositions of polynomial functions
and the real exponential function.

These constituent functions are infinitely differentiable.

Consequently, the complete forward operator admits a
smooth extension to the unrestricted finite-dimensional
real parameter space.

A continuously differentiable mapping between
finite-dimensional real vector spaces is Fréchet
differentiable.

Its Fréchet derivative is the linear map formed from
its first-order partial derivatives.

The preceding differential calculation establishes
that linear map as

```math
D\mathcal M_\theta[\Delta\theta]=\mathbf 1_K(\Delta b)^\top+[G\odot\Delta S-W\odot(\Delta T\Lambda+T\Delta\Lambda)]A+W\Delta A.
```

Therefore, the exact forward operator is Fréchet
differentiable with the stated derivative.

**Q.E.D.**

### Corollary 23.1 — Second-Order Remainder

For sufficiently small parameter perturbations,

```math
\mathcal M(\theta+\Delta\theta)=\mathcal M(\theta)+D\mathcal M_\theta[\Delta\theta]+O(\|\Delta\theta\|^2).
```

### Justification

The smooth extension possesses continuous second
derivatives.

These derivatives are bounded on a sufficiently small
closed neighbourhood of any finite parameter point.

The multivariate Taylor theorem therefore provides
a quadratic remainder bound.

The result remains valid for admissible perturbations
at boundaries of the nonnegative parameter domain.

### Mathematical Interpretation

The differential provides a complete first-order
approximation to changes in the historical mean matrix.

It does not establish that the finite-precision
implementation has a continuous derivative.

It also does not constitute a parameter optimisation
or gradient-based calibration API.

---

## 24. Vectorisation and the Complete Jacobian

### Definition 24.1 — Columnwise Vectorisation

For a matrix C with dimensions m by n, define

```math
\mathrm{vec}(C)\in\mathbb R^{mn}
```

by stacking its columns sequentially.

This document uses column-major vectorisation.

An implementation using a different flattening order
requires the corresponding permutation of coordinates.

### Definition 24.2 — Vectorised Forward Operator

Define

```math
y=\mathrm{vec}(M)\in\mathbb R^{KD}.
```

Define the complete parameter vector by concatenating
the baseline, vectorised signatures, vectorised strengths,
vectorised ages and decay rates.

The complete Jacobian has dimensions

```math
J\in\mathbb R^{KD\times P},
```

where

```math
P=D+ED+2KE+E.
```

### Lemma 24.1 — Matrix Product Vectorisation Identity

For compatible real matrices B, C and D,

```math
\mathrm{vec}(BCD)=(D^\top\otimes B)\mathrm{vec}(C).
```

### Proof

Let the columns of C be c-j.

The j-th column of the product CD is

```math
(CD)_{:,j}=\sum_k d_{kj}c_k.
```

Premultiplication by B gives

```math
(BCD)_{:,j}=\sum_k d_{kj}Bc_k.
```

The block in row j and column k of the Kronecker
product is

```math
(D^\top\otimes B)_{jk}=d_{kj}B,
```

where the indices denote matrix blocks.

Multiplication by the stacked column vector of C
therefore produces the same stacked columns as BCD.

Consequently,

```math
\mathrm{vec}(BCD)=(D^\top\otimes B)\mathrm{vec}(C).
```

**Q.E.D.**

### Lemma 24.2 — Hadamard Product Vectorisation

For matrices U and V of identical dimensions,

```math
\mathrm{vec}(U\odot V)=\mathrm{diag}(\mathrm{vec}(U))\mathrm{vec}(V).
```

### Proof

Both sides multiply each vectorised coordinate of V
by the corresponding coordinate of U.

The equality therefore follows directly from the
definitions of the Hadamard product, vectorisation
and diagonal matrix multiplication.

**Q.E.D.**

### Definition 24.3 — Attenuation Diagonal Operators

Define

```math
D_G=\mathrm{diag}(\mathrm{vec}(G))
```

and

```math
D_W=\mathrm{diag}(\mathrm{vec}(W)).
```

Both matrices have dimensions KE by KE.

### Theorem 24.1 — Vectorised Strength Jacobian

The complete strength Jacobian is

```math
J_S=(A^\top\otimes I_K)D_G.
```

### Proof

Holding all parameters except the strength matrix fixed,
Equation (10) becomes

```math
dM=(G\odot dS)A.
```

By Lemma 24.1,

```math
\mathrm{vec}(dM)=(A^\top\otimes I_K)\mathrm{vec}(G\odot dS).
```

Applying Lemma 24.2,

```math
\mathrm{vec}(dM)=(A^\top\otimes I_K)D_G\mathrm{vec}(dS).
```

Therefore,

```math
J_S=(A^\top\otimes I_K)D_G.
```

**Q.E.D.**

### Theorem 24.2 — Vectorised Age Jacobian

The complete age Jacobian is

```math
J_T=-(A^\top\otimes I_K)D_W(\Lambda\otimes I_K).
```

### Proof

Holding all parameters except the age matrix fixed,
Equation (10) becomes

```math
dM=-[W\odot(dT\Lambda)]A.
```

Vectorisation gives

```math
\mathrm{vec}(dM)=-(A^\top\otimes I_K)D_W\mathrm{vec}(dT\Lambda).
```

By Lemma 24.1,

```math
\mathrm{vec}(dT\Lambda)=(\Lambda^\top\otimes I_K)\mathrm{vec}(dT).
```

The decay matrix is diagonal and therefore symmetric:

```math
\Lambda^\top=\Lambda.
```

Substituting,

```math
\mathrm{vec}(dM)=-(A^\top\otimes I_K)D_W(\Lambda\otimes I_K)\mathrm{vec}(dT).
```

Thus,

```math
J_T=-(A^\top\otimes I_K)D_W(\Lambda\otimes I_K).
```

**Q.E.D.**

### Theorem 24.3 — Vectorised Signature Jacobian

The complete signature Jacobian is

```math
J_A=I_D\otimes W.
```

### Proof

Holding all other parameters fixed,

```math
dM=W\,dA.
```

Using the matrix product vectorisation identity,

```math
\mathrm{vec}(dM)=(I_D\otimes W)\mathrm{vec}(dA).
```

Therefore,

```math
J_A=I_D\otimes W.
```

**Q.E.D.**

### Theorem 24.4 — Vectorised Baseline Jacobian

The complete baseline Jacobian is

```math
J_b=I_D\otimes\mathbf 1_K.
```

### Proof

The baseline differential is

```math
dM=\mathbf 1_K(db)^\top.
```

Its j-th column is

```math
db_j\mathbf 1_K.
```

Stacking those columns produces

```math
\mathrm{vec}(dM)=(I_D\otimes\mathbf 1_K)db.
```

Hence,

```math
J_b=I_D\otimes\mathbf 1_K.
```

**Q.E.D.**

### Definition 24.4 — Decay-Age Expansion Matrix

Let e-e denote the e-th standard basis vector of
the event-coordinate space.

Define the matrix

```math
R_T\in\mathbb R^{KE\times E}
```

by specifying its e-th column:

```math
(R_T)_{:,e}=e_e\otimes T_{:,e}.
```

Then

```math
R_T\,d\lambda=\mathrm{vec}(T\,d\Lambda).
```

### Proof

The e-th column of the matrix product T times d-Lambda is

```math
(T\,d\Lambda)_{:,e}=T_{:,e}\,d\lambda_e.
```

Columnwise vectorisation places that column in the
corresponding e-th block.

By construction, multiplying the e-th column of R-T
by the scalar d-lambda-e produces exactly that block.

Summing over all event indices establishes the identity.

**Q.E.D.**

### Theorem 24.5 — Vectorised Decay-Rate Jacobian

The complete decay-rate Jacobian is

```math
J_\lambda=-(A^\top\otimes I_K)D_WR_T.
```

### Proof

With only decay rates perturbed,

```math
dM=-[W\odot(T\,d\Lambda)]A.
```

Vectorising,

```math
\mathrm{vec}(dM)=-(A^\top\otimes I_K)D_W\mathrm{vec}(T\,d\Lambda).
```

Using Definition 24.4,

```math
\mathrm{vec}(T\,d\Lambda)=R_T\,d\lambda.
```

Substitution yields

```math
\mathrm{vec}(dM)=-(A^\top\otimes I_K)D_WR_T\,d\lambda.
```

Therefore,

```math
J_\lambda=-(A^\top\otimes I_K)D_WR_T.
```

**Q.E.D.**

### Corollary 24.1 — Complete Block Jacobian

For the parameter order

```math
b,\quad\mathrm{vec}(A),\quad\mathrm{vec}(S),\quad\mathrm{vec}(T),\quad\lambda,
```

the complete Jacobian is the horizontal concatenation

```math
J=[J_b\;\;J_A\;\;J_S\;\;J_T\;\;J_\lambda].
```

**Equation (11).**

Its dimensions are

```math
J\in\mathbb R^{KD\times(D+ED+2KE+E)}.
```

This matrix represents the complete first-order
sensitivity of the exact forward operator with respect
to all supplied parameter coordinates.

### Computational Remark

The explicit Kronecker products and diagonal operators
may require substantial memory for large candidate grids.

These expressions provide a formal mathematical
representation.

They are not a recommendation to materialise every
intermediate Jacobian matrix during ordinary RBIA inference.

---

## 25. Second-Order Differential Structure

### Definition 25.1 — Individual Event Contribution

For one historical index, event index and feature index,
write

```math
I(s,a,\lambda,t)=sae^{-\lambda t}.
```

The following derivatives concern this individual
scalar contribution.

Since the complete forward model is a finite sum of
event contributions, its second-order coordinate
derivatives are obtained by summing the corresponding
individual derivatives.

### Proposition 25.1 — Pure Strength and Signature Derivatives

The contribution is separately linear in s and a.

Therefore,

```math
\frac{\partial^2I}{\partial s^2}=0
```

and

```math
\frac{\partial^2I}{\partial a^2}=0.
```

### Proposition 25.2 — Second Temporal Derivative

```math
\frac{\partial^2I}{\partial t^2}=\lambda^2I.
```

### Proof

The first temporal derivative is

```math
\frac{\partial I}{\partial t}=-\lambda I.
```

Differentiating again while holding the decay rate fixed,

```math
\frac{\partial^2I}{\partial t^2}=-\lambda\frac{\partial I}{\partial t}.
```

Substituting the first derivative,

```math
\frac{\partial^2I}{\partial t^2}=-\lambda(-\lambda I)=\lambda^2I.
```

**Q.E.D.**

### Proposition 25.3 — Second Decay-Rate Derivative

```math
\frac{\partial^2I}{\partial\lambda^2}=t^2I.
```

### Proof

The first decay-rate derivative is

```math
\frac{\partial I}{\partial\lambda}=-tI.
```

Differentiating again while holding t fixed,

```math
\frac{\partial^2I}{\partial\lambda^2}=-t\frac{\partial I}{\partial\lambda}.
```

Therefore,

```math
\frac{\partial^2I}{\partial\lambda^2}=-t(-tI)=t^2I.
```

**Q.E.D.**

### Proposition 25.4 — Mixed Strength-Signature Derivative

```math
\frac{\partial^2I}{\partial a\,\partial s}=e^{-\lambda t}.
```

### Proof

From

```math
\frac{\partial I}{\partial s}=ae^{-\lambda t},
```

differentiation with respect to a gives

```math
\frac{\partial^2I}{\partial a\,\partial s}=e^{-\lambda t}.
```

**Q.E.D.**

### Proposition 25.5 — Mixed Strength-Age Derivative

```math
\frac{\partial^2I}{\partial t\,\partial s}=-\lambda ae^{-\lambda t}.
```

### Proof

Differentiate

```math
\frac{\partial I}{\partial s}=ae^{-\lambda t}
```

with respect to t:

```math
\frac{\partial^2I}{\partial t\,\partial s}=a(-\lambda)e^{-\lambda t}.
```

This gives the stated expression.

**Q.E.D.**

### Proposition 25.6 — Mixed Strength-Decay Derivative

```math
\frac{\partial^2I}{\partial\lambda\,\partial s}=-tae^{-\lambda t}.
```

### Proof

Differentiating the first strength derivative with respect
to the decay rate gives

```math
\frac{\partial^2I}{\partial\lambda\,\partial s}=a(-t)e^{-\lambda t}.
```

**Q.E.D.**

### Proposition 25.7 — Mixed Signature-Age Derivative

```math
\frac{\partial^2I}{\partial t\,\partial a}=-\lambda se^{-\lambda t}.
```

### Proof

Starting from

```math
\frac{\partial I}{\partial a}=se^{-\lambda t},
```

differentiate with respect to t.

The result follows from the exponential chain rule.

**Q.E.D.**

### Proposition 25.8 — Mixed Signature-Decay Derivative

```math
\frac{\partial^2I}{\partial\lambda\,\partial a}=-tse^{-\lambda t}.
```

### Proof

Differentiate the first signature derivative with respect
to the decay parameter:

```math
\frac{\partial}{\partial\lambda}(se^{-\lambda t})=-tse^{-\lambda t}.
```

**Q.E.D.**

### Proposition 25.9 — Mixed Age-Decay Derivative

```math
\frac{\partial^2I}{\partial\lambda\,\partial t}=(\lambda t-1)I.
```

### Proof

Start with the temporal derivative:

```math
\frac{\partial I}{\partial t}=-\lambda I.
```

Differentiate with respect to the decay rate.

By the product rule,

```math
\frac{\partial^2I}{\partial\lambda\,\partial t}=-I-\lambda\frac{\partial I}{\partial\lambda}.
```

Substituting

```math
\frac{\partial I}{\partial\lambda}=-tI,
```

gives

```math
\frac{\partial^2I}{\partial\lambda\,\partial t}=-I+\lambda tI.
```

Factoring,

```math
\frac{\partial^2I}{\partial\lambda\,\partial t}=(\lambda t-1)I.
```

**Q.E.D.**

### Corollary 25.1 — Equality of Mixed Partial Derivatives

The scalar imprint function is infinitely differentiable.

By equality of continuous mixed partial derivatives,

```math
\frac{\partial^2I}{\partial\lambda\,\partial t}=\frac{\partial^2I}{\partial t\,\partial\lambda}.
```

The same symmetry holds for every pair of independent
parameter coordinates.

### Remark 25.1 — Hessian Structure

These expressions determine all entries of the Hessian
of an individual scalar event contribution.

The complete mean-coordinate Hessian consists of the
corresponding event-level terms.

Second derivatives involving the baseline vanish.

Mixed derivatives between independent parameters of
different event contributions vanish.

The full matrix-valued forward operator has a collection
of coordinate Hessians rather than a single scalar Hessian.

---

## 26. Structural Non-Identifiability from the Jacobian

### Theorem 26.1 — Strength-Age Differential Dependence

For a fixed history and event,

```math
\frac{\partial m_h}{\partial t_{he}}=-\lambda_e s_{he}\frac{\partial m_h}{\partial s_{he}}.
```

### Proof

The strength derivative is

```math
\frac{\partial m_h}{\partial s_{he}}=a_e e^{-\lambda_e t_{he}}.
```

Multiplying by the scalar negative decay-strength product,

```math
-\lambda_e s_{he}\frac{\partial m_h}{\partial s_{he}}=-\lambda_e s_{he}a_e e^{-\lambda_e t_{he}}.
```

The right-hand side is exactly the age derivative.

Therefore,

```math
\frac{\partial m_h}{\partial t_{he}}=-\lambda_e s_{he}\frac{\partial m_h}{\partial s_{he}}.
```

**Q.E.D.**

### Corollary 26.1 — Strength-Age Jacobian Null Direction

Consider an infinitesimal perturbation satisfying

```math
ds_{he}=\lambda_e s_{he}\,dt_{he}.
```

Then the associated first-order change in the expected
observation vanishes.

### Proof

The contribution of the strength and age perturbations is

```math
dm_h=\frac{\partial m_h}{\partial s_{he}}ds_{he}+\frac{\partial m_h}{\partial t_{he}}dt_{he}.
```

Substitute Theorem 26.1:

```math
dm_h=\frac{\partial m_h}{\partial s_{he}}(ds_{he}-\lambda_e s_{he}\,dt_{he}).
```

Under the stated perturbation condition, the parenthetical
quantity is zero.

Therefore,

```math
dm_h=0.
```

**Q.E.D.**

### Theorem 26.2 — Strength-Age Global Invariance

The first-order null direction corresponds to an exact
finite-parameter invariance.

For any real δ preserving nonnegative age, define

```math
t'_{he}=t_{he}+\delta
```

and

```math
s'_{he}=s_{he}e^{\lambda_e\delta}.
```

Then

```math
s'_{he}e^{-\lambda_e t'_{he}}=s_{he}e^{-\lambda_e t_{he}}.
```

### Proof

Substituting,

```math
s'_{he}e^{-\lambda_e t'_{he}}=s_{he}e^{\lambda_e\delta}e^{-\lambda_e(t_{he}+\delta)}.
```

Combining exponential factors,

```math
s'_{he}e^{-\lambda_e t'_{he}}=s_{he}e^{\lambda_e\delta-\lambda_e t_{he}-\lambda_e\delta}.
```

Cancelling the opposing exponent terms gives

```math
s'_{he}e^{-\lambda_e t'_{he}}=s_{he}e^{-\lambda_e t_{he}}.
```

Thus the complete historical mean remains unchanged.

**Q.E.D.**

### Mathematical Interpretation

The derivative dependence is not merely a numerical
coincidence.

It reflects an exact structural symmetry of the
underlying mathematical forward operator.

Unknown strength and age parameters cannot generally be
recovered separately from a single attenuated imprint.

---

## 27. Additional Parameter Symmetries

### Theorem 27.1 — Shared Decay-Age Invariance

Fix an event e and choose a positive scalar c.

Transform its shared decay rate by

```math
\lambda'_e=c\lambda_e
```

and transform every corresponding candidate age by

```math
t'_{he}=\frac{t_{he}}{c},\qquad h=1,\ldots,K.
```

Then every attenuation factor associated with that
event remains unchanged.

### Proof

For every candidate history,

```math
\lambda'_e t'_{he}=(c\lambda_e)\frac{t_{he}}{c}.
```

Cancelling c,

```math
\lambda'_e t'_{he}=\lambda_e t_{he}.
```

Therefore,

```math
e^{-\lambda'_e t'_{he}}=e^{-\lambda_e t_{he}}.
```

All other parameters remain unchanged.

Consequently, the complete mean matrix remains unchanged.

**Q.E.D.**

### Corollary 27.1 — Decay-Age Differential Identity

The complete mean matrix satisfies

```math
\lambda_e\frac{\partial M}{\partial\lambda_e}-\sum_{h=1}^{K}t_{he}\frac{\partial M}{\partial t_{he}}=0.
```

### Proof

Parameterise the transformation in Theorem 27.1 by

```math
c=e^\delta.
```

Then

```math
\lambda'_e=e^\delta\lambda_e
```

and

```math
t'_{he}=e^{-\delta}t_{he}.
```

The complete mean matrix is constant along this
parameterised curve.

Its derivative at δ equal to zero therefore vanishes.

Applying the chain rule gives

```math
\lambda_e\frac{\partial M}{\partial\lambda_e}-\sum_{h=1}^{K}t_{he}\frac{\partial M}{\partial t_{he}}=0.
```

**Q.E.D.**

### Theorem 27.2 — Signature-Strength Scaling Invariance

For a fixed event e and positive constant c, transform

```math
a'_e=ca_e
```

and

```math
s'_{he}=\frac{s_{he}}{c},\qquad h=1,\ldots,K.
```

Then the complete mean matrix is unchanged.

### Proof

For each history, the transformed event contribution is

```math
s'_{he}a'_e e^{-\lambda_e t_{he}}=\frac{s_{he}}{c}(ca_e)e^{-\lambda_e t_{he}}.
```

Cancelling c,

```math
s'_{he}a'_e e^{-\lambda_e t_{he}}=s_{he}a_e e^{-\lambda_e t_{he}}.
```

All event contributions are therefore preserved.

**Q.E.D.**

### Corollary 27.2 — Signature-Strength Differential Identity

Differentiating the scaling transformation at c equal
to one gives

```math
\sum_{j=1}^{D}a_{ej}\frac{\partial M}{\partial a_{ej}}-\sum_{h=1}^{K}s_{he}\frac{\partial M}{\partial s_{he}}=0.
```

This is an additional exact linear dependence between
parameter sensitivity directions.

### Remark 27.1 — Role of Independent Calibration

These invariances imply that jointly unknown signatures,
strengths, ages and decay rates may contain structurally
redundant parameterisations.

Additional physical constraints, independent measurements
or normalisation conventions may be necessary to identify
the individual quantities.

RBIA v0.1.3 avoids automatically solving this unrestricted
calibration problem by treating the relevant parameters
as supplied.

---

## 28. Local Identifiability and Jacobian Rank

### Definition 28.1 — Local Parameter Identifiability

Let

```math
F:\Theta\longrightarrow\mathbb R^Q
```

be a parameter-to-observation transformation.

A parameter point θ is locally identifiable through F
if there exists a neighbourhood of θ in which

```math
F(\theta')=F(\theta)\implies\theta'=\theta.
```

This definition concerns uniqueness of the parameter
within a neighbourhood.

It is distinct from the uniqueness of a finite Bayesian
posterior distribution.

### Theorem 28.1 — Full-Column-Rank Sufficient Condition

Suppose F is continuously differentiable on an open
neighbourhood of a parameter point in a P-dimensional
real parameter space.

If its Jacobian satisfies

```math
\mathrm{rank}(J_F)=P,
```

then F is locally injective near that point.

Consequently, the point is locally identifiable.

### Proof

Full column rank implies that there exist P output
coordinates whose derivatives form a nonsingular
P-by-P submatrix.

Select these coordinates and define the corresponding
restricted output transformation

```math
G:\mathbb R^P\longrightarrow\mathbb R^P.
```

The Jacobian of G at the parameter point is nonsingular.

By the inverse function theorem, G is locally invertible
on sufficiently small neighbourhoods.

Suppose two nearby parameter points satisfy

```math
F(\theta_1)=F(\theta_2).
```

Their selected output coordinates must also coincide:

```math
G(\theta_1)=G(\theta_2).
```

Local invertibility of G implies

```math
\theta_1=\theta_2.
```

Thus F is locally injective.

**Q.E.D.**

### Proposition 28.1 — Parameter Dimension Bound

The complete forward-model Jacobian satisfies

```math
\mathrm{rank}(J)\leq\min(KD,P).
```

If

```math
P>KD,
```

the Jacobian cannot have full column rank.

This follows immediately from its matrix dimensions.

### Remark 28.1 — Rank Deficiency Is Not Always Non-Injectivity

A rank-deficient Jacobian at a particular point does
not, by itself, prove that a nonlinear transformation
is locally non-injective.

For example, the scalar function

```math
f(x)=x^3
```

has derivative zero at the origin, but remains
strictly increasing and injective.

A Jacobian null direction establishes first-order
insensitivity.

Additional arguments are required to establish an
exact finite-parameter ambiguity.

The strength-age, decay-age and signature-strength
invariances proved above provide such arguments
whenever they generate distinct admissible parameter
points arbitrarily close to the original point.

### Remark 28.2 — Constant-Rank Case

If a continuously differentiable transformation has
constant rank r below P throughout an open neighbourhood,
the constant rank theorem implies that its local
level sets have dimension P minus r.

Under those assumptions, a positive-dimensional local
family of indistinguishable parameters exists.

This conclusion requires the constant-rank hypothesis.

It must not be inferred solely from rank deficiency
at one isolated point.

---

## 29. Finite Perturbation Bounds

The first-order differential describes infinitesimal
sensitivity.

Finite perturbation inequalities provide a complementary
mathematical description.

### Lemma 29.1 — Exponential Lipschitz Bound

For nonnegative real numbers u and v,

```math
|e^{-u}-e^{-v}|\leq|u-v|.
```

### Proof

Define

```math
f(x)=e^{-x}.
```

Its derivative is

```math
f'(x)=-e^{-x}.
```

For nonnegative x,

```math
|f'(x)|=e^{-x}\leq1.
```

By the mean value theorem, for distinct u and v there
exists an intermediate point ξ such that

```math
f(u)-f(v)=f'(\xi)(u-v).
```

Taking absolute values,

```math
|f(u)-f(v)|=|f'(\xi)|\,|u-v|.
```

The derivative magnitude is at most one.

Consequently,

```math
|e^{-u}-e^{-v}|\leq|u-v|.
```

The equality case u equals v is immediate.

**Q.E.D.**

### Theorem 29.1 — Attenuation Perturbation Bound

Consider two admissible age and decay specifications
with attenuation matrices G and G-prime.

Then

```math
\|G'-G\|_F\leq\|T'\Lambda'-T\Lambda\|_F.
```

### Proof

Every entry of both decay-age matrices is nonnegative.

By Lemma 29.1,

```math
|g'_{he}-g_{he}|\leq|(T'\Lambda')_{he}-(T\Lambda)_{he}|.
```

Squaring both sides,

```math
|g'_{he}-g_{he}|^2\leq|(T'\Lambda')_{he}-(T\Lambda)_{he}|^2.
```

Summing over every historical and event index,

```math
\sum_{h,e}|g'_{he}-g_{he}|^2\leq\sum_{h,e}|(T'\Lambda')_{he}-(T\Lambda)_{he}|^2.
```

Taking square roots gives

```math
\|G'-G\|_F\leq\|T'\Lambda'-T\Lambda\|_F.
```

**Q.E.D.**

### Corollary 29.1 — Separate Age and Decay Bound

Define

```math
\Delta T=T'-T
```

and

```math
\Delta\Lambda=\Lambda'-\Lambda.
```

Then

```math
T'\Lambda'-T\Lambda=\Delta T\,\Lambda'+T\Delta\Lambda.
```

Consequently,

```math
\|G'-G\|_F\leq\|\Delta T\|_F\|\Lambda'\|_2+\|T\|_F\|\Delta\Lambda\|_2.
```

### Proof

Substitute the exact product-difference identity into
Theorem 29.1 and apply the triangle inequality.

Then use the standard matrix norm inequality

```math
\|BC\|_F\leq\|B\|_F\|C\|_2.
```

Here the matrix 2-norm is the spectral norm.

The stated bound follows.

**Q.E.D.**

### Theorem 29.2 — Attenuated-Strength Perturbation Bound

Let

```math
W=S\odot G
```

and

```math
W'=S'\odot G'.
```

Define

```math
\|S\|_{\max}=\max_{h,e}|s_{he}|.
```

Then

```math
\|W'-W\|_F\leq\|S'-S\|_F+\|S\|_{\max}\|G'-G\|_F.
```

### Proof

Expand the exact difference:

```math
W'-W=S'\odot G'-S\odot G.
```

Add and subtract the intermediate term S Hadamard G-prime:

```math
W'-W=(S'-S)\odot G'+S\odot(G'-G).
```

By the triangle inequality,

```math
\|W'-W\|_F\leq\|(S'-S)\odot G'\|_F+\|S\odot(G'-G)\|_F.
```

Every entry of G-prime has magnitude at most one.

Therefore,

```math
\|(S'-S)\odot G'\|_F\leq\|S'-S\|_F.
```

Furthermore,

```math
\|S\odot(G'-G)\|_F\leq\|S\|_{\max}\|G'-G\|_F.
```

Combining the inequalities proves the result.

**Q.E.D.**

### Theorem 29.3 — Complete Forward Perturbation Bound

Consider two valid mathematical specifications:

```math
M=\mathbf 1_Kb^\top+WA
```

and

```math
M'=\mathbf 1_K(b')^\top+W'A'.
```

Then

```math
\|M'-M\|_F\leq\sqrt K\|b'-b\|_2+\|W'-W\|_F\|A'\|_2+\|W\|_2\|A'-A\|_F.
```

**Equation (12).**

### Proof

Subtract the two forward equations:

```math
M'-M=\mathbf 1_K(b'-b)^\top+W'A'-WA.
```

Decompose the matrix product difference:

```math
W'A'-WA=(W'-W)A'+W(A'-A).
```

Therefore,

```math
M'-M=\mathbf 1_K(b'-b)^\top+(W'-W)A'+W(A'-A).
```

Applying the triangle inequality,

```math
\|M'-M\|_F\leq\|\mathbf 1_K(b'-b)^\top\|_F+\|(W'-W)A'\|_F+\|W(A'-A)\|_F.
```

The Frobenius norm of an outer product satisfies

```math
\|uv^\top\|_F=\|u\|_2\|v\|_2.
```

Since

```math
\|\mathbf 1_K\|_2=\sqrt K,
```

the baseline term becomes

```math
\|\mathbf 1_K(b'-b)^\top\|_F=\sqrt K\|b'-b\|_2.
```

The remaining terms satisfy

```math
\|(W'-W)A'\|_F\leq\|W'-W\|_F\|A'\|_2
```

and

```math
\|W(A'-A)\|_F\leq\|W\|_2\|A'-A\|_F.
```

Combining these bounds establishes the result.

**Q.E.D.**

### Mathematical Interpretation

Theorems 29.1 through 29.3 provide quantitative finite
perturbation bounds.

They describe how changes in baseline, signatures,
strengths, ages and decay rates can propagate into
the expected historical mean matrix.

The bounds concern the exact forward operator.

They are not guarantees of posterior stability under
arbitrary model perturbations and are not certified
floating-point error bounds.

The constants depend on the numerical scaling of the
parameters.

---

## 30. Missing-Feature Projection

### Definition 30.1 — Observed-Coordinate Projection

Let

```math
O\subseteq\{1,\ldots,D\}
```

denote the observed feature indices.

Define the coordinate selection matrix

```math
P_O\in\mathbb R^{|O|\times D}.
```

The projected mean is

```math
m_{h,O}=P_Om_h.
```

Define the projected baseline by

```math
b_O=P_Ob.
```

Define the observed signature matrix by

```math
A_O=AP_O^\top.
```

Its dimensions are

```math
A_O\in\mathbb R^{E\times|O|}.
```

### Theorem 30.1 — Projected Forward Factorisation

The complete observed-feature mean matrix satisfies

```math
M_O=\mathbf 1_Kb_O^\top+WA_O.
```

### Proof

The observed-feature mean matrix is

```math
M_O=MP_O^\top.
```

Substituting the forward factorisation,

```math
M_O=(\mathbf 1_Kb^\top+WA)P_O^\top.
```

Distributing the multiplication,

```math
M_O=\mathbf 1_Kb^\top P_O^\top+WAP_O^\top.
```

Using

```math
b^\top P_O^\top=(P_Ob)^\top=b_O^\top
```

and

```math
AP_O^\top=A_O,
```

we obtain

```math
M_O=\mathbf 1_Kb_O^\top+WA_O.
```

**Q.E.D.**

### Theorem 30.2 — Projected Rank Bound

The observed historical displacement matrix satisfies

```math
\mathrm{rank}(M_O-\mathbf 1_Kb_O^\top)\leq\min(K,E,|O|).
```

### Proof

By Theorem 30.1,

```math
M_O-\mathbf 1_Kb_O^\top=WA_O.
```

Applying the rank inequality and the factor dimensions
gives the result.

**Q.E.D.**

### Theorem 30.3 — Kernel Expansion Under Feature Removal

Suppose two observation masks satisfy

```math
O_1\subseteq O_2.
```

Then

```math
\ker(A_{O_2}^\top)\subseteq\ker(A_{O_1}^\top).
```

### Proof

Let v belong to the kernel associated with the larger
observed-feature set.

Then

```math
A_{O_2}^\top v=0.
```

The smaller observed-feature set is obtained by selecting
a subset of the coordinates of this transformed vector.

Since every coordinate of the larger vector is zero,
every retained coordinate is also zero.

Consequently,

```math
A_{O_1}^\top v=0.
```

Thus,

```math
v\in\ker(A_{O_1}^\top).
```

The kernel inclusion follows.

**Q.E.D.**

### Corollary 30.1 — Nonincreasing Observed Rank

For nested observation masks,

```math
O_1\subseteq O_2,
```

we have

```math
\mathrm{rank}(A_{O_1})\leq\mathrm{rank}(A_{O_2}).
```

### Proof

By Theorem 30.3, the smaller observation set has a
kernel of dimension at least as large.

Using rank-nullity,

```math
\mathrm{rank}(A_O)=E-\dim\ker(A_O^\top).
```

Therefore, increasing the kernel dimension cannot
increase the rank.

**Q.E.D.**

### Corollary 30.2 — Observational Equivalence Under Missingness

Two histories have identical expected observations
on the available features if and only if

```math
w_a-w_b\in\ker(A_O^\top).
```

Consequently, removing measurements can create new
observational equivalences.

It cannot distinguish two histories that were already
equivalent on the larger observation set.

### Corollary 30.3 — Empty Observation Mask

When

```math
O=\varnothing,
```

the projected signature transformation maps every
event-coordinate vector to the unique zero-dimensional
observation vector.

Therefore,

```math
\ker(A_O^\top)=\mathbb R^E
```

and

```math
\mathrm{rank}(A_O)=0.
```

Every candidate history has identical expected available
observations.

Under the shared Gaussian observation model and ignorable
missingness, the posterior consequently returns the prior.

The probabilistic proof is developed in

[Missing-Data Marginalisation](08-missing-data.md).

---

## 31. Noise-Weighted Historical Geometry

The preceding rank and kernel results describe the
geometry of the expected observation vectors.

Historical discrimination additionally depends on
the measurement noise.

Let the shared Gaussian covariance matrix be

```math
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2),
```

where

```math
\sigma_j>0.
```

### Definition 31.1 — Whitening Transformation

Define

```math
\Sigma^{-1/2}=\mathrm{diag}(\sigma_1^{-1},\ldots,\sigma_D^{-1}).
```

The noise-weighted signature transformation is

```math
L_\Sigma=\Sigma^{-1/2}A^\top.
```

### Theorem 31.1 — Whitening Preserves Structural Rank

The noise-weighted signature transformation satisfies

```math
\mathrm{rank}(L_\Sigma)=\mathrm{rank}(A).
```

Furthermore,

```math
\ker(L_\Sigma)=\ker(A^\top).
```

### Proof

Every measurement standard deviation is strictly positive.

Consequently, the whitening matrix is invertible.

Multiplication by an invertible matrix preserves rank.

Therefore,

```math
\mathrm{rank}(\Sigma^{-1/2}A^\top)=\mathrm{rank}(A^\top)=\mathrm{rank}(A).
```

For the kernel, suppose

```math
L_\Sigma v=0.
```

Then

```math
\Sigma^{-1/2}A^\top v=0.
```

Multiplying by the inverse whitening matrix,

```math
A^\top v=0.
```

Conversely, if the latter equality holds, then the
noise-weighted transformation also vanishes.

Hence,

```math
\ker(L_\Sigma)=\ker(A^\top).
```

**Q.E.D.**

### Definition 31.2 — Noise-Weighted Signature Gram Matrix

Define

```math
G_\Sigma=A\Sigma^{-1}A^\top.
```

### Theorem 31.2 — Positive Semidefiniteness

The noise-weighted Gram matrix is positive semidefinite:

```math
G_\Sigma\succeq0.
```

### Proof

For an arbitrary event-coordinate vector v,

```math
v^\top G_\Sigma v=v^\top A\Sigma^{-1}A^\top v.
```

Since

```math
\Sigma^{-1}=\Sigma^{-1/2}\Sigma^{-1/2},
```

we obtain

```math
v^\top G_\Sigma v=\|\Sigma^{-1/2}A^\top v\|_2^2.
```

The right-hand side is nonnegative.

The matrix is symmetric because the inverse covariance
matrix is symmetric.

Therefore,

```math
G_\Sigma\succeq0.
```

**Q.E.D.**

### Theorem 31.3 — Historical Mahalanobis Separation

For two candidate histories, define

```math
d_{ab}^2=(m_a-m_b)^\top\Sigma^{-1}(m_a-m_b).
```

Then

```math
d_{ab}^2=(w_a-w_b)^\top G_\Sigma(w_a-w_b).
```

**Equation (13).**

### Proof

The difference between historical mean vectors is

```math
m_a-m_b=A^\top(w_a-w_b).
```

Substituting into the Mahalanobis expression,

```math
d_{ab}^2=[A^\top(w_a-w_b)]^\top\Sigma^{-1}[A^\top(w_a-w_b)].
```

Using the transpose product identity,

```math
[A^\top(w_a-w_b)]^\top=(w_a-w_b)^\top A.
```

Therefore,

```math
d_{ab}^2=(w_a-w_b)^\top A\Sigma^{-1}A^\top(w_a-w_b).
```

Recognising the noise-weighted Gram matrix,

```math
d_{ab}^2=(w_a-w_b)^\top G_\Sigma(w_a-w_b).
```

**Q.E.D.**

### Corollary 31.1 — Zero Statistical Separation

Because the covariance matrix is positive definite,

```math
d_{ab}=0\iff m_a=m_b.
```

Equivalently,

```math
d_{ab}=0\iff w_a-w_b\in\ker(A^\top).
```

### Corollary 31.2 — Whitened Singular Value Representation

Let the positive singular values of the noise-weighted
signature transformation be ζ-i.

Then

```math
d_{ab}^2=\sum_{i=1}^{r}\zeta_i^2[v_i^\top(w_a-w_b)]^2,
```

where v-i are the corresponding right singular vectors.

This follows from the singular value norm identity
applied to the whitened historical displacement.

### Mathematical Interpretation

Structural equivalence is determined by the kernel of
the signature transformation.

Practical distinguishability additionally depends on
the size of observable historical differences relative
to the measurement noise.

A direction may be structurally observable but yield
only a small noise-standardised mean separation.

The relationship between Mahalanobis separation,
Gaussian likelihood overlap and theoretical classification
error is established in

[Practical Historical Distinguishability](10-distinguishability.md).

---

## 32. Local Fisher Information of the Forward Model

**Status: Derived mathematical extension; not an implemented
parameter-estimation function.**

Consider a differentiable parameterised expected observation

```math
m(\theta)\in\mathbb R^D.
```

Suppose

```math
X\mid\theta\sim\mathcal N_D(m(\theta),\Sigma),
```

where the covariance is fixed, known and positive definite.

Let the parameter Jacobian be

```math
J_\theta=\frac{\partial m(\theta)}{\partial\theta^\top}.
```

### Theorem 32.1 — Gaussian Fisher Information

Under this differentiable Gaussian mean model, the Fisher
information matrix for a single observation is

```math
\mathcal I(\theta)=J_\theta^\top\Sigma^{-1}J_\theta.
```

**Equation (14).**

### Proof

The logarithmic observation density is

```math
\ell(\theta;x)=-\frac{D}{2}\log(2\pi)-\frac{1}{2}\log|\Sigma|-\frac{1}{2}(x-m(\theta))^\top\Sigma^{-1}(x-m(\theta)).
```

The covariance is fixed with respect to θ.

Consequently, only the quadratic residual term contributes
to the parameter derivative.

Using the chain rule and symmetry of the inverse covariance,

```math
\nabla_\theta\ell(\theta;x)=J_\theta^\top\Sigma^{-1}(x-m(\theta)).
```

Define the score vector

```math
U(\theta;X)=\nabla_\theta\ell(\theta;X).
```

By the Gaussian mean assumption,

```math
\mathbb E[X-m(\theta)]=0.
```

Therefore,

```math
\mathbb E[U(\theta;X)]=0.
```

The Fisher information is the expected score outer product:

```math
\mathcal I(\theta)=\mathbb E[U(\theta;X)U(\theta;X)^\top].
```

Substituting the score representation,

```math
\mathcal I(\theta)=J_\theta^\top\Sigma^{-1}\mathbb E[(X-m(\theta))(X-m(\theta))^\top]\Sigma^{-1}J_\theta.
```

The residual covariance is

```math
\mathbb E[(X-m(\theta))(X-m(\theta))^\top]=\Sigma.
```

Therefore,

```math
\mathcal I(\theta)=J_\theta^\top\Sigma^{-1}\Sigma\Sigma^{-1}J_\theta.
```

Simplifying,

```math
\mathcal I(\theta)=J_\theta^\top\Sigma^{-1}J_\theta.
```

**Q.E.D.**

### Corollary 32.1 — Fisher Information Kernel

The Fisher information matrix satisfies

```math
\ker(\mathcal I(\theta))=\ker(J_\theta).
```

### Proof

For any parameter-direction vector v,

```math
v^\top\mathcal I(\theta)v=\|\Sigma^{-1/2}J_\theta v\|_2^2.
```

This expression vanishes if and only if

```math
J_\theta v=0,
```

because the whitening transformation is invertible.

If v belongs to the kernel of the Jacobian, direct
substitution also gives

```math
\mathcal I(\theta)v=0.
```

Conversely, if v belongs to the kernel of the Fisher
information matrix, its quadratic form vanishes, which
forces the Jacobian product to vanish.

Both kernel inclusions hold.

**Q.E.D.**

### Corollary 32.2 — Fisher Information Rank

By equality of kernels and rank-nullity,

```math
\mathrm{rank}(\mathcal I(\theta))=\mathrm{rank}(J_\theta).
```

Thus first-order unobservable parameter directions
correspond to singular Fisher information.

### Proposition 32.1 — Scalar Event-Age Information

Consider one event with known strength, signature and
strictly positive decay rate.

Its expected observation is

```math
m(t)=b+sae^{-\lambda t},
```

where a is now a signature column vector.

The Fisher information for the continuous age parameter is

```math
\mathcal I_t(t)=\lambda^2s^2e^{-2\lambda t}a^\top\Sigma^{-1}a.
```

### Proof

The age derivative is

```math
\frac{dm(t)}{dt}=-\lambda sae^{-\lambda t}.
```

By Theorem 32.1,

```math
\mathcal I_t(t)=\left(\frac{dm(t)}{dt}\right)^\top\Sigma^{-1}\left(\frac{dm(t)}{dt}\right).
```

Substituting the derivative,

```math
\mathcal I_t(t)=(-\lambda se^{-\lambda t}a)^\top\Sigma^{-1}(-\lambda se^{-\lambda t}a).
```

Collecting the scalar factors gives

```math
\mathcal I_t(t)=\lambda^2s^2e^{-2\lambda t}a^\top\Sigma^{-1}a.
```

**Q.E.D.**

### Corollary 32.3 — Asymptotic Loss of Local Age Information

For fixed finite strength and signature, fixed positive
decay rate and fixed positive-definite covariance,

```math
\lim_{t\to\infty}\mathcal I_t(t)=0.
```

### Proof

The sole time-dependent factor in the Fisher information
expression is

```math
e^{-2\lambda t}.
```

Since the decay rate is strictly positive,

```math
\lim_{t\to\infty}e^{-2\lambda t}=0.
```

The remaining factors are fixed and finite.

Therefore, the Fisher information tends to zero.

**Q.E.D.**

### Remark 32.1 — Scope of the Fisher Information Result

This analysis treats continuous forward-model parameters
as hypothetical unknown quantities under a differentiable
Gaussian mean model.

It is not the Fisher information of the marginal mixture
distribution obtained by treating the historical label
as unknown and summing over candidate histories.

Nor does it establish a general error bound for the finite
RBIA classification problem.

The current RBIA inference engine does not automatically
estimate continuous ages or other unknown model parameters.

The result nevertheless provides a mathematical explanation
of why sufficiently attenuated imprints may contain very
little information about small changes in historical age.

---

## 33. Complete Worked Matrix Example

Consider three candidate histories, two events and two
observable features.

```math
K=3,\qquad E=2,\qquad D=2.
```

Let the baseline vector be

```math
b=(10,5)^\top.
```

Let the event signature vectors be

```math
a_1=(4,-2)^\top
```

and

```math
a_2=(-2,6)^\top.
```

The corresponding signature matrix has rows:

| Event | Feature 1 | Feature 2 |
|---|---:|---:|
| Event 1 | 4 | −2 |
| Event 2 | −2 | 6 |

Let the decay parameters satisfy

```math
\lambda_1=\log2,\qquad\lambda_2=0.
```

Use the candidate configurations introduced in the
multi-event forward-operator proof.

| History | Strength 1 | Strength 2 | Age 1 | Age 2 |
|---|---:|---:|---:|---:|
| H₁ | 0 | 0 | 0 | 0 |
| H₂ | 1 | 1 | 1 | 3 |
| H₃ | 2 | 0.5 | 2 | 0 |

### 33.1 — Attenuated-Strength Construction

The resulting attenuated-strength vectors are

```math
w_1=(0,0)^\top,
```

```math
w_2=(1/2,1)^\top,
```

and

```math
w_3=(1/2,1/2)^\top.
```

Thus W has the following entries:

| History | Attenuated strength 1 | Attenuated strength 2 |
|---|---:|---:|
| H₁ | 0 | 0 |
| H₂ | 0.5 | 1 |
| H₃ | 0.5 | 0.5 |

### 33.2 — Historical Mean Construction

Using

```math
m_h=b+A^\top w_h,
```

the resulting mean vectors are

```math
m_1=(10,5)^\top,
```

```math
m_2=(10,10)^\top,
```

and

```math
m_3=(11,7)^\top.
```

The baseline-subtracted vectors are

```math
v_1=(0,0)^\top,
```

```math
v_2=(0,5)^\top,
```

and

```math
v_3=(1,2)^\top.
```

### 33.3 — Signature Rank

The determinant of the square signature matrix is

```math
\det(A)=4\cdot6-(-2)(-2).
```

Simplifying,

```math
\det(A)=24-4=20.
```

Since the determinant is nonzero,

```math
\mathrm{rank}(A)=2.
```

Therefore,

```math
\ker(A^\top)=\{0\}.
```

The unrestricted attenuated-strength mapping is injective
when both observable features are available.

### 33.4 — Removal of the Second Observable Feature

Suppose only the first feature is observed:

```math
O=\{1\}.
```

The observed signature transformation acts as

```math
A_O^\top w=4w_1-2w_2.
```

The kernel is determined by

```math
4v_1-2v_2=0.
```

Rearranging,

```math
v_2=2v_1.
```

Consequently,

```math
\ker(A_O^\top)=\{c(1,2)^\top:c\in\mathbb R\}.
```

Its dimension is one.

The difference between the attenuated-strength vectors
of the first and second histories is

```math
w_2-w_1=(1/2,1)^\top.
```

This can be written as

```math
w_2-w_1=\frac{1}{2}(1,2)^\top.
```

Therefore,

```math
w_2-w_1\in\ker(A_O^\top).
```

By the projected equivalence theorem,

```math
m_{1,O}=m_{2,O}=10.
```

The first and second histories become observationally
equivalent when the second feature is unavailable.

### 33.5 — History-Specific Age Sensitivity

Consider the second candidate history.

Its first event has

```math
s_{21}=1,\qquad t_{21}=1,\qquad\lambda_1=\log2.
```

The attenuated strength is

```math
w_{21}=\frac{1}{2}.
```

The first-event age derivative is

```math
\frac{\partial m_2}{\partial t_{21}}=-\lambda_1w_{21}a_1.
```

Substitution gives

```math
\frac{\partial m_2}{\partial t_{21}}=-\frac{\log2}{2}(4,-2)^\top.
```

Therefore,

```math
\frac{\partial m_2}{\partial t_{21}}=(-2\log2,\log2)^\top.
```

The second event has zero decay rate.

Consequently,

```math
\frac{\partial m_2}{\partial t_{22}}=0.
```

The first event is age-sensitive.

The second event is persistent and independent of age.

### 33.6 — Mathematical Interpretation

This example illustrates several distinct properties:

- The full signature transformation is injective.
- Missing measurements introduce a nontrivial kernel.
- Previously distinguishable histories become equivalent.
- Individual age parameters can possess different
  observable sensitivities.
- Persistent events retain their contributions but
  contain no direct age information through decay.

The example is an exact synthetic mathematical construction.

It is not an empirical validation of the forward model.

---

## 34. Summary of Principal Mathematical Results

| Property | Mathematical consequence |
|---|---|
| Forward factorisation | Separates baseline, attenuated strengths and signatures |
| Baseline-subtracted rank | Cannot exceed the minimum of K, E and D |
| Centred rank | Cannot exceed the minimum of K − 1, E and D |
| Affine geometry | Historical means lie in the baseline-translated signature subspace |
| Kernel equivalence | Equal means correspond to strength differences in the signature kernel |
| Rank-nullity | Invisible event-coordinate dimensions equal E minus the signature rank |
| Full row rank | Guarantees injectivity of the unrestricted attenuated-strength mapping |
| Gram matrix | Symmetric and positive semidefinite |
| Small positive singular values | May produce poorly conditioned linear inversion |
| Pseudoinverse | Gives the unrestricted minimum-norm solution for an exact feasible displacement |
| Strength Jacobian | Signature transformation scaled by attenuation |
| Age Jacobian | Signature transformation scaled by negative decay and remaining strength |
| Complete differential | Describes simultaneous first-order parameter perturbations |
| Strength-age symmetry | Distinct strengths and ages can generate identical imprints |
| Missing-feature projection | May enlarge the signature kernel |
| Whitening | Preserves structural rank and kernel while changing the metric |
| Fisher information | Describes local parameter sensitivity under a specified Gaussian mean model |
| Exponential age attenuation | Local Fisher information about age vanishes asymptotically |

These mathematical results are conditional on the
explicitly specified model assumptions.

---

## 35. Relationship to RBIA v0.1.3

The exponential forward operator is implemented by

`exponential_means`.

The finite Bayesian inverse is implemented by

`ImprintModel`.

The mathematical factorisation

```math
M=\mathbf 1_Kb^\top+[S\odot\exp(-T\Lambda)]A
```

describes the intended exact exponential forward law.

The computational implementation uses adaptive
high-precision decimal arithmetic to evaluate the
historical mean coordinates before converting them
to binary64.

The implementation currently provides:

- Construction of exponential historical means.
- Multiple event signatures.
- Candidate-specific event strengths.
- Candidate-specific event ages.
- Event-specific or shared scalar decay rates.
- Direct specification of historical mean matrices.
- Finite Bayesian posterior inference.
- Missing-feature marginalisation.
- Exact observational equivalence diagnostics.
- Prior sensitivity diagnostics.

The additional mathematical analysis developed here
does not imply the existence of public API functions
for:

- Singular value analysis of historical signatures.
- Pseudoinverse-based historical reconstruction.
- Automatic Jacobian or Hessian evaluation.
- Gradient-based parameter calibration.
- Continuous historical parameter estimation.
- Fisher information calculation.
- Automatic parameter uncertainty propagation.
- Numerical conditioning diagnostics.

Those quantities can be investigated mathematically
or through external numerical analysis.

They are potential foundations for future extensions.

Relevant source and verification files:

- [Exponential forward construction](../../src/rbia/models.py)
- [Historical inference implementation](../../src/rbia/inference.py)
- [Identifiability diagnostics](../../src/rbia/diagnostics.py)
- [Numerical input validation](../../src/rbia/_validation.py)
- [Forward-model tests](../../tests/test_models.py)
- [Diagnostic tests](../../tests/test_diagnostics.py)

The existing computational tests verify selected
implementation properties.

They do not independently certify every mathematical
derivation in this document.

---

## 36. Mathematical Limitations

The matrix and differential analysis does not establish:

- Universal validity of exponential physical dynamics.
- Independent recoverability of every modelled event.
- Separate identifiability of unknown strengths and ages.
- Separate identifiability of unknown signatures and strengths.
- Reliable recovery merely because signature rank is full.
- Robustness to arbitrary covariance misspecification.
- Stability under unrestricted parameter perturbations.
- Universal empirical calibration.
- Correctly rounded finite-precision results.
- Superiority over alternative statistical models.

In particular, a full-rank signature transformation
establishes uniqueness of unrestricted attenuated strengths
from exact expected observations.

It does not guarantee reliable recovery from noisy
measurements.

Likewise, a well-defined Bayesian posterior does not
guarantee that the candidate histories correspond to
the actual historical process.

Mathematical well-posedness, structural identifiability,
numerical conditioning and empirical reliability are
distinct properties.

---

## 37. Conclusion

The complete exponential forward model admits the
matrix factorisation

```math
M=\mathbf 1_Kb^\top+WA,
```

where

```math
W=S\odot\exp(-T\Lambda).
```

Its baseline-subtracted rank satisfies

```math
\mathrm{rank}(M-\mathbf 1_Kb^\top)\leq\min(K,E,D).
```

Its structural historical equivalence condition is

```math
m_a=m_b\iff w_a-w_b\in\ker(A^\top).
```

Under incomplete observations, the equivalence condition
becomes

```math
m_{a,O}=m_{b,O}\iff w_a-w_b\in\ker(A_O^\top).
```

The complete first-order forward differential is

```math
dM=\mathbf 1_K(db)^\top+[G\odot dS-W\odot(dT\Lambda+T\,d\Lambda)]A+W\,dA.
```

The noise-weighted historical separation satisfies

```math
d_{ab}^2=(w_a-w_b)^\top A\Sigma^{-1}A^\top(w_a-w_b).
```

For a hypothetical differentiable Gaussian parameter
model, the local Fisher information is

```math
\mathcal I(\theta)=J_\theta^\top\Sigma^{-1}J_\theta.
```

Together, these results establish the fundamental
linear-algebraic and differential geometry of the
RBIA exponential forward operator.

They explain how historical event signatures constrain
the space of observable measurements, how exact
ambiguities arise through null spaces, how measurement
removal reduces observable directions and how parameter
sensitivity depends on the underlying exponential dynamics.

The derived results also establish why structural
identifiability alone is insufficient to guarantee
reliable historical recovery.

The next mathematical document introduces the Gaussian
observation model, converting the deterministic expected
observations established here into conditional probability
distributions over measurable data.

---

## Mathematical References

The following established mathematical subjects provide
the theoretical basis for the derivations in this document:

- Finite-dimensional linear algebra.
- Matrix factorisation and rank-nullity theory.
- Singular value decomposition.
- Moore-Penrose pseudoinverse theory.
- Multivariate differential calculus.
- Fréchet differentiability.
- The inverse function theorem.
- The constant rank theorem.
- Matrix norm inequalities.
- Gaussian likelihood theory.
- Fisher information.

Suggested mathematical references:

- Gilbert Strang, Introduction to Linear Algebra.
- Gene H. Golub and Charles F. Van Loan, Matrix Computations.
- Roger A. Horn and Charles R. Johnson, Matrix Analysis.
- Walter Rudin, Principles of Mathematical Analysis.
- Stephen Boyd and Lieven Vandenberghe, Convex Optimization.
- George Casella and Roger L. Berger, Statistical Inference.

The specialised application of these established mathematical
results to the RBIA forward model is presented for theoretical
clarity, not as a claim of independent mathematical novelty.

---

## Navigation

- [Return to Mathematical Foundations — Section 4](../theory.md#4-matrix-factorisation-and-differential-sensitivity)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 03 — Multi-Event Forward Operator](03-forward-operator.md)
- [Next: 05 — Gaussian Observation Model](05-gaussian-likelihood.md)
