
# 16 — Mathematical Invariance and Computational Complexity

**Reverse Bayesian Imprinting Analysis (RBIA)**  
**Mathematical Proof Library — Version 0.1.3**

- [Mathematical foundations — Section 16](../theory.md#16-mathematical-invariance-and-computational-complexity)
- [Mathematical proof index](README.md)
- [Previous: Finite-precision numerical analysis](15-numerical-analysis.md)
- [Next: Mathematical extensions](17-extensions.md)

---

## 1. Purpose and Mathematical Scope

Reverse Bayesian Imprinting Analysis defines a finite Bayesian inverse problem in which historical hypotheses are evaluated through their expected observable imprints.

A mathematically coherent inference framework should preserve its conclusions when the same underlying problem is expressed using equivalent coordinate systems, historical orderings or computational partitions.

Its implementation must also distinguish mathematical correctness from computational feasibility.

This document establishes:

- Feature permutation invariance.
- Historical permutation equivariance.
- Observation permutation equivariance.
- Observation batching invariance.
- Independence of unrelated observation rows.
- Invariance under consistent measurement-unit transformations.
- Invariance under measurement-coordinate translations.
- Gaussian density transformation laws.
- Time and decay-rate scaling invariance.
- Event signature and strength scaling.
- Event permutation invariance.
- Prior weight scaling invariance.
- Information-theoretic invariance.
- Equivalence-class invariance.
- Ordinary inference operation counts.
- Supported-history complexity.
- Working-memory requirements.
- Full posterior output complexity.
- Streaming and memory-mapped inference.
- Model construction complexity.
- Forward operator complexity.
- Adaptive Decimal computation costs.
- Exact rational arithmetic bit complexity.
- Diagnostic computation complexity.
- Generative simulation complexity.
- Combinatorial historical candidate growth.
- Exact support reduction.
- Approximate candidate truncation bounds.
- Parallelisation opportunities.
- Computational and numerical limitations.

The mathematical invariance results concern exact arithmetic unless explicitly stated otherwise.

The computational analysis corresponds to the implementation of RBIA v0.1.3.

Theoretical optimisation opportunities are distinguished from functionality actually implemented in that version.

---

## 2. Mathematical Notation

| Symbol | Definition |
|---|---|
| K | Total number of candidate historical hypotheses |
| D | Number of observable features |
| E | Number of potential historical events |
| N | Number of independent observed entities |
| B | Requested maximum observation batch size |
| b | Actual size of an individual batch |
| L | Number of observation batches or event states, as specified |
| Hₕ | Candidate historical hypothesis h |
| Sπ | Positive historical prior support |
| s | Number of positively supported histories |
| Oᵢ | Available-feature set for observation i |
| Oᵢ′ | Available informative-feature set for observation i |
| dᵢ | Number of available informative features |
| X | Observation matrix of shape N by D |
| M | Candidate mean matrix of shape K by D |
| xᵢ | Observation vector for entity i |
| mₕ | Expected observation vector under history h |
| σ | Measurement standard deviation vector |
| Σ | Shared measurement covariance matrix |
| π | Historical prior probability vector |
| pᵢ | Posterior distribution for entity i |
| Π | Complete posterior probability matrix |
| P | Feature permutation matrix |
| Q | Historical permutation matrix |
| R | Observation permutation matrix |
| U | Event permutation matrix |
| C | Diagonal measurement scaling matrix |
| W | Effective historical event weight matrix |
| A | Event signature matrix |
| S | Event strength matrix |
| T | Event age matrix |
| Λ | Diagonal decay-rate matrix |
| F | Largest finite positive binary64 number |
| η | Smallest positive binary64 subnormal number |
| Pdec | Decimal working precision |
| Rf | Number of observations requiring rational fallback |
| K₀ | Number of retained candidate histories |
| TV | Total variation distance |

All mathematical indices use one-based notation unless otherwise specified.

The Python implementation uses zero-based array indexing.

Observation vectors and historical mean vectors are treated as column vectors in individual mathematical expressions.

The observation matrix and candidate mean matrix store their transposes as rows.

Consequently,

$$
X\in\mathbb R^{N\times D},\qquad M\in\mathbb R^{K\times D}.
$$

The complete posterior matrix has shape

$$
\Pi\in\mathbb R^{N\times K}.
$$

Missing observations are represented in software using NaN and interpreted mathematically through explicit observation masks.

---

## 3. Fundamental Assumptions

### Assumption 3.1 — Finite Historical Space

The candidate historical space is finite and nonempty:

$$
\mathcal H=\{H_1,\ldots,H_K\},\qquad K\geq1.
$$

### Assumption 3.2 — Valid Prior

The historical prior satisfies

$$
\pi_h\geq0,\qquad\sum_{h=1}^{K}\pi_h=1.
$$

The positive prior support is

$$
S_\pi=\{h:\pi_h>0\}.
$$

Its cardinality satisfies

$$
1\leq s=|S_\pi|\leq K.
$$

### Assumption 3.3 — Shared Gaussian Covariance

Every history uses the same measurement covariance matrix:

$$
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_D^2),
$$

where

$$
\sigma_j>0.
$$

Consequently, Sigma is positive definite.

### Assumption 3.4 — Row-Wise Inference

Each observation row represents an independently evaluated entity with its own latent historical hypothesis.

The model parameters remain fixed during inference.

No observation row automatically updates the prior or expected means used for another observation row.

### Assumption 3.5 — Consistent Transformations

Whenever a feature, historical candidate or event is reordered or rescaled, all corresponding model quantities must undergo the appropriate consistent transformation.

Changing only one component generally changes the mathematical inference problem.

### Assumption 3.6 — Computational Cost Model

Ordinary complexity estimates initially use the standard fixed-width arithmetic model.

Elementary binary64 operations are assigned constant computational cost.

Array-element access and storage are also assigned constant cost.

Exact rational arithmetic and high-precision Decimal arithmetic are analysed separately because their costs depend on arithmetic precision and operand size.

### Assumption 3.7 — Valid Input Container

Working-memory bounds for batched inference assume an existing supported numeric array unless otherwise stated.

Additional materialisation and validation costs for other input containers are accounted for separately.

---

## 4. The Historical Bayesian Inverse Operator

For observation i, define its available-feature set by

$$
O_i\subseteq\{1,\ldots,D\}.
$$

The squared standardised distance to history h is

$$
q_{ih}=\sum_{j\in O_i}\left(\frac{x_{ij}-m_{hj}}{\sigma_j}\right)^2.
$$

The reduced Gaussian log-likelihood is

$$
\ell_{ih}=-\frac12q_{ih}.
$$

The posterior probability is

$$
p_{ih}=\frac{\pi_h\exp(-q_{ih}/2)}{\sum_{g=1}^{K}\pi_g\exp(-q_{ig}/2)}.
$$

**Equation (1).**

Let the single-observation inverse operator be denoted by

$$
\mathcal B_{M,\sigma,\pi}(x,O).
$$

Its value is a historical probability vector.

For an observation matrix X, define the complete inverse operator row by row:

$$
\mathcal B_{M,\sigma,\pi}(X)=\Pi.
$$

The i-th row of Pi is

$$
\Pi_{i,:}=p_i^\top.
$$

All the invariance and complexity results below concern this operator and its associated forward construction.

---

## 5. Invariance and Equivariance

The mathematical terms invariance and equivariance describe related but distinct properties.

### Definition 5.1 — Invariance

An operator is invariant under a transformation G when

$$
\mathcal B(Gx)=\mathcal B(x).
$$

The transformation changes the input representation without changing the output.

### Definition 5.2 — Equivariance

An operator is equivariant under compatible input and output transformations when

$$
\mathcal B(Gx)=G'\mathcal B(x).
$$

The output transforms predictably in correspondence with the input transformation.

### RBIA Examples

A consistent permutation of measurement features leaves the historical probability vector unchanged.

This is feature permutation invariance.

A consistent permutation of historical candidates permutes the historical probability vector in the same manner.

This is historical permutation equivariance.

A consistent permutation of observation rows permutes the posterior rows in the same manner.

This is observation permutation equivariance.

These distinctions prevent historical labels, feature coordinates and observation identities from being conflated.

---

## 6. Permutation Matrix Properties

A permutation matrix P is a square matrix containing exactly one entry equal to one in every row and every column, with all other entries equal to zero.

### Theorem 6.1 — Orthogonality of Permutation Matrices

Every permutation matrix satisfies

$$
P^\top P=PP^\top=I.
$$

### Proof

The columns of P are distinct standard basis vectors.

Every column has Euclidean norm one.

Distinct columns have inner product zero.

Therefore, their Gram matrix is the identity:

$$
P^\top P=I.
$$

Since P is square, it follows that

$$
P^{-1}=P^\top.
$$

Consequently,

$$
PP^\top=I.
$$

**Q.E.D.**

### Corollary 6.1 — Euclidean Norm Preservation

For every compatible vector v,

$$
\|Pv\|_2=\|v\|_2.
$$

### Proof

$$
\|Pv\|_2^2=v^\top P^\top Pv.
$$

Using orthogonality,

$$
\|Pv\|_2^2=v^\top v=\|v\|_2^2.
$$

Taking nonnegative square roots establishes the result.

**Q.E.D.**

### Corollary 6.2 — Sum Preservation

For every compatible vector v,

$$
\mathbf{1}^\top Pv=\mathbf{1}^\top v.
$$

A permutation changes the ordering of coordinates but not their sum.

---

## 7. Feature Permutation Invariance

Let P be a D-by-D feature permutation matrix.

Transform the observation and historical means consistently:

$$
x'=Px,
$$

$$
m_h'=Pm_h.
$$

Transform the covariance by

$$
\Sigma'=P\Sigma P^\top.
$$

For diagonal covariance, this is equivalent to permuting the measurement standard deviations:

$$
\sigma'=P\sigma.
$$

### Theorem 7.1 — Mahalanobis Distance Invariance

$$
(x'-m_h')^\top(\Sigma')^{-1}(x'-m_h')=(x-m_h)^\top\Sigma^{-1}(x-m_h).
$$

**Equation (2).**

### Proof

The transformed residual is

$$
x'-m_h'=P(x-m_h).
$$

Because P is orthogonal,

$$
(\Sigma')^{-1}=(P\Sigma P^\top)^{-1}=P\Sigma^{-1}P^\top.
$$

Substitute into the transformed quadratic expression:

$$
(x'-m_h')^\top(\Sigma')^{-1}(x'-m_h')=(x-m_h)^\top P^\top P\Sigma^{-1}P^\top P(x-m_h).
$$

Using

$$
P^\top P=I,
$$

the expression simplifies to

$$
(x-m_h)^\top\Sigma^{-1}(x-m_h).
$$

**Q.E.D.**

### Theorem 7.2 — Gaussian Density Invariance Under Permutation

$$
L_h'(Px)=L_h(x).
$$

### Proof

The Gaussian density depends on its covariance determinant and Mahalanobis quadratic form.

By Theorem 7.1, the quadratic form is unchanged.

Furthermore,

$$
\det(P\Sigma P^\top)=\det(P)^2\det(\Sigma).
$$

Every permutation matrix has determinant either positive one or negative one.

Therefore,

$$
\det(P)^2=1.
$$

Consequently,

$$
\det(\Sigma')=\det(\Sigma).
$$

Both the Gaussian normalisation factor and exponent are preserved.

Thus the conditional density is unchanged under the corresponding feature permutation.

**Q.E.D.**

### Theorem 7.3 — Historical Posterior Invariance

Under consistent feature permutation,

$$
p_h'=p_h
$$

for every historical hypothesis.

### Proof

Every conditional likelihood remains unchanged.

The historical prior is also unchanged.

Therefore, every numerator and the common denominator in Bayes' theorem remain unchanged.

Consequently,

$$
p_h'=\frac{\pi_hL_h'}{\sum_g\pi_gL_g'}=\frac{\pi_hL_h}{\sum_g\pi_gL_g}=p_h.
$$

**Q.E.D.**

### Matrix Representation

Since historical means are stored as rows,

$$
M'=MP^\top.
$$

Likewise, the transformed observation matrix is

$$
X'=XP^\top.
$$

Therefore,

$$
\mathcal B_{MP^\top,P\sigma,\pi}(XP^\top)=\mathcal B_{M,\sigma,\pi}(X).
$$

**Equation (3).**

---

## 8. Feature Permutation With Missing Observations

Let O be the available-feature set before permutation.

Let a permutation of the feature indices be denoted by rho.

The corresponding transformed available-feature set is

$$
O'=\{\rho(j):j\in O\}.
$$

### Theorem 8.1 — Masked Feature Permutation Invariance

When observations, candidate means, measurement standard deviations and observation masks are consistently permuted,

$$
q_h'=q_h.
$$

### Proof

The transformed squared distance is

$$
q_h'=\sum_{j'\in O'}\left(\frac{x'_{j'}-m'_{hj'}}{\sigma'_{j'}}\right)^2.
$$

Every transformed observed index has a unique original index j satisfying

$$
j'=\rho(j).
$$

By consistent permutation,

$$
x'_{\rho(j)}=x_j,
$$

$$
m'_{h,\rho(j)}=m_{hj},
$$

and

$$
\sigma'_{\rho(j)}=\sigma_j.
$$

Substitution gives

$$
q_h'=\sum_{j\in O}\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2=q_h.
$$

**Q.E.D.**

### Corollary 8.1 — Posterior Preservation With Missingness

$$
p_h'=p_h.
$$

### Boundary Case

When every feature is missing, both original and transformed likelihood products are empty products.

Their values are one.

Consequently, both posteriors equal the prior.

### Implementation Interpretation

Permuting the columns of an observation array also permutes the locations of its NaN values.

The candidate mean columns and measurement noise vector must be permuted identically.

Permuting only the observations would generally compare measurements against incorrect historical feature coordinates.

---

## 9. Historical Permutation Equivariance

Let Q be a K-by-K permutation matrix acting on candidate histories.

Define the transformed historical mean matrix by

$$
M'=QM.
$$

Define the transformed prior by

$$
\pi'=Q\pi.
$$

Historical labels must be reordered consistently.

### Theorem 9.1 — Likelihood Equivariance

Let

$$
L(x)=(L_1(x),\ldots,L_K(x))^\top.
$$

Then the transformed likelihood vector is

$$
L'(x)=QL(x).
$$

### Proof

A historical permutation replaces each candidate position with another candidate position.

The conditional observation model associated with each historical identity remains unchanged.

Consequently, the likelihood coordinates undergo precisely the same permutation as the candidate mean rows.

**Q.E.D.**

### Theorem 9.2 — Posterior Equivariance

Under consistent historical permutation,

$$
p'=Qp.
$$

**Equation (4).**

### Proof

Using the elementwise product notation,

$$
p=\frac{\pi\odot L}{\mathbf{1}^\top(\pi\odot L)}.
$$

A permutation commutes with consistently reordered elementwise multiplication:

$$
(Q\pi)\odot(QL)=Q(\pi\odot L).
$$

The transformed denominator is therefore

$$
\mathbf{1}^\top Q(\pi\odot L).
$$

Since permutation preserves the sum of coordinates,

$$
\mathbf{1}^\top Q(\pi\odot L)=\mathbf{1}^\top(\pi\odot L).
$$

Consequently,

$$
p'=\frac{Q(\pi\odot L)}{\mathbf{1}^\top(\pi\odot L)}.
$$

Extracting the linear permutation operation gives

$$
p'=Qp.
$$

**Q.E.D.**

### Corollary 9.1 — Complete Posterior Matrix Transformation

For N observations,

$$
\Pi'=\Pi Q^\top.
$$

Equivalently,

$$
\mathcal B_{QM,\sigma,Q\pi}(X)=\mathcal B_{M,\sigma,\pi}(X)Q^\top.
$$

### Corollary 9.2 — Support Transformation

If a history originally has zero prior probability, its reordered coordinate also has zero prior probability.

Its exact posterior remains zero.

### Corollary 9.3 — Historical Ranking Preservation

The ordering of probabilities associated with historical identities remains unchanged.

Only their storage positions change.

### Remark 9.1 — Tie-Breaking

The mathematical MAP set transforms equivariantly.

A numerical decision procedure that resolves equal probabilities by selecting the first array position may select a different historical identity after reordering.

Permutation equivariance of the probability distribution does not automatically establish permutation invariance of an index-based tie-breaking rule.

---

## 10. Observation Permutation Equivariance

Let R be an N-by-N permutation matrix acting on observation rows.

Define the reordered observation matrix by

$$
X'=RX.
$$

### Theorem 10.1 — Observation Permutation Equivariance

$$
\mathcal B_{M,\sigma,\pi}(RX)=R\mathcal B_{M,\sigma,\pi}(X).
$$

**Equation (5).**

### Proof

The posterior for observation i depends only on:

- Its available measurements.
- Its observation mask.
- The fixed candidate means.
- The fixed measurement noise.
- The fixed historical prior.

Reordering the observation rows changes their positions but not their individual Bayesian inference problems.

Therefore, the posterior rows undergo the same permutation as the observation rows.

Consequently,

$$
\Pi'=R\Pi.
$$

**Q.E.D.**

### Corollary 10.1 — Observation Duplication

If an observation row is duplicated, the corresponding exact posterior row is duplicated.

The posterior probabilities of other rows remain unchanged.

### Corollary 10.2 — Observation Removal

Removing an unrelated observation row does not change the exact posterior of any retained observation.

### Mathematical Interpretation

RBIA's ordinary inference operator does not estimate shared parameters across observation rows.

Its inference is row-wise.

This is distinct from hierarchical Bayesian inference, empirical Bayes estimation or repeated measurements of one shared history.

---

## 11. Combined Permutation Identity

Let P, Q and R denote consistent feature, historical and observation permutations respectively.

Define

$$
X'=RXP^\top,
$$

$$
M'=QMP^\top,
$$

$$
\sigma'=P\sigma,
$$

and

$$
\pi'=Q\pi.
$$

### Theorem 11.1 — Combined Invariance and Equivariance

$$
\mathcal B_{QMP^\top,P\sigma,Q\pi}(RXP^\top)=R\mathcal B_{M,\sigma,\pi}(X)Q^\top.
$$

**Equation (6).**

### Proof

Feature permutation preserves every historical probability.

Historical permutation changes the output column ordering by multiplication with Q transpose.

Observation permutation changes the output row ordering by multiplication with R.

These transformations act on compatible independent axes of the inference problem.

Applying Theorems 7.3, 9.2 and 10.1 establishes the combined identity.

**Q.E.D.**

### Mathematical Interpretation

Neither the ordering of features, nor the ordering of candidate histories, nor the ordering of independent entities determines the underlying Bayesian probability assignment.

Only the correspondence between the mathematical quantities matters.

---

## 12. Observation Batch Decomposition

Suppose the observation matrix is partitioned into L row blocks:

$$
X=\mathrm{concat}_{\mathrm{rows}}(X^{(1)},\ldots,X^{(L)}).
$$

Let the number of rows in batch l be

$$
b_l.
$$

Assume

$$
\sum_{l=1}^{L}b_l=N.
$$

### Theorem 12.1 — Exact Batch Decomposition

$$
\mathcal B(X)=\mathrm{concat}_{\mathrm{rows}}(\mathcal B(X^{(1)}),\ldots,\mathcal B(X^{(L)})).
$$

**Equation (7).**

Here the fixed model parameters have been omitted from the operator notation for readability.

### Proof

Consider any original observation row x-i.

It belongs to exactly one batch in the partition.

Its posterior is determined by the fixed-model formula in Equation (1).

That formula contains no observation from any other row.

Consequently, calculating its posterior as part of the complete observation matrix or as part of its individual batch gives the same exact mathematical result.

This holds for every observation row.

Vertically concatenating the batch outputs in their original order therefore reconstructs the complete posterior matrix.

**Q.E.D.**

### Corollary 12.1 — Batch Size Invariance

For any two valid positive batch sizes B-one and B-two,

$$
\mathcal B_{B_1}(X)=\mathcal B_{B_2}(X)
$$

in exact arithmetic.

The batch size affects the computational evaluation procedure, not the underlying historical probability model.

### Corollary 12.2 — Single-Observation Batching

A batch size of one evaluates every observation independently.

The concatenated mathematical output equals the output of any larger valid batch size.

### Corollary 12.3 — Empty Observation Matrix

For

$$
X\in\mathbb R^{0\times D},
$$

the corresponding posterior matrix has shape

$$
\mathcal B(X)\in\mathbb R^{0\times K}.
$$

No historical posterior rows need to be evaluated.

### Remark 12.1 — Successful Evaluation

The batch equivalence theorem concerns valid observations and successful mathematical evaluation.

The iterator may return earlier valid batches before encountering an invalid later batch.

Consequently, failure timing can depend on batch partitioning even though successful exact posterior calculations are invariant.

---

## 13. Number of Observation Batches

Let N be the number of observations and B a positive integer maximum batch size.

### Theorem 13.1 — Batch Count

For positive N, the required number of batches is

$$
L=\left\lceil\frac NB\right\rceil.
$$

**Equation (8).**

### Proof

Write N using integer division:

$$
N=qB+r,
$$

where

$$
0\leq r<B.
$$

There are q complete batches.

If r equals zero, no additional batch is required.

Otherwise, one final incomplete batch contains the remaining r observations.

This is exactly the ceiling of N divided by B.

**Q.E.D.**

### Corollary 13.1 — Final Batch Size

For positive N,

$$
b_L=N-B(L-1).
$$

The final batch satisfies

$$
1\leq b_L\leq B.
$$

### Corollary 13.2 — Total Processed Rows

$$
\sum_{l=1}^{L}b_l=N.
$$

### Boundary Case

If N equals zero, the batch iterator contains no observation batches.

### Example

For

$$
N=10000,\qquad B=4096,
$$

we obtain

$$
L=\left\lceil\frac{10000}{4096}\right\rceil=3.
$$

The batch sizes are 4096, 4096 and 1808.

The complete posterior matrix is identical in exact arithmetic to that obtained using a single batch of 10,000 observations.

---

## 14. Measurement Translation Invariance

Let a be a fixed vector of feature-specific offsets.

Transform observations and means by

$$
x'=x+a,
$$

$$
m_h'=m_h+a.
$$

Leave the measurement covariance and historical prior unchanged.

### Theorem 14.1 — Residual Translation Invariance

$$
x'-m_h'=x-m_h.
$$

### Proof

$$
x'-m_h'=(x+a)-(m_h+a)=x-m_h.
$$

**Q.E.D.**

### Corollary 14.1 — Mahalanobis Distance Preservation

$$
(x'-m_h')^\top\Sigma^{-1}(x'-m_h')=(x-m_h)^\top\Sigma^{-1}(x-m_h).
$$

### Corollary 14.2 — Posterior Translation Invariance

$$
p_h'=p_h.
$$

### Mathematical Interpretation

Changing the reference origin of a feature does not change historical inference when both measurements and candidate expectations undergo the same translation.

### Examples

Consistent translations may arise from:

- Changing a reference baseline.
- Changing an additive measurement zero.
- Subtracting a common feature-specific reference value.
- Expressing temperature using a different additive origin.

### Numerical Limitation

A sufficiently large numerical translation can destroy distinctions through floating-point rounding.

For example, the distinct values zero and one may become indistinguishable after adding a very large common represented offset.

The exact translation theorem does not guarantee that transformed binary64 inputs preserve their original differences.

---

## 15. Measurement-Unit Scaling Invariance

Let

$$
C=\mathrm{diag}(c_1,\ldots,c_D),
$$

where every scaling coefficient is nonzero.

Transform the observations and means by

$$
x'=Cx,
$$

$$
m_h'=Cm_h.
$$

Transform the covariance by

$$
\Sigma'=C\Sigma C^\top.
$$

For diagonal shared covariance, the corresponding measurement standard deviations are

$$
\sigma_j'=|c_j|\sigma_j.
$$

### Theorem 15.1 — Standardised Residual Magnitude Preservation

For every feature,

$$
\left(\frac{x_j'-m_{hj}'}{\sigma_j'}\right)^2=\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
$$

### Proof

By construction,

$$
x_j'-m_{hj}'=c_j(x_j-m_{hj}).
$$

Therefore,

$$
\frac{x_j'-m_{hj}'}{\sigma_j'}=\frac{c_j(x_j-m_{hj})}{|c_j|\sigma_j}.
$$

The factor c-j divided by its magnitude equals either positive one or negative one.

Squaring removes this sign.

Consequently,

$$
\left(\frac{x_j'-m_{hj}'}{\sigma_j'}\right)^2=\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
$$

**Q.E.D.**

### Theorem 15.2 — Historical Posterior Scaling Invariance

Under consistent feature scaling,

$$
p_h'=p_h.
$$

**Equation (9).**

### Proof

By Theorem 15.1, every observed squared standardised residual is unchanged.

Hence,

$$
q_h'=q_h.
$$

The prior is unchanged.

Substitution into Equation (1) proves posterior equality.

**Q.E.D.**

### Corollary 15.1 — Feature Sign Reversal

Taking

$$
c_j=-1
$$

for selected features reverses their signs without changing historical inference, provided the observations and candidate means are both transformed.

The corresponding standard deviations remain positive and unchanged.

### Corollary 15.2 — Measurement Unit Conversion

Converting measurements from one consistent linear unit system into another leaves the exact posterior unchanged when the measurement standard deviations are converted as well.

### Remark 15.1 — Incorrect Noise Transformation

Scaling the observations and historical means without correspondingly scaling the measurement noise generally changes the likelihood geometry.

It can therefore change historical posterior probabilities.

---

## 16. General Diagonal Affine Measurement Transformations

Consider the transformation

$$
x'=Cx+a,
$$

where C is an invertible diagonal matrix and a is a fixed translation vector.

The candidate means transform as

$$
m_h'=Cm_h+a.
$$

The shared covariance transforms as

$$
\Sigma'=C\Sigma C^\top.
$$

### Theorem 16.1 — Affine Mahalanobis Invariance

$$
(x'-m_h')^\top(\Sigma')^{-1}(x'-m_h')=(x-m_h)^\top\Sigma^{-1}(x-m_h).
$$

### Proof

The transformed residual is

$$
x'-m_h'=C(x-m_h).
$$

Since C is invertible,

$$
(\Sigma')^{-1}=C^{-\top}\Sigma^{-1}C^{-1}.
$$

Substitution gives

$$
(x-m_h)^\top C^\top C^{-\top}\Sigma^{-1}C^{-1}C(x-m_h).
$$

The adjacent inverse products simplify to identity matrices.

The result is

$$
(x-m_h)^\top\Sigma^{-1}(x-m_h).
$$

**Q.E.D.**

### Corollary 16.1 — Affine Posterior Invariance

$$
\mathcal B_{M',\sigma',\pi}(x')=\mathcal B_{M,\sigma,\pi}(x).
$$

### Corollary 16.2 — Whitening

Choose

$$
C=\mathrm{diag}(\sigma_1^{-1},\ldots,\sigma_D^{-1}).
$$

Then

$$
C\Sigma C^\top=I_D.
$$

The transformed coordinates have unit conditional measurement variance.

The exact posterior is unchanged.

### Numerical Remark

Whitening can change numerical conditioning and intermediate arithmetic magnitudes.

It does not automatically improve every floating-point calculation.

Its transformed values must remain representable, and the transformation must not discard meaningful information.

---

## 17. Gaussian Density Transformation

Posterior invariance does not generally imply that absolute probability density values are unchanged.

Under the invertible affine transformation

$$
x'=Cx+a,
$$

the corresponding density transforms as

$$
L_h'(x')=\frac{L_h(x)}{|\det C|}.
$$

### Theorem 17.1 — Affine Density Transformation Law

$$
L_h'(Cx+a)=|\det C|^{-1}L_h(x).
$$

**Equation (10).**

### Proof

The transformed covariance determinant is

$$
\det(C\Sigma C^\top)=\det(C)^2\det(\Sigma).
$$

Its positive square root is

$$
\det(\Sigma')^{1/2}=|\det C|\det(\Sigma)^{1/2}.
$$

The Gaussian exponent is unchanged by Theorem 16.1.

The transformed Gaussian normalisation factor therefore differs from the original factor by

$$
|\det C|^{-1}.
$$

This establishes the density transformation law.

**Q.E.D.**

### Corollary 17.1 — Prior Predictive Density Transformation

The marginal observation density transforms in the same way:

$$
f'(Cx+a)=|\det C|^{-1}f(x).
$$

### Proof

$$
f'(Cx+a)=\sum_h\pi_hL_h'(Cx+a).
$$

Substituting the transformed conditional densities,

$$
f'(Cx+a)=|\det C|^{-1}\sum_h\pi_hL_h(x).
$$

The sum is the original marginal density.

**Q.E.D.**

### Corollary 17.2 — Density Factor Cancellation in Bayes' Theorem

The common Jacobian factor cancels from the posterior:

$$
p_h'=\frac{\pi_h|\det C|^{-1}L_h(x)}{\sum_g\pi_g|\det C|^{-1}L_g(x)}=p_h.
$$

### Missing-Data Version

For a fixed available-feature set O and a diagonal scaling transformation, the relevant determinant factor is that of the restricted transformation:

$$
|\det C_O|^{-1}=\prod_{j\in O}|c_j|^{-1}.
$$

This factor is again common to every historical candidate.

### Mathematical Interpretation

Probability densities have units that depend on the measurement coordinate system.

Bayesian historical probabilities are dimensionless.

A consistent change of measurement units can change absolute density values without changing posterior probabilities.

---

## 18. Limits of General Coordinate Transformations

For complete observations, the preceding Mahalanobis calculation remains valid for any invertible matrix C, not merely diagonal matrices.

However,

$$
\Sigma'=C\Sigma C^\top
$$

need not be diagonal.

### Proposition 18.1 — General Full-Covariance Invariance

If the full transformed covariance is retained, any invertible affine transformation preserves the Mahalanobis quadratic form.

This follows directly from the proof of Theorem 16.1.

### Implementation Limitation

RBIA v0.1.3 supports shared feature-specific measurement standard deviations.

It does not implement an arbitrary full covariance matrix.

Consequently, a general feature-mixing transformation cannot automatically be represented by the current diagonal-noise interface.

### Missing-Data Limitation

A general invertible transformation can mix observed and unavailable coordinates.

The transformed measurements may therefore require information not present in the original observed subset.

Invariance under such a transformation requires a consistent transformation of the actual observation process, not merely the complete-data formula.

### Scientific Interpretation

Feature permutation and diagonal affine transformations preserve the structure of the current model.

General covariance transformations belong to a broader mathematical extension.

See [Mathematical Extensions](17-extensions.md).

---

## 19. Time and Decay-Rate Scaling Invariance

The mathematical exponential forward model is

$$
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

Let c be any strictly positive real constant.

Transform event ages by

$$
t_{he}'=ct_{he}.
$$

Transform decay rates by

$$
\lambda_e'=\frac{\lambda_e}{c}.
$$

### Theorem 19.1 — Attenuation Invariance

$$
\lambda_e't_{he}'=\lambda_et_{he}.
$$

### Proof

Substitute the transformed parameters:

$$
\lambda_e't_{he}'=\frac{\lambda_e}{c}(ct_{he}).
$$

Cancelling the positive common scale yields

$$
\lambda_e't_{he}'=\lambda_et_{he}.
$$

**Q.E.D.**

### Corollary 19.1 — Exponential Factor Preservation

$$
e^{-\lambda_e't_{he}'}=e^{-\lambda_et_{he}}.
$$

### Theorem 19.2 — Forward Mean Preservation

If event strengths, signatures and baseline remain unchanged, then

$$
m_{hj}'=m_{hj}.
$$

### Proof

Every exponential attenuation factor is unchanged.

Every other forward contribution factor is also unchanged.

Therefore, every event contribution and the resulting complete feature sum remain unchanged.

**Q.E.D.**

### Corollary 19.2 — Posterior Preservation

If the same observations, noise and prior are retained,

$$
p_h'=p_h.
$$

### Example

Suppose an event age is expressed as

$$
t=2\ \mathrm{years}
$$

and its decay rate is

$$
\lambda=0.5\ \mathrm{year}^{-1}.
$$

Expressing the age in months gives

$$
t'=24\ \mathrm{months}.
$$

The corresponding decay rate is

$$
\lambda'=\frac{0.5}{12}\ \mathrm{month}^{-1}.
$$

Both attenuation exponents equal one:

$$
\lambda t=\lambda't'=1.
$$

The mathematical historical imprint is unchanged.

### Remark 19.1 — Event-Specific Time Scaling

The result also holds for event-specific positive constants c-e when each event's ages and decay rate are transformed consistently.

### Scientific Interpretation

The attenuation exponent is dimensionless.

Changing time units must not alter historical inference.

### Identifiability Interpretation

The same mathematical invariance also reveals a limitation when age and decay rate are both unknown.

The attenuation factor depends on their product.

Without additional information, the individual parameters need not be separately identifiable.

See [Observational Equivalence](09-identifiability.md).

---

## 20. Event Strength and Signature Scaling

Consider a positive constant c-e for each event.

Transform event strengths by

$$
s_{he}'=c_es_{he}.
$$

Transform the associated event signature by

$$
a_{ej}'=\frac{a_{ej}}{c_e}.
$$

### Theorem 20.1 — Contribution Scaling Invariance

$$
s_{he}'a_{ej}'e^{-\lambda_et_{he}}=s_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

### Proof

Substitute the transformed strength and signature:

$$
c_es_{he}\frac{a_{ej}}{c_e}e^{-\lambda_et_{he}}.
$$

Cancelling the positive scaling factor gives the original contribution.

**Q.E.D.**

### Corollary 20.1 — Historical Mean Preservation

$$
m_{hj}'=m_{hj}.
$$

### Corollary 20.2 — Historical Posterior Preservation

Every exact historical likelihood and posterior probability remains unchanged when the observation model and prior are retained.

### Remark 20.1 — Sign Restrictions

The scaling coefficient must be positive if the transformed strength is required to remain nonnegative.

Event signatures may be signed.

### Scientific Interpretation

The mathematical forward operator depends on the product of event strength and event signature.

Without independent signature calibration or suitable parameter constraints, the two factors can possess a scale ambiguity.

This invariance is therefore both a useful representation property and an identifiability limitation.

---

## 21. Event Permutation Invariance

Define the effective event weight matrix by

$$
W_{he}=s_{he}e^{-\lambda_et_{he}}.
$$

Let the signed event signature matrix be

$$
A\in\mathbb R^{E\times D}.
$$

The forward mean matrix is

$$
M=\mathbf{1}_Kb^\top+WA.
$$

Let U be an E-by-E permutation matrix acting on event indices.

Define the transformed quantities by

$$
W'=WU^\top
$$

and

$$
A'=UA.
$$

### Theorem 21.1 — Event Permutation Invariance

$$
W'A'=WA.
$$

**Equation (11).**

### Proof

Substitute the transformed matrices:

$$
W'A'=WU^\top UA.
$$

Since U is a permutation matrix,

$$
U^\top U=I_E.
$$

Therefore,

$$
W'A'=WA.
$$

**Q.E.D.**

### Corollary 21.1 — Forward Matrix Preservation

$$
M'=\mathbf{1}_Kb^\top+W'A'=M.
$$

### Corollary 21.2 — Posterior Preservation

If all other inference parameters remain unchanged,

$$
\mathcal B_{M',\sigma,\pi}(X)=\mathcal B_{M,\sigma,\pi}(X).
$$

### Parameter-Level Correspondence

The event permutation is implemented mathematically by consistently reordering:

- Signature rows.
- Age columns.
- Strength columns.
- Decay rates.

### Numerical Limitation

The mathematical forward sum is independent of the order of its terms.

Finite-precision Decimal summation is not necessarily bitwise invariant under reordered contributions.

Different summation orders may introduce different rounding effects or activate different numerical screening decisions.

---

## 22. Forward Operator Covariance Under Measurement Transformations

Consider a diagonal invertible measurement transformation C and feature offset a.

Transform the baseline by

$$
b'=Cb+a.
$$

Transform each event signature vector by

$$
a_e'=Ca_e.
$$

The event strengths, ages and decay rates remain unchanged.

### Theorem 22.1 — Forward Operator Affine Equivariance

$$
m_h'=Cm_h+a.
$$

### Proof

The transformed forward construction is

$$
m_h'=Cb+a+\sum_es_{he}Ca_ee^{-\lambda_et_{he}}.
$$

By linearity of C,

$$
m_h'=C\left(b+\sum_es_{he}a_ee^{-\lambda_et_{he}}\right)+a.
$$

The expression inside parentheses is m-h.

Consequently,

$$
m_h'=Cm_h+a.
$$

**Q.E.D.**

### Corollary 22.1 — Complete Forward-Inverse Invariance

If the observations and measurement standard deviations are transformed consistently with the forward model, then

$$
p_h'=p_h.
$$

### Mathematical Interpretation

The forward and inverse components of RBIA possess compatible transformation properties.

Consistent changes of feature units or origins preserve the complete exact historical inference problem.

---

## 23. Prior Weight Scaling Invariance

Let the supplied unnormalised historical weights be

$$
w_h\geq0.
$$

Assume at least one is positive.

The normalised prior is

$$
\pi_h=\frac{w_h}{\sum_gw_g}.
$$

For a common positive constant c, define

$$
w_h'=cw_h.
$$

### Theorem 23.1 — Prior Scaling Invariance

$$
\pi_h'=\pi_h.
$$

### Proof

$$
\pi_h'=\frac{cw_h}{\sum_gcw_g}.
$$

Cancelling c yields

$$
\pi_h'=\frac{w_h}{\sum_gw_g}=\pi_h.
$$

**Q.E.D.**

### Corollary 23.1 — Posterior Scaling Invariance

$$
p_h'=p_h.
$$

### Corollary 23.2 — Logarithmic Interpretation

For positive weights,

$$
\log w_h'=\log w_h+\log c.
$$

The scaling operation adds one common logarithmic constant.

Softmax translation invariance therefore provides an equivalent proof of prior scaling invariance.

See [Logarithmic Transformations](14-log-space.md).

### Finite-Precision Limitation

The mathematical scaling constant must preserve the intended input representation.

If external scaling causes overflow, underflow or rounding-induced changes in weight ratios, exact mathematical invariance need not describe the resulting represented problem.

---

## 24. Information-Theoretic Invariance

Consider a historical posterior distribution p and a historical permutation matrix Q.

Define

$$
p'=Qp.
$$

### Theorem 24.1 — Entropy Invariance

$$
\mathsf H(Qp)=\mathsf H(p).
$$

### Proof

Shannon entropy is

$$
\mathsf H(p)=-\sum_hp_h\log p_h.
$$

A permutation changes only the order of the summands.

It does not change their values.

Therefore,

$$
\mathsf H(Qp)=\mathsf H(p).
$$

**Q.E.D.**

### Theorem 24.2 — Relative Entropy Invariance

For compatible historical probability distributions p and q,

$$
D_{\mathrm{KL}}(Qp\Vert Qq)=D_{\mathrm{KL}}(p\Vert q).
$$

### Proof

The relative entropy is

$$
D_{\mathrm{KL}}(p\Vert q)=\sum_{h:p_h>0}p_h\log\frac{p_h}{q_h}.
$$

Consistent permutation preserves every corresponding probability ratio and merely reorders the summands.

The same conclusion holds when the relative entropy is infinite because of a support mismatch.

**Q.E.D.**

### Theorem 24.3 — Total Variation Invariance

$$
D_{\mathrm{TV}}(Qp,Qq)=D_{\mathrm{TV}}(p,q).
$$

### Proof

By definition,

$$
D_{\mathrm{TV}}(Qp,Qq)=\frac12\|Q(p-q)\|_1.
$$

A permutation preserves the sum of absolute coordinate values.

Consequently,

$$
\|Q(p-q)\|_1=\|p-q\|_1.
$$

This establishes the result.

**Q.E.D.**

### Corollary 24.1 — Prior Sensitivity Equivariance

Consistently reordering candidate histories in both the original and alternative prior models does not change the exact observation-level total variation sensitivity.

### Corollary 24.2 — Feature Transformation Invariance

Any consistent feature transformation that preserves both posterior distributions also preserves their entropy, relative entropy and total variation distance.

---

## 25. Mutual Information Under Invertible Measurement Transformations

Let H be the latent historical random variable and X the complete observed random vector.

Let

$$
Y=g(X)
$$

where g is an invertible measurable transformation with measurable inverse.

### Theorem 25.1 — Mutual Information Preservation

$$
I(H;Y)=I(H;X).
$$

### Proof

Because Y is a deterministic function of X, the data-processing inequality gives

$$
I(H;Y)\leq I(H;X).
$$

Since g possesses a measurable inverse,

$$
X=g^{-1}(Y).
$$

Applying the data-processing inequality in the reverse direction gives

$$
I(H;X)\leq I(H;Y).
$$

Combining both inequalities yields equality.

**Q.E.D.**

### Corollary 25.1 — Consistent Measurement Units

An invertible affine transformation of complete measurements does not change their ideal mutual information about historical identity.

### Corollary 25.2 — Feature Permutation

Feature reordering preserves mutual information because the original feature vector can be recovered exactly through the inverse permutation.

### Missing-Data Scope

The result applies to the actual observed random variable, including its observation mask when relevant.

A transformation that discards observations or mixes unavailable coordinates may fail to be invertible on the available evidence.

In such cases, information preservation is not guaranteed.

### Numerical Scope

Rounding a transformed measurement to binary64 is generally not an invertible operation.

Therefore, exact information invariance does not imply that numerical representation preserves every historical distinction.

---

## 26. Observational Equivalence Under Consistent Transformations

Under shared Gaussian covariance, histories a and b are observationally equivalent on feature set O precisely when

$$
m_{a,O}=m_{b,O}.
$$

Consider an invertible diagonal affine transformation restricted to O.

### Theorem 26.1 — Equivalence Preservation

$$
m_{a,O}=m_{b,O}\iff C_Om_{a,O}+a_O=C_Om_{b,O}+a_O.
$$

### Proof

If the original means agree, their transformed means agree by direct substitution.

Conversely, suppose the transformed means agree.

Subtract the common offset:

$$
C_Om_{a,O}=C_Om_{b,O}.
$$

Since C-O is invertible, multiply both sides by its inverse:

$$
m_{a,O}=m_{b,O}.
$$

Both implications establish the equivalence.

**Q.E.D.**

### Corollary 26.1 — Equivalence-Class Preservation

Consistent invertible diagonal affine transformations preserve the mathematical partition of histories into observational equivalence classes.

### Corollary 26.2 — Mahalanobis Separation Preservation

For every historical pair,

$$
d_{ab}'=d_{ab}.
$$

### Corollary 26.3 — Distinguishability Preservation

The derived Gaussian pairwise relative entropy

$$
D_{\mathrm{KL}}(L_a\Vert L_b)=\frac12d_{ab}^2
$$

is preserved.

The corresponding theoretical binary classification risk is also preserved when the priors are unchanged.

### Remark 26.1 — Represented Mean Equality

The implemented `equivalent_histories` diagnostic examines stored float64 mean values.

An exact invertible transformation followed by finite-precision rounding can collapse originally distinct represented means.

The mathematical theorem therefore does not guarantee identical diagnostic groups after every numerical transformation.

---

## 27. Ordinary Computational Complexity Model

Computational time is analysed using the standard asymptotic notation:

$$
T(n)=O(f(n))
$$

when there exist positive constants C and n-zero such that

$$
T(n)\leq Cf(n)
$$

for all sufficiently large admissible n.

The notation

$$
T(n)=\Theta(f(n))
$$

indicates matching asymptotic upper and lower bounds within the stated computational model.

For multiple input dimensions, complexity is expressed jointly in the relevant parameters.

### Important Distinctions

The following quantities are separate:

1. Arithmetic operation count.
2. Memory consumption.
3. Operand bit complexity.
4. Input validation cost.
5. Data transfer and storage cost.
6. Measured execution time.

An asymptotic arithmetic bound does not directly specify execution time in seconds.

Measured performance depends on hardware, array layout, numerical libraries, input values and the frequency of expensive numerical fallback.

---

## 28. Ordinary Single-Observation Inference Complexity

Consider one observation with D feature positions and s positively supported histories.

For each supported history, the ordinary Gaussian score calculation evaluates standardised residuals across D feature positions.

The basic operations include:

- Masked subtraction.
- Division by measurement standard deviations.
- Squaring.
- Summation.
- Multiplication by negative one-half.

### Proposition 28.1 — Single-History Score Complexity

The ordinary Gaussian score evaluation for one history requires

$$
O(D)
$$

fixed-width arithmetic and array operations.

### Proof

Each feature coordinate requires a bounded number of elementary operations.

The squared residual reduction processes D feature positions.

Consequently, the complete operation count grows at most linearly with D.

**Q.E.D.**

### Theorem 28.1 — Supported-History Score Complexity

For s positively supported histories, the ordinary likelihood score calculation requires

$$
O(sD).
$$

### Proof

The implementation evaluates the score for each supported history.

There are s such histories.

Each requires O(D) operations.

Therefore,

$$
T_{\mathrm{scores}}=sO(D)=O(sD).
$$

**Q.E.D.**

### Proposition 28.2 — Posterior Normalisation Complexity

The ordinary posterior normalisation over K candidate positions requires

$$
O(K).
$$

This accounts for score centring, prior addition, exponentiation, summation and output normalisation.

### Theorem 28.2 — Ordinary Single-Observation Complexity

The ordinary single-observation inference cost is bounded by

$$
T_{\mathrm{row}}(K,D,s)=O(D+sD+K).
$$

Since s is at least one,

$$
T_{\mathrm{row}}(K,D,s)=O(sD+K).
$$

**Equation (12).**

### Corollary 28.1 — Fully Supported Model

When every history has positive prior probability,

$$
s=K.
$$

Therefore,

$$
T_{\mathrm{row}}=O(KD).
$$

### Remark 28.1 — Missingness and Ordinary Arithmetic

The ordinary vectorised calculation uses a D-column residual array with a Boolean availability and informativeness mask.

Unavailable and historically uninformative features contribute zero residuals.

However, the implementation does not generally compress the ordinary residual array to contain only available informative coordinates.

Consequently, its ordinary computational cost is governed by D, not merely the number of informative observed features.

The rational fallback does explicitly select available informative coordinates.

---

## 29. Ordinary Batch Inference Complexity

Consider a batch containing b observations.

The batch observation matrix has shape

$$
X_B\in\mathbb R^{b\times D}.
$$

The score matrix has shape

$$
Z_B\in\mathbb R^{b\times K}.
$$

The implementation evaluates supported histories sequentially.

For each supported history, the residual calculation processes a b-by-D array.

### Theorem 29.1 — Ordinary Batch Operation Count

Ignoring exact rational fallback, the ordinary batch cost satisfies

$$
T_{\mathrm{batch}}(b,K,D,s)=O(bD+bsD+bK).
$$

Equivalently,

$$
T_{\mathrm{batch}}(b,K,D,s)=O(b(sD+K)).
$$

**Equation (13).**

### Proof

Observation conversion, value validation and mask construction require O(bD) operations.

Each supported history requires O(bD) residual and score operations.

There are s supported histories.

The complete supported-score calculation therefore requires

$$
O(bsD).
$$

Score allocation, difficult-row screening, logarithmic score centring and posterior normalisation require at most O(bK) operations.

Combining these terms establishes the result.

**Q.E.D.**

### Corollary 29.1 — Fully Supported Ordinary Batch

If s equals K,

$$
T_{\mathrm{batch}}=O(bKD).
$$

### Remark 29.1 — Support Index Construction

The supported-history indices are constructed within each posterior batch evaluation.

This requires an additional scan over K logarithmic prior values.

For a nonempty batch, that O(K) term is absorbed by the O(bK) bound.

---

## 30. Total Ordinary Inference Complexity

Let the complete observation matrix be divided into L batches with sizes

$$
b_1,\ldots,b_L.
$$

Assume

$$
\sum_{l=1}^{L}b_l=N.
$$

### Theorem 30.1 — Supported-History Total Complexity

The ordinary fixed-width inference cost is

$$
T_{\mathrm{ordinary}}(N,K,D,s)=O(N(sD+K)).
$$

**Equation (14).**

### Proof

By Theorem 29.1, the cost of batch l is

$$
O(b_l(sD+K)).
$$

Summing over batches,

$$
T_{\mathrm{ordinary}}=\sum_{l=1}^{L}O(b_l(sD+K)).
$$

Since the model dimensions and support are fixed across batches,

$$
T_{\mathrm{ordinary}}=O\left((sD+K)\sum_{l=1}^{L}b_l\right).
$$

The batch sizes sum to N.

Therefore,

$$
T_{\mathrm{ordinary}}=O(N(sD+K)).
$$

**Q.E.D.**

### Corollary 30.1 — General Ordinary Upper Bound

Since

$$
s\leq K,
$$

we obtain

$$
T_{\mathrm{ordinary}}(N,K,D)=O(NKD).
$$

**Equation (15).**

### Corollary 30.2 — Dense Ordinary Evaluation

For a fully supported model with at least two supported histories and ordinary successful evaluation, the explicit dense residual operations process a number of feature entries proportional to NKD.

Under the fixed-width operation-count model, this gives

$$
T_{\mathrm{dense}}=\Theta(NKD).
$$

This is a statement about the implemented dense evaluation strategy.

It is not a universal lower bound for every conceivable algorithm solving the same mathematical inference problem.

### Remark 30.1 — Fixed Batch Overheads

Actual execution time also includes per-batch function-call and allocation overhead.

A more detailed engineering model may be written as

$$
T\approx C_1NsD+C_2NK+C_3ND+C_4L.
$$

The constants depend on the numerical environment.

This is an illustrative performance decomposition, not a calibrated timing equation.

### Mathematical Interpretation

Batch size does not change the leading total arithmetic operation count.

It can nevertheless materially affect practical throughput, memory locality and allocation overhead.

---

## 31. Single Supported History Shortcut

Suppose exactly one historical candidate a has positive prior probability.

Then

$$
\pi_a=1
$$

and

$$
\pi_h=0\qquad(h\neq a).
$$

### Theorem 31.1 — Deterministic Posterior

For every valid observation,

$$
p_a=1,
$$

while

$$
p_h=0\qquad(h\neq a).
$$

### Proof

Bayes' theorem gives

$$
p_a=\frac{L_a}{L_a}=1.
$$

The denominator is strictly positive under the nondegenerate Gaussian model.

Every unsupported history has zero prior weight and therefore zero posterior probability.

**Q.E.D.**

### Implementation Correspondence

RBIA recognises this case and returns the corresponding deterministic posterior without performing historical Gaussian likelihood comparisons.

### Proposition 31.1 — Shortcut Complexity

The single-supported-history inference path requires

$$
O(ND+NK)
$$

ordinary work for observation validation, mask construction and dense posterior output.

It does not require O(NKD) historical residual comparisons.

### Mathematical Interpretation

A prior that excludes every competing history removes the need for likelihood discrimination.

This mathematical certainty remains conditional on the supplied model.

It does not establish that the sole supported history is physically correct.

---

## 32. Ordinary Model Construction Complexity

The `ImprintModel` constructor stores:

- A candidate mean matrix of shape K by D.
- A measurement standard deviation vector of length D.
- A logarithmic prior vector of length K.
- An ordered collection of K historical labels.
- An informative-feature mask of length D.

### Proposition 32.1 — Numerical Parameter Validation and Copying

Validating and copying the candidate mean matrix requires

$$
O(KD)
$$

ordinary array work.

Validating and storing noise and prior arrays requires

$$
O(D+K).
$$

### Proposition 32.2 — Informative-Feature Detection

Comparing all positively supported historical mean rows against one supported reference row requires at most

$$
O(sD).
$$

### Theorem 32.1 — Ordinary Numerical Construction Complexity

Ignoring variable-length label processing and nonstandard input coercion costs,

$$
T_{\mathrm{construct}}=O(KD+D+K+sD).
$$

Because K and D are positive and s does not exceed K,

$$
T_{\mathrm{construct}}=O(KD).
$$

**Q.E.D.**

### Remark 32.1 — Historical Labels

Validation of user-supplied names includes uniqueness and nonblank-string checks.

String processing costs depend on the total lengths of the labels.

Hash-based uniqueness validation has the usual expected dictionary or set performance assumptions.

The ordinary numerical construction bound does not treat arbitrarily long labels as constant-size objects.

---

## 33. Persistent Model Memory

For a constructed model, the principal numerical arrays require:

| Stored quantity | Number of entries |
|---|---:|
| Candidate mean matrix | KD |
| Measurement noise vector | D |
| Logarithmic prior | K |
| Informative-feature mask | D |

### Theorem 33.1 — Persistent Numerical Model Storage

The persistent numerical model storage is

$$
M_{\mathrm{model}}=O(KD+K+D).
$$

Since K and D are positive,

$$
M_{\mathrm{model}}=O(KD).
$$

**Equation (16).**

### Proof

The complete mean matrix contains KD numerical entries.

The remaining numerical vectors and mask contain O(K+D) entries.

Adding these storage requirements proves the result.

**Q.E.D.**

### Corollary 33.1 — Binary64 Mean Storage

The principal float64 mean matrix occupies

$$
8KD
$$

bytes of numerical element storage.

### Remark 33.1 — Additional Storage

Actual process memory includes:

- NumPy array metadata.
- Python objects.
- Historical label storage.
- Temporary parameter copies.
- Runtime and library memory.
- Allocator overhead.

The expression above describes the leading numerical storage requirement, not total operating-system memory usage.

### Remark 33.2 — Model Ownership

The constructor copies its numerical parameters.

The model-owned mean matrix is therefore distinct from the caller's original mean matrix.

Both may remain in memory if the caller retains its original array.

---

## 34. Ordinary Residual Array Architecture

A fully broadcast Gaussian calculation could construct a residual tensor with shape

$$
(b,K,D).
$$

Such a tensor would contain

$$
bKD
$$

entries.

Its float64 element storage would be

$$
8bKD
$$

bytes.

RBIA does not use this complete residual tensor as its ordinary inference architecture.

Instead, it iterates over supported histories and evaluates one b-by-D residual array at a time.

### Proposition 34.1 — Per-History Residual Storage

Each ordinary residual array requires

$$
O(bD)
$$

storage.

### Proposition 34.2 — Score Matrix Storage

The complete batch score matrix requires

$$
O(bK)
$$

storage.

### Mathematical Interpretation

Sequential evaluation of histories preserves the ordinary arithmetic count while avoiding simultaneous storage of every historical residual vector.

It exchanges full history-axis vectorisation for a smaller intermediate memory requirement.

---

## 35. Ordinary Working-Memory Complexity

The principal ordinary batch allocations include:

| Quantity | Shape |
|---|---|
| Validated observation batch | b by D |
| Observation and informativeness mask | b by D |
| Per-history residual array | b by D |
| Squared residual temporary | b by D |
| Historical score matrix | b by K |
| Supported-score screening temporaries | At most b by K |
| Posterior probability batch | b by K |
| Row normalisation quantities | b |
| Supported-history index array | s |

### Theorem 35.1 — Ordinary Batch Workspace

Excluding the persistent model, caller-owned input and complete returned output, ordinary batch workspace is

$$
M_{\mathrm{batch}}=O(bD+bK).
$$

**Equation (17).**

### Proof

The observation-related arrays and per-history residual temporaries require a bounded number of b-by-D allocations.

Their total asymptotic storage is O(bD).

The score, screening and posterior arrays require a bounded number of allocations no larger than b-by-K.

Their total asymptotic storage is O(bK).

Additional row vectors and support indices require O(b+K), which is absorbed by the larger terms for a nonempty batch.

Therefore,

$$
M_{\mathrm{batch}}=O(bD+bK).
$$

**Q.E.D.**

### Theorem 35.2 — Model Plus Ordinary Workspace

Let

$$
b\leq B.
$$

Including the stored model, but excluding caller-owned input and the complete returned posterior matrix, the ordinary memory requirement is

$$
M_{\mathrm{working}}=O(KD+B(K+D)).
$$

**Equation (18).**

### Proof

Persistent numerical model storage is O(KD).

Batch workspace is O(bD+bK).

Since b does not exceed B,

$$
M_{\mathrm{working}}=O(KD+BD+BK).
$$

Factor B:

$$
M_{\mathrm{working}}=O(KD+B(K+D)).
$$

**Q.E.D.**

### Remark 35.1 — Actual Batch Size

If the requested batch size exceeds the number of observations, the largest actual batch contains only N rows.

A sharper bound for nonempty observations uses

$$
b_{\max}=\min(B,N).
$$

### Remark 35.2 — Rational Fallback

Equation (18) describes ordinary fixed-width inference workspace.

Exact rational fallback introduces additional variable-size integer storage.

That cost is analysed separately below.

### Remark 35.3 — Existing Numeric Arrays

The stated ordinary bound assumes an existing supported numeric input array that can be sliced before float64 conversion.

Other input types may require materialising a complete observation array.

---

## 36. Complete Posterior Output Complexity

The full posterior result contains one probability for every observation-history pair.

Its shape is

$$
\Pi\in\mathbb R^{N\times K}.
$$

### Theorem 36.1 — Dense Output Storage

The complete posterior matrix requires

$$
M_{\mathrm{output}}=\Theta(NK)
$$

fixed-width storage.

**Equation (19).**

### Proof

The dense matrix contains exactly NK entries.

Every entry requires a fixed amount of storage.

Consequently, its memory requirement grows proportionally to NK.

**Q.E.D.**

### Corollary 36.1 — Float64 Output Bytes

A float64 posterior matrix requires

$$
8NK
$$

bytes of numerical element storage.

### Corollary 36.2 — Full Prediction Memory

For an existing numeric input array and ordinary successful inference, the model, batch workspace and complete output together require

$$
O(KD+B(K+D)+NK).
$$

If caller-owned observation storage is also included, its array-element storage must be added.

For an existing dense float64 observation matrix, that term is

$$
8ND
$$

bytes.

### Output Lower Bound

Any implementation required to explicitly materialise the same dense posterior matrix must provide storage for its NK output entries.

Batching cannot eliminate that requirement.

### Mathematical Interpretation

Reducing batch size reduces temporary workspace.

It does not reduce the size of a complete dense result returned by `predict_proba`.

---

## 37. Streamed Posterior Inference

RBIA provides the public method

`iter_predict_proba(data, batch_size=4096)`.

It returns an iterator of successive posterior batches.

The final batch may contain fewer than B observations.

### Theorem 37.1 — Streamed Output Storage

If the caller consumes one posterior batch at a time and does not retain previous batches, the complete N-by-K output need not be stored simultaneously.

The current output batch requires at most

$$
O(BK)
$$

storage.

### Proof

Every emitted batch contains at most B rows.

Each row contains K posterior probabilities.

Consequently, each emitted batch contains at most BK numerical entries.

If previous batches are released rather than accumulated, the retained result storage is bounded by a fixed number of such batch arrays.

Therefore, the retained streamed output storage is O(BK).

**Q.E.D.**

### Corollary 37.1 — Streamed Ordinary Working Memory

Under the existing numeric-array assumptions and ordinary inference,

$$
M_{\mathrm{stream}}=O(KD+B(K+D)),
$$

excluding caller-owned observation storage and any independently retained results.

### Remark 37.1 — Arithmetic Cost

Streaming does not reduce the total number of mathematical posterior probabilities evaluated.

The ordinary total arithmetic complexity remains

$$
O(N(sD+K)).
$$

### Remark 37.2 — Caller Responsibility

The memory advantage of streaming is lost if the caller stores every returned batch in a list or concatenates all batches into a complete result.

### Remark 37.3 — Bounded Batch Storage

An iterator may coexist with a previously yielded batch still referenced by the caller.

A bounded number of simultaneously retained batches changes constant factors but not the stated asymptotic memory bound.

---

## 38. Input Materialisation and Memory-Mapped Observations

The observation iterator first performs container and shape validation.

For existing numeric NumPy arrays, including compatible memory-mapped arrays, the input can be sliced into successive observation batches.

The selected slice is then converted or validated as float64 during posterior evaluation.

### Proposition 38.1 — Existing Numeric Array Input

An existing numeric array does not generally require construction of a separate complete float64 observation matrix before batch processing.

The batch-level conversion and validation require ordinary O(BD) workspace.

### Proposition 38.2 — List or Tuple Input

For a nested numerical list or tuple, validation and conversion may materialise a complete array containing ND numerical values.

Consequently, additional input storage can be

$$
O(ND).
$$

### Corollary 38.1 — Materialised Input Memory

When complete observation materialisation is necessary, the ordinary working-memory bound becomes

$$
O(ND+KD+B(K+D)),
$$

excluding the complete posterior output.

### Memory-Mapped Input

A memory-mapped array can provide access to observations stored in a file without first copying the entire dataset into an ordinary in-memory numerical array.

This permits out-of-core observation access.

### Important Limitation

Operating-system page caching, memory mapping, disk access and allocator behaviour can affect actual resident memory.

The theoretical array-workspace bound is not a universal bound on observed process memory.

### Public API Limitation

The current iterator does not accept arbitrary generators of observation rows as a general streamed-input interface.

For externally streamed data, callers may pass separate valid array chunks into the public inference methods.

### Deferred Validation

The iterator validates input shape and batch size before returning the iterator.

Feature values in individual batches are validated as those batches are consumed.

An invalid later batch may therefore raise an exception after earlier batches have been returned successfully.

Input arrays should not be mutated during iteration.

---

## 39. Comparison With a Complete Residual Tensor

Consider an illustrative model with

$$
B=4096,\qquad K=1000,\qquad D=100.
$$

### Complete Residual Tensor

A b-by-K-by-D float64 residual tensor would require

$$
8BKD=8(4096)(1000)(100)
$$

bytes.

Therefore,

$$
8BKD=3276800000\ \mathrm{bytes}.
$$

This is approximately 3.277 decimal gigabytes.

### Per-History Residual Array

A single B-by-D float64 residual array requires

$$
8BD=3276800\ \mathrm{bytes}.
$$

This is approximately 3.277 decimal megabytes.

### Historical Score Matrix

A B-by-K float64 score matrix requires

$$
8BK=32768000\ \mathrm{bytes}.
$$

This is approximately 32.768 decimal megabytes.

### Stored Mean Matrix

The K-by-D mean matrix requires

$$
8KD=800000\ \mathrm{bytes}.
$$

### Interpretation

The per-history residual design avoids a three-dimensional allocation containing every observation-history-feature combination.

The actual peak memory includes additional masks, temporary arrays, score screening and posterior output.

The figures above quantify individual principal allocations, not a measured peak-memory benchmark.

---

## 40. Forward Operator Arithmetic Complexity

The forward operator is

$$
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}e^{-\lambda_et_{he}}.
$$

The implementation first constructs the event amplitudes for a historical row:

$$
A_{he}=s_{he}e^{-\lambda_et_{he}}.
$$

It then reuses these amplitudes across the D feature calculations.

### Proposition 40.1 — Event Amplitude Construction

For K histories and E events, the forward construction requires

$$
O(KE)
$$

attenuation-product evaluations and at most O(KE) exponential evaluations per precision pass.

Zero-strength events and events beyond the attenuation threshold may skip the exponential evaluation.

### Proposition 40.2 — Signed Contribution Construction

There are K historical rows, D feature coordinates per row and E potential event contributions per feature.

Consequently, the signed contribution calculation contains

$$
KED
$$

event-feature contribution positions.

### Theorem 40.1 — Forward Arithmetic Operation Count

The forward operator requires

$$
O(KE+KED)
$$

high-level arithmetic operations and exponential evaluations.

Since D is positive,

$$
T_{\mathrm{forward,operations}}=O(KED).
$$

**Equation (20).**

### Proof

For each historical row, constructing the event amplitudes requires O(E) operations and exponential evaluations.

Constructing the D feature means requires O(ED) signed multiplication and summation operations.

Therefore, one historical row requires

$$
O(E+ED).
$$

Multiplying by K historical rows gives

$$
O(KE+KED).
$$

Since D is at least one, KE is bounded by KED.

The stated result follows.

**Q.E.D.**

### Important Scope

These are high-level operation counts.

The actual implementation uses Decimal arithmetic.

A high-precision exponential evaluation cannot generally be assigned the same execution cost as a binary64 multiplication.

The distinction is addressed in the following sections.

---

## 41. Adaptive Precision Forward Complexity

RBIA evaluates each historical row initially at 80 significant decimal digits.

Let

$$
K_f
$$

be the number of historical rows selected for recalculation at 1100 significant decimal digits.

Then

$$
0\leq K_f\leq K.
$$

Define:

- C-mul(P) as a representative cost of Decimal multiplication at working precision P.
- C-add(P) as a representative cost of Decimal addition at precision P.
- C-exp(P) as a representative cost of Decimal exponential evaluation at precision P.

These costs also depend on operand representation and numerical-library algorithms.

### Theorem 41.1 — Precision-Aware Forward Cost Decomposition

A representative upper-cost decomposition for the forward arithmetic is

$$
T_{\mathrm{forward}}=O(KC_{\mathrm{row}}(80)+K_fC_{\mathrm{row}}(1100)),
$$

where

$$
C_{\mathrm{row}}(P)=E C_{\mathrm{exp}}(P)+O(ED(C_{\mathrm{mul}}(P)+C_{\mathrm{add}}(P))).
$$

**Equation (21).**

Input conversion, validation and result storage add their respective array and Decimal-construction costs.

### Proof

Every historical row is evaluated once at the initial precision.

Exactly K-f selected rows are evaluated a second time at the higher precision.

Each row requires at most E exponential evaluations and a number of arithmetic operations proportional to ED.

Separating the two precision passes establishes the stated decomposition.

**Q.E.D.**

### Corollary 41.1 — Maximum Number of Precision Passes

The total number of historical row evaluations is

$$
K+K_f\leq2K.
$$

### Corollary 41.2 — Adaptive Fallback Fraction

Define

$$
\rho_f=\frac{K_f}{K}.
$$

Then the cost decomposition can be expressed conceptually as

$$
T_{\mathrm{forward}}=O(K[C_{\mathrm{row}}(80)+\rho_fC_{\mathrm{row}}(1100)]).
$$

### Mathematical Interpretation

Two models having identical K, E and D can have substantially different forward-construction runtimes.

A model containing many severely cancelling rows may invoke expensive higher-precision arithmetic more frequently.

The ordinary operation count does not capture this value-dependent cost.

### Remark 41.1 — Fixed Implemented Precision

The current implementation uses the fixed working precisions 80 and 1100.

It does not perform an unlimited sequence of precision increases.

Thus the number of row evaluation passes is bounded, even though the high-precision pass may be substantially more expensive than the initial pass.

---

## 42. Forward Operator Memory Complexity

The principal forward inputs have shapes:

| Quantity | Shape |
|---|---|
| Baseline | D |
| Event signatures | E by D |
| Event ages | K by E |
| Decay rates | E |
| Event strengths | K by E |
| Returned means | K by D |

The implementation constructs exact Decimal representations of shared baseline, signature and decay quantities.

It converts the age and strength values for individual historical rows as those rows are evaluated.

### Proposition 42.1 — Forward Input Storage

The principal numerical input sizes total

$$
O(D+ED+KE+E).
$$

### Proposition 42.2 — Shared Decimal Objects

The shared Decimal representations contain

$$
O(ED+D+E)
$$

Decimal values.

### Proposition 42.3 — Per-History Decimal Workspace

For one historical row, the implementation maintains event ages, strengths, amplitudes, feature contributions and feature outputs.

The number of simultaneously required per-row Decimal values is bounded by

$$
O(E+D)
$$

up to fixed implementation-dependent temporary allocations.

### Theorem 42.1 — Forward Storage in Value Counts

Including the input arrays, shared Decimal representations and returned mean matrix, the leading number of stored numerical values is

$$
O(KE+ED+KD).
$$

**Equation (22).**

### Scope

A Decimal object is not a fixed-width binary64 value.

The memory occupied by each Decimal object depends on its coefficient representation, exponent and working precision.

Therefore, Equation (22) is a count of stored values and objects, not a literal byte bound.

### Remark 42.1 — Default Strengths

If the strength matrix is omitted, the implementation constructs a matrix of ones with the same shape as the event age matrix.

This can require O(KE) additional numerical storage.

### Remark 42.2 — Temporary Copies

Input conversion and validation can require additional arrays of comparable dimensions.

Such allocations affect constant factors in the stated value-count bound.

---

## 43. Exact Rational Arithmetic: Why Operation Counts Are Insufficient

The difficult-observation fallback computes squared Gaussian distances using exact rational arithmetic.

For available informative features,

$$
q_h=\sum_{j\in O'}\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
$$

Every finite represented binary64 value is rational.

However, exact rational numerators and denominators can contain many bits.

Arithmetic on those integers does not have the same fixed cost as arithmetic on ordinary machine-sized numbers.

### Definition 43.1 — Integer Bit Length

For a nonzero integer n, define

$$
\mathrm{bits}(n)=\lfloor\log_2|n|\rfloor+1.
$$

Zero may be assigned a constant-size representation.

### Definition 43.2 — Rational Representation Size

For a rational number written in reduced form as

$$
r=\frac ab,
$$

where b is positive, define its representation size by

$$
\mathrm{size}(r)=O(\mathrm{bits}(a)+\mathrm{bits}(b)).
$$

### Mathematical Interpretation

Rational arithmetic complexity must account for:

- Integer multiplication.
- Integer addition.
- Integer division.
- Greatest common divisor calculations.
- Rational fraction reduction.
- Growth of intermediate numerators and denominators.

The following bounds describe the structure of RBIA's rational fallback without claiming a specific implementation-independent runtime for Python's arbitrary-size integer arithmetic.

---

## 44. Common Integer Representation of Binary64 Inputs

Let

$$
\eta=2^{-1074}
$$

be the smallest positive binary64 subnormal.

### Theorem 44.1 — Common Binary64 Quantum

Every finite binary64 number can be written as

$$
x=n_x\eta,
$$

where n-x is an integer.

### Proof

Every finite binary64 value is a dyadic rational whose smallest possible binary exponent is no less than negative 1074.

Consequently, multiplying a finite binary64 number by two raised to the power 1074 produces an integer.

Define

$$
n_x=x2^{1074}.
$$

Then

$$
x=n_x2^{-1074}=n_x\eta.
$$

**Q.E.D.**

### Corollary 44.1 — Integer Magnitude Bound

Because

$$
|x|\leq F<2^{1024},
$$

we obtain

$$
|n_x|=\frac{|x|}{\eta}<2^{2098}.
$$

Thus the magnitude of the common-quantum integer representation requires at most 2098 binary digits.

### Mathematical Significance

The original represented binary64 inputs possess a uniform finite integer representation bound.

This allows a conservative bit-length analysis of the exact rational Gaussian residual calculation.

---

## 45. Bit-Length Bounds for Exact Standardised Residuals

Write the represented inputs as

$$
x_j=n_{x,j}\eta,
$$

$$
m_{hj}=n_{m,hj}\eta,
$$

and

$$
\sigma_j=n_{\sigma,j}\eta.
$$

Because the noise value is positive,

$$
n_{\sigma,j}>0.
$$

### Theorem 45.1 — Common Quantum Cancellation

The exact standardised residual is

$$
r_{hj}=\frac{n_{x,j}-n_{m,hj}}{n_{\sigma,j}}.
$$

### Proof

Substitute the common-quantum representations:

$$
r_{hj}=\frac{n_{x,j}\eta-n_{m,hj}\eta}{n_{\sigma,j}\eta}.
$$

Cancel the common nonzero factor eta.

**Q.E.D.**

### Corollary 45.1 — Residual Numerator Bound

The numerator satisfies

$$
|n_{x,j}-n_{m,hj}|<2^{2099}.
$$

### Proof

By the triangle inequality,

$$
|n_{x,j}-n_{m,hj}|\leq|n_{x,j}|+|n_{m,hj}|.
$$

Each magnitude is strictly less than two raised to the power 2098.

Their sum is therefore strictly less than two raised to the power 2099.

**Q.E.D.**

### Corollary 45.2 — Residual Denominator Bound

$$
1\leq n_{\sigma,j}<2^{2098}.
$$

### Theorem 45.2 — Squared Residual Integer Bounds

The exact squared residual can be written as

$$
r_{hj}^2=\frac{a_{hj}}{b_j},
$$

where

$$
0\leq a_{hj}<2^{4198}
$$

and

$$
1\leq b_j<2^{4196}.
$$

### Proof

Choose the unreduced numerator and denominator as

$$
a_{hj}=(n_{x,j}-n_{m,hj})^2
$$

and

$$
b_j=n_{\sigma,j}^2.
$$

The preceding magnitude bounds imply the stated squared bounds.

Reduction of the rational fraction cannot increase either its positive denominator or numerator magnitude.

**Q.E.D.**

---

## 46. Bit-Length Growth in Exact Squared Distances

Consider d available informative features.

For d at least one, write the exact squared distance as

$$
q_h=\sum_{j=1}^{d}\frac{a_{hj}}{b_j},
$$

using the unreduced representation from Section 45.

A possible common denominator is

$$
B_q=\prod_{j=1}^{d}b_j.
$$

### Theorem 46.1 — Common Denominator Bit-Length Bound

$$
B_q<2^{4196d}.
$$

### Proof

Every individual denominator is strictly less than two raised to the power 4196.

Multiplying d such bounds gives

$$
B_q<\prod_{j=1}^{d}2^{4196}=2^{4196d}.
$$

**Q.E.D.**

### Theorem 46.2 — Common Numerator Magnitude Bound

The squared distance can be represented as

$$
q_h=\frac{A_h}{B_q},
$$

where

$$
0\leq A_h<d\,2^{4198+4196(d-1)}.
$$

### Proof

Construct the common numerator:

$$
A_h=\sum_{j=1}^{d}a_{hj}\prod_{k\neq j}b_k.
$$

Every term satisfies

$$
a_{hj}\prod_{k\neq j}b_k<2^{4198}2^{4196(d-1)}.
$$

Summing the d nonnegative terms yields

$$
A_h<d\,2^{4198+4196(d-1)}.
$$

**Q.E.D.**

### Corollary 46.1 — Linear Operand Bit Growth

The numerator and denominator of each reduced exact squared distance possess conservative bit-length bounds growing linearly with d, with an additional logarithmic term arising from summation:

$$
\mathrm{size}(q_h)=O(dW+\log(d+1)),
$$

where W denotes a fixed bound on the binary64 input integer representation width.

For binary64, a convenient input magnitude bound is W equal to 2098 bits.

### Remark 46.1 — Conservative Bound

The product denominator may be much larger than the least common denominator.

Python's `Fraction` reduces rational values as arithmetic proceeds.

Actual operand sizes may therefore be considerably smaller than these conservative bounds.

### Boundary Case

When no informative observed features remain,

$$
q_h=0.
$$

No nontrivial rational denominator growth occurs.

---

## 47. Exact Rational Contrast Bit Complexity

The fallback constructs centred likelihood contrasts

$$
c_h=\frac{q_\ast-q_h}{2},
$$

where

$$
q_\ast=\min_{g\in S_\pi}q_g.
$$

### Proposition 47.1 — Shared Denominator Across Histories

For a fixed observation mask and shared noise vector, the common denominator B-q constructed in Section 46 is independent of historical identity.

### Proof

Each denominator is determined solely by the corresponding positive measurement standard deviation.

The observation mask and noise vector are shared across the candidate likelihood comparisons.

Consequently, the product of the unreduced squared noise denominators is the same for every supported history.

**Q.E.D.**

### Corollary 47.1 — Contrast Representation Size

Using the common denominator,

$$
c_h=\frac{A_\ast-A_h}{2B_q}.
$$

The numerator difference and denominator therefore have conservative bit lengths of order

$$
O(dW+\log(d+1)).
$$

Actual intermediate arithmetic used to subtract reduced fractions can have larger constant factors, but the asymptotic operand-size order remains bounded by this scale.

### Mathematical Significance

Exact likelihood contrast construction need not represent exponentially growing bit lengths in the number of features.

The product of denominators grows multiplicatively in magnitude, but its logarithmic bit length grows additively.

This distinction is central to a correct bit-complexity analysis.

### Important Qualification

Linear growth of operand bit length does not imply linear arithmetic runtime.

Multiplication, division and greatest common divisor operations become more expensive as their integer operands grow.

---

## 48. Precision-Aware Complexity of Difficult Observation Rows

Let R-f denote the number of observation rows selected for exact rational fallback.

For each difficult row i, let

$$
d_i=|O_i'|
$$

be its number of available informative features.

Define

$$
L_i=O(d_iW+\log(d_i+1))
$$

as a conservative bit-length scale for the relevant rational operands.

Let A(L) denote an upper-cost function for the required rational arithmetic operations on operands of bit length proportional to L, including integer multiplication, division, comparison and fraction reduction.

### Theorem 48.1 — Rational Fallback Cost Decomposition

A conservative precision-aware time bound for the fallback calculations is

$$
T_{\mathrm{fallback}}=O\left(\sum_{i\in\mathcal R}[D+s(d_i+1)A(L_i)]\right),
$$

where

$$
|\mathcal R|=R_f.
$$

**Equation (23).**

### Proof

For each difficult observation row, selecting available informative features requires an O(D) scan.

The implementation constructs rational distances for every positively supported history.

Each distance contains d-i squared standardised residual contributions.

This requires a number of rational arithmetic operations proportional to s times d-i.

Finding the minimum distance and constructing the centred contrasts adds O(s) rational comparisons and arithmetic operations.

The cost of each operation depends on the relevant operand size.

Using the conservative arithmetic cost function A(L-i) bounds the rational portion by

$$
O(s(d_i+1)A(L_i)).
$$

Summing the row-specific costs establishes the stated expression.

**Q.E.D.**

### Corollary 48.1 — Total Inference Complexity

A complete cost decomposition is

$$
T_{\mathrm{total}}=O(N(sD+K))+T_{\mathrm{fallback}},
$$

apart from input-container and model-construction overhead.

### Corollary 48.2 — No Difficult Rows

When

$$
R_f=0,
$$

the rational fallback term vanishes.

The ordinary fixed-width complexity bound applies.

### Corollary 48.3 — Difficult-Row Worst Case

It is possible for every observation row to activate fallback:

$$
R_f=N.
$$

Consequently, ordinary-scale benchmarks do not establish the maximum possible throughput for all valid represented inputs.

### Remark 48.1 — Binary64 Input Width

The original input format has fixed precision.

Nevertheless, exact rational sums can accumulate denominators whose bit lengths increase with feature dimension.

This is why describing the complete implementation solely as O(NKD) fixed-cost machine arithmetic would omit an important computational distinction.

### Remark 48.2 — Implementation-Specific Arithmetic

The precise runtime of Python's `Fraction` operations depends on the underlying arbitrary-size integer algorithms and operand structure.

No unsupported claim is made that every rational operation has constant or quadratic cost.

---

## 49. Exact Rational Fallback Memory

The exact likelihood routine evaluates one selected observation row at a time.

Its principal rational objects include:

- Available observed-feature indices.
- Rational observation values.
- Rational measurement standard deviations.
- One accumulated squared distance per supported history.
- Temporary rational residuals and arithmetic intermediates.
- Converted and clipped likelihood contrasts.

### Proposition 49.1 — Per-Row Rational Storage

The routine does not materialise an N-by-K-by-D tensor of rational residuals.

Its principal rational storage contains O(d-i) represented observation and noise values together with O(s) accumulated rational distances.

### Corollary 49.1 — Bit-Aware Storage Scale

Ignoring language-level object overhead and internal arithmetic workspace, the principal rational operand storage can be bounded by

$$
O(d_iW+sL_i)
$$

bits, where L-i is the squared-distance and contrast bit-length scale.

### Proof

The selected observation and noise arrays contain O(d-i) rational values derived directly from fixed-width binary64 inputs.

Their total operand storage is O(d-i W).

The list of accumulated distances contains s rational values.

Each distance has representation size O(L-i).

Consequently, their total principal storage is O(sL-i).

Adding the two terms establishes the stated bound.

**Q.E.D.**

### Remark 49.1 — Arithmetic Temporaries

Arbitrary-size integer multiplication, division and greatest common divisor calculations may require additional temporary storage.

The precise amount depends on the numerical implementation.

Therefore, the rational fallback cannot be assigned the same fixed-byte-per-entry memory model as the ordinary float64 arrays.

### Remark 49.2 — Sequential Difficult-Row Evaluation

Because selected rows are processed individually, rational storage need not grow proportionally to the total number of difficult rows simultaneously.

Its peak depends on the largest currently evaluated difficult row and its arithmetic intermediates.

---

## 50. Observational Equivalence Diagnostic Complexity

The implemented diagnostic is

`equivalent_histories(model, observed=None)`.

It groups historical labels according to exact equality of their expected values over selected features.

Let d denote the number of selected features.

### Mathematical Grouping

For each historical candidate, define its key by

$$
k_h=(m_{hj})_{j\in O}.
$$

Two candidates belong to the same group precisely when their keys agree.

### Proposition 50.1 — Key Construction Cost

Constructing all K keys of length d requires

$$
O(Kd)
$$

value-processing operations.

### Proposition 50.2 — Expected Hash Grouping Cost

Under ordinary expected hash-table behaviour and fixed-width numerical key elements, grouping the candidate keys requires

$$
O(K(d+1))
$$

expected operations.

### Proof

Each key contains d numerical values.

Constructing and hashing the key requires work proportional to its length, with constant additional overhead.

Expected dictionary insertion or lookup requires a bounded number of key comparisons under ordinary hash-table assumptions.

Processing K keys gives the stated expected bound.

**Q.E.D.**

### Theorem 50.1 — Overall Diagnostic Complexity

The current public model property returns a copy of the complete K-by-D mean matrix.

Therefore, the overall ordinary expected diagnostic cost is bounded by

$$
O(KD+K(d+1)).
$$

Since d does not exceed D and D is positive,

$$
T_{\mathrm{equivalence,expected}}=O(KD).
$$

### Memory Complexity

The diagnostic may simultaneously hold:

- A complete copy of the historical mean matrix.
- Selected-feature numerical data.
- Tuple keys containing selected historical mean values.
- Groups of historical labels.

Its ordinary numerical and key storage is therefore bounded in value counts by

$$
O(KD+Kd+K)=O(KD).
$$

### Remark 50.1 — Hash Collisions

Expected hash-table complexity is not an unconditional worst-case guarantee.

Pathological collision patterns may cause additional key comparisons.

Under a standard collision-based worst-case analysis, O(K-squared) key comparisons can be required, each potentially inspecting O(d) coordinates.

### Remark 50.2 — Empty Feature Mask

When no features are selected, every historical key is the empty tuple.

All candidates therefore belong to one mathematical equivalence class.

The public diagnostic returns that group when it contains at least two histories.

### Remark 50.3 — Prior Support

The diagnostic examines all candidate histories, including zero-prior histories.

Its complexity therefore depends on K rather than only s.

---

## 51. Prior Sensitivity Diagnostic Complexity

The public function

`prior_sensitivity(model, data, alternative_prior, batch_size=4096)`

compares two posterior distributions for each observation:

- The original historical prior model.
- An alternative historical prior model.

The reported quantity is

$$
v_i=\frac12\sum_{h=1}^{K}|p_{ih}-p_{ih}'|.
$$

Let s-one and s-two denote the positive support sizes of the two models.

### Proposition 51.1 — Posterior Evaluation Cost

The ordinary inference costs of the two models are

$$
O(N(s_1D+K))
$$

and

$$
O(N(s_2D+K)).
$$

### Proposition 51.2 — Total Variation Calculation Cost

Each observation requires K absolute probability differences and their summation.

Consequently, the complete distance calculation requires

$$
O(NK).
$$

### Theorem 51.1 — Ordinary Prior Sensitivity Complexity

Including construction of the alternative model,

$$
T_{\mathrm{sensitivity}}=O(KD+N((s_1+s_2)D+K)).
$$

**Equation (24).**

### Proof

Constructing the alternative model requires ordinary O(KD) numerical work.

Evaluating the two posterior models requires the costs in Proposition 51.1.

Computing total variation distances adds O(NK).

Combining and absorbing repeated NK terms establishes the stated result.

**Q.E.D.**

### Corollary 51.1 — Fully Supported Models

For fully supported original and alternative priors,

$$
T_{\mathrm{sensitivity}}=O(KD+NKD).
$$

For positive N, the construction term is absorbed by the latter term.

### Theorem 51.2 — Ordinary Sensitivity Memory

The implementation evaluates the two posterior models in corresponding batches.

It does not require two complete N-by-K posterior matrices.

Its ordinary memory requirement, excluding existing caller-owned observations, is

$$
O(KD+B(K+D)+N).
$$

### Proof

The two model objects contribute a constant multiple of O(KD).

Their batch workspace and current posterior arrays contribute a constant multiple of O(B(K+D)).

The returned sensitivity array contains N scalar distances.

Combining these storage terms proves the result.

**Q.E.D.**

### Qualification

Input materialisation may add O(ND) storage for non-array inputs.

Exact rational fallback may be activated separately in either prior model.

Its additional cost must be included when applicable.

### Mathematical Interpretation

The prior sensitivity diagnostic avoids retaining two complete posterior matrices while still evaluating both specified prior assumptions.

It does not establish sensitivity with respect to every possible prior.

---

## 52. Generative Simulation Complexity

The ideal simulation equation is

$$
X_i=m_{J_i}+\sigma\odot Z_i,
$$

where J-i is the sampled historical index and Z-i is a standard Gaussian vector.

For N generated observations and D features, the simulator produces ND numerical feature values.

### Proposition 52.1 — Mean Selection Cost

Selecting the expected feature vector corresponding to every sampled historical label requires

$$
O(ND)
$$

ordinary array operations.

### Proposition 52.2 — Gaussian Generation and Measurement Arithmetic

Generating ND Gaussian values and performing elementwise scaling and addition requires work proportional to ND under the usual fixed-cost random-generation model.

Thus,

$$
T_{\mathrm{measurements}}=O(ND).
$$

### Proposition 52.3 — Missingness Application

Generating and applying independent feature-level missingness indicators requires at most

$$
O(ND)
$$

additional ordinary work.

### Categorical Sampling Cost

Let

$$
C_{\mathrm{cat}}(N,K)
$$

denote the cost of drawing N historical labels from the K-coordinate categorical prior.

That cost depends on the random sampling algorithm.

For example, a cumulative-distribution construction followed by independent binary-search sampling has operation count

$$
O(K+N\log K)
$$

for K at least two.

This is an illustrative sampling strategy, not a claim that every NumPy version uses that exact implementation.

### Theorem 52.1 — Simulation Cost Decomposition

Including model property copies and excluding difficult-entry rational arithmetic,

$$
T_{\mathrm{simulation}}=O(KD+ND)+C_{\mathrm{cat}}(N,K).
$$

### Exact Rational Simulation Fallback

If selected synthetic entries require rational recalculation, their additional arithmetic cost must be included.

Unlike the rational Gaussian distance calculation, each such simulation entry evaluates only a fixed-size expression:

$$
m+\sigma z.
$$

Its exact rational operand-size growth is therefore bounded by the fixed binary64 input representation widths, rather than accumulating across D feature terms.

### Simulation Memory

The simulator materialises arrays for selected means, Gaussian draws, noise contributions, measurements and numerical screening.

Its leading ordinary array storage is

$$
O(KD+ND+N).
$$

The returned measurements and labels alone require

$$
O(ND+N).
$$

### Implementation Scope

The current `simulate` function returns complete generated arrays.

It does not expose a dedicated lazy simulation iterator.

---

## 53. Candidate-Space Growth

Suppose the historical configuration contains E potential events.

Let event e possess L-e admissible states.

Assume every combination of event states is included as a candidate history.

### Theorem 53.1 — Cartesian Product Candidate Cardinality

The number of unrestricted historical candidates is

$$
K=\prod_{e=1}^{E}L_e.
$$

**Equation (25).**

### Proof

A complete historical configuration is obtained by choosing one state for each event.

There are L-one choices for the first event.

For each such choice, there are L-two choices for the second event.

Continuing through all E events, the multiplication principle gives

$$
K=L_1L_2\cdots L_E.
$$

**Q.E.D.**

### Corollary 53.1 — Equal State Counts

If every event has L admissible states,

$$
K=L^E.
$$

### Corollary 53.2 — Binary Event Presence

If every event is either present or absent,

$$
L=2.
$$

Therefore,

$$
K=2^E.
$$

### Corollary 53.3 — Event-State Addition

Adding one event with L admissible states multiplies the unrestricted candidate count by L.

### Remark 53.1 — Validity Constraints

The Cartesian product formula assumes that every combination is admissible.

Physical constraints, chronological dependencies or mutually exclusive historical events can reduce the actual candidate count.

RBIA evaluates the supplied candidate histories.

It does not automatically enumerate or validate every physically possible historical combination.

---

## 54. Age and Strength Grid Complexity

Suppose event e has:

- A-e admissible age values.
- S-e admissible strength values.

Assume all combinations of these values are included independently.

### Proposition 54.1 — Per-Event Candidate Count

The event has

$$
L_e=A_eS_e
$$

parameter combinations.

### Theorem 54.1 — Complete Parameter Grid Cardinality

$$
K=\prod_{e=1}^{E}A_eS_e.
$$

### Proof

Each event contributes A-e age choices and S-e strength choices.

Their unrestricted Cartesian product has A-e times S-e elements.

Taking the Cartesian product over all events yields the stated result.

**Q.E.D.**

### Corollary 54.1 — Uniform Age and Strength Resolution

If each event has A age values and S strength values,

$$
K=(AS)^E.
$$

### Corollary 54.2 — Grid Refinement

If every event has a positive-dimensional parameter grid whose resolution is doubled along each independent axis, the total candidate count multiplies according to the number of refined axes.

For one age axis per event, doubling the number of age grid points multiplies K by

$$
2^E.
$$

### Remark 54.1 — Duplicate Physical States

Different parameter combinations may produce identical historical means.

For example, when event strength equals zero, different ages can produce the same absent-event contribution.

Consequently, the number of enumerated parameter combinations may exceed the number of distinct physical or observable historical states.

---

## 55. Exponential Candidate Growth and Inference Cost

Suppose each of E events independently has L admissible states.

Then

$$
K=L^E.
$$

### Theorem 55.1 — Ordinary Dense Grid Inference Complexity

Substituting the candidate count into the ordinary dense inference bound gives

$$
T_{\mathrm{ordinary}}=O(NDL^E).
$$

**Equation (26).**

### Proof

The ordinary dense inference bound is

$$
O(NKD).
$$

Replace K by L raised to the power E.

The result follows directly.

**Q.E.D.**

### Corollary 55.1 — Forward Grid Construction

The forward contribution operation count becomes

$$
T_{\mathrm{forward,operations}}=O(EDL^E).
$$

### Corollary 55.2 — Stored Historical Means

The candidate mean matrix requires

$$
O(DL^E)
$$

storage.

### Corollary 55.3 — Complete Posterior Output

The dense posterior output requires

$$
O(NL^E)
$$

storage.

### Mathematical Interpretation

The implementation has ordinary inference complexity linear in the supplied candidate count.

However, the supplied candidate count itself may grow exponentially with the number of independently enumerated events.

These statements are entirely compatible.

A polynomial-time evaluation algorithm in K does not eliminate exponential candidate growth in E.

---

## 56. Illustrative Candidate Counts

For independent binary event presence, the unrestricted candidate count is

$$
K=2^E.
$$

| Number of events | Historical candidates |
|---:|---:|
| 5 | 32 |
| 10 | 1024 |
| 15 | 32768 |
| 20 | 1048576 |
| 25 | 33554432 |
| 30 | 1073741824 |

For 20 binary events and 100 features, the dense mean matrix contains

$$
1048576\times100=104857600
$$

float64 entries.

Its numerical element storage is

$$
8(104857600)=838860800\ \mathrm{bytes}.
$$

This is exactly 800 binary mebibytes.

For 100,000 observations, the complete posterior output would contain

$$
100000\times1048576
$$

probabilities.

Its float64 element storage would be

$$
838860800000\ \mathrm{bytes}.
$$

This is approximately 838.86 decimal gigabytes.

### Interpretation

Even when individual posterior calculations are mathematically straightforward, unrestricted candidate enumeration and dense output storage can become computationally prohibitive.

Streaming reduces simultaneous output storage but does not eliminate the candidate mean matrix or the total number of required posterior calculations.

These are theoretical storage calculations, not performance benchmarks.

---

## 57. Exact Support Reduction

Suppose the full candidate space contains K histories, but only s have strictly positive prior probability.

Let

$$
S_\pi=\{h:\pi_h>0\}.
$$

### Theorem 57.1 — Exact Supported-Space Reduction

Restricting the Bayesian calculation to the positive support and reinserting zeros for unsupported histories preserves the complete exact posterior distribution.

### Proof

For every unsupported history,

$$
\pi_h=0.
$$

Its unnormalised posterior weight is therefore zero:

$$
\pi_hL_h(x)=0.
$$

Consequently,

$$
\sum_{g=1}^{K}\pi_gL_g(x)=\sum_{g\in S_\pi}\pi_gL_g(x).
$$

For each supported candidate,

$$
p_h=\frac{\pi_hL_h(x)}{\sum_{g\in S_\pi}\pi_gL_g(x)}.
$$

Every unsupported candidate retains probability zero.

Thus, evaluating only the supported histories and restoring zero coordinates yields the same exact posterior.

**Q.E.D.**

### Implementation Correspondence

RBIA excludes exact zero-prior histories from its ordinary likelihood comparison loop.

It nevertheless retains the original K-column output structure.

### Computational Consequence

The supported likelihood operation count depends on s.

The dense output and normalisation requirements still depend on K.

Accordingly,

$$
T_{\mathrm{ordinary}}=O(N(sD+K)).
$$

### Numerical Qualification

Positive prior weights whose linear representations underflow are not necessarily mathematically unsupported.

RBIA identifies support through finite stored logarithmic prior values.

Reducing the model using only nonzero displayed linear probabilities could incorrectly discard supported histories.

---

## 58. Approximate Candidate Truncation

**Status: Derived theoretical extension.**

Unlike exact zero-prior support reduction, removing positively supported histories generally changes the posterior.

Let p be the complete exact posterior.

Let A be a retained candidate subset with strictly positive posterior mass.

Define

$$
P_A=\sum_{h\in A}p_h.
$$

Assume

$$
P_A>0.
$$

Construct the restricted posterior q by

$$
q_h=\begin{cases}p_h/P_A,&h\in A,\\0,&h\notin A.\end{cases}
$$

### Theorem 58.1 — Exact Total Variation Cost of Truncation

$$
D_{\mathrm{TV}}(p,q)=1-P_A.
$$

**Equation (27).**

### Proof

For retained histories,

$$
q_h-p_h=p_h\left(\frac1{P_A}-1\right)\geq0.
$$

Their total absolute discrepancy is

$$
\sum_{h\in A}|q_h-p_h|=\left(\frac1{P_A}-1\right)P_A=1-P_A.
$$

For excluded histories,

$$
q_h=0.
$$

Consequently,

$$
\sum_{h\notin A}|q_h-p_h|=\sum_{h\notin A}p_h=1-P_A.
$$

The total variation distance is half the sum of these two discrepancies:

$$
D_{\mathrm{TV}}(p,q)=\frac12[2(1-P_A)].
$$

Therefore,

$$
D_{\mathrm{TV}}(p,q)=1-P_A.
$$

**Q.E.D.**

### Corollary 58.1 — Omitted Posterior Mass

The truncation error equals exactly the total posterior probability assigned to discarded histories.

### Corollary 58.2 — Certified Truncation Condition

If an independently established bound gives

$$
1-P_A\leq\epsilon,
$$

then

$$
D_{\mathrm{TV}}(p,q)\leq\epsilon.
$$

### Corollary 58.3 — Event Probability Error

For any historical event subset C,

$$
|P(C)-Q(C)|\leq1-P_A.
$$

This follows from the event-based characterisation of total variation distance.

### Important Limitation

Knowing that the removed histories possess small prior mass does not establish that they possess small posterior mass.

Strong observation evidence can overcome a small positive prior.

A valid approximate truncation guarantee requires control of omitted posterior weight or a suitable bound derived from likelihood information.

### Implementation Status

RBIA v0.1.3 does not expose a general certified posterior-pruning or adaptive candidate-search algorithm.

This theorem provides a mathematical foundation for potential future computational extensions.

---

## 59. Exact Equivalence-Class Compression

**Status: Derived theoretical extension.**

Suppose the historical candidates are partitioned into observational equivalence classes.

Within each class C, the candidate likelihoods agree:

$$
L_h(x)=L_C(x)\qquad(h\in C).
$$

Define the class prior mass by

$$
\Pi_C=\sum_{h\in C}\pi_h.
$$

### Theorem 59.1 — Class-Level Bayesian Inference

The class posterior is

$$
P(H\in C\mid x)=\frac{\Pi_CL_C(x)}{\sum_G\Pi_GL_G(x)}.
$$

### Proof

Sum the individual unnormalised posterior weights within each class:

$$
\sum_{h\in C}\pi_hL_h(x)=L_C(x)\sum_{h\in C}\pi_h.
$$

The right-hand side equals

$$
\Pi_CL_C(x).
$$

The complete denominator is the sum of these class-level weights.

Bayesian normalisation therefore gives the stated class posterior.

**Q.E.D.**

### Corollary 59.1 — Reconstruction of Individual Probabilities

For a class with positive prior mass,

$$
p_h(x)=\frac{\pi_h}{\Pi_C}P(H\in C\mid x).
$$

### Proof

Within the class, every member has the same conditional likelihood.

Its conditional posterior proportion is therefore determined by its relative prior weight.

Multiplying that proportion by the class posterior establishes the result.

**Q.E.D.**

### Computational Consequence

If the s positively supported histories form C distinct complete-data equivalence classes, with

$$
C\leq s,
$$

a suitably implemented compression scheme could evaluate one likelihood per class.

Its ordinary likelihood operation count could be reduced from

$$
O(NsD)
$$

to

$$
O(NCD).
$$

Reconstructing the complete K-column posterior would still require O(NK) output work.

### Missing-Data Qualification

Complete-data equivalence remains valid under coordinate omission.

Additional equivalence classes may arise for particular observation masks.

Exploiting those classes would require mask-aware grouping.

### Implementation Status

The current `equivalent_histories` function identifies exact observationally equivalent historical groups.

RBIA v0.1.3 does not automatically compress its inference computation using those groups.

The complexity improvement described here is theoretical.

---

## 60. Alternative Gaussian Matrix Formulation

**Status: Derived mathematical formulation, not the current inference algorithm.**

For complete observations, define the whitened observation and historical mean matrices by

$$
\widetilde X_{ij}=\frac{x_{ij}}{\sigma_j}
$$

and

$$
\widetilde M_{hj}=\frac{m_{hj}}{\sigma_j}.
$$

The squared residual distance expands as

$$
q_{ih}=\|\widetilde x_i\|_2^2-2\widetilde x_i^\top\widetilde m_h+\|\widetilde m_h\|_2^2.
$$

### Theorem 60.1 — Affine Gaussian Score Representation

Up to an observation-specific common constant, the reduced Gaussian score is

$$
\ell_{ih}'=\widetilde x_i^\top\widetilde m_h-\frac12\|\widetilde m_h\|_2^2.
$$

### Proof

The ordinary Gaussian score is

$$
\ell_{ih}=-\frac12q_{ih}.
$$

Substitute the squared-distance expansion:

$$
\ell_{ih}=-\frac12\|\widetilde x_i\|_2^2+\widetilde x_i^\top\widetilde m_h-\frac12\|\widetilde m_h\|_2^2.
$$

The first term is independent of historical identity.

It therefore cancels from posterior normalisation.

Removing it gives the stated score.

**Q.E.D.**

### Matrix Representation

Define

$$
r_h=\|\widetilde m_h\|_2^2.
$$

Then the complete reduced score matrix can be written as

$$
Z'=\widetilde X\widetilde M^\top-\frac12\mathbf{1}_Nr^\top.
$$

### Computational Interpretation

This formulation admits evaluation through matrix multiplication.

A conventional dense matrix multiplication has operation count O(NKD).

Optimised matrix libraries may improve practical throughput without changing the standard asymptotic dense operation count.

### Numerical Warning

The expanded expression can have substantially different finite-precision behaviour from direct residual evaluation.

Large inner products and squared norms can introduce overflow and cancellation.

Missing observations also require appropriate mask-aware terms.

Consequently, algebraic equivalence does not establish numerical superiority.

The current RBIA implementation evaluates residuals directly and uses selected exact rational fallback.

---

## 61. Feature and Observation Mask Grouping Opportunities

**Status: Potential computational extension.**

Observation rows can possess different available-feature sets.

If many rows share the same observation mask, a future implementation could group them according to that mask.

For mask O, define the corresponding set of observation indices by

$$
G_O=\{i:O_i'=O\}.
$$

Let

$$
n_O=|G_O|
$$

and

$$
d_O=|O|.
$$

### Proposition 61.1 — Grouped Residual Operation Count

A hypothetical algorithm that explicitly compresses every mask group to its available informative coordinates could perform likelihood arithmetic proportional to

$$
\sum_O n_O s d_O.
$$

Because

$$
\sum_On_Od_O=\sum_{i=1}^{N}d_i,
$$

the likelihood portion becomes

$$
O\left(s\sum_{i=1}^{N}d_i\right).
$$

### Corollary 61.1 — Dense Upper Bound

Since every d-i is at most D,

$$
\sum_{i=1}^{N}d_i\leq ND.
$$

Therefore,

$$
O\left(s\sum_id_i\right)\subseteq O(NsD).
$$

### Qualification

Mask grouping, feature extraction, candidate preprocessing, output reconstruction and numerical safeguards introduce additional costs.

A grouping optimisation is not automatically beneficial for datasets containing many unique masks or very small mask groups.

### Implementation Scope

The current ordinary vectorised residual calculation uses masking within D-column arrays.

The exact rational fallback explicitly selects available informative coordinates.

A general mask-grouped compressed inference implementation is not provided in RBIA v0.1.3.

---

## 62. Mathematical Parallelisability

Because ordinary observation-level inference is row-wise, the posterior for one observation does not depend on the posterior for another.

### Theorem 62.1 — Observation-Level Task Decomposition

Let the observation matrix be partitioned into independent row batches.

If each batch is evaluated using the same fixed model, the complete exact posterior is obtained by restoring the batch outputs to their original observation order.

### Proof

This is the batch decomposition identity from Theorem 12.1.

Every batch contains a collection of independent mathematical row evaluations.

No batch modifies the fixed model parameters required by another batch.

Consequently, independent batch evaluation followed by ordered assembly preserves the exact result.

**Q.E.D.**

### Ideal Parallel Arithmetic Model

Suppose N observations are distributed evenly across P processing workers.

Ignoring communication, scheduling and memory constraints, an illustrative ordinary arithmetic cost per worker is

$$
O\left(\left\lceil\frac NP\right\rceil(sD+K)\right).
$$

### Qualification

This expression is an idealised workload model.

Actual parallel speedup is limited by factors including:

- Worker startup and scheduling.
- Shared memory bandwidth.
- Model duplication.
- Unequal batch sizes.
- Unequal rational fallback costs.
- Data transfer.
- Output assembly.
- Numerical-library threading behaviour.

### Implementation Status

RBIA's public batching interface enables independent batch evaluation.

Version 0.1.3 does not itself provide a dedicated distributed or automatic multi-process historical inference scheduler.

The mathematical decomposition establishes the possibility of parallel execution without claiming a particular implemented speedup.

---

## 63. Floating-Point Limits of Mathematical Invariance

The mathematical invariance theorems assume consistent exact transformations and exact arithmetic.

Floating-point addition is not generally associative.

For example,

$$
\mathrm{fl}(\mathrm{fl}(a+b)+c)
$$

need not equal

$$
\mathrm{fl}(a+\mathrm{fl}(b+c)).
$$

Consequently, mathematically equivalent evaluation orders can produce slightly different represented results.

### Sources of Numerical Non-Invariance

Potential causes include:

- Feature reduction order.
- Prior normalisation order.
- Event contribution summation order.
- Intermediate rounding.
- Subnormal underflow.
- Overflow during external transformations.
- Loss of significant differences after scaling.
- Differences in numerical-library implementation.
- Changes in difficult-case screening.
- Changes in adaptive Decimal escalation.

### Proposition 63.1 — Exact Versus Bitwise Invariance

An exact mathematical identity of the form

$$
\mathcal B(Gx)=\mathcal B(x)
$$

does not, by itself, prove that the corresponding two finite-precision computations return bitwise identical arrays.

### Proof

The identity constrains the exact mathematical functions.

A floating-point implementation evaluates approximations to those functions using finite numerical operations.

Different representations or evaluation orders can introduce different rounding errors.

Therefore, exact equality of the mathematical targets does not imply equality of every possible numerical approximation to those targets.

**Q.E.D.**

### Remark 63.1 — Numerical Verification

Numerical invariance should be assessed using an appropriate combination of:

- Absolute error.
- Relative error where meaningful.
- Total variation discrepancy.
- Historical ranking preservation.
- Exact equality when specifically justified.

A universal numerical tolerance cannot be selected independently of the application and required accuracy.

---

## 64. Numerical Permutation and Batch Error Bounds

Let p and q denote the posterior distributions associated with two mathematically equivalent representations of the same inference problem.

In exact arithmetic,

$$
p=q.
$$

Suppose their computed, appropriately aligned probability distributions are

$$
\widehat p
$$

and

$$
\widehat q.
$$

Assume both are valid normalised probability distributions.

### Theorem 64.1 — Numerical Invariance Discrepancy Bound

If

$$
D_{\mathrm{TV}}(\widehat p,p)\leq\epsilon_1
$$

and

$$
D_{\mathrm{TV}}(\widehat q,q)\leq\epsilon_2,
$$

then

$$
D_{\mathrm{TV}}(\widehat p,\widehat q)\leq\epsilon_1+\epsilon_2.
$$

### Proof

The total variation triangle inequality gives

$$
D_{\mathrm{TV}}(\widehat p,\widehat q)\leq D_{\mathrm{TV}}(\widehat p,p)+D_{\mathrm{TV}}(p,q)+D_{\mathrm{TV}}(q,\widehat q).
$$

Since the exact posteriors are equal,

$$
D_{\mathrm{TV}}(p,q)=0.
$$

Substituting the numerical error bounds yields

$$
D_{\mathrm{TV}}(\widehat p,\widehat q)\leq\epsilon_1+\epsilon_2.
$$

**Q.E.D.**

### Corollary 64.1 — Equal Numerical Error Bounds

If both numerical posterior errors are bounded by epsilon, then

$$
D_{\mathrm{TV}}(\widehat p,\widehat q)\leq2\epsilon.
$$

### Important Scope

The theorem assumes independently established numerical error bounds.

RBIA v0.1.3 does not automatically supply universal certified bounds of this kind.

### Remark 64.1 — Numerical Agreement Is Not Proof of Accuracy

Two equivalent computations may return the same represented posterior while both are inaccurate relative to the exact mathematical target.

Therefore, permutation agreement and batching agreement are useful verification properties, but are not sufficient proofs of universal numerical correctness.

Independent reference calculations remain important.

---

## 65. Worked Feature and History Permutation Example

Consider two historical candidates:

$$
m_1=(0,1)^\top,
$$

$$
m_2=(2,3)^\top.
$$

Let

$$
\sigma=(1,2)^\top,
$$

$$
\pi=(2/3,1/3)^\top,
$$

and observe

$$
x=(1,3)^\top.
$$

### 65.1 — Original Squared Distances

For history one,

$$
q_1=\left(\frac{1-0}{1}\right)^2+\left(\frac{3-1}{2}\right)^2=2.
$$

For history two,

$$
q_2=\left(\frac{1-2}{1}\right)^2+\left(\frac{3-3}{2}\right)^2=1.
$$

### 65.2 — Original Posterior

The posterior odds favouring history two are

$$
\frac{p_2}{p_1}=\frac{1/3}{2/3}e^{(q_1-q_2)/2}.
$$

Therefore,

$$
\frac{p_2}{p_1}=\frac12e^{1/2}.
$$

The posterior coordinates are

$$
p_1=\frac{2}{2+e^{1/2}}
$$

and

$$
p_2=\frac{e^{1/2}}{2+e^{1/2}}.
$$

### 65.3 — Feature Permutation

Reverse the two feature coordinates:

$$
x'=(3,1)^\top,
$$

$$
m_1'=(1,0)^\top,
$$

$$
m_2'=(3,2)^\top,
$$

$$
\sigma'=(2,1)^\top.
$$

The transformed squared distances are

$$
q_1'=\left(\frac{3-1}{2}\right)^2+\left(\frac{1-0}{1}\right)^2=2,
$$

$$
q_2'=\left(\frac{3-3}{2}\right)^2+\left(\frac{1-2}{1}\right)^2=1.
$$

Thus,

$$
q_1'=q_1,\qquad q_2'=q_2.
$$

The posterior distribution is unchanged.

### 65.4 — Historical Permutation

Now reverse the candidate ordering and the corresponding prior:

$$
\pi'=(1/3,2/3)^\top.
$$

The reordered posterior is

$$
p'=(p_2,p_1)^\top.
$$

The probability assigned to each historical identity remains unchanged.

Only its array position differs.

---

## 66. Worked Measurement Scaling Example

Continue with the historical model from Section 65.

Scale the first feature by 100 and the second feature by one-half.

Define

$$
C=\mathrm{diag}(100,1/2).
$$

The transformed observation is

$$
x'=(100,1.5)^\top.
$$

The transformed historical means are

$$
m_1'=(0,0.5)^\top
$$

and

$$
m_2'=(200,1.5)^\top.
$$

The transformed measurement noise is

$$
\sigma'=(100,1)^\top.
$$

### Transformed Squared Distances

For history one,

$$
q_1'=\left(\frac{100-0}{100}\right)^2+\left(\frac{1.5-0.5}{1}\right)^2=2.
$$

For history two,

$$
q_2'=\left(\frac{100-200}{100}\right)^2+\left(\frac{1.5-1.5}{1}\right)^2=1.
$$

Both distances agree with the original distances.

### Conclusion

The posterior remains

$$
p_1=\frac{2}{2+e^{1/2}},\qquad p_2=\frac{e^{1/2}}{2+e^{1/2}}.
$$

Consistent measurement scaling preserves the relative likelihood evidence.

---

## 67. Worked Historical Candidate Truncation Example

Consider the exact historical posterior

$$
p=(0.6,0.3,0.08,0.02)^\top.
$$

Retain only the first two histories.

Their combined posterior probability is

$$
P_A=0.6+0.3=0.9.
$$

The renormalised truncated posterior is

$$
q=(2/3,1/3,0,0)^\top.
$$

By Theorem 58.1,

$$
D_{\mathrm{TV}}(p,q)=1-0.9=0.1.
$$

The exact total variation error equals the omitted posterior probability mass.

### Interpretation

Removing two of four candidate histories does not necessarily introduce a total variation error of one-half.

The error depends on their combined posterior mass, not merely their number.

### Important Scope

This example uses an already known complete posterior.

It does not demonstrate how to identify safely removable histories without first evaluating or bounding their likelihood contributions.

---

## 68. Complete Worked Computational Resource Example

Consider an ordinary fully supported model with

$$
N=1000000,
$$

$$
K=1000,
$$

$$
D=100,
$$

and

$$
B=4096.
$$

### 68.1 — Batch Count

$$
L=\left\lceil\frac{1000000}{4096}\right\rceil=245.
$$

The final batch contains

$$
1000000-244(4096)=576
$$

observations.

### 68.2 — Observation Matrix Storage

A complete float64 observation matrix contains

$$
ND=100000000
$$

entries.

Its element storage is

$$
8ND=800000000\ \mathrm{bytes}.
$$

This is 800 decimal megabytes.

### 68.3 — Historical Mean Matrix Storage

$$
8KD=800000\ \mathrm{bytes}.
$$

This is 0.8 decimal megabytes.

### 68.4 — Full Posterior Output Storage

$$
8NK=8000000000\ \mathrm{bytes}.
$$

This is 8 decimal gigabytes.

### 68.5 — Maximum Posterior Batch Storage

$$
8BK=32768000\ \mathrm{bytes}.
$$

This is 32.768 decimal megabytes.

### 68.6 — Ordinary Residual Array Storage

$$
8BD=3276800\ \mathrm{bytes}.
$$

This is 3.2768 decimal megabytes.

### 68.7 — Historical Feature Evaluation Count

The ordinary fully supported dense calculation processes approximately

$$
NKD=100000000000
$$

observation-history-feature positions.

This is one hundred billion feature positions.

Each position may involve multiple arithmetic and memory operations.

### 68.8 — Streaming Output Ratio

The ratio between full posterior element storage and one maximum-size posterior batch is

$$
\frac{NK}{BK}=\frac NB.
$$

For this example,

$$
\frac NB=244.140625.
$$

The complete posterior contains approximately 244 times as many numerical entries as one maximum-size output batch.

### Interpretation

Streaming can greatly reduce simultaneous output storage.

It does not remove the computational work required to evaluate the historical probabilities.

### Verification Scope

These figures are derived from array dimensions and float64 element size.

They are not measured execution times, peak-memory measurements or newly executed performance benchmarks.

---

## 69. Existing Implementation Verification Coverage

The relevant source and verification files include:

- [Historical inference implementation](../../src/rbia/inference.py)
- [Forward-model implementation](../../src/rbia/models.py)
- [Input validation](../../src/rbia/_validation.py)
- [Diagnostic implementation](../../src/rbia/diagnostics.py)
- [Generative simulation](../../src/rbia/simulation.py)
- [Inference verification tests](../../tests/test_inference.py)
- [Diagnostic verification tests](../../tests/test_diagnostics.py)
- [Public API](../api.md)

The existing inference test suite includes the following named verification cases.

### 69.1 — Batching, Empty Input and Observation Permutation

`test_batching_empty_input_and_permutation`

Examines consistency across batch processing, empty observation input and observation reordering.

### 69.2 — Feature and Historical Permutations

`test_feature_and_history_permutation`

Examines the implemented numerical correspondence under consistent feature and historical reordering.

### 69.3 — Model Parameter Ownership

`test_model_owns_parameters`

Examines protection of model-owned numerical parameters against external mutation.

### 69.4 — Memory-Mapped Batch Input

`test_memmap_batching`

Examines batched inference with memory-mapped observation arrays.

### 69.5 — Single Supported History

`test_single_supported_history`

Examines the deterministic posterior case when only one history has positive prior weight.

### 69.6 — Independent Scalar Reference

`test_independent_reference`

Compares the vectorised inference procedure with an independently formulated reference calculation.

### 69.7 — Extreme Numerical Cases

The inference tests include difficult likelihood and prior configurations, including cases where exact rational contrast construction is needed.

### 69.8 — Observation-Dependent Equivalence

`test_equivalence_depends_on_observed_features`

Examines the relationship between available features and observational equivalence.

### 69.9 — Prior Sensitivity

`test_prior_sensitivity`

Examines the numerical total variation comparison of alternative prior posteriors.

### 69.10 — Batched Sensitivity and Empty Inputs

`test_sensitivity_batches_and_empty_data`

Examines batched sensitivity calculation and empty observation input.

### Verification Scope

These tests provide concrete checks of selected implementation behaviours.

They do not exhaust every possible dimension, numerical parameter combination, arithmetic environment or input transformation.

The mathematical complexity bounds are derived from the implemented algorithmic structure rather than inferred solely from empirical timing measurements.

---

## 70. Recommended Computational Verification Methodology

A comprehensive performance assessment should distinguish ordinary input scaling from numerical difficulty.

### 70.1 — Observation Count Scaling

Hold K and D fixed while increasing N.

Examine:

- Total runtime.
- Observation throughput.
- Output allocation size.
- Batch workspace behaviour.

### 70.2 — Historical Candidate Scaling

Hold N and D fixed while increasing K.

Examine the effect of both total candidate count and positive prior support.

### 70.3 — Feature Dimension Scaling

Hold N and K fixed while increasing D.

Examine ordinary likelihood arithmetic and rational fallback operand growth separately.

### 70.4 — Batch Size Scaling

Evaluate the same model and observations using several valid batch sizes.

Compare:

- Posterior agreement.
- Runtime.
- Peak process memory.
- Allocation overhead.
- Input access behaviour.

### 70.5 — Forward Precision Screening

Construct models with different proportions of severely cancelling historical rows.

Measure initial and escalated precision costs separately where instrumentation permits.

### 70.6 — Rational Fallback Frequency

Construct observations that exercise different proportions of difficult rows.

Compare ordinary inference throughput with rational-fallback throughput.

### 70.7 — Operand Bit Complexity

For selected difficult cases, examine the bit lengths of exact rational numerators and denominators.

This distinguishes arithmetic operand growth from simple increases in array dimensions.

### 70.8 — Candidate Grid Growth

Increase the number of independently enumerated event states.

Examine candidate construction, storage and inference costs separately.

### 70.9 — Reproducible Benchmark Conditions

Performance reports should specify:

- RBIA version.
- Python version.
- NumPy version.
- Hardware and operating system.
- Observation count.
- Candidate count.
- Feature count.
- Batch size.
- Data type.
- Prior support size.
- Missingness configuration.
- Numerical difficulty of the inputs.

### Mathematical Interpretation

Empirical measurements establish performance under specified benchmark conditions.

They do not replace asymptotic derivations or establish universal runtime guarantees.

---

## 71. Computational Complexity Summary

The following table summarises the principal derived bounds.

All ordinary arithmetic bounds exclude difficult-case rational costs unless explicitly included.

| Operation | Leading ordinary complexity |
|---|---|
| Numerical model construction | O(KD) |
| Persistent numerical model storage | O(KD) |
| Single supported-history score | O(D) |
| Single-observation inference | O(sD + K) |
| Ordinary observation batch | O(B(sD + K)) |
| Total supported-history inference | O(N(sD + K)) |
| Fully supported dense inference | O(NKD) |
| Single-supported-history shortcut | O(ND + NK) |
| Ordinary batch workspace | O(B(K + D)) |
| Model plus ordinary workspace | O(KD + B(K + D)) |
| Complete dense posterior output | Theta(NK) |
| One streamed posterior batch | O(BK) |
| Additional materialised observation input | O(ND) |
| Forward contribution operations | O(KED) |
| Forward stored value counts | O(KE + ED + KD) |
| Initial forward row evaluations | K |
| Additional high-precision row evaluations | At most K |
| Expected equivalence diagnostic | O(KD) |
| Prior sensitivity, excluding construction | O(N((s₁ + s₂)D + K)) |
| Prior sensitivity output | O(N) |
| Simulation array work, excluding categorical sampling | O(KD + ND) |
| Simulation output | O(ND + N) |
| Unrestricted L-state historical grid | L to the power E |

The exact rational fallback additionally depends on operand bit complexity.

Decimal forward arithmetic additionally depends on its working precision and transcendental evaluation costs.

Actual runtimes cannot be determined from dimension counts alone.

---

## 72. Implementation Status

| Property or operation | Status in RBIA v0.1.3 |
|---|---|
| Row-wise historical posterior inference | Implemented |
| Feature permutation invariance | Derived exact property; numerical tests present |
| Historical permutation equivariance | Derived exact property; numerical tests present |
| Observation permutation equivariance | Derived exact property; numerical tests present |
| Configurable observation batching | Implemented |
| Lazy posterior batch iteration | Implemented |
| Existing numeric-array slicing before batch float64 conversion | Implemented |
| Memory-mapped input compatibility | Implemented |
| Complete dense posterior output | Implemented |
| Positive prior support exclusion from likelihood loop | Implemented |
| Single-supported-history shortcut | Implemented |
| Common-feature likelihood omission | Implemented |
| Feature-wise measurement transformations | Derived exact properties |
| Time and decay-rate scaling | Derived exact property |
| Event permutation invariance | Derived exact property |
| Event strength and signature scaling | Derived exact property |
| Adaptive Decimal forward computation | Implemented |
| Exact rational difficult-row fallback | Implemented |
| Observational equivalence diagnostic | Implemented |
| Batched prior sensitivity diagnostic | Implemented |
| Complete-array simulation | Implemented |
| Certified automatic candidate pruning | Not implemented |
| Automatic equivalence-class inference compression | Not implemented |
| General mask-grouped compressed inference | Not implemented |
| Dedicated distributed inference scheduler | Not implemented |
| General arbitrary-generator observation input | Not implemented |
| Dedicated lazy simulation iterator | Not implemented |
| General full-covariance inference | Not implemented |
| Universal bitwise invariance | Not established |
| Universal execution-time guarantee | Not established |

---

## 73. Mathematical Boundary Conditions

| Condition | Mathematical or computational consequence |
|---|---|
| Consistent feature permutation | Exact posterior unchanged |
| Consistent historical permutation | Historical posterior coordinates permuted correspondingly |
| Observation permutation | Posterior rows permuted correspondingly |
| Consistent observation batching | Exact posterior matrix preserved |
| Empty observations | Empty posterior matrix with K columns |
| Batch size one | Independent single-row evaluation |
| Batch size greater than N | One nonempty batch when N is positive |
| One positive prior weight | Deterministic posterior for the supported candidate |
| Exact zero prior weight | Candidate likelihood comparison unnecessary |
| Positive prior weight underflowing in linear space | Candidate may remain supported logarithmically |
| Common feature translation | Exact residuals unchanged |
| Consistent nonzero feature scaling | Standardised squared residuals unchanged |
| Feature sign reversal | Squared residuals unchanged when consistently transformed |
| Zero feature scaling | Generally noninvertible; information preservation not guaranteed |
| Inconsistent noise scaling | Historical likelihood geometry may change |
| Inverse scaling of time and decay | Attenuation exponent unchanged |
| Positive inverse scaling of strength and signature | Event contribution unchanged |
| Consistent event permutation | Exact forward mean unchanged |
| General feature mixing | May require full measurement covariance |
| Complete dense posterior requested | NK output entries required |
| Streamed output consumed incrementally | Complete posterior need not be stored simultaneously |
| Non-array input materialisation | Additional ND-sized storage may be required |
| Many difficult observation rows | Increased rational arithmetic cost |
| Increasing feature dimension in rational fallback | Potential operand bit-length growth |
| Severe forward cancellation | Possible 1100-digit Decimal recalculation |
| Unrestricted independent event grids | Combinatorial candidate growth |
| Exact equivalence-class compression | Theoretically preserves class likelihood information |
| Approximate positive-prior candidate removal | Posterior generally changes |
| Omitted posterior mass epsilon | Exact truncation total variation error epsilon |
| Reordered finite-precision arithmetic | Bitwise equality not universally guaranteed |

---

## 74. Summary of Principal Mathematical Results

### 74.1 — Feature Permutation Invariance

$$
\mathcal B_{MP^\top,P\sigma,\pi}(XP^\top)=\mathcal B_{M,\sigma,\pi}(X).
$$

### 74.2 — Historical Permutation Equivariance

$$
\mathcal B_{QM,\sigma,Q\pi}(X)=\mathcal B_{M,\sigma,\pi}(X)Q^\top.
$$

### 74.3 — Observation Permutation Equivariance

$$
\mathcal B(RX)=R\mathcal B(X).
$$

### 74.4 — Combined Permutation Identity

$$
\mathcal B_{QMP^\top,P\sigma,Q\pi}(RXP^\top)=R\mathcal B_{M,\sigma,\pi}(X)Q^\top.
$$

### 74.5 — Batch Decomposition

$$
\mathcal B(X)=\mathrm{concat}_{\mathrm{rows}}(\mathcal B(X^{(1)}),\ldots,\mathcal B(X^{(L)})).
$$

### 74.6 — Number of Batches

$$
L=\left\lceil\frac NB\right\rceil.
$$

### 74.7 — Affine Mahalanobis Invariance

$$
(x'-m_h')^\top(\Sigma')^{-1}(x'-m_h')=(x-m_h)^\top\Sigma^{-1}(x-m_h).
$$

### 74.8 — Affine Density Transformation

$$
L_h'(Cx+a)=|\det C|^{-1}L_h(x).
$$

### 74.9 — Time and Decay Scaling

$$
(\lambda_e/c)(ct_{he})=\lambda_et_{he}.
$$

### 74.10 — Strength and Signature Scaling

$$
(c_es_{he})(a_{ej}/c_e)=s_{he}a_{ej}.
$$

### 74.11 — Event Permutation Invariance

$$
(WU^\top)(UA)=WA.
$$

### 74.12 — Historical Entropy Invariance

$$
\mathsf H(Qp)=\mathsf H(p).
$$

### 74.13 — Historical Total Variation Invariance

$$
D_{\mathrm{TV}}(Qp,Qq)=D_{\mathrm{TV}}(p,q).
$$

### 74.14 — Invertible Measurement Information Preservation

$$
I(H;g(X))=I(H;X).
$$

This identity requires the stated invertibility and measurability assumptions.

### 74.15 — Ordinary Supported-History Inference

$$
T_{\mathrm{ordinary}}=O(N(sD+K)).
$$

### 74.16 — Ordinary Dense Inference

$$
T_{\mathrm{ordinary}}=O(NKD).
$$

### 74.17 — Ordinary Working Memory

$$
M_{\mathrm{working}}=O(KD+B(K+D)).
$$

### 74.18 — Dense Posterior Storage

$$
M_{\mathrm{output}}=\Theta(NK).
$$

### 74.19 — Dense Float64 Posterior Bytes

$$
M_{\mathrm{output,bytes}}=8NK.
$$

### 74.20 — Streamed Posterior Batch Storage

$$
M_{\mathrm{batch,output}}=O(BK).
$$

### 74.21 — Forward Contribution Operation Count

$$
T_{\mathrm{forward,operations}}=O(KED).
$$

### 74.22 — Adaptive Forward Row Evaluations

$$
K+K_f\leq2K.
$$

### 74.23 — Common Binary64 Quantum

$$
x=n_x2^{-1074},\qquad |n_x|<2^{2098}.
$$

### 74.24 — Exact Rational Residual Representation

$$
r_{hj}=\frac{n_{x,j}-n_{m,hj}}{n_{\sigma,j}}.
$$

### 74.25 — Exact Rational Distance Operand Size

$$
\mathrm{size}(q_h)=O(dW+\log(d+1)).
$$

### 74.26 — Rational Fallback Cost Decomposition

$$
T_{\mathrm{fallback}}=O\left(\sum_{i\in\mathcal R}[D+s(d_i+1)A(L_i)]\right).
$$

### 74.27 — Expected Equivalence Diagnostic Complexity

$$
T_{\mathrm{equivalence,expected}}=O(KD).
$$

### 74.28 — Ordinary Prior Sensitivity Complexity

$$
T_{\mathrm{sensitivity}}=O(KD+N((s_1+s_2)D+K)).
$$

### 74.29 — Unrestricted Candidate Cardinality

$$
K=\prod_{e=1}^{E}L_e.
$$

### 74.30 — Uniform Event State Grid

$$
K=L^E.
$$

### 74.31 — Dense Grid Inference Complexity

$$
T_{\mathrm{ordinary}}=O(NDL^E).
$$

### 74.32 — Exact Candidate Truncation Error

$$
D_{\mathrm{TV}}(p,q)=1-P_A.
$$

### 74.33 — Equivalence-Class Posterior

$$
P(H\in C\mid x)=\frac{\Pi_CL_C(x)}{\sum_G\Pi_GL_G(x)}.
$$

### 74.34 — Numerical Invariance Discrepancy

Under independently established posterior error bounds,

$$
D_{\mathrm{TV}}(\widehat p,\widehat q)\leq\epsilon_1+\epsilon_2.
$$

Together, these results establish the mathematical transformation properties and computational resource structure of RBIA.

---

## 75. Mathematical and Computational Limitations

The invariance and complexity results do not independently establish:

- That every mathematically equivalent finite-precision computation is bitwise identical.
- That external coordinate transformations preserve all represented numerical information.
- That feature scaling is valid without corresponding measurement-noise scaling.
- That arbitrary feature mixing can be represented by the diagonal covariance interface.
- That general transformations preserve the availability of missing observations.
- That historical labels can be reordered without consistently reordering their priors.
- That an index-based MAP tie-breaking rule is invariant under candidate reordering.
- That event summation order has no numerical effect.
- That the ordinary O(NKD) bound includes every arbitrary-size rational arithmetic cost.
- That high-precision Decimal exponential evaluations have constant practical cost across numerical inputs.
- That all models with identical dimensions require identical execution times.
- That reducing batch size reduces total mathematical arithmetic work.
- That batching eliminates the storage requirement of a complete dense posterior result.
- That caller-owned data and input materialisation require no additional memory.
- That memory-mapped input guarantees a particular operating-system resident memory limit.
- That streaming eliminates the need to store the historical model.
- That dictionary-based equivalence grouping has unconditional constant-cost lookup.
- That every historical candidate grid is computationally feasible.
- That candidate enumeration is automatically performed or scientifically validated.
- That a small positive prior guarantees small posterior probability.
- That approximate candidate removal is an exact invariance.
- That equivalence-class compression is automatically implemented.
- That distributed inference or automatic parallel scheduling is provided by the current API.
- That measured ordinary-scale throughput establishes worst-case throughput.
- That numerical or computational efficiency establishes structural historical identifiability.
- That mathematical invariance establishes external scientific validity.
- That RBIA is universally faster or more memory-efficient than alternative inference methods.

Computational feasibility, mathematical correctness, numerical accuracy and scientific validity remain distinct requirements.

---

## 76. Conclusion

Reverse Bayesian Imprinting Analysis possesses several exact mathematical invariance and equivariance properties.

Consistent feature permutations preserve historical likelihoods and posterior probabilities.

Consistent historical permutations preserve the probability assignment to historical identities while reordering output coordinates.

Observation permutations similarly reorder the corresponding posterior rows.

Because the inverse operator evaluates observation rows independently under a fixed model, its exact posterior matrix decomposes across arbitrary valid observation batches:

$$
\mathcal B(X)=\mathrm{concat}_{\mathrm{rows}}(\mathcal B(X^{(1)}),\ldots,\mathcal B(X^{(L)})).
$$

This provides the mathematical justification for batched and streamed inference.

Consistent measurement-coordinate transformations preserve the Gaussian likelihood geometry when the corresponding means and measurement uncertainties are transformed appropriately.

The forward operator also preserves its mathematical values under consistent event permutation, inverse time-decay scaling and inverse strength-signature scaling.

The ordinary supported-history inference complexity is

$$
O(N(sD+K)).
$$

In the fully supported dense case, this becomes

$$
O(NKD).
$$

The implementation avoids constructing a complete observation-by-history-by-feature residual tensor.

Instead, supported histories are evaluated sequentially within vectorised observation batches.

Its ordinary working-memory requirement is therefore

$$
O(KD+B(K+D)),
$$

excluding caller-owned input, complete returned output and additional difficult-case rational arithmetic storage.

The complete dense posterior matrix nevertheless requires

$$
\Theta(NK)
$$

storage.

The streamed posterior interface avoids retaining that complete result when batches are consumed incrementally.

The multi-event forward construction requires

$$
O(KED)
$$

high-level contribution operations, together with high-precision Decimal arithmetic and exponential evaluation.

Selected difficult inference rows require exact rational arithmetic.

Their additional cost depends on the bit lengths of accumulated rational operands rather than merely the number of array entries.

Finally, if E independently enumerated events each possess L possible states, the unrestricted historical candidate count is

$$
K=L^E.
$$

Consequently, the ordinary dense historical inference cost becomes

$$
O(NDL^E).
$$

The linear dependence on supplied candidate count therefore does not eliminate combinatorial growth in the underlying historical parameter space.

These results establish a precise distinction between:

- Equivalent mathematical representations.
- Exact posterior invariance.
- Predictable posterior equivariance.
- Numerical approximation.
- Ordinary arithmetic complexity.
- High-precision arithmetic complexity.
- Working-memory requirements.
- Dense output requirements.
- Streaming.
- Candidate-space growth.
- Computational feasibility.
- Historical identifiability.
- Scientific validity.

RBIA v0.1.3 implements a finite candidate Bayesian inference framework with batched computation and targeted numerical safeguards.

Its mathematical structure establishes several opportunities for future optimisation, including equivalence-class compression, mask-aware calculation and certified candidate reduction.

Those opportunities remain distinct from the functionality implemented in the current version.

Established principles from linear algebra, probability theory, numerical analysis, information theory, computational complexity and exact arithmetic are applied here to the RBIA framework.

No claim is made that these established principles are original discoveries of RBIA.

---

## Mathematical References

The mathematical and computational disciplines underlying this document include:

- Permutation matrices and orthogonal transformations.
- Matrix algebra.
- Equivariance and invariance.
- Mahalanobis geometry.
- Gaussian change-of-variable formulas.
- Bayesian probability normalisation.
- Information-theoretic data processing.
- Exact and approximate candidate reduction.
- Asymptotic computational complexity.
- Dense numerical linear algebra.
- Arbitrary-size integer arithmetic.
- Rational arithmetic.
- Decimal numerical computation.
- Memory complexity.
- Batch processing.
- Out-of-core numerical computation.
- Combinatorial enumeration.
- Numerical reproducibility.

Suggested references:

- Roger A. Horn and Charles R. Johnson,
  Matrix Analysis,
  Second Edition, Cambridge University Press, 2013.

- Gene H. Golub and Charles F. Van Loan,
  Matrix Computations,
  Fourth Edition, Johns Hopkins University Press, 2013.

- Nicholas J. Higham,
  Accuracy and Stability of Numerical Algorithms,
  Second Edition, SIAM, 2002.

- Lloyd N. Trefethen and David Bau III,
  Numerical Linear Algebra,
  SIAM, 1997.

- Thomas H. Cormen, Charles E. Leiserson,
  Ronald L. Rivest and Clifford Stein,
  Introduction to Algorithms,
  Fourth Edition, MIT Press, 2022.

- Richard P. Brent and Paul Zimmermann,
  Modern Computer Arithmetic,
  Cambridge University Press, 2010.

- Thomas M. Cover and Joy A. Thomas,
  Elements of Information Theory,
  Second Edition, Wiley, 2006.

- George Casella and Roger L. Berger,
  Statistical Inference,
  Second Edition, Duxbury, 2002.

- David Goldberg,
  What Every Computer Scientist Should Know About
  Floating-Point Arithmetic,
  ACM Computing Surveys, 1991.

### Relevant Computational Documentation

- [NumPy array storage](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.nbytes.html)
- [NumPy memory-mapped arrays](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html)
- [NumPy copies and views](https://numpy.org/doc/stable/user/basics.copies.html)
- [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [Python rational arithmetic](https://docs.python.org/3/library/fractions.html)
- [Python Decimal arithmetic](https://docs.python.org/3/library/decimal.html)

---

## Relevant Source and Documentation Files

- [Historical inference implementation](../../src/rbia/inference.py)
- [Exponential forward operator](../../src/rbia/models.py)
- [Numerical validation](../../src/rbia/_validation.py)
- [Diagnostic implementation](../../src/rbia/diagnostics.py)
- [Generative simulation](../../src/rbia/simulation.py)
- [Inference verification tests](../../tests/test_inference.py)
- [Forward-model verification tests](../../tests/test_models.py)
- [Diagnostic verification tests](../../tests/test_diagnostics.py)
- [Simulation verification tests](../../tests/test_simulation.py)
- [Public API](../api.md)
- [Verification report](../verification.md)
- [External empirical audit](../empirical.md)

---

## Navigation

- [Return to Mathematical Foundations — Section 16](../theory.md#16-mathematical-invariance-and-computational-complexity)
- [Return to Mathematical Proof Library](README.md)
- [Previous: 15 — Finite-Precision Numerical Analysis](15-numerical-analysis.md)
- [Next: 17 — Mathematical Extensions](17-extensions.md)
