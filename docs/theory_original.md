
# Mathematical foundations

## Forward model

For candidate history h, feature j, and event e, the expected feature value is

$$m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}\exp(-\lambda_e t_{he}).$$

- b is the baseline feature vector.
- a is the signed event signature matrix, of shape (events, features).
- s is a nonnegative strength matrix of shape (histories, events). Zero means the event is absent.
- t is a nonnegative candidate age matrix of the same shape, in units consistent with decay.
- lambda is a nonnegative event decay rate, expressed in inverse time units. Zero represents a persistent imprint.

The model takes these parameters as known, not learned. Candidate histories can contain multiple events. Additivity excludes interactions and order-dependent effects. The `exponential_means` function constructs the matrix m, or users can supply a matrix of expected measurements directly.

## Observation model

An entity independently belongs to exactly one of K candidate histories. Let H denote that history, with prior probabilities pi. Features have conditionally independent Gaussian errors with known, history-independent standard deviations sigma_j > 0. Let O_i be the observed-feature indices for row i.

$$x_{ij}\mid H_i=h\sim\mathcal N(m_{hj},\sigma_j^2),\quad j\in O_i.$$

$$\ell_{ih}=-\frac12\sum_{j\in O_i}\left(\frac{x_{ij}-m_{hj}}{\sigma_j}\right)^2.$$

The Gaussian normalisation constants are the same across histories for a given row and cancel in Bayes' rule.

$$p_{ih}=\frac{\pi_h\exp(\ell_{ih})}{\sum_{g=1}^{K}\pi_g\exp(\ell_{ig})}.$$

A row with no observed features contributes no evidence and returns its prior. A history with zero prior weight is excluded. The calculation marginalises missing values under the model, but does not model the missingness process; it is appropriate only when the missingness mechanism is ignorable for this inference. Informative missingness can bias results.

## Numerical imprint construction

The forward model converts each float64 input to its exact decimal representation. It calculates the attenuation and signed contributions at 80 significant digits, then repeats a row at 1100 digits if any feature sum is at most 1e-40 of its largest term. The higher precision spans the approximately 940 decimal orders between the largest product of two finite float64 values and the smallest positive float64 subnormal. Attenuation above 2300 is treated as negligible: even the largest such product times exp(-2300) is far below the smallest float64 subnormal, including accumulation over feasible event counts. Intermediate overflow is avoided in Decimal; only the final mean is converted to float64. The cancellation rule is a conservative heuristic, not a certified correct-rounding algorithm. Model construction is distinct from batched inference and may be substantially slower for large candidate grids.

## Numerical implementation

The fast path evaluates squared standardised residuals for all supported histories and omits missing features. Features whose means are identical across all positive-prior histories contribute the same likelihood factor to every supported hypothesis and are omitted from both fast and exact calculations after input validation. This avoids unnecessary extreme-distance fallback. If any half-squared distance exceeds 2048 or is nonfinite, the entire affected row is recalculated using exact rational arithmetic (`fractions.Fraction`), representing the supplied binary floating-point inputs exactly. Let q_h denote the squared distance. The fallback computes the contrast (min(q)-q_h)/2 before conversion to float64. Contrasts below -2300 are clipped to -2300 only in this fallback: the largest possible log ratio between finite positive float64 prior weights is less than 1455, so a clipped contrast cannot produce a representable posterior contribution. This avoids conversion overflow without changing a representable posterior. Positive prior weights are normalised in log space using binary mantissas and exponents. Log-likelihood contrasts and log priors are combined and shifted before exponentiation. Final probability arithmetic remains approximate float64; tiny probabilities can round to zero.

For N rows, K candidate histories, D features and batch size B, the ordinary path takes O(NKD) arithmetic operations and O(B(K+D)+KD) working memory apart from caller-owned input and returned output. Exact rational operations have additional bit-complexity and may become expensive as feature count or numerical condition worsens. `predict_proba` allocates O(NK) output memory; `iter_predict_proba` yields one batch at a time. Numeric array inputs are sliced before conversion to float64. Non-array inputs may be materialised first. The candidate grid itself can grow combinatorially as events and ages are added. The benchmark covers only ordinary-scale inference, not candidate construction or exact fallback throughput.

## Identifiability

If two candidate histories have exactly equal expected observations on O_i, they have the same likelihood under the shared noise model. When both priors are positive, their posterior odds equal their prior odds. They are observationally indistinguishable for that row. Near-equivalence, confounding and non-identifiability of unknown parameters require additional analysis; exact equality checks alone cannot detect them.

Even unlimited data cannot recover a missing dimension of information if distinct histories induce the same observable distribution. A weak recent exposure and stronger older exposure can produce the same expected observation. A narrow posterior on a misspecified candidate grid may still be wrong.

## Validation and extensions

The tests use independent scalar Bayes calculations, synthetic recovery, missingness, prior odds and conditional calibration. Synthetic calibration checks computation under the specified model; it does not establish the accuracy of the assumptions in external data. The initial external empirical audit (see empirical.md) identifies overconfident posteriors under correlated measurements; external performance is not guaranteed by synthetic calibration. Future work could address learned signatures, uncertain model parameters, correlated errors, continuous ages, model comparison, informative missingness and real-world validation.

## References

- Gelman et al., Bayesian Workflow: https://arxiv.org/abs/2011.01808
- Talts et al., Validating Bayesian Inference Algorithms with Simulation-Based Calibration: https://arxiv.org/abs/1804.06788
- Scientific Python Development Guide: https://learn.scientific-python.org/development/

The finite posterior computation is standard Bayesian inference. No novelty claim is made for this formula.
