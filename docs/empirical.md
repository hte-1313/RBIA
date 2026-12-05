# External empirical audit

Version 0.1.3 was evaluated on three public datasets bundled with installed scientific Python libraries. Direct retrieval of UCI AI4I, hydraulic monitoring and NASA C-MAPSS files was not available in the execution environment; no results are claimed for these datasets.

| Dataset | Rows | Features | Target | Source |
| --- | ---: | ---: | --- | --- |
| Wine | 178 | 13 | Cultivar | https://archive.ics.uci.edu/dataset/109/wine |
| Wisconsin diagnostic breast cancer | 569 | 30 | Diagnostic class | https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic |
| Fair survey | 6366 | 8 | Positive reported affair measure | https://www.statsmodels.org/stable/datasets/generated/fair.html |

The Fair dataset is an old, self-reported, nonrepresentative survey. It is used solely as a retrospective statistical benchmark, not to profile individuals or to infer causation. The medical dataset is only a computational benchmark, not clinical validation. Wine provenance is a known source label, not a timed event. No dataset validates historical timing or unknown-event discovery.

## Protocol

Five-fold stratified grouped cross-validation, seed 1729. Identical feature rows share a group, preventing exact duplicate features from appearing in train and test. Each sample is evaluated once at each missingness rate. Standardisation, class means, pooled diagonal residual variance and class priors are fitted using training rows only. A variance floor of 1e-12 is used after standardisation. The class means are encoded using zero-age, nondecaying signatures with one active signature per candidate. This tests the forward API but does not validate exponential decay. No labels or timestamps are supplied at prediction. A fixed uniform random mask gives nested missingness at rates 0, 0.2, 0.5 and 1. Logistic regression receives mean-imputed missing values (zero after training standardisation); the prior baseline repeats training class frequencies. No tuning or model selection is performed. SciPy normal log densities and softmax independently verify every RBIA posterior. Brier score is the sum over classes averaged across samples, not the binary single-class convention. Log loss is natural-log loss as implemented by scikit-learn. Exact data hashes, software versions and all metrics are in `benchmarks/empirical_results.json`.

## Results

| Dataset | Missing rate | RBIA accuracy | Logistic accuracy | Prior accuracy | RBIA log loss | Logistic log loss | Prior log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wine | 0 | .9607 | .9831 | .3989 | .1389 | .0600 | 1.0864 |
| Wine | .2 | .9326 | .9551 | .3989 | .1853 | .1496 | 1.0864 |
| Wine | .5 | .9045 | .8483 | .3989 | .2957 | .3973 | 1.0864 |
| Breast cancer | 0 | .9420 | .9789 | .6274 | .6978 | .0801 | .6603 |
| Breast cancer | .2 | .9350 | .9684 | .6274 | .5573 | .1013 | .6603 |
| Breast cancer | .5 | .9315 | .9315 | .6274 | .4068 | .1860 | .6603 |
| Fair survey | 0 | .6982 | .7209 | .6775 | .5940 | .5475 | .6287 |
| Fair survey | .2 | .6940 | .7089 | .6775 | .5932 | .5725 | .6287 |
| Fair survey | .5 | .6803 | .6904 | .6775 | .5979 | .6017 | .6287 |

All 28,452 posterior rows (7,113 times four conditions) matched the independent reference within 2e-11 relative and 2e-12 absolute tolerance. Maximum observed absolute discrepancy: 4.22e-15. At 100% missingness RBIA returned the training prior for every observation. This is numerical verification, not proof of calibration.

RBIA is not consistently superior to logistic regression. The breast cancer complete-data log loss is worse even than the prior baseline despite high accuracy; the assumed diagonal Gaussian likelihood may double-count correlated evidence and produce overconfident errors. The survey shows limited improvement over the prior. The wine advantage at 50% random missingness is specific to this split and baseline, not a general superiority claim. Only one seed and one set of grouped folds are used; folds are not external populations and no uncertainty intervals for performance are estimated. The feature masking mechanism is artificial and does not represent informative missingness. Unknown signatures, historical age inference, causal interpretation, external calibration and independent real-world validation remain open research problems.

## Reproduction

```bash
python -m pip install '.[empirical]'
python benchmarks/empirical_audit.py
```

Recorded environment: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, statsmodels 0.14.6. No raw data are redistributed in this repository.
