
"""Empirical evaluation of RBIA on real-world classification datasets.

Assess posterior accuracy, predictive performance and robustness to
missing observations using grouped cross-validation and independent
statistical reference calculations.

These experiments evaluate probabilistic classification under the
specified Gaussian model rather than establish historical identifiability.
"""

import hashlib
import json

import numpy as np
import scipy
import sklearn
import statsmodels.api as sm
from scipy.special import softmax
from scipy.stats import norm
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from rbia import ImprintModel, exponential_means


def datasets():
    """Yield feature matrices and class labels for the benchmark datasets."""
    for name, loader in (
        ("wine", load_wine),
        ("breast_cancer", load_breast_cancer),
    ):
        x, y = loader(return_X_y=True)
        yield name, x, y

    # Convert the survey outcome into a binary classification target.
    fair = sm.datasets.fair.load_pandas().data
    yield (
        "fair_survey",
        fair.drop(columns="affairs").to_numpy(),
        (fair["affairs"].to_numpy() > 0).astype(int),
    )


def metrics(y, p):
    """Calculate classification and probabilistic prediction metrics."""
    prediction = p.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, prediction)
        ),
        "log_loss": float(
            log_loss(y, p, labels=np.arange(p.shape[1]))
        ),
        "brier_multiclass": float(
            np.mean(
                np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1)
            )
        ),
    }


def evaluate(x, y, seed=1729):
    """Evaluate one dataset using grouped out-of-fold predictions."""
    k = len(np.unique(y))

    # Keep identical feature rows within the same cross-validation
    # group to prevent duplicate observations crossing fold boundaries.
    _, groups = np.unique(x, axis=0, return_inverse=True)
    cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=seed
    )

    rng = np.random.default_rng(seed)
    rates = (0.0, 0.2, 0.5, 1.0)

    results = {
        rate: {
            name: np.empty((len(y), k))
            for name in ("rbia", "logistic", "prior")
        }
        for rate in rates
    }

    seen = np.zeros(len(y), dtype=int)
    max_error = 0.0

    for train, test in cv.split(x, y, groups):
        assert not np.intersect1d(groups[train], groups[test]).size
        seen[test] += 1

        # Fit preprocessing exclusively on training observations
        # to prevent information leakage from the held-out fold.
        scaler = StandardScaler().fit(x[train])
        a, b = scaler.transform(x[train]), scaler.transform(x[test])
        labels = y[train]

        # Estimate empirical class priors, class-conditional means
        # and shared diagonal Gaussian measurement noise.
        weights = np.bincount(labels, minlength=k) / len(train)
        centers = np.stack(
            [a[labels == i].mean(axis=0) for i in range(k)]
        )
        noise = np.sqrt(
            np.maximum(
                np.mean((a - centers[labels]) ** 2, axis=0),
                1e-12,
            )
        )

        # Encode class centroids as zero-age, unit-strength imprints
        # to evaluate RBIA within a supervised classification setting.
        means = exponential_means(
            np.zeros(a.shape[1]),
            centers,
            np.zeros((k, k)),
            0,
            np.eye(k),
        )

        model = ImprintModel(means, noise, weights)
        logistic = LogisticRegression(max_iter=2000).fit(a, labels)

        # Reuse uniform draws across missingness rates so that
        # higher rates produce nested sets of missing measurements.
        uniforms = rng.random(b.shape)

        for rate in rates:
            masked = np.where(uniforms < rate, np.nan, b)
            p = model.predict_proba(masked, batch_size=127)

            # Independently reconstruct the Gaussian posterior using
            # SciPy, marginalising missing features from the likelihood.
            terms = norm.logpdf(
                masked[:, None, :], loc=centers, scale=noise
            )
            reference = softmax(
                np.nansum(terms, axis=2) + np.log(weights),
                axis=1,
            )

            np.testing.assert_allclose(
                p, reference, rtol=2e-11, atol=2e-12
            )
            np.testing.assert_allclose(
                p.sum(axis=1), 1, atol=2e-15
            )

            max_error = max(
                max_error, float(np.max(np.abs(p-reference)))
            )

            # Logistic regression uses zero imputation in standardised
            # feature space, while RBIA marginalises missing features.
            results[rate]["rbia"][test] = p
            results[rate]["logistic"][test] = logistic.predict_proba(
                np.nan_to_num(masked)
            )
            results[rate]["prior"][test] = weights

            # With no observed features, posterior probabilities
            # must reduce to the training-fold prior distribution.
            if rate == 1:
                np.testing.assert_allclose(
                    p,
                    np.broadcast_to(weights, p.shape),
                    atol=2e-15,
                )

    # Every observation must receive exactly one held-out prediction.
    assert np.all(seen == 1)

    return {
        "rows": len(y),
        "features": x.shape[1],
        "class_counts": np.bincount(y).tolist(),
        "unique_feature_rows": len(np.unique(groups)),
        "folds": 5,
        "seed": seed,

        # Hash canonical little-endian numerical representations
        # to identify the exact dataset used in the experiment.
        "data_sha256": hashlib.sha256(
            np.asarray(x, dtype="<f8").tobytes()
            + np.asarray(y, dtype="<i8").tobytes()
        ).hexdigest(),

        "max_reference_absolute_error": max_error,
        "metrics": {
            str(rate): {
                name: metrics(y, p)
                for name, p in values.items()
            }
            for rate, values in results.items()
        },
    }


def run():
    """Run all empirical benchmarks and record dependency versions."""
    return {
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "statsmodels": sm.__version__,
        },
        "datasets": {
            name: evaluate(x, y)
            for name, x, y in datasets()
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
