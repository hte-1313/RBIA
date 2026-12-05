
import math

import numpy as np
import pytest

from rbia import ImprintModel, equivalent_histories, prior_sensitivity


class ImplicitArray:
    def __array__(self, dtype=None, copy=None):
        # Simulate an implicit conversion that conceals integer
        # precision loss before input validation.
        return np.array([[float(2**53 + 1)]], dtype=dtype)


def test_implicit_coercion_rejected():
    with pytest.raises(ValueError, match="convert explicitly"):
        ImprintModel(ImplicitArray(), 1)
    with pytest.raises(ValueError, match = "convert explicitly"):
        ImprintModel([[0]], 1).predict_proba(ImplicitArray())


@pytest.mark.parametrize("mask", [
    [np.ma.array(True, mask=True)],
    (np.ma.masked,),
    [1],
    [None],
])
def test_nested_mask_rejected(mask):
    with pytest.raises(ValueError, match="Boolean mask"):
        equivalent_histories(ImprintModel([[0], [0]], 1), mask)


def test_common_features_cancel_without_exact_fallback(monkeypatch):
    # Features shared by all supported hypotheses must cancel
    # without invoking expensive exact rational arithmetic.
    def forbidden(*args):
        raise AssertionError("unnecessary rational fallback")

    monkeypatch.setattr(ImprintModel, "_exact_contrasts", forbidden)
    means = [[1e308, 0], [1e308, 1], [-1e308, 7]]
    model = ImprintModel(means, [1e-300, 1], [1, 1, 0])
    p = 1 / (1 + math.exp(-0.5))

    np.testing.assert_allclose(
        model.predict_proba([[-1e308, 0], [np.nan, 0]]),
        [[p, 1-p, 0]] * 2,
    )


def test_alternative_support_recomputes_informative_features():
    # Changing prior support can make previously uninformative
    # features relevant to posterior inference.
    model = ImprintModel(
        [[0, 0], [0, 1], [100, 0]], 1, [1, 1, 0]
    )
    x = [[100, 0]]

    np.testing.assert_allclose(
        prior_sensitivity(model, x, [1, 1, 1]), [1]
    )


def test_invalid_common_feature_is_not_ignored():
    # Input validation must precede the elimination of
    # features that do not distinguish supported hypotheses.
    model = ImprintModel([[0, 0], [0, 1]], 1)

    with pytest.raises(ValueError, match = "invalid values"):
        model.predict_proba([[np.inf, 1]])


@pytest.mark.parametrize("seed", range(10))
def test_permutation_and_batch_invariance(seed):
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(6, 12))
    noise = rng.uniform(.1, 3, 12)
    prior = rng.uniform(.1, 1, 6)
    data = rng.normal(size=(53, 12))
    data[rng.random(data.shape) < .3] = np.nan
    order = rng.permutation(12)
    classes = rng.permutation(6)

    p = ImprintModel(means, noise, prior).predict_proba(
        data, batch_size=7
    )
    q = ImprintModel(
        means[classes][:, order],
        noise[order],
        prior[classes],
    ).predict_proba(data[:, order], batch_size=31)

    np.testing.assert_allclose(
        p[:, classes], q, rtol=2e-12, atol=1e-14
    )
