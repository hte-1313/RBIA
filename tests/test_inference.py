
import math

import numpy as np
import pytest

from rbia import ImprintModel


def reference(x, means, noise, weights):
    # Independent scalar implementation of Bayesian inference
    # used to verify the vectorised inference engine.
    values = []
    for mean, weight in zip(means, weights, strict=True):
        log_weight = math.log(weight) if weight else -math.inf
        distance = sum(
            ((a - b) / s) ** 2
            for a, b, s in zip(x, mean, noise, strict=True)
            if not math.isnan(a)
        )
        values.append(log_weight - distance / 2)

    scale = max(values)
    result = [math.exp(v - scale) for v in values]
    return np.array(result) / sum(result)


def test_hand_calculation():
    # Analytically derived posterior for two Gaussian hypotheses.
    model = ImprintModel([[0], [2]], 1, [3, 1])
    expected = 1 / (1 + 3 * math.exp(-2))
    np.testing.assert_allclose(
        model.predict_proba([[2]]), [[1 - expected, expected]]
    )


@pytest.mark.parametrize("seed", range(8))
def test_independent_reference(seed):
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(5, 4))
    noise = rng.uniform(0.3, 2, size=4)
    weights = rng.uniform(0.1, 1, size=5)
    weights[1] = 0
    data = rng.normal(size=(53, 4))
    data[rng.random(data.shape) < 0.3] = np.nan
    model = ImprintModel(means, noise, weights)
    expected = np.array(
        [reference(row, means, noise, weights) for row in data]
    )
    np.testing.assert_allclose(
        model.predict_proba(data, batch_size=7), expected, atol=1e-14
    )


def test_missing_and_zero_prior():
    # Without observed evidence, the posterior must equal the prior.
    model = ImprintModel([[1, 2], [2, 3], [3, 4]], 1, [2, 0, 3])
    np.testing.assert_allclose(
        model.predict_proba([[np.nan, np.nan]]), [[0.4, 0, 0.6]]
    )
    assert model.predict_proba([[2, 3]])[0, 1] == 0

    # Marginalising a missing feature must agree with removing it
    # entirely from the independent Gaussian observation model.
    partial = model.predict_proba([[1, np.nan]])
    reduced = ImprintModel(
        [[1], [2], [3]], 1, [2, 0, 3]
    ).predict_proba([[1]])
    np.testing.assert_allclose(partial, reduced)


def test_equivalent_histories_preserve_prior_odds():
    # Identical likelihoods must preserve the original prior odds.
    model = ImprintModel([[1, 2], [1, 2], [0, 0]], 1, [1, 3, 2])
    result = model.predict_proba([[1, 2], [0, 0], [10, -10]])
    np.testing.assert_allclose(result[:, 1], 3 * result[:, 0])


def test_extreme_likelihoods_and_weights():
    model = ImprintModel(
        [[0], [1], [1]], 1, [1e-300, 1e300, 1e300]
    )
    np.testing.assert_allclose(
        model.predict_proba([[10000]]), [[0, 0.5, 0.5]]
    )
    model = ImprintModel([[0], [0]], 1, [1, 3])
    np.testing.assert_allclose(
        model.predict_proba([[1e150]]), [[0.25, 0.75]]
    )


def test_distant_anchor_does_not_erase_close_candidate_odds():
    # An extremely distant hypothesis must not destroy the
    # likelihood contrast between two nearby hypotheses.
    model = ImprintModel([[0, 0], [1e10, 0], [1e10, 1]], 1)
    expected = 1 / (1 + math.exp(-0.5))
    np.testing.assert_allclose(
        model.predict_proba([[1e10, 0]]),
        [[0, expected, 1 - expected]],
    )


def test_large_prior_ratio_can_be_overcome():
    # Strong likelihood evidence must overcome an extreme but
    # nonzero opposing prior probability.
    model = ImprintModel([[0], [100]], 1, [1e-300, 1e300])
    np.testing.assert_allclose(model.predict_proba([[0]]), [[1, 0]])


def test_batching_empty_input_and_permutation():
    model = ImprintModel([[0, 1], [2, 3]], [1, 2])
    x = np.arange(42).reshape(21, 2)
    full = model.predict_proba(x)
    np.testing.assert_array_equal(
        full,
        np.concatenate(list(model.iter_predict_proba(x, batch_size=4))),
    )
    np.testing.assert_array_equal(
        full[::-1], model.predict_proba(x[::-1])
    )
    assert model.predict_proba(np.empty((0, 2))).shape == (0, 2)
    assert list(model.iter_predict_proba(np.empty((0, 2)))) == []


def test_feature_and_history_permutation():
    # Consistent reordering of features and hypotheses must not
    # alter their corresponding posterior probabilities.
    x = [[0.4, 1.2], [np.nan, 3.1]]
    model = ImprintModel([[0, 0], [1, 2]], [0.5, 2], [2, 3])
    other = ImprintModel([[2, 1], [0, 0]], [2, 0.5], [3, 2])
    np.testing.assert_allclose(
        model.predict_proba(x),
        other.predict_proba(np.array(x)[:, ::-1])[:, ::-1],
    )


def test_model_owns_parameters():
    # External mutation must not change the fitted model parameters
    # or the posterior probabilities they produce.
    means = np.array([[0.0], [2.0]])
    noise = np.array([1.0])
    prior = np.array([0.2, 0.8])
    names = ["a", "b"]
    model = ImprintModel(means, noise, prior, names)
    before = model.predict_proba([[0]])
    means[:] = 99
    noise[:] = 99
    prior[:] = 99
    names[0] = "changed"
    model.means[:] = 99
    model.noise[:] = 99
    model.prior[:] = 99
    np.testing.assert_array_equal(model.predict_proba([[0]]), before)
    assert model.names == ("a", "b")


@pytest.mark.parametrize(
    "means", [[], [1, 2], [[], []], [[np.nan]], [[np.inf]], [[1j]], [["1"]]]
)
def test_invalid_means(means):
    with pytest.raises(ValueError):
        ImprintModel(means, 1)


@pytest.mark.parametrize("noise", [0, -1, np.nan, np.inf, [1, 2]])
def test_invalid_noise(noise):
    with pytest.raises(ValueError):
        ImprintModel([[0], [1]], noise)


@pytest.mark.parametrize(
    "prior", [[0, 0], [-1, 2], [1], [np.inf, 1], [np.nan, 1]]
)
def test_invalid_prior(prior):
    with pytest.raises(ValueError):
        ImprintModel([[0], [1]], 1, prior)


@pytest.mark.parametrize(
    "names", ["ab", ["a"], ["a", "a"], ["a", " "], [1, 2]]
)
def test_invalid_names(names):
    with pytest.raises(ValueError):
        ImprintModel([[0], [1]], 1, names=names)


@pytest.mark.parametrize(
    "data", [[1], [[1, 2]], [[np.inf]], [[-np.inf]], [[1j]], [["1"]]]
)
def test_invalid_data(data):
    with pytest.raises(ValueError):
        ImprintModel([[0], [1]], 1).predict_proba(data)


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_batch_size(size):
    model = ImprintModel([[0], [1]], 1)
    with pytest.raises(ValueError):
        model.predict_proba([[0]], batch_size=size)
    with pytest.raises(ValueError):
        model.iter_predict_proba([[0]], batch_size=size)


def test_numerical_overflow_is_not_silent():
    model = ImprintModel([[0], [1e308]], 1)
    np.testing.assert_array_equal(
        model.predict_proba([[0]]), [[1, 0]]
    )


def test_unobserved_extreme_features_do_not_overflow():
    # Missing features must be excluded before their extreme
    # expected values can cause numerical overflow.
    model = ImprintModel([[0, -1e308], [1, 1e308]], 1)
    expected = ImprintModel([[0], [1]], 1).predict_proba([[0.2]])
    np.testing.assert_array_equal(
        model.predict_proba([[0.2, np.nan]]), expected
    )


def test_single_supported_history():
    model = ImprintModel([[-1e308], [1e308]], 1, [1, 0])
    np.testing.assert_array_equal(
        model.predict_proba([[1e308], [np.nan]]), [[1, 0], [1, 0]]
    )


def test_memmap_batching(tmp_path):
    # Verify that disk-backed observations produce the same
    # posterior probabilities as in-memory observations.
    path = tmp_path / "data.npy"
    x = np.arange(100, dtype=np.float32).reshape(50, 2)
    np.save(path, x)
    model = ImprintModel([[0, 0], [20, 20]], 3)
    data = np.load(path, mmap_mode="r")
    expected = model.predict_proba(x)
    np.testing.assert_array_equal(
        np.concatenate(list(model.iter_predict_proba(data, batch_size=3))),
        expected,
    )


def test_strict_numpy_error_settings():
    with np.errstate(all="raise"):
        model = ImprintModel([[0], [100]], 1, [1e-300, 1e300])
        np.testing.assert_array_equal(
            model.predict_proba([[0]]), [[1, 0]]
        )
        np.testing.assert_array_equal(model.prior, [0, 1])


def test_ill_conditioned_near_tie_is_resolved():
    # The exact squared-distance difference is two despite the
    # enormous shared magnitude of both squared distances.
    model = ImprintModel([[0, 0], [1, -1]], 1)
    p = 1 / (1 + math.exp(-1))
    np.testing.assert_allclose(
        model.predict_proba([[1e150, 1e150]]), [[p, 1 - p]]
    )
