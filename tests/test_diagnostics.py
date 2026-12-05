
import numpy as np
import pytest

from rbia import ImprintModel, equivalent_histories, prior_sensitivity


def test_equivalence_depends_on_observed_features():
    # Removing observed features can make previously distinguishable
    # historical hypotheses observationally equivalent.
    model = ImprintModel(
        [[1, 0], [1, 0], [1, 2], [2, 0]],
        1,
        names=["a", "b", "c", "d"],
    )
    assert equivalent_histories(model) == (("a", "b"),)
    assert equivalent_histories(model, [True, False]) == (("a", "b", "c"),)
    assert equivalent_histories(model, [False, False]) == (("a", "b", "c", "d"),)
    assert equivalent_histories(ImprintModel([[0], [1]], 1)) == ()


@pytest.mark.parametrize("mask", [[True], [0, 1], [[True, False]]])
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        equivalent_histories(ImprintModel([[0, 0], [1, 1]], 1), mask)


def test_prior_sensitivity():
    # Identical likelihoods reduce posterior sensitivity to the
    # total variation distance between the two prior distributions.
    model = ImprintModel([[0], [0]], 1, [1, 3])
    np.testing.assert_allclose(
        prior_sensitivity(model, [[0], [np.nan]], [3, 1]),
        [0.5, 0.5],
    )
    np.testing.assert_array_equal(
        prior_sensitivity(model, [[0]], [1, 3]), [0]
    )
    np.testing.assert_allclose(
        prior_sensitivity(model, [[0]], [1, 0]), [0.75]
    )


def test_sensitivity_batches_and_empty_data():
    # Sensitivity measurements must remain invariant to batch size.
    model = ImprintModel([[0], [1]], 1)
    x = np.linspace(-3, 3, 25).reshape(-1, 1)
    np.testing.assert_array_equal(
        prior_sensitivity(model, x, [2, 1], batch_size=3),
        prior_sensitivity(model, x, [2, 1]),
    )
    assert prior_sensitivity(
        model, np.empty((0, 1)), [2, 1]
    ).shape == (0,)
