
import numpy as np
import pytest

from rbia import ImprintModel, simulate


def test_reproducibility_and_missing_values():
    model = ImprintModel([[0, 1], [2, 3]], 1, [1, 2])
    x, labels = simulate(model, 2000, seed=19, missing_rate=0.25)
    y, other = simulate(model, 2000, seed=19, missing_rate=0.25)

    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(labels, other)

    # Allow finite-sample variation around the specified missing
    # probability and historical prior distribution.
    assert abs(np.isnan(x).mean() - 0.25) < 0.03
    assert abs((labels == 1).mean() - 2 / 3) < 0.04

    assert np.isnan(
        simulate(model, 8, seed=0, missing_rate=1)[0]
    ).all()
    assert simulate(model, 0, seed=0)[0].shape == (0, 2)


def test_calibration_and_recovery_under_known_model():
    model = ImprintModel([[0, 0], [3, 2]], 1, [2, 1])
    x, labels = simulate(model, 40000, seed=123, missing_rate=0.2)
    posterior = model.predict_proba(x)

    assert (posterior.argmax(axis=1) == labels).mean() > 0.85

    # Assess empirical calibration by comparing predicted probabilities
    # against observed event frequencies within probability intervals.
    for low, high in zip(
        np.linspace(0, 0.8, 5),
        np.linspace(0.2, 1, 5),
        strict=True,
    ):
        p = posterior[:, 1]

        # Include probability one in the final interval while
        # preventing overlap between adjacent intervals.
        mask = (p >= low) & (p < high if high < 1 else p <= high)

        assert mask.sum() > 100
        assert abs(
            (labels[mask] == 1).mean() - p[mask].mean()
        ) < 0.06

    # Verify that posterior predictions improve upon the prior-only
    # baseline under the Brier scoring rule.
    brier = np.mean((posterior[:, 1] - (labels == 1)) ** 2)
    assert brier < np.mean((1 / 3 - (labels == 1)) ** 2)


@pytest.mark.parametrize("kwargs", [
    {"n": -1},
    {"n": True},
    {"seed": -1},
    {"missing_rate": 2},
    {"missing_rate": np.nan},
    {"missing_rate": [0.1]},
])
def test_invalid_simulation(kwargs):
    args = {"n": 5}
    args.update(kwargs)
    with pytest.raises(ValueError):
        simulate(ImprintModel([[0]], 1), **args)


def test_default_seed_and_single_history():
    data, labels = simulate(ImprintModel([[0]], 1), 8)
    assert data.shape == (8, 1)
    assert np.all(labels == 0)
