
import numpy as np
import pytest

from rbia import exponential_means


def test_exponential_multi_event():
    # A decay rate of ln(2) halves each event's imprint per time unit.
    result = exponential_means(
        [10, 20], [[2, -4], [5, 6]], [[0, 0], [1, 2]],
        [np.log(2), np.log(2)], [[0, 0], [2, 1]],
    )
    np.testing.assert_allclose(result, [[10, 20], [13.25, 17.5]])


def test_zero_decay_and_extreme_decay():
    result = exponential_means([2], [[3]], [[0], [1e308]], 0)
    np.testing.assert_allclose(result, [[5], [5]])
    result = exponential_means([2], [[3]], [[1e308]], 1e308)
    np.testing.assert_array_equal(result, [[2]])


def test_log_domain_strength():
    # The decay factor underflows in float64, but its product
    # with a sufficiently large event strength remains representable.
    result = exponential_means([0], [[1]], [[800]], 1, [[1e300]])
    np.testing.assert_allclose(
        result, [[np.exp(np.log(1e300) - 800)]], rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("kwargs", [
    {"baseline": []}, {"baseline": [[1]]}, {"signatures": [[1, 2]]},
    {"signatures": []}, {"ages": [1]}, {"ages": [[-1]]}, {"ages": [[np.inf]]},
    {"decay": -1}, {"decay": [1, 2]}, {"strengths": [[-1]]},
    {"strengths": [1]}, {"strengths": [[np.nan]]},
])
def test_invalid_inputs(kwargs):
    args = {"baseline": [0], "signatures": [[1]], "ages": [[1]], "decay": 1}
    args.update(kwargs)
    with pytest.raises(ValueError):
        exponential_means(**args)


def test_overflow():
    with pytest.raises(FloatingPointError):
        exponential_means([0], [[1e308]], [[0]], 1, [[10]])


def test_decay_before_large_signature_does_not_underflow():
    # Premature rounding of the decay factor would incorrectly erase
    # a small but representable negative imprint.
    result = exponential_means([0], [[-1e300]], [[800]], 1)
    np.testing.assert_allclose(
        result, [[-np.exp(np.log(1e300) - 800)]], rtol=1e-12, atol=0
    )
