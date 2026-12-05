
from decimal import Decimal, localcontext
from itertools import permutations

import numpy as np
import pytest

from rbia import (
    ImprintModel,
    equivalent_histories,
    exponential_means,
    prior_sensitivity,
)


@pytest.mark.parametrize("scale", [1e10, 1e16, 1e100, 1e308])
def test_exact_opposing_imprints(scale):
    np.testing.assert_array_equal(
        exponential_means([scale], [[-scale]], [[0]], 0),
        [[0]],
    )


@pytest.mark.parametrize("terms", list(permutations([1e16, 1.0, -1e16])))
def test_small_imprint_survives_cancellation(terms):
    # The unit contribution must survive cancellation regardless
    # of the summation order of the larger opposing imprints.
    result = exponential_means(
        [0], [[v] for v in terms], [[0, 0, 0]], 0
    )
    np.testing.assert_array_equal(result, [[1]])


@pytest.mark.parametrize("age,strength,effect", [
    (0, 1.0, 1e308),
    (0, 1e-300, 1e300),
    (800, 1e300, 1.0),
    (1200, 1e308, -1e308),
    (1800, 1e308, 1e308),
    (2200, 1e308, 1e308),
    (0, 1e-300, 1e-300),
    (1e-323, 1.0, 1.0),
    (0, 1.0, 5e-324),
])
def test_scaled_decay_against_decimal(age, strength, effect):
    # Use higher-precision reference arithmetic to evaluate extreme
    # combinations of event strength, signature and exponential decay.
    with localcontext() as ctx:
        ctx.prec = 100
        expected = float(
            Decimal.from_float(strength)
            * Decimal.from_float(effect)
            * (-Decimal.from_float(float(age))).exp()
        )

    with np.errstate(all="raise"):
        actual = exponential_means(
            [0], [[effect]], [[age]], 1, [[strength]]
        )

    np.testing.assert_allclose(
        actual, [[expected]], rtol=5e-14, atol=0
    )


def test_masked_measurement_rejected():
    # Masked values must not silently become observed evidence
    # through implicit NumPy array conversion.
    model = ImprintModel([[0], [100]], 1)
    data = np.ma.array([[100.0]], mask=True)

    with pytest.raises(ValueError, match="masked array"):
        model.predict_proba(data)

    with pytest.raises(ValueError, match="masked array"):
        model.iter_predict_proba(data)

    with pytest.raises(ValueError, match="masked array"):
        prior_sensitivity(model, data, [1, 2])

    np.testing.assert_array_equal(
        model.predict_proba(data.filled(np.nan)),
        [[0.5, 0.5]],
    )


def test_masked_parameters_rejected():
    model = ImprintModel([[0], [1]], 1)

    with pytest.raises(ValueError, match="masked array"):
        ImprintModel(np.ma.array([[0], [1]], mask=True), 1)

    with pytest.raises(ValueError, match="masked array"):
        equivalent_histories(
            model, np.ma.array([True], mask=True)
        )


@pytest.mark.parametrize("value", [
    np.int64(2**53 + 1),
    np.int64(2**63 - 1),
    np.uint64(2**64 - 1),
])
def test_lossy_integer_rejected(value):
    # Integers that cannot be represented exactly in float64
    # must be rejected rather than silently rounded.
    with pytest.raises(ValueError, match="not exactly representable"):
        ImprintModel(np.array([[value]]), 1)


def test_exact_large_integer_allowed():
    # Some integers above 2**53 remain exactly representable.
    np.testing.assert_array_equal(
        ImprintModel([[2**54]], 1).means,
        [[float(2**54)]],
    )


def test_extended_precision_underflow():
    # Extended floating-point precision varies across platforms.
    if np.finfo(np.longdouble).tiny >= np.finfo(np.float64).tiny:
        pytest.skip("no wider long double exponent range")

    with pytest.raises(ValueError, match="below float64 precision"):
        ImprintModel(
            [[0], [1]],
            1,
            np.array(
                [1, np.finfo(np.longdouble).tiny],
                dtype=np.longdouble,
            ),
        )


def test_invalid_name_container():
    with pytest.raises(ValueError, match="sequence"):
        ImprintModel([[0]], 1, names=1)


def test_posterior_against_decimal_reference():
    # Compare the inference engine against a separate high-precision
    # posterior calculation across multiple numerical scales.
    rng = np.random.default_rng(414)

    for scale in [1e-6, 1.0, 1e6, 1e12]:
        for _ in range(10):
            means = rng.normal(size=(5, 4)) * scale
            noise = rng.uniform(0.2, 2, size=4) * scale
            weights = np.exp(rng.uniform(-50, 50, size=5))
            data = rng.normal(size=(8, 4)) * scale
            data[rng.random(data.shape) < 0.3] = np.nan

            with localcontext() as ctx:
                ctx.prec = 80
                dec = Decimal.from_float
                expected = []

                for x in data:
                    logp = []

                    for m, w in zip(means, weights, strict=True):
                        distance = sum(
                            (
                                ((dec(a) - dec(b)) / dec(s)) ** 2
                                for a, b, s in zip(
                                    x, m, noise, strict=True
                                )
                                if np.isfinite(a)
                            ),
                            Decimal(0),
                        )
                        logp.append(dec(w).ln() - distance / 2)

                    p = [(v - max(logp)).exp() for v in logp]
                    expected.append(
                        [float(v / sum(p)) for v in p]
                    )

            np.testing.assert_allclose(
                ImprintModel(
                    means, noise, weights
                ).predict_proba(data),
                expected,
                rtol=1e-12,
                atol=1e-15,
            )


def test_extended_precision_representable():
    np.testing.assert_array_equal(
        ImprintModel(
            np.array([[1]], dtype=np.longdouble), 1
        ).means,
        [[1]],
    )


def test_tiny_decay_after_large_cancellation():
    # A tiny decay produces a measurable residual between
    # two otherwise cancelling large-magnitude contributions.
    result = exponential_means([1e16], [[-1e16]], [[1e-16]], 1)

    with localcontext() as ctx:
        ctx.prec = 100
        expected = float(
            Decimal('1e16')
            * (1 - (-Decimal.from_float(1e-16)).exp())
        )

    np.testing.assert_allclose(
        result, [[expected]], rtol=1e-15, atol=0
    )


def test_individually_unrepresentable_contributions_accumulate():
    # Contributions below the float64 rounding threshold
    # can collectively produce a representable subnormal value.
    result = exponential_means(
        [0], [[5e-324], [5e-324]],
        [[0, 0]], 0, [[0.4, 0.4]],
    )
    np.testing.assert_array_equal(result, [[5e-324]])


def test_zero_contributions_in_decimal_fallback():
    result = exponential_means(
        [1e16], [[-1e16], [0], [3]],
        [[0, 0, 1e308]], 1,
    )
    np.testing.assert_array_equal(result, [[0]])
