import math
from decimal import Decimal, localcontext
from itertools import permutations

import numpy as np
import pytest

from rbia import ImprintModel, exponential_means, prior_sensitivity, simulate


@pytest.mark.parametrize("values", list(permutations([1e308, 1e308, -1e308])))
def test_representable_sum_despite_overflow(values):
    np.testing.assert_array_equal(
        exponential_means([values[0]], [[values[1]], [values[2]]], [[0, 0]], 0),
        [[1e308]],
    )


@pytest.mark.parametrize("age", [0, 1, 100, 1200])
def test_overflowing_individual_effects_cancel(age):
    np.testing.assert_array_equal(
        exponential_means([1], [[1e308], [-1e308]], [[age, age]], 1, [[1e308, 1e308]]),
        [[1]],
    )


def test_very_small_decay_leaves_representable_residual():
    tiny = float(np.nextafter(0.0, 1.0))
    result = exponential_means([0], [[1e308], [-1e308]], [[0, tiny]], tiny, [[1e308, 1e308]])
    with localcontext() as ctx:
        ctx.prec = 1500
        d = Decimal.from_float
        expected = float(d(1e308) ** 2 * (1 - (-(d(tiny) ** 2)).exp()))
    np.testing.assert_allclose(result, [[expected]], rtol=1e-14, atol=0)


@pytest.mark.parametrize("value", [2**53 + 1, np.uint64(2**64 - 1), True, np.bool_(False)])
def test_mixed_sequence_cannot_hide_invalid_value(value):
    with pytest.raises(ValueError):
        ImprintModel([[value, 1.0]], 1)


@pytest.mark.parametrize("names", [{"a", "b"}, {"a": 1, "b": 2}, b"ab", iter(["a", "b"])])
def test_unordered_or_one_shot_names_rejected(names):
    with pytest.raises(ValueError):
        ImprintModel([[0], [1]], 1, names=names)


def test_nested_masked_array_rejected():
    with pytest.raises(ValueError, match="masked array"):
        ImprintModel([[0], [1]], 1).predict_proba([np.ma.array([1.0], mask=True)])


def test_extended_precision_rounding_rejected():
    if np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps:
        pytest.skip("no extended precision")
    with pytest.raises(ValueError, match="not exactly representable"):
        ImprintModel([[np.longdouble(1) + np.finfo(np.longdouble).eps]], 1)


@pytest.mark.parametrize("scale", [1e50, 1e100, 1e200, 1e308])
def test_extreme_common_residual_preserves_small_difference(scale):
    model = ImprintModel([[0, 0], [0, 1]], 1, [1, 3])
    p = 3 * math.exp(-0.5) / (1 + 3 * math.exp(-0.5))
    np.testing.assert_allclose(model.predict_proba([[scale, 0]]), [[1-p, p]], atol=1e-15)


@pytest.mark.parametrize("scale", [1e50, 1e200, 1e308])
def test_extreme_midpoint(scale):
    model = ImprintModel([[-scale], [scale]], 1, [1, 2])
    np.testing.assert_allclose(model.predict_proba([[0]]), [[1/3, 2/3]])
    np.testing.assert_array_equal(model.predict_proba([[scale], [-scale]]), [[0, 1], [1, 0]])


def test_extreme_small_noise():
    tiny = float(np.nextafter(0., 1.))
    model = ImprintModel([[0], [tiny]], tiny)
    p = 1 / (1 + math.exp(-0.5))
    np.testing.assert_allclose(model.predict_proba([[0]]), [[p, 1-p]])
    np.testing.assert_array_equal(model.predict_proba([[1e308]]), [[0, 1]])


def test_minimum_prior_can_recover():
    tiny = float(np.nextafter(0., 1.))
    model = ImprintModel([[0], [100]], 1, [tiny, 1e308])
    assert model.prior[0] == 0 and np.isfinite(model.log_prior[0])
    np.testing.assert_array_equal(model.predict_proba([[0]]), [[1, 0]])
    model.log_prior[:] = 0
    assert model.log_prior[0] < -1000


def test_prior_sensitivity_subnormal_under_strict_settings():
    tiny = float(np.nextafter(0., 1.))
    model = ImprintModel([[0], [0]], 1, [tiny, 1])
    with np.errstate(all="raise"):
        result = prior_sensitivity(model, [[0]], [0, 1])
    assert result[0] == 0


def test_simulation_extreme_overflow_is_explicit():
    with pytest.raises(FloatingPointError, match="simulated measurement"):
        simulate(ImprintModel([[1e308]], 1e308), 100, seed=1)


def test_decimal_context_does_not_change_imprints():
    with localcontext() as ctx:
        ctx.prec = 3
        actual = exponential_means([0], [[1]], [[1]], 1)
    np.testing.assert_allclose(actual, [[math.exp(-1)]], rtol=1e-15)


@pytest.mark.parametrize("seed", range(12))
def test_independent_extreme_decimal_posteriors(seed):
    rng = np.random.default_rng(seed)
    magnitude = [1., 1e50, 1e150, 1e300][seed % 4]
    means = rng.normal(size=(4, 3))
    means[:, 0] = magnitude
    noise = np.array([1., 0.5, 2.])
    weights = np.exp(rng.uniform(-20, 20, size=4))
    data = rng.normal(size=(8, 3))
    data[:, 0] = -magnitude
    data[::3, 1] = np.nan
    model = ImprintModel(means, noise, weights)
    with localcontext() as ctx:
        ctx.prec = 750
        d = Decimal.from_float
        expected = []
        for row in data:
            values = [d(float(w)).ln() - sum(
                (((d(float(x))-d(float(m)))/d(float(s)))**2 / 2
                 for x, m, s in zip(row, mean, noise, strict=True) if not np.isnan(x)),
                Decimal(0),
            ) for mean, w in zip(means, weights, strict=True)]
            probs = [(v-max(values)).exp() for v in values]
            expected.append([float(p/sum(probs)) for p in probs])
    np.testing.assert_allclose(model.predict_proba(data), expected, rtol=1e-12, atol=1e-15)


def test_nested_numeric_array():
    model = ImprintModel([np.array([0, 1]), np.array([2, 3])], 1)
    np.testing.assert_array_equal(model.means, [[0, 1], [2, 3]])


def test_huge_python_integer_rejected():
    with pytest.raises(ValueError, match="not exactly representable"):
        ImprintModel([[10**400]], 1)


def test_scalar_name_array_rejected():
    with pytest.raises(ValueError, match="sequence"):
        ImprintModel([[0]], 1, names=np.array("a"))


def test_nested_non_numeric_value():
    with pytest.raises(ValueError, match="real numbers"):
        ImprintModel([["1", 2]], 1)


def test_simulation_intermediate_overflow_and_subnormal_rounding(monkeypatch):
    class FixedRNG:
        def choice(self, count, *, size, p):
            return np.zeros(size, dtype=np.intp)

        def normal(self, *, size):
            return np.broadcast_to([2., 0.5], size)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: FixedRNG())
    tiny = float(np.nextafter(0., 1.))
    model = ImprintModel([[-1e308, tiny]], [1e308, tiny])
    data, labels = simulate(model, 1)
    np.testing.assert_array_equal(data, [[1e308, 2*tiny]])
    np.testing.assert_array_equal(labels, [0])


def test_negative_likelihood_clamp_cannot_resurrect_impossible_history():
    tiny = float(np.nextafter(0., 1.))
    model = ImprintModel([[0], [100]], 1, [tiny, 1e308])
    result = model.predict_proba([[100]])
    np.testing.assert_array_equal(result, [[0, 1]])


def test_near_threshold_reference():
    model = ImprintModel([[0, 0], [0, 1]], 1)
    x = [[63.9, 0.500000001], [64.1, 0.500000001]]
    p = 1 / (1 + math.exp(0.000000001))
    np.testing.assert_allclose(model.predict_proba(x), [[p, 1-p]]*2, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("dtype", [object, bool, complex, str])
def test_unsupported_array_dtypes(dtype):
    with pytest.raises(ValueError, match="real numbers"):
        ImprintModel(np.array([[1]], dtype=dtype), 1)
