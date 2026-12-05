from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _check_sequence(value: object, name: str) -> None:
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} must not be a masked array; use NaN explicitly")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_sequence(item, name)
    elif isinstance(value, np.ndarray):
        real(value, name, missing=True)
    elif isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must contain real numbers, not booleans")
    elif isinstance(value, Integral):
        try:
            exact = int(float(value)) == int(value)
        except (OverflowError, ValueError):
            exact = False
        if not exact:
            raise ValueError(f"{name} contains integers not exactly representable as float64")
    elif isinstance(value, np.floating) and value.dtype.itemsize > 8:
        real(np.asarray(value), name, missing=True)
    elif not isinstance(value, (float, np.floating)):
        raise ValueError(f"{name} must contain real numbers")


def numeric(value: ArrayLike, name: str) -> NDArray:
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} must not be a masked array; use NaN explicitly")
    if isinstance(value, (list, tuple)):
        _check_sequence(value, name)
    if not isinstance(value, (np.ndarray, list, tuple, range, Integral, float, np.floating)):
        raise ValueError(f"{name} must be a numeric NumPy array, list, tuple, range or scalar; convert explicitly")
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    return array


def real(value: ArrayLike, name: str, *, missing: bool = False) -> FloatArray:
    original = numeric(value, name)
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        array = original.astype(np.float64, copy=False)
        if original.dtype.kind in "iu" and original.dtype.itemsize > 4:
            try:
                exact = np.array_equal(original, array.astype(original.dtype))
            except FloatingPointError:
                exact = False
            if not exact:
                raise ValueError(f"{name} contains integers not exactly representable as float64")
        if original.dtype.kind == "f" and original.dtype.itemsize > 8:
            if np.any((original != 0) & (array == 0)):
                raise ValueError(f"{name} contains nonzero values below float64 precision")
            if np.any(np.isfinite(original) & (original != array.astype(original.dtype))):
                raise ValueError(f"{name} contains values not exactly representable as float64")
    valid = ~np.isinf(array) if missing else np.isfinite(array)
    if not np.all(valid):
        raise ValueError(f"{name} contains invalid values")
    return array


def integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def log_prior(prior: ArrayLike | None, size: int) -> FloatArray:
    if prior is None:
        return np.full(size, -np.log(size))
    weights = real(prior, "prior")
    if weights.shape != (size,) or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("prior must contain one nonnegative weight per history")
    fraction, exponent = np.frexp(weights)
    logs = np.full(size, -np.inf)
    positive = weights > 0
    logs[positive] = np.log(fraction[positive]) + (exponent[positive] - exponent[positive].max()) * np.log(2.0)
    logs -= np.max(logs)
    with np.errstate(under="ignore"):
        return logs - np.logaddexp.reduce(logs)
