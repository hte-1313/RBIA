
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Standard floating-point array type used throughout the library.
FloatArray = NDArray[np.float64]


def _check_sequence(value: object, name: str) -> None:
    """Recursively validate numerical sequences before array conversion.

    Detect unsupported values and potential precision loss before NumPy
    implicitly converts mixed numerical types into a common data type.
    """

    # Require missing measurements to be represented explicitly.
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} must not be a masked array; use NaN explicitly")

    # Inspect nested sequences before implicit numerical coercion.
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_sequence(item, name)

    elif isinstance(value, np.ndarray):
        real(value, name, missing=True)

    # Boolean values are not accepted as numerical measurements.
    elif isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must contain real numbers, not booleans")

    elif isinstance(value, Integral):
        # Verify that conversion to float64 preserves the integer exactly.
        try:
            exact = int(float(value)) == int(value)
        except (OverflowError, ValueError):
            exact = False

        if not exact:
            raise ValueError(
                f"{name} contains integers not exactly representable as float64"
            )

    # Validate extended-precision floating-point values before conversion.
    elif isinstance(value, np.floating) and value.dtype.itemsize > 8:
        real(np.asarray(value), name, missing=True)

    elif not isinstance(value, (float, np.floating)):
        raise ValueError(f"{name} must contain real numbers")


def numeric(value: ArrayLike, name: str) -> NDArray:
    """Validate and convert supported numerical inputs into NumPy arrays.

    Parameters
    ----------
    value : array-like
        Numerical input requiring validation.
    name : str
        Parameter identifier used in validation error messages.

    Returns
    -------
    numpy.ndarray
        Array containing signed integers, unsigned integers or
        floating-point values.

    Raises
    ------
    ValueError
        If the input contains unsupported numerical types, masked
        arrays or sequence values that would lose precision during
        conversion.

    Notes
    -----
    This function validates numerical types without universally enforcing
    finite values or converting the resulting array to float64.
    """

    # Reject masked arrays before NumPy can discard their missingness mask.
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} must not be a masked array; use NaN explicitly")

    # Validate individual sequence elements before array construction.
    if isinstance(value, (list, tuple)):
        _check_sequence(value, name)

    # Restrict implicit conversion to explicitly supported input types.
    if not isinstance(
        value,
        (np.ndarray, list, tuple, range, Integral, float, np.floating),
    ):
        raise ValueError(
            f"{name} must be a numeric NumPy array, list, tuple, range or scalar; convert explicitly"
        )

    array = np.asarray(value)

    # Accept only signed integers, unsigned integers and real floats.
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")

    return array


def real(
    value: ArrayLike, name: str, *, missing: bool = False
) -> FloatArray:
    """Convert numerical inputs into validated float64 arrays.

    Parameters
    ----------
    value : array-like
        Numerical input requiring conversion and validation.
    name : str
        Parameter identifier used in validation error messages.
    missing : bool, default=False
        Whether NaN values are permitted as missing observations.
        Infinite values are never permitted.

    Returns
    -------
    numpy.ndarray
        Validated array represented using float64 precision.

    Raises
    ------
    ValueError
        If the input contains invalid values or fails the numerical
        representability checks.
    FloatingPointError
        If numerical conversion encounters overflow or another
        invalid floating-point operation.

    Notes
    -----
    Integer and extended-precision floating-point inputs are checked
    for representability to mitigate silent information loss during
    conversion to float64.
    """

    original = numeric(value, name)

    # Reject overflow and invalid numerical operations while allowing
    # underflow to be handled by the explicit precision checks below.
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        array = original.astype(np.float64, copy=False)

        # Check large integers through a round-trip conversion.
        if original.dtype.kind in "iu" and original.dtype.itemsize > 4:
            try:
                exact = np.array_equal(
                    original, array.astype(original.dtype)
                )
            except FloatingPointError:
                exact = False

            if not exact:
                raise ValueError(
                    f"{name} contains integers not exactly representable as float64"
                )

        # Detect information loss when reducing extended precision.
        if original.dtype.kind == "f" and original.dtype.itemsize > 8:
            # Reject nonzero values that underflow to zero.
            if np.any((original != 0) & (array == 0)):
                raise ValueError(
                    f"{name} contains nonzero values below float64 precision"
                )

            # Verify that finite values survive round-trip conversion.
            if np.any(
                np.isfinite(original)
                & (original != array.astype(original.dtype))
            ):
                raise ValueError(
                    f"{name} contains values not exactly representable as float64"
                )

    # Permit NaN only when missing observations are explicitly supported.
    valid = ~np.isinf(array) if missing else np.isfinite(array)

    if not np.all(valid):
        raise ValueError(f"{name} contains invalid values")

    return array


def integer(value: int, name: str, minimum: int) -> int:
    """Validate an integer parameter against a specified lower bound.

    Parameters
    ----------
    value : int
        Integer parameter requiring validation.
    name : str
        Parameter identifier used in validation error messages.
    minimum : int
        Smallest permitted integer value.

    Returns
    -------
    int
        Validated Python integer.

    Raises
    ------
    ValueError
        If the supplied value is Boolean, nonintegral or below the
        required minimum.
    """

    # Reject Boolean values despite their inheritance from Python int.
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")

    return int(value)


def log_prior(prior: ArrayLike | None, size: int) -> FloatArray:
    """Construct a normalised prior distribution in logarithmic space.

    Parameters
    ----------
    prior : array-like of shape (n_histories,), optional
        Nonnegative prior weights assigned to historical hypotheses.
        At least one weight must be strictly positive.
        When None, a uniform prior distribution is constructed.
    size : int
        Number of candidate historical hypotheses. The caller must
        supply a positive integer.

    Returns
    -------
    numpy.ndarray of shape (n_histories,)
        Normalised logarithmic prior probabilities. Histories with
        zero prior weight are represented by negative infinity.

    Raises
    ------
    ValueError
        If prior weights contain invalid values, incompatible
        dimensions, negative weights or no positive weight.

    Notes
    -----
    Logarithmic normalisation avoids directly summing potentially
    extreme prior weights in linear probability space.

    Binary mantissa and exponent decomposition preserves numerical
    stability across a wide range of representable prior weights.
    """

    # Construct a uniform logarithmic prior when none is specified.
    if prior is None:
        return np.full(size, -np.log(size))

    weights = real(prior, "prior")

    # Require one valid nonnegative weight per historical hypothesis.
    if (
        weights.shape != (size,)
        or np.any(weights < 0)
        or not np.any(weights > 0)
    ):
        raise ValueError(
            "prior must contain one nonnegative weight per history"
        )

    # Decompose weights into binary mantissas and exponents.
    # This allows relative logarithmic weights to be calculated
    # without directly dividing extremely large or small values.
    fraction, exponent = np.frexp(weights)

    logs = np.full(size, -np.inf)
    positive = weights > 0

    # Zero-weight histories retain negative infinity in log space.
    logs[positive] = (
        np.log(fraction[positive])
        + (
            exponent[positive] - exponent[positive].max()
        ) * np.log(2.0)
    )

    # Centre the logarithmic weights before normalisation.
    logs -= np.max(logs)

    # Apply log-sum-exp normalisation to construct the prior.
    with np.errstate(under="ignore"):
        return logs - np.logaddexp.reduce(logs)
