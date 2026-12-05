
import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray
from .inference import ImprintModel


def equivalent_histories(
    model: ImprintModel, observed: ArrayLike | None = None
) -> tuple[tuple[str, ...], ...]:
    """Identify observationally equivalent candidate historical hypotheses.

    Two histories are observationally equivalent when their expected
    feature values are identical across the available measurements,
    given the model's shared Gaussian noise distribution.

    Parameters
    ----------
    model : ImprintModel
        Bayesian historical inference model containing candidate
        histories and their expected feature values.

    observed : array-like of bool, optional
        Boolean mask identifying available features. True indicates
        an observed feature, while False indicates an unavailable
        feature. Defaults to all features being observed.

    Returns
    -------
    tuple of tuple of str
        Groups of historical hypothesis labels with identical expected
        values across the selected features. Histories without an
        equivalent counterpart are excluded.

    Raises
    ------
    ValueError
        If the observation mask is not Boolean, contains masked values
        or has incompatible dimensions.

    Notes
    -----
    Observationally equivalent histories cannot be distinguished
    through their likelihoods under the specified observation model.
    Differences in their posterior probabilities therefore arise
    from their prior probabilities.

    This diagnostic detects exact equality rather than approximate
    similarity or general statistical non-identifiability.
    """

    # Reject masked arrays to prevent unavailable measurements
    # from being silently interpreted as observed features.
    if np.ma.isMaskedArray(observed):
        raise ValueError("observed must not be a masked array")

    # Require an explicitly Boolean observation mask rather than
    # implicitly converting numerical values into Boolean indicators.
    if observed is not None and not (
        isinstance(observed, np.ndarray)
        or (
            isinstance(observed, (list, tuple))
            and all(isinstance(v, (bool, np.bool_)) for v in observed)
        )
    ):
        raise ValueError("observed must be a Boolean mask over features")

    means = model.means

    # Assume complete feature availability when no mask is supplied.
    mask = (
        np.ones(means.shape[1], dtype=bool)
        if observed is None
        else np.asarray(observed)
    )

    # Ensure the observation mask corresponds exactly to the
    # feature dimensions of the historical inference model.
    if mask.dtype.kind != "b" or mask.shape != (means.shape[1],):
        raise ValueError("observed must be a Boolean mask over features")

    groups: dict[tuple[float, ...], list[str]] = {}

    # Group histories by their expected values on observed features.
    # Identical feature vectors imply identical Gaussian likelihoods
    # because measurement noise is shared across histories.
    for label, row in zip(model.names, means[:, mask], strict=True):
        groups.setdefault(tuple(row), []).append(label)

    # Retain only groups containing observationally equivalent histories.
    return tuple(
        tuple(group) for group in groups.values() if len(group) > 1
    )


def prior_sensitivity(
    model: ImprintModel,
    data: ArrayLike,
    alternative_prior: ArrayLike,
    *,
    batch_size: int = 4096,
) -> FloatArray:
    """Measure posterior sensitivity to alternative prior assumptions.

    Compare posterior probability distributions obtained using the
    original and alternative priors through total variation distance.

    For posterior distributions p and q, the distance is defined as:

        TV(p, q) = 0.5 * sum(abs(p - q))

    Parameters
    ----------
    model : ImprintModel
        Original Bayesian historical inference model.

    data : array-like of shape (n_observations, n_features)
        Observed feature measurements. Missing measurements may
        be represented by NaN.

    alternative_prior : array-like of shape (n_histories,)
        Alternative nonnegative prior weights assigned to the same
        candidate historical hypotheses.

    batch_size : int, default=4096
        Maximum number of observations processed per inference batch.

    Returns
    -------
    numpy.ndarray of shape (n_observations,)
        Total variation distance between the original and revised
        posterior distributions for each observation.

        Values range from zero, indicating identical posterior
        distributions, to one, indicating disjoint posterior
        probability distributions.

    Notes
    -----
    Expected feature values, measurement noise and historical labels
    remain unchanged. Only the prior distribution is varied.

    High sensitivity indicates that the chosen change in prior
    assumptions materially affects the inferred historical probabilities.

    Low sensitivity to one alternative prior does not establish
    robustness to all possible prior distributions.

    Batch processing limits intermediate memory consumption without
    allocating two complete posterior probability matrices.
    """

    # Construct an alternative model while preserving the original
    # likelihood parameters and ordering of historical hypotheses.
    alternative = ImprintModel(
        model.means,
        model.noise,
        alternative_prior,
        model.names,
    )

    # Generate posterior distributions lazily for both prior models.
    original = model.iter_predict_proba(data, batch_size=batch_size)
    revised = alternative.iter_predict_proba(data, batch_size=batch_size)

    # Calculate observation-level total variation distances.
    # Clip the results to their theoretical bounds to correct
    # minor floating-point deviations.
    with np.errstate(under="ignore"):
        return np.fromiter(
            (
                distance
                for a, b in zip(original, revised, strict=True)
                for distance in np.clip(
                    0.5 * np.abs(a - b).sum(axis=1), 0, 1
                )
            ),
            dtype=np.float64,
        )
