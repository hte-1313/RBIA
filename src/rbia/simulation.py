
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray

from ._validation import FloatArray, integer, real
from .inference import ImprintModel


def simulate(
    model: ImprintModel,
    n: int,
    *,
    seed: int | None = None,
    missing_rate: float = 0.0,
) -> tuple[FloatArray, NDArray[np.intp]]:
    """Generate synthetic observations from a historical imprint model.

    Sample candidate historical hypotheses according to their prior
    probabilities and generate observable feature measurements using
    the corresponding expected values and Gaussian measurement noise.

    Parameters
    ----------
    model : ImprintModel
        Bayesian historical inference model defining candidate
        histories, expected feature values, measurement noise
        and prior probabilities.
    n : int
        Number of synthetic observations to generate.
        Must be a nonnegative integer.
    seed : int or None, optional
        Nonnegative random seed controlling reproducibility.
        If None, the random generator uses system-provided entropy.
    missing_rate : float, default=0.0
        Independent probability that each feature measurement is
        replaced with NaN. Must lie between zero and one.

    Returns
    -------
    data : numpy.ndarray of shape (n, n_features)
        Synthetic feature measurements generated under the specified
        historical hypotheses and Gaussian observation model.
    labels : numpy.ndarray of shape (n,)
        Integer indices identifying the true generating historical
        hypothesis for each synthetic observation.

    Raises
    ------
    ValueError
        If the observation count, random seed or missing rate
        fails the specified validation requirements.
    FloatingPointError
        If a simulated measurement exceeds the representable
        float64 numerical range.

    Notes
    -----
    Synthetic measurements follow the model:

        X[i, j] = mean[H[i], j] + noise[j] * Z[i, j]

    where H is sampled from the prior distribution and Z consists
    of independent standard Gaussian random variables.

    Missing measurements are generated independently of historical
    labels and observed values, representing a missing completely
    at random mechanism.

    Exact rational arithmetic is used as a fallback when ordinary
    floating-point calculations encounter extreme cancellation,
    underflow or nonfinite intermediate results.

    Synthetic recovery experiments assess inference performance
    under the specified generating assumptions. They do not establish
    statistical validity on unrelated real-world datasets.
    """

    # Validate simulation size and the probability of missing measurements.
    size = integer(n, "n", 0)
    rate = real(missing_rate, "missing_rate")

    if rate.ndim != 0 or not 0 <= rate <= 1:
        raise ValueError("missing_rate must be between zero and one")

    # Validate the optional seed and initialise an independent
    # random number generator without modifying global random state.
    if seed is not None:
        seed = integer(seed, "seed", 0)

    rng = np.random.default_rng(seed)
    means = model.means

    # Sample the true historical hypothesis for each observation
    # according to the model's prior probability distribution.
    labels = rng.choice(
        len(model.names), size=size, p=model.prior
    ).astype(np.intp, copy=False)

    noise = model.noise

    # Select expected feature values conditional on the sampled histories.
    centers = means[labels]

    # Generate independent standard Gaussian random variables.
    draws = rng.normal(size=centers.shape)

    # Apply feature-specific measurement noise using vectorised arithmetic.
    # Temporarily suppress floating-point warnings so difficult numerical
    # cases can be identified and recalculated explicitly.
    with np.errstate(all="ignore"):
        errors = draws * noise
        data = centers + errors

        # Identify nonfinite results and severe numerical cancellation
        # relative to the magnitude of the contributing terms.
        scale = np.maximum(np.abs(centers), np.abs(errors))
        difficult = ~np.isfinite(data) | (
            (scale > 0) & (np.abs(data) < scale * 1e-6)
        )

        # Identify potentially significant underflow when both the
        # measurement error and resulting observation approach zero.
        difficult |= (
            (np.abs(errors) < np.finfo(np.float64).tiny)
            & (draws != 0)
            & (np.abs(data) < np.finfo(np.float64).tiny)
        )

    # Recalculate difficult measurements using exact rational arithmetic
    # on the represented floating-point inputs.
    for i, j in zip(*np.nonzero(difficult), strict=True):
        value = (
            Fraction(float(centers[i, j]))
            + Fraction(float(draws[i, j]))
            * Fraction(float(noise[j]))
        )

        # Reject measurements outside the representable float64 range
        # rather than return invalid synthetic observations.
        try:
            data[i, j] = float(value)
        except OverflowError as error:
            raise FloatingPointError(
                "simulated measurement exceeds float64 range"
            ) from error

    # Introduce missing measurements independently of the generated
    # values and historical labels using Bernoulli sampling.
    if rate > 0:
        data[rng.random(data.shape) < rate] = np.nan

    return data, labels
