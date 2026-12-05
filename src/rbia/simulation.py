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
    size = integer(n, "n", 0)
    rate = real(missing_rate, "missing_rate")
    if rate.ndim != 0 or not 0 <= rate <= 1:
        raise ValueError("missing_rate must be between zero and one")
    if seed is not None:
        seed = integer(seed, "seed", 0)
    rng = np.random.default_rng(seed)
    means = model.means
    labels = rng.choice(len(model.names), size=size, p=model.prior).astype(np.intp, copy=False)
    noise = model.noise
    centers = means[labels]
    draws = rng.normal(size=centers.shape)
    with np.errstate(all="ignore"):
        errors = draws * noise
        data = centers + errors
        scale = np.maximum(np.abs(centers), np.abs(errors))
        difficult = ~np.isfinite(data) | ((scale > 0) & (np.abs(data) < scale * 1e-6))
        difficult |= (np.abs(errors) < np.finfo(np.float64).tiny) & (draws != 0) & (np.abs(data) < np.finfo(np.float64).tiny)
    for i, j in zip(*np.nonzero(difficult), strict=True):
        value = Fraction(float(centers[i, j])) + Fraction(float(draws[i, j])) * Fraction(float(noise[j]))
        try:
            data[i, j] = float(value)
        except OverflowError as error:
            raise FloatingPointError("simulated measurement exceeds float64 range") from error
    if rate > 0:
        data[rng.random(data.shape) < rate] = np.nan
    return data, labels
