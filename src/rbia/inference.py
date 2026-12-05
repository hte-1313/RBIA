from collections.abc import Iterator, Sequence
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, integer, log_prior, numeric, real


class ImprintModel:
    def __init__(
        self,
        means: ArrayLike,
        noise: ArrayLike,
        prior: ArrayLike | None = None,
        names: Sequence[str] | None = None,
    ) -> None:
        means = real(means, "means")
        if means.ndim != 2 or not all(means.shape):
            raise ValueError("means must have shape (histories, features)")
        histories, features = means.shape
        noise = real(noise, "noise")
        if noise.ndim == 0:
            noise = np.full(features, noise)
        if noise.shape != (features,) or np.any(noise <= 0):
            raise ValueError("noise must contain positive feature standard deviations")
        if names is not None and (
            isinstance(names, (str, bytes))
            or np.ma.isMaskedArray(names)
            or not isinstance(names, (Sequence, np.ndarray))
        ):
            raise ValueError("names must be a sequence of distinct strings")
        try:
            labels = tuple(str(i) for i in range(histories)) if names is None else tuple(names)
        except TypeError as error:
            raise ValueError("names must be a sequence of distinct strings") from error
        if (
            len(labels) != histories
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != histories
        ):
            raise ValueError("names must be distinct nonempty strings, one per history")
        self._means = means.copy()
        self._noise = noise.copy()
        self._log_prior = log_prior(prior, histories)
        self._names = labels
        supported = np.flatnonzero(np.isfinite(self._log_prior))
        self._informative = np.any(self._means[supported] != self._means[supported[0]], axis=0)

    @property
    def means(self) -> FloatArray:
        return self._means.copy()

    @property
    def noise(self) -> FloatArray:
        return self._noise.copy()

    @property
    def prior(self) -> FloatArray:
        with np.errstate(under="ignore"):
            return np.exp(self._log_prior)

    @property
    def log_prior(self) -> FloatArray:
        return self._log_prior.copy()

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    def _data(self, data: ArrayLike) -> NDArray:
        array = numeric(data, "data")
        if array.ndim != 2 or array.shape[1] != self._means.shape[1]:
            raise ValueError("data must have shape (observations, features)")
        return array

    def _exact_contrasts(self, row: FloatArray, supported: NDArray) -> list[float]:
        observed = np.flatnonzero(~np.isnan(row) & self._informative)
        x = [Fraction(float(row[j])) for j in observed]
        noise = [Fraction(float(self._noise[j])) for j in observed]
        distances = [
            sum(
                (((value - Fraction(float(self._means[i, j]))) / sigma) ** 2
                for value, j, sigma in zip(x, observed, noise, strict=True)),
                Fraction(0),
            )
            for i in supported
        ]
        best = min(distances)
        return [float(max(-2300, (best - distance) / 2)) for distance in distances]

    def _posterior(self, data: NDArray) -> FloatArray:
        x = real(data, "data", missing=True)
        observed = ~np.isnan(x) & self._informative
        supported = np.flatnonzero(np.isfinite(self._log_prior))
        scores = np.full((len(x), len(self._names)), -np.inf)
        if len(supported) == 1:
            scores.fill(0.0)
            scores[:, supported[0]] = 1.0
            return scores
        with np.errstate(all="ignore"):
            for index in supported:
                residual = np.subtract(
                    x, self._means[index], out=np.zeros_like(x), where=observed
                ) / self._noise
                scores[:, index] = -0.5 * np.sum(residual * residual, axis=1)
        difficult = np.any(scores[:, supported] < -2048, axis=1)
        difficult |= ~np.isfinite(scores[:, supported]).all(axis=1)
        for row in np.flatnonzero(difficult):
            scores[row, supported] = self._exact_contrasts(x[row], supported)
        with np.errstate(under="ignore", over="raise", invalid="raise", divide="raise"):
            scores -= np.max(scores, axis=1, keepdims=True)
            scores += self._log_prior
            scores -= np.max(scores, axis=1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
        return probabilities

    def iter_predict_proba(
        self, data: ArrayLike, *, batch_size: int = 4096
    ) -> Iterator[FloatArray]:
        array = self._data(data)
        size = integer(batch_size, "batch_size", 1)
        return (self._posterior(array[i : i + size]) for i in range(0, len(array), size))

    def predict_proba(self, data: ArrayLike, *, batch_size: int = 4096) -> FloatArray:
        array = self._data(data)
        size = integer(batch_size, "batch_size", 1)
        result = np.empty((len(array), len(self._names)))
        for start in range(0, len(array), size):
            result[start : start + size] = self._posterior(array[start : start + size])
        return result
