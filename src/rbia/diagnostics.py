import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray
from .inference import ImprintModel


def equivalent_histories(
    model: ImprintModel, observed: ArrayLike | None = None
) -> tuple[tuple[str, ...], ...]:
    if np.ma.isMaskedArray(observed):
        raise ValueError("observed must not be a masked array")
    if observed is not None and not (
        isinstance(observed, np.ndarray)
        or (isinstance(observed, (list, tuple)) and all(isinstance(v, (bool, np.bool_)) for v in observed))
    ):
        raise ValueError("observed must be a Boolean mask over features")
    means = model.means
    mask = np.ones(means.shape[1], dtype=bool) if observed is None else np.asarray(observed)
    if mask.dtype.kind != "b" or mask.shape != (means.shape[1],):
        raise ValueError("observed must be a Boolean mask over features")
    groups: dict[tuple[float, ...], list[str]] = {}
    for label, row in zip(model.names, means[:, mask], strict=True):
        groups.setdefault(tuple(row), []).append(label)
    return tuple(tuple(group) for group in groups.values() if len(group) > 1)


def prior_sensitivity(
    model: ImprintModel,
    data: ArrayLike,
    alternative_prior: ArrayLike,
    *,
    batch_size: int = 4096,
) -> FloatArray:
    alternative = ImprintModel(model.means, model.noise, alternative_prior, model.names)
    original = model.iter_predict_proba(data, batch_size=batch_size)
    revised = alternative.iter_predict_proba(data, batch_size=batch_size)
    with np.errstate(under="ignore"):
        return np.fromiter(
            (
                distance
                for a, b in zip(original, revised, strict=True)
                for distance in np.clip(0.5 * np.abs(a - b).sum(axis=1), 0, 1)
            ),
            dtype=np.float64,
        )
