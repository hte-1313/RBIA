
"""Reverse Bayesian Imprinting Analysis (RBIA).

A scientific Python library for probabilistic inference over candidate
historical hypotheses using cross-sectional and incomplete observations.

The public interface provides historical imprint modelling, Bayesian
posterior inference, statistical diagnostics and synthetic data generation.
"""

from .diagnostics import equivalent_histories, prior_sensitivity
from .inference import ImprintModel
from .models import exponential_means
from .simulation import simulate

# Define the public API exposed by the library.
__all__ = [
    "ImprintModel",
    "equivalent_histories",
    "exponential_means",
    "prior_sensitivity",
    "simulate",
]
