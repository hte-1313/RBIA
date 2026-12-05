
"""High-precision numerical audit of RBIA.

Evaluate historical imprint calculations and Bayesian posterior
probabilities against arbitrary-precision reference arithmetic
under extreme numerical conditions.
"""

import json
import math

import mpmath as mp
import numpy as np

from rbia import ImprintModel, exponential_means


def run() -> dict[str, int]:
    """Run the numerical audit and return verification counts."""
    rng = np.random.default_rng(1729)
    checked_means = 0
    checked_posteriors = 0

    # Retain sufficient precision to resolve small numerical differences
    # between extreme-magnitude contributions and likelihood scores.
    with mp.workdps(1400):
        for _ in range(48):
            exponent = int(rng.integers(-300, 301))
            magnitude = float(10.0 ** exponent)
            strength = float(10.0 ** int(rng.integers(-300, 301)))
            baseline = float(10.0 ** int(rng.integers(-300, 301)))
            age = float(rng.uniform(0, 1700))

            # Adjacent representable ages create nearly cancelling
            # opposing imprints, exposing numerical precision loss.
            next_age = math.nextafter(age, math.inf)
            ages = [age, next_age, 0.0]
            effects = [magnitude, -magnitude, -baseline]
            strengths = [strength, strength, 1.0]

            expected = float(
                mp.mpf(baseline) + mp.fsum(
                    mp.mpf(a) * mp.mpf(s) * mp.exp(-mp.mpf(t))
                    for a, s, t in zip(
                        effects, strengths, ages, strict=True
                    )
                )
            )

            # Compare representable results against the reference,
            # allowing one minimum subnormal unit of absolute error.
            if math.isfinite(expected):
                actual = exponential_means(
                    [baseline],
                    [[a] for a in effects],
                    [ages],
                    1,
                    [strengths],
                )[0, 0]

                if not math.isclose(
                    actual,
                    expected,
                    rel_tol=2e-14,
                    abs_tol=math.ulp(0.0),
                ):
                    raise AssertionError((actual, expected))

            # Nonrepresentable results must raise an explicit error.
            else:
                try:
                    exponential_means(
                        [baseline],
                        [[a] for a in effects],
                        [ages],
                        1,
                        [strengths],
                    )
                except FloatingPointError:
                    pass
                else:
                    raise AssertionError("nonrepresentable mean accepted")

            checked_means += 1

        for _ in range(48):
            scale = float(10.0 ** int(rng.integers(-300, 301)))
            sigma = float(10.0 ** int(rng.integers(-300, 301)))
            means = rng.normal(size=(4, 3))

            # Introduce an extreme shared likelihood contribution
            # that must not obscure informative feature differences.
            means[:, 0] = scale
            noise = [sigma, 1.0, 2.0]
            weights = np.exp(rng.uniform(-50, 50, size=4))
            data = rng.normal(size=(3, 3))
            data[:, 0] = -scale
            data[0, 2] = np.nan
            expected_rows = []

            # Independently calculate Gaussian log-posterior scores
            # using arbitrary precision and observed features only.
            for row in data:
                scores = [
                    mp.log(mp.mpf(float(w))) - mp.fsum(
                        (
                            (mp.mpf(float(x)) - mp.mpf(float(m)))
                            / mp.mpf(s)
                        ) ** 2 / 2
                        for x, m, s in zip(
                            row, mean, noise, strict=True
                        )
                        if not np.isnan(x)
                    )
                    for mean, w in zip(means, weights, strict=True)
                ]

                # Subtract the maximum score before exponentiation
                # to stabilise posterior normalisation.
                weights_mp = [
                    mp.exp(s - max(scores)) for s in scores
                ]
                expected_rows.append(
                    [float(w / mp.fsum(weights_mp)) for w in weights_mp]
                )

            actual = ImprintModel(
                means, noise, weights
            ).predict_proba(data, batch_size=2)

            np.testing.assert_allclose(
                actual,
                expected_rows,
                rtol=2e-12,
                atol=1e-15,
            )
            checked_posteriors += len(data)

    return {
        "forward_cases": checked_means,
        "posterior_rows": checked_posteriors,
        "reference_decimal_digits": 1400,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
