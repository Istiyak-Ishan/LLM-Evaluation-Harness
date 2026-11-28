import math
import random

from pydantic import BaseModel


class ConfidenceInterval(BaseModel):
    """Bootstrap confidence interval summary."""

    mean: float
    lower: float
    upper: float
    std_error: float = 0.0
    n_resamples: int = 1000
    sample_size: int = 0


def _percentile_linear(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a deterministic percentile bootstrap confidence interval."""
    n = len(values)
    if n == 0:
        return ConfidenceInterval(
            mean=0.0,
            lower=0.0,
            upper=0.0,
            std_error=0.0,
            n_resamples=n_resamples,
            sample_size=0,
        )

    point_mean = sum(values) / n
    if n == 1 or n_resamples <= 0:
        rounded = round(point_mean, 4)
        return ConfidenceInterval(
            mean=rounded,
            lower=rounded,
            upper=rounded,
            std_error=0.0,
            n_resamples=n_resamples,
            sample_size=n,
        )

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += values[rng.randrange(n)]
        boot_means.append(sample_sum / n)

    boot_means.sort()
    alpha = (1.0 - confidence_level) / 2.0
    lower = _percentile_linear(boot_means, alpha)
    upper = _percentile_linear(boot_means, 1.0 - alpha)

    boot_avg = sum(boot_means) / len(boot_means)
    variance = sum((m - boot_avg) ** 2 for m in boot_means) / max(1, len(boot_means) - 1)
    std_err = math.sqrt(variance)

    return ConfidenceInterval(
        mean=round(point_mean, 4),
        lower=round(lower, 4),
        upper=round(upper, 4),
        std_error=round(std_err, 4),
        n_resamples=n_resamples,
        sample_size=n,
    )
