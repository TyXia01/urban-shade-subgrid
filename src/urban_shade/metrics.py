from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def regression_metrics(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    reference_values = np.asarray(reference, dtype=np.float64).ravel()
    estimate_values = np.asarray(estimate, dtype=np.float64).ravel()
    if reference_values.shape != estimate_values.shape:
        raise ValueError("reference and estimate must have the same number of values.")
    valid = np.isfinite(reference_values) & np.isfinite(estimate_values)
    reference_values = reference_values[valid]
    estimate_values = estimate_values[valid]
    if reference_values.size == 0:
        raise ValueError("No finite paired values are available.")

    difference = estimate_values - reference_values
    if (
        reference_values.size > 1
        and np.std(reference_values) > 0.0
        and np.std(estimate_values) > 0.0
    ):
        correlation = float(np.corrcoef(reference_values, estimate_values)[0, 1])
    else:
        correlation = float("nan")
    return {
        "n": float(reference_values.size),
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "bias": float(np.mean(difference)),
        "correlation": correlation,
        "wasserstein": float(
            wasserstein_distance(reference_values, estimate_values)
        ),
        "q05_error": float(
            np.quantile(estimate_values, 0.05)
            - np.quantile(reference_values, 0.05)
        ),
        "q50_error": float(
            np.quantile(estimate_values, 0.50)
            - np.quantile(reference_values, 0.50)
        ),
        "q95_error": float(
            np.quantile(estimate_values, 0.95)
            - np.quantile(reference_values, 0.95)
        ),
    }


def fractions_skill_score(
    reference: np.ndarray,
    estimate: np.ndarray,
    *,
    threshold: float = 0.5,
    neighborhood: int = 1,
) -> float:
    """Fractions Skill Score for binary exceedance fields."""
    from scipy.ndimage import uniform_filter

    reference_binary = (np.asarray(reference) >= threshold).astype(np.float64)
    estimate_binary = (np.asarray(estimate) >= threshold).astype(np.float64)
    if reference_binary.shape != estimate_binary.shape:
        raise ValueError("reference and estimate must share a shape.")
    size = max(1, int(neighborhood))
    reference_fraction = uniform_filter(
        reference_binary, size=size, mode="nearest"
    )
    estimate_fraction = uniform_filter(
        estimate_binary, size=size, mode="nearest"
    )
    numerator = np.mean((estimate_fraction - reference_fraction) ** 2)
    denominator = np.mean(estimate_fraction**2 + reference_fraction**2)
    if denominator == 0.0:
        return 1.0
    return float(1.0 - numerator / denominator)
