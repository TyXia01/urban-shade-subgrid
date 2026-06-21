from __future__ import annotations

import numpy as np


def random_effects_hartung_knapp(
    effects: np.ndarray,
    standard_errors: np.ndarray,
) -> dict[str, float | int | str]:
    """REML random-effects meta-analysis with modified Hartung-Knapp CI."""
    from scipy.optimize import minimize_scalar
    from scipy.stats import t

    values = np.asarray(effects, dtype=float)
    errors = np.asarray(standard_errors, dtype=float)
    valid = np.isfinite(values) & np.isfinite(errors) & (errors > 1e-12)
    values = values[valid]
    errors = errors[valid]
    if len(values) < 2:
        raise ValueError("Random-effects meta-analysis needs two estimates.")
    variances = errors**2

    def reml_objective(tau_squared: float) -> float:
        weights = 1.0 / (variances + tau_squared)
        mean = float(np.sum(weights * values) / np.sum(weights))
        residual = float(np.sum(weights * (values - mean) ** 2))
        return float(
            np.sum(np.log(variances + tau_squared))
            + np.log(np.sum(weights))
            + residual
        )

    between_variance = float(np.var(values, ddof=1))
    upper = max(
        1e-8,
        between_variance * 100.0,
        float(np.max(variances)) * 100.0,
    )
    optimized = minimize_scalar(
        reml_objective,
        bounds=(0.0, upper),
        method="bounded",
        options={"xatol": 1e-12},
    )
    tau_squared = (
        max(0.0, float(optimized.x))
        if optimized.success
        else 0.0
    )
    weights = 1.0 / (variances + tau_squared)
    estimate = float(np.sum(weights * values) / np.sum(weights))
    q_random = float(np.sum(weights * (values - estimate) ** 2))
    degrees_freedom = len(values) - 1
    hk_scale = max(q_random / degrees_freedom, 1.0)
    standard_error = float(np.sqrt(hk_scale / np.sum(weights)))
    statistic = estimate / max(standard_error, 1e-12)
    critical = float(t.ppf(0.975, degrees_freedom))

    fixed_weights = 1.0 / variances
    fixed_mean = float(
        np.sum(fixed_weights * values) / np.sum(fixed_weights)
    )
    q_fixed = float(
        np.sum(fixed_weights * (values - fixed_mean) ** 2)
    )
    i_squared = (
        max(0.0, (q_fixed - degrees_freedom) / q_fixed) * 100.0
        if q_fixed > 0.0
        else 0.0
    )
    prediction_standard_error = float(
        np.sqrt(tau_squared + standard_error**2)
    )
    return {
        "method": "REML_modified_Hartung_Knapp",
        "k": int(len(values)),
        "estimate": estimate,
        "standard_error": standard_error,
        "ci_low": estimate - critical * standard_error,
        "ci_high": estimate + critical * standard_error,
        "p_two_sided": float(
            2.0 * t.sf(abs(statistic), degrees_freedom)
        ),
        "p_negative": float(t.cdf(statistic, degrees_freedom)),
        "tau_squared": tau_squared,
        "i_squared_pct": i_squared,
        "q_statistic": q_fixed,
        "hk_scale": hk_scale,
        "prediction_low": (
            estimate - critical * prediction_standard_error
        ),
        "prediction_high": (
            estimate + critical * prediction_standard_error
        ),
    }
