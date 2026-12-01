"""Person-balanced marginal variance around a separately fitted Hb mean."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr


_MIN_LOG_VARIANCE = np.log(np.finfo(float).tiny)
_MAX_LOG_VARIANCE = np.nextafter(np.log(np.finfo(float).max), -np.inf)


@dataclass(frozen=True)
class ForecastDispersion:
    """One covariate-dependent multiplier for a set of cell-specific variances."""

    feature_center: np.ndarray
    feature_scale: np.ndarray
    coefficients: np.ndarray
    cell_variance: np.ndarray

    def predict(self, features):
        """Return marginal variances in squared outcome units."""
        features = np.asarray(features, dtype=float)
        if (features.ndim != 2 or features.shape[1] != len(self.coefficients)
                or not np.isfinite(features).all()):
            raise ValueError("features must be finite and match the fitted columns")
        log_multiplier = ((features - self.feature_center) / self.feature_scale) @ self.coefficients
        if not np.isfinite(log_multiplier).all():
            raise ValueError("features produce a nonfinite log variance multiplier")
        log_variance = log_multiplier[:, None] + np.log(self.cell_variance).reshape(1, -1)
        return np.exp(np.clip(log_variance, _MIN_LOG_VARIANCE, _MAX_LOG_VARIANCE)).reshape(
            (len(features), *self.cell_variance.shape)
        )


def fit_scale(features, errors, people, penalty):
    """Fit Gaussian log variance with equal total weight for each training person.

    Errors must be outcomes minus predictions from a mean model that did not
    fit those outcomes. The first axis of features and errors indexes events.
    Every trailing error cell gets a free intercept, while each standardized
    feature contributes the same log-variance shift to every cell. The
    objective is the marginal NLL averaged over cells and people, plus half
    the penalty times the squared norm of the feature coefficients.
    """
    features = np.asarray(features, dtype=float)
    errors = np.asarray(errors, dtype=float)
    people = np.asarray(people)
    if (features.ndim != 2 or errors.ndim < 1 or not errors.size
            or len(features) != len(errors) or people.shape != (len(errors),)
            or not np.isfinite(features).all() or not np.isfinite(errors).all()):
        raise ValueError("expected aligned, finite training features and residuals")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("dispersion penalty must be finite and nonnegative")
    if any(not isinstance(person, (str, int, float, np.integer, np.floating)) or person == ""
           or (not isinstance(person, str) and not np.isfinite(person)) for person in people):
        raise ValueError("each training event must have a person identifier")
    names, inverse, counts = np.unique(people, return_inverse=True, return_counts=True)
    weight = 1.0 / (len(names) * counts[inverse])

    center = weight @ features
    constant = np.all(features == features[0], axis=0)
    center[constant] = features[0, constant]
    deviation = features - center
    scale = np.sqrt(weight @ np.square(deviation))
    scale[constant] = 1.0
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("feature scale cannot be represented as a positive finite number")
    standardized = deviation / scale

    # Profile out the cell intercepts analytically. Each baseline is the
    # weighted mean of residual squares divided by that event's multiplier.
    flat_error = errors.reshape(len(errors), -1)
    active_cells = np.any(flat_error != 0, axis=0)
    with np.errstate(divide="ignore"):
        log_squared = 2.0 * np.log(np.abs(flat_error[:, active_cells]))
    log_weighted = np.log(weight)[:, None] + log_squared
    log_reference = logsumexp(log_weighted, axis=0)
    log_relative = log_weighted - log_reference
    coefficient = np.zeros(features.shape[1])

    if coefficient.size and active_cells.any():
        weighted_features = weight @ standardized

        def objective(beta):
            log_multiplier = standardized @ beta
            adjusted = log_relative - log_multiplier[:, None]
            log_ratio = logsumexp(adjusted, axis=0)
            event_mass = np.exp(adjusted - log_ratio).mean(axis=1)
            loss = 0.5 * (log_ratio.mean() + weight @ log_multiplier + penalty * (beta @ beta))
            gradient = 0.5 * (weighted_features - standardized.T @ event_mass) + penalty * beta
            return loss, gradient

        fit = minimize(objective, coefficient, method="L-BFGS-B", jac=True,
                       options={"maxiter": 1000, "gtol": 1e-8, "ftol": 1e-12})
        if not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):
            raise ValueError(f"dispersion fit did not converge: {fit.message}")
        coefficient = fit.x

    log_intercept = np.full(flat_error.shape[1], _MIN_LOG_VARIANCE)
    log_intercept[active_cells] = logsumexp(log_weighted - (standardized @ coefficient)[:, None], axis=0)
    cell_variance = np.exp(np.clip(log_intercept, _MIN_LOG_VARIANCE, _MAX_LOG_VARIANCE))
    return ForecastDispersion(center, scale, coefficient, cell_variance.reshape(errors.shape[1:]))


def _gaussian_inputs(errors, variance):
    errors = np.asarray(errors, dtype=float)
    variance = np.asarray(variance, dtype=float)
    if (errors.shape != variance.shape or not np.isfinite(errors).all()
            or not np.isfinite(variance).all() or (variance <= 0).any()):
        raise ValueError("aligned finite residuals and positive finite variances are required")
    return errors, variance


def gaussian_nll(errors, variance):
    """Gaussian marginal negative log likelihood in nats, including its constant."""
    errors, variance = _gaussian_inputs(errors, variance)
    return 0.5 * (np.log(2.0 * np.pi) + np.log(variance) + np.square(errors / np.sqrt(variance)))


def gaussian_crps(errors, variance):
    """Gaussian marginal continuous ranked probability score in outcome units."""
    errors, variance = _gaussian_inputs(errors, variance)
    sd = np.sqrt(variance)
    magnitude = np.abs(errors)
    z = magnitude / sd
    with np.errstate(over="ignore"):
        density_term = np.sqrt(2.0 / np.pi) * np.exp(-0.5 * np.square(z))
    return magnitude * (2.0 * ndtr(z) - 1.0) + sd * (density_term - 1.0 / np.sqrt(np.pi))
