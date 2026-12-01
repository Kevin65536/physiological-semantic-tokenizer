"""Scale, fit and enroll an antisymmetric two-trial direction-order reader."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def binary_log_loss(target, probability):
    p = np.clip(probability, 1e-12, 1 - 1e-12)
    return -np.where(np.asarray(target, dtype=bool), np.log(p), np.log1p(-p))


@dataclass(frozen=True)
class OrderReader:
    scale: np.ndarray
    population: np.ndarray

    def template(self, features, first_left, penalty):
        x = np.asarray(features) / self.scale
        signed = 2 * np.asarray(first_left, dtype=float) - 1
        return np.linalg.solve(x.T @ x + len(x) * penalty * np.eye(x.shape[1]), x.T @ signed)

    def predict(self, features, template=None, blend=0.):
        coeff = self.population if template is None else (1 - blend) * self.population + blend * template
        return expit((np.asarray(features) / self.scale) @ coeff)


def fit_population(features, first_left, weights, penalty):
    """Fit person-weighted order likelihood on training-only feature scales."""
    x = np.asarray(features, dtype=float)
    label = 2 * np.asarray(first_left, dtype=float) - 1
    w = np.asarray(weights, dtype=float)
    if (x.ndim != 2 or len(x) == 0 or w.shape != label.shape or len(x) != len(label)
            or not np.isfinite(x).all() or not np.isin(label, (-1, 1)).all()
            or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0 or penalty <= 0):
        raise ValueError("invalid training data for two-trial order likelihood")
    w = w / w.sum()
    scale = np.sqrt(np.average(x ** 2, weights=w, axis=0))
    scale[scale == 0] = 1
    signed_x = (x / scale) * label[:, None]

    def objective(coef):
        margin = signed_x @ coef
        loss = w @ np.logaddexp(0, -margin) + .5 * penalty * (coef @ coef)
        gradient = signed_x.T @ (-w * expit(-margin)) + penalty * coef
        return loss, gradient

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 200, "ftol": 1e-11})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"order reader ridge fit failed: {result.message}")
    return OrderReader(scale, result.x)
