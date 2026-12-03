"""Frozen physiological residual on the nominal fused task margin."""

import math

import torch
from torch import nn

from src.foundation.four_stream_eeg_slots import EEGSlotReadout, change_slots


class EEGMarginOffset(nn.Module):
    """Store one signed coefficient per site and slot and change only the EEG logits."""

    def __init__(self, code_dim, tasks, architecture):
        super().__init__()
        self.band = EEGSlotReadout(code_dim, tasks, architecture).requires_grad_(False)
        self.task_positions = {name: index for index, name in enumerate(tasks)}
        self.register_buffer("coefficients", torch.zeros(len(tasks), 60, dtype=torch.float64))

    @torch.no_grad()
    def set_coefficients(self, task, value):
        if value.shape != (60,) or not torch.isfinite(value).all():
            raise ValueError("EEG offset requires sixty finite coefficients")
        self.coefficients[self.task_positions[task]].copy_(value)

    def coordinates(self, task, codes, words, *, intervention=None):
        band = self.band.tasks[task]
        values = self.band.describe(task, codes).double()
        default = "order_shuffled" if self.band.architecture == "eeg_theta_order_shuffled" else "ordered"
        selected = change_slots(values, kind=intervention or default, center=band.center, words=words)
        return ((selected.double() - band.center[:, None]) / band.scale[:, None]).flatten(1)

    def margin(self, task, coordinates):
        if coordinates.ndim != 2 or coordinates.shape[1] != 60:
            raise ValueError("EEG margin needs the four-site fifteen-slot coordinates")
        return coordinates @ self.coefficients[self.task_positions[task]]

    @staticmethod
    def offset_heads(heads, margin):
        if heads.shape != (len(margin), 2, 2):
            raise ValueError("expected trained EEG and Hb binary logits for each event")
        value = margin.to(heads)
        eeg_delta = torch.stack((-value, value), dim=1)
        return torch.stack((heads[:, 0] + eeg_delta, heads[:, 1]), dim=1)

    def forward(self, task, codes, heads, words, *, intervention=None):
        features = self.coordinates(task, codes, words, intervention=intervention)
        return self.offset_heads(heads, self.margin(task, features))


def balanced_offset_fit(features, base_margin, labels, weights, c):
    """Fit signed coordinates by weighted binary log-loss with a fixed offset and zero bias."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    x, offset, truth, mass = [np.asarray(values, dtype=np.float64)
                              for values in (features, base_margin, labels, weights)]
    if (x.ndim != 2 or x.shape[1] != 60 or offset.shape != (len(x),) or truth.shape != offset.shape
            or mass.shape != offset.shape or set(truth) != {0., 1.} or (mass <= 0).any()
            or not np.isclose(mass.sum(), 1.) or not math.isfinite(c) or c <= 0
            or not all(np.isfinite(values).all() for values in (x, offset, truth, mass))):
        raise ValueError("offset regression needs fit-person targets, weights, features and nominal margins")

    # The prior C convention uses person/class weights normalized to N.
    penalty = 1 / (c * len(x))

    def binary_loss(beta):
        logit = offset + x @ beta
        loss = mass @ (np.logaddexp(0., logit) - truth * logit)
        gradient = x.T @ (mass * (expit(logit) - truth))
        return loss + 0.5 * penalty * (beta @ beta), gradient + penalty * beta

    zero = np.zeros(x.shape[1])
    fit = minimize(binary_loss, zero, jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-14, "gtol": 1e-8})
    baseline_loss = float(binary_loss(zero)[0])
    if (not fit.success or not np.isfinite(fit.x).all() or fit.fun > baseline_loss + 1e-10
            or np.max(np.abs(fit.jac)) > 2e-6):
        raise ValueError(f"the preregistered proper-score EEG offset failed to converge ({fit.message})")
    return fit.x, dict(
        penalized_fit_loss=float(fit.fun), fit_zero_nll=baseline_loss,
        fit_full_nll=float(fit.fun - 0.5 * penalty * (fit.x @ fit.x)),
        iterations=int(fit.nit), max_gradient=float(np.max(np.abs(fit.jac))), l2_weight=float(penalty),
    )
