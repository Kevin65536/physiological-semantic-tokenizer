"""Orthonormal trajectory coordinates for a parameter-matched Hb codec."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import idct

from src.foundation.hb_trajectory_codec import (
    COLORS, LOCAL_SAMPLES, SAMPLES, fit_book, nearest,
)


COARSE_SIZE, COARSE_RANK = 64, 4
FINE_SIZE, FINE_RANK = 4, 16


def temporal_basis(samples, rank, ordering=None):
    basis = idct(np.eye(samples, dtype=np.float32)[:, :rank], axis=0, norm="ortho")
    if ordering is not None:
        if not np.array_equal(np.sort(ordering), np.arange(samples)):
            raise ValueError("only whole time-order permutations preserve the basis budget")
        basis = basis[ordering]
    return basis


def project(values, basis):
    return (basis.T @ values).reshape(len(values), -1)


def expand(coefficients, basis):
    return basis @ coefficients.reshape(len(coefficients), basis.shape[1], COLORS)


@dataclass(frozen=True)
class BudgetHBCodec:
    location: np.ndarray
    scale: np.ndarray
    coarse_basis: np.ndarray
    fine_basis: np.ndarray
    coarse: np.ndarray
    fine: np.ndarray

    @classmethod
    def fit(cls, values, weights, location, scale, seed, max_iterations, ordering=None):
        if (values.ndim != 3 or values.shape[1:] != (SAMPLES, COLORS) or weights.shape != (len(values),)
                or not np.isfinite(values).all() or not (np.isfinite(weights) & (weights > 0)).all()
                or location.shape != (COLORS,) or scale.shape != (COLORS,)
                or not np.isfinite(location).all() or not (np.isfinite(scale) & (scale > 0)).all()):
            raise ValueError("expected finite native six-second clips and frozen source color scales")
        coarse_basis = temporal_basis(SAMPLES, COARSE_RANK, ordering)
        fine_basis = temporal_basis(LOCAL_SAMPLES, FINE_RANK)
        scaled = (values - location) / scale
        features = project(scaled, coarse_basis)
        coarse, fit_coarse = fit_book(features, weights, COARSE_SIZE, seed, max_iterations)
        residual = scaled - expand(coarse[nearest(features, coarse)], coarse_basis)
        fine_features = project(residual.reshape(-1, LOCAL_SAMPLES, COLORS), fine_basis)
        fine, fit_fine = fit_book(fine_features, weights.repeat(3), FINE_SIZE, seed + 1, max_iterations)
        return cls(location, scale, coarse_basis, fine_basis, coarse, fine), dict(coarse=fit_coarse, fine=fit_fine)

    def encode(self, values):
        scaled = (values - self.location) / self.scale
        ids = nearest(project(scaled, self.coarse_basis), self.coarse)
        residual = scaled - expand(self.coarse[ids], self.coarse_basis)
        local = project(residual.reshape(-1, LOCAL_SAMPLES, COLORS), self.fine_basis)
        return np.column_stack((ids, nearest(local, self.fine).reshape(-1, 3)))

    def decode(self, ids):
        coarse = expand(self.coarse[ids[:, 0]], self.coarse_basis)
        fine = expand(self.fine[ids[:, 1:].ravel()], self.fine_basis).reshape(coarse.shape)
        return {part: values * self.scale + self.location for part, values in [("full", coarse + fine), ("coarse", coarse)]}
