"""Independent level, amplitude and normalized shape codes for an Hb clip."""

from dataclasses import dataclass

import numpy as np

from .hb_trajectory_codec import COLORS, SAMPLES, fit_book, nearest


def factors(waves, floor):
    level = waves.mean(axis=1)
    centered = waves - level[:, None]
    amplitude = np.sqrt(np.square(centered).mean(axis=1))
    shape = centered / np.maximum(amplitude, floor)[:, None]
    return level, amplitude, shape


@dataclass(frozen=True)
class FactorizedHBCodec:
    scale: np.ndarray
    levels: np.ndarray
    amplitudes: np.ndarray
    shapes: np.ndarray
    floor: np.ndarray
    tail_multiplier: float

    @classmethod
    def fit(cls, waves, weights, scale, percentiles, floor_percentile, tail_multiplier, seed, max_iter):
        level, amp, _ = factors(waves / scale, np.finfo(np.float32).tiny)
        floor = np.maximum(np.percentile(amp, floor_percentile, axis=0), 1e-6).astype(np.float32)
        _, _, shapes = factors(waves / scale, floor)
        grid = np.percentile(amp, percentiles, axis=0).astype(np.float32)
        levels, level_fit = fit_book(level, weights, 16, seed, max_iter)
        prototypes, shape_fit = fit_book(shapes.reshape(len(shapes), -1), weights, 16, seed + 1, max_iter)
        _, _, normalized = factors(prototypes.reshape(-1, SAMPLES, COLORS), np.finfo(np.float32).tiny)
        if not (np.isfinite(grid).all() and np.isfinite(normalized).all()
                and np.all(np.diff(grid, axis=0) > 0) and np.allclose(np.square(normalized).mean(1), 1)):
            raise ValueError("amplitude grid or unit-RMS shape prototypes are degenerate")
        return cls(scale, levels, grid, normalized, floor, tail_multiplier), dict(level=level_fit, shape=shape_fit)

    def amplitude_grid(self, expanded):
        grid = self.amplitudes.copy()
        if expanded:
            grid[-1] *= self.tail_multiplier
        return grid

    def encode(self, waves, expanded):
        level, amp, shapes = factors(waves / self.scale, self.floor)
        level_ids = nearest(level, self.levels)
        shape_ids = nearest(shapes.reshape(len(shapes), -1), self.shapes.reshape(len(self.shapes), -1))
        grid = self.amplitude_grid(expanded)
        amp_ids = np.abs(amp[:, None] - grid[None]).argmin(axis=1)
        return np.column_stack([level_ids, amp_ids, shape_ids]).astype(np.uint8)

    def decode(self, ids, expanded):
        grid = self.amplitude_grid(expanded)
        amp = grid[ids[:, 1:3], np.arange(COLORS)]
        return self.reconstruct(ids, amp)

    def reconstruct(self, ids, amp):
        return (self.levels[ids[:, 0], None] + self.shapes[ids[:, 3]] * amp[:, None]) * self.scale
