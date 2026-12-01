"""Unit-RMS two-color trajectories and normalized shape prototypes at the measured bin resolution."""
import numpy as np

from .hb_trajectory_codec import fit_book


def unit_shapes(values):
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values).all((1, 2)) & (np.ptp(values, axis=1) > 0).all(1)
    centered = values[valid] - values[valid].mean(1, keepdims=True)
    return (centered / np.sqrt((centered**2).mean(1, keepdims=True))).astype(np.float32), valid


def normalize_book(values):
    book, valid = unit_shapes(values)
    if not valid.all():
        raise ValueError("flat or missing shape centroid")
    return book


def fit_shape_book(values, weights, size, seed):
    centroid, _ = fit_book(values.reshape(len(values), -1), weights, size, seed, 100)
    return normalize_book(centroid.reshape(size, *values.shape[1:]))
