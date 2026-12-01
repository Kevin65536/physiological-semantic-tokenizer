"""Fixed-rate hard coding for paired HbO/HbR measurements on a 10 Hz grid."""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans


SAMPLES = 60
LOCAL_SAMPLES = 20
COLORS = 2
MODES = ("local", "whole_residual", "affine_residual", "shape_residual")
CLIP_BITS = 12


def affine_basis():
    time = np.linspace(-1, 1, SAMPLES, dtype=np.float32)
    constant = np.ones_like(time)
    return np.stack([constant / np.linalg.norm(constant), time / np.linalg.norm(time)], axis=1)


def local_parts(values):
    return values.reshape(-1, LOCAL_SAMPLES * COLORS)


def rescale_centered(values, multiplier):
    center = values.mean(1, keepdims=True)
    return center + multiplier * (values - center)


def nearest(values, book):
    """Assign indices in bounded batches using squared Euclidean distance."""
    result = np.empty(len(values), np.uint8)
    energy = np.square(book).sum(axis=1)
    for start in range(0, len(values), 4096):
        batch = values[start:start + 4096]
        result[start:start + len(batch)] = (energy[None] - 2 * (batch @ book.T)).argmin(axis=1)
    return result


def fit_book(values, weights, size, seed, max_iter):
    model = KMeans(n_clusters=size, n_init=1, max_iter=max_iter, random_state=seed, algorithm="lloyd")
    model.fit(np.ascontiguousarray(values), sample_weight=weights)
    if len(np.unique(model.labels_)) != size or not np.isfinite(model.cluster_centers_).all():
        raise ValueError("training data did not populate all fitted Hb prototypes")
    return model.cluster_centers_, {"iterations": model.n_iter_, "weighted_inertia": model.inertia_}


@dataclass(frozen=True)
class HBCodec:
    mode: str
    location: np.ndarray
    scale: np.ndarray
    coarse: np.ndarray
    local: np.ndarray
    shape_weight: float = 3.0

    @classmethod
    def fit(cls, values, weights, mode, seed, max_iter, shape_weight=3.0):
        if (mode not in MODES or values.ndim != 3 or values.shape[1:] != (SAMPLES, COLORS)
                or weights.shape != (len(values),) or not np.isfinite(values).all()
                or not np.isfinite(weights).all() or (weights <= 0).any()
                or not np.isfinite(shape_weight) or shape_weight < 0):
            raise ValueError("expected finite paired 6 s Hb clips and positive sample weights")
        location = np.average(values.mean(1, dtype=np.float64), axis=0, weights=weights).astype(np.float32)
        variance = np.average(np.square(values - location).mean(1, dtype=np.float64), axis=0, weights=weights)
        scale = np.sqrt(variance).astype(np.float32)
        if not (scale > 0).all():
            raise ValueError("both Hb colors require positive training variance")
        norm = (values - location) / scale
        if mode == "local":
            local, log = fit_book(local_parts(norm), weights.repeat(3), 16, seed, max_iter)
            return cls(mode, location, scale, np.empty((0, 0), dtype=np.float32), local, shape_weight), {"local": log}

        features = cls.project(norm, mode, shape_weight)
        coarse, coarse_log = fit_book(features, weights, 64, seed, max_iter)
        selected = coarse[nearest(features, coarse)]
        residual = norm - cls.expand(selected, mode, shape_weight)
        local, residual_log = fit_book(local_parts(residual), weights.repeat(3), 4, seed + 1, max_iter)
        return cls(mode, location, scale, coarse, local, shape_weight), {"coarse": coarse_log, "residual": residual_log}

    @staticmethod
    def project(norm, mode, shape_weight):
        if mode == "affine_residual":
            return (affine_basis().T @ norm).reshape(len(norm), -1)
        if mode == "shape_residual":
            norm = rescale_centered(norm, np.float32(np.sqrt(1 + shape_weight)))
        return norm.reshape(len(norm), -1)

    @staticmethod
    def expand(prototypes, mode, shape_weight):
        if mode == "affine_residual":
            return affine_basis() @ prototypes.reshape(-1, 2, COLORS)
        values = prototypes.reshape(-1, SAMPLES, COLORS)
        if mode == "shape_residual":
            values = rescale_centered(values, np.float32(1 / np.sqrt(1 + shape_weight)))
        return values

    def encode(self, values):
        norm = (values - self.location) / self.scale
        if self.mode == "local":
            return nearest(local_parts(norm), self.local).reshape(-1, 3)
        coarse = nearest(self.project(norm, self.mode, self.shape_weight), self.coarse)
        residual = norm - self.expand(self.coarse[coarse], self.mode, self.shape_weight)
        local = nearest(local_parts(residual), self.local).reshape(-1, 3)
        return np.column_stack([coarse, local])

    def decode(self, ids):
        """Return full, coarse-only and residual-only reconstructions in measurement units."""
        if self.mode == "local":
            full = self.local[ids].reshape(-1, SAMPLES, COLORS)
            return {"full": full * self.scale + self.location}
        coarse = self.expand(self.coarse[ids[:, 0]], self.mode, self.shape_weight)
        residual = self.local[ids[:, 1:]].reshape(-1, SAMPLES, COLORS)
        return {name: values * self.scale + self.location for name, values in
                (("full", coarse + residual), ("coarse", coarse), ("residual", residual))}

    def carrier(self, ids, events, sites):
        if self.mode == "local":
            return ids.reshape(events, sites, 15), len(self.local)
        return ids[:, 0].reshape(events, sites, 5), len(self.coarse)

    def prototypes(self):
        values = (self.local.reshape(-1, LOCAL_SAMPLES, COLORS) if self.mode == "local" else
                  self.expand(self.coarse, self.mode, self.shape_weight))
        return values * self.scale + self.location
