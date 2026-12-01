"""Four-bit codes formed entirely from the available hemoglobin color."""

from dataclasses import dataclass, fields

import numpy as np
from scipy.linalg import solve

from .hb_trajectory_codec import fit_book, nearest


def normalize_bins(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] != 6 or not np.isfinite(x).all():
        raise ValueError("six finite one-second hemoglobin measurements required")
    centered = x - x[..., :1]
    centered -= centered.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.square(centered).mean(axis=-1, keepdims=True))
    return np.divide(centered, rms, out=np.zeros_like(centered), where=rms > 0)


def _weights(people):
    _, index, counts = np.unique(people, return_inverse=True, return_counts=True)
    return 1. / (len(counts) * counts[index])


def _landmarks(x, people, seed):
    rng = np.random.default_rng(seed)
    labels = np.unique(people)
    order = rng.permutation(labels)
    # Cycle through people before revisiting anyone, drawing only fitting examples.
    indices = [rng.choice(np.flatnonzero(people == order[i % len(order)])) for i in range(32)]
    return x[indices]


def _basis(x, landmarks):
    if not len(landmarks):
        return x
    norm2 = (np.square(x).sum(1)[:, None] + np.square(landmarks).sum(1)[None]
             - 2 * x @ landmarks.T)
    rms_distance2 = np.maximum(norm2 / x.shape[1], 0.)
    return np.column_stack([x, *(np.exp(-rms_distance2 / (2 * width ** 2))
                                 for width in (.5, 1., 2.))])


def _moments(inputs, target, weights):
    mean_x = np.average(inputs, axis=0, weights=weights)
    mean_y = np.average(target, axis=0, weights=weights)
    x = inputs - mean_x
    xtw = x.T * weights
    return xtw @ x, xtw @ (target - mean_y), mean_x, mean_y


def _regression(moments, penalty):
    gram, cross, mean_x, mean_y = moments
    coefficients = solve(gram + np.eye(len(gram)) * penalty, cross, assume_a='pos')
    return coefficients, mean_y - mean_x @ coefficients


@dataclass(frozen=True)
class CompletionReadout:
    landmarks: np.ndarray
    coefficients: np.ndarray
    offset: np.ndarray
    predictive_centers: np.ndarray
    visible_centers: np.ndarray
    predictive_decoders: np.ndarray
    visible_decoders: np.ndarray
    penalty: np.ndarray
    cv_errors: np.ndarray

    @classmethod
    def from_arrays(cls, arrays):
        return cls(**{field.name: np.asarray(arrays[field.name]) for field in fields(cls)})

    def arrays(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def _visible(self, x):
        x = np.asarray(x, dtype=np.float64)
        if (x.ndim != 2 or x.shape[1] != self.landmarks.shape[1] or not np.isfinite(x).all()):
            raise ValueError("encoded samples require the fitted finite visible-color support")
        return x

    def predict(self, x):
        x = self._visible(x)
        return _basis(x, self.landmarks) @ self.coefficients + self.offset

    def encode(self, x, mode):
        x = self._visible(x)
        if mode not in ('predictive', 'visible'):
            raise ValueError("unknown color completion book")
        projection = self.predict(x) if mode == 'predictive' else x[:, -6:]
        centers = self.predictive_centers if mode == 'predictive' else self.visible_centers
        return nearest(np.column_stack((x, projection)), centers)

    def decode(self, ids, mode):
        ids = np.asarray(ids)
        if (mode not in ('predictive', 'visible') or not np.issubdtype(ids.dtype, np.integer)
                or ids.ndim != 1 or np.any((ids < 0) | (ids >= 16))):
            raise ValueError("decoder needs one 4-bit code per clip and a fitted book")
        return (self.predictive_decoders if mode == 'predictive' else self.visible_decoders)[ids]


def fit_readout(x, y, people, seed=2602):
    """Fit the continuous predictor and two equal-rate books on source people only."""
    x, y, people = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(people)
    if (x.ndim != 2 or x.shape[1] not in (6, 12) or y.shape != (len(x), 6)
            or people.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all()
            or len(np.unique(people)) < 3 or len(x) < 16):
        raise ValueError("source model needs aligned visible clips, hidden shapes and three or more people")
    penalties = (.001, .01, .1)
    folds = np.array_split(np.random.default_rng(seed).permutation(np.unique(people)), 3)
    errors = np.zeros((2, len(penalties)))
    for held in folds:
        test = np.isin(people, held)
        train, valid = x[~test], x[test]
        landmarks = _landmarks(train, people[~test], seed)
        weights = _weights(people[~test])
        for family, knots in enumerate((landmarks[:0], landmarks)):
            moments = _moments(_basis(train, knots), y[~test], weights)
            features = _basis(valid, knots)
            for i, penalty in enumerate(penalties):
                coef, bias = _regression(moments, penalty)
                mse = np.square(features @ coef + bias - y[test]).mean(1)
                errors[family, i] += np.average(mse, weights=_weights(people[test])) * len(held)
    errors /= len(np.unique(people))
    family, selected = np.unravel_index(errors.argmin(), errors.shape)
    landmarks = _landmarks(x, people, seed) if family else np.empty((0, x.shape[1]))
    weights = _weights(people)
    features = _basis(x, landmarks)
    coef, bias = _regression(_moments(features, y, weights), penalties[selected])
    current = x[:, -6:]
    target = np.stack([current, y], axis=1)
    books, decoders = [], []
    for projection in (features @ coef + bias, current):
        vectors = np.column_stack((x, projection))
        centers, _ = fit_book(vectors, weights, 16, seed, 100)
        ids = nearest(vectors, centers)
        decoder = np.stack([np.average(target[ids == k], axis=0, weights=weights[ids == k])
                            for k in range(16)])
        books.append(centers)
        decoders.append(decoder)
    return CompletionReadout(landmarks, coef, bias, *books, *decoders,
                             np.asarray(penalties[selected]), errors)
