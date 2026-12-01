"""Learn and replay one byte representing native prestimulus EEG and optical attributes."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .hb_trajectory_codec import fit_book, nearest


def grouped_weights(people, blocks):
    keys = np.column_stack([np.asarray(people).astype(str), np.asarray(blocks).astype(str)])
    cells, which, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    subjects, subject, cells_per_person = np.unique(cells[:, 0], return_inverse=True, return_counts=True)
    return 1.0 / (len(subjects) * cells_per_person[subject[which]] * counts[which])


@dataclass(frozen=True)
class StateBook:
    mean: np.ndarray
    scale: np.ndarray
    centers: np.ndarray
    axes: np.ndarray
    scalar: np.ndarray

    def standard(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("trial attributes need the installed finite sensor coordinates")
        return (x - self.mean) / self.scale

    def encode(self, x):
        z = self.standard(x)
        if not len(self.axes):
            return nearest(z, self.centers)
        q = z @ self.axes.T
        a, b = (np.abs(q[:, j, None] - self.scalar[j]).argmin(1) for j in (0, 1))
        return (4 * a + b).astype(np.uint8)

    def decode(self, ids):
        return self.centers[ids] * self.scale + self.mean

    def arrays(self, prefix):
        return {prefix + "_" + key: value for key, value in vars(self).items()}

    @classmethod
    def restore(cls, arrays, prefix):
        return cls(
            *(np.asarray(arrays[prefix + "_" + key]) for key in ("mean", "scale", "centers", "axes", "scalar"))
        )


def fit_sensor(x, weights, seed, mode):
    x = np.asarray(x, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] < 2
        or weights.shape != (len(x),)
        or (weights <= 0).any()
        or not np.isfinite(x).all()
        or not np.isfinite(weights).all()
        or mode not in ("vector", "product", "full_byte")
    ):
        raise ValueError("expected supported source sensor features and positive trial weights")
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average(np.square(x - mean), axis=0, weights=weights))
    scale[scale == 0.0] = 1.0
    z = (x - mean) / scale
    if mode != "product":
        size = 16 if mode == "vector" else 256
        centers, _ = fit_book(z, weights, size, seed, 100)
        return StateBook(mean, scale, centers, np.empty((0, x.shape[1])), np.empty((0, 4)))
    _, axes = np.linalg.eigh(z.T @ (weights[:, None] * z))
    axes = axes[:, -2:][:, ::-1].T
    q = z @ axes.T
    scalar = np.stack([np.sort(fit_book(q[:, j : j + 1], weights, 4, seed, 100)[0].ravel()) for j in (0, 1)])
    ids = 4 * np.abs(q[:, 0, None] - scalar[0]).argmin(1) + np.abs(q[:, 1, None] - scalar[1]).argmin(1)
    centers = np.column_stack((np.repeat(scalar[0], 4), np.tile(scalar[1], 4))) @ axes
    for k in np.unique(ids):
        selected = ids == k
        centers[k] = np.average(z[selected], axis=0, weights=weights[selected])
    return StateBook(mean, scale, centers, axes, scalar)


def pack_states(eeg, optical):
    eeg, optical = np.asarray(eeg), np.asarray(optical)
    if (
        eeg.shape != optical.shape
        or eeg.ndim != 1
        or eeg.dtype != np.uint8
        or optical.dtype != np.uint8
        or (eeg >= 16).any()
        or (optical >= 16).any()
    ):
        raise ValueError("one EEG and one optical nibble required per known trial")
    return (eeg << 4) | optical


def unpack_states(payload):
    payload = np.asarray(payload)
    if payload.dtype != np.uint8 or payload.ndim != 1:
        raise ValueError("one unsigned payload byte required per trial")
    return payload >> 4, payload & 15


def align_centers(reference, other):
    if (
        reference.centers.shape != other.centers.shape
        or not np.array_equal(reference.mean, other.mean)
        or not np.array_equal(reference.scale, other.scale)
    ):
        raise ValueError("book comparison requires a common training coordinate")
    rows, cols = linear_sum_assignment(cdist(reference.centers, other.centers, "sqeuclidean"))
    mapping = np.empty(len(rows), dtype=np.uint8)
    mapping[cols] = rows
    return mapping


def conditional_decoder(sent_ids, values, weights, size=256):
    sent_ids, values, weights = np.asarray(sent_ids), np.asarray(values), np.asarray(weights)
    if np.unique(sent_ids).size != size:
        raise ValueError("single-port code requires support for all installed decoding words")
    return np.stack(
        [np.average(values[sent_ids == i], weights=weights[sent_ids == i], axis=0) for i in range(size)]
    )


def disjoint_histories(meta):
    """Return the closest valid previous trial and a same-phase disjoint history control."""
    previous = np.full(len(meta), -1, dtype=int)
    alternative = previous.copy()
    times = meta[["eeg_start_s", "eeg_end_s", "optical_start_s", "optical_end_s"]].to_numpy()
    phase = meta.phase.to_numpy(float)
    target = meta.target_tag.to_numpy()
    for _, block in meta.groupby(["subject", "block", "difficulty"], sort=False):
        ordered = block.sort_values("trial").index.to_numpy(dtype=int)
        for i, index in enumerate(ordered):
            earlier = ordered[:i]
            before = earlier[(times[earlier, 1] <= times[index, 0]) & (times[earlier, 3] <= times[index, 2])]
            if not len(before):
                continue
            p = before[-1]
            previous[index] = p
            far = before[
                (times[before, 1] <= times[p, 0])
                & (times[before, 3] <= times[p, 2])
                & (np.abs(phase[before] - phase[p]) <= 0.15)
                & (target[before] == target[p])
            ]
            if len(far):
                alternative[index] = far[0]
    return previous, alternative


def transition_probabilities(cells, current, earlier, training, weights):
    """Estimate a destination-specific 16-state marginal and a source-conditioned table."""
    bins = 36  # two difficulties, six target locations and three within-block phases
    marginal = np.ones((bins, 16))
    w = weights * len(weights)
    np.add.at(marginal, (cells[training], current[training]), w)
    marginal /= marginal.sum(1, keepdims=True)
    counts = np.zeros((bins, 16, 16))
    np.add.at(counts, (cells[training], earlier[training], current[training]), w)
    counts += 32.0 * marginal[:, None, :]
    return marginal, counts / counts.sum(2, keepdims=True)


def brier(probabilities, states):
    return np.square(probabilities).sum(1) - 2.0 * probabilities[np.arange(len(states)), states] + 1.0
