"""Small predictors and exact temporal null for five-clip Hb shape words."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


TARGETS = np.array([2, 3, 4])
K = 16
SITES = 4
CLIPS = 5
ARMS = ("phase", "first", "dwell", "second")


def align_words(prototypes, anchor):
    """Align frozen codebooks in paired normalized Hb waveform coordinates."""
    own = np.asarray(prototypes).reshape(K, -1)
    reference = np.asarray(anchor).reshape(K, -1)
    src, dst = linear_sum_assignment(cdist(own, reference, metric="sqeuclidean"))
    np.testing.assert_array_equal(src, np.arange(K))
    return dst


def run_lengths(words):
    out = np.ones(words.shape, dtype=np.intp)
    for t in range(1, words.shape[-1]):
        out[..., t] += out[..., t - 1] * (words[..., t - 1] == words[..., t])
    return out


def design(words, conditions):
    n = len(words)
    if (words.shape != (n, SITES, CLIPS) or words.dtype.kind not in "iu"
            or (words >= K).any() or (words < 0).any()
            or conditions.shape != (n,) or not np.isin(conditions, [0, 1]).all()):
        raise ValueError("expected complete two-condition four-site five-clip hard shape sequences")
    shape = (n, SITES, len(TARGETS))
    site, phase = np.indices(shape[1:])
    condition = np.broadcast_to(conditions[:, None, None], shape)
    site = np.broadcast_to(site, shape)
    phase = np.broadcast_to(phase, shape)
    ctx = ((condition * SITES + site) * len(TARGETS) + phase).ravel()
    now = words[..., TARGETS - 1].ravel().astype(np.intp)
    dwell = run_lengths(words)[..., TARGETS - 1].ravel() - 1
    old = words[..., TARGETS - 2].ravel().astype(np.intp)
    target = words[..., TARGETS].ravel().astype(np.intp)
    return ctx, now, dwell, old, target


@dataclass(frozen=True)
class Tables:
    marginal: np.ndarray
    first: np.ndarray
    dwell: np.ndarray
    second: np.ndarray

    def predict(self, keys, pseudocounts):
        ctx, now, dwell, old, _ = keys
        phase = self.marginal[ctx] + .5
        output = {"phase": phase / phase.sum(-1, keepdims=True)}
        for name, table in (
            ("first", self.first[ctx, now]),
            ("dwell", self.dwell[ctx, now, dwell]),
            ("second", self.second[ctx, now, dwell, old]),
        ):
            backoff = output[next(reversed(output))]
            strength = pseudocounts[name]
            output[name] = (table + strength * backoff) / (table.sum(-1, keepdims=True) + strength)
        return output


def fit_tables(keys, people):
    """Training rows get equal total weight by person, scaled to row counts."""
    ctx, now, dwell, old, target = keys
    if len(people) != len(target):
        raise ValueError("one person identity is required per transition")
    _, lookup, freq = np.unique(people, return_inverse=True, return_counts=True)
    weights = len(people) / (len(freq) * freq[lookup])
    marginal = np.zeros((2 * SITES * len(TARGETS), K))
    first = np.zeros((*marginal.shape, K))
    d = CLIPS - 1
    duration = np.zeros((*marginal.shape, d, K))
    second = np.zeros((*marginal.shape, d, K, K))
    for table, idx in (
        (marginal, (ctx, target)), (first, (ctx, now, target)),
        (duration, (ctx, now, dwell, target)), (second, (ctx, now, dwell, old, target)),
    ):
        np.add.at(table, idx, weights)
    return Tables(marginal, first, duration, second)


def analog_descriptors(raw, normalized, scale):
    """History-only level, amplitude, observed edge and low-frequency shape."""
    standardized = raw / scale
    rms = standardized.std(-2)
    level = standardized.mean(-2)
    edge = standardized[..., -1, :]
    slope_weights = np.linspace(-1, 1, standardized.shape[-2])
    slope = np.einsum("...tc,t->...c", standardized, slope_weights) / (slope_weights @ slope_weights)
    low = dct(normalized, axis=-2, norm="ortho")[..., 1:9, :]
    low = low.reshape(*low.shape[:-2], -1)
    return np.concatenate([level, np.log(np.maximum(rms, 1e-8)), edge, slope, low], axis=-1)


def exact_pairs(words, meta, cut, minimum_gap):
    """Disjoint event pairs with an exchangeable categorical boundary."""
    pairs = []
    run = run_lengths(words)
    for _, cohort in meta.groupby(["subject", "record", "condition"], sort=True):
        ordered = cohort.sort_values(["hb_start", "id"]).index.to_numpy()
        starts = meta.hb_start.to_numpy()
        for site in range(SITES):
            groups = {}
            for i in ordered:
                groups.setdefault((words[i, site, cut], run[i, site, cut]), []).append(i)
            for group in groups.values():
                taken = set()
                for j, a in enumerate(group):
                    if a in taken:
                        continue
                    match = next((b for b in group[j + 1:] if b not in taken
                                  and starts[b] - starts[a] >= minimum_gap
                                  and words[a, site, cut - 1] != words[b, site, cut - 1]
                                  and words[a, site, cut + 1] != words[b, site, cut + 1]), None)
                    if match is not None:
                        taken.update((a, match))
                        pairs.append((a, match, site))
    return np.asarray(pairs, dtype=np.intp).reshape(-1, 3)


def swap_tails(words, pairs, cut, switches):
    moves = words.copy()
    source, donor, site = pairs[switches].T
    moves[source, site, cut + 1:] = words[donor, site, cut + 1:]
    moves[donor, site, cut + 1:] = words[source, site, cut + 1:]
    return moves


def count_invariants(sequence):
    """Per-phase words/edges/run ages plus word-specific completed run lengths."""
    run = run_lengths(sequence)
    next_different = np.concatenate([sequence[:, :-1] != sequence[:, 1:],
                                     np.ones((len(sequence), 1), bool)], axis=-1)
    return (
        np.stack([np.bincount(sequence[:, t], minlength=K) for t in range(CLIPS)]),
        np.stack([np.bincount(K * sequence[:, t].astype(int) + sequence[:, t + 1], minlength=K * K)
                  for t in range(CLIPS - 1)]),
        np.stack([np.bincount(CLIPS * sequence[:, t].astype(int) + run[:, t] - 1, minlength=K * CLIPS)
                  for t in range(CLIPS)]),
        np.bincount(CLIPS * sequence[next_different].astype(int) + run[next_different] - 1, minlength=K * CLIPS),
    )
