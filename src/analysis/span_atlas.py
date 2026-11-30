"""Fixed-grid measurements for the frozen typed-span physiology atlas."""

import numpy as np
from scipy import signal
from scipy.spatial.distance import cdist


def spectrum(x):
    return signal.periodogram(x, fs=200, window="hann", detrend="constant", axis=-1)


def slopes(h):
    colors = h.reshape(*h.shape[:-1], 20, 2)
    t = np.arange(20) / 10 - 0.95
    return np.einsum("...tc,t->...c", colors, t) / np.dot(t, t)


def runs(code):
    """Half-open runs. First and last bouts touch a window boundary."""
    edges = np.r_[0, 1 + np.flatnonzero(np.diff(code)), len(code)]
    return zip(code[edges[:-1]], edges[:-1], edges[1:])


def aligned_slices(length, lag):
    """Aligned EEG/Hb indices; positive lag means Hb later."""
    if abs(lag) >= length:
        raise ValueError("lag outside window")
    lo, hi = max(0, -lag), length - max(0, lag)
    return slice(lo, hi), slice(lo + lag, hi + lag)


def recurrence(values):
    values = np.asarray(values).reshape(len(values), -1)
    return cdist(values, values) / np.sqrt(values.shape[1])


def burst_envelope(x):
    y = signal.sosfiltfilt(signal.butter(3, [8, 13], fs=200, btype="bandpass", output="sos"), x, axis=-1)
    return y, np.abs(signal.hilbert(y, axis=-1))


def bit_profile(ids, n=8):
    return np.bincount(np.asarray(ids).ravel(), minlength=n)


def occupancy(ids, valid, family):
    """Seconds occupied divided by observed seconds at each native sensor."""
    n = valid.sum(axis=-1)
    return np.divide(((ids == family) & valid).sum(axis=-1), n, out=np.full(n.shape, np.nan), where=n > 0)


def person_interval(values, draws=2000):
    x = np.asarray(values, float)
    if len(x) < 2:
        return np.full((2,) + x.shape[1:], np.nan)
    idx = np.random.default_rng(17).integers(len(x), size=(draws, len(x)))
    draws = x[idx]
    supports = np.isfinite(draws).sum(axis=1)
    means = np.divide(
        np.nansum(draws, axis=1), supports, out=np.full(supports.shape, np.nan), where=supports > 0
    )
    return np.nanpercentile(means, [2.5, 97.5], axis=0)
