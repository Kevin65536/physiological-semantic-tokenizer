"""Channel-set cardiac features and same-ordinal donor opportunities."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import cardiac_rate, cardiac_transient


WINDOW_S = 30
OPTICAL_LOWPASS_HZ = 4.


@dataclass(frozen=True)
class RecordRateEvidence:
    pooled: cardiac_rate.RateEvidence
    physical_bpm: float
    planned_windows: int
    used_windows: int


def record_rate_evidence(values, fs_hz, *, feature, valid=None):
    """Pool a single instrument's complete windows, with channels unordered."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[1] < 1:
        raise ValueError("record evidence requires a samples-by-channels measurement")
    if feature not in {"eeg_voltage", "eeg_energy", "optical"}:
        raise ValueError("record evidence feature is outside the declared comparisons")
    upper_hz = {"eeg_voltage": cardiac_rate.BPM_GRID[-1] / 60,
                "eeg_energy": cardiac_transient.EEG_BAND_HZ[-1], "optical": OPTICAL_LOWPASS_HZ}[feature]
    minimum_rate = 2 * upper_hz
    if not np.isfinite(fs_hz) or fs_hz <= minimum_rate:
        raise ValueError("record does not support the requested physical bandwidth")
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape == (len(x),):
            valid = valid[:, None]
        valid = np.broadcast_to(valid, x.shape)
    bin_count = int(len(x) / (WINDOW_S * fs_hz))
    boundaries = np.ceil(np.arange(bin_count + 1) * WINDOW_S * fs_hz - 1.e-8).astype(int)
    views = []
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        window = slice(start, stop)
        mask = None if valid is None else valid[window]
        item = _window_evidence(x[window], fs_hz, mask, feature)
        if item.available:
            views.append(item)
    if len(views) < 2:
        return RecordRateEvidence(cardiac_rate._unavailable(), float("nan"), bin_count, len(views))
    pooled = cardiac_rate.RateEvidence(np.median([item.scores for item in views], axis=0),
                                       np.median([item.quality for item in views], axis=0))
    rates = [cardiac_rate.consensus_rate(None, item) if feature == "optical" else cardiac_rate.consensus_rate(item, None)
             for item in views]
    return RecordRateEvidence(pooled, float(np.median(rates)), bin_count, len(views))


def _window_evidence(values, fs_hz, mask, feature):
    if feature == "eeg_voltage":
        return cardiac_rate._extract(values, fs_hz, mask, site_width=1, remove_common=False)
    clean, support = cardiac_transient._supported_channels(values, fs_hz, mask)
    if clean.shape[1] == 0:
        return cardiac_rate._unavailable()
    clean -= np.median(clean, axis=0)
    span = np.ptp(np.quantile(clean, [.02, .98], axis=0), axis=0)
    bounded = np.clip(clean, -8 * span, 8 * span)
    if feature == "optical":
        band = butter(4, OPTICAL_LOWPASS_HZ, fs=fs_hz, output="sos")
        filtered = sosfiltfilt(band, bounded, axis=0)
        evidence = cardiac_rate._extract(filtered, fs_hz, None, site_width=1, remove_common=False)
    else:
        band = butter(4, cardiac_transient.EEG_BAND_HZ, btype="bandpass", fs=fs_hz, output="sos")
        filtered = sosfiltfilt(band, bounded, axis=0)
        evidence = cardiac_transient._energy_periodicity(filtered, fs_hz)
    if not evidence.available:
        return evidence
    quality = evidence.quality.copy()
    quality[:2] *= clean.shape[1] / values.shape[1]
    quality[2] = support.mean()
    return cardiac_rate.RateEvidence(evidence.scores, quality)


def same_ordinal_donors(record_keys):
    """Enumerate every distinct-person intact donor pair before examining outcomes."""
    order = tuple(record_keys)
    if len(set(order)) != len(order) or any(ordinal not in (1, 2) for _, ordinal in order):
        raise ValueError("held input identities must be unique person/date-ordinal pairs")
    return tuple(tuple(j for j, (other, visit) in enumerate(order) if other != person and visit == ordinal)
                 for person, ordinal in order)
