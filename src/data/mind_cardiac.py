"""Native MIND windows and independent ECG labels for cardiac-rate evaluation."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, filtfilt, find_peaks, iirnotch, sosfiltfilt


WINDOW_SECONDS = 30
PHASE_END_SECONDS = 10
ECG_EDGE_SECONDS = .5
ECG_MATCH_SECONDS = .06
ECG_MIN_AGREEMENT = .9
MIN_INTERVALS = 12
MIN_BPM, MAX_BPM = 36, 198


@dataclass(frozen=True)
class CardiacWindow:
    half: int
    window_index: int
    eeg: slice
    optical: slice
    clock_valid: bool


@dataclass(frozen=True)
class ECGPeaks:
    mne: np.ndarray
    energy: np.ndarray


@dataclass(frozen=True)
class ECGLabel:
    bpm: float
    mean_period_s: float
    median_period_s: float
    mne_count: int
    energy_count: int
    matched_count: int
    clean_interval_count: int
    status: str


def plan_cardiac_windows(events, eeg_samples, eeg_rate_hz, optical_timestamps_s):
    """Use each native first direction marker as one half's elapsed-time origin."""
    optical_time = np.asarray(optical_timestamps_s, dtype=float)
    if (eeg_samples <= 0 or eeg_rate_hz <= 0 or optical_time.ndim != 1 or len(optical_time) < 2
            or not np.isfinite(optical_time).all() or np.any(np.diff(optical_time) <= 0)):
        raise ValueError("invalid MIND cardiac native record support")
    anchors = events[["session", "eeg_onset_s", "fnirs_onset_s", "timing_valid"]]
    if list(anchors.session.unique()) != [1, 2]:
        raise ValueError("MIND cardiac windows require two ordered registered halves")
    previous_end = np.array([-np.inf, -np.inf])
    eeg_stop = eeg_samples / eeg_rate_hz
    optical_stop = optical_time[-1] + np.median(np.diff(optical_time))
    for half, rows in anchors.groupby("session", sort=False):
        marks = rows[["eeg_onset_s", "fnirs_onset_s"]].to_numpy(dtype=float)
        if (len(marks) != 20 or not np.isfinite(marks).all() or np.any(np.diff(marks, axis=0) <= 0)
                or np.any(marks[0] < previous_end) or marks[0, 0] < 0 or marks[0, 1] < optical_time[0]):
            raise ValueError("MIND cardiac half lacks ordered disjoint native support")
        clipped_end = np.minimum(marks[-1] + PHASE_END_SECONDS, [eeg_stop, optical_stop])
        elapsed = float((clipped_end - marks[0]).min())
        if elapsed < WINDOW_SECONDS:
            raise ValueError("MIND cardiac half lacks a complete planned native window")
        n_windows = int(np.floor((elapsed + 1.e-8) / WINDOW_SECONDS))
        for index in range(n_windows):
            order = WINDOW_SECONDS * np.array([index, index + 1])
            start_e, stop_e = np.ceil((marks[0, 0] + order) * eeg_rate_hz - 1.e-8).astype(int)
            start_o, stop_o = np.searchsorted(optical_time, marks[0, 1] + order)
            yield CardiacWindow(
                int(half), index, slice(start_e, stop_e), slice(int(start_o), int(stop_o)),
                clock_valid=bool(rows.timing_valid.all()),
            )
        previous_end = clipped_end


def notch_mains(values, fs_hz):
    """Filter the known 50 Hz line in the measured auxiliary lead only."""
    b, a = iirnotch(50., 30., fs=fs_hz)
    return filtfilt(b, a, detrend_ecg(values))


def detrend_ecg(values):
    signal = np.asarray(values, dtype=float)
    if signal.ndim != 1 or len(signal) < 120 or not np.isfinite(signal).all() or not np.ptp(signal) > 0:
        raise ValueError("ECG reference must be a finite nonconstant time series")
    return signal - np.median(signal)


def detect_ecg_peaks(values_uv, fs_hz):
    """Use independent amplitude and derivative-energy detectors on the ECG alone."""
    import mne

    if fs_hz != 1000:
        raise ValueError("expected the verified MIND 1000 Hz Curry ECG clock")
    line_rejected = notch_mains(values_uv, fs_hz)
    raw = mne.io.RawArray((line_rejected * 1.e-6)[None], mne.create_info(["EKG"], fs_hz, "ecg"),
                          verbose="ERROR")
    detector_a = mne.preprocessing.find_ecg_events(raw, ch_name="EKG", l_freq=5, h_freq=35,
                                                   verbose="ERROR")[0][:, 0]
    clean = sosfiltfilt(butter(3, [8, 24], fs=fs_hz, btype="bandpass", output="sos"), line_rejected)
    derivative = np.gradient(clean)
    energy = uniform_filter1d(derivative ** 2, int(round(.08 * fs_hz)))
    center, high = np.quantile(energy, [.5, .95])
    centers, _ = find_peaks(energy, distance=round(.30 * fs_hz), prominence=.50 * (high - center))
    half = round(.065 * fs_hz)
    centers = centers[(centers >= half) & (centers < len(clean) - half)]
    detector_b = np.asarray([k - half + np.abs(clean[k-half:k+half+1]).argmax() for k in centers], dtype=int)
    return ECGPeaks(np.asarray(detector_a, dtype=int), detector_b)


def match_beat_indices(a, b, tolerance_samples):
    """One-to-one ordered matching with an explicit tolerance in native samples."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if (a.ndim != 1 or b.ndim != 1 or tolerance_samples < 0
            or np.any(np.diff(a) <= 0) or np.any(np.diff(b) <= 0)):
        raise ValueError("ECG peak arrays must be strictly ordered without duplicates")
    i, j, pairs = 0, 0, []
    while i < len(a) and j < len(b):
        delta = b[j] - a[i]
        if abs(delta) <= tolerance_samples:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif delta < 0:
            j += 1
        else:
            i += 1
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def make_ecg_label(peaks, support, fs_hz, *, clock_valid=True):
    """Report the median and mean RR in a complete supported ECG window."""
    edge = round(ECG_EDGE_SECONDS * fs_hz)
    start, stop = support.start + edge, support.stop - edge
    a = peaks.mne[(peaks.mne >= start) & (peaks.mne < stop)]
    b = peaks.energy[(peaks.energy >= start) & (peaks.energy < stop)]
    pairs = match_beat_indices(a, b, round(ECG_MATCH_SECONDS * fs_hz))
    common = np.diff(pairs, axis=0)
    consecutive = (common == 1).all(1)
    periods = np.diff(a[pairs[:, 0]] / fs_hz)[consecutive]
    periods = periods[(periods >= 60 / MAX_BPM) & (periods <= 60 / MIN_BPM)]
    counts = (len(a), len(b), len(pairs), len(periods))
    if not clock_valid:
        status = "unsupported_clock"
    elif not len(a) or not len(b):
        status = "missing_ecg_detections"
    elif len(pairs) / max(len(a), len(b)) < ECG_MIN_AGREEMENT:
        status = "ecg_detector_disagreement"
    elif len(periods) < MIN_INTERVALS:
        status = "insufficient_clean_rr"
    else:
        median, mean = float(np.median(periods)), float(np.mean(periods))
        return ECGLabel(60. / median, mean, median, *counts, "supported")
    return ECGLabel(np.nan, np.nan, np.nan, *counts, status)
