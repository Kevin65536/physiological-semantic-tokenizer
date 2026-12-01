"""ECG-independent CMx transient and optical octave evidence on the cardiac grid."""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from . import cardiac_rate


EEG_BAND_HZ = (5., 25.)
EEG_ENVELOPE_SIGMA_S = .035
EEG_SPATIAL_RANK = 3
EEG_SPATIAL_WEIGHT = .25
EEG_PHASE_SEED = 2237
OPTICAL_MIN_SPECTRUM = .25
OPTICAL_NATIVE_LIMIT = .45


def eeg_transient_rate_evidence(samples_uv, fs_hz, *, valid=None, remove_common=False,
                                spatial=True, phase_shuffle=False):
    """Score 5–25 Hz burst envelopes from scalp leads and local spatial modes.

    The modes are eigenvectors of the within-window, robustly scaled EEG
    covariance. Setting ``spatial=False`` keeps only the lead envelopes.
    Applying a shared frequency-wise phase perturbation preserves power and
    cross-spectra while disrupting temporal concentration across frequencies.
    The returned five score columns occupy the ordinary EEG evidence slots.
    """
    x = np.asarray(samples_uv, dtype=float)
    if x.ndim != 2 or x.shape[1] != 32:
        raise ValueError("transient evidence requires exactly the 32 CMx scalp EEG leads")
    if not np.isfinite(fs_hz) or fs_hz <= 2 * EEG_BAND_HZ[1]:
        raise ValueError("native sampling cannot represent the 5–25 Hz EEG band")
    if len(x) < 8 * fs_hz:
        return cardiac_rate._unavailable()

    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape == (len(x),):
            valid = valid[:, None]
    observed, support = _supported_channels(x, fs_hz, valid)
    if observed.shape[1] == 0:
        return cardiac_rate._unavailable()

    observed -= np.median(observed, axis=0)
    span = np.ptp(np.quantile(observed, [.02, .98], axis=0), axis=0)
    observed = np.clip(observed, -8 * span, 8 * span)
    if remove_common:
        observed -= np.median(observed, axis=1, keepdims=True)
    band = butter(4, EEG_BAND_HZ, fs=fs_hz, btype="bandpass", output="sos")
    filtered = sosfiltfilt(band, observed, axis=0)
    scale = np.ptp(np.quantile(filtered, [.02, .98], axis=0), axis=0)
    use = scale > 1.e-9 * np.maximum(1., span)
    if not np.any(use):
        return cardiac_rate._unavailable()

    normalized = np.clip(filtered[:, use] / scale[use], -6, 6)
    if phase_shuffle:
        normalized = _fixed_phase_shuffle(normalized)
    leads = _energy_periodicity(normalized, fs_hz)
    if not leads.available:
        return leads
    scores, quality = leads.scores.copy(), leads.quality.copy()
    if spatial and normalized.shape[1] > 1:
        covariance = normalized.T @ normalized / len(normalized)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        top = np.flatnonzero(eigenvalues >= .05 * eigenvalues[-1])[-EEG_SPATIAL_RANK:]
        modes = _energy_periodicity(normalized @ eigenvectors[:, top], fs_hz)
        if modes.available:
            scores = (1 - EEG_SPATIAL_WEIGHT) * scores + EEG_SPATIAL_WEIGHT * modes.scores
            quality[3:] = (1 - EEG_SPATIAL_WEIGHT) * quality[3:] + EEG_SPATIAL_WEIGHT * modes.quality[3:]
    quality[:2] *= use.sum() / x.shape[1]
    quality[2] = support[use].mean()
    return cardiac_rate.RateEvidence(scores, quality)


def _supported_channels(x, fs_hz, valid):
    measured = np.isfinite(x)
    if valid is not None:
        measured &= np.broadcast_to(np.asarray(valid, dtype=bool), x.shape)
    support = measured.mean(axis=0)
    time = np.arange(len(x))
    signals, fractions = [], []
    for channel in np.flatnonzero(support >= .9):
        indices = time[measured[:, channel]]
        if (np.diff(np.r_[-1, indices, len(x)]).max() - 1) > .5 * fs_hz:
            continue
        filled = x[:, channel] if len(indices) == len(x) else np.interp(time, indices, x[indices, channel])
        signals.append(filled)
        fractions.append(support[channel])
    observed = np.column_stack(signals) if signals else np.empty((len(x), 0))
    return observed, np.asarray(fractions)


def _energy_periodicity(waveforms, fs_hz):
    energy = gaussian_filter1d(np.square(waveforms), EEG_ENVELOPE_SIGMA_S * fs_hz, axis=0)
    return cardiac_rate._extract(np.sqrt(np.maximum(energy, 0)), fs_hz, None, site_width=1, remove_common=False)


def _fixed_phase_shuffle(waveforms):
    samples = len(waveforms)
    spectral = rfft(waveforms, axis=0, workers=1)
    rng = np.random.default_rng(EEG_PHASE_SEED)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(len(spectral), 1)))
    phase[0] = 1
    if samples % 2 == 0:
        phase[-1] = 1
    return irfft(spectral * phase, n=samples, axis=0, workers=1)


def optical_harmonic_support(evidence, *, upper_native_power=None):
    """Return paired evidence for a candidate's lower and higher octave roles.

    Both frequencies need measured spectral support. The candidate itself
    also needs its measured recurrence. Beyond-grid promotion requires extra
    native optical measurements supplied by the caller.
    """
    if not isinstance(evidence, cardiac_rate.RateEvidence):
        raise TypeError("harmonic comparison requires existing optical RateEvidence")
    grid = cardiac_rate.BPM_GRID
    spectrum, recurrence = evidence.scores[:, :2].T
    spectral_line = np.where(spectrum >= OPTICAL_MIN_SPECTRUM, spectrum, 0.)
    double = np.interp(2 * grid, grid, spectral_line, left=0., right=0.)
    if upper_native_power is not None:
        use_native = 2 * grid > grid[-1]
        double[use_native] = upper_native_power[use_native]
    half = np.interp(.5 * grid, grid, spectral_line, left=0., right=0.)
    own = spectral_line * recurrence
    lower_role = np.sqrt(own * double)
    higher_role = np.sqrt(own * half)
    return np.column_stack((lower_role, higher_role))


def _native_upper_harmonic_power(absorbance, fs_hz, valid):
    """Native multitaper spectrum above the old grid wherever it is observable."""
    x = np.asarray(absorbance, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (16, 2):
        raise ValueError("native harmonic support needs 16 paths and two measured wavelengths")
    limit_hz = OPTICAL_NATIVE_LIMIT * fs_hz
    wanted_hz = 2 * cardiac_rate.BPM_GRID / 60
    wanted = (wanted_hz > cardiac_rate.BPM_GRID[-1] / 60) & (wanted_hz <= limit_hz)
    power_support = np.zeros(len(wanted_hz))
    if not np.any(wanted) or len(x) < 8 * fs_hz:
        return power_support
    if valid is not None:
        valid = np.broadcast_to(np.asarray(valid, dtype=bool), x.shape).reshape(len(x), 32)
    observed, _ = _supported_channels(x.reshape(len(x), 32), fs_hz, valid)
    if observed.shape[1] == 0:
        return power_support
    observed -= np.median(observed, axis=0)
    span = np.ptp(np.quantile(observed, [.05, .95], axis=0), axis=0)
    nonflat = span > np.finfo(float).eps
    if not np.any(nonflat):
        return power_support
    bounded = np.clip(observed[:, nonflat], -4 * span[nonflat], 4 * span[nonflat])
    band = butter(3, [.42, min(7.5, limit_hz)], fs=fs_hz, btype="bandpass", output="sos")
    filtered = sosfiltfilt(band, bounded, axis=0)
    fft_length = next_fast_len(max(2 * len(filtered), int(np.ceil(60 * fs_hz))), real=True)
    spectrum = sum(np.abs(rfft(filtered * taper[:, None], n=fft_length, axis=0, workers=1)) ** 2
                   for taper in cardiac_rate._tapers(len(filtered)))
    supported_grid_hz = np.arange(36., min(396., limit_hz * 60) + 1.e-9) / 60
    sampled = cardiac_rate._at_rows(rfftfreq(fft_length, 1 / fs_hz), spectrum, supported_grid_hz)
    floor = np.maximum(np.max(sampled, axis=0) * 1.e-9, np.finfo(float).tiny)
    power = np.log(np.maximum(sampled, floor))
    above_floor = power - np.median(power, axis=0)
    unit_power = np.clip(above_floor / np.maximum(np.max(above_floor, axis=0), 1.), 0, 1)
    harmonic = np.median(unit_power, axis=1)
    candidate = np.interp(wanted_hz[wanted], supported_grid_hz, harmonic, left=0., right=0.)
    power_support[wanted] = np.where(candidate >= OPTICAL_MIN_SPECTRUM, candidate, 0.)
    return power_support


def optical_harmonic_rate_evidence(evidence, fs_hz, *, absorbance=None, valid=None):
    """Retain original optical scores and add octave support through vote slots.

    Pass the original native window to admit observable harmonics above the
    old grid, capped at 45% of native sampling rate. The first three columns
    and all location-free quality fields are preserved.
    The fourth and fifth slots are the maximum of their original vote and the
    lower- and higher-octave role respectively, with no additional model width.
    """
    if not np.isfinite(fs_hz) or fs_hz <= 2 * cardiac_rate.BPM_GRID[-1] / 60:
        raise ValueError("native sampling cannot cover the optical cardiac candidate grid")
    if not isinstance(evidence, cardiac_rate.RateEvidence):
        raise TypeError("harmonic comparison requires existing optical RateEvidence")
    if not evidence.available:
        return evidence
    upper = None if absorbance is None else _native_upper_harmonic_power(absorbance, fs_hz, valid)
    roles = optical_harmonic_support(evidence, upper_native_power=upper)
    scores = evidence.scores.copy()
    scores[:, 3:] = np.maximum(scores[:, 3:], roles)
    return cardiac_rate.RateEvidence(scores, evidence.quality)
