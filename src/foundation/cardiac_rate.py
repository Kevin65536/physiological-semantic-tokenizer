"""Candidate cardiac periods from complete EEG and optical analysis windows."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.optimize import minimize
from scipy.signal import butter, resample_poly, sosfiltfilt, windows
from scipy.special import logsumexp


BPM_GRID = np.arange(36, 199, dtype=float)
BPM_GRID.setflags(write=False)
SCORE_NAMES = (
    "spectrum", "autocorrelation", "joint_periodicity", "sensor_agreement", "wavelength_agreement",
)
QUALITY_NAMES = (
    "usable_channel_fraction", "usable_site_fraction", "observed_sample_fraction", "spectral_contrast",
    "periodicity_clarity", "sensor_consensus", "wavelength_consensus", "spectrum_acf_agreement",
)
CLARITY_INDEX = QUALITY_NAMES.index("periodicity_clarity")


@dataclass(frozen=True)
class RateEvidence:
    """One instrument's grid evidence and location-free quality descriptors."""

    scores: np.ndarray
    quality: np.ndarray
    available: bool = True

    def __post_init__(self):
        scores, quality = np.asarray(self.scores), np.asarray(self.quality)
        if (scores.shape != (len(BPM_GRID), len(SCORE_NAMES))
                or quality.shape != (len(QUALITY_NAMES),)
                or not np.isfinite(scores).all() or not np.isfinite(quality).all()
                or np.any((scores < 0) | (scores > 1)) or np.any((quality < 0) | (quality > 1))):
            raise ValueError("periodicity evidence and quality must occupy the finite unit feature space")
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "quality", quality)


def _unavailable():
    return RateEvidence(np.zeros((len(BPM_GRID), len(SCORE_NAMES))), np.zeros(len(QUALITY_NAMES)), False)


def eeg_rate_evidence(samples_uv, fs_hz, *, valid=None, remove_common=False):
    """Read all 64 registered scalp leads on their common native grid."""
    x = np.asarray(samples_uv)
    if x.ndim != 2 or x.shape[1] != 64:
        raise ValueError("EEG input must contain the 64 registered scalp leads and exclude auxiliaries")
    if valid is not None and np.shape(valid) == (len(x),):
        valid = np.asarray(valid)[:, None]
    return _extract(x, fs_hz, valid, site_width=1, remove_common=remove_common)


def optical_rate_evidence(absorbance, fs_hz, *, valid=None):
    """Read native absorbance with site and wavelength support kept explicit."""
    x = np.asarray(absorbance)
    if x.ndim != 3 or x.shape[1] == 0 or x.shape[2] != 3:
        raise ValueError("optical input must have time, nonempty path, and three wavelength axes")
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape == (x.shape[1],):
            valid = valid[:, None]
        elif valid.shape == x.shape[:2]:
            valid = valid[:, :, None]
        elif valid.shape == (len(x),):
            valid = valid[:, None, None]
        valid = np.broadcast_to(valid, x.shape).reshape(len(x), x.shape[1] * 3)
    return _extract(x.reshape(len(x), x.shape[1] * 3), fs_hz, valid, site_width=3, remove_common=False)


def cmx_eeg_rate_evidence(samples_uv, fs_hz, *, valid=None, remove_common=False):
    """Extract periodicity from the 32 released CMx scalp electrodes."""
    x = np.asarray(samples_uv)
    if x.ndim != 2 or x.shape[1] != 32:
        raise ValueError("CMx EEG input must contain only the 32 registered scalp leads")
    if valid is not None and np.shape(valid) == (len(x),):
        valid = np.asarray(valid)[:, None]
    return _extract(x, fs_hz, valid, site_width=1, remove_common=remove_common)


def cmx_optical_rate_evidence(absorbance, fs_hz, *, valid=None):
    """Use the 16 measured CMx optical paths, each with 760 and 850 nm."""
    x = np.asarray(absorbance)
    if x.ndim != 3 or x.shape[1:] != (16, 2):
        raise ValueError("CMx optical input must contain 16 distinct paths and two measured wavelengths")
    if valid is not None:
        valid = np.broadcast_to(np.asarray(valid, dtype=bool), x.shape).reshape(len(x), 32)
    return _extract(x.reshape(len(x), 32), fs_hz, valid, site_width=2, remove_common=False)


@lru_cache(maxsize=8)
def _tapers(length):
    return windows.dpss(length, NW=2., Kmax=3, sym=False).astype(np.float32)


def _at_rows(grid, values, points):
    """Interpolate all channels together along one frequency or lag axis."""
    indices = np.clip(np.searchsorted(grid, points, side="right") - 1, 0, len(grid) - 2)
    fractions = np.clip((points - grid[indices]) / (grid[indices + 1] - grid[indices]), 0, 1)
    return values[indices] + fractions[:, None] * (values[indices + 1] - values[indices])


def _periodicity(filtered, fs_hz):
    length, channels = filtered.shape
    fft_length = next_fast_len(max(2 * length, int(np.ceil(60 * fs_hz))), real=True)
    power = np.zeros((fft_length // 2 + 1, channels), dtype=np.float32)
    for taper in _tapers(length):
        amplitude = rfft(filtered * taper[:, None], n=fft_length, axis=0, workers=1)
        power += amplitude.real ** 2 + amplitude.imag ** 2
    # The 1 bpm grid is interpolation. The data and taper set the spectral width.
    wanted_hz = BPM_GRID / 60
    sampled = _at_rows(rfftfreq(fft_length, 1 / fs_hz), power, wanted_hz)
    floor = np.maximum(np.max(sampled, axis=0) * 1e-9, np.finfo(np.float32).tiny)
    log_power = np.log(np.maximum(sampled, floor))
    log_prominence = np.max(log_power, axis=0) - np.median(log_power, axis=0)
    spectrum = np.clip((log_power - np.median(log_power, axis=0)) / np.maximum(log_prominence, 1.), 0, 1)

    amplitude = rfft(filtered, n=fft_length, axis=0, workers=1)
    correlation = irfft(amplitude.real ** 2 + amplitude.imag ** 2, n=fft_length, axis=0, workers=1)
    max_lag = int(np.ceil(fs_hz / wanted_hz[0])) + 1
    lags = np.arange(max_lag + 1, dtype=float)
    denominator = np.maximum(correlation[0], np.finfo(np.float32).tiny)
    correlation = correlation[:max_lag + 1] / denominator * (length / (length - lags[:, None]))
    period = fs_hz / wanted_hz
    full = _at_rows(lags, correlation, period)
    half = _at_rows(lags, correlation, period / 2)
    # A strong half-period peak exposes common octave errors.
    autocorrelation = np.clip(full - .3 * np.maximum(half, 0), 0, 1)
    joint = np.sqrt(spectrum * autocorrelation)
    return spectrum, autocorrelation, joint, log_prominence


def _extract(x, fs_hz, valid, *, site_width, remove_common):
    if not np.isfinite(fs_hz) or fs_hz <= 2 * BPM_GRID[-1] / 60:
        raise ValueError("native sampling rate cannot cover the declared pulse frequency grid")
    if len(x) < 8 * fs_hz:
        return _unavailable()
    measured = np.isfinite(x)
    if valid is not None:
        measured &= np.broadcast_to(np.asarray(valid, dtype=bool), x.shape)
    support = measured.mean(axis=0)
    positions = np.flatnonzero(support >= .9)
    if not len(positions):
        return _unavailable()

    observed = x[:, positions].astype(np.float64, copy=True)
    # Small dropouts are interpolated using only the supplied window. Drop whole
    # channels with long consecutive holes so interpolation cannot set a period.
    time = np.arange(len(x))
    supported = []
    for j, column in enumerate(positions):
        indices = time[measured[:, column]]
        gap = np.max(np.diff(np.r_[-1, indices, len(x)])) - 1
        if gap > .5 * fs_hz:
            continue
        if len(indices) != len(time):
            observed[:, j] = np.interp(time, indices, observed[indices, j])
        supported.append(j)
    if not supported:
        return _unavailable()
    positions = positions[supported]
    observed = observed[:, supported]
    scales = np.quantile(observed, [.05, .95], axis=0)
    span = scales[1] - scales[0]
    keep = span > np.finfo(float).eps * np.maximum(1., np.abs(scales).max(axis=0))
    if not keep.any():
        return _unavailable()
    positions, observed, span = positions[keep], observed[:, keep], span[keep]
    observed -= np.median(observed, axis=0)
    observed = np.clip(observed, -4 * span, 4 * span)
    if remove_common:
        observed -= np.median(observed, axis=1, keepdims=True)
    band = butter(3, [.42, min(7.5, .45 * fs_hz)], btype="bandpass", fs=fs_hz, output="sos")
    filtered = sosfiltfilt(band, observed, axis=0).astype(np.float32)
    power = np.mean(np.square(filtered), axis=0)
    reference = np.mean(np.square(observed), axis=0)
    usable = (power > np.finfo(np.float32).tiny) & (power >= 1e-12 * reference)
    if remove_common:
        usable &= power >= 1e-12 * (span * span)
    if not usable.any():
        return _unavailable()
    positions, filtered = positions[usable], filtered[:, usable]
    # Preserve every lead. The pulse bandwidth lies well below the antialiased
    # analysis grid, while optical data at the native MIND rate stay native.
    factor = max(1, int(fs_hz // 80))
    analysis = resample_poly(filtered, 1, factor, axis=0) if factor > 1 else filtered
    spectrum, acf, joint, prominence = _periodicity(analysis, fs_hz / factor)
    grid_displacement = BPM_GRID[:, None] - BPM_GRID[joint.argmax(axis=0)]
    vote_strength = joint.max(axis=0) * np.clip(prominence / 8, 0, 1)
    votes = np.exp(-.5 * (grid_displacement / 3) ** 2) * vote_strength

    # Each native site has equal influence. The second-highest wave vote at a
    # site explicitly requires corroboration from another wavelength.
    sites = positions // site_width
    unique_sites = np.unique(sites)
    by_site = np.stack([np.stack((spectrum[:, sites == site].mean(axis=1), acf[:, sites == site].mean(axis=1),
                                  joint[:, sites == site].mean(axis=1), votes[:, sites == site].mean(axis=1)))
                        for site in unique_sites])
    base = by_site.mean(axis=0).T
    two_wave_sites = [votes[:, sites == site] for site in unique_sites if np.count_nonzero(sites == site) >= 2]
    wavelength = (np.mean([np.sort(values, axis=1)[:, -2] for values in two_wave_sites], axis=0)
                  if two_wave_sites else np.zeros(len(BPM_GRID)))
    scores = np.column_stack((base, wavelength))
    spectrum_total, acf_total = base[:, :2].sum(axis=0)
    support_overlap = np.minimum(base[:, 0] / max(spectrum_total, 1e-12),
                                 base[:, 1] / max(acf_total, 1e-12)).sum()
    quality = np.array([
        len(positions) / x.shape[1], len(unique_sites) / (x.shape[1] / site_width), support[positions].mean(),
        np.clip(np.median(prominence) / 8, 0, 1), np.max(base[:, 2] * base[:, 3]) ** .5,
        base[:, 3].max(), wavelength.max(), support_overlap,
    ])
    return RateEvidence(np.clip(scores, 0, 1), np.clip(quality, 0, 1))


def consensus_scores(eeg_evidence, optical_evidence):
    """A fixed robust combination of sensor, spectrum, and autocorrelation votes."""
    curves, weights = [], []
    for evidence in (eeg_evidence, optical_evidence):
        if evidence is None or not evidence.available:
            continue
        spectrum, autocorrelation, joint, sensor, wavelength = evidence.scores.T
        wave_vote = wavelength if wavelength.max() > 0 else sensor
        curves.append(.25 * spectrum + .15 * autocorrelation + .35 * joint + .2 * sensor + .05 * wave_vote)
        weights.append(.15 + evidence.quality[CLARITY_INDEX])
    if not curves:
        return np.full(len(BPM_GRID), np.nan)
    score = np.average(curves, axis=0, weights=weights)
    if len(curves) == 2:
        score += .2 * np.sqrt(curves[0] * curves[1])
    return score


def consensus_rate(eeg_evidence, optical_evidence):
    """Return the strongest peak on the common grid, or NaN with no instrument."""
    score = consensus_scores(eeg_evidence, optical_evidence)
    return float(BPM_GRID[score.argmax()]) if np.isfinite(score).all() else float("nan")


def _rows(eeg_evidence, optical_evidence, size=None):
    views = [None if view is None else [view] if isinstance(view, RateEvidence) else list(view)
             for view in (eeg_evidence, optical_evidence)]
    size = next((len(view) for view in views if view is not None), size)
    if size is None or size <= 0 or any(view is not None and len(view) != size for view in views):
        raise ValueError("EEG and optical evidence lists must share the same nonzero ordered window count")
    return [view if view is not None else [None] * size for view in views]


def _design(eeg_evidence, optical_evidence, waveforms, size=None):
    views = _rows(eeg_evidence, optical_evidence, size)
    size = len(views[0])
    frequency = (BPM_GRID - 110) / 50
    frequency_prior = np.column_stack((frequency, frequency ** 2,
                                      np.exp(-.5 * ((BPM_GRID[:, None] - np.arange(50, 181, 20)) / 15) ** 2)))
    design = [np.broadcast_to(frequency_prior, (size, *frequency_prior.shape))]
    periodicities = []
    for view in views:
        qualities = np.zeros((size, len(QUALITY_NAMES) + 1))
        spectra = np.zeros((size, len(BPM_GRID), len(SCORE_NAMES))) if waveforms else None
        for i, evidence in enumerate(view):
            if evidence is None or not evidence.available:
                continue
            qualities[i, 0] = 1
            qualities[i, 1:] = evidence.quality
            if waveforms:
                spectra[i] = evidence.scores
        # These location-free predictors can learn a varying prior but do not
        # retrieve any waveform score, frequency argmax or clock metadata.
        design.extend((qualities[:, None, :] * frequency[None, :, None],
                       qualities[:, None, :] * frequency[None, :, None] ** 2))
        if waveforms:
            joint = spectra[:, :, SCORE_NAMES.index("joint_periodicity")]
            periodicities.append(joint)
            design.extend((spectra, qualities[:, None, 1:] * joint[:, :, None]))
    if waveforms:
        design.append(np.sqrt(periodicities[0] * periodicities[1])[:, :, None])
    return np.concatenate(design, axis=-1)


@dataclass(frozen=True)
class CardiacRateReadout:
    """A fitted candidate softmax with fixed feature ordering and bpm support."""

    coefficients: np.ndarray
    waveforms: bool

    def predict_proba(self, eeg_evidence, optical_evidence):
        design = _design(eeg_evidence, optical_evidence, self.waveforms)
        logits = design @ self.coefficients
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))

    def predict(self, eeg_evidence, optical_evidence):
        """The candidate posterior median minimizes absolute loss on the grid."""
        posterior = self.predict_proba(eeg_evidence, optical_evidence)
        return BPM_GRID[(posterior.cumsum(axis=1) >= .5).argmax(axis=1)]


def fit_rate_readout(eeg_evidence, optical_evidence, target_bpm, *, weights=None, ridge=.03, waveforms=True):
    """Fit on declared training windows. Target values enter only this routine."""
    target = np.asarray(target_bpm, dtype=float)
    if (target.ndim != 1 or not target.size or not np.isfinite(target).all()
            or np.any((target < BPM_GRID[0]) | (target > BPM_GRID[-1]))):
        raise ValueError("reference BPM must be a finite 1D vector on the declared grid support")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("candidate softmax needs positive ridge regularization")
    design = _design(eeg_evidence, optical_evidence, bool(waveforms), len(target))
    if design.shape[0] != len(target):
        raise ValueError("each reference BPM must have one aligned evidence row")
    weight = np.ones(len(target)) if weights is None else np.asarray(weights, dtype=float)
    if weight.shape != target.shape or not np.isfinite(weight).all() or (weight < 0).any() or weight.sum() <= 0:
        raise ValueError("fit weights must be finite, nonnegative, and nonzero on the training windows")
    weight = weight / weight.sum()
    soft_targets = np.exp(-.5 * ((target[:, None] - BPM_GRID) / 1.5) ** 2)
    soft_targets /= soft_targets.sum(axis=1, keepdims=True)
    width = design.shape[-1]
    flattened = design.reshape(-1, width)

    def objective(coeff):
        logits = (flattened @ coeff).reshape(len(target), len(BPM_GRID))
        normalized = logits - logsumexp(logits, axis=1, keepdims=True)
        error = weight[:, None] * (np.exp(normalized) - soft_targets)
        loss = -np.sum(weight[:, None] * soft_targets * normalized) + (.5 * ridge) * (coeff @ coeff)
        gradient = flattened.T @ error.ravel() + ridge * coeff
        return loss, gradient

    result = minimize(objective, np.zeros(width), jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-10})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"candidate rate readout did not fit: {result.message}")
    return CardiacRateReadout(result.x, bool(waveforms))
