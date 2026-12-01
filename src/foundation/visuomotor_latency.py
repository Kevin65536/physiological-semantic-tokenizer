"""Prestimulus sensor features and grouped joystick latency readouts."""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal.windows import dpss


EEG_WINDOW_S = (-2.5, -.5)
OPTICAL_WINDOW_S = (-13., -1.)
EEG_GROUPS = ("left_motor", "right_motor", "posterior")
OPTICAL_GROUPS = ("anterior", "posterior")
OPTICAL_MIN_FRACTION = .90
OPTICAL_MIN_PATHS = 3
EEG_BANDS = (("theta", 4., 7.), ("alpha_mu", 8., 12.), ("beta", 13., 24.))
HISTORY_NAMES = ("previous_rt_s", "median_last_three_rt_s", "past_responses_in_history")
MODELS = ("task_history", "eeg", "optical", "additive", "within_eeg", "within_optical", "interaction")
RIDGES = (.001, .01, .1, 1.)
RT_UPPER_BOUND_S = 2.2


@dataclass(frozen=True)
class TrialEvidence:
    names: tuple[str, ...]
    values: np.ndarray
    available: bool
    status: str
    native_samples: int = 0
    first_time_s: float | None = None
    last_time_s: float | None = None
    qualified_by_cell: dict = field(default_factory=dict)


def _evidence(names, values, status, local_time=None, counts=None):
    if local_time is None:
        return TrialEvidence(names, np.full(len(names), np.nan), False, status)
    return TrialEvidence(names, values, status == "supported", status, len(local_time),
                         float(local_time[0]), float(local_time[-1]), counts or {})


def _groups(groups, order, channels):
    if set(groups.keys()) != set(order):
        raise ValueError("Sensor region names differ from their declared order")
    result = []
    for name in order:
        indices = np.asarray(groups[name])
        if (indices.ndim != 1 or len(indices) == 0 or not np.issubdtype(indices.dtype, np.integer)
                or len(np.unique(indices)) != len(indices) or np.any((indices < 0) | (indices >= channels))):
            raise ValueError("Sensor regions require distinct valid indices in each group")
        result.append(indices)
    return result


def _native_prefix(samples, timestamps, onset_s, valid, interval):
    times = np.asarray(timestamps)
    if times.shape != (len(samples),) or not np.isfinite(onset_s):
        raise ValueError("Native timestamps and independently verified stimulus time are required")
    a, b = onset_s + np.asarray(interval)
    first, stop = np.searchsorted(times, (a, b), side="left")
    span = times[first:stop]
    if len(span) < 5:
        return None, "insufficient_native_prefix"
    delta = np.diff(span)
    dt = float(np.median(delta))
    if (not np.isfinite(span[[0, -1]]).all() or not np.isfinite(delta).all() or dt <= 0
            or np.any(delta <= 0) or np.max(np.abs(delta - dt)) > .1 * dt):
        return None, "discontinuous_native_prefix"
    if (span[0] - a > 1.01 * dt or b - span[-1] > 1.01 * dt
            or span[0] < a - 1.e-9 or span[-1] >= b):
        return None, "insufficient_native_prefix"
    values = np.asarray(samples[first:stop], dtype=float)
    measured = np.isfinite(values)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape == (len(samples),):
            mask = mask.reshape((len(samples),) + (1,) * (samples.ndim - 1))
        if samples.ndim == 3 and mask.shape == samples.shape[:2]:
            mask = mask[..., None]
        measured &= np.broadcast_to(mask, samples.shape)[first:stop]
    return (span - onset_s, dt, values, measured), "supported"


@lru_cache(maxsize=8)
def _spectral_tapers(length):
    return dpss(length, NW=2., Kmax=3, sym=False)


def eeg_pre_stimulus(samples, times, onset_s, groups, *, valid=None):
    """Return regional prestimulus log-power and left-minus-right sensor scores."""
    x = np.asarray(samples)
    if x.ndim != 2:
        raise ValueError("EEG must be time by scalp electrode")
    indices = _groups(groups, EEG_GROUPS, x.shape[1])
    names = tuple(f"{region}_{band}_log_power" for region in EEG_GROUPS for band, _, _ in EEG_BANDS)
    names += tuple(f"left_motor_minus_right_{band}" for band, _, _ in EEG_BANDS)
    prefix, status = _native_prefix(x, times, onset_s, valid, EEG_WINDOW_S)
    if prefix is None:
        return _evidence(names, None, status)
    time, dt, values, measured = prefix
    if .5 / dt <= max(band[2] for band in EEG_BANDS):
        return _evidence(names, np.full(len(names), np.nan), "spectral_bandwidth_unavailable", time)
    # Full support is per electrode. A region may use another admitted lead;
    # no missing samples are filled across the physical window.
    full = measured.all(axis=0)
    use = np.zeros(x.shape[1], dtype=bool)
    use[full] = np.ptp(values[:, full], axis=0) > 0
    counts = {name: int(use[group].sum()) for name, group in zip(EEG_GROUPS, indices, strict=True)}
    if not all(counts.values()):
        return _evidence(names, np.full(len(names), np.nan), "unavailable_eeg_region", time, counts)

    channels, size = np.flatnonzero(use), len(values)
    z = values[:, channels] - values[:, channels].mean(axis=0)
    freq = rfftfreq(size, dt)
    psd = np.mean([abs(rfft(z * taper[:, None], axis=0, workers=1)) ** 2
                   for taper in _spectral_tapers(size)], axis=0) * (2 * dt)
    band_power = np.column_stack([psd[(freq >= lo) & (freq <= hi)].sum(axis=0) / (size * dt)
                                  for _, lo, hi in EEG_BANDS])
    log_power = np.log(np.maximum(band_power, 1.e-12))
    regions = np.stack([np.median(log_power[np.isin(channels, group)], axis=0) for group in indices])
    evidence = np.r_[regions.ravel(), regions[0] - regions[1]]
    return _evidence(names, evidence, "supported", time, counts)


def optical_pre_stimulus(samples, times, onset_s, groups, *, valid=None,
                        components=("low_wavelength", "high_wavelength")):
    """Measure relative optical-density level and slope at the two original wavelengths."""
    x = np.asarray(samples)
    if (x.ndim != 3 or not groups or x.shape[2] != len(components) or not components
            or len(set(components)) != len(components)):
        raise ValueError("Optical samples must have named time, location and component axes")
    order = OPTICAL_GROUPS
    indices = _groups(groups, order, x.shape[1])
    names = tuple(f"{region}_{component}_{feature}" for region in order for component in components
                  for feature in ("late_minus_early", "slope_per_s"))
    prefix, status = _native_prefix(x, times, onset_s, valid, OPTICAL_WINDOW_S)
    if prefix is None:
        return _evidence(names, None, status)
    time, _, values, measured = prefix
    positive = measured & (values > 0)
    early, late = time < OPTICAL_WINDOW_S[0] + 3., time >= OPTICAL_WINDOW_S[1] - 3.
    eligible = ((positive.mean(axis=0) >= OPTICAL_MIN_FRACTION)
                & (positive[early].mean(axis=0) >= OPTICAL_MIN_FRACTION)
                & (positive[late].mean(axis=0) >= OPTICAL_MIN_FRACTION))
    counts = {f"{name}_{component}": int(eligible[group, j].sum())
              for name, group in zip(order, indices, strict=True) for j, component in enumerate(components)}
    if min(counts.values()) < OPTICAL_MIN_PATHS:
        return _evidence(names, np.full(len(names), np.nan), "unavailable_optical_region_component", time, counts)
    evidence = []
    for group in indices:
        for component in range(len(components)):
            use = group[eligible[group, component]]
            available = positive[:, use, component]
            observed = np.where(available, values[:, use, component], np.nan)
            # Positive optical density means less received light than in the
            # same prefix's initial reference segment.
            od = np.log(np.nanmedian(observed[early], axis=0)) - np.log(observed)
            position = np.nanmedian(od[late], axis=0) - np.nanmedian(od[early], axis=0)
            observed_time = np.where(available, time[:, None], np.nan)
            centered = observed_time - np.nanmean(observed_time, axis=0)
            slope = np.nansum(centered * (od - np.nanmean(od, axis=0)), axis=0) / np.nansum(centered ** 2, axis=0)
            evidence.extend((float(np.median(position)), float(np.median(slope))))
    return _evidence(names, np.asarray(evidence), "supported", time, counts)


def prior_rt_history(rt_s, observed_at_s, deadline_s, block, *, valid=None):
    """Use only earlier trials whose movement-onset result was already observable."""
    rt, release, deadline, blocks = map(np.asarray, (rt_s, observed_at_s, deadline_s, block))
    if rt.ndim != 1 or any(x.shape != rt.shape for x in (release, deadline, blocks)) or not np.isfinite(deadline).all():
        raise ValueError("Behavioral history requires one ordered deadline and response availability time per trial")
    result = np.full((len(rt), len(HISTORY_NAMES)), np.nan)
    result[:, -1] = 0
    eligible = np.isfinite(rt) & (rt > 0) & (rt <= RT_UPPER_BOUND_S) & np.isfinite(release)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != rt.shape:
            raise ValueError("The native response-valid mask must match the behavioral ledger")
        eligible &= valid
    past_by_block = {}
    for i, segment in enumerate(blocks):
        earlier = past_by_block.setdefault(segment, [])
        last = []
        for j in reversed(earlier):
            if eligible[j] and release[j] < deadline[i]:
                last.append(rt[j])
                if len(last) == 3:
                    break
        if last:
            result[i] = (last[0], np.median(last), len(last))
        earlier.append(i)
    return result


@dataclass(frozen=True)
class FoldScale:
    fill: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values):
        x = np.asarray(values, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.mean) or np.isinf(x).any():
            raise ValueError("The input feature width differs from its frozen training transform")
        filled = np.where(np.isnan(x), self.fill, x)
        return (filled - self.mean) / self.scale


def _fit_scale(values, weights):
    medians = np.array([np.median(observed[~np.isnan(observed)]) if not np.isnan(observed).all() else 0.
                        for observed in values.T])
    x = np.where(np.isnan(values), medians, values)
    center = np.average(x, weights=weights, axis=0)
    scale = np.sqrt(np.average((x - center) ** 2, weights=weights, axis=0))
    return FoldScale(medians, center, np.where(scale > 1.e-10, scale, 1.))


def _requires(arm):
    if arm not in MODELS:
        raise ValueError("Unknown visuomotor latency model")
    return arm not in ("task_history", "optical"), arm not in ("task_history", "eeg")


def _principal_axes(values, weights):
    covariance = values.T @ (values * weights[:, None])
    _, axes = np.linalg.eigh(covariance)
    top = axes[:, -2:][:, ::-1]
    return np.pad(top, ((0, 0), (0, 2 - top.shape[1])))


def _extra(arm, eeg, optical):
    if arm == "interaction":
        return (eeg[:, :, None] * optical[:, None, :]).reshape(len(eeg), 4)
    points = eeg if arm == "within_eeg" else optical
    # Four one-sided quadratic terms, matched to the four cross-port terms.
    return np.concatenate((np.maximum(points, 0) ** 2, np.minimum(points, 0) ** 2), axis=1)


@dataclass(frozen=True)
class LatencyReadout:
    arm: str
    task_scale: FoldScale
    eeg_scale: FoldScale | None
    optical_scale: FoldScale | None
    eeg_axes: np.ndarray | None
    optical_axes: np.ndarray | None
    extra_scale: FoldScale | None
    intercept_log_s: float
    coefficients: np.ndarray

    def design(self, baseline, eeg=None, optical=None):
        base = self.task_scale.transform(baseline)
        columns = [base]
        e = self.eeg_scale.transform(eeg) if self.eeg_scale is not None else None
        o = self.optical_scale.transform(optical) if self.optical_scale is not None else None
        for features in (e, o):
            if features is not None:
                if len(features) != len(base):
                    raise ValueError("All ports must have the same ordered trials")
                columns.append(features)
        if self.extra_scale is not None:
            pe = e @ self.eeg_axes if self.eeg_axes is not None else None
            po = o @ self.optical_axes if self.optical_axes is not None else None
            columns.append(self.extra_scale.transform(_extra(self.arm, pe, po)))
        return np.concatenate(columns, axis=1)

    def predict(self, baseline, eeg=None, optical=None):
        """Return movement-to-threshold latency estimates in seconds."""
        return np.exp(self.design(baseline, eeg, optical) @ self.coefficients + self.intercept_log_s)


@dataclass(frozen=True)
class LatencyFit:
    readout: LatencyReadout
    ridge: float
    cv_mae_s: dict
    fitting_folds: tuple[tuple[str, ...], ...]


def _fit_readout(baseline, eeg, optical, log_target, weights, arm, ridge):
    task_scale = _fit_scale(baseline, weights)
    e_scale = _fit_scale(eeg, weights) if eeg is not None else None
    o_scale = _fit_scale(optical, weights) if optical is not None else None
    e = e_scale.transform(eeg) if e_scale is not None else None
    o = o_scale.transform(optical) if o_scale is not None else None
    e_axes = _principal_axes(e, weights) if arm in ("within_eeg", "interaction") else None
    o_axes = _principal_axes(o, weights) if arm in ("within_optical", "interaction") else None
    interaction_scale = None
    if e_axes is not None or o_axes is not None:
        raw = _extra(arm, e @ e_axes if e_axes is not None else None, o @ o_axes if o_axes is not None else None)
        interaction_scale = _fit_scale(raw, weights)
    center = float(np.average(log_target, weights=weights))
    interim = LatencyReadout(arm, task_scale, e_scale, o_scale, e_axes, o_axes, interaction_scale, center, np.empty(0))
    z = interim.design(baseline, eeg, optical)
    n = z.shape[1]
    coefficient = np.linalg.solve(z.T @ (z * weights[:, None]) + ridge * np.eye(n),
                                  z.T @ ((log_target - center) * weights))
    return LatencyReadout(arm, task_scale, e_scale, o_scale, e_axes, o_axes, interaction_scale, center, coefficient)


def _person_weights(people, blocks):
    _, person, counts = np.unique(people, return_inverse=True, return_counts=True)
    if blocks is None:
        return 1. / (counts[person] * len(counts))
    person_blocks, cell, trials = np.unique(np.column_stack((people, blocks)), axis=0, return_inverse=True, return_counts=True)
    _, number_of_blocks = np.unique(person_blocks[:, 0], return_counts=True)
    return 1. / (len(counts) * number_of_blocks[person] * trials[cell])


def _matrix(values, n, *, complete):
    x = np.asarray(values, dtype=float)
    if (x.ndim != 2 or x.shape[0] != n or x.shape[1] == 0
            or (not np.isfinite(x).all() if complete else np.isinf(x).any())):
        raise ValueError("A shared trial matrix with declared usable features is required")
    return x


def fit_latency_readout(baseline, eeg, optical, rt_s, people, *, arm, blocks=None, ridges=RIDGES, seed=2602):
    """Select ridge by fitting-person folds, then refit on the declared source people."""
    target = np.asarray(rt_s, dtype=float)
    if (target.ndim != 1 or not np.isfinite(target).all() or np.any(target <= 0)
            or np.any(target > RT_UPPER_BOUND_S)):
        raise ValueError("Use only positive finite response latencies admitted by the native response code within 2.2 seconds")
    subjects = np.asarray(people, dtype=str)
    if subjects.shape != target.shape or len(np.unique(subjects)) < 3 or np.any(subjects == ""):
        raise ValueError("Source regularization requires at least three known fitting people")
    segments = None if blocks is None else np.asarray(blocks, dtype=str)
    if segments is not None and segments.shape != subjects.shape:
        raise ValueError("Block weighting requires the trial's source block coordinate")
    penalty = tuple(float(value) for value in ridges)
    if not penalty or len(set(penalty)) != len(penalty) or not np.isfinite(penalty).all() or min(penalty) <= 0:
        raise ValueError("Source CV requires distinct positive ridges")
    require_eeg, require_optical = _requires(arm)
    x = _matrix(baseline, len(target), complete=False)
    e = _matrix(eeg, len(target), complete=True) if require_eeg else None
    o = _matrix(optical, len(target), complete=True) if require_optical else None
    log_target = np.log(target)
    distinct = np.unique(subjects)
    np.random.default_rng(seed).shuffle(distinct)
    folds = tuple(tuple(group.tolist()) for group in np.array_split(distinct, 3))
    weights = _person_weights(subjects, segments)
    risks = {}
    for ridge in penalty:
        residual = np.empty(len(target))
        for fold in folds:
            hold = np.isin(subjects, fold)
            train = ~hold
            readout = _fit_readout(x[train], e[train] if e is not None else None, o[train] if o is not None else None,
                                   log_target[train], _person_weights(subjects[train], segments[train] if segments is not None else None),
                                   arm, ridge)
            estimate = readout.predict(x[hold], e[hold] if e is not None else None, o[hold] if o is not None else None)
            residual[hold] = np.abs(estimate - target[hold])
        risks[ridge] = float(np.average(residual, weights=weights))
    best = min(penalty, key=lambda value: (risks[value], -value))
    return LatencyFit(_fit_readout(x, e, o, log_target, weights, arm, best), best, risks, folds)
