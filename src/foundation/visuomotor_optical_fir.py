"""Native optical observations and source-grouped overlapping event models."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve


MIRRORED_PATHS = ((36, 40), (37, 39), (41, 44))
FIR_EDGES_S = np.arange(0., 18., 2.)
BASELINE_S = (-8., -1.)
RIDGES = (.001, .01, .1, 1.)
SEED = 2603


@dataclass(frozen=True)
class OpticalViews:
    difference: np.ndarray
    posterior_common: np.ndarray
    anterior_common: np.ndarray
    pair_difference: np.ndarray
    baseline_admitted: np.ndarray
    pair_support: np.ndarray


def optical_density_views(intensity, baseline):
    """Use the true paired wavelengths, with positive OD denoting weaker received light."""
    observed = np.asarray(intensity, dtype=float)
    baseline = np.asarray(baseline, dtype=bool)
    if observed.ndim != 3 or observed.shape[1:] != (44, 2) or baseline.shape != (len(observed),):
        raise ValueError("Retain the two native 22-path optical arrays and two measured wavelengths")
    if np.count_nonzero(baseline) < 60:
        raise ValueError("The registered seven-second baseline lacks native support")
    valid = np.isfinite(observed) & (observed > 0)
    supported = valid[baseline].mean(axis=0) >= .90
    reference = np.full((44, 2), np.nan)
    baseline_values = observed[baseline][:, supported]
    reference[supported] = np.nanmedian(np.where(valid[baseline][:, supported], baseline_values, np.nan), axis=0)
    safe = np.where(valid & supported, observed, np.nan)
    density = np.log(reference) - np.log(safe)
    paths = np.asarray(MIRRORED_PATHS) - 1
    left, right = density[:, paths[:, 0]], density[:, paths[:, 1]]
    difference = left - right
    common = (left + right) / 2.
    finite_pairs = np.isfinite(difference).sum(axis=1)
    front = density[:, :22]
    finite_front = np.isfinite(front).sum(axis=1)
    return OpticalViews(
        np.nansum(difference, axis=1) / np.where(finite_pairs >= 2, finite_pairs, np.nan),
        np.nansum(common, axis=1) / np.where(finite_pairs >= 2, finite_pairs, np.nan),
        np.nansum(front, axis=1) / np.where(finite_front >= 11, finite_front, np.nan),
        difference, supported, finite_pairs,
    )


def event_fir(times, events, amplitudes):
    """Sum causal half-open box responses to finite, possibly off-grid event times."""
    native = np.asarray(times, dtype=float)
    event = np.asarray(events, dtype=float)
    amp = np.asarray(amplitudes, dtype=float)
    if (native.ndim != 1 or not len(native) or not np.isfinite(native).all() or np.any(np.diff(native) <= 0)
            or event.ndim != 1 or amp.ndim != 2 or amp.shape[0] != len(event) or not np.isfinite(amp).all()):
        raise ValueError("FIR requires strictly ordered native samples and a finite amplitude column per event")
    admitted = np.isfinite(event)
    sides = np.searchsorted(native, event[admitted, None] + FIR_EDGES_S)
    changes = np.zeros((len(native) + 1, amp.shape[1], len(FIR_EDGES_S) - 1), dtype=float)
    for bin_index in range(len(FIR_EDGES_S) - 1):
        np.add.at(changes[:, :, bin_index], sides[:, bin_index], amp[admitted])
        np.add.at(changes[:, :, bin_index], sides[:, bin_index + 1], -amp[admitted])
    return np.cumsum(changes[:-1], axis=0).reshape(len(native), -1)


def residualized_rank(base, signed):
    """Inspect location-event columns after removing the shared nuisance design."""
    nuisance = np.asarray(base, dtype=float)
    known = np.asarray(signed, dtype=float)
    if nuisance.ndim != 2 or known.ndim != 2 or len(known) != len(nuisance) or not len(known):
        raise ValueError("Collinearity needs a common-time base and signed design")
    reference = np.column_stack((np.ones(len(nuisance)), nuisance))
    residual = known - reference @ np.linalg.lstsq(reference, known, rcond=1e-8)[0]
    centered = known - known.mean(axis=0)
    before = np.linalg.norm(centered, axis=0)
    after = np.linalg.norm(residual, axis=0)
    fraction = np.divide(after, before, out=np.zeros_like(after), where=before > 1e-12)
    normalized = residual / np.where(after > 1e-8, after, np.inf)
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.count_nonzero(singular > singular[0] * 1e-8)) if singular.size else 0
    correlation = np.abs(normalized.T @ normalized)
    np.fill_diagonal(correlation, 0.)
    return dict(columns=known.shape[1], numerical_rank=rank, singular_values=singular.tolist(),
                condition_number=float(singular[0] / singular[-1]) if rank == known.shape[1] else None,
                residual_norm_fraction=fraction.tolist(), max_abs_partial_correlation=float(correlation.max()))


def _group_weights(people, blocks):
    _, person, block_count_people = np.unique(people, return_inverse=True, return_counts=True)
    panel = np.column_stack((people, blocks))
    cells, cell, samples_per_cell = np.unique(panel, axis=0, return_inverse=True, return_counts=True)
    _, blocks_per_person = np.unique(cells[:, 0], return_counts=True)
    return 1. / (len(block_count_people) * blocks_per_person[person] * samples_per_cell[cell])


@dataclass(frozen=True)
class OpticalRidge:
    coefficients: np.ndarray
    intercept: float
    source_od_sd: float
    ridge: float
    cv_mae_od: dict

    def predict(self, design):
        return self.intercept + np.asarray(design) @ self.coefficients


def _ridge_candidates(x, target, weight, strengths):
    center = np.average(x, weights=weight, axis=0)
    y_center = float(weight @ target)
    d = x - center
    scaled = np.sqrt(weight)
    std = np.sqrt(weight @ (d * d))
    width = np.where(std > 1e-10, std, 1.)
    z = d * (scaled[:, None] / width)
    moment = z.T @ z
    cross = z.T @ ((target - y_center) * scaled)
    identity = np.eye(z.shape[1])
    result = {}
    for strength in strengths:
        coefficients = solve(moment + strength * identity, cross, assume_a="pos") / width
        result[strength] = (coefficients, y_center - center @ coefficients)
    return result


def fit_optical_ridge(design, target, people, blocks, *, strengths=RIDGES):
    """Train and select on people only, using equal person and equal available block mass."""
    x = np.asarray(design, dtype=float)
    y = np.asarray(target, dtype=float)
    people, blocks = np.asarray(people, dtype=str), np.asarray(blocks, dtype=str)
    if (x.ndim != 2 or y.shape != (len(x),) or people.shape != y.shape or blocks.shape != y.shape
            or not np.isfinite(x).all() or not np.isfinite(y).all() or len(np.unique(people)) < 3):
        raise ValueError("Optical ridge needs finite common-time rows from at least three source people")
    strengths = tuple(strengths)
    if not strengths or min(strengths) <= 0 or not np.isfinite(strengths).all():
        raise ValueError("Ridge strengths must be finite and positive")
    roster = np.unique(people)
    np.random.default_rng(SEED).shuffle(roster)
    errors = {strength: np.empty(len(x)) for strength in strengths}
    for fold in np.array_split(roster, 3):
        hold = np.isin(people, fold)
        train = ~hold
        if len(strengths) == 1:
            break
        candidates = _ridge_candidates(x[train], y[train], _group_weights(people[train], blocks[train]), strengths)
        for strength, (coefficient, bias) in candidates.items():
            errors[strength][hold] = np.abs(y[hold] - (x[hold] @ coefficient + bias))
    weight = _group_weights(people, blocks)
    cv = {strength: float(weight @ error) for strength, error in errors.items()} if len(strengths) > 1 else {}
    best = min(strengths, key=lambda strength: (cv.get(strength, 0.), -strength))
    coef, intercept = _ridge_candidates(x, y, weight, (best,))[best]
    deviation = float(np.sqrt(weight @ (y - weight @ y) ** 2))
    if not deviation > 1e-10:
        raise ValueError("The source optical coordinate lacks measurable variation")
    return OpticalRidge(coef, float(intercept), deviation, best, cv)


def same_target_donor(times, target, phase, soa, qualified):
    """Replay a same-person, same-block target without sharing any 16-second response support."""
    times, phase, soa = (np.asarray(values, dtype=float) for values in (times, phase, soa))
    target = np.asarray(target)
    yes = np.asarray(qualified, dtype=bool) & np.isfinite(times) & np.isfinite(phase) & np.isfinite(soa)
    result = np.full(len(times), -1, dtype=int)
    for i in np.flatnonzero(yes):
        gap = np.abs(phase - phase[i])
        eligible = yes & (target == target[i]) & (gap <= .15) & (np.abs(times - times[i]) >= FIR_EDGES_S[-1])
        options = np.flatnonzero(eligible)
        if len(options):
            rank = np.lexsort((options, abs(soa[options] - soa[i]), gap[options]))
            result[i] = options[rank[0]]
    return result
