"""Affine regression replay for smooth synthetic optical pulses on real time support."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.stats import norm

from .visuomotor_optical_fir import FIR_EDGES_S, RIDGES, SEED, _group_weights


UNIT_LEVEL_4_TO_8 = .5 + 1. / np.pi


def smooth_pulse(time, event_times, directions):
    """Sum continuous isolated unit-peak pulses before sampling on the admitted native grid."""
    time, events, signs = map(np.asarray, (time, event_times, directions))
    active = np.isfinite(events)
    result = np.zeros(len(time))
    period = FIR_EDGES_S[-1]
    boundaries = np.searchsorted(time, events[active, None] + [0., period])
    for start_end, onset, direction in zip(boundaries, events[active], signs[active], strict=True):
        start, stop = start_end
        lag = time[start:stop] - onset
        result[start:stop] += direction * np.sin(np.pi * lag / period) ** 2
    return result


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    validation: np.ndarray
    train_weight: np.ndarray
    validation_weight: np.ndarray


def source_folds(people, blocks):
    """Retain the parent seed and the original equal-person, equal-block weighting rule."""
    people = np.asarray(people, dtype=str)
    blocks = np.asarray(blocks, dtype=str)
    roster = np.unique(people)
    if len(roster) < 3:
        raise ValueError("the original source person folds require at least three people")
    np.random.default_rng(SEED).shuffle(roster)
    weight = _group_weights(people, blocks)
    result = []
    for group in np.array_split(roster, 3):
        inside = np.isin(people, group)
        a, b = np.flatnonzero(~inside), np.flatnonzero(inside)
        result.append(Fold(a, b, _group_weights(people[a], blocks[a]), weight[b]))
    result.append(Fold(np.arange(len(people)), np.empty(0, dtype=int), weight, np.empty(0)))
    return tuple(result)


def pulse_moments(design, target_basis, weight):
    """Cache weighted standardized Gram and two target moments per fixed training fold."""
    center = weight @ design
    level = weight @ target_basis
    delta = design - center
    scale = np.sqrt(weight @ (delta * delta))
    width = np.where(scale > 1e-10, scale, 1.)
    sqrt_weight = np.sqrt(weight)
    z = delta * (sqrt_weight[:, None] / width)
    cross = z.T @ ((target_basis - level) * sqrt_weight[:, None])
    return z.T @ z, cross, center, width, level


def solve_moments(moment, strengths):
    covariance, cross, center, width, level = moment
    identity = np.eye(len(center))
    coefs = np.stack([solve(covariance + alpha * identity, cross, assume_a="pos") / width[:, None]
                      for alpha in strengths], axis=-1)
    bias = level[:, None] - np.einsum("p,pbl->bl", center, coefs)
    return coefs, bias


@dataclass(frozen=True)
class AffineOpticalFit:
    coefficients: np.ndarray
    intercepts: np.ndarray
    penalties: np.ndarray
    validation_mae: np.ndarray

    def predict(self, held_design):
        return held_design @ self.coefficients + self.intercepts


def fit_affine_targets(design, observed, unit_pulse, amplitudes, folds):
    """Match one complete parent ridge selection per amplitude using two basis targets."""
    x = np.asarray(design, dtype=float)
    basis = np.column_stack((observed, unit_pulse))
    a = np.asarray(amplitudes, dtype=float)
    strengths = np.asarray(RIDGES)
    risk = np.zeros((len(strengths), len(a)))
    for fold in folds[:-1]:
        moments = pulse_moments(x[fold.train], basis[fold.train], fold.train_weight)
        coefs, bias = solve_moments(moments, strengths)
        validation = x[fold.validation]
        hypothesis = (validation @ coefs.reshape(len(coefs), -1)).reshape(len(validation), 2, len(strengths))
        error = hypothesis + bias - basis[fold.validation, :, None]
        discrepancy = np.abs(error[:, 0, :, None] + error[:, 1, :, None] * a)
        risk += np.einsum("t,tla->la", fold.validation_weight, discrepancy)
    # The parent chooses the larger lambda on an exact risk tie.
    best = len(strengths) - 1 - np.argmin(risk[::-1], axis=0)
    full = folds[-1]
    coef, intercept = solve_moments(pulse_moments(x, basis, full.train_weight), strengths)
    return AffineOpticalFit(coef[:, 0, best] + coef[:, 1, best] * a,
                            intercept[0, best] + intercept[1, best] * a,
                            strengths[best], risk)


def group_average(per_time, group_indices):
    """Average each person's admitted time rows within block, then across blocks."""
    values = np.asarray(per_time)
    return np.stack([np.mean([values[block].mean(axis=0) for block in blocks], axis=0) for blocks in group_indices])


def hold_projection(target_minus_unsigned, pulse, group_indices):
    """Project held residuals onto the fixed injected template without fitting a reader."""
    results = []
    for blocks in group_indices:
        estimates = []
        for block in blocks:
            x = pulse[block]
            norm_sq = x @ x
            if norm_sq > 1e-12:
                estimates.append((x @ target_minus_unsigned[block]) * (UNIT_LEVEL_4_TO_8 / norm_sq))
        if not estimates:
            raise ValueError("each named held participant needs actual directional template support")
        results.append(np.mean(estimates, axis=0))
    return np.stack(results)


def wilson(successes, trials):
    """Monte Carlo binomial interval for independent pseudo-schedule draws."""
    rate = successes / trials
    square = float(norm.ppf(.975) ** 2)
    ratio = 1. + square / trials
    center = (rate + square / (2. * trials)) / ratio
    half = np.sqrt((rate * (1. - rate) + square / (4. * trials)) / trials) * np.sqrt(square) / ratio
    return [max(0., center - half), min(1., center + half)]
