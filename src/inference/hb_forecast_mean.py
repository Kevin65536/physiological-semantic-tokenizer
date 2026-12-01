"""Person-nested Hb and condition mean forecasts for dispersion model fitting."""

import numpy as np

from src.analysis.four_stream_block_ridge import block_predictions, select_blocks
from src.analysis.four_stream_bridge import grouped_folds


def _indices(values, size, name):
    indices = np.asarray(values)
    if (
        indices.ndim != 1
        or not indices.size
        or indices.dtype.kind not in "iu"
        or indices.min() < 0
        or indices.max() >= size
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError(f"{name} must contain unique in-range row indices")
    return indices.astype(np.intp, copy=False)


def mean_predictions(hb, conditions, y, people, fit_idx, eval_idx, ridges, folds=3):
    """Return ordered fit-OOF means, evaluation means, and their fitting audit.

    Each OOF fold selects its own ridge using only people available to that
    fold's mean fit. Evaluation means use a ridge selected on the full fit
    partition. The response array may omit evaluation outcomes by storing NaNs.
    """
    hb, conditions, y, people = map(np.asarray, (hb, conditions, y, people))
    if (
        people.ndim != 1
        or hb.ndim < 2
        or conditions.ndim != 2
        or y.ndim < 1
        or any(len(value) != len(people) for value in (hb, conditions, y))
    ):
        raise ValueError("Hb, condition indicators, outcomes and people must align by row")
    fit_idx = _indices(fit_idx, len(people), "fit_idx")
    eval_idx = _indices(eval_idx, len(people), "eval_idx")
    support = np.concatenate((fit_idx, eval_idx))
    if not all(isinstance(person, (str, int)) and person != "" for person in people[support].tolist()):
        raise ValueError("each fitted or evaluated row requires a person identity")
    if set(people[fit_idx]) & set(people[eval_idx]):
        raise ValueError("mean fit and evaluation people must be disjoint")
    if not (
        np.isfinite(hb[support]).all()
        and np.isfinite(conditions[support]).all()
        and np.isfinite(y[fit_idx]).all()
    ):
        raise ValueError("mean prediction needs finite input features and fit outcomes")
    ridges = np.asarray(ridges, dtype=float)
    if ridges.ndim != 1 or not ridges.size or not np.isfinite(ridges).all() or (ridges <= 0).any():
        raise ValueError("ridge grid must contain finite positive values")
    if not isinstance(folds, (int, np.integer)) or folds < 2:
        raise ValueError("nested ridge selection requires at least two folds")
    people_count = len(np.unique(people[fit_idx]))
    if people_count < 3:
        raise ValueError("at least three fitting people are needed for nested mean predictions")

    output_shape = y.shape[1:]
    fit_y = np.full(y.shape, np.nan)
    fit_y[fit_idx] = y[fit_idx]
    fit_y = fit_y.reshape(len(y), -1)
    hb = hb.reshape(len(hb), -1).astype(float, copy=False)
    conditions = conditions.astype(float, copy=False)
    disabled_eeg = np.empty((len(y), 0))
    ridge_grid = ridges.tolist()

    def assignment(fit, held):
        return {
            "fit_rows": fit.tolist(),
            "predict_rows": held.tolist(),
            "fit_people": np.unique(people[fit]).tolist(),
            "predict_people": np.unique(people[held]).tolist(),
        }

    def predict(fit, held):
        split_count = min(folds, len(np.unique(people[fit])))
        (_, ridge), risk = select_blocks(
            hb, disabled_eeg, conditions, fit_y, people, fit, held, [0.0], ridge_grid, split_count
        )
        _, prediction = next(
            block_predictions(hb, disabled_eeg, conditions, fit_y, fit, held, [0.0], [ridge])
        )
        audit = assignment(fit, held)
        audit.update(
            ridge=ridge,
            cv_person_nmse=[risk[(0.0, value)] for value in ridge_grid],
            tuning=[assignment(a, b) for a, b in grouped_folds(people, fit, split_count)],
        )
        return prediction, audit

    # Three OOF folds when only three people fit leave two people to tune in each fold.
    oof_folds = 3 if people_count == 3 else min(folds, people_count)
    oof = np.empty((len(fit_idx), fit_y.shape[1]))
    fold_audits = []
    positions = np.empty(len(y), dtype=np.intp)
    positions[fit_idx] = np.arange(len(fit_idx))
    for fit, held in grouped_folds(people, fit_idx, oof_folds):
        oof[positions[held]], audit = predict(fit, held)
        fold_audits.append(audit)
    eval_prediction, final_audit = predict(fit_idx, eval_idx)
    audit = {
        "kernel": {
            "blocks": ["hb", "condition"],
            "weights": [1.0, 1.0],
            "normalization": "fit-column z-scores and mean fit kernel diagonal",
            "intercept": "fit outcome mean",
        },
        "ridge_grid": ridge_grid,
        "oof": fold_audits,
        "final": final_audit,
    }
    return (
        oof.reshape((len(fit_idx), *output_shape)),
        eval_prediction.reshape((len(eval_idx), *output_shape)),
        audit,
    )
