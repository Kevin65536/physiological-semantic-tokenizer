"""Fit an early-EEG correction to cross-fitted residuals of the strong MIND optical history ridge."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import train_open_mind_direction as parent
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic

CONFIG = parent.VENDOR_CONFIG.with_name("open_mind_history_residual_v1.yaml")
BASE = parent.ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind"
OUT = BASE / "history_residual_v1"


def groups(meta, rows):
    return [(rows[a], rows[b]) for a,b in GroupKFold(3).split(rows, groups=meta.subject.iloc[rows])]


def person_nmse(prediction, actual, sd, meta, rows):
    return parent.by_person(((prediction - actual[rows]) / sd)**2, meta, rows)


def crossfit(history, values, meta, tr, val, subsets, penalty):
    internal = np.empty((len(tr), *values.shape[1:]), dtype=np.float64)
    for fit, hold in subsets:
        internal[np.searchsorted(tr, hold)] = parent.ridge_regression(history, values, meta, fit, hold, penalty)[0]
    external, state = parent.ridge_regression(history, values, meta, tr, val, penalty)
    return internal, external, state


def history_fold(history, target, meta, tr, val, penalties):
    subsets = groups(meta, tr)
    risks = {}
    for penalty in penalties:
        scores = []
        for fit, hold in subsets:
            pred, _ = parent.ridge_regression(history, target, meta, fit, hold, penalty)
            sd = target[fit].std((0, 1), dtype=np.float64)
            scores.extend(person_nmse(pred, target, sd, meta, hold))
        risks[penalty] = np.mean(scores)
    penalty = min(penalties, key=lambda a:(risks[a], a))
    inner, baseline, state = crossfit(history, target, meta, tr, val, subsets, penalty)
    return dict(train=tr, held=val, subsets=subsets, penalty=penalty, history=state, baseline=baseline,
                residual=target[tr]-inner, sd=target[tr].std((0, 1), dtype=np.float64))


def fit_correction(x, y, weights, penalty):
    scale = np.sqrt(np.average(x**2, weights=weights, axis=0))
    scale = np.where(scale > 1e-8, scale, 1.)
    learner = Ridge(alpha=penalty*len(y), fit_intercept=False)
    learner.fit(x/scale, y.reshape(len(y), -1), sample_weight=weights)
    return scale, learner.coef_


def apply_correction(x, scale, coefficients, shape):
    return ((x/scale) @ coefficients.T).reshape(len(x), *shape)


def residual_fold(history, feature, meta, base):
    tr, val = base["train"], base["held"]
    pred_train, pred_held, state = crossfit(history, feature, meta, tr, val, base["subsets"], base["penalty"])
    weights = parent.participant_weights(meta, tr) * len(tr)
    return feature[tr]-pred_train, feature[val]-pred_held, pred_held, weights, state


def features(data, channels, bands):
    def power(key):
        x = data[key][:, :, channels]
        return parent.spectral(x, bands).reshape(x.shape[0], x.shape[1], -1)
    return power("eeg") - power("pre").mean(1, keepdims=True)


def fit_side(side, meta, data, cfg, scope):
    tr, held = (np.flatnonzero(meta.split.eq(split)) for split in ("train", "validation"))
    donor = meta.donor.to_numpy()
    _, history, target = parent.paired_inputs(data, meta, side, "paired", donor)
    base_folds = [history_fold(history, target, meta, f, h, scope["history_penalties"]) for f,h in groups(meta, tr)]
    final = history_fold(history, target, meta, tr, held, scope["history_penalties"])
    channels = np.arange(0 if side=="C3" else 1, 8, 2)
    bands = cfg["support"]["eeg_spectral_hz"]
    source = features(data, channels, bands)
    opposite = features(data, channels ^ 1, bands)
    inputs = dict(true=source, same_direction_donor=source[donor], opposite_side=opposite,
                  temporal_mean=source.mean(axis=1, keepdims=True))
    grid = list(product(scope["residual_penalties"], scope["mixing"]))
    models = {"base_"+k: v for k,v in final["history"].items()}
    predictions = dict(history_ridge=final["baseline"])
    trace, selected = [], []
    for arm in scope["arms"]:
        x = inputs[arm].reshape(len(meta), -1)
        risk = {key:[] for key in grid}
        for base in base_folds:
            train_x, held_x, _, w, _ = residual_fold(history, x, meta, base)
            for reg in scope["residual_penalties"]:
                scale, coef = fit_correction(train_x, base["residual"], w, reg)
                delta = apply_correction(held_x, scale, coef, target.shape[1:])
                for strength in scope["mixing"]:
                    pred = base["baseline"] + strength*delta
                    risk[reg, strength].extend(person_nmse(pred, target, base["sd"], meta, base["held"]))
        risks = {k:float(np.mean(v)) for k,v in risk.items()}
        reg, strength = min(grid, key=lambda k:(risks[k], k[1], k[0]))
        trace.extend(dict(side=side, arm=arm, penalty=a, mixing=m, inner_person_nmse=v)
                     for (a,m),v in risks.items())
        selected.append(dict(side=side, arm=arm, penalty=reg, mixing=strength,
                             history_penalty=final["penalty"], inner_person_nmse=risks[reg, strength]))
        train_x, held_x, expect, w, source_state = residual_fold(history, x, meta, final)
        scale, coef = fit_correction(train_x, final["residual"], w, reg)
        models.update({arm+"_source_"+k: v for k,v in source_state.items()})
        models.update({arm+"_residual_scale":scale, arm+"_residual_coef":coef, arm+"_mixing":strength})
        predictions[arm] = final["baseline"] + strength*apply_correction(held_x, scale, coef, target.shape[1:])
        if arm=="true":
            replaced = x[donor[held]] - expect
            predictions["true_donor_replay"] = final["baseline"] + strength*apply_correction(replaced, scale, coef, target.shape[1:])
    rows = []
    for method, pred in predictions.items():
        score = person_nmse(pred, target, final["sd"], meta, held)
        rows.extend(dict(side=side, subject=p, method=method, nmse=v) for p,v in score.items())
    save_npz_atomic(OUT / f"{side}_fits_local.npz", **models)
    save_npz_atomic(OUT / f"{side}_predictions_local.npz", **predictions, truth=target[held], sd=final["sd"], held=held)
    return rows, selected, trace


def run():
    scope = yaml.safe_load(CONFIG.read_text())
    cfg = parent.read_config(parent.VENDOR_CONFIG)
    p = BASE / scope["parent"]
    if file_sha256(p / "summary.json") != scope["input_summary_sha256"]:
        raise ValueError("the completed MIND parent differs from the exploratory scope")
    with owner_lock(OUT):
        if (OUT / "summary.json").exists():
            raise FileExistsError("completed MIND history residual analysis already exists")
        meta = pd.read_csv(p / "mechanism_events_local.csv")
        inputs = p / "prepared_inputs_local.npz"
        receipt = json.loads((p / "prepared_receipt.json").read_text())
        if receipt["files"][inputs.name] != file_sha256(inputs):
            raise ValueError("prepared data differs from source receipt")
        with np.load(inputs, allow_pickle=False) as pack:
            data = {key:pack[key][meta.source_trial_row.to_numpy()] for key in ("history","eeg","pre","target")}
        rows, selections, learning = [], [], []
        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(fit_side, side, meta, data, cfg, scope) for side in parent.SIDES]
            for task in tasks:
                scores, selected, curve = task.result()
                rows.extend(scores)
                selections.extend(selected)
                learning.extend(curve)
        people = pd.DataFrame(rows)
        people.to_csv(OUT / "people_local.csv", index=False)
        pd.DataFrame(learning).to_csv(OUT / "selection_risks.csv", index=False)
        prior = pd.read_csv(p / "mechanism_people.csv").query("method=='history_ridge' and color=='both'")
        keep = ["side", "subject"]
        old = prior.set_index(keep).nmse.sort_index()
        new = people.query("method=='history_ridge'").set_index(keep).nmse.sort_index()
        pd.testing.assert_index_equal(old.index, new.index)
        np.testing.assert_allclose(old, new, atol=1e-10, rtol=1e-9)
        rng = np.random.default_rng(cfg["scoring"]["seed"])
        contrasts = []
        for side in parent.SIDES:
            wide = people[people.side.eq(side)].pivot(index="subject",columns="method",values="nmse")
            for ref in wide.columns.difference(["true"]):
                contrasts.append(dict(side=side, reference=ref, **parent.paired_interval(
                    wide[ref] - wide["true"], cfg["scoring"]["bootstrap_people"], rng)))
        result = dict(status="completed", experiment_id=scope["experiment_id"], contract_sha256=file_sha256(CONFIG),
                      parent_summary_sha256=scope["input_summary_sha256"], selection=selections,
                      events=meta.groupby("split").size().to_dict(), people=meta.groupby("split").subject.nunique().to_dict(),
                      means=people.groupby(["side","method"]).nmse.mean().unstack().to_dict(orient="index"),
                      paired=contrasts, frozen_history_person_scores_checked=len(old))
        parent.atomic(OUT / "summary.json", result)


if __name__ == "__main__":
    run()
