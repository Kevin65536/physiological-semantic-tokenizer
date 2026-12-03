"""Test whether correctly paired hard EEG carries incremental measured Hb dynamics."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

import score_four_stream_dynamics_targets as targets
from run_dual_component_tokenizer import owner_lock
from src.data.four_stream_units import hb_native_scale
from src.utils.io import file_sha256


decision = targets.decision
ROOT = decision.ROOT
CONFIG = targets.CONFIG.with_name("four_stream_conditional_dynamics_v1.yaml")
OUT = targets.RUN / "conditional_hb_dynamics"
COLORS = ("hbo_slope", "hbr_slope")
CONTRASTS = {
    "over_hb_only": "hb_only",
    "over_wrong_training_and_replay": "wrong_fit_wrong",
    "over_wrong_replay": "matched_fit_wrong",
    "over_wrong_training": "wrong_fit_matched",
    "over_time_sham_training_and_replay": "time_sham_fit_time_sham",
    "over_time_sham_replay": "matched_fit_time_sham",
}


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    bounds = cfg["slots"]
    slots = np.arange(bounds["score_start"], bounds["score_stop"])
    if (ROOT / cfg["output"] != OUT or cfg["tasks"] != list(targets.TASKS)
            or cfg["parent"] != "original" or cfg["role"] != "candidate"
            or cfg["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden",
                                    protected="forbidden")
            or cfg["folds"] != [0, 1, 2]
            or cfg["shape"] != dict(sites=4, slots=15, seconds_per_slot=2, first_edge_seconds=-5)
            or bounds["hb_offsets"] != [-2, -1, 0, 1, 2] or bounds["eeg_offsets"] != [-3, -2, -1]
            or slots.tolist() != list(range(3, 13))
            or not 0 < cfg["ridge_penalty"] < 1
            or cfg["bootstrap"]["replicates"] < 1000):
        raise ValueError("conditional Hb diagnostic requires the frozen training-only protocol")
    return cfg, slots


def features(code, slots, spec):
    if code.ndim != 4 or code.shape[1:] != (4, 15, 3) or not np.isfinite(code).all():
        raise ValueError("expected complete four-site, fifteen-slot hard-code dynamics")
    hb_index = slots[:, None] + np.asarray(spec["hb_offsets"])
    eeg_index = slots[:, None] + np.asarray(spec["eeg_offsets"])
    if min(hb_index.min(), eeg_index.min()) < 0 or max(hb_index.max(), eeg_index.max()) >= code.shape[2]:
        raise ValueError("context extends beyond its recorded window")
    own = np.take(code[..., 1:], hb_index, axis=2).reshape(len(code), 4, len(slots), -1)
    others = (own.sum(axis=1, keepdims=True) - own) / 3.
    relative_time = (slots - slots.mean()) / np.ptp(slots)
    phase = np.broadcast_to(np.stack([relative_time, relative_time**2], axis=-1), (*own.shape[:3], 2))
    code_baseline = np.concatenate([own, others, phase], axis=-1)
    global_eeg = code[..., 0].mean(1)
    chronological = np.take(global_eeg, eeg_index, axis=1)
    reverse = np.take(global_eeg[:, ::-1], eeg_index, axis=1)
    shape = (*own.shape[:3], len(spec["eeg_offsets"]))
    matched, sham = (np.broadcast_to(series[:, None], shape) for series in (chronological, reverse))
    return code_baseline, matched, sham


def restricted_donors(ledger, events):
    rows = events.index.to_numpy()
    donor, _ = decision.relations.donor_indices(ledger, rows)
    keep = donor >= 0
    supported = events.loc[keep]
    group = decision.full.PERSON + ["condition"]
    planned_keys = events.groupby(group).size().index
    actual_keys = supported.groupby(group).size().index
    if not planned_keys.equals(actual_keys) or set(donor[keep]) != set(rows[keep]):
        raise ValueError("donor restriction changed person/class support or source exposure")
    return supported, donor[keep]


def weighted_ridge(x, y, event_weights, penalty):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = event_weights / x.shape[2]
    x_mean = np.einsum("n,nstf->sf", weights, x)
    y_mean = np.einsum("n,nstc->sc", weights, y)
    xc = x - x_mean[None, :, None]
    yc = y - y_mean[None, :, None]
    x_scale = np.einsum("n,nstf->sf", weights, xc**2).clip(min=1e-12)**0.5
    standardized = xc / x_scale[None, :, None]
    covariance = np.einsum("n,nstf,nstg->sfg", weights, standardized, standardized, optimize=True)
    cross = np.einsum("n,nstf,nstc->sfc", weights, standardized, yc, optimize=True)
    coefficient = np.linalg.solve(covariance + penalty * np.eye(x.shape[-1]), cross) / x_scale[..., None]
    return coefficient, y_mean - np.einsum("sf,sfc->sc", x_mean, coefficient)


def predict(x, model):
    coefficient, intercept = model
    return np.einsum("nstf,sfc->nstc", x, coefficient) + intercept[None, :, None]


def fold_predictions(code_baseline, eeg, sham, train, held, train_donor, held_donor, measured, penalty):
    train_weights = decision.ordered.event_probabilities(train)
    train_index, held_index = train.index.to_numpy(), held.index.to_numpy()
    y_train = measured[train_index]
    train_variance = np.einsum("n,nstc->sc", train_weights, y_train**2) / y_train.shape[2]
    if not np.isfinite(train_variance).all() or (train_variance <= 1e-12).any():
        raise ValueError("measured fit people have invalid per-site/color variance")

    def sources(index, donor):
        own = code_baseline[index]
        return {
            "hb_only": own,
            "matched": np.concatenate([own, eeg[index]], axis=-1),
            "wrong": np.concatenate([own, eeg[donor]], axis=-1),
            "time_sham": np.concatenate([own, sham[index]], axis=-1),
        }

    fit, query = sources(train_index, train_donor), sources(held_index, held_donor)
    models = {name: weighted_ridge(x, y_train, train_weights, penalty) for name, x in fit.items()}
    matched = predict(query["matched"], models["matched"])
    np.testing.assert_array_equal(matched, predict(query["matched"].copy(), models["matched"]))
    scores = {
        "hb_only": predict(query["hb_only"], models["hb_only"]),
        "matched_fit_matched": matched,
        "matched_fit_wrong": predict(query["wrong"], models["matched"]),
        "wrong_fit_wrong": predict(query["wrong"], models["wrong"]),
        "wrong_fit_matched": predict(query["matched"], models["wrong"]),
        "time_sham_fit_time_sham": predict(query["time_sham"], models["time_sham"]),
        "matched_fit_time_sham": predict(query["time_sham"], models["matched"]),
    }
    return scores, train_variance


def person_scores(y, predictions, variance, people, fold, task):
    rows = []
    for method, predicted in predictions.items():
        error = predicted - y
        valid = np.isfinite(error).all((1, 2, 3))
        if not valid.all():
            raise ValueError(f"{method} produced {(~valid).sum()} invalid held predictions")
        nmse = np.mean(error**2 / variance[None, :, None], axis=(1, 2))
        mae = np.mean(np.abs(error), axis=(1, 2))
        for color_index, color in enumerate(COLORS):
            frame = people[decision.full.PERSON + ["condition"]].copy()
            frame["nmse"], frame["mae"] = nmse[:, color_index], mae[:, color_index]
            grouped = frame.groupby(decision.full.PERSON + ["condition"])
            metrics = grouped[["nmse", "mae"]].mean().groupby(level=[0, 1]).mean()
            metrics["events"] = frame.groupby(decision.full.PERSON).size()
            metrics = metrics.reset_index().assign(method=method, fold=fold, task=task, color=color)
            rows.append(metrics)
    return pd.concat(rows, ignore_index=True)


def paired_summary(people, replicates, seed):
    index = ["task", "color", "fold", *decision.full.PERSON]
    table = people.pivot(index=index, columns="method", values="nmse")
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("held-person NMSE contrasts have incomplete paired scores")
    changes = pd.DataFrame({name: table[other] - table["matched_fit_matched"]
                            for name, other in CONTRASTS.items()}).reset_index()
    rng = np.random.default_rng(seed)
    summary = []
    for (task, color), group in changes.groupby(["task", "color"]):
        draws = rng.integers(len(group), size=(replicates, len(group)))
        for name in CONTRASTS:
            delta = group[name].to_numpy()
            low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            summary.append(dict(task=task, color=color, contrast=name,
                                delta_nmse=delta.mean(), people=len(delta), people_improved=int((delta > 0).sum()),
                                bootstrap_low=low, bootstrap_high=high))
    return changes, pd.DataFrame(summary)


def read_descriptors(folder, events, tokenizer):
    """Verify the exact training export without materializing any development values."""
    receipt = decision.a5.read(folder / "summary.json")
    archive = folder / "targets.npz"
    identity = receipt["identity"]
    if (receipt["status"] != "completed" or receipt["complete_support"] is not True
            or identity["schema"] != "four_stream_dynamics_targets_v1"
            or identity["split"] != "train" or identity["pilot"]
            or identity["tasks"] != list(targets.TASKS) or identity["tokenizer"] != tokenizer
            or identity["events_sha256"] != decision.a5.digest(events)
            or receipt["targets_sha256"] != file_sha256(archive)):
        raise ValueError("conditional Hb analysis requires the verified training target export")
    with np.load(archive, allow_pickle=False) as payload:
        np.testing.assert_array_equal(payload["events"], events)
        measured, hard = payload["measured"], payload["decoded_code"]
    if any(a.shape != (len(events), *targets.SHAPE) or a.dtype != np.float32 or not np.isfinite(a).all()
           for a in (measured, hard)):
        raise ValueError("conditional Hb analysis requires finite measured and hard-code dynamics")
    return measured, hard


def run():
    started = time.monotonic()
    cfg, slots = contract()
    with owner_lock(OUT):
        if (OUT / "summary.json").exists():
            raise FileExistsError("completed confirmation diagnostic is retained")
        ledger = decision.ordered.fixed.ledger()
        train_rows = np.flatnonzero(ledger.split.eq("train") & ledger.task.isin(cfg["tasks"]))
        tokenizer = decision.a5.read(decision.shared.OUT / cfg["parent"] / "tokenizer_inputs.json")[cfg["role"]]
        archive = targets.TARGETS / cfg["parent"] / "train"
        measured, hard = read_descriptors(archive, ledger.id.iloc[train_rows].to_numpy(dtype=str), tokenizer)
        native_base = np.full((len(ledger), 4, len(slots), 2), np.nan)
        native_base[train_rows] = measured[:, :, slots, 1:]
        compact = features(hard, slots, cfg["slots"])
        expanded = []
        for tensor in compact:
            pooled = np.full((len(ledger), *tensor.shape[1:]), np.nan)
            pooled[train_rows] = tensor
            expanded.append(pooled)

        people, assets = [], []
        for task in cfg["tasks"]:
            all_people = ledger.loc[ledger.split.eq("train") & ledger.task.eq(task)]
            for fold, (fit, held) in zip(cfg["folds"], decision.full.person_folds(all_people, 3), strict=True):
                train_kept, train_donor = restricted_donors(ledger, fit)
                held_kept, held_donor = restricted_donors(ledger, held)
                predictions, variance = fold_predictions(*expanded, train_kept, held_kept, train_donor,
                                                         held_donor, native_base, cfg["ridge_penalty"])
                people.append(person_scores(native_base[held_kept.index], predictions, variance,
                                           held_kept, fold, task))
                for side, planned, given, donor in (("fit", fit, train_kept, train_donor),
                                                     ("held", held, held_kept, held_donor)):
                    people_count = planned[decision.full.PERSON].drop_duplicates().shape[0]
                    assets.append(dict(task=task, fold=fold, side=side, people=people_count,
                                       planned_events=len(planned), scored_events=len(given),
                                       events_sha256=decision.a5.digest(given.id.to_numpy(dtype=str)),
                                       donor_sha256=decision.a5.digest(ledger.id.iloc[donor].to_numpy(dtype=str))))
        individual = pd.concat(people, ignore_index=True)
        gains = decision.a5.read(decision.ordered.fixed.PANEL_DIR / "panel.json")["gains"]
        for task in cfg["tasks"]:
            rows = individual.task.eq(task)
            individual.loc[rows, "mae"] = hb_native_scale(individual.loc[rows, "mae"], gains[task])
        changes, comparisons = paired_summary(individual, **cfg["bootstrap"])
        scores = (individual.groupby(["task", "color", "method"])[["nmse", "mae"]]
                  .mean().reset_index())
        tables = {"scores.csv": scores, "people.csv": individual, "paired_people.csv": changes,
                  "contrasts.csv": comparisons, "support.csv": pd.DataFrame(assets)}
        for name, frame in tables.items():
            decision.full.csv_atomic(frame, OUT / name)
        decision.full.json_atomic(OUT / "summary.json", dict(
            status="completed", experiment_id=cfg["experiment_id"],
            config=str(CONFIG.relative_to(ROOT)), config_sha256=file_sha256(CONFIG),
            script_sha256=file_sha256(Path(__file__)), target_sha256=file_sha256(archive / "targets.npz"),
            target_receipt_sha256=file_sha256(archive / "summary.json"),
            tokenizer=tokenizer, scope=cfg["scope"], slots=slots.tolist(),
            positive_contrast="Comparator NMSE minus correctly paired NMSE, equal person/class weights.",
            normalizer="Mean squared measured fit slopes at each native optical site/color, equal fit person/class weight.",
            units={"mental_arithmetic": "relative Hb/s", "wg": "µM/s"},
            native_hb_mae=True,
            fit_covariates=dict(Hb_only=22, EEG_plus_Hb=25),
            invocation=os.environ.get("INVOCATION_ID"), cpu_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
            elapsed_seconds=time.monotonic() - started,
            outputs={name: file_sha256(OUT / name) for name in tables},
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
