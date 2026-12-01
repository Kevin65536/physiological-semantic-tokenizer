"""Read physical attributes from expanded typed-span words at each real site and slot."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import yaml

import evaluate_four_stream_tasks as tasks
import train_fixed_span_reader as training
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json

CONFIG = tasks.CONFIG.with_name("four_stream_attribute_readout_v1.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = tasks.ROOT / CFG["output"]
NAMES = [
    ["delta_dB", "theta_dB", "alpha_dB", "beta_dB", "gamma_dB", "log_power",
     "log_difference_power", "log_mean_absolute_difference"],
    ["HbO_mean", "HbR_mean", "HbO_end_minus_start", "HbR_end_minus_start",
     "HbO_slope", "HbR_slope", "HbO_detrended_SD", "HbR_detrended_SD"],
]


def calibrate(ids, books, target, fit):
    """Return two S/O lookup tables plus an intercept per linear model."""
    pair = [book[ids[fit, b]].reshape(-1, book.shape[1]) for b, book in enumerate(books)]
    x = np.column_stack(pair)
    y = target[fit].reshape(-1, target.shape[-1])
    scale = StandardScaler().fit(x)
    x = scale.transform(x).astype(np.float64)
    # Reuse exactly the same observations, target and per-coordinate penalty in all fits.
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += CFG["attribute_ridge"] * len(x)
    mean = y.mean(axis=0, dtype=np.float64)
    cov = x.T @ (y - mean)
    dim = pair[0].shape[-1]
    result = {}
    for branch, columns in (("S", slice(0, dim)), ("O", slice(dim, None)), ("SO", slice(None))):
        weights = np.zeros((len(gram), target.shape[-1]))
        weights[columns] = solve(gram[columns, columns], cov[columns], assume_a="pos")
        weights /= scale.scale_[:, None]
        bias = mean - scale.mean_ @ weights
        tables = [books[0] @ weights[:dim], books[1] @ weights[dim:]]
        result[branch] = [a.astype(np.float32) for a in [bias, *tables]]
    return result


def lookup(tables, ids):
    bias, s, o = tables
    return bias + s[ids[:, 0]] + o[ids[:, 1]]


def fit_scores(x, y, a, b):
    scale = StandardScaler().fit(x[a])
    z = scale.transform(x[a]).astype(np.float64)
    cross = scale.transform(x[b]).astype(np.float64) @ z.T
    gram = z @ z.T
    den = max(gram.diagonal().mean(), 1e-12)
    mu = y[a].mean(0)
    return np.array([cross @ solve(gram + reg * den * np.eye(len(a)), y[a] - mu,
                                   assume_a="pos") + mu for reg in CFG["readout"]["ridge"]])


def score_task(seed, task, meta, ids, books, raw, random_id, folder, pilot):
    tr = np.flatnonzero(meta.split == "train")
    ev = np.flatnonzero(meta.split == "validation")
    labels = tasks.TASKS[task]
    y = np.eye(len(labels))[meta.condition.map(labels.index)]
    groups = meta.subject.to_numpy()
    cv = GroupKFold(CFG["readout"]["person_folds"])
    folds = [(tr[a], tr[b]) for a, b in cv.split(tr, groups=groups[tr])]
    methods = ("attribute_id", "attribute_eeg", "attribute_hb", "id_ordered")
    errors = {name: np.zeros(len(CFG["readout"]["ridge"])) for name in methods}
    moments, predrows, states, class_states = [], [], {}, {}
    for fold, (a, b) in enumerate(folds + [(tr, ev)]):
        last = fold == len(folds)
        if set(groups[a]) & set(groups[b]):
            raise ValueError("calibration participants overlap")
        part = []
        for mod in range(2):
            mid = ids[:, 2 * mod:2 * mod + 2]
            measured = raw[:, mod]
            models = calibrate(mid, books[mod], measured, a)
            part.append(lookup(models["SO"], mid))
            if last:
                sd = measured[a].astype(float).std(axis=(0, 1, 2))
                if (sd <= 0).any():
                    raise ValueError("constant physical endpoint")
                for branch, tables in models.items():
                    for k, arr in zip(["bias", "S", "O"], tables):
                        states[f"{mod}_{branch}_{k}"] = arr
                    err = ((lookup(tables, mid[b]) - measured[b]) / sd) ** 2
                    for person in np.unique(groups[b]):
                        mask = groups[b] == person
                        by_attr = err[mask].mean(axis=(0, 1, 2))
                        moments.extend([task, seed, person, mod, branch, name, value]
                                       for name, value in zip(NAMES[mod], by_attr))
        values = (np.concatenate(part, -1), part[0], part[1], random_id)
        preds = {}
        for name, val in zip(methods, values):
            x = val.reshape(len(val), -1)
            pr = fit_scores(x, y, a, b)
            if last:
                index = np.argmin(errors[name])
                preds[name] = pr[index]
                # Retain a directly reusable final classifier in physical or code coordinates.
                scale = StandardScaler().fit(x[a])
                z = scale.transform(x[a]).astype(float)
                gram = z @ z.T
                alpha = CFG["readout"]["ridge"][index] * max(gram.diagonal().mean(), 1e-12)
                mu = y[a].mean(0)
                coef = (z.T @ solve(gram + alpha*np.eye(len(a)), y[a] - mu,
                                    assume_a="pos")) / scale.scale_[:, None]
                bias = mu - scale.mean_ @ coef
                np.testing.assert_allclose(x[b] @ coef + bias, pr[index], atol=2e-5)
                class_states[name + "_coef"] = coef
                class_states[name + "_bias"] = bias
            else:
                for j, scores in enumerate(pr):
                    for person in np.unique(groups[b]):
                        loc = groups[b] == person
                        errors[name][j] += 1 - balanced_accuracy_score(y[b][loc].argmax(1), scores[loc].argmax(1))
        if pilot:
            return
        if last:
            preds["attribute_late_fusion"] = (preds["attribute_eeg"] + preds["attribute_hb"]) / 2
            for name, score in preds.items():
                frame = meta.iloc[b][["id", "dataset", "task", "subject", "event", "record", "condition"]].copy()
                frame["seed"], frame["method"], frame["scope"] = seed, name, "people"
                frame["prediction"] = np.array(labels)[score.argmax(1)]
                for j, label in enumerate(labels):
                    frame["score_" + label] = score[:, j]
                predrows.append(frame)
    save_npz_atomic(folder / (task + "_calibration.npz"), **states, **class_states)
    return pd.concat(predrows), moments, {key: value.tolist() for key, value in errors.items()}


def run(seed, pilot):
    start = time.monotonic()
    if CFG["scope"] != tasks.CFG["scope"] or CFG["readout"] != {
        k: tasks.READOUT[k] for k in ("person_folds", "ridge")
    } or seed not in CFG["seeds"]:
        raise ValueError("unregistered probe scope")
    directory = OUT / ("pilot" if pilot else f"seed_{seed}")
    with owner_lock(directory):
        done = directory / "summary.json"
        source = tasks.OUT / "historical"
        historical = json.loads((source / "summary.json").read_text())
        identity = training.panel_identity()
        base = training.parent_dir(seed)
        identity = dict(panel=identity, seed=seed, checkpoint=file_sha256(base / "weights.pt"),
                        ledger=file_sha256(base / "tokens.npz"), config=file_sha256(CONFIG),
                        implementation=file_sha256(Path(__file__)), features=historical["identity"])
        if historical["status"] != "completed" or historical["identity"]["data"] != identity["panel"]:
            raise ValueError("input readout panel identity")
        if done.exists():
            if json.loads(done.read_text())["identity"] != identity:
                raise ValueError("saved result uses a different model or implementation")
            return
        meta = training.ledger()
        tasks.check_ledger(meta)
        model = training.load_parent(seed)
        books = training.load_books(model.nets)
        with np.load(base / "tokens.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["events"], meta.id)
            ids = z["ids"]
        predictions, moments, losses = [], [], {}
        (directory / "resolved.yaml").write_text(CONFIG.read_text())
        for task, indices in meta.groupby("task").indices.items():
            m = meta.iloc[indices].reset_index(drop=True)
            with np.load(source / (task + "_features.npz"), allow_pickle=False) as f:
                np.testing.assert_array_equal(m.id, f["id"])
                raw = f["full__raw"]
                # f["ids"] records the CPU re-encoding audit. Use the retained GPU
                # assignments in this vocabulary for both the calibration and its control.
                compact = []
                for stream, book in enumerate([*books[0], *books[1]]):
                    rng = np.random.default_rng(tasks.CFG["projection_seed"] + stream)
                    q, _ = np.linalg.qr(rng.standard_normal((book.shape[1], 4)))
                    compact.append((book.numpy() @ q.astype(np.float32))[ids[indices, stream]])
                projected = np.stack([np.concatenate(compact[i:i+2], -1) for i in [0, 2]], 1)
                if seed == 17:
                    np.testing.assert_allclose(projected, f["full__id"], atol=5e-5)
            result = score_task(seed, task, m, ids[indices], [[b.numpy() for b in bs] for bs in books],
                                raw, projected, directory, pilot)
            print(task, "elapsed_s", round(time.monotonic() - start, 2), flush=True)
            if pilot:
                write_json(done, dict(status="pilot_completed", elapsed_s=time.monotonic()-start, identity=identity))
                return
            prediction, attrs, losses[task] = result
            predictions.append(prediction)
            moments.extend(attrs)
        predictions = pd.concat(predictions)
        pp = tasks.metrics(predictions)
        if seed == 17:
            historical_people = pd.read_csv(source / "people.csv")
            keep = historical_people[(historical_people.scope == "people") & (historical_people.method == "id_ordered")]
            actual = pp[pp.method == "id_ordered"].merge(keep, on=["task", "subject"], validate="1:1")
            np.testing.assert_allclose(actual.ba_x, actual.ba_y, atol=1e-10)
        predictions.to_csv(directory / "predictions.csv.gz", index=False)
        pp.to_csv(directory / "people.csv", index=False)
        pd.DataFrame(moments, columns=["task","seed","subject","modality","branches","attribute","nmse"]
                     ).to_csv(directory / "physical_people.csv", index=False)
        write_json(done, dict(status="completed", seed=seed, identity=identity, elapsed_s=time.monotonic()-start,
                              cv_person_error_sum=losses, events=len(meta), development=len(meta[meta.split=="validation"]),
                              scores=pp.groupby(["task","method"])[["ba","macro_f1"]].mean().reset_index().to_dict("records")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True, choices=CFG["seeds"])
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    run(args.seed, args.pilot)
