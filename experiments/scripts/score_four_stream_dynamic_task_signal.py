"""Training-person task information in measured or hard-decoded short trajectories."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

import train_four_stream_decision as decision
from src.utils.io import file_sha256, write_json


RUN = decision.RUN.with_name("20261202_v5")
ATTRIBUTES = {"EEG": [0], "Hb": [1, 2], "joint": [0, 1, 2]}
PENALTY = 0.10


def phase_means(values, events, shuffle=False):
    """Average common 2-second slots into three consecutive 10-second periods."""
    if (values.shape[1:] != (4, 15, 3) or len(events) != len(values)
            or len(set(events)) != len(events) or not np.isfinite(values).all()):
        raise ValueError("expected complete aligned four-site dynamics")
    if shuffle:
        # Independent event permutations preserve all synchronous site/attribute vectors.
        orders = np.stack([
            np.random.default_rng(int.from_bytes(sha256(str(event).encode()).digest()[:8], "little")).permutation(15)
            for event in events
        ])
        values = np.take_along_axis(values, orders[:, None, :, None], axis=2)
    return values.astype(np.float64).reshape(-1, 4, 3, 5, 3).mean(axis=3)


def linear_task_signal(features, train, test, labels):
    """Fit scaling and binary logistic coefficients using equal subject and class mass."""
    weights = decision.ordered.event_probabilities(train)
    x = features[train.index]
    center = weights @ x
    scale = np.sqrt(weights @ np.square(x - center))
    scale = np.where(scale > 1e-12, scale, 1.)
    model = LogisticRegression(C=1 / PENALTY, solver="lbfgs", max_iter=1000, tol=1e-8)
    y = train.condition.eq(labels[1]).astype(int)
    model.fit((x - center) / scale, y, sample_weight=weights)
    if np.any(model.n_iter_ >= model.max_iter):
        raise RuntimeError("descriptor classifier failed to converge")
    return model.decision_function((test - center) / scale)


def run():
    source = RUN / "dynamics_targets/ma_wg/original/train"
    dest = RUN / "dynamic_task_signal"
    if (dest / "summary.json").exists():
        raise FileExistsError("the completed diagnostic is retained")
    receipt = json.loads((source / "summary.json").read_text())
    target_path = source / "targets.npz"
    digest = file_sha256(target_path)
    if digest != receipt.get("targets_sha256") or receipt.get("status") != "completed":
        raise ValueError("train target archive lacks a matching completed receipt")
    ledger = decision.ordered.fixed.ledger()
    points = ledger.loc[ledger.split.eq("train") & ledger.task.isin(decision.shared.TASKS)].copy()
    all_rows = []
    with np.load(target_path, allow_pickle=False) as data:
        events = data["events"].astype(str)
        if len(events) != len(points) or set(events) != set(points.id) or points.id.duplicated().any():
            raise ValueError("descriptor panel differs from planned training people")
        points = points.set_index("id", drop=False).loc[events].reset_index(drop=True)
        for source_name in ("measured", "decoded_code"):
            phases = [phase_means(data[source_name], events, shuffle) for shuffle in (False, True)]
            for modality, attributes in ATTRIBUTES.items():
                ordered, shuffled = [p[..., attributes].reshape(len(p), -1) for p in phases]
                for task in decision.shared.TASKS:
                    labels = decision.ordered.TASKS[task]
                    supported = points.loc[points.task.eq(task)]
                    for fold, (fit, held) in enumerate(decision.full.person_folds(supported, 3)):
                        for name, fit_x, held_x in (
                            ("ordered", ordered, ordered),
                            ("ordered_replayed_shuffled", ordered, shuffled),
                            ("shuffled_training_and_replay", shuffled, shuffled),
                        ):
                            margin = linear_task_signal(fit_x, fit, held_x[held.index], labels)
                            logits = torch.from_numpy(np.stack([np.zeros_like(margin), margin], -1))
                            for row in decision.full.curve_person_rows(logits, held, labels):
                                all_rows.append(dict(source=source_name, modality=modality, task=task,
                                                     fold=fold, method=name, **row))
    people = pd.DataFrame(all_rows)
    keys = ["source", "task", "modality", "method"]
    if people.duplicated(keys + decision.full.PERSON).any():
        raise ValueError("expected one out-of-fold prediction set per person")
    dest.mkdir(parents=True, exist_ok=True)
    people.to_csv(dest / "people.csv", index=False)
    means = people.groupby(keys)[["ba", "macro_f1", "nll"]].mean().reset_index()
    means.to_csv(dest / "scores.csv", index=False)
    write_json(dest / "summary.json", dict(
        status="completed", scope="original D1, MA and WG training people only",
        targets_sha256=digest, target_receipt_sha256=file_sha256(source / "summary.json"),
        script_sha256=file_sha256(Path(__file__)), folds=3, mean_loss_l2_penalty=PENALTY,
        units="EEG centered dB; measured Hb in the retained gained coordinate per second, or decoded Hb in tokenizer units per second. Fit normalization precedes task scoring.",
        events=points.groupby("task").size().to_dict(),
        phase_support_seconds=[[-5, 5], [5, 15], [15, 25]],
        inference="Diagnostic descriptor-only logistic. Measured description only estimates accessible signal.",
        files={name: file_sha256(dest / name) for name in ("people.csv", "scores.csv")},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    if parser.parse_args().synthetic:
        rng = np.random.default_rng(2)
        waves = rng.normal(size=(60, 4, 15, 3))
        ids = np.arange(len(waves))
        chronological = phase_means(waves, ids)
        shuffled = phase_means(waves, ids, True)
        np.testing.assert_allclose(shuffled.mean(2), chronological.mean(2), atol=1e-12)
        np.testing.assert_allclose(shuffled[::-1], phase_means(waves[::-1], ids[::-1], True))
        rows = pd.DataFrame(dict(subject=np.repeat(np.arange(6), 10), condition=np.tile(["BL", "MA"], 30)))
        x = chronological.reshape(60, -1)[:, :2].copy()
        x[:, 0] = rows.condition.eq("MA") * 3.
        margin = linear_task_signal(x, rows.loc[:39], x[40:], ["BL", "MA"])
        np.testing.assert_array_equal(margin > 0., rows.loc[40:, "condition"].eq("MA"))
        print("Synthetic native-slot, permutation, scaling and held-person scoring passed.")
    else:
        run()
