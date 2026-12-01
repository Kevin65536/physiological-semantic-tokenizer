"""Audit the capped MA learning curve without opening validation measurements."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from multiprocessing import get_context
import os
import time

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import train_open_lag_contrast as lag
from run_dual_component_tokenizer import owner_lock


def extend(fold, seed, arm):
    cfg = lag.FIT["cfg"]
    meta, data, folds = lag.FIT["extension"]
    fit, held = folds[fold]
    torch.manual_seed(seed)
    start = time.monotonic()
    model = lag.model_for(data, cfg)
    _, _, curve = lag.train(model, data, meta, cfg["training"], seed, arm, fit, held, [5, 10, 20, 40, 80, 160])
    return dict(arm=arm, fold=fold, seed=seed, curves=curve, fit_people=sorted(set(meta.subject.iloc[fit])),
                held_people=sorted(set(meta.subject.iloc[held])), seconds=time.monotonic() - start)


def main():
    cfg = lag.read_config()
    source = lag.OUTPUT / "summary.json"
    summary = json.loads(source.read_text())
    task = "mental_arithmetic"
    if (not summary["tasks"][task]["budget"]["still_improving_at_cap"] or not os.environ.get("INVOCATION_ID")
            or not summary["identity"] == lag.evidence_identity(lag.CONFIG)):
        raise ValueError("extension requires the original capped training-only curve and durable supervisor")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with owner_lock(lag.OUTPUT, "training_extension"):
        panel = lag.load_training_measurements()
        fixed = lag.preceding.fixed
        with np.load(fixed.PANEL_DIR / "train.npz", allow_pickle=False) as training:
            np.testing.assert_array_equal(training["events"], panel["m"].id.to_numpy())
            panel["raw"] = (torch.from_numpy(training["eeg"]), panel["raw"][1])
        meta, _, data = lag.materialize(panel, task, cfg, with_eeg=True)
        del panel
        folds = list(GroupKFold(cfg["training"]["person_folds"]).split(meta, groups=meta.subject))
        lag.FIT["cfg"] = cfg
        lag.FIT["extension"] = meta, data, folds
        with ProcessPoolExecutor(max_workers=3, mp_context=get_context("fork")) as executor:
            futures = [executor.submit(extend, *args) for args in product(range(len(folds)), cfg["training"]["seeds"], lag.ARMS)]
            details = [r.result() for r in futures]
        groups = {}
        for arm in lag.ARMS:
            selected = [r for r in details if r["arm"] == arm]
            weights = [len(r["held_people"]) for r in selected]
            values = [[r["curves"][i]["held"] for r in selected] for i in range(len(selected[0]["curves"]))]
            groups[arm] = {row["epoch"]: float(np.average(v, weights=weights)) for row, v in zip(selected[0]["curves"], values, strict=True)}
        lag.preceding.write_atomic(lag.OUTPUT / "train_only_extension.json", dict(
            status="completed", training_pairs=len(meta), task=task, source_sha256=lag.file_sha256(source),
            workers=3, held_training_person_nmse=groups, jobs=details,
            ridge_held_training_person_nmse=summary["tasks"][task]["ridge"]["held_training_person_nmse"]))
        print(json.dumps(groups), flush=True)


if __name__ == "__main__":
    main()
