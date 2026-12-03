"""Fit the frozen MA score temperature using the exact signed outer-person reader margins."""

import argparse

import numpy as np
import pandas as pd
import yaml

import fit_four_stream_shared_theta_deployment as deploy
import score_four_stream_theta_shared_teacher_repeat as repeat
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256

ROOT, shared, r10 = deploy.ROOT, deploy.shared, deploy.r10
rank, trainer, digest = shared.rank, shared.trainer, shared.r8.DIGEST
OUT = deploy.OUT / "ma_calibration"
CONFIG = deploy.CONFIG.with_name("four_stream_shared_theta_ma_calibration_v1.yaml")
TASK = "mental_arithmetic"


def contract():
    plan = yaml.safe_load(CONFIG.read_text())
    prior = shared.contract()
    if (plan["scope"] != prior["scope"] or plan["folds"] != prior["outer_folds"]
            or plan["task"] != TASK or plan["epoch"] != prior["reader_epoch"]
            or plan["parents"] != {parent: [1201, 1217] for parent in prior["parents"]}):
        raise ValueError("MA temperature must preserve the same reader exposure and train cohort")
    return plan


def calibration_path(parent, seed):
    return OUT / f"{parent}_{seed}.json"


def calibrate(parent, seed):
    plan = contract()
    if parent not in plan["parents"] or seed not in plan["parents"][parent]:
        raise ValueError("unregistered MA calibration scope")
    result = calibration_path(parent, seed)
    with owner_lock(OUT, f"{parent}_{seed}"):
        if result.exists():
            raise FileExistsError("retain the already fitted MA temperature values")
        panel = r10.assignment.training_panel(parent)
        ledger = panel[0]
        all_people = ledger.loc[ledger.task.eq(TASK)]
        support = rank.each_fold(ledger, len(plan["folds"]))[TASK]
        is_repeat = parent == "independent" and seed == 1217
        roots = repeat.OUT if is_repeat else shared.OUT / parent
        prior = repeat.CONFIG if is_repeat else shared.CONFIG
        pieces, lineage = [], {}
        for fold in plan["folds"]:
            folder = roots / "fit" / f"fold_{fold}"
            source = folder / "summary.json"
            proof = trainer.decision.a5.read(source)
            cells = [proof["seed"]] if is_repeat else proof["seeds"]
            scores = folder / "predictions.csv.gz"
            if (proof["status"] != "completed" or proof["parent"] != parent or proof["scope"] != plan["scope"]
                    or proof["fold"] != fold or seed not in cells or proof["config_sha256"] != file_sha256(prior)
                    or file_sha256(scores) != proof["files"][scores.name]):
                raise ValueError("MA calibration only accepts the exact signed held scores")
            frame = pd.read_csv(scores, dtype={"subject": str, "id": str}).query("task == @TASK")
            if not is_repeat:
                frame = frame.loc[frame.seed.eq(seed)]
            held = support[fold][1]
            for arm in shared.GRIDS:
                base = frame.loc[frame.method.eq(f"{arm}_zero")].set_index("id", verify_integrity=True).loc[held.id]
                active = frame.loc[frame.method.eq(f"{arm}_learned")].set_index("id", verify_integrity=True).loc[held.id]
                pd.testing.assert_frame_equal(base.reset_index()[rank.EVENT], held[rank.EVENT].reset_index(drop=True))
                np.testing.assert_array_equal(base[["logit_0", "logit_1"]], active[["logit_0", "logit_1"]])
                pieces.append(base.assign(grid=arm))
            lineage[fold] = dict(receipt_sha256=file_sha256(source), held_event_sha256=digest(held.id.to_numpy(dtype=str)))
        events = pd.concat(pieces)
        fitted = {}
        for name in shared.GRIDS:
            values = events.loc[events.grid.eq(name)].loc[all_people.id]
            margin = np.diff(
                values[["logit_0", "logit_1"]].to_numpy(), axis=1,
            ).flatten()
            temperature, _ = rank.fit_temperature(all_people, margin, TASK)
            fitted[name] = dict(temperature=temperature["temperature"], objective=temperature,
                                raw_margin_sha256=digest(margin))
        trainer.full.json_atomic(result, dict(
            status="prepared_train_only", task=TASK, parent=parent, seed=seed, epoch=plan["epoch"], scope=plan["scope"],
            config_sha256=file_sha256(CONFIG), source_sha256=file_sha256(__file__), roster_sha256=digest(all_people.id.to_numpy(dtype=str)),
            support_people=all_people.subject.nunique(), support_events=len(all_people), signed_folds=lineage, calibrations=fitted,
        ))
    return result


def resolve(parent, seed, grid):
    plan = contract()
    path = calibration_path(parent, seed)
    proof = trainer.decision.a5.read(path)
    if (proof["status"] != "prepared_train_only" or proof["task"] != TASK or proof["scope"] != plan["scope"]
            or proof["parent"] != parent or proof["seed"] != seed or proof["epoch"] != plan["epoch"]
            or proof["config_sha256"] != file_sha256(CONFIG) or proof["source_sha256"] != file_sha256(__file__)):
        raise ValueError("the candidate MA temperature differs from the fitted train-only scope")
    return dict(receipt_sha256=file_sha256(path), temperature=proof["calibrations"][grid]["temperature"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=("original", "independent"), required=True)
    parser.add_argument("--seed", type=int, choices=(1201, 1217), required=True)
    a = parser.parse_args()
    print(calibrate(a.parent, a.seed))
