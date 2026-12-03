"""Emit exact four-stream R10 assignments for fitting on the complete train roster."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

import score_four_stream_theta_assignment as assignment
from run_dual_component_tokenizer import owner_lock
from score_four_stream_hb_feasibility import c5_identity
from src.utils.io import file_sha256, save_npz_atomic


def full_folder(parent):
    cfg = assignment.contract(parent)
    return assignment.ROOT / cfg["output"] / "complete_train"


def fit_source(panel, parent):
    folder = full_folder(parent)
    scope = assignment.contract(parent)["scope"]
    fitted, weights = folder / "summary.json", folder / "encoder.pt"
    proof = assignment.local.read(fitted)
    people = {task: sorted(panel[0].loc[panel[0].task.eq(task), "subject"].unique().tolist()) for task in assignment.TASKS}
    if (proof["status"] != "completed" or proof["scope"] != scope or proof["parent"] != parent
            or proof["ancestor"] != panel[-1] or not panel[0].split.eq("train").all() or proof["subjects"] != people
            or proof["config_sha256"] != assignment.config_hash(parent) or proof["encoder_sha256"] != file_sha256(weights)
            or proof["operator_sha256"] != file_sha256(assignment.assign.__code__.co_filename)):
        raise ValueError("train-only encoder calibration has a different producer, roster, or hard dictionary")
    return folder, scope, dict(fit_receipt_sha256=file_sha256(fitted), encoder_sha256=proof["encoder_sha256"],
                               operator_sha256=proof["operator_sha256"])


def task_digests(grid, ledger):
    return {task: dict(events=int(mask.sum()), sha256=assignment.decision.a5.digest(grid[mask]), Hb_lookup_mismatches=0,
                       streams={key: assignment.decision.a5.digest(grid[mask, i]) for i, key in enumerate(assignment.decision.a5.STREAMS)})
            for task in assignment.TASKS if (mask := ledger.task.eq(task).to_numpy()).any()}


def load_full_assignment_panel(panel, parent, arm, path=None):
    folder, scope, fit = fit_source(panel, parent)
    if arm not in assignment.ARMS or (path is not None and Path(path).resolve() != folder.resolve()):
        raise ValueError("unknown all-train grid or path")
    ledger, raw, xy, books, origin = panel
    release, archive = folder / "release.json", folder / "assignments.npz"
    proof = assignment.local.read(release)
    if (proof["status"] != "completed" or proof["scope"] != scope or proof["parent"] != parent
            or proof["tokenizer"] != origin or proof["fit"] != fit or proof["file_sha256"] != file_sha256(archive)):
        raise ValueError("all-train grid does not match its fit-only encoder")
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["events"], ledger.id.to_numpy(dtype=str))
        grid = data[arm]
    if (grid.shape != raw.shape or grid.dtype != np.uint16 or assignment.decision.a5.digest(grid) != proof["hard_id_sha256"][arm]
            or any(grid[:, i].max() >= len(book) for i, book in enumerate(sum(books, [])))):
        raise ValueError("the released all-train grid contains invalid hard IDs")
    matched = task_digests(grid, ledger)
    if matched != proof["task_hard_ids"][arm]:
        raise ValueError("all-train active task or stream digest changed")
    np.testing.assert_array_equal(grid[:, 2:], raw[:, 2:])
    stamp = dict(frozen_tokenizer=origin["tokenizer_sha256"], physical_encoder=fit["encoder_sha256"],
                 hard_ids=proof["hard_id_sha256"][arm], arm=arm, operator_sha256=fit["operator_sha256"])
    identity = dict(origin, source=origin, tokenizer_sha256=sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest(),
                    intervention=arm, exact_assignment_grid=stamp, fold="all", task_hard_ids=matched,
                    assigned_splits=["train"], assignment_receipt_sha256=file_sha256(release), assignment_fit_scope="complete_train")
    return ledger, grid, xy, books, identity


@torch.inference_mode()
def emit(parent, device, batch):
    panel = assignment.training_panel(parent)
    folder, scope, fit = fit_source(panel, parent)
    ledger, words, _, _, origin = panel
    cfg = assignment.contract(parent)
    pending = folder / "release.json"
    with owner_lock(folder, "emission"):
        if pending.exists():
            raise FileExistsError("retain the exact all-train release")
        (waves, _), _, measurements = assignment.measured_training_panel(ledger)
        state = torch.load(folder / "encoder.pt", weights_only=True, map_location="cpu")
        if state["fold"] != "all_train" or state["original_tokenizer"] != origin or state["assignment"] != cfg["assignment"]:
            raise ValueError("expected the existing all-training reversible calibration only")
        encoder = assignment.local.parent_model(parent, panel).nets[0].to(device)
        complete = {arm: words.copy() for arm in assignment.ARMS}
        replay = {}
        for task, points in ledger.groupby("task", sort=True):
            active = points.index.to_numpy()
            emitted, stats = assignment.emitted(encoder, state, task, waves[active], points.id.to_numpy(), device, batch)
            near = (emitted["nearest"] == words[active, :2]).mean(axis=(0, 2, 3))
            if (near < cfg["measure"]["minimum_historical_nearest_id_agreement"]).any():
                raise ValueError("train nearest IDs differ from the retained parent")
            for arm, grid in emitted.items():
                complete[arm][active, :2] = grid
            replay[task] = dict(events=len(points), nearest_historical_agreement=near.tolist(),
                                matched_distinct=int(stats["distinct"].sum()), directed_switches=int(stats["directed"].sum()))
        for array in complete.values():
            np.testing.assert_array_equal(array[:, 2:], words[:, 2:])
        archive = folder / "assignments.npz"
        save_npz_atomic(archive, events=ledger.id.to_numpy(dtype=str), **complete)
        assignment.decision.full.json_atomic(pending, dict(
            status="completed", scope=scope, parent=parent, tokenizer=origin, fit=fit, native_measurements=measurements,
            exact_Hb_C5=c5_identity(parent, origin),
            batch=batch, hard_id_sha256={arm: assignment.decision.a5.digest(grid) for arm, grid in complete.items()},
            task_hard_ids={arm: task_digests(grid, ledger) for arm, grid in complete.items()},
            file_sha256=file_sha256(archive), implementation_sha256=file_sha256(__file__), replay=replay,
            service=os.environ.get("INVOCATION_ID"),
        ))
        for arm in assignment.ARMS:
            load_full_assignment_panel(panel, parent, arm, folder)
        print(f"{parent} complete training four-stream grids {replay}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dry-run", "emit"))
    p.add_argument("--parent", choices=assignment.local.PARENTS, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--batch", type=int, default=24)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    if a.stage == "dry-run":
        assignment.synthetic(assignment.contract(a.parent))
    else:
        emit(a.parent, torch.device(a.device), a.batch)


if __name__ == "__main__":
    main()
