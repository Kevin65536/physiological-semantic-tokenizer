"""Release exact fit-exclusive inner hard grids for the one-branch R11 assignment."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import yaml

import score_four_stream_theta_assignment_inner as previous
import score_four_stream_theta_branch_assignment as branch
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic


CONFIG = branch.CONFIG.with_name("four_stream_theta_branch_assignment_inner_v1.yaml")
OUT = branch.OUT / "inner"
joint, local, decision = branch.joint, branch.joint.local, branch.joint.decision


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    outer, basis = branch.contract()
    if (joint.ROOT / cfg["output"] != OUT or joint.ROOT / cfg["assignment"] != branch.CONFIG
            or cfg["scope"] != basis["scope"] or cfg["parent"] != basis["parent"]
            or cfg["folds"] != outer["folds"] or cfg["arms"] != list(branch.ARMS)
            or joint.ROOT / cfg["nested_predecessor"] != previous.CONFIG):
        raise ValueError("unregistered R11 grouped inner assignment")
    return cfg, basis


def prior_available(panel, outer, inner, fit, held):
    folder = previous.inner_root("original") / f"fold_{outer}" / f"inner_{inner}"
    verified = previous.load_inner_assignment_panel(panel, outer, inner, "nearest", folder, fit, held)
    proof = local.read(folder / "summary.json")
    path = folder / "encoder.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["fold"] != outer or state["inner_fold"] != inner or state["original_tokenizer"] != panel[-1]
            or state["assignment"] != contract()[1]["assignment"]):
        raise ValueError("the immutable R10 inner encoder does not match this branch experiment")
    for task in joint.TASKS:
        branch.check_cohorts(state, task, fit[task], held[task])
        if state["maps"][task]["source"]["fit_event_sha256"] != decision.a5.digest(fit[task].id.to_numpy(dtype=str)):
            raise ValueError("the inner fit state and actual fitting rows differ")
    return verified[1], state, proof, file_sha256(folder / "summary.json")


def validate_card(panel, outer, inner, arm, folder, fit, held):
    cfg, _ = contract()
    expected_path = OUT / f"fold_{outer}" / f"inner_{inner}"
    if arm not in branch.ARMS or folder.resolve() != expected_path.resolve():
        raise ValueError("R11 reader requires its registered nested assignment arm and path")
    path = folder / "summary.json"
    if not path.is_file():
        raise ValueError("R11 reader requires the completed nested grid")
    receipt = local.read(path)
    earlier = previous.inner_root("original") / f"fold_{outer}" / f"inner_{inner}"
    if (receipt["status"] != "completed" or receipt["parent"] != "original" or not receipt["exact_Hb"]
            or receipt["outer_fold"] != outer or receipt["inner_fold"] != inner
            or receipt["tokenizer"] != panel[-1] or receipt["scope"] != cfg["scope"]
            or receipt["cohorts"] != previous.roster(fit, held) or receipt["configuration_sha256"] != file_sha256(CONFIG)
            or receipt["operator_sha256"] != file_sha256(branch.one_branch.__code__.co_filename)
            or receipt["source_prior_summary_sha256"] != file_sha256(earlier / "summary.json")
            or receipt["r10_encoder_sha256"] != file_sha256(earlier / "encoder.pt")
            or receipt["assignments_sha256"] != file_sha256(folder / "assignments.npz")):
        raise ValueError("R11 inner hard IDs are not bound to the same lineage and exact held cohort")
    return receipt


def load_inner_assignment_panel(panel, outer_fold, inner_fold, arm, path, fit_by_task, held_by_task, *, parent="original"):
    """Attach the actual fit-exclusive word grids without touching any outer-held event."""
    if parent != "original":
        raise ValueError("R11 nested checkpoint is registered for the original D1 parent only")
    folder = Path(path)
    fit, held, support = previous.cohorts(panel[0], outer_fold, inner_fold)
    group = previous.roster(fit, held)
    if previous.roster(fit_by_task, held_by_task) != group:
        raise ValueError("classifier and assignment use different ordered train-person supports")
    receipt = validate_card(panel, outer_fold, inner_fold, arm, folder, fit, held)
    ledger, original, xy, books, origin = panel
    words = original.copy()
    with np.load(folder / "assignments.npz", allow_pickle=False) as data:
        for task, points in support.items():
            np.testing.assert_array_equal(data[f"{task}__events"], points.id.to_numpy(dtype=str))
            grid, nearest = (data[f"{task}__{variant}"] for variant in (arm, "nearest"))
            if (grid.shape != (len(points), 4, 4, 15) or grid.dtype != np.uint16
                    or decision.a5.digest(grid) != receipt["hard_id_sha256"][task][arm]
                    or decision.a5.digest(nearest) != receipt["hard_id_sha256"][task]["nearest"]
                    or any(grid[:, i].max() >= len(book) for i, book in enumerate(sum(books, [])))):
                raise ValueError("nested R11 integer shape or fixed dictionaries changed")
            np.testing.assert_array_equal(grid[:, 2:], original[points.index, 2:])
            fixed = 0 if arm == "theta_o" else 1
            np.testing.assert_array_equal(grid[:, fixed], nearest[:, fixed])
            words[points.index] = grid
    allowed = ledger.iloc[local.panel_rows(ledger, "train")]
    by_task = {task: dict(events=len(rows), sha256=decision.a5.digest(words[rows]), Hb_lookup_mismatches=0)
               for task in joint.TASKS for rows in [allowed.index[allowed.task.eq(task)]]}
    stamp = dict(frozen_tokenizer=origin["tokenizer_sha256"], physical_encoder=receipt["r10_encoder_sha256"],
                 hard_ids=receipt["hard_id_sha256"], arm=arm, operator_sha256=receipt["operator_sha256"])
    identity = dict(origin, source=origin, tokenizer_sha256=sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest(),
                    intervention=arm, exact_assignment_grid=stamp, fold=outer_fold, inner_fold=inner_fold,
                    assigned_splits=["train"], fit_scope="outer-fit-only", task_hard_ids=by_task,
                    assignment_receipt_sha256=file_sha256(folder / "summary.json"), inner_cohorts=group)
    return ledger, words, xy, books, identity


@torch.inference_mode()
def run(outer, inner_folds, device, batch):
    cfg, _ = contract()
    panel = joint.training_panel("original")
    ledger, words, _, _, origin = panel
    (wave, _), _, measurements = joint.measured_training_panel(ledger)
    encoder = local.parent_model("original", panel).nets[0].to(device)
    for inner in inner_folds:
        start = time.monotonic()
        fit, held, support = previous.cohorts(ledger, outer, inner)
        reference, state, source, source_hash = prior_available(panel, outer, inner, fit, held)
        if measurements != source["native_source"]:
            raise ValueError("R11 inner transform requires the same fixed train waveforms as the signed R10 state")
        folder = OUT / f"fold_{outer}" / f"inner_{inner}"
        with owner_lock(folder):
            if (folder / "summary.json").exists():
                raise FileExistsError("retain the already completed nested R11 release")
            arrays, digests, stats = {}, {}, {}
            for task, cohort in support.items():
                positions = cohort.index.to_numpy()
                events = cohort.id.to_numpy(dtype=str)
                variants, audit = branch.emit(encoder, state, task, wave[positions], events, device, batch)
                np.testing.assert_array_equal(variants["nearest"], reference[positions, :2])
                arrays[f"{task}__events"] = events
                stats[task] = dict(events=len(events), matched_distinct_slots=int(audit["distinct"].sum()))
                digests[task] = {}
                for arm, values in variants.items():
                    grid = words[positions].copy()
                    grid[:, :2] = values
                    arrays[f"{task}__{arm}"] = grid
                    digests[task][arm] = decision.a5.digest(grid)
            path = folder / "assignments.npz"
            save_npz_atomic(path, **arrays)
            decision.full.json_atomic(folder / "summary.json", dict(
                status="completed", parent=cfg["parent"], scope=cfg["scope"], outer_fold=outer, inner_fold=inner,
                tokenizer=origin, cohorts=previous.roster(fit, held), configuration_sha256=file_sha256(CONFIG),
                assignments_sha256=file_sha256(path), operator_sha256=file_sha256(branch.one_branch.__code__.co_filename),
                implementation_sha256=file_sha256(__file__), source_prior_summary_sha256=source_hash,
                r10_encoder_sha256=source["files"]["encoder.pt"], native_source=measurements, hard_id_sha256=digests,
                exact_nearest=True, exact_Hb=True, stats=stats, elapsed_s=time.monotonic()-start,
                invocation=os.environ.get("INVOCATION_ID")))
            for arm in branch.ARMS:
                load_inner_assignment_panel(panel, outer, inner, arm, folder, fit, held)
        print(f"outer {outer} inner {inner}: {stats}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer-fold", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--inner-fold", type=int, choices=(0, 1, 2))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(3)
    run(args.outer_fold, (0, 1, 2) if args.inner_fold is None else [args.inner_fold], torch.device(args.device), args.batch)
