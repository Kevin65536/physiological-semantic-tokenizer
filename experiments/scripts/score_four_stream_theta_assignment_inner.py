"""Crossfit the sparse theta encoder inside a registered outer train fold."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_eeg_slots as slots
import score_four_stream_theta_assignment as assignment
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic


ROOT, local, decision = assignment.ROOT, assignment.local, assignment.decision
OUT = assignment.OUT / "inner"
CONFIG = assignment.CONFIG.with_name("four_stream_theta_assignment_inner_v1.yaml")
ROSTER = assignment.CONFIG.with_name("four_stream_dynamics_centered_eeg_offset_v1.yaml")
TASKS, ARMS = assignment.TASKS, assignment.ARMS


def contract(parent="original"):
    cfg = yaml.safe_load(CONFIG.read_text())
    basis = assignment.contract(parent)
    design = yaml.safe_load(ROSTER.read_text())
    if (cfg["schema"] != "four_stream_theta_assignment_inner_v1" or ROOT / cfg["output"] != OUT
            or ROOT / cfg["assignment"] != assignment.CONFIG or ROOT / cfg["roster"] != ROSTER
            or cfg["scope"] != basis["scope"] or design["scope"] != cfg["scope"]
            or design["parent"] != "original" or design["outer_folds"] != basis["folds"]
            or design["inner_folds"] != 3 or tuple(design["tasks"]) != TASKS
            or design["site_ridge_penalty"] != .01):
        raise ValueError("unregistered nested theta assignment contract")
    return basis, design


def cohorts(ledger, outer_fold, inner_fold):
    basis, design = contract()
    if outer_fold not in basis["folds"] or not 0 <= inner_fold < design["inner_folds"]:
        raise ValueError("unknown theta assignment outer or inner fold")
    admitted = ledger.iloc[local.panel_rows(ledger, "train")]
    fit, held, samples = {}, {}, {}
    for task in TASKS:
        outer_fit, _ = decision.full.person_folds(admitted.loc[admitted.task.eq(task)], len(basis["folds"]))[outer_fold]
        fit[task], held[task] = decision.full.person_folds(outer_fit, design["inner_folds"])[inner_fold]
        samples[task] = outer_fit
    return fit, held, samples


def roster(fit, held):
    groups = {}
    for task in TASKS:
        result = {}
        for name, cohort in (("fit", fit[task]), ("held", held[task])):
            if cohort.empty or not cohort.task.eq(task).all() or not cohort.split.eq("train").all():
                raise ValueError("nested transform cohort must be the scoped task's training rows")
            result[name] = dict(subjects=sorted(cohort.subject.unique().tolist()),
                                event_sha256=decision.a5.digest(cohort.id.to_numpy(dtype=str)), events=len(cohort))
        if set(result["fit"]["subjects"]) & set(result["held"]["subjects"]):
            raise ValueError("nested theta encoder fit and evaluation people overlap")
        groups[task] = result
    return groups


def inner_root(parent):
    root = {"original": assignment.OUT, "independent": assignment.INDEPENDENT_OUT}[parent]
    return root / "inner"


def load_inner_assignment_panel(panel, outer_fold, inner_fold, arm, path, fit_by_task, held_by_task, *, parent="original"):
    folder = Path(path)
    fit, held, support = cohorts(panel[0], outer_fold, inner_fold)
    if arm not in ARMS or folder.resolve() != (inner_root(parent) / f"fold_{outer_fold}" / f"inner_{inner_fold}").resolve():
        raise ValueError("unregistered nested theta assignment location or arm")
    group = roster(fit, held)
    if roster(fit_by_task, held_by_task) != group:
        raise ValueError("reader and encoding cohorts must be the same exact ordered people and events")
    proof = local.read(folder / "summary.json")
    scope = contract(parent)[0]["scope"]
    origin = panel[-1]
    if (proof["status"] != "completed" or proof["outer_fold"] != outer_fold or proof["inner_fold"] != inner_fold
            or proof.get("parent", "original") != parent
            or (parent == "independent" and proof["basis_config_sha256"] != assignment.config_hash(parent))
            or proof["tokenizer"] != origin or proof["scope"] != scope or proof["cohorts"] != group
            or proof["config_sha256"] != file_sha256(CONFIG) or proof["roster_sha256"] != file_sha256(ROSTER)
            or proof["operator_sha256"] != file_sha256(assignment.assign.__code__.co_filename)
            or set(proof["files"]) != {"assignments.npz", "encoder.pt"}
            or any(file_sha256(folder / name) != digest for name, digest in proof["files"].items())):
        raise ValueError("the nested assignment bank does not belong to this frozen encoder and cohort")
    ledger, archived, xy, books, origin = panel
    words = archived.copy()
    admitted = ledger.iloc[local.panel_rows(ledger, "train")]
    with np.load(folder / "assignments.npz", allow_pickle=False) as data:
        for task in TASKS:
            expected = support[task]
            np.testing.assert_array_equal(data[f"{task}__events"], expected.id.to_numpy(dtype=str))
            grid = data[f"{task}__{arm}"]
            if (grid.shape != (len(expected), 4, 4, 15) or grid.dtype != np.uint16
                    or proof["hard_id_sha256"][task][arm] != decision.a5.digest(grid)
                    or any(grid[:, index].max() >= book.shape[0] for index, book in enumerate(sum(books, [])))):
                raise ValueError("unregistered exact nested assignment grid")
            np.testing.assert_array_equal(grid[:, 2:], archived[expected.index, 2:])
            words[expected.index] = grid
    by_task = {task: dict(events=int(admitted.task.eq(task).sum()),
                          sha256=decision.a5.digest(words[admitted.index[admitted.task.eq(task)]]),
                          Hb_lookup_mismatches=0) for task in TASKS}
    stamp = dict(frozen_tokenizer=origin["tokenizer_sha256"], physical_encoder=proof["files"]["encoder.pt"],
                 hard_ids=proof["hard_id_sha256"], arm=arm, operator_sha256=proof["operator_sha256"])
    identity = dict(origin, source=origin, tokenizer_sha256=sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest(),
                    intervention=arm, exact_assignment_grid=stamp, fold=outer_fold, inner_fold=inner_fold,
                    assigned_splits=["train"], fit_scope="outer-fit-only", task_hard_ids=by_task,
                    assignment_receipt_sha256=file_sha256(folder / "summary.json"), inner_cohorts=group)
    return ledger, words, xy, books, identity


@torch.inference_mode()
def run(outer_fold, requested_inner, device, batch, parent):
    began = time.monotonic()
    basis, _ = contract(parent)
    panel = assignment.training_panel(parent)
    ledger, words, _, _, origin = panel
    (wave, _), _, measurements = assignment.measured_training_panel(ledger)
    admitted = ledger
    absolute, target_sha = slots.load_training_bands(admitted)
    target = assignment.centered_theta(wave)
    torch.testing.assert_close(target, assignment.center_slots(torch.from_numpy(absolute[..., 0]).double()),
                               atol=2e-4, rtol=1e-5)
    encoder = local.parent_model(parent, panel).nets[0].to(device)
    for inner_fold in requested_inner:
        fit, held, support = cohorts(ledger, outer_fold, inner_fold)
        group = roster(fit, held)
        folder = inner_root(parent) / f"fold_{outer_fold}" / f"inner_{inner_fold}"
        with owner_lock(folder):
            if (folder / "summary.json").exists():
                raise FileExistsError("retain the completed nested theta bank")
            maps = {}
            for task, cohort in fit.items():
                rows = admitted.index.get_indexer(cohort.index)
                if (rows < 0).any():
                    raise ValueError("inner fit mapped outside the native training archive")
                weights = slots.weights(cohort)
                slope, proof = assignment.fresh_absolute_slope(panel, cohort, admitted, absolute, device)
                variance = np.einsum("n,nst->s", weights / 15, target[rows].numpy() ** 2)
                maps[task] = dict(slope=slope, variance=torch.from_numpy(variance), source=proof,
                                  fit_subjects=group[task]["fit"]["subjects"], held_subjects=group[task]["held"]["subjects"])
            state = dict(maps=maps, assignment=basis["assignment"], original_tokenizer=origin,
                         fold=outer_fold, inner_fold=inner_fold)
            params = folder / "encoder.pt"
            assignment.FIXED.checkpoint(params, state)
            state = torch.load(params, map_location="cpu", weights_only=True)
            output, digests, stats = {}, {}, {}
            for task, cohort in support.items():
                rows = admitted.index.get_indexer(cohort.index)
                if (rows < 0).any():
                    raise ValueError("inner emission mapped outside the native training archive")
                events = cohort.id.to_numpy(dtype=str)
                variants, traces = assignment.emitted(encoder, state, task, wave[rows], events, device, batch)
                same = (variants["nearest"] == words[cohort.index, :2]).mean((0, 2, 3))
                if (same < basis["measure"]["minimum_historical_nearest_id_agreement"]).any():
                    raise ValueError("nested nearest re-encoding differs from the original archive")
                output[f"{task}__events"] = events
                stats[task] = {"historical_nearest_match": same.tolist(), "events": len(events),
                               "distinct_matched_slots": int(traces["distinct"].sum()), "arms": {}}
                digests[task] = {}
                for arm, variant in variants.items():
                    active = (variant != variants["nearest"]).any(1)
                    count = int(active.sum(-1).max())
                    if count > basis["assignment"]["max_changed_slots_per_site"]:
                        raise ValueError("nested grids exceeded the registered slot budget")
                    stats[task]["arms"][arm] = {"max_site_switches": count, "changed_site_slots": int(active.sum())}
                    grid = words[cohort.index].copy()
                    grid[:, :2] = variant
                    output[f"{task}__{arm}"] = grid
                    digests[task][arm] = decision.a5.digest(grid)
            path = folder / "assignments.npz"
            save_npz_atomic(path, **output)
            decision.full.json_atomic(folder / "summary.json", dict(
                status="completed", parent=parent, outer_fold=outer_fold, inner_fold=inner_fold, tokenizer=origin,
                scope=basis["scope"], cohorts=group, config_sha256=file_sha256(CONFIG), roster_sha256=file_sha256(ROSTER),
                basis_config_sha256=assignment.config_hash(parent),
                operator_sha256=file_sha256(assignment.assign.__code__.co_filename), implementation_sha256=file_sha256(__file__),
                native_source=measurements, target_sha256=target_sha, hard_id_sha256=digests, exact_Hb=True,
                files={file.name: file_sha256(file) for file in (path, params)}, stats=stats,
                elapsed_s=time.monotonic()-began, invocation=os.environ.get("INVOCATION_ID")))
            for arm in ARMS:
                load_inner_assignment_panel(panel, outer_fold, inner_fold, arm, folder, fit, held, parent=parent)
        print(f"outer-{outer_fold} inner-{inner_fold} {stats}", flush=True)


def synthetic(parent):
    basis, _ = contract(parent)
    assignment.synthetic(basis)
    frames = {task: pd.DataFrame(dict(task=[task], split=["train"], id=[task + "/0"], subject=["p1"])) for task in TASKS}
    held = {key: frame.assign(id=key + "/1", subject="p2") for key, frame in frames.items()}
    assert all(record["fit"]["subjects"] == ["p1"] for record in roster(frames, held).values())
    try:
        roster(frames, frames)
    except ValueError:
        pass
    else:
        raise AssertionError("overlapping theta map cohorts accepted")
    print("inner encoder cohort checks passed", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dry-run", "emit"))
    p.add_argument("--parent", choices=local.PARENTS, default="original")
    p.add_argument("--outer-fold", type=int, choices=(0, 1, 2))
    p.add_argument("--inner-fold", type=int, choices=(0, 1, 2))
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if min(a.batch, a.threads) <= 0 or (a.stage == "emit" and a.outer_fold is None):
        p.error("positive batch/threads and an explicit outer fold are required for emission")
    torch.set_num_threads(a.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    if a.stage == "dry-run":
        synthetic(a.parent)
    else:
        requested = [a.inner_fold] if a.inner_fold is not None else (0, 1, 2)
        run(a.outer_fold, requested, torch.device(a.device), a.batch, a.parent)


if __name__ == "__main__":
    main()
