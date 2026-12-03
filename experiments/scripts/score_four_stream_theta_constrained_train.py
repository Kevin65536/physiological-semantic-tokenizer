"""Prepare the complete-training R12 encoder and integer grids without public input."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

import score_four_stream_theta_assignment_full as base
import score_four_stream_theta_constrained_assignment as constrained
from run_dual_component_tokenizer import owner_lock
from score_four_stream_theta_constrained_assignment_inner import lower_template
from src.utils.io import file_sha256, save_npz_atomic


r10, local, decision = constrained.r10, constrained.local, constrained.decision
ARMS = (*r10.ARMS, "constrained", "rotated_constrained")


def full_folder(parent):
    cfg, _ = constrained.contract(parent)
    return constrained.ROOT / cfg["output"] / "complete_train"


def load_full_constrained_panel(panel, parent, arm, path=None):
    cfg, _ = constrained.contract(parent)
    folder = full_folder(parent)
    if arm not in ARMS or (path is not None and Path(path).resolve() != folder.resolve()):
        raise ValueError("unregistered complete R12 grid or location")
    ledger, raw, xy, books, tokenizer = panel
    _, scope, fit = base.fit_source(panel, parent)
    release, archive, encoder = [folder / name for name in ("summary.json", "assignments.npz", "encoder.pt")]
    proof = local.read(release)
    operator = file_sha256(constrained.select_site_mix.__code__.co_filename)
    if (proof["status"] != "completed" or proof["scope"] != scope or proof["parent"] != parent or proof["tokenizer"] != tokenizer
            or proof["routing"] != cfg["task_routing"] or proof["R10_fit"] != fit or proof["operator_sha256"] != operator
            or proof["r12_config_sha256"] != constrained.config_hash(parent)
            or any(file_sha256(file) != proof["files"][file.name] for file in (archive, encoder))):
        raise ValueError("complete R12 integer release differs from the selected fit-only encoder")
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["events"], ledger.id.to_numpy(dtype=str))
        words = data[arm]
    if (words.shape != raw.shape or words.dtype != np.uint16 or proof["hard_id_sha256"][arm] != decision.a5.digest(words)
            or any(words[:, i].max() >= len(book) for i, book in enumerate(sum(books, [])))):
        raise ValueError("invalid complete R12 integer supports")
    np.testing.assert_array_equal(words[:, 2:], raw[:, 2:])
    ma = ledger.task.eq("mental_arithmetic")
    np.testing.assert_array_equal(words[ma], base.load_full_assignment_panel(panel, parent, "theta")[1][ma])
    task_ids = base.task_digests(words, ledger)
    if proof["task_hard_ids"][arm] != task_ids:
        raise ValueError("R12 task or stream hash changed")
    stamp = dict(frozen_tokenizer=tokenizer["tokenizer_sha256"], physical_encoder=proof["files"][encoder.name],
                 hard_ids=proof["hard_id_sha256"][arm], arm=arm, operator_sha256=operator, task_routing=cfg["task_routing"])
    identity = dict(tokenizer, source=tokenizer, tokenizer_sha256=sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest(),
                    intervention=arm, exact_assignment_grid=stamp, fold="all", task_hard_ids=task_ids,
                    assigned_splits=["train"], assignment_fit_scope="complete_train", assignment_receipt_sha256=file_sha256(release))
    return ledger, words, xy, books, identity


def prepare(parent, device):
    cfg, _ = constrained.contract(parent)
    target_base = constrained.ROOT / cfg["output"]
    admission = target_base / "summary.json"
    status = local.read(admission)
    if (status["status"] != "completed" or status["scope"] != cfg["scope"] or not status["task_adaptation_feasible"]):
        raise ValueError("complete R12 fitting uses the accepted train-only physical recipe")
    panel = r10.training_panel(parent)
    ledger, unchanged, _, books, tokenizer = panel
    archived_arms = {arm: base.load_full_assignment_panel(panel, parent, arm) for arm in r10.ARMS}
    base_folder, scope, fit = base.fit_source(panel, parent)
    params = torch.load(base_folder / "encoder.pt", map_location="cpu", weights_only=True)
    bands, measured = constrained.downstream.bound_training_bands(panel, parent)
    draft = {task: ledger.loc[ledger.task.eq(task)] for task in r10.TASKS}
    hand = {task: rows.iloc[:0] for task, rows in draft.items()}
    output = full_folder(parent)
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("retain fit-only R12 encoder proof")
        template, teacher = lower_template(panel, bands, draft, hand, cfg, parent, device)
        torch.backends.mha.set_fastpath_enabled(False)
        encoder = local.parent_model(parent, panel).nets[0].to(device)
        (wave, _), _, source = r10.measured_training_panel(ledger)
        rows = draft[constrained.TASK].index.to_numpy()
        grids, report = constrained.proposals(encoder, params, template, wave[rows], ledger.id.iloc[rows].to_numpy(), books[0], device, 24)
        for arm, archived in archived_arms.items():
            np.testing.assert_array_equal(grids[arm], archived[1][rows, :2])
        emitted = {}
        for arm in ARMS:
            grid = archived_arms["theta"][1].copy()
            grid[rows, :2] = grids[arm]
            np.testing.assert_array_equal(grid[:, 2:], unchanged[:, 2:])
            emitted[arm] = grid
        weights, archive = output / "encoder.pt", output / "assignments.npz"
        r10.FIXED.checkpoint(weights, dict(r10=fit, template=template.cpu(), routing=cfg["task_routing"],
                                          native_state=params, parent=parent, scope=scope))
        save_npz_atomic(archive, events=ledger.id.to_numpy(dtype=str), **emitted)
        decision.full.json_atomic(output / "summary.json", dict(
            status="completed", parent=parent, scope=scope, tokenizer=tokenizer, routing=cfg["task_routing"],
            admitted=file_sha256(admission), R10_fit=fit, measured=measured, native=source, template_fits=teacher,
            implementation_sha256=file_sha256(__file__), r12_config_sha256=constrained.config_hash(parent),
            operator_sha256=file_sha256(constrained.select_site_mix.__code__.co_filename),
            files={file.name: file_sha256(file) for file in (weights, archive)},
            hard_id_sha256={arm: decision.a5.digest(grid) for arm, grid in emitted.items()},
            task_hard_ids={arm: base.task_digests(grid, ledger) for arm, grid in emitted.items()},
            feasible={arm: int(trace["feasible_masks"].min()) for arm, trace in report.items()},
            invocation=os.environ.get("INVOCATION_ID"),
        ))
        for arm in ARMS:
            load_full_constrained_panel(panel, parent, arm)
    print(f"{parent} complete train R12 {len(ledger)} windows, {len(ARMS)} exact grids", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dry-run", "prepare"))
    p.add_argument("--parent", choices=local.PARENTS, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.stage == "dry-run":
        spec, base_cfg = constrained.contract(a.parent)
        assert spec["task_routing"]["mental_arithmetic"] == "theta" and ARMS[-2] == "constrained"
        r10.synthetic(base_cfg)
    else:
        prepare(a.parent, torch.device(a.device))


if __name__ == "__main__":
    main()
