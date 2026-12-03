"""Emit R12 inner grids with both physical and task template fits exclusive to fitting people."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import score_four_stream_theta_assignment_inner as baseline
import score_four_stream_theta_constrained_assignment as constrained
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_centered_eeg_offset import centered_coordinates, centered_scale
from src.foundation.four_stream_eeg_offset import balanced_offset_fit
from src.utils.io import file_sha256, save_npz_atomic


r10, downstream, local, trainer = constrained.r10, constrained.downstream, constrained.local, constrained.downstream.trainer
TASK, TASKS = "wg", r10.TASKS
ARMS = ("nearest", "theta", "constrained", "rotated_constrained")


def inner_root(parent):
    output = {"original": constrained.OUT, "independent": constrained.OUT.with_name("theta_constrained_assignment_independent")}[parent]
    return output / "inner"


def lower_template(panel, bands, fit, held, cfg, parent, device):
    """Use the same calibrated offset objective on genuine lower held-person scores."""
    original, _ = downstream.r9.contract()
    path = original["historical_phase"] if parent == "original" else str(r10.CONFIG.with_name("four_stream_dynamics_historical_confirm_v1.yaml"))
    proof = r10.ROOT / path
    reader, training, model = trainer.contract(proof)
    arm = "historical_baseline8"
    design = trainer.resolve_design(reader["arms"][arm])
    if design != trainer.resolve_design(dict(width=8)):
        raise ValueError("measured θ direction needs the fixed width-eight historical graph")
    schedule = dict(parent=parent, epochs=8, calibration_folds=original["inner_folds"])
    runtime = trainer.DevicePanel(panel, device)
    unique = trainer.full.person_folds(fit[TASK], schedule["calibration_folds"])

    def coordinates(samples, fitting):
        raw = torch.as_tensor(bands[samples.index, ..., :1], device=device)
        scale_input = torch.as_tensor(bands[fitting.index, ..., :1], device=device)
        rms = centered_scale(scale_input, torch.as_tensor(r10.slots.weights(fitting), device=device))
        return centered_coordinates(raw, rms), rms

    meta = fit[TASK]
    observed = meta.condition.eq(trainer.ordered.TASKS[TASK][1]).astype(int).to_numpy()
    weight = r10.slots.weights(meta, class_balanced=True)
    frames = [pd.DataFrame(coordinates(check, train)[0].cpu().numpy(), index=check.id) for train, check in unique]
    features = pd.concat(frames, verify_integrity=True).loc[meta.id].to_numpy()
    _, rms = coordinates(meta, meta)
    output, receipts = [], {}
    for seed in cfg["seeds"]:
        settings = (arm, design, model, training)
        temperatures, margins, exposures = downstream.rank.nested_reader_temperature(
            panel, runtime, {task: (fit[task], held[task]) for task in TASKS}, schedule, "baseline", 8, seed, configured_reader=settings,
        )
        records = margins.loc[margins.task.eq(TASK)].set_index("id").loc[meta.id]
        if not records.index.is_unique or set(records.index) & set(held[TASK].id):
            raise ValueError("the lower template calibration can only use its exact fitting events")
        temperature = temperatures[TASK]["temperature"]
        offset = (records.logit_1 - records.logit_0).to_numpy() / temperature
        beta, stats = balanced_offset_fit(features, offset, observed, weight, original["logistic_c"])
        output.append(torch.as_tensor(beta, device=device).reshape(4, 15) / rms)
        receipts[str(seed)] = dict(temperature=temperature, fit=stats, lower_folds=exposures,
                                   feature_sha256=r10.decision.a5.digest(features), offsets_sha256=r10.decision.a5.digest(offset))
    return torch.stack(output).mean(0), dict(phase_sha256=file_sha256(proof), seeds=receipts)


def bank_identity(grid, ledger):
    return {task: dict(events=int(mask.sum()), sha256=r10.decision.a5.digest(grid[mask]), Hb_lookup_mismatches=0)
            for task in TASKS if (mask := ledger.task.eq(task).to_numpy()).any()}


def load_inner_constrained_panel(panel, outer_fold, inner_fold, arm, path, fit_by_task, held_by_task, *, parent="original"):
    folder = Path(path)
    cfg, _ = constrained.contract()
    fit, held, samples = baseline.cohorts(panel[0], outer_fold, inner_fold)
    if arm not in ARMS or folder.resolve() != (inner_root(parent) / f"fold_{outer_fold}" / f"inner_{inner_fold}").resolve():
        raise ValueError("unregistered R12 inner grid or candidate")
    cohorts = baseline.roster(fit, held)
    if cohorts != baseline.roster(fit_by_task, held_by_task):
        raise ValueError("R12 reader and all nested calibrations require the identical people and events")
    proof = local.read(folder / "summary.json")
    ledger, archived, geometry, books, origin = panel
    prior = baseline.inner_root(parent) / f"fold_{outer_fold}" / f"inner_{inner_fold}"
    if (proof["status"] != "completed" or proof["scope"] != cfg["scope"] or proof["cohorts"] != cohorts
            or proof["outer_fold"] != outer_fold or proof["inner_fold"] != inner_fold or proof["parent"] != parent
            or origin != proof["tokenizer"] or proof["config_sha256"] != file_sha256(constrained.CONFIG)
            or proof["prior_grid_sha256"] != file_sha256(prior / "summary.json")
            or any(file_sha256(folder / name) != digest for name, digest in proof["files"].items())):
        raise ValueError("R12 inner template, fitting scope, or exact hard grid changed")
    ma = samples["mental_arithmetic"].index.to_numpy()
    wg = samples[TASK].index.to_numpy()
    rows = np.sort(np.concatenate([ma, wg]))
    words = archived.copy()
    with np.load(folder / "assignments.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["events"], ledger.id.iloc[rows].to_numpy(dtype=str))
        grid = data[arm]
    if (grid.shape != (len(rows), 4, 4, 15) or grid.dtype != np.uint16 or r10.decision.a5.digest(grid) != proof["hard_id_sha256"][arm]
            or any(grid[:, index].max() >= len(book) for index, book in enumerate(sum(books, [])))):
        raise ValueError("invalid hard assignments for the exact R12 inner grid")
    np.testing.assert_array_equal(grid[:, 2:], archived[rows, 2:])
    words[rows] = grid
    ref = baseline.load_inner_assignment_panel(panel, outer_fold, inner_fold, "theta", prior, fit, held, parent=parent)
    np.testing.assert_array_equal(words[ma], ref[1][ma])
    stamp = dict(frozen_tokenizer=origin["tokenizer_sha256"], physical_encoder=proof["files"]["encoder.pt"],
                 hard_ids=proof["hard_id_sha256"][arm], arm=arm, prior_grid=proof["prior_grid_sha256"], routing=cfg["task_routing"])
    identity = dict(origin, source=origin, tokenizer_sha256=sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest(),
                    intervention=arm, fold=outer_fold, inner_fold=inner_fold, exact_assignment_grid=stamp,
                    task_hard_ids=bank_identity(words, ledger), assigned_splits=["train"], fit_scope="outer-fit-only",
                    assignment_receipt_sha256=file_sha256(folder / "summary.json"), inner_cohorts=cohorts)
    return ledger, words, geometry, books, identity


def run(parent, outer, requested, device, batch):
    cfg, _ = constrained.contract()
    panel = r10.training_panel(parent)
    ledger, archived, _, books, origin = panel
    bands, reference = downstream.bound_training_bands(panel, parent)
    (waves, _), _, native = r10.measured_training_panel(ledger)
    encoder = local.parent_model(parent, panel).nets[0].to(device)
    for inner in requested:
        fit, held, support = baseline.cohorts(ledger, outer, inner)
        cohorts = baseline.roster(fit, held)
        folder = inner_root(parent) / f"fold_{outer}" / f"inner_{inner}"
        signed = baseline.inner_root(parent) / f"fold_{outer}" / f"inner_{inner}"
        existing = {arm: baseline.load_inner_assignment_panel(panel, outer, inner, arm, signed, fit, held, parent=parent) for arm in ("nearest", "theta")}
        with owner_lock(folder):
            if (folder / "summary.json").exists():
                raise FileExistsError("retain signed R12 nested exact-grid cohort")
            torch.backends.mha.set_fastpath_enabled(True)
            template, fitted = lower_template(panel, bands, fit, held, cfg, parent, device)
            torch.backends.mha.set_fastpath_enabled(False)
            state = torch.load(signed / "encoder.pt", map_location="cpu", weights_only=True)
            ma = support["mental_arithmetic"].index.to_numpy()
            wg = support[TASK].index.to_numpy()
            raw = waves[wg]
            with torch.inference_mode():
                variants, trace = constrained.proposals(encoder, state, template, raw, ledger.id.iloc[wg].to_numpy(), books[0], device, batch)
            for arm, original in existing.items():
                np.testing.assert_array_equal(variants[arm], original[1][wg, :2])
            output, digest = {}, {}
            rows = np.sort(np.concatenate([ma, wg]))
            for arm in ARMS:
                active = archived.copy()
                active[ma] = existing["theta"][1][ma]
                active[wg, :2] = variants[arm]
                output[arm] = active[rows]
                digest[arm] = r10.decision.a5.digest(output[arm])
            archive, weights = folder / "assignments.npz", folder / "encoder.pt"
            save_npz_atomic(archive, events=ledger.id.iloc[rows].to_numpy(dtype=str), **output)
            r10.FIXED.checkpoint(weights, dict(template=template.cpu(), slope=state["maps"][TASK]["slope"],
                                              variance=state["maps"][TASK]["variance"], assignment=state["assignment"],
                                              parent=parent, outer_fold=outer, inner_fold=inner, cohorts=cohorts))
            trainer.full.json_atomic(folder / "summary.json", dict(
                status="completed", scope=cfg["scope"], parent=parent, outer_fold=outer, inner_fold=inner, cohorts=cohorts,
                tokenizer=origin, config_sha256=file_sha256(constrained.CONFIG), implementation_sha256=file_sha256(__file__),
                prior_grid_sha256=file_sha256(signed / "summary.json"), references=reference, native=native,
                hard_id_sha256=digest, files={path.name: file_sha256(path) for path in (archive, weights)},
                lower_fit=fitted, source=os.environ.get("INVOCATION_ID"),
                opportunity={arm: {key: float(val.mean()) for key, val in detail.items()} for arm, detail in trace.items()},
            ))
            for arm in ARMS:
                load_inner_constrained_panel(panel, outer, inner, arm, folder, fit, held, parent=parent)
        print(f"{parent} R12 fit-exclusive theta grids outer={outer} inner={inner}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dry-run", "emit"))
    p.add_argument("--parent", choices=local.PARENTS, required=True)
    p.add_argument("--outer-fold", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--inner-fold", type=int, choices=(0, 1, 2))
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--batch", type=int, default=24)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    cfg, base = constrained.contract()
    if a.stage == "dry-run":
        r10.synthetic(base)
        assert cfg["seeds"] == [1201, 1217] and len(ARMS) == 4
    else:
        requested = [a.inner_fold] if a.inner_fold is not None else (0, 1, 2)
        run(a.parent, a.outer_fold, requested, torch.device(a.device), a.batch)


if __name__ == "__main__":
    main()
