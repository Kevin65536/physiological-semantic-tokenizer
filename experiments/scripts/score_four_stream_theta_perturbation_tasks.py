"""Replay exact R10 matched perturbation words through held readers and frozen θ margins."""

import argparse
from pathlib import Path
import os
import time

import numpy as np
import pandas as pd
import torch

import score_four_stream_theta_perturbation as physical
import train_four_stream_dynamics as trainer
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_centered_eeg_offset import centered_coordinates
from src.utils.io import file_sha256


ROOT, local, assignment = physical.ROOT, physical.local, physical.assignment
READER_ARM = "historical_baseline8"
EPOCH = 8
ARMS = physical.ARMS


def read_perturbation(parent, panel):
    home = physical.OUT / parent
    receipt = local.read(home / "summary.json")
    archive = home / "paired_inputs.npz"
    if (receipt["status"] != "completed" or receipt["pilot"] is not False or receipt["panel"] != panel[-1]
            or receipt["scope"] != physical.contract()["scope"] or receipt["files"][archive.name] != file_sha256(archive)):
        raise ValueError("the exact matched perturbation archive changed")
    plan = physical.planned_events(panel[0], physical.contract(), pilot=False)
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["events"], plan.id.to_numpy(dtype=str))
        np.testing.assert_array_equal(data["arms"], ARMS)
        words, measured, variants = (data[key] for key in ("ids", "measured_theta", "variants"))
    expected = ["sham", *(f"{f}Hz_{d:g}uV" for d in physical.DOSES for f in physical.FREQUENCY)]
    np.testing.assert_array_equal(variants, expected)
    if (words.shape != (len(plan), len(expected), len(ARMS), 4, 4, 15)
            or measured.shape != (len(plan), len(expected), 4, 15)
            or not np.isfinite(measured).all()
            or not np.array_equal(words[:, :, :, 2:], np.broadcast_to(words[:, :1, :1, 2:], words[:, :, :, 2:].shape))):
        raise ValueError("invalid matched physiologic sample or four-stream IDs")
    return plan, words, measured, variants, receipt, file_sha256(home / "summary.json")


def signed_grid(panel, parent, fold, arm, proof):
    base = assignment.OUT if parent == "original" else assignment.INDEPENDENT_OUT
    path = base / f"fold_{fold}"
    built = assignment.load_assignment_panel(panel, fold, arm, path)
    identity = built[4]["exact_assignment_grid"]
    if (file_sha256(path / "summary.json") != proof["assignment_receipt_sha256"]
            or identity["physical_encoder"] != proof["state_sha256"]
            or identity["hard_ids"] != proof["original_grids"][arm]):
        raise ValueError("the perturbed words were computed with different deployed theta assignment weights")
    return built


def reader_state(panel, parent, fold, arm, seed, device):
    folder = trainer.fit_directory(parent, READER_ARM, seed, fold, tag=f"r10-{arm}")
    receipt = trainer.get_receipt(folder)
    identity = receipt["identity"]
    checkpoint = folder / f"model_epoch_{EPOCH}.pt"
    prediction_path = folder / "predictions.csv"
    if (receipt["epochs"] != EPOCH or identity["scope"] != "held_training_person" or identity["parent"] != parent
            or identity["assignment_arm"] != arm or identity["seed"] != seed or identity["fold"] != fold
            or identity["panel"]["exact_assignment_grid"] != panel[4]["exact_assignment_grid"]
            or identity["panel"]["source"] != panel[4]["source"] or
            receipt["files"][checkpoint.name] != file_sha256(checkpoint)
            or receipt["files"][prediction_path.name] != file_sha256(prediction_path)):
        raise ValueError("the reader did not fit the exact reserved train-only grid")
    _, _, old = trainer.contract(identity["phase_config"])
    state = trainer.full.load_local_fit(checkpoint)
    if state["identity"] != identity or state["epoch"] != EPOCH:
        raise ValueError("retained model payload differs from its signed fit")
    model = trainer.make_model(old, identity["design"], seed).to(device)
    trainer.restore_weights(model, state)
    predictions = pd.read_csv(prediction_path, dtype={"id": str}).loc[
        lambda frame: frame.epoch.eq(EPOCH) & frame.output.eq("fused")
    ]
    if predictions.id.duplicated().any() or not predictions.split.eq("train").all():
        raise ValueError("archived task-score support includes data outside the held train people")
    return model.eval(), receipt, predictions.set_index("id"), file_sha256(folder / "fit.json")


def staged_offset(parent, fold, seed, arm, grid, fit, device):
    base = assignment.OUT if parent == "original" else assignment.INDEPENDENT_OUT
    path = base / "downstream" / "fit" / f"seed_{seed}" / f"fold_{fold}"
    if not (path / "summary.json").exists():
        raise ValueError("the registered same-grid measured teacher is missing")
    receipt = local.read(path / "summary.json")
    state = path / "exact_grid_offsets.pt"
    predicted = path / "predictions.csv.gz"
    if (receipt["status"] != "completed" or receipt["scope"] != physical.contract()["scope"]
            or receipt["seed"] != seed or receipt["fold"] != fold or receipt["epoch"] != EPOCH
            or receipt["files"][state.name] != file_sha256(state)
            or receipt["files"][predicted.name] != file_sha256(predicted)):
        raise ValueError("offset deployment does not belong to this scored train fold")
    payload = torch.load(state, map_location=device, weights_only=True)[f"{arm}_fixed_emitter_teacher"]
    if (payload["integer_grid"] != grid or payload["base_checkpoint"] != fit["files"][f"model_epoch_{EPOCH}.pt"]
            or payload["encoder_checkpoint_sha256"] != grid["physical_encoder"]):
        raise ValueError("frozen Mβ must share the operative assignment map and same-grid task fit")
    history = pd.read_csv(predicted, dtype={"id": str}).loc[
        lambda frame: frame.task.eq("wg") & frame.method.eq(f"{arm}_fixed_emitter_teacher")
    ]
    if history.id.duplicated().any() or not history.split.eq("train").all():
        raise ValueError("erroneous same-grid staged prediction identity")
    return payload, history.set_index("id"), file_sha256(path / "summary.json")


@torch.inference_mode()
def predict(task, model, device_panel, points, variants, batch):
    output = []
    device = device_panel.device
    for start in range(0, len(points), batch):
        sl = slice(start, start + batch)
        ids = torch.from_numpy(variants[sl].astype(np.int64)).to(device)
        shape = ids.shape[:2]
        query = trainer.ordered.vectors(device_panel.books, ids.flatten(0, 1))
        coords = device_panel.xy[points.index[sl].to_numpy()].repeat_interleave(shape[1], dim=0)
        output.append(model.tasks[task](query, coords).mean(1).reshape(*shape, 2))
    return torch.cat(output)


def physical_q(variants, measured, books, payload, device):
    # Mβ consumes the same emitted theta estimate and fit-only phase normalization as the signed reader.
    count, states = variants.shape[:2]
    physical_theta = assignment.theta_predictions(
        variants[:, :, :2].reshape(-1, 2, 4, 15), payload["slope"], books, device,
    )
    truth = torch.as_tensor(measured.reshape(-1, 4, 15), device=device)
    beta, rms = payload["coefficient"], payload["scale"]
    return tuple((centered_coordinates(field[..., None], rms) @ beta).reshape(count, states)
                 for field in (truth, physical_theta))


def person_metrics(points, variants, nominal, q, calibrated):
    task = points.task.iloc[0]
    classes = trainer.ordered.TASKS[task]
    result = []
    labels = np.where(points.condition.eq(classes[1]), 1, -1)
    nominal_margin = nominal[..., 1] - nominal[..., 0]
    staged = None if calibrated is None else nominal_margin / calibrated + q[1]
    for i, name in enumerate(variants):
        columns = dict(
            nominal_margin=nominal_margin[:, i].cpu().numpy(),
            nominal_delta=(nominal_margin[:, i] - nominal_margin[:, 0]).cpu().numpy(),
            nominal_switched=(nominal[:, i].argmax(-1) != nominal[:, 0].argmax(-1)).cpu().numpy(),
            nominal_logit_0=nominal[:, i, 0].cpu().numpy(), nominal_logit_1=nominal[:, i, 1].cpu().numpy(),
        )
        if q is not None:
            for j, role in enumerate(("measured", "hard")):
                values = q[j]
                columns[f"q_{role}"] = values[:, i].cpu().numpy()
                columns[f"q_{role}_delta"] = (values[:, i] - values[:, 0]).cpu().numpy()
            columns.update(
                calibrated_margin=staged[:, i].cpu().numpy(),
                calibrated_delta=(staged[:, i] - staged[:, 0]).cpu().numpy(),
                calibrated_switched=((staged[:, i] > 0) != (staged[:, 0] > 0)).cpu().numpy(),
            )
        result.append(points.assign(variant=name, truth=labels, **columns))
    return pd.concat(result, ignore_index=True)


def summarize(events):
    groups = ["task", *trainer.full.PERSON, "arm", "seed", "variant"]
    observations = []
    for person, part in events.groupby(groups, sort=True):
        identity = dict(zip(groups, person, strict=True))
        meta = part.sort_values("id").reset_index(drop=True)
        # Preserve the true natural condition as every pulse's label.
        logits = torch.as_tensor(meta[["nominal_logit_0", "nominal_logit_1"]].to_numpy())
        scores = trainer.full.curve_person_rows(logits, meta, trainer.ordered.TASKS[identity["task"]])
        row = dict(natural_ba=scores[0]["ba"], natural_nll=scores[0]["nll"],
                   natural_macro_f1=scores[0]["macro_f1"], trials=scores[0]["events"])
        changes = ["nominal_delta", "nominal_switched"]
        if "q_hard_delta" in meta and np.isfinite(meta.q_hard_delta).all():
            meta["q_error_sq"] = (meta.q_hard_delta - meta.q_measured_delta) ** 2
            phase = torch.as_tensor(meta.calibrated_margin.to_numpy())
            staged = trainer.full.curve_person_rows(
                torch.stack((torch.zeros_like(phase), phase), dim=1), meta,
                trainer.ordered.TASKS[identity["task"]],
            )[0]
            row.update(calibrated_ba=staged["ba"], calibrated_nll=staged["nll"],
                       calibrated_macro_f1=staged["macro_f1"])
            meta["q_sign_match"] = np.sign(meta.q_hard_delta) == np.sign(meta.q_measured_delta)
            changes.extend(("q_hard_delta", "q_measured_delta", "calibrated_delta", "calibrated_switched",
                            "q_error_sq", "q_sign_match"))
        for name in changes:
            row[name] = float(meta.groupby("condition")[name].mean().mean())
            if name.endswith("_delta"):
                row[f"absolute_{name}"] = float(meta.assign(magnitude=meta[name].abs()).groupby("condition").magnitude.mean().mean())
        observations.append(dict(**identity, **row))
    return pd.DataFrame(observations)


def paired_intervals(people):
    keys = ["task", *trainer.full.PERSON, "arm", "variant"]
    sample = people.groupby(keys).mean(numeric_only=True)
    metrics = ["nominal_delta", "absolute_nominal_delta", "nominal_switched", "q_error_sq",
               "absolute_q_hard_delta", "absolute_q_measured_delta", "q_sign_match",
               "calibrated_delta", "absolute_calibrated_delta", "calibrated_switched"]
    support = [name for name in metrics if name in sample.columns]
    results = []
    for dose in physical.DOSES:
        frequency = [sample.xs(f"{value}Hz_{dose:g}uV", level="variant") for value in physical.FREQUENCY]
        for ref in (arm for arm in ARMS if arm != "theta"):
            diff = [(grid.xs("theta", level="arm") - grid.xs(ref, level="arm"))[support]
                    for grid in frequency]
            for label, values in zip(("6Hz", "10Hz", "6Hz minus 10Hz"),
                                     (*diff, diff[0] - diff[1]), strict=True):
                for task, view in values.groupby(level="task"):
                    scored = view.dropna(axis="columns")
                    results.append(physical.pulses.participant_intervals(scored).assign(
                        comparison=ref, dose_uV=dose, contrast=label))
    return pd.concat(results, ignore_index=True)


def run(parent, device, batch):
    started = time.monotonic()
    panel = assignment.training_panel(parent)
    plan, words, measured, variants, source, version = read_perturbation(parent, panel)
    seeds = (1201, 1217) if parent == "original" else (1201,)
    out = physical.OUT / parent / "task_readout"
    records, lineage, q_availability = [], {}, {}
    with owner_lock(out):
        if (out / "summary.json").exists():
            raise FileExistsError("the completed same-grid input replay is retained")
        for fold in range(3):
            proof = next(record for record in source["folds"] if record["fold"] == fold)
            cohorts = {
                task: trainer.full.person_folds(panel[0].loc[panel[0].task.eq(task)], 3)[fold][1]
                for task in assignment.TASKS
            }
            for i, arm in enumerate(ARMS):
                grid = signed_grid(panel, parent, fold, arm, proof)
                runtime = trainer.DevicePanel(grid, device)
                for seed in seeds:
                    name = f"{fold}/{arm}/{seed}"
                    model, fit, archive, digest = reader_state(grid, parent, fold, arm, seed, device)
                    offset, staged_history, offset_sha = staged_offset(
                        parent, fold, seed, arm, grid[4]["exact_assignment_grid"], fit, device,
                    )
                    lineage[name] = dict(fit_sha256=digest, offset_sha256=offset_sha)
                    q_availability[name] = offset is not None
                    for task, held in cohorts.items():
                        subset = plan.fold.eq(fold) & plan.task.eq(task)
                        trial = plan.loc[subset]
                        if not set(trial.index).issubset(held.index):
                            raise ValueError("a scored event was not held from its same-grid reader")
                        truth = archive.loc[trial.id, ["logit_0", "logit_1"]].to_numpy()
                        signed = grid[1][trial.index.to_numpy(), None, :, :, :]
                        ordinary = predict(task, model, runtime, trial, signed, batch)[:, 0]
                        np.testing.assert_allclose(ordinary.cpu(), truth, rtol=5e-5, atol=1.5e-5)
                        inputs = words[subset, :, i]
                        raw = predict(task, model, runtime, trial, inputs, batch)
                        q_result, temperature = None, None
                        if task == "wg" and offset is not None:
                            q_result = physical_q(inputs, measured[subset], grid[3][0], offset, device)
                            temperature = offset["temperature"]
                            _, ordinary_q = physical_q(signed, measured[subset, :1], grid[3][0], offset, device)
                            expected = staged_history.loc[trial.id, ["logit_0", "logit_1"]].to_numpy()
                            calibrated = (ordinary[:, 1] - ordinary[:, 0]) / temperature + ordinary_q[:, 0]
                            np.testing.assert_allclose(calibrated.cpu(), expected[:, 1] - expected[:, 0],
                                                       rtol=5e-5, atol=1.5e-5)
                        evidence = person_metrics(trial, variants, raw, q_result, temperature)
                        exact_sham = np.all(inputs[:, 0] == signed[:, 0], axis=(1, 2, 3))
                        evidence = evidence.assign(arm=arm, seed=seed, fold=fold,
                                                   sham_equals_archived_words=np.tile(exact_sham, len(variants)))
                        records.append(evidence)
        events = pd.concat(records, ignore_index=True)
        people = summarize(events)
        metrics = people.drop(columns=["fold"], errors="ignore").groupby(
            ["task", "arm", "seed", "variant"], as_index=False,
        ).mean(numeric_only=True)
        files = {"events.csv.gz": events, "people.csv": people, "scores.csv": metrics,
                 "paired_intervals.csv": paired_intervals(people)}
        for filename, table in files.items():
            trainer.full.csv_atomic(table, out / filename)
        trainer.full.json_atomic(out / "summary.json", dict(
            status="completed", parent=parent, scope=source["scope"], train_input_sha256=version,
            model_lineage=lineage, reader_epoch=EPOCH, reader_seeds=seeds,
            compatible_exact_grid_theta_q=q_availability, staged_theta_task="wg",
            intervention_label="native frequency additions paired with the same originally recorded condition",
            protocol_sha256=file_sha256(physical.CONFIG), implementation_sha256=file_sha256(Path(__file__)),
            files={name: file_sha256(out / name) for name in files},
            seconds=time.monotonic()-started, invocation=os.environ.get("INVOCATION_ID"),
        ))
    print(out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=physical.PARENTS, default="original")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("positive batch size required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.parent, torch.device(args.device), args.batch)


if __name__ == "__main__":
    main()
