"""Replay paired R10 pulse words through the frozen standalone R11 θ teacher and γ."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import score_four_stream_theta_assignment_e8_replay as e8
import score_four_stream_theta_perturbation_tasks as prior
import score_four_stream_theta_shared_teacher as shared
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_eeg_offset import EEGMarginOffset
from src.utils.io import file_sha256


trainer, physical, assignment, local = prior.trainer, prior.physical, prior.assignment, prior.local
ARMS = physical.ARMS


def teacher_release(parent, fold, device):
    path = shared.OUT / parent / "fit" / f"fold_{fold}"
    receipt = local.read(path / "summary.json")
    spec = shared.contract()
    if (receipt["status"] != "completed" or receipt["parent"] != parent or receipt["fold"] != fold
            or receipt["pilot"] or not receipt["restore_verified"] or receipt["scope"] != spec["scope"]
            or receipt["seeds"] != spec["parents"][parent] or receipt["config_sha256"] != file_sha256(shared.CONFIG)
            or any(file_sha256(path / name) != receipt["files"][name]
                   for name in ("shared_teacher.pt", "predictions.csv.gz", "q.csv.gz"))):
        raise ValueError("stage must use a registered exact R11 fold and parent")
    state = torch.load(path / "shared_teacher.pt", map_location=device, weights_only=True)
    if (state["scale"].shape != (4, 1) or state["slope"].shape != (4, 256)
            or set(state["weights"]) != set(shared.TEACHERS)
            or any(weight.shape != (60,) or not torch.isfinite(weight).all() for weight in state["weights"].values())):
        raise ValueError("R11 standalone teacher shape or fitted coefficients changed")
    archive = pd.read_csv(path / "predictions.csv.gz", dtype={"id": str}).set_index(["seed", "method", "task", "id"])
    q = pd.read_csv(path / "q.csv.gz", dtype={"id": str}).set_index(["arm", "id"])
    return state, archive, q, file_sha256(path / "summary.json")


def actual_heads(model, runtime, task, events, grid, batch):
    result = []
    for start in range(0, len(events), batch):
        sl = slice(start, start + batch)
        ids = torch.as_tensor(grid[sl].astype(np.int64), device=runtime.device)
        values = trainer.ordered.vectors(runtime.books, ids.flatten(0, 1))
        geometry = runtime.xy[events.index[sl].to_numpy()].repeat_interleave(ids.shape[1], dim=0)
        result.append(model.tasks[task](values, geometry).reshape(*ids.shape[:2], 2, 2))
    return torch.cat(result)


def physical_coordinates(grid, measured, runtime, state):
    candidates = grid.reshape(-1, 4, 4, 15)
    theta = assignment.theta_predictions(candidates[:, :2], state["slope"], runtime.books[0], runtime.device)
    def standardize(values):
        return shared.r10.centered_coordinates(values[..., None], state["scale"])

    estimated = standardize(theta)
    observed = standardize(torch.as_tensor(measured.reshape(-1, 4, 15), device=runtime.device))
    weights = state["weights"]
    shaped = grid.shape[:2]
    return {
        "measured": (observed @ weights["true"]).reshape(shaped),
        **{name: (estimated @ coefficient).reshape(shaped) for name, coefficient in weights.items()},
    }


def stepped_heads(heads, temperature, gain, q):
    """Call the shared reader's actual EEG-only offset and preserve the Hb head."""
    if temperature <= 0 or gain < 0 or not np.isfinite((temperature, gain)).all() or not torch.isfinite(q).all():
        raise ValueError("nonfinite or out-of-contract frozen R11 scale")
    nominal = heads / temperature
    offset = EEGMarginOffset.offset_heads(nominal.flatten(0, 1), (q * gain).flatten()).reshape(nominal.shape)
    torch.testing.assert_close(offset[..., 1, :], nominal[..., 1, :], rtol=0, atol=0)
    return nominal.mean(-2), offset.mean(-2)


def check_clean(points, task, heads, grid, state, layer, model_receipt, readers, q_archive, arm, seed, runtime):
    checkpoint = model_receipt["files"][f"model_epoch_{prior.EPOCH}.pt"]
    base = layer["base"]
    if (base["checkpoint_sha256"] != checkpoint or base["emitted"] != grid[4]["exact_assignment_grid"]
            or state["encoder_sha256"] != grid[4]["exact_assignment_grid"]["physical_encoder"]):
        raise ValueError("R11 γ did not train with this exact reader and θ grid")
    if task == shared.TASK:
        unperturbed_q = assignment.theta_predictions(
            grid[1][points.index.to_numpy(), :2], state["slope"], runtime.books[0], runtime.device,
        )
        unperturbed_q = shared.r10.centered_coordinates(unperturbed_q[..., None], state["scale"]) @ state["weights"]["true"]
        q = unperturbed_q[:, None]
        reference_q = q_archive.xs(arm, level="arm").loc[points.id, "q_hard"]
        np.testing.assert_allclose(q[:, 0].cpu(), reference_q.to_numpy(), rtol=5e-5, atol=1.5e-5)
        nominal, learned = stepped_heads(heads, layer["temperature"], layer["scalar"]["true"], q)
    else:
        nominal = learned = heads.mean(-2)
    for name, logits in (("zero", nominal[:, 0]), ("learned", learned[:, 0])):
        archived = readers.xs((seed, f"{arm}_{name}", task), level=("seed", "method", "task"))
        truth = archived.loc[points.id, ["logit_0", "logit_1"]].to_numpy()
        np.testing.assert_allclose(logits.cpu(), truth, rtol=5e-5, atol=1.5e-5)
    return q_archive.xs(arm, level="arm").loc[points.id, "q_measured"].to_numpy() if task == shared.TASK else None


def branch_controls(assigned):
    """Exclude fitted or test labels from fixed-reader S/O restorations."""
    leading = assigned["theta"].shape[:2]
    flat = {arm: values.reshape(-1, 4, 4, 15) for arm, values in assigned.items()}
    alternatives, _, _ = e8.variants(flat)
    return {key: values.reshape(*leading, 4, 4, 15) for key, values in alternatives.items()}


def event_rows(points, variants, nominal, actual, q, gain, label, seed, fold, exact):
    # Readout is actual signed two-class logits. "Truth" always means the recorded condition.
    measured, estimate = (None, None) if q is None else q
    margins = (nominal[..., 1] - nominal[..., 0], actual[..., 1] - actual[..., 0])
    scores = []
    for i, variant in enumerate(variants):
        fields = dict(
            nominal_logit_0=nominal[:, i, 0].cpu().numpy(), nominal_logit_1=nominal[:, i, 1].cpu().numpy(),
            nominal_margin=margins[0][:, i].cpu().numpy(),
            nominal_delta=(margins[0][:, i] - margins[0][:, 0]).cpu().numpy(),
            nominal_switched=(nominal[:, i].argmax(-1) != nominal[:, 0].argmax(-1)).cpu().numpy(),
            actual_logit_0=actual[:, i, 0].cpu().numpy(), actual_logit_1=actual[:, i, 1].cpu().numpy(),
            gamma=gain,
            calibrated_margin=margins[1][:, i].cpu().numpy(),
            calibrated_delta=(margins[1][:, i] - margins[1][:, 0]).cpu().numpy(),
            calibrated_switched=(actual[:, i].argmax(-1) != actual[:, 0].argmax(-1)).cpu().numpy(),
        )
        if q is not None:
            for value, name in ((measured, "measured"), (estimate, "hard")):
                change = (value[:, i] - value[:, 0]).cpu().numpy()
                fields.update({f"q_{name}": value[:, i].cpu().numpy(),
                               f"q_{name}_delta": change, f"gamma_{name}_delta": gain * change})
        scores.append(points.assign(arm=label, seed=seed, fold=fold, variant=variant,
                                    canonical_clean_cells_equal=exact, **fields))
    return pd.concat(scores, ignore_index=True)


def gamma_summary(events, people):
    candidates = events.dropna(subset=["gamma_hard_delta"])
    identity = ["task", *trainer.full.PERSON, "arm", "seed", "variant"]
    absolute = candidates.assign(
        absolute_gamma_hard_delta=candidates.gamma_hard_delta.abs(),
        absolute_gamma_measured_delta=candidates.gamma_measured_delta.abs(),
    )
    table = absolute.groupby([*identity, "condition"])[
        ["gamma", "absolute_gamma_hard_delta", "absolute_gamma_measured_delta"]
    ].mean().groupby(level=identity).mean().reset_index()
    result = people.merge(table, on=identity, how="left", validate="1:1")
    natural = ("natural_ba", "natural_nll", "calibrated_ba", "calibrated_nll")
    sham = result.loc[result.variant.eq("sham"), [*identity[:-1], *natural]]
    sham = sham.rename(columns={name: f"sham_{name}" for name in natural})
    result = result.merge(sham, on=identity[:-1], how="left", validate="m:1")
    for name in natural:
        result[f"{name}_change_from_sham"] = result[name] - result[f"sham_{name}"]
    return result


def contrasts(people):
    sample = people.groupby(["task", *trainer.full.PERSON, "arm", "variant"]).mean(numeric_only=True)
    pair = (
        *(("fit_theta", f"fit_{ref}") for ref in ("nearest", "shuffled", "matched")),
        *(("fixed_theta", f"fixed_{ref}") for ref in ("nearest", "shuffled", "matched", "restore_s", "restore_o",
                                                     "time_teacher", "zero_gamma")),
    )
    metrics = ["q_error_sq", "q_sign_match", "absolute_q_hard_delta", "absolute_gamma_hard_delta",
               "absolute_calibrated_delta", "calibrated_switched", "calibrated_ba_change_from_sham",
               "calibrated_nll_change_from_sham"]
    output = []
    for dose in physical.DOSES:
        grids = {freq: sample.xs(f"{freq}Hz_{dose:g}uV", level="variant") for freq in physical.FREQUENCY}
        for a, b in pair:
            view = {
                f"{k}Hz": (g.xs(a, level="arm") - g.xs(b, level="arm"))[metrics]
                for k, g in grids.items()
            }
            view["6Hz minus 10Hz"] = view["6Hz"] - view["10Hz"]
            for tag, selected in view.items():
                for task, part in selected.groupby(level="task"):
                    valid = part.dropna(axis="columns")
                    if len(valid.columns):
                        output.append(physical.pulses.participant_intervals(valid).assign(
                            comparison=f"{a} minus {b}", dose_uV=dose, contrast=tag,
                        ))
    return pd.concat(output, ignore_index=True)


@torch.inference_mode()
def run(parent, device, batch, pilot):
    begun = time.monotonic()
    spec = shared.contract()
    panel = assignment.training_panel(parent)
    plan, words, measured, variants, source, source_sha = prior.read_perturbation(parent, panel)
    output = physical.OUT / parent / ("shared_teacher_pilot" if pilot else "shared_teacher")
    evidence, streams = {}, []
    folds = [0] if pilot else spec["outer_folds"]
    seeds = spec["parents"][parent][:1] if pilot else spec["parents"][parent]
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("retain completed fixed teacher replay")
        for fold in folds:
            state, readers, q_archive, proof = teacher_release(parent, fold, device)
            identity = next(row for row in source["folds"] if row["fold"] == fold)
            grids = {arm: prior.signed_grid(panel, parent, fold, arm, identity) for arm in ARMS}
            cohorts = {
                task: trainer.full.person_folds(panel[0].loc[panel[0].task.eq(task)], 3)[fold][1]
                for task in assignment.TASKS
            }
            for seed in seeds:
                for arm in ARMS:
                    grid = grids[arm]
                    runtime = trainer.DevicePanel(grid, device)
                    model, fit, _, fit_sha = prior.reader_state(grid, parent, fold, arm, seed, device)
                    layer = state["grids"][seed][arm]
                    if layer["base"].get("fit_receipt_sha256") != fit_sha:
                        raise ValueError("R11 true γ has no matching signed ordinary reader receipt")
                    evidence[f"{fold}/{seed}/{arm}"] = dict(teacher_sha256=proof, reader_sha256=fit_sha)
                    for task, held in cohorts.items():
                        subset = plan.fold.eq(fold) & plan.task.eq(task)
                        selected = np.flatnonzero(subset)
                        if pilot:
                            selected = selected[:2]
                        points = plan.iloc[selected]
                        if not len(points) or not set(points.index).issubset(held.index):
                            raise ValueError("scores must use held training people")
                        raw_grid = grid[1][points.index.to_numpy(), None]
                        normal_heads = actual_heads(model, runtime, task, points, raw_grid, batch)
                        wanted_q = check_clean(points, task, normal_heads, grid, state, layer, fit, readers,
                                               q_archive, arm, seed, runtime)
                        assigned = {name: words[selected, :, i] for i, name in enumerate(ARMS)}
                        views = {f"fit_{arm}": (assigned[arm], raw_grid)}
                        if arm == "theta":
                            canonical = {name: value[1][points.index.to_numpy(), None]
                                         for name, value in grids.items()}
                            reference = branch_controls(canonical)
                            views.update({f"fixed_{name}": (value, reference[name])
                                          for name, value in branch_controls(assigned).items()})
                            if task == shared.TASK:
                                true_words = (assigned[arm], raw_grid)
                                views.update({"fixed_time_teacher": true_words, "fixed_zero_gamma": true_words})
                        for label, (inputs, archived_clean) in views.items():
                            cells = np.all(inputs[:, 0] == archived_clean[:, 0], axis=(1, 2, 3))
                            heads = actual_heads(model, runtime, task, points, inputs, batch)
                            q, gain = None, 0.
                            if task == shared.TASK:
                                projection = physical_coordinates(inputs, measured[selected], runtime, state)
                                np.testing.assert_allclose(projection["measured"][:, 0].cpu(), wanted_q,
                                                           rtol=7e-5, atol=2.5e-5)
                                teacher = "time_shuffled" if label == "fixed_time_teacher" else "true"
                                gain = 0. if label == "fixed_zero_gamma" else layer["scalar"][teacher]
                                q = (projection["measured"], projection[teacher])
                                nominal, actual = stepped_heads(heads, layer["temperature"], gain, q[1])
                            else:
                                nominal = actual = heads.mean(-2)
                            streams.append(event_rows(points, variants, nominal, actual, q, gain, label, seed, fold, cells))
        observations = pd.concat(streams, ignore_index=True)
        tables = {"events.csv.gz": observations}
        if not pilot:
            people = gamma_summary(observations, prior.summarize(observations))
            scores = people.groupby(["task", "arm", "seed", "variant"], as_index=False).mean(numeric_only=True)
            tables.update({"people.csv": people, "scores.csv": scores, "paired_intervals.csv": contrasts(people)})
        for name, table in tables.items():
            trainer.full.csv_atomic(table, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", scope=spec["scope"], parent=parent, pilot=pilot, folds=folds, seeds=seeds,
            paired_input_sha256=source_sha, exact_model_fits=evidence, checked_archived_logits=True,
            final_formula="WG actual EEG-only offset from frozen γq after dividing both heads by signed temperature",
            measured_q_coordinate="preprocessed measured θ, centered across the whole native event and divided by fit-person RMS",
            comparison="each exact trained model and controls crossing word grids into a fixed theta reader and γ",
            event_labels="original recorded condition",
            protocol_sha256=file_sha256(physical.CONFIG), teacher_config_sha256=file_sha256(shared.CONFIG),
            implementation_sha256=file_sha256(Path(__file__)), seconds=time.monotonic()-begun,
            invocation=os.environ.get("INVOCATION_ID"), files={name: file_sha256(output / name) for name in tables},
        ))
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=physical.PARENTS, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", default=12, type=int)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("positive batch size required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.parent, torch.device(args.device), args.batch, args.pilot)


if __name__ == "__main__":
    main()
