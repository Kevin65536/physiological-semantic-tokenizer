"""Replay one frozen shared-theta decision on the exact four native integer streams."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import fit_four_stream_constrained_theta_deployment as secondary
import fit_four_stream_shared_theta_deployment as fit
import fit_four_stream_shared_theta_ma_calibration as ma_calibration
import score_four_stream_dynamics as evaluation
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256

ROOT, RUN, TASK = fit.ROOT, fit.RUN, fit.TASK
trainer, rank, r8 = fit.trainer, fit.rank, fit.r8
OUT = fit.OUT / "confirmation"
ARMS = {"historical": None} | {name: name for name in (*fit.r10.ARMS, *secondary.GRIDS)}
MODES = ("learned", "target_shuffled", "time_shuffled")


class CalibratedThetaDecision(fit.forward.ThetaDecision):
    """Use independently fitted MA probability calibration without a physiological MA residual."""

    def __init__(self, ordinary, books, offset, wg_temperature, ma_temperature):
        super().__init__(ordinary, books, offset, wg_temperature)
        self.register_buffer("ma_temperature", torch.as_tensor(ma_temperature, dtype=torch.float64))

    def forward(self, task, words, geometry):
        logits = super().forward(task, words, geometry)
        if task == ma_calibration.TASK:
            return logits / self.ma_temperature.to(logits)
        return logits


def bundle_folder(parent, seed, grid=None):
    if grid in secondary.GRIDS:
        return secondary.folder(parent, seed)
    if parent == "independent" and seed == 1217:
        return fit.OUT / "independent_1217"
    return fit.OUT / parent


def retained_raw(parent, seed, width):
    folder = evaluation.prior.fit_path(parent, "candidate", {8: "baseline", 32: "wide"}[width], seed, "complete")
    core = evaluation.prior.read_json(folder / "fit.json")
    params = folder / "model.pt"
    if (core["status"] != "completed" or core["epochs"] != 8
            or core["checkpoint_sha256"] != file_sha256(params)):
        raise ValueError("the retained complete historical reader changed")
    return folder, core


def complete_proof(parent, seed, grid, width=8):
    from fit_four_stream_assignment_full_reader import complete_fit_proof

    arm = f"historical_baseline{width}"
    if grid in secondary.GRIDS:
        return complete_fit_proof(parent, arm, seed, ARMS[grid], grid_family="constrained")
    if grid in fit.r10.ARMS or (parent == "independent" and seed == 1217):
        return complete_fit_proof(parent, arm, seed, ARMS[grid])
    folder, proof = retained_raw(parent, seed, width)
    # Full historical weights and dictionaries are immutable v4 references.
    return dict(training_fit=str((folder / "fit.json").relative_to(ROOT)),
                training_fit_sha256=file_sha256(folder / "fit.json"),
                training_checkpoint_sha256=proof["checkpoint_sha256"])


def public_binding(parent, seed, grid, mode):
    is_secondary = grid in secondary.GRIDS
    cfg = secondary.contract() if is_secondary else fit.contract()[0]
    approved = ma_calibration.contract()["parents"]
    if (parent not in approved or seed not in approved[parent] or grid not in ARMS or mode not in MODES):
        raise ValueError("invalid selected parent, reader initialization, integer grid or matched teacher")
    where = bundle_folder(parent, seed, grid)
    summary = where / "summary.json"
    values = evaluation.prior.read_json(summary)
    batch = where / "theta_head.pt"
    check_sources = ["config_sha256", "fit_source_sha256", "forward_sha256"]
    signed = secondary.identities() if is_secondary else fit.identities()
    if (values["status"] != "prepared_train_only" or values["scope"] != cfg["scope"]
            or values["parent"] != parent or values["epoch"] != cfg["epoch"]
            or values["model_family"] != cfg["family"]
            or str(seed) not in values["seed_grid_options"]
            or any(values["implementation"][key] != signed[key] for key in check_sources)
            or values["theta_head_sha256"] != file_sha256(batch)):
        raise ValueError("the all-train theta map and calibration receipt changed")
    if not is_secondary and parent == "independent" and seed == 1217:
        repeat = values["repeat"]
        if (repeat["seed"] != seed or repeat["source_sha256"] != file_sha256(ma_calibration.repeat.__file__)
                or repeat["config_sha256"] != file_sha256(ma_calibration.repeat.CONFIG)):
            raise ValueError("the independent repeat needs its signed new reader calibration")
    inputs = values["exact_training_input"][grid]
    reader = complete_proof(parent, seed, grid)
    if reader.get("training_tokenizer_sha256", inputs["tokenizer_sha256"]) != inputs["tokenizer_sha256"]:
        raise ValueError("the fitted θ and complete ordinary base use different hard inputs")
    from score_four_stream_theta_assignment_public import sources

    ma = (dict(receipt_sha256=file_sha256(summary), temperature=values["ma_calibrations"][grid]["temperature"])
          if is_secondary else ma_calibration.resolve(parent, seed, grid))
    return dict(
        parent=parent, seed=seed, epoch=cfg["epoch"], family=cfg["family"], grid=grid, mode=mode,
        training_fit=reader, full_theta_fit_sha256=file_sha256(summary), checkpoint_sha256=file_sha256(batch),
        input_code_identity=inputs, provider_fit_sha256=values["proof"]["proof_of_full_grids_sha256"],
        ma_calibration=ma,
        config_sha256=signed["config_sha256"], forward_sha256=signed["forward_sha256"],
        scorer_sha256=file_sha256(__file__), evaluation_sha256=file_sha256(evaluation.__file__),
        input_provider=sources(),
    )


def frozen_job(name):
    freeze = RUN / "final_freeze.json"
    plan = evaluation.prior.read_json(freeze)
    if (not re.fullmatch(r"[A-Za-z0-9_-]+", name)
            or plan.get("trainer_sha256") != file_sha256(trainer.__file__)
            or plan.get("base_config_sha256") != file_sha256(trainer.CONFIG)):
        raise ValueError("invalid frozen shared theta job or ordinary trainer")
    rows = [job for job in plan.get("theta_jobs", ()) if job["name"] == name]
    if len(rows) != 1:
        raise ValueError("public score requires the exact existing frozen shared θ job")
    job = rows[0]
    expected = public_binding(job["parent"], job["seed"], job["grid"], job["mode"])
    if any(job.get(key) != value for key, value in expected.items()):
        raise ValueError("final freeze must bind the trained model, input policy and scorer")
    return job, plan, file_sha256(freeze)


def verify_train_grid(panel, training_identity, parent, grid):
    from score_four_stream_theta_assignment_full import task_digests

    ledger, words, _, _, active = panel
    if ledger.id.duplicated().any() or not ledger.split.isin(["train", "validation"]).all():
        raise ValueError("the final input panel has a different public split")
    trained = ledger.split.eq("train")
    actual = task_digests(words[trained], ledger.loc[trained])
    if grid != "historical" and actual != training_identity["task_hard_ids"]:
        raise ValueError("the complete reader is evaluated under another all-train assignment policy")
    historical = training_identity.get("source", training_identity)
    native = active.get("source", active)
    if (native["dictionaries"] != historical["dictionaries"]
            or native["tokenizer_sha256"] != historical["tokenizer_sha256"]):
        raise ValueError("public native dictionaries differ from the full fitted parent")
    if grid != "historical" and active["intervention"] != grid:
        raise ValueError("the frozen forward expects the exact selected integer assignment")
    if not all(task in actual for task in trainer.TASKS):
        raise ValueError(f"{parent} must provide the two exact trained tasks")


def ordinary_model(parent, seed, grid, device, *, width=8):
    from fit_four_stream_assignment_full_reader import load_fit

    if grid in secondary.GRIDS:
        model, _ = load_fit(parent, f"historical_baseline{width}", seed, ARMS[grid], device=device,
                            grid_family="constrained")
    elif grid in fit.r10.ARMS or (parent == "independent" and seed == 1217):
        model, _ = load_fit(parent, f"historical_baseline{width}", seed, ARMS[grid], device=device)
    else:
        folder, proof = retained_raw(parent, seed, width)
        state = trainer.full.load_local_fit(folder / "model.pt")
        if state["identity"] != proof["identity"] or state["epoch"] != 8:
            raise ValueError("v4 complete weights differ from the registered historical reader")
        model = trainer.make_model(trainer.contract()[2], trainer.resolve_design(dict(width=width)), seed).to(device)
        trainer.restore_weights(model, state)
    if model.physical is not None or model.temporal is not None or model.coordination is not None:
        raise ValueError("shared theta must wrap the exact historical ordinary task graph")
    return model


def open_model(job, panel, device):
    seed, grid, parent = job["seed"], job["grid"], job["parent"]
    expected = public_binding(parent, seed, grid, job["mode"])
    if any(job.get(key) != value for key, value in expected.items()):
        raise ValueError("different complete reader, fitted scalar, or training input grid")
    verify_train_grid(panel, job["input_code_identity"], parent, grid)
    source = bundle_folder(parent, seed, grid) / "theta_head.pt"
    packed = torch.load(source, weights_only=True, map_location=device)
    if packed["train_code_identity"][grid] != job["input_code_identity"]:
        raise ValueError("restoring learned theta on a different hard input policy")
    options = packed["scoring"][seed][grid]
    mode = "true" if job["mode"] == "learned" else job["mode"]
    graph = trainer.DevicePanel(panel, device)
    base = ordinary_model(parent, seed, grid, device)
    module = CalibratedThetaDecision(base, graph.books, fit.build_offset(packed, graph, seed, grid, mode),
                                     options["temperature"], job["ma_calibration"]["temperature"]).to(device).eval()
    return module, graph, packed


def score_heads(head, runtime, support, module=None, temperature=1.):
    results = {"selected": [], "same_raw8": [], "same_calibrated8": [], "same_unit": [], "same_order_lesion": []}
    unit_route = None
    if module is not None:
        if float(module.temperature) != temperature:
            raise ValueError("the replay must use the exact restored WG temperature")
        unit_route = fit.forward.SharedThetaOffset(module.offset.lookup, module.offset.scale,
                                                   module.offset.coefficients, 1.).to(runtime.device)
    for task in trainer.TASKS:
        points = support.loc[support.task.eq(task)]
        if points.empty:
            raise ValueError("the frozen public grid omits an admitted task")
        outputs = {name: [] for name in results}
        indices = points.index.to_numpy()
        for lo in range(0, len(points), 32):
            batch = indices[lo:lo + 32]
            words, xy = runtime.ids[batch], runtime.xy[batch]
            if module is None:
                values = trainer.ordered.vectors(runtime.books, words)
                ordinary = head.tasks[task](values, xy)
                calibrated = ordinary
                active = ordered = unit = ordinary
            else:
                ordinary, _ = module.nominal(task, words, xy)
                active = module(task, words, xy)
                if task == TASK:
                    calibrated = ordinary / module.temperature.to(ordinary)
                    pred = module.offset.margin(words)
                    order = module.offset.margin(words, kind="order_shuffled")
                    amplitude = fit.r10.EEGMarginOffset.offset_heads(calibrated, pred)
                    torch.testing.assert_close(active, amplitude, rtol=0, atol=0)
                    torch.testing.assert_close(active[:, 1], calibrated[:, 1], rtol=0, atol=0)
                    torch.testing.assert_close(module.offset.margin(words, kind="mean_only"),
                                               torch.zeros_like(pred), rtol=0, atol=0)
                    ordered = fit.r10.EEGMarginOffset.offset_heads(calibrated, order)
                    unit = fit.r10.EEGMarginOffset.offset_heads(calibrated, unit_route.margin(words))
                else:
                    calibrated = ordinary / module.ma_temperature.to(ordinary)
                    torch.testing.assert_close(active, calibrated, rtol=0, atol=0)
                    torch.testing.assert_close(active.argmax(dim=-1), ordinary.argmax(dim=-1), rtol=0, atol=0)
                    ordered = unit = calibrated
            for method, values in zip(results, (active, ordinary, calibrated, unit, ordered), strict=True):
                outputs[method].append(values.cpu())
        for label, blocks in outputs.items():
            results[label].extend(trainer.decision.prediction_rows(torch.cat(blocks), points, task))
    return {name: pd.concat(values, ignore_index=True) for name, values in results.items()}


def historical_references(plan, parent, seed, base_panel, points, support, device):
    from train_fixed_span_reader import PARENT as ledger_root

    ordinary = [job for job in plan["ordinary_reference_jobs"] if job["parent"] == parent and job["seed"] == seed]
    if sorted(job["width"] for job in ordinary) != [8, 32]:
        raise ValueError("the freeze requires both absolute historical reader widths and their proper-score controls")
    result, proofs = [], {}
    runtime = trainer.DevicePanel(base_panel, device)
    for width in (8, 32):
        job, = [row for row in ordinary if row["width"] == width]
        expected = complete_proof(parent, seed, "historical", width)
        if job["training_fit"] != expected or job["arm"] != f"historical_baseline{width}" or job["epoch"] != 8:
            raise ValueError("frozen historical baseline uses another complete task reader")
        model = ordinary_model(parent, seed, "historical", device, width=width)
        raw = score_heads(model, runtime, points)["selected"]
        metrics, trusted = evaluation.score_snapshot(raw, support, "validation")
        role = f"historical_{width}d_repeat" if parent == "independent" and seed == 1217 else f"v4_{width}d"
        result.append(metrics.loc[metrics.output.eq("fused")].assign(reference=role, reference_lineage=role))
        temperatures, calibration = evaluation.calibration_temperatures(RUN, job, file_sha256(ledger_root / "events.csv"),
                                                                        {"identity": {"panel": base_panel[-1]}})
        for task, temperature in temperatures.items():
            frame = trusted.loc[trusted.task.eq(task) & trusted.output.eq("fused")]
            values = evaluation.temperature_rows(frame, temperature)
            expected = support.loc[support.task.eq(task), evaluation.downstream.EVENT_COLUMNS]
            person, _ = evaluation.prior.score_variant(values, expected, task)
            result.append(person.assign(task=task, reference=f"historical_{width}d_calibrated",
                                        reference_lineage="train_person_oof_temperature"))
        proofs[width] = dict(training_fit=job["training_fit"], calibration_sha256=calibration, temperature=temperatures)
    return pd.concat(result, ignore_index=True), proofs


def checked_reference(parent, grid, panel, support, plan_sha256):
    output = OUT / "ordered_reference" / parent / grid
    summary = output / "summary.json"
    bound = dict(tokenizer_sha256=panel[-1]["tokenizer_sha256"], task_hard_ids=panel[-1]["task_hard_ids"],
                 final_freeze_sha256=plan_sha256)
    with owner_lock(output):
        if summary.exists():
            record = evaluation.prior.read_json(summary)
            if (record["status"] != "completed" or record["identity"] != bound
                    or any(file_sha256(output / name) != sha for name, sha in record["files"].items())):
                raise ValueError("the ordered ridge reference did not score the exact retained full grid")
            people, rows = [pd.read_csv(output / name, dtype=evaluation.DTYPES)
                            for name in ("people.csv", "predictions.csv.gz")]
            return people, rows, record["provenance"]
        (people, rows, tuning), details = evaluation.ordered_grid_reference(panel, support)
        files = {"people.csv": people, "predictions.csv.gz": rows, "tuning.csv": tuning}
        for name, table in files.items():
            trainer.full.csv_atomic(table, output / name)
        trainer.full.json_atomic(summary, dict(status="completed", identity=bound, provenance=details,
                                               files={name: file_sha256(output / name) for name in files}))
    return people, rows, details


@torch.inference_mode()
def score_pair(name, device, load_panel):
    """The one existing final freeze is checked before the signed panel provider opens public data."""
    job, plan, sha = frozen_job(name)
    parent, seed, grid = job["parent"], job["seed"], job["grid"]
    output = OUT / name
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("retain the already completed public score")
        base_panel, panel, input_proof, fresh_words = load_panel(job, plan, sha, device)
        model, runtime, frozen = open_model(job, panel, device)
        validator, _, _ = open_model(job, panel, device)
        ledger = panel[0]
        points = ledger.loc[ledger.split.eq("validation") & ledger.task.isin(trainer.TASKS)]
        support = evaluation.downstream.validation_support(ledger)
        t = frozen["scoring"][seed][grid]["temperature"]
        outcomes = score_heads(model.ordinary, runtime, points, model, t)
        replay = score_heads(validator.ordinary, runtime, points, validator, t)
        pd.testing.assert_frame_equal(outcomes["selected"], replay["selected"], check_exact=True)
        fresh_panel = (panel[0], fresh_words, *panel[2:])
        raw_runtime = trainer.DevicePanel(fresh_panel, device)
        outcomes["normal_raw_encoder"] = score_heads(model.ordinary, raw_runtime, points, model, t)["selected"]
        people, predictions = [], []
        for method, rows in outcomes.items():
            person, checked = evaluation.score_snapshot(rows, support, "validation")
            people.append(person.assign(method=method))
            predictions.append(checked.assign(method=method))
        prior_controls, _, prior_proof = evaluation.reference_data(parent, support)
        references = prior_controls.loc[(prior_controls.reference_seed.isin([0, seed]))
                                        & prior_controls.role.eq("candidate")].copy()
        references.loc[references.reference.eq("hard_id_fusion__full"), "reference"] = "prior_hard_id_fusion__full"
        absolute, historical = historical_references(plan, parent, seed, base_panel, points, support, device)
        raw_archive = references.loc[references.reference.isin(["v4_8d", "v4_32d"])]
        for name, original in raw_archive.groupby("reference"):
            keys = ["task", *evaluation.PERSON]
            fields = ["ba", "macro_f1"]
            restored = absolute.loc[absolute.reference.eq(name)].set_index(keys).sort_index()
            pd.testing.assert_frame_equal(restored[fields], original.set_index(keys).sort_index()[fields],
                                          check_exact=False, atol=1e-10, rtol=1e-10)
        absolute = absolute.loc[~absolute.reference.isin(raw_archive.reference.unique())]
        exact, exact_rows, exact_proof = checked_reference(parent, grid, panel, support, sha)
        reference_tables = [references, absolute, exact]
        calibrated_proof = None
        if "ordered_calibration" in plan:
            proper, calibrated_proof = evaluation.calibrated_ridge_references(RUN, plan, parent, grid, support,
                                                                             exact_rows, exact_proof)
            reference_tables.append(proper)
        nominal = pd.concat(people, ignore_index=True)
        nearby = nominal.loc[nominal.output.eq("fused") & nominal.method.ne("selected")].rename(columns={"method": "reference"})
        comparisons = pd.concat([nearby, *reference_tables], ignore_index=True)
        paired, summary = [], []
        for task, data in nominal.loc[nominal.output.eq("fused") & nominal.method.eq("selected")].groupby("task"):
            for reference, reference_rows in comparisons.loc[comparisons.task.eq(task)].groupby("reference"):
                matched, report = evaluation.compare(data, reference_rows, evaluation.statistics_margins(), dict(
                    parent=parent, seed=seed, epoch=job["epoch"], arm=job["family"], task=task, grid=grid,
                    mode=job["mode"], variant=job["mode"], reference=reference,
                ))
                paired.append(matched)
                summary.append(report)
        all_scores = pd.concat(predictions, ignore_index=True)
        wrong = all_scores.loc[all_scores.method.eq("selected") & all_scores.prediction.ne(all_scores.condition)].copy()
        wrong["prob_predicted"] = np.where(wrong.prediction.eq("BL"), 1 - wrong.prob_active, wrong.prob_active)
        reports = {"people.csv": nominal, "predictions.csv.gz": all_scores, "contrasts.csv": pd.DataFrame(summary),
                   "paired_people.csv": pd.concat(paired, ignore_index=True), "misclassifications.csv": wrong}
        for filename, table in reports.items():
            trainer.full.csv_atomic(table, output / filename)
        stamp = {key: job[key] for key in ("parent", "seed", "epoch", "grid", "mode", "family")}
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", scope="exact frozen public development", key=stamp, final_freeze_sha256=sha,
            fit_receipt_sha256=job["full_theta_fit_sha256"], fitted_reader=job["training_fit"], input=input_proof,
            prior_references=prior_proof, ordered_reference=exact_proof, calibrated_references=calibrated_proof,
            historical_references=historical, ma_calibration=job["ma_calibration"],
            repeated_model_probabilities_exact=True,
            unchanged_ma_native_logits_exact=True, unchanged_ma_argmax_exact=True,
            files={name: file_sha256(output / name) for name in reports},
        ))
    return output


@torch.inference_mode()
def verify_training_forward(parent, seed, grid, mode, device):
    from score_four_stream_theta_assignment_full import load_full_assignment_panel

    original = fit.r10.assignment.training_panel(parent)
    if grid in secondary.GRIDS:
        from score_four_stream_theta_constrained_train import load_full_constrained_panel

        panel = load_full_constrained_panel(original, parent, grid)
    else:
        panel = load_full_assignment_panel(original, parent, grid) if grid != "historical" else original
    job = public_binding(parent, seed, grid, mode)
    model, graph, trained = open_model(job, panel, device)
    duplicate, _, _ = open_model(job, panel, device)
    chosen = panel[0].groupby("task", group_keys=False).head(8)
    temperature = trained["scoring"][seed][grid]["temperature"]
    first = score_heads(model.ordinary, graph, chosen, model, temperature)
    again = score_heads(duplicate.ordinary, graph, chosen, duplicate, temperature)
    pd.testing.assert_frame_equal(first["selected"], again["selected"], check_exact=True)
    np.testing.assert_array_equal(first["selected"].task.unique(), list(trainer.TASKS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "binding", "verify-train", "replay"))
    parser.add_argument("--parent", choices=("original", "independent"), default="original")
    parser.add_argument("--seed", type=int, choices=(1201, 1217), default=1201)
    parser.add_argument("--job")
    parser.add_argument("--grid", choices=tuple(ARMS), default="theta")
    parser.add_argument("--mode", choices=MODES, default="learned")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "synthetic":
        fit.synthetic()
    elif args.stage == "binding":
        import json
        print(json.dumps(public_binding(args.parent, args.seed, args.grid, args.mode), indent=2))
    elif args.stage == "verify-train":
        verify_training_forward(args.parent, args.seed, args.grid, args.mode, args.device)
        print("Frozen ordinary weights, raw integer inputs, shared θ offset and both logits match on train fixtures.")
    else:
        if not args.job:
            parser.error("replay requires the job name in the existing final freeze")
        from score_four_stream_theta_assignment_public import load_validation_panel

        print(score_pair(args.job, args.device, load_validation_panel), flush=True)


if __name__ == "__main__":
    main()
