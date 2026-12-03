"""Prepare and replay a separately frozen WG-only theta residual from the four hard streams."""

import argparse
import re

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_centered_eeg_offset as r9
import score_four_stream_dynamics as evaluation
import score_four_stream_eeg_offset as r8
import score_four_stream_eeg_slots as slots
import score_four_stream_rank_skip as rank
import train_four_stream_dynamics as trainer
from fit_four_stream_eeg_slot_scoped import bound_training_bands
from probe_four_stream_dynamics import verify_logits
from run_dual_component_tokenizer import owner_lock
from score_four_stream_task_conditional_pool import independent_assets
from src.foundation import four_stream_theta_deployment as deployment
from src.foundation.four_stream_centered_eeg_offset import CenteredEEGMarginOffset, centered_coordinates, centered_scale
from src.foundation.four_stream_eeg_offset import EEGMarginOffset, balanced_offset_fit
from src.utils.io import file_sha256


ROOT, RUN = trainer.ROOT, trainer.RUN
CONFIG = r9.CONFIG.with_name("four_stream_theta_deployment_v1.yaml")
OUT = RUN / "theta_deployment"
TASK = "wg"
FAMILIES = ("theta_absolute", "theta_centered", "theta_teacher")
MODES = ("raw", "calibrated")
CODE_FIELDS = ("tokenizer_sha256", "dictionaries", "task_hard_ids")


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    if (ROOT / spec["output"] != OUT or tuple(spec["families"]) != FAMILIES or spec["epochs"] != [2, 8]
            or spec["scope"] != dict(fit_splits=["train"], replay_splits=["validation"], test="forbidden", protected="forbidden")):
        raise ValueError("unexpected theta preparation and frozen public scope")
    return spec


def implementations():
    return dict(
        config_sha256=file_sha256(CONFIG), scorer_sha256=file_sha256(__file__),
        forward_sha256=file_sha256(deployment.__file__),
        centered_map_class_sha256=file_sha256(ROOT / "src/foundation/four_stream_centered_eeg_offset.py"),
        offset_class_sha256=file_sha256(ROOT / "src/foundation/four_stream_eeg_offset.py"),
        slot_map_class_sha256=file_sha256(ROOT / "src/foundation/four_stream_eeg_slots.py"),
    )


def choice(parent, seed, epoch, family, mode):
    if (parent not in ("original", "independent") or seed not in (1201, 1217) or epoch not in (2, 8)
            or family not in FAMILIES or mode not in MODES
            or (parent == "independent" and (epoch != 8 or seed != 1201 or family == "theta_absolute"))):
        raise ValueError("preparation requires a signed original or corrected independent experiment cell")
    return dict(parent=parent, seed=seed, epoch=epoch, family=family, mode=mode)


def fit_folder(key):
    return OUT / "fits" / key["parent"] / key["family"] / f"seed_{key['seed']}" / f"e{key['epoch']}" / key["mode"]


def code_identity(identity):
    return {name: identity[name] for name in CODE_FIELDS}


def restore_offset(width, family, payload, device):
    maker = EEGMarginOffset if family == "theta_absolute" else CenteredEEGMarginOffset
    model = maker(width, (TASK,), "eeg_theta_slots").to(device)
    current = dict(model.named_buffers())
    if set(current) != set(payload):
        raise ValueError("the compact offset omits a measured map or coefficient buffer")
    with torch.no_grad():
        for name, value in current.items():
            if value.shape != payload[name].shape:
                raise ValueError("the signed theta buffer has altered geometry")
            value.copy_(payload[name])
    return model.eval()


def ordinary_held(parent, seed, epoch, fold, identity):
    scope = r9.contract()[0]["scope"]
    if parent == "original":
        home = r9.OUT / f"e{epoch}" / f"seed_{seed}" / f"fold_{fold}"
        state_name = "centered_eeg_offset.pt"
        receipt = trainer.decision.a5.read(home / "summary.json")
        if (receipt["pilot"] or receipt["seed"] != seed or receipt["epoch"] != epoch or receipt["fold"] != fold
                or receipt["scope"] != scope or receipt["nominal"]["baseline8"]["checkpoint_sha256"] is None):
            raise ValueError("original ordinary theta OOF is outside its signed fold")
        method = "baseline8"
    else:
        home = r9.OUT / "independent"
        state_name = "offsets.pt"
        receipt = trainer.decision.a5.read(home / "summary.json")
        if receipt["scope"] != scope or receipt["parent"] != parent or receipt["measured"]["tokenizer_sha256"] != identity["tokenizer_sha256"]:
            raise ValueError("independent theta OOF is outside the corrected parent")
        method = "baseline8_raw"
    for name in ("predictions.csv.gz", state_name):
        if file_sha256(home / name) != receipt["files"][name]:
            raise ValueError("sealed theta ordinary logits or its fold map changed")
    rows = pd.read_csv(home / "predictions.csv.gz", dtype=evaluation.DTYPES)
    selected = rows.loc[rows.task.eq(TASK) & rows.method.eq(method)]
    if parent == "original":
        selected = selected.loc[selected["mode"].eq("raw")]
    path = home / state_name
    return selected, path, dict(
        receipt_sha256=file_sha256(home / "summary.json"), predictions_sha256=receipt["files"]["predictions.csv.gz"],
        checkpoint_sha256=receipt["files"][state_name], scope=scope,
    )


def fitting_support(panel, bands, device, key):
    runtime = trainer.DevicePanel(panel, device)
    _, _, _, books, identity = panel
    code_width = books[0][0].shape[-1]
    task_points = panel[0].loc[panel[0].task.eq(TASK)]
    rounds = trainer.full.person_folds(task_points, 3)
    signatures, offsets, inputs = [], [], []
    feature_family = key["family"]
    for fold, (fit, held) in enumerate(rounds):
        output, checkpoint, proof = ordinary_held(key["parent"], key["seed"], key["epoch"], fold, identity)
        selected = output.loc[output.id.isin(held.id)].set_index("id").loc[held.id].reset_index()
        pd.testing.assert_frame_equal(selected[rank.EVENT + ["split"]], held[rank.EVENT + ["split"]].reset_index(drop=True))
        fields = ["logit_0", "logit_1"]
        values = selected[fields].to_numpy()
        if not np.isfinite(values).all() or (set(fit.subject) & set(held.subject)):
            raise ValueError("preparing a full theta head requires real held base logits for every fitting subject")
        offsets.append(pd.Series(np.diff(values, axis=1).flatten(), index=held.id))
        signatures.append(proof | dict(fold=fold, reader_fit_person_ids=sorted(set(fit.subject)),
                                       reader_scored_person_ids=sorted(set(held.subject)),
                                       held_events_sha256=r8.DIGEST(held.id.to_numpy(dtype=str))))
        if feature_family == "theta_teacher":
            measured_fit = torch.as_tensor(bands[fit.index, ..., :1], device=device)
            measured_held = torch.as_tensor(bands[held.index, ..., :1], device=device)
            scale = centered_scale(measured_fit, torch.as_tensor(slots.weights(fit), device=device))
            molded = centered_coordinates(measured_held, scale)
        else:
            signed_state = torch.load(checkpoint, map_location=device, weights_only=True)
            if key["parent"] == "original":
                fold_payload = signed_state["route"]["raw"][feature_family]
            else:
                fold_payload = signed_state[fold]["hard"]
            offset = restore_offset(code_width, feature_family, fold_payload, device)
            words = runtime.ids[held.index.to_numpy()]
            codes = trainer.ordered.vectors(runtime.books, words)
            molded = offset.coordinates(TASK, codes, words)
        inputs.append(pd.DataFrame(molded.cpu().numpy(), index=held.id))
    nominal = pd.concat(offsets, verify_integrity=True).loc[task_points.id]
    features = pd.concat(inputs, verify_integrity=True).loc[task_points.id]
    return runtime, task_points, nominal, features, signatures


@torch.inference_mode()
def prepare(key, device, *, verify):
    contract()
    r9_config, _ = r9.contract()
    panel, panel_proof = rank.load_training_panel(independent_assets) if key["parent"] == "independent" else rank.load_training_panel()
    bands, spectral = bound_training_bands(panel, key["parent"])
    runtime, points, nominal, features, proofs = fitting_support(panel, bands, device, key)
    if verify:
        return dict(scope="train", events=len(nominal), people=points.subject.nunique(), coordinates=list(features.shape),
                    input_code_identity=code_identity(panel[4]), evidence=proofs)
    destination = fit_folder(key)
    with owner_lock(destination):
        if (destination / "summary.json").exists():
            raise FileExistsError("all-training theta fit already exists")
        temperatures, _ = rank.fit_temperature(points, nominal.to_numpy(), TASK)
        temperature = temperatures["temperature"] if key["mode"] == "calibrated" else 1.
        y = points.condition.eq(trainer.ordered.TASKS[TASK][1]).astype(int)
        weights = slots.weights(points, class_balanced=True)
        coefficients, objective = balanced_offset_fit(features.to_numpy(), nominal.to_numpy() / temperature, y,
                                                      weights, r9_config["logistic_c"])
        maps, teacher_scale = r9.routes(runtime, bands, TASK, points, r9_config)
        family = key["family"]
        actual = maps["theta_centered" if family == "theta_teacher" else family]
        if family == "theta_teacher":
            actual.centered_rms[actual.task_positions[TASK]].copy_(teacher_scale)
        actual.set_coefficients(TASK, torch.as_tensor(coefficients))
        saved = {name: value.cpu() for name, value in actual.named_buffers()}
        bundle = destination / "theta_head.pt"
        trainer.ordered.fixed.checkpoint(bundle, dict(
            offset=saved, temperature=temperature, key=key, input_code_identity=code_identity(panel[4]),
        ))
        restored = torch.load(bundle, map_location=device, weights_only=True)
        replay = restore_offset(runtime.books[0][0].shape[-1], family, restored["offset"], device)
        sample = runtime.ids[points.index.to_numpy()[:16]]
        codes = trainer.ordered.vectors(runtime.books, sample)
        mock_scores = torch.zeros((len(sample), 2, 2), device=device)
        torch.testing.assert_close(actual(TASK, codes, mock_scores, sample), replay(TASK, codes, mock_scores, sample),
                                   rtol=0, atol=0)
        expected_reader = {}
        if key["epoch"] == 8:
            for width, v4_arm in ((8, "baseline"), (32, "wide")):
                legacy_path = evaluation.prior.fit_path(key["parent"], "candidate", v4_arm, key["seed"], "complete")
                legacy = trainer.decision.a5.read(legacy_path / "fit.json")
                if legacy["status"] != "completed" or legacy["epochs"] != key["epoch"]:
                    raise ValueError("the requested historical full base reader is unavailable")
                expected_reader[f"historical_baseline{width}"] = legacy["checkpoint_sha256"]
        trainer.full.json_atomic(destination / "summary.json", dict(
            status="prepared_train_only", key=key, spectrum=spectral, inputs=panel_proof, signed_reader_oof=proofs,
            input_code_identity=code_identity(panel[4]), selected_feature_sha256=r8.DIGEST(features.to_numpy()),
            nominal_oof_sha256=r8.DIGEST(nominal.to_numpy()), temperature=temperature, calibration=temperatures,
            fit_target_event_sha256=r8.DIGEST(points.id.to_numpy(dtype=str)), fit_subjects=points.subject.nunique(),
            theta_state_sha256=file_sha256(bundle), map_buffer_sha256={name: r8.DIGEST(value.numpy()) for name, value in saved.items()},
            implementation=implementations(), expected_reader=expected_reader, objective=objective,
        ))
    return destination


def frozen_job(name):
    path = RUN / "final_freeze.json"
    plan = trainer.decision.a5.read(path)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("invalid frozen theta job label")
    matches = [row for row in plan.get("theta_jobs", []) if row["name"] == name]
    if len(matches) != 1:
        raise ValueError("public theta replay requires its exact job in the existing final freeze")
    row = matches[0]
    base = choice(row["parent"], row["seed"], row["epoch"], row["family"], row["mode"])
    source = fit_folder(base)
    receipt_path = source / "summary.json"
    receipt = trainer.decision.a5.read(receipt_path)
    if (receipt["status"] != "prepared_train_only" or receipt["key"] != base
            or receipt["input_code_identity"] != row["input_code_identity"]
            or receipt["implementation"] != implementations()
            or file_sha256(receipt_path) != row["fit_receipt_sha256"]
            or file_sha256(source / "theta_head.pt") != receipt["theta_state_sha256"]
            or any(row[key] != implementations()[key] for key in ("config_sha256", "scorer_sha256", "forward_sha256"))):
        raise ValueError("the frozen job does not bind its source, chosen θ fit and exact integer identities")
    jobs, _, _ = evaluation.frozen_jobs(plan)
    expected = ("baseline8", "baseline32") if base["epoch"] == 2 else ("historical_baseline8", "historical_baseline32")
    parents = []
    for field, arm in zip(("base_arm", "base_width32_arm"), expected, strict=True):
        candidates = [job for job in jobs if job["epoch"] == base["epoch"] and job["seed"] == base["seed"]
                      and job["parent"] == base["parent"] and job["arm"] == row[field]]
        if len(candidates) != 1 or row[field] != arm or candidates[0].get("local_tokenizer"):
            raise ValueError("frozen theta route must share the two matching ordinary reader jobs")
        paired = candidates[0]
        if base["epoch"] == 8 and paired.get("v4_checkpoint_sha256") != receipt["expected_reader"][arm]:
            raise ValueError("the θ offset is bound to another full historical reader")
        parents.append(paired)
    return path, plan, row, parents, source, receipt


@torch.inference_mode()
def replay(name, device):
    contract()
    path, plan, job, base_jobs, source, receipt = frozen_job(name)
    plan_sha = file_sha256(path)
    dest = OUT / "confirmation" / name
    with owner_lock(dest):
        if (dest / "summary.json").exists():
            raise FileExistsError("the frozen theta replay is retained")
        nominal = []
        for ordinary in base_jobs:
            logits, actual = evaluation.read_fit(RUN, ordinary["parent"], ordinary["arm"], ordinary["seed"], None,
                                                 ordinary.get("tag", ""))
            evaluation.check_development_fit(plan, plan_sha, ordinary, actual)
            if code_identity(actual["identity"]["panel"]) != job["input_code_identity"]:
                raise ValueError("the frozen ordinary replay does not have the exact selected integer grid")
            nominal.append((logits, actual))
        key = base_jobs[0]
        base, panel, _, proof = trainer.load_fit(key["parent"], key["arm"], key["seed"], None, device=device,
                                                 epoch=key["epoch"], tag=key.get("tag", ""))
        if base.physical is not None or base.coordination is not None or base.temporal is not None:
            raise ValueError("the prepared offset must wrap the exact ordinary reader")
        ledger, ids, _, books, identity = panel
        if code_identity(identity) != receipt["input_code_identity"] or proof["identity"]["panel"] != identity:
            raise ValueError("direct activation loaded a different four-stream D1 identity")
        for task in trainer.TASKS:
            task_words = ids[ledger.task.eq(task)]
            if r8.DIGEST(task_words) != identity["task_hard_ids"][task]["sha256"]:
                raise ValueError("actual emitted train and development words fail the signed task hash")
        state = torch.load(source / "theta_head.pt", map_location=device, weights_only=True)
        if state["key"] != receipt["key"] or state["temperature"] != receipt["temperature"] or state["input_code_identity"] != code_identity(identity):
            raise ValueError("candidate state and calibrated route identity differ")
        if {k: r8.DIGEST(v.cpu().numpy()) for k, v in state["offset"].items()} != receipt["map_buffer_sha256"]:
            raise ValueError("candidate θ map or trained coefficients have changed")
        train_rows = ledger.split.eq("train") & ledger.task.isin(trainer.TASKS)
        if (r8.DIGEST(ids[train_rows]) != receipt["spectrum"]["hard_ids_sha256"]
                or r8.DIGEST(panel[2][train_rows.to_numpy()].cpu().numpy()) != receipt["spectrum"]["static_positions_sha256"]):
            raise ValueError("frozen replay changed its fitting grid or static native positions")
        runtime = trainer.DevicePanel(panel, device)
        restored = [restore_offset(books[0][0].shape[-1], state["key"]["family"], state["offset"], device) for _ in range(2)]
        models = [deployment.ThetaDecision(base, runtime.books, offset, state["temperature"]).to(device).eval()
                  for offset in restored]
        support = evaluation.downstream.validation_support(ledger)
        outputs = {"theta": [], "ordinary_shared_temperature": [], "ordinary_raw8": []}
        for task in trainer.TASKS:
            subset = ledger.loc[ledger.split.eq("validation") & ledger.task.eq(task)]
            current, unchanged, proper = [], [], []
            indices = subset.index.to_numpy()
            for start in range(0, len(indices), 32):
                rows = indices[start:start + 32]
                words, xy = runtime.ids[rows], runtime.xy[rows]
                initial = models[0](task, words, xy)
                replayed = models[1](task, words, xy)
                torch.testing.assert_close(replayed, initial, rtol=0, atol=0)
                raw, _ = models[0].nominal(task, words, xy)
                standard = raw / state["temperature"] if task == TASK else raw
                torch.testing.assert_close(initial[:, 1], standard[:, 1], rtol=0, atol=0)
                if task != TASK:
                    torch.testing.assert_close(initial, raw, rtol=0, atol=0)
                current.append(initial.cpu())
                unchanged.append(raw.cpu())
                proper.append(standard.cpu())
            ordinary_folder = trainer.fit_directory(key["parent"], key["arm"], key["seed"], None, tag=key.get("tag", ""))
            verify_logits(ordinary_folder, task, subset, torch.cat(unchanged), key["epoch"])
            for label, stream in (("theta", current), ("ordinary_shared_temperature", proper), ("ordinary_raw8", unchanged)):
                outputs[label].extend(trainer.decision.prediction_rows(torch.cat(stream), subset, task))
        estimates, people = [], []
        for role, parts in outputs.items():
            measured, checked = evaluation.score_snapshot(pd.concat(parts, ignore_index=True), support, "validation")
            people.append(measured.assign(method=role))
            estimates.append(checked.assign(method=role))
        wide, _ = evaluation.score_snapshot(nominal[1][0], support, "validation")
        people.append(wide.assign(method="ordinary_raw32"))
        wide_job = base_jobs[1]
        if "calibration" in wide_job:
            ledger_sha256 = file_sha256(trainer.ordered.fixed.PARENT / "events.csv")
            thermal, _ = evaluation.calibration_temperatures(RUN, wide_job, ledger_sha256, nominal[1][1])
            adjusted = nominal[1][0].copy()
            for task, temperature in thermal.items():
                mask = adjusted.task.eq(task)
                logits = torch.as_tensor(adjusted.loc[mask, ["logit_0", "logit_1"]].to_numpy()) / temperature
                adjusted.loc[mask, ["logit_0", "logit_1"]] = logits.numpy()
                adjusted.loc[mask, ["prob_0", "prob_1"]] = logits.softmax(-1).numpy()
            wide_proper, _ = evaluation.score_snapshot(adjusted, support, "validation")
            people.append(wide_proper.assign(method="ordinary_calibrated32"))
        local = pd.concat(people, ignore_index=True)
        legacy, _, raw_proof = evaluation.reference_data(key["parent"], support)
        legacy = legacy.loc[legacy.role.eq("candidate") & legacy.reference_seed.isin([0, key["seed"]])]
        pairs, stats = [], []
        for task in trainer.TASKS:
            primary = local.loc[local.task.eq(task) & local.output.eq("fused") & local.method.eq("theta")]
            meta = dict(arm="theta", parent=key["parent"], seed=key["seed"], task=task, epoch=key["epoch"])
            comparisons = list(local.loc[local.task.eq(task) & local.output.eq("fused") & ~local.method.eq("theta")].groupby("method"))
            comparisons += list(legacy.loc[legacy.task.eq(task)].groupby("reference"))
            for reference, points in comparisons:
                paired, summary = evaluation.compare(primary, points, evaluation.statistics_margins(),
                                                       dict(**meta, reference=reference))
                pairs.append(paired)
                stats.append(summary)
        files = {"predictions.csv.gz": pd.concat(estimates, ignore_index=True), "people.csv": local,
                 "contrasts.csv": pd.DataFrame(stats), "paired_people.csv": pd.concat(pairs, ignore_index=True)}
        for filename, data in files.items():
            trainer.full.csv_atomic(data, dest / filename)
        trainer.full.json_atomic(dest / "summary.json", dict(
            status="completed", scope="exact frozen public development", key=receipt["key"], final_freeze_sha256=plan_sha,
            input_code_identity=code_identity(identity), fit_receipt_sha256=job["fit_receipt_sha256"],
            public_hard_id_grid_sha256=r8.DIGEST(ids[ledger.split.eq("validation") & ledger.task.isin(trainer.TASKS)]),
            ordinary_fit=[rec["fit_sha256"] for _, rec in nominal], legacy_references=raw_proof,
            repeated_model_probabilities_exact=True, unchanged_ma_exact=True,
            files={filename: file_sha256(dest / filename) for filename in files},
        ))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify-train", "fit", "replay"))
    parser.add_argument("--parent", default="original", choices=("original", "independent"))
    parser.add_argument("--seed", type=int, choices=(1201, 1217), default=1201)
    parser.add_argument("--epoch", type=int, choices=(2, 8), default=8)
    parser.add_argument("--mode", choices=MODES, default="calibrated")
    parser.add_argument("--family", choices=FAMILIES, default="theta_centered")
    parser.add_argument("--job")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "replay":
        print(replay(args.job or "", args.device), flush=True)
    else:
        print(prepare(choice(args.parent, args.seed, args.epoch, args.family, args.mode), args.device,
                      verify=args.stage == "verify-train"), flush=True)
