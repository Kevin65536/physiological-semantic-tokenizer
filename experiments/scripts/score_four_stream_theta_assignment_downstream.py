"""Score fourth-stream assignment effects through coherent frozen and refitted readers."""

import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from fit_four_stream_eeg_slot_scoped import bound_training_bands
from run_dual_component_tokenizer import owner_lock
import score_four_stream_centered_eeg_offset as r9
import score_four_stream_eeg_offset as r8
import score_four_stream_eeg_slots as slots
import score_four_stream_rank_skip as rank
import score_four_stream_theta_assignment as assignment
import score_four_stream_theta_orientation as orientation
import train_four_stream_dynamics as trainer
from score_four_stream_task_conditional_pool import independent_assets
from src.foundation.four_stream_centered_eeg_offset import CenteredEEGMarginOffset, centered_coordinates, centered_scale
from src.foundation.four_stream_eeg_offset import EEGMarginOffset, balanced_offset_fit
from src.utils.io import file_sha256


ROOT, RUN = trainer.ROOT, trainer.RUN
CONFIG = r9.CONFIG.with_name("four_stream_theta_assignment_downstream_v1.yaml")
FIXED_CONFIG = CONFIG.with_name("four_stream_theta_assignment_fixed_teacher_v1.yaml")
INDEPENDENT_CONFIG = CONFIG.with_name("four_stream_theta_assignment_downstream_independent_v1.yaml")
OUT = assignment.OUT / "downstream"
NESTED = RUN / "theta_assignment_nested_oof"
TASK = "wg"
EPOCH = 8
ARMS = tuple(assignment.ARMS)
PERSON = trainer.full.PERSON


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    colocated, rank_spec = r9.contract()
    if (ROOT / spec["output"] != OUT or spec["scope"] != colocated["scope"]
            or spec["parent"] != colocated["parent"] or spec["tasks"] != colocated["tasks"]
            or spec["theta_residual_task"] != colocated["residual_task"] or spec["outer_folds"] != colocated["outer_folds"]
            or spec["inner_folds"] != colocated["inner_folds"] or spec["seeds"] != colocated["reader_seeds"]
            or spec["reader_epoch"] != EPOCH or tuple(spec["assignment_arms"]) != ARMS):
        raise ValueError("the downstream phase needs the exact R9 resolution and four assignment arms")
    return spec, colocated, rank_spec


def downstream_scope(parent):
    spec, colocated, prior = contract()
    if parent == "original":
        return spec, colocated, prior, assignment.OUT, NESTED, CONFIG
    repeat = yaml.safe_load(INDEPENDENT_CONFIG.read_text())
    if (parent != "independent" or repeat["parent"] != parent or repeat["scope"] != spec["scope"]
            or repeat["extends"] != CONFIG.name or repeat["fixed_orientation"] != FIXED_CONFIG.name
            or repeat["seeds"] != [1201] or repeat["outer_folds"] != spec["outer_folds"]):
        raise ValueError("the independent exact-grid check must keep the registered prediction scope")
    root = ROOT / assignment.contract("independent")["output"]
    if ROOT / repeat["output"] != root / "downstream":
        raise ValueError("independent outputs must remain under the owner")
    return spec | repeat, colocated, prior, root, NESTED / parent, INDEPENDENT_CONFIG


def outer_reference(panel, data, outer, colocated, rank_spec, seed, fold, parent="original"):
    if parent == "original":
        raw_record, raw_oof, signature = r9.oof_sources(colocated, seed, fold, panel, EPOCH)
        nominal, proof = r9.outer_readers(data, panel, outer, raw_record, colocated, rank_spec, seed, fold, EPOCH)
    else:
        from score_four_stream_theta_independent import contract as earlier_contract

        _, _, source_cfg = earlier_contract()
        location = r9.HISTORICAL / "independent" / f"seed_{seed}" / f"fold_{fold}" / "summary.json"
        raw_record = trainer.decision.a5.read(location)
        if (raw_record["status"] != "completed" or raw_record["parent"] != "independent"
                or raw_record["scope"] != colocated["scope"] or raw_record["tokenizer"] != panel[4]
                or raw_record["seed"] != seed or raw_record["fold"] != fold or raw_record["epoch"] != EPOCH):
            raise ValueError("the old independent nominal controls must match their exact training people and codes")
        nominal, proof = {}, {}
        for width, role in ((8, "baseline"), (32, "baseline32")):
            key = f"baseline{width}"
            actual, _, linked = rank.outer_reader(panel, data, outer, fold, source_cfg, "historical_baseline", width, seed)
            expected = raw_record["outer_readers"][role]
            if linked["receipt_sha256"] != expected["fit_sha256"] or linked["checkpoint_sha256"] != expected["checkpoint_sha256"]:
                raise ValueError("old independent ordinary scores differ from their corresponding temperature")
            nominal[key], proof[key] = actual, linked
        raw_oof, signature = None, dict(receipt_sha256=file_sha256(location))
    temperatures = {f"baseline{width}": raw_record["temperatures"][role][TASK]["temperature"]
                    for width, role in ((8, "baseline"), (32, "baseline32"))}
    return nominal, temperatures, proof, raw_record, raw_oof, signature


def native_vectors(runtime, points):
    ids = runtime.ids[points.index.to_numpy()]
    return ids, trainer.ordered.vectors(runtime.books, ids)


def native_theta(bands, points, device):
    return torch.as_tensor(bands[points.index, ..., :1], device=device)


def theta_map(runtime, bands, points, spec):
    _, codes = native_vectors(runtime, points)
    route = CenteredEEGMarginOffset(runtime.books[0][0].shape[-1], (TASK,), "eeg_theta_slots").to(runtime.device)
    weights = torch.as_tensor(slots.weights(points), device=runtime.device)
    route.band.fit_task(TASK, codes, native_theta(bands, points, runtime.device), weights,
                        penalty=spec["site_ridge_penalty"])
    route.fit_scale(TASK, codes, weights)
    return route.eval()


def emitted_panels(panel, fold, assignment_root=assignment.OUT):
    path = assignment_root / f"fold_{fold}"
    boards = {arm: assignment.load_assignment_panel(panel, fold, arm, path) for arm in ARMS}
    for arm, changed in boards.items():
        if (not np.array_equal(panel[1][:, 2:], changed[1][:, 2:]) or changed[4]["source"] != panel[4]
                or changed[4]["exact_assignment_grid"]["arm"] != arm):
            raise ValueError("expected one exact coherent four-stream grid per condition with unchanged Hb IDs")
    return boards


def score_fixed_q_stats(rows):
    results = []
    for (seed, arm, calibration, *identity), group in rows.groupby(["seed", "arm", "map", *PERSON]):
        estimate = group.q_hard.to_numpy()
        measured = group.q_measured.to_numpy()
        stats = orientation.agreement(estimate, measured)
        split = group.groupby("condition")[["q_hard", "q_measured"]].mean().loc[["BL", "WG"]]
        conditions = split.loc["WG"] - split.loc["BL"]
        results.append(dict(
            zip(PERSON, identity, strict=True), seed=seed, arm=arm, map=calibration, events=len(group),
            sign_agreement=float(np.mean(np.sign(estimate) == np.sign(measured))),
            hard_task_margin=conditions.q_hard, measured_task_margin=conditions.q_measured, **stats,
        ))
    return pd.DataFrame(results)


@torch.inference_mode()
def fixed_q(device):
    started = time.monotonic()
    spec, colocated, _ = contract()
    output = OUT / "measurement_bridge"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("fixed θ margin evidence is retained")
        panel, panel_proof = rank.load_training_panel()
        bands, measurement = bound_training_bands(panel, "original")
        base = trainer.DevicePanel(panel, device)
        groups = rank.each_fold(panel[0], len(spec["outer_folds"]))
        predictions, sources = [], {}
        for fold in spec["outer_folds"]:
            outer = {task: groups[task][fold] for task in spec["tasks"]}
            fit, test = outer[TASK]
            inner = trainer.full.person_folds(fit, spec["inner_folds"])
            train, held = map(list, zip(*inner, strict=True))
            prepared = emitted_panels(panel, fold)
            runtimes = {arm: trainer.DevicePanel(grid, device) for arm, grid in prepared.items()}
            maps = {arm: theta_map(runtime, bands, fit, colocated) for arm, runtime in runtimes.items()}
            for seed in spec["seeds"]:
                source = r9.OUT / "e8" / f"seed_{seed}" / f"fold_{fold}"
                receipt_path = source / "summary.json"
                receipt = trainer.decision.a5.read(receipt_path)
                packed_path = source / "centered_eeg_offset.pt"
                if (receipt["status"] != "completed" or receipt["scope"] != spec["scope"] or receipt["seed"] != seed
                        or receipt["fold"] != fold or receipt["bands_sha256"] != measurement["measured_target_receipt_sha256"]
                        or receipt["files"][packed_path.name] != file_sha256(packed_path)):
                    raise ValueError("the fixed measured coefficient must come from the corresponding R9 fit")
                packed = torch.load(packed_path, weights_only=True, map_location=device)
                raw_record, oof, lineage = r9.oof_sources(colocated, seed, fold, panel, EPOCH)
                canonical, _ = r8.exact_oof(raw_record, oof, train, held, TASK)
                beta, rms, objective = orientation.recover_measured_template(
                    bands, inner, fit, canonical, packed["tempering"]["baseline8"],
                    receipt["objectives"]["calibrated"]["measured_theta_oracle"], colocated["logistic_c"], device,
                )
                truth = centered_coordinates(native_theta(bands, test, device), rms) @ beta
                old_map = r9.restore_only(base, packed["route"]["calibrated"], TASK)["theta_centered"]
                for arm, runtime in runtimes.items():
                    _, hard = native_vectors(runtime, test)
                    for source_name, method in (("fixed_previous", old_map), ("refit_exact_grid", maps[arm])):
                        native = method.band.describe(TASK, hard)
                        estimate = centered_coordinates(native, rms) @ beta
                        predictions.append(test[rank.EVENT].assign(
                            seed=seed, fold=fold, arm=arm, map=source_name,
                            q_hard=estimate.cpu().numpy(), q_measured=truth.cpu().numpy(),
                        ))
                sources[f"{seed}/{fold}"] = dict(
                    r9_receipt=file_sha256(receipt_path), oof=lineage, objective=objective,
                    nominal_temperature=packed["tempering"]["baseline8"],
                    grid_hashes={arm: asset[4]["exact_assignment_grid"]["hard_ids"] for arm, asset in prepared.items()},
                )
        all_rows = pd.concat(predictions, ignore_index=True)
        people = score_fixed_q_stats(all_rows)
        summary = people.drop(columns=["events"]).groupby(["seed", "arm", "map"], as_index=False).mean(numeric_only=True)
        rendered = {}
        for name, table in (("events.csv.gz", all_rows), ("people.csv", people), ("agreement.csv", summary)):
            trainer.full.csv_atomic(table, output / name)
            rendered[name] = file_sha256(output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", scope=spec["scope"], sources=sources, measurement=measurement, panel=panel_proof,
            config_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(__file__),
            elapsed_seconds=time.monotonic() - started, invocation=os.environ.get("INVOCATION_ID"),
            files=rendered,
        ))
    return output


def nested_reader_source(seed, fold, spec, panel, nested_root):
    folder = nested_root / f"seed_{seed}" / f"fold_{fold}"
    summary = folder / "summary.json"
    csv = folder / "calibration_oof.csv.gz"
    report = trainer.decision.a5.read(summary)
    if (report["status"] != "completed" or report["scope"] != spec["scope"]
            or report["seed"] != seed or report["fold"] != fold or report["epoch"] != EPOCH
            or report["parent"] != spec["parent"] or report["tokenizer"] != panel[4]
            or report["files"][csv.name] != file_sha256(csv)):
        raise ValueError("exact-grid nested e8 reader scores fail lineage")
    return report, pd.read_csv(csv, dtype={"subject": str, "id": str}), file_sha256(summary)


def frozen_teacher(bands, scope, inner, oof, oof_receipt, seed, fold, spec, device):
    fit, held = map(list, zip(*inner, strict=True))
    offset, _ = r8.exact_oof(oof_receipt, oof, fit, held, TASK)
    folder = r9.OUT / "e8" / f"seed_{seed}" / f"fold_{fold}"
    summary = folder / "summary.json"
    receipt = trainer.decision.a5.read(summary)
    theta_checkpoint = folder / "centered_eeg_offset.pt"
    if (receipt["status"] != "completed" or receipt["seed"] != seed or receipt["fold"] != fold
            or receipt["epoch"] != EPOCH or receipt["scope"] != spec["scope"]
            or receipt["files"][theta_checkpoint.name] != file_sha256(theta_checkpoint)):
        raise ValueError("the fixed original measured teacher is not the exact R9 grouped fit")
    packed = torch.load(theta_checkpoint, weights_only=True, map_location=device)
    if packed["nominal8_sha256"] != receipt["nominal"]["baseline8"]["checkpoint_sha256"]:
        raise ValueError("original teacher and historical ordinary weights disagree")
    beta, scale, audit = orientation.recover_measured_template(
        bands, inner, scope, offset, packed["tempering"]["baseline8"],
        receipt["objectives"]["calibrated"]["measured_theta_oracle"], spec["logistic_c"], device,
    )
    return beta, scale, dict(measured_teacher_receipt_sha256=file_sha256(summary), objective=audit)


def frozen_emitter_margin(runtime, points, slope, scale, beta):
    ids = runtime.ids[points.index.to_numpy(), :2].cpu().numpy()
    physical = assignment.theta_predictions(ids, slope, runtime.books[0], runtime.device)
    return centered_coordinates(physical[..., None], scale) @ beta


def fit_fixed_direction_weight(q, offset, labels, mass, c):
    """One nonnegative scale for a signed template, with prescribed penalty and fixed base."""
    from scipy.optimize import brentq
    from scipy.special import expit

    q, offset, labels, mass = [np.asarray(value, dtype=np.float64) for value in (q, offset, labels, mass)]
    if (q.ndim != 1 or any(value.shape != q.shape for value in (offset, labels, mass)) or (mass <= 0).any()
            or not np.isclose(mass.sum(), 1.) or set(labels) != {0., 1.}
            or not np.isfinite(c) or c <= 0 or not all(np.isfinite(value).all() for value in (q, offset, labels, mass))):
        raise ValueError("a fixed timing scale requires finite held margins and person/class weights")
    penalty = 1 / (len(q) * c)

    def derivative(weight):
        return np.sum(mass * q * (expit(offset + q * weight) - labels)) + penalty * weight

    if derivative(0.) >= 0:
        return 0.
    upper = np.sum(mass * np.abs(q)) / penalty + 1.
    return float(brentq(derivative, 0., upper, xtol=1e-12))


def nominal_from_grid(active, runtime, outer, arm, seed, fold, official, parent):
    name = "historical_baseline8"
    folder = trainer.fit_directory(parent, name, seed, fold, tag=f"r10-{arm}")
    artifact = trainer.get_receipt(folder)
    identity = artifact["identity"]
    if (artifact["epochs"] != EPOCH or identity["parent"] != parent or identity["seed"] != seed
            or identity["scope"] != "held_training_person" or identity["fold"] != fold
            or identity["assignment_arm"] != arm or identity["panel"] != active[4]):
        raise ValueError("the coherent ordinary reader did not fit and evaluate this exact new grid")
    signed = official["outer_readers"][arm]
    path = folder / f"model_epoch_{EPOCH}.pt"
    checkpoint_sha = file_sha256(path)
    receipt_sha = file_sha256(folder / "fit.json")
    if signed["checkpoint_sha256"] != checkpoint_sha or signed["fit_sha256"] != receipt_sha:
        raise ValueError("nested and actual full outer grid reader receipts differ")
    restored = trainer.full.load_local_fit(path)
    if restored["identity"] != identity or restored["epoch"] != EPOCH:
        raise ValueError("the held reader checkpoint disagrees with its immutable fit lineage")
    _, _, original = trainer.contract(identity["phase_config"])
    reader = trainer.make_model(original, identity["design"], seed).to(runtime.device)
    trainer.restore_weights(reader, restored)
    held_replay = pd.read_csv(folder / "predictions.csv")
    actual = {}
    for task, (fit, held) in outer.items():
        for named, points in (("fit", fit), ("scored", held)):
            if artifact["support"][task][f"{named}_event_sha256"] != r8.DIGEST(points.id.to_numpy(dtype=str)):
                raise ValueError("exact-grid checkpoint trained or scored a different set of events")
        head = trainer.decision.predict(reader, runtime, task, held.index.to_numpy(), 32).to(runtime.device)
        reference = held_replay.loc[held_replay.epoch.eq(EPOCH) & held_replay.task.eq(task) & held_replay.output.eq("fused")]
        reference = reference.set_index("id").loc[held.id].reset_index()
        fused = head.mean(dim=1).cpu().numpy()
        np.testing.assert_allclose(fused, reference[["logit_0", "logit_1"]], atol=6e-6, rtol=4e-5)
        np.testing.assert_array_equal(np.asarray(trainer.ordered.TASKS[task])[fused.argmax(1)], reference.prediction)
        actual[task] = head
    return actual, dict(fit_receipt_sha256=receipt_sha, checkpoint_sha256=checkpoint_sha,
                        emitted=active[4]["exact_assignment_grid"])


def crossfit_grid(panel, bands, split, official, raw, spec, colocated, arm, fold, device, grid_root):
    from score_four_stream_theta_assignment_inner import load_inner_assignment_panel

    sequence = split[TASK]
    fit, held = map(list, zip(*sequence, strict=True))
    evidence = official["calibration_readers"][arm]
    normalized = raw.loc[raw.component.eq(arm)].assign(component="baseline8")
    offsets, records = r8.exact_oof({"calibration_readers": {"baseline": evidence}}, normalized, fit, held, TASK)
    values, measured, binds = [], [], []
    for i in range(spec["inner_folds"]):
        fit_by_task = {task: pairs[i][0] for task, pairs in split.items()}
        checked_by_task = {task: pairs[i][1] for task, pairs in split.items()}
        path = grid_root / "inner" / f"fold_{fold}" / f"inner_{i}"
        current = load_inner_assignment_panel(panel, fold, i, arm, path, fit_by_task, checked_by_task,
                                              parent=spec["parent"])
        receipt_sha = file_sha256(path / "summary.json")
        exact = current[4]["exact_assignment_grid"]
        record = evidence[i]
        check_proof = record["inner_input"]
        expected = dict(
            folder=str(path.relative_to(ROOT)), receipt_sha256=receipt_sha, assignment_arm=arm,
            tokenizer_sha256=current[4]["tokenizer_sha256"], exact_assignment_grid=exact,
            task_hard_ids=current[4]["task_hard_ids"],
        )
        if check_proof != expected:
            raise ValueError("each physical feature fold must use the same inner-fit-only grid as its e8 logits")
        runtime = trainer.DevicePanel(current, device)
        fit_people, checks = fit_by_task[TASK], checked_by_task[TASK]
        route = theta_map(runtime, bands, fit_people, colocated)
        words, codes = native_vectors(runtime, checks)
        normalization = centered_scale(native_theta(bands, fit_people, device),
                                       torch.as_tensor(slots.weights(fit_people), device=device))
        hard = route.coordinates(TASK, codes, words)
        raw = centered_coordinates(native_theta(bands, checks, device), normalization)
        values.append(pd.DataFrame(hard.cpu().numpy(), index=checks.id))
        measured.append(pd.DataFrame(raw.cpu().numpy(), index=checks.id))
        binds.append(records[i] | dict(grid_sha256=exact["hard_ids"], release_sha256=receipt_sha))
    team = pd.concat(fit + held).drop_duplicates("id")
    if set(team.id) != set(offsets.index):
        raise ValueError("nested exact grids do not cover the outer fitting people")
    return offsets, pd.concat(values, verify_integrity=True), pd.concat(measured, verify_integrity=True), binds


def independent_teacher(spec, fold, proof, temperatures, device):
    source = RUN / spec["independent_teacher"]
    report = trainer.decision.a5.read(source)
    checkpoint = source.with_name("offsets.pt")
    if (report["status"] != "completed" or report["parent"] != spec["parent"] or report["scope"] != spec["scope"]
            or report["files"][checkpoint.name] != file_sha256(checkpoint)):
        raise ValueError("measured teacher is outside the corrected independent parent")
    state = torch.load(checkpoint, weights_only=True, map_location=device)[fold]
    archived = report["records"][str(fold)]["nominal"]["8"]
    # Readers reran the scalar optimizer from the same signed inner scores before archiving.
    if (state["ordinary_checkpoint"] != proof["baseline8"]["checkpoint_sha256"]
            or archived["checkpoint"] != state["ordinary_checkpoint"]
            or archived["nominal_receipt"] != proof["baseline8"]["receipt_sha256"]
            or archived["temperature"]["temperature"] != state["temperature"]
            or not math.isclose(state["temperature"], temperatures["baseline8"], rel_tol=1e-7)):
        raise ValueError("the independently fit measured teacher and its actual ordinary baseline differ")
    route = state["measured"]
    return route["coefficients"][0], route["centered_rms"][0], dict(
        measured_teacher_receipt_sha256=file_sha256(source), checkpoint_sha256=file_sha256(checkpoint),
        teacher_nominal_temperature=state["temperature"], same_nominal_temperature=temperatures["baseline8"],
    )


@torch.inference_mode()
def fit(seed, fold, device, parent="original"):
    begun = time.monotonic()
    spec, colocated, prior, assignment_root, nested_root, config_path = downstream_scope(parent)
    if seed not in spec["seeds"] or fold not in spec["outer_folds"]:
        raise ValueError("assignments retain the registered original three-fold design")
    extension = yaml.safe_load(FIXED_CONFIG.read_text())
    evidence_path = RUN / extension["evidence"]
    guard = trainer.decision.a5.read(evidence_path)
    if (extension["extends"] != CONFIG.name or extension["comparison"] != "fixed_emitter_teacher"
            or guard["status"] != "completed" or guard["scope"] != spec["scope"]
            or guard["config_sha256"] != file_sha256(CONFIG)):
        raise ValueError("fixed output direction requires the already retained measured q evidence")
    downstream = ROOT / spec["output"]
    home = downstream / "fit" / f"seed_{seed}" / f"fold_{fold}"
    with owner_lock(home):
        if (home / "summary.json").exists():
            raise FileExistsError("exact-grid held experiment already completed")
        panel, panel_proof = rank.load_training_panel(independent_assets) if parent == "independent" else rank.load_training_panel()
        bands, measurements = bound_training_bands(panel, parent)
        native_runtime = trainer.DevicePanel(panel, device)
        all_folds = rank.each_fold(panel[0], len(spec["outer_folds"]))
        outer = {task: parts[fold] for task, parts in all_folds.items()}
        split = {task: trainer.full.person_folds(points, spec["inner_folds"]) for task, (points, _) in outer.items()}
        scope, held = outer[TASK]
        observed = scope.condition.eq(trainer.ordered.TASKS[TASK][1]).astype(int).to_numpy()
        samples = slots.weights(scope, class_balanced=True)
        own_rms = centered_scale(native_theta(bands, scope, device), torch.as_tensor(slots.weights(scope), device=device))
        old, heat, proof, original_oof_receipt, original_oof, _ = outer_reference(
            panel, native_runtime, outer, colocated, prior, seed, fold, parent,
        )
        if parent == "original":
            fixed_beta, fixed_rms, fixed_proof = frozen_teacher(
                bands, scope, split[TASK], original_oof, original_oof_receipt, seed, fold, colocated, device,
            )
        else:
            fixed_beta, fixed_rms, fixed_proof = independent_teacher(spec, fold, proof, heat, device)
        encoder_path = assignment_root / f"fold_{fold}" / "encoder.pt"
        _, _, assignment_receipt = assignment.read_grid(encoder_path.parent, panel, fold)
        encoder_state = torch.load(encoder_path, map_location=device, weights_only=True)
        emission = encoder_state["maps"][TASK]
        if (emission["fit_subjects"] != sorted(scope.subject.unique())
                or emission["held_subjects"] != sorted(held.subject.unique())
                or encoder_state["fold"] != fold
                or file_sha256(encoder_path) != assignment_receipt["files"]["encoder.pt"]):
            raise ValueError("the frozen task map did not encode this exact grouped release")
        exact_slope = emission["slope"]
        original_path = ROOT / proof["baseline8"]["checkpoint"]
        serialized = trainer.full.load_local_fit(original_path)
        _, _, old_config = trainer.contract(serialized["identity"]["phase_config"])
        ordinary = trainer.make_model(old_config, serialized["identity"]["design"], seed).to(device)
        trainer.restore_weights(ordinary, serialized)
        nested, nominal_oof, oof_sha = nested_reader_source(seed, fold, spec, panel, nested_root)
        roster = emitted_panels(panel, fold, assignment_root)
        output, restores, note, replays = [], {}, {}, {}
        for task, (_, points) in outer.items():
            for key in ("baseline8", "baseline32"):
                base = old[key][task].to(device)
                width = key.removeprefix("baseline")
                proper = base / heat[key] if task == TASK else base
                output.append(rank.event_scores(points, task, f"old_raw{width}", base.mean(1).cpu()))
                output.append(rank.event_scores(points, task, f"old_calibrated{width}", proper.mean(1).cpu()))
        for arm, current in roster.items():
            runtime = trainer.DevicePanel(current, device)
            heads, coherent = nominal_from_grid(current, runtime, outer, arm, seed, fold, nested, parent)
            branch_off, features, teacher_features, exact_inner = crossfit_grid(
                panel, bands, split, nested, nominal_oof, spec, colocated, arm, fold, device, assignment_root,
            )
            raw = branch_off.loc[scope.id].to_numpy()
            fit_temperature, _ = rank.fit_temperature(scope, raw, TASK)
            temperature = fit_temperature["temperature"]
            route = theta_map(runtime, bands, scope, colocated)
            out_maps, objectives = {}, {}
            word, vectors = native_vectors(runtime, held)
            estimated = route.coordinates(TASK, vectors, word)
            teach = centered_coordinates(route.band.describe(TASK, vectors), own_rms)
            for method, source, held_tex in (
                ("estimated", features, estimated),
                ("teacher", teacher_features, teach),
            ):
                x = source.loc[scope.id].to_numpy()
                weights, report = balanced_offset_fit(x, raw / temperature, observed, samples, colocated["logistic_c"])
                beta = torch.as_tensor(weights, device=device)
                out_maps[method] = held_tex @ beta
                objectives[method] = report | dict(feature_sha256=r8.DIGEST(x), model_norm=float(np.linalg.norm(weights)))
                packed = {key: val.cpu().clone() for key, val in route.named_buffers()}
                packed["coefficients"] = beta.cpu().unsqueeze(0).clone()
                if method == "teacher":
                    packed["centered_rms"] = own_rms.cpu().unsqueeze(0).clone()
                restores[f"{arm}_{method}"] = dict(
                    offset=packed, temperature=temperature, base_checkpoint=coherent["checkpoint_sha256"],
                    integer_grid=coherent["emitted"],
                )
            out_maps["fixed_emitter_teacher"] = frozen_emitter_margin(runtime, held, exact_slope, fixed_rms, fixed_beta)
            restores[f"{arm}_fixed_emitter_teacher"] = dict(
                slope=exact_slope.cpu(), scale=fixed_rms.cpu(), coefficient=fixed_beta.cpu(),
                encoder_checkpoint_sha256=file_sha256(encoder_path), temperature=temperature,
                base_checkpoint=coherent["checkpoint_sha256"], integer_grid=coherent["emitted"],
            )
            for task, (_, points) in outer.items():
                frozen = trainer.decision.predict(ordinary, runtime, task, points.index.to_numpy(), 32).to(device)
                coherent_raw = heads[task]
                calibrated = coherent_raw / temperature if task == TASK else coherent_raw
                if task == TASK:
                    frozen = frozen / heat["baseline8"]
                all_heads = {"frozen_old": frozen, "ordinary": calibrated, "ordinary_raw": coherent_raw}
                all_heads |= {method: (EEGMarginOffset.offset_heads(calibrated, margin) if task == TASK else calibrated)
                             for method, margin in out_maps.items()}
                for method, pair in all_heads.items():
                    if method in out_maps:
                        torch.testing.assert_close(pair[:, 1], calibrated[:, 1], rtol=0, atol=0)
                        if task != TASK:
                            torch.testing.assert_close(pair, calibrated, rtol=0, atol=0)
                    output.append(rank.event_scores(points, task, f"{arm}_{method}", pair.mean(1).cpu()))
            note[arm] = dict(base=coherent, nested=exact_inner, calibrated=fit_temperature, objectives=objectives)
            replays[arm] = (runtime, word, vectors, heads[TASK] / temperature)
        predicted = pd.concat(output, ignore_index=True)
        metrics = rank.metrics(predicted)
        files = {"predictions.csv.gz": predicted, "people.csv": metrics}
        for filename, rows in files.items():
            trainer.full.csv_atomic(rows, home / filename)
        restore_file = home / "exact_grid_offsets.pt"
        trainer.ordered.fixed.checkpoint(restore_file, restores)
        loaded = torch.load(restore_file, weights_only=True, map_location=device)
        for arm, (runtime, words, exact_codes, nominal_heads) in replays.items():
            for method in ("estimated", "teacher", "fixed_emitter_teacher"):
                name = f"{arm}_{method}"
                candidate = loaded[name]
                if candidate["integer_grid"] != note[arm]["base"]["emitted"]:
                    raise ValueError("the saved offset is bound to a different emitted integer grid")
                if method == "fixed_emitter_teacher":
                    margin = frozen_emitter_margin(runtime, held, candidate["slope"], candidate["scale"], candidate["coefficient"])
                    exact = EEGMarginOffset.offset_heads(nominal_heads, margin)
                else:
                    model = CenteredEEGMarginOffset(exact_codes[0][0].shape[-1], (TASK,), "eeg_theta_slots").to(device)
                    for field, state in model.named_buffers():
                        state.copy_(candidate["offset"][field])
                    exact = model(TASK, exact_codes, nominal_heads, words)
                replayed = exact.mean(1).cpu().numpy()
                known = predicted.loc[predicted.task.eq(TASK) & predicted.method.eq(name), ["logit_0", "logit_1"]]
                np.testing.assert_array_equal(replayed, known.to_numpy())
        trainer.full.json_atomic(home / "summary.json", dict(
            status="completed", scope=spec["scope"], seed=seed, fold=fold, epoch=EPOCH, assignment_grid=note,
            frozen_ordinary=proof, old_nested_temperatures=heat, exact_grid_oof_sha256=oof_sha,
            frozen_assignment_map=dict(encoder_sha256=file_sha256(encoder_path), discovery_sha256=file_sha256(evidence_path),
                                       config_sha256=file_sha256(FIXED_CONFIG), **fixed_proof),
            panel=panel_proof, measured=measurements, parent=parent, config_sha256=file_sha256(config_path),
            implementation_sha256=file_sha256(__file__), elapsed_seconds=time.monotonic() - begun,
            invocation=os.environ.get("INVOCATION_ID"),
            files={name: file_sha256(home / name) for name in (*files, restore_file.name)},
        ))
    return home


def summarize(parent="original"):
    spec, _, _, _, _, config_path = downstream_scope(parent)
    owner = ROOT / spec["output"]
    folder = owner / "evidence"
    with owner_lock(folder):
        if (folder / "summary.json").exists():
            raise FileExistsError("R10 paired evidence is already retained")
        pooled, sources = [], {}
        for seed in spec["seeds"]:
            for fold in spec["outer_folds"]:
                home = owner / "fit" / f"seed_{seed}" / f"fold_{fold}"
                path = home / "summary.json"
                proof = trainer.decision.a5.read(path)
                if (proof["status"] != "completed" or proof["scope"] != spec["scope"] or proof["seed"] != seed
                        or proof["fold"] != fold or proof["config_sha256"] != file_sha256(config_path)
                        or proof["frozen_assignment_map"]["config_sha256"] != file_sha256(FIXED_CONFIG)
                        or any(file_sha256(home / name) != digest for name, digest in proof["files"].items())):
                    raise ValueError("exact-grid fold output changed")
                pooled.append(pd.read_csv(home / "people.csv").assign(seed=seed, fold=fold))
                sources[f"{seed}/{fold}"] = file_sha256(path)
        pairs = tuple((f"theta_{head}", reference) for head in ("ordinary", "estimated", "teacher", "fixed_emitter_teacher")
                      for reference in ("old_calibrated8", "old_calibrated32", "old_raw8", "old_raw32", f"nearest_{head}",
                                        f"shuffled_{head}", f"matched_{head}", "theta_frozen_old")) + (
            ("theta_teacher", "theta_ordinary"), ("theta_teacher", "theta_estimated"),
            ("theta_fixed_emitter_teacher", "theta_ordinary"), ("theta_fixed_emitter_teacher", "theta_teacher"),
            ("theta_fixed_emitter_teacher", "theta_estimated"),
        )
        files = rank.compare_summaries(pd.concat(pooled, ignore_index=True), pairs)
        for name, data in files.items():
            trainer.full.csv_atomic(data, folder / name)
        trainer.full.json_atomic(folder / "summary.json", dict(
            status="completed", scope=spec["scope"], parent=parent, config_sha256=file_sha256(config_path), sources=sources,
            files={name: file_sha256(folder / name) for name in files},
        ))
    return folder


@torch.inference_mode()
def replay_frozen_template(parent, device):
    """Audit frozen and refitted e8 heads with the same fixed θ direction on each new grid."""
    spec, _, _, grid_root, _, config_path = downstream_scope(parent)
    folder = ROOT / spec["output"]
    output = folder / "frozen_template_reader"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("completed fixed template reader replay is retained")
        panel, _ = rank.load_training_panel(independent_assets) if parent == "independent" else rank.load_training_panel()
        groups = rank.each_fold(panel[0], len(spec["outer_folds"]))
        predictions, receipts = [], {}
        for fold in spec["outer_folds"]:
            runtimes = {arm: trainer.DevicePanel(asset, device) for arm, asset in emitted_panels(panel, fold, grid_root).items()}
            for seed in spec["seeds"]:
                source = folder / "fit" / f"seed_{seed}" / f"fold_{fold}"
                control = trainer.decision.a5.read(source / "summary.json")
                if (control["status"] != "completed" or control["scope"] != spec["scope"] or control["seed"] != seed
                        or control["fold"] != fold or control["config_sha256"] != file_sha256(config_path)
                        or any(file_sha256(source / name) != control["files"][name]
                               for name in ("exact_grid_offsets.pt", "predictions.csv.gz"))):
                    raise ValueError("fixed inference requires the signed original coherent scores")
                payload = torch.load(source / "exact_grid_offsets.pt", weights_only=True, map_location=device)
                archive = pd.read_csv(source / "predictions.csv.gz")
                old = control["frozen_ordinary"]["baseline8"]
                path = ROOT / old["checkpoint"]
                if file_sha256(path) != old["checkpoint_sha256"]:
                    raise ValueError("the frozen original e8 reader changed")
                canonical = trainer.full.load_local_fit(path)
                _, _, old_cfg = trainer.contract(canonical["identity"]["phase_config"])
                model = trainer.make_model(old_cfg, canonical["identity"]["design"], seed).to(device)
                trainer.restore_weights(model, canonical)
                for task, per_fold in groups.items():
                    held = per_fold[fold][1]
                    for arm, runtime in runtimes.items():
                        stored = payload[f"{arm}_fixed_emitter_teacher"]
                        own = control["assignment_grid"][arm]["base"]
                        if own["emitted"] != stored["integer_grid"] or own["checkpoint_sha256"] != stored["base_checkpoint"]:
                            raise ValueError("fixed score includes an unmatched base or emitted word grid")
                        ordinary = trainer.decision.predict(model, runtime, task, held.index.to_numpy(), 32).to(device)
                        if task == TASK:
                            ordinary = ordinary / control["old_nested_temperatures"]["baseline8"]
                        before = ordinary.mean(1).cpu()
                        known_names = {key: f"{arm}_{key}" for key in ("frozen_old", "fixed_emitter_teacher", "ordinary")}
                        maps = {}
                        for key, method in known_names.items():
                            original = archive.loc[archive.task.eq(task) & archive.method.eq(method)].set_index("id").loc[held.id]
                            maps[key] = torch.as_tensor(original[["logit_0", "logit_1"]].to_numpy())
                        torch.testing.assert_close(before.double(), maps["frozen_old"], rtol=2e-5, atol=5e-7)
                        if task == TASK:
                            q = frozen_emitter_margin(runtime, held, stored["slope"], stored["scale"], stored["coefficient"])
                            actual = EEGMarginOffset.offset_heads(ordinary, q)
                            torch.testing.assert_close(actual[:, 1], ordinary[:, 1], rtol=0, atol=0)
                        else:
                            q = torch.zeros(len(held), dtype=torch.float64, device=device)
                            actual = ordinary
                        algebra = (maps["fixed_emitter_teacher"] - maps["ordinary"]).diff(dim=1).flatten()
                        torch.testing.assert_close(q.cpu(), algebra, rtol=2e-5, atol=3e-7)
                        contrast = maps["frozen_old"] + torch.stack((-algebra, algebra), 1) / 2
                        final = actual.mean(1).cpu()
                        torch.testing.assert_close(final.double(), contrast, rtol=2e-5, atol=3e-7)
                        methods = {
                            f"{arm}_frozen_plus_q": final,
                            f"{arm}_frozen_ordinary": before,
                            f"{arm}_refit_plus_q": maps["fixed_emitter_teacher"],
                        }
                        for visitor, logits in methods.items():
                            predictions.append(rank.event_scores(held, task, visitor, logits).assign(seed=seed, fold=fold))
                receipts[f"{seed}/{fold}"] = file_sha256(source / "summary.json")
        all_rows = pd.concat(predictions, ignore_index=True)
        scores = pd.concat([rank.metrics(rows).assign(seed=seed) for seed, rows in all_rows.groupby("seed")], ignore_index=True)
        comparisons = tuple((f"{arm}_frozen_plus_q", name) for arm in ARMS for name in (
            f"{arm}_refit_plus_q", f"{arm}_frozen_ordinary",
        )) + tuple(("theta_frozen_plus_q", f"{arm}_frozen_plus_q") for arm in ARMS if arm != "theta")
        reports = rank.compare_summaries(scores, comparisons) | {"predictions.csv.gz": all_rows}
        for name, table in reports.items():
            trainer.full.csv_atomic(table, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", scope=spec["scope"], parent=parent, exact_hard_forward_and_algebra=True,
            implementation_sha256=file_sha256(__file__), sources=receipts,
            files={name: file_sha256(output / name) for name in reports},
        ))
    return output


def synthetic():
    contract()
    downstream_scope("independent")
    orientation.synthetic()
    words = torch.randint(10, (4, 4, 4, 15))
    x = torch.randn(4, 4, 15, 1)
    value = centered_coordinates(x, torch.ones(4, 1))
    assert value.shape == (len(words), 60)
    template = torch.randn(60, dtype=torch.float64)
    ordinary = torch.randn(4, 2, 2)
    coherent = EEGMarginOffset.offset_heads(ordinary, value @ template)
    torch.testing.assert_close(coherent[:, 1], ordinary[:, 1], rtol=0, atol=0)
    test_q = np.array([-1., -2., 1., 2.] * 5)
    truth = (test_q > 0).astype(float)
    unit_mass = np.full(len(test_q), 1. / len(test_q))
    positive = fit_fixed_direction_weight(test_q, np.zeros_like(test_q), truth, unit_mass, .10)
    assert positive > 0 and fit_fixed_direction_weight(-test_q, np.zeros_like(test_q), truth, unit_mass, .10) == 0.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "q", "fit", "summarize", "frozen-template"))
    parser.add_argument("--seed", type=int, choices=(1201, 1217), default=1201)
    parser.add_argument("--fold", type=int, action="append", choices=(0, 1, 2))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parent", choices=("original", "independent"), default="original")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "synthetic":
        synthetic()
        print("R10 coherent EEG offset forward and q contract passed.")
    elif args.stage == "q":
        if args.parent != "original":
            parser.error("fixed R9 q discovery is registered on the original parent")
        print(fixed_q(args.device), flush=True)
    elif args.stage == "summarize":
        print(summarize(args.parent), flush=True)
    elif args.stage == "frozen-template":
        print(replay_frozen_template(args.parent, args.device), flush=True)
    else:
        for fold in args.fold or (0, 1, 2):
            print(fit(args.seed, fold, args.device, args.parent), flush=True)
