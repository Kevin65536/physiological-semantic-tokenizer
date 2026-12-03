"""Evaluate shared measured theta weights and one frozen incremental score scale."""

import argparse
from hashlib import sha256
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_theta_assignment_downstream as r10
from score_four_stream_theta_assignment_inner import load_inner_assignment_panel
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


ROOT, RUN, TASK = r10.ROOT, r10.RUN, r10.TASK
rank, trainer, r8, r9, slots = r10.rank, r10.trainer, r10.r8, r10.r9, r10.slots
CONFIG = r10.CONFIG.with_name("four_stream_theta_shared_teacher_v1.yaml")
OUT = RUN / "theta_shared_teacher"
GRIDS = ("historical", *r10.ARMS)
TEACHERS = ("true", "target_shuffled", "time_shuffled")


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    old, _, _ = r10.contract()
    if (ROOT / spec["output"] != OUT or spec["scope"] != old["scope"] or spec["tasks"] != old["tasks"]
            or spec["residual_task"] != TASK or spec["outer_folds"] != old["outer_folds"]
            or spec["inner_folds"] != old["inner_folds"] or spec["reader_epoch"] != r10.EPOCH
            or spec["parents"] != {"original": old["seeds"], "independent": [1201]}
            or tuple(spec["grids"]) != GRIDS or tuple(spec["teacher_controls"]) != TEACHERS
            or spec["teacher_C"] != .10 or spec["scale_C"] != .10):
        raise ValueError("shared theta teacher must keep its registered setting and data scope")
    return spec


def shuffle_labels(labels, events):
    """Permute labels independently per fit person with exact class prevalence."""
    result = labels.copy()
    for person, rows in events.reset_index(drop=True).groupby(r10.PERSON, sort=False):
        index = rows.index.to_numpy()
        stamp = sha256(("theta-shared-target-control:" + str(person)).encode()).digest()
        order = np.random.default_rng(int.from_bytes(stamp[:8], "little")).permutation(len(index))
        result[index] = labels[index[order]]
    return result


def fit_teacher(measured, points, c):
    """Fitting uses native measured coordinates and task labels only."""
    if not points.task.eq(TASK).all() or not points.split.eq("train").all():
        raise ValueError("a shared teacher uses only fitting WG training events")
    truth = points.condition.eq(trainer.ordered.TASKS[TASK][1]).astype(int).to_numpy()
    scale = r10.centered_scale(measured, torch.as_tensor(slots.weights(points), device=measured.device))
    ordered = r10.centered_coordinates(measured, scale).cpu().numpy()
    shuffled = r10.centered_coordinates(slots.scramble_slots(measured, points.id), scale).cpu().numpy()
    weights, audit = {}, {}
    for name, x, y in (
        ("true", ordered, truth),
        ("target_shuffled", ordered, shuffle_labels(truth, points)),
        ("time_shuffled", shuffled, truth),
    ):
        mass = slots.weights(points.assign(condition=y), class_balanced=True)
        coefficient, proof = r10.balanced_offset_fit(x, np.zeros(len(truth)), y, mass, c)
        weights[name] = torch.as_tensor(coefficient, device=measured.device)
        audit[name] = proof | dict(feature_sha256=r8.DIGEST(x), target_sha256=r8.DIGEST(y))
    return dict(scale=scale, weights=weights), audit


def hard_q(runtime, points, slope, teacher):
    words = runtime.ids[points.index.to_numpy()]
    values = r10.assignment.theta_predictions(words[:, :2].cpu().numpy(), slope, runtime.books[0], runtime.device)
    return coordinates_q(values[..., None], words, teacher)


def coordinates_q(values, words, teacher):
    scale, weights = teacher["scale"], teacher["weights"]
    xyz = r10.centered_coordinates(values, scale)
    shuffled = r10.centered_coordinates(values, scale, words=words, kind="order_shuffled")
    mean = r10.centered_coordinates(values, scale, kind="mean_only")
    return ({key: xyz @ beta for key, beta in weights.items()} |
            {"replay_order": shuffled @ weights["true"], "replay_mean": mean @ weights["true"]})


def fit_scales(scope, branch, temperature, q, c):
    """Only each unit template's scalar is estimated against the fixed held base score."""
    origin = branch.loc[scope.id].to_numpy() / temperature
    truth = scope.condition.eq(trainer.ordered.TASKS[TASK][1]).astype(int).to_numpy()
    weights = slots.weights(scope, class_balanced=True)
    gains, proof = {}, {}
    for name in TEACHERS:
        feature = q.loc[scope.id, name].to_numpy()
        gain = r10.fit_fixed_direction_weight(feature, origin, truth, weights, c)
        margins = (origin, origin + feature, origin + gain * feature)
        losses = [float(weights @ (np.logaddexp(0., x) - truth * x)) for x in margins]
        if losses[2] > losses[0] + 1e-10:
            raise ValueError("the convex scalar failed its exact branch-off comparison")
        gains[name] = gain
        proof[name] = dict(gain=gain, zero_nll=losses[0], unit_nll=losses[1], learned_nll=losses[2])
    return gains, proof


def nominal_source(parent, spec, panel, runtime, outer, old_spec, prior, seed, fold):
    result = r10.outer_reference(panel, runtime, outer, old_spec, prior, seed, fold, parent)
    outputs, heat, certificates, record, source, signature = result
    if source is None:
        folder = r9.HISTORICAL / parent / f"seed_{seed}" / f"fold_{fold}"
        table = folder / "calibration_oof.csv.gz"
        if file_sha256(table) != record["files"][table.name]:
            raise ValueError("independent historical OOF table changed after release")
        source = pd.read_csv(table, dtype={"subject": str, "id": str})
        source["component"] = source.component.str.removeprefix("historical_")
    fit, _ = outer[TASK]
    fit_rows, held_rows = zip(*trainer.full.person_folds(fit, spec["inner_folds"]), strict=True)
    branch, ancestry = r8.exact_oof(record, source, fit_rows, held_rows, TASK)
    return outputs, heat, certificates, branch, dict(oof=signature, cohorts=ancestry)


def inner_templates(panel, bands, split, grids, roster, reader_receipts, scope, root, fold, device, parent, c):
    q = {arm: [] for arm in grids}
    audit = []
    for inner, (fit, checked) in enumerate(split[TASK]):
        fit_by_task = {task: cohorts[inner][0] for task, cohorts in split.items()}
        checked_by_task = {task: cohorts[inner][1] for task, cohorts in split.items()}
        folder = root / "inner" / f"fold_{fold}" / f"inner_{inner}"
        receipt = trainer.decision.a5.read(folder / "summary.json")
        encoder = folder / "encoder.pt"
        if file_sha256(encoder) != receipt["files"][encoder.name]:
            raise ValueError("signed inner emitter map changed")
        state = torch.load(encoder, weights_only=True, map_location=device)
        slope = state["maps"][TASK]["slope"]
        teacher, proof = fit_teacher(r10.native_theta(bands, fit, device), fit, c)
        for arm in grids:
            if arm == "historical":
                runtime = roster[arm]
            else:
                asset = load_inner_assignment_panel(panel, fold, inner, arm, folder, fit_by_task, checked_by_task,
                                                    parent=parent)
                exact = asset[4]
                stamp = dict(folder=str(folder.relative_to(ROOT)), receipt_sha256=file_sha256(folder / "summary.json"),
                             assignment_arm=arm, tokenizer_sha256=exact["tokenizer_sha256"],
                             exact_assignment_grid=exact["exact_assignment_grid"], task_hard_ids=exact["task_hard_ids"])
                if any(signed["calibration_readers"][arm][inner]["inner_input"] != stamp for signed in reader_receipts):
                    raise ValueError("inner θ features and ordinary logits require precisely the same integer grid")
                runtime = trainer.DevicePanel(asset, device)
            features = hard_q(runtime, checked, slope, teacher)
            q[arm].append(pd.DataFrame({key: features[key].cpu().numpy() for key in TEACHERS}, index=checked.id))
        audit.append(dict(inner=inner, fit=r8.DIGEST(fit.id.to_numpy(dtype=str)), held=r8.DIGEST(checked.id.to_numpy(dtype=str)),
                          encoder_sha256=file_sha256(encoder), teacher=proof))
    values = {arm: pd.concat(blocks, verify_integrity=True) for arm, blocks in q.items()}
    if any(set(table.index) != set(scope.id) for table in values.values()):
        raise ValueError("scalar OOF features must cover the outer fitting events exactly once")
    return values, audit


@torch.inference_mode()
def fit_fold(parent, fold, device, pilot):
    clock = time.monotonic()
    spec = contract()
    old, before, earlier, grid_root, nested_root, r10_config = r10.downstream_scope(parent)
    seeds = spec["parents"][parent][:1] if pilot else spec["parents"][parent]
    output = OUT / parent / ("pilot" if pilot else "fit") / f"fold_{fold}"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("retain completed shared-teacher scores")
        panel, codes = rank.load_training_panel(r10.independent_assets) if parent == "independent" else rank.load_training_panel()
        bands, measurement = r10.bound_training_bands(panel, parent)
        outer = {task: folds[fold] for task, folds in rank.each_fold(panel[0], len(spec["outer_folds"])).items()}
        scope, held = outer[TASK]
        split = {task: trainer.full.person_folds(fit, spec["inner_folds"]) for task, (fit, _) in outer.items()}
        grids = {"historical": panel, **r10.emitted_panels(panel, fold, grid_root)}
        roster = {arm: trainer.DevicePanel(asset, device) for arm, asset in grids.items()}
        source = {seed: r10.nested_reader_source(seed, fold, old, panel, nested_root) for seed in seeds}
        signed = [record for record, _, _ in source.values()]
        inner_q, inner = inner_templates(panel, bands, split, grids, roster, signed, scope, grid_root, fold, device,
                                         parent, spec["teacher_C"])
        _, _, release = r10.assignment.read_grid(grid_root / f"fold_{fold}", panel, fold)
        encoder = grid_root / f"fold_{fold}" / "encoder.pt"
        state = torch.load(encoder, weights_only=True, map_location=device)
        emission = state["maps"][TASK]
        if (emission["fit_subjects"] != sorted(scope.subject.unique()) or emission["held_subjects"] != sorted(held.subject.unique())
                or file_sha256(encoder) != release["files"][encoder.name]):
            raise ValueError("shared teacher's exact slope belongs to a different cohort")
        slope = emission["slope"]
        teacher, objective = fit_teacher(r10.native_theta(bands, scope, device), scope, spec["teacher_C"])
        measured = r10.centered_coordinates(r10.native_theta(bands, held, device), teacher["scale"]) @ teacher["weights"]["true"]
        q_true, task_rows, checkpoints, ancestry, nominal_held = [], [], {}, {}, {}
        q_held = {arm: hard_q(runtime, held, slope, teacher) for arm, runtime in roster.items()}
        for arm, q in q_held.items():
            q_true.append(held[rank.EVENT].assign(arm=arm, seed=seeds[0], map="shared_teacher_fixed_emitter",
                                                q_hard=q["true"].cpu().numpy(), q_measured=measured.cpu().numpy()))
        inner_fit, inner_held = zip(*split[TASK], strict=True)
        for seed in seeds:
            nominal, heat, proof, historical, history = nominal_source(parent, spec, panel, roster["historical"],
                                                                       outer, before, earlier, seed, fold)
            official, raw, sha = source[seed]
            checkpoints[seed] = {}
            ancestry[seed] = dict(historical=history, exact_oof_sha256=sha, arms={})
            older = ROOT / old["output"] / "fit" / f"seed_{seed}" / f"fold_{fold}"
            older_record = trainer.decision.a5.read(older / "summary.json")
            predictions_path = older / "predictions.csv.gz"
            if (older_record["config_sha256"] != file_sha256(r10_config) or older_record["scope"] != spec["scope"]
                    or older_record["seed"] != seed or older_record["fold"] != fold or older_record.get("parent", "original") != parent
                    or file_sha256(predictions_path) != older_record["files"][predictions_path.name]):
                raise ValueError("earlier conditional teacher is outside the exact signed R10 fit")
            older_rows = pd.read_csv(predictions_path).query('method.str.endswith("_fixed_emitter_teacher")', engine="python")
            task_rows.append(older_rows.assign(seed=seed, fold=fold))
            ancestry[seed]["fixed_r9_receipt_sha256"] = file_sha256(older / "summary.json")
            for task, (_, points) in outer.items():
                head = nominal["baseline32"][task].to(device)
                if task == TASK:
                    head = head / heat["baseline32"]
                task_rows.append(rank.event_scores(points, task, "old_calibrated32", head.mean(1).cpu()).assign(seed=seed, fold=fold))
            for arm, runtime in roster.items():
                q = q_held[arm]
                if arm == "historical":
                    heads = {task: value.to(device) for task, value in nominal["baseline8"].items()}
                    branch, temperature, base = historical, heat["baseline8"], proof["baseline8"]
                else:
                    heads, base = r10.nominal_from_grid(grids[arm], runtime, outer, arm, seed, fold, official, parent)
                    arc = raw.loc[raw.component.eq(arm)].assign(component="baseline8")
                    record = {"calibration_readers": {"baseline": official["calibration_readers"][arm]}}
                    branch, _ = r8.exact_oof(record, arc, inner_fit, inner_held, TASK)
                    temperature = official["temperatures"][arm][TASK]["temperature"]
                scalar, calibration = fit_scales(scope, branch, temperature, inner_q[arm], spec["scale_C"])
                ancestry[seed]["arms"][arm] = dict(base=base, temperature=temperature, calibration=calibration)
                checkpoints[seed][arm] = dict(scalar=scalar, base=base, temperature=temperature)
                nominal_held[seed, arm] = heads[TASK] / temperature
                increments = dict(zero=q["replay_mean"], unit=q["true"], learned=scalar["true"] * q["true"],
                                  target_shuffled=scalar["target_shuffled"] * q["target_shuffled"],
                                  time_shuffled=scalar["time_shuffled"] * q["time_shuffled"],
                                  replay_order=scalar["true"] * q["replay_order"],
                                  replay_mean=scalar["true"] * q["replay_mean"])
                for task, (_, points) in outer.items():
                    head = heads[task] / temperature if task == TASK else heads[task]
                    for name, margin in increments.items():
                        refined = r10.EEGMarginOffset.offset_heads(head, margin) if task == TASK else head
                        torch.testing.assert_close(refined[:, 1], head[:, 1], rtol=0, atol=0)
                        if task != TASK or name in ("zero", "replay_mean"):
                            torch.testing.assert_close(refined, head, rtol=0, atol=0)
                        method = f"{arm}_{name}"
                        result = rank.event_scores(points, task, method, refined.mean(1).cpu()).assign(seed=seed, fold=fold)
                        if task == TASK:
                            result["residual_margin"] = margin.cpu().numpy()
                        task_rows.append(result)
        everything = pd.concat(task_rows, ignore_index=True)
        archive = output / "shared_teacher.pt"
        trainer.ordered.fixed.checkpoint(archive, dict(
            scale=teacher["scale"].cpu(), weights={name: value.cpu() for name, value in teacher["weights"].items()},
            slope=slope.cpu(), grids=checkpoints, encoder_sha256=file_sha256(encoder),
        ))
        restored = torch.load(archive, weights_only=True, map_location=device)
        for arm, runtime in roster.items():
            same_q = hard_q(runtime, held, restored["slope"], restored)
            for seed in seeds:
                event = everything.loc[everything.method.eq(f"{arm}_learned") & everything.task.eq(TASK) & everything.seed.eq(seed)]
                exact = same_q["true"] * restored["grids"][seed][arm]["scalar"]["true"]
                np.testing.assert_array_equal(event.residual_margin.to_numpy(), exact.cpu().numpy())
                logits = r10.EEGMarginOffset.offset_heads(nominal_held[seed, arm], exact).mean(1).cpu().numpy()
                np.testing.assert_array_equal(event[["logit_0", "logit_1"]].to_numpy(), logits)
        people = pd.concat([rank.metrics(block).assign(seed=seed, fold=fold)
                            for seed, block in everything.groupby("seed")], ignore_index=True)
        files = {"predictions.csv.gz": everything, "people.csv": people, "q.csv.gz": pd.concat(q_true, ignore_index=True)}
        for name, frame in files.items():
            trainer.full.csv_atomic(frame, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", parent=parent, scope=spec["scope"], fold=fold, seeds=seeds, pilot=pilot, ancestry=ancestry,
            teacher=objective, inner=inner, measurements=measurement, codes=codes, restore_verified=True,
            config_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(__file__),
            files={name: file_sha256(output / name) for name in (*files, archive.name)},
            seconds=time.monotonic() - clock, invocation=os.environ.get("INVOCATION_ID"),
        ))
    return output


def summarize(parent):
    spec = contract()
    folder = OUT / parent
    output = folder / "evidence"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("completed pooled shared-teacher evidence is retained")
        parts, q, witnesses, scale_rows = [], [], {}, []
        for i in spec["outer_folds"]:
            release = folder / "fit" / f"fold_{i}"
            manifest = release / "summary.json"
            proof = trainer.decision.a5.read(manifest)
            if (proof["status"] != "completed" or proof["pilot"] or proof["fold"] != i or proof["parent"] != parent
                    or proof["seeds"] != spec["parents"][parent] or file_sha256(CONFIG) != proof["config_sha256"]
                    or any(file_sha256(release / name) != digest for name, digest in proof["files"].items())):
                raise ValueError("pooled shared teacher requires exact complete fold releases")
            parts.append(pd.read_csv(release / "people.csv"))
            q.append(pd.read_csv(release / "q.csv.gz"))
            witnesses[i] = file_sha256(manifest)
            for seed, record in proof["ancestry"].items():
                for arm, exact in record["arms"].items():
                    for teacher, scores in exact["calibration"].items():
                        scale_rows.append(dict(seed=int(seed), fold=i, arm=arm, teacher=teacher, **scores))
        contrasts = tuple((f"{arm}_learned", f"{arm}_{control}") for arm in GRIDS
                          for control in ("zero", "unit", "target_shuffled", "time_shuffled", "replay_order")) + tuple(
            ("theta_learned", ref) for ref in ("historical_zero", "old_calibrated32", "historical_learned",
                                               "nearest_learned", "matched_learned", "shuffled_learned",
                                               "theta_fixed_emitter_teacher")
        )
        reports = rank.compare_summaries(pd.concat(parts, ignore_index=True), contrasts)
        reports |= {"scales.csv": pd.DataFrame(scale_rows),
                    "q_people.csv": r10.score_fixed_q_stats(pd.concat(q, ignore_index=True))}
        for name, frame in reports.items():
            trainer.full.csv_atomic(frame, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", parent=parent, scope=spec["scope"], sources=witnesses,
            config_sha256=file_sha256(CONFIG), files={name: file_sha256(output / name) for name in reports},
        ))
    return output


def synthetic():
    contract()
    rng = np.random.default_rng(72)
    points = pd.DataFrame(dict(task=TASK, split="train", subject=np.repeat(["one", "two", "three"], 14),
                               dataset="fixture", condition=["BL", "WG"] * 21, id=[str(i) for i in range(42)]))
    labels = points.condition.eq("WG").to_numpy(dtype=int)
    x = torch.as_tensor(rng.normal(0., 0.3, (42, 4, 15, 1)))
    x[:, :, :5] += torch.as_tensor(labels, dtype=x.dtype)[:, None, None, None]
    words = torch.randint(128, (42, 4, 4, 15))
    teacher, _ = fit_teacher(x, points, .1)
    synthetic_q = coordinates_q(x, words, teacher)
    np.testing.assert_array_equal(synthetic_q["replay_mean"].numpy(), np.zeros(len(x)))
    offset = pd.Series(0., index=points.id)
    data = pd.DataFrame({name: synthetic_q[name].numpy() for name in TEACHERS}, index=points.id)
    gains, _ = fit_scales(points, offset, 1., data, .1)
    assert gains["true"] > 0
    gain_reverse = r10.fit_fixed_direction_weight(-data["true"], offset, labels, slots.weights(points, class_balanced=True), .1)
    assert gain_reverse == 0.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "pilot", "fit", "summarize"))
    parser.add_argument("--parent", choices=("original", "independent"), default="original")
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "synthetic":
        synthetic()
        print("Shared measured teacher, true-shape hard EEG lesions and scalar checks passed")
    elif args.stage == "summarize":
        print(summarize(args.parent), flush=True)
    else:
        print(fit_fold(args.parent, args.fold, args.device, args.stage == "pilot"), flush=True)
