"""Score constrained θ reassignment with the locked standalone θ readout and native encoding q."""

import argparse
from functools import partial

import numpy as np
import pandas as pd
import torch
import yaml

import fit_four_stream_assignment_oof as nested
import score_four_stream_theta_constrained_assignment as constraint
from score_four_stream_theta_constrained_assignment_inner import load_inner_constrained_panel
import score_four_stream_theta_shared_teacher as shared
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256

r10, trainer, rank, TASK = shared.r10, shared.trainer, shared.rank, shared.TASK
CONFIG = constraint.CONFIG.with_name("four_stream_theta_constrained_shared_teacher_v1.yaml")
REPEAT_CONFIG = CONFIG.with_name("four_stream_theta_constrained_shared_teacher_repeat_v1.yaml")
OUT = constraint.OUT / "shared_teacher"


def contract(parent="original", *, repeat=False):
    cfg = yaml.safe_load(CONFIG.read_text())
    if parent == "independent":
        cfg = cfg | cfg["independent"] | {"parent": parent}
    path = REPEAT_CONFIG if repeat else CONFIG
    if repeat:
        extended = yaml.safe_load(path.read_text())
        if parent != "independent" or extended["scope"] != cfg["scope"] or extended["seeds"] != [1217]:
            raise ValueError("only the new corrected independent seed extends R12")
        cfg |= extended
    native, _ = constraint.contract(parent)
    args = dict(repeat=True) if repeat else {}
    ordinary, _, _, tags, _, _, nested_root, grid_root, _, loader = nested.contract(parent, "constrained", **args)
    suffix = ("shared_teacher_repeat" if repeat else OUT.name)
    if (trainer.ROOT / cfg["output"] != grid_root / suffix or cfg["scope"] != ordinary["scope"]
            or cfg["seeds"] != ordinary["reader_seeds"] or cfg["outer_folds"] != native["folds"]
            or cfg["grids"] != ordinary["assignment_arms"] or cfg["parent"] != parent
            or cfg["components"] != ["zero", "learned", "replay_order", "encoder_unit", "encoder_learned"]):
        raise ValueError("the secondary score must use the registered constrained reader and controls")
    return cfg, ordinary, tags, nested_root, grid_root, loader, path


def actual_heads(asset, points, folder, signed, device):
    receipt = trainer.get_receipt(folder)
    identity = receipt["identity"]
    source = folder / f"model_epoch_{r10.EPOCH}.pt"
    if (identity["panel"] != asset[-1] or identity["scope"] != "held_training_person"
            or file_sha256(folder / "fit.json") != signed["fit_sha256"]
            or file_sha256(source) != signed["checkpoint_sha256"]):
        raise ValueError("the actual held reader and integer grid do not match its inner scores")
    stored = trainer.full.load_local_fit(source)
    if stored["identity"] != identity or stored["epoch"] != r10.EPOCH:
        raise ValueError("invalid frozen held-reader state")
    _, _, base = trainer.contract(identity["phase_config"])
    mod = trainer.make_model(base, identity["design"], identity["seed"]).to(device)
    trainer.restore_weights(mod, stored)
    runtime = trainer.DevicePanel(asset, device)
    replay = trainer.decision.predict(mod, runtime, TASK, points.index.to_numpy(), 32).to(device)
    archive = pd.read_csv(folder / "predictions.csv", dtype={"id": str})
    selected = archive.loc[archive.task.eq(TASK) & archive.epoch.eq(r10.EPOCH) & archive.output.eq("fused")]
    plus = selected.set_index("id").loc[points.id][["logit_0", "logit_1"]]
    np.testing.assert_allclose(replay.mean(1).cpu().numpy(), plus.to_numpy(), rtol=4e-5, atol=6e-6)
    return mod, runtime, replay


def coordinates(runtime, points, emitter, teacher):
    words = runtime.ids[points.index.to_numpy()]
    estimate = r10.assignment.theta_predictions(words[:, :2].cpu().numpy(), emitter["slope"], runtime.books[0], runtime.device)
    q = shared.coordinates_q(estimate[..., None], words, teacher)
    q["encoder"] = (estimate * emitter["template"]).sum((1, 2))
    return q


@torch.inference_mode()
def score(fold, device, parent, repeat):
    cfg, ordinary, tags, nested_root, grid_root, loader, path = contract(parent, repeat=repeat)
    spec = shared.contract()
    output = trainer.ROOT / cfg["output"] / "fit" / f"fold_{fold}"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("retain exact R12 shared teacher evidence")
        panel, lineage = rank.load_training_panel(loader)
        bands, measured = r10.bound_training_bands(panel, parent)
        outer = {task: values[fold] for task, values in rank.each_fold(panel[0], len(cfg["outer_folds"])).items()}
        fit, held = outer[TASK]
        inner = {task: trainer.full.person_folds(rows, ordinary["inner_folds"]) for task, (rows, _) in outer.items()}
        nominal = {seed: r10.nested_reader_source(seed, fold, cfg, panel, nested_root) for seed in cfg["seeds"]}
        paths = shared.OUT / parent / "fit" / f"fold_{fold}"
        predecessor = trainer.decision.a5.read(paths / "summary.json")
        if (predecessor["status"] != "completed" or predecessor["pilot"] or predecessor["fold"] != fold
                or predecessor["scope"] != cfg["scope"] or predecessor["config_sha256"] != file_sha256(shared.CONFIG)
                or any(file_sha256(paths / name) != predecessor["files"][name]
                       for name in ("people.csv", "shared_teacher.pt"))):
            raise ValueError("R12 needs the same exact standalone teacher and primary nominee on R10")
        teacher = torch.load(paths / "shared_teacher.pt", map_location=device, weights_only=True)
        compare_path = paths
        if repeat:
            import score_four_stream_theta_shared_teacher_repeat as last

            compare_path = last.OUT / "fit" / f"fold_{fold}"
            repeated = trainer.decision.a5.read(compare_path / "summary.json")
            if (repeated["prior_teacher_sha256"] != file_sha256(paths / "summary.json")
                    or repeated["seed"] != 1217 or repeated["scope"] != cfg["scope"]
                    or repeated["config_sha256"] != file_sha256(last.CONFIG)
                    or repeated["files"]["people.csv"] != file_sha256(compare_path / "people.csv")):
                raise ValueError("the R12 repeat must compare against the exact corrected-independent R10 repeat")
        controls = pd.read_csv(compare_path / "people.csv")
        if repeat:
            controls = controls.assign(seed=1217, fold=fold)
        controls = controls.loc[controls.method.isin(("theta_learned", "historical_zero", "old_calibrated32"))].copy()
        controls["method"] = "r10_" + controls.method
        physical = grid_root / f"fold_{fold}"
        encoder = torch.load(physical / "encoder.pt", map_location=device, weights_only=True)
        if encoder["fitting_people"] != sorted(fit.subject.unique()) or not torch.equal(encoder["slope"], teacher["slope"]):
            raise ValueError("R12 outer deployment expects the identical R10 fit-only physical map")
        columns = ("true", "encoder")
        arm_values = {grid: [] for grid in cfg["grids"]}
        for i, (fitted, selected) in enumerate(inner[TASK]):
            train_by_task = {task: values[i][0] for task, values in inner.items()}
            held_by_task = {task: values[i][1] for task, values in inner.items()}
            inner_path = grid_root / "inner" / f"fold_{fold}" / f"inner_{i}" / "encoder.pt"
            inner_encoder = torch.load(inner_path, map_location=device, weights_only=True)
            taught, _ = shared.fit_teacher(r10.native_theta(bands, fitted, device), fitted, spec["teacher_C"])
            for grid in cfg["grids"]:
                loader_inner = partial(load_inner_constrained_panel, parent=parent)
                panel_i, stamp = nested.inner_source(loader_inner, panel, fold, i, grid, train_by_task,
                                                     held_by_task, grid_root)
                if (any(score["calibration_readers"][grid][i]["inner_input"] != stamp for score, _, _ in nominal.values())
                        or file_sha256(inner_path) != panel_i[-1]["exact_assignment_grid"]["physical_encoder"]):
                    raise ValueError("the R12 inner reader and physical input differ")
                computed = coordinates(trainer.DevicePanel(panel_i, device), selected, inner_encoder, taught)
                arm_values[grid].append(pd.DataFrame({key: computed[key].cpu().numpy() for key in columns}, index=selected.id))
        in_q = {grid: pd.concat(parts, verify_integrity=True).loc[fit.id] for grid, parts in arm_values.items()}
        draw_audit, predictions = {}, []
        train, check = zip(*inner[TASK], strict=True)
        truth = fit.condition.eq(trainer.ordered.TASKS[TASK][1]).astype(int).to_numpy()
        weight = r10.slots.weights(fit, class_balanced=True)
        for seed, (record, archive, proof) in nominal.items():
            draw_audit[seed] = dict(nested_oof_sha256=proof, grids={})
            for grid in cfg["grids"]:
                needed = archive.loc[archive.component.eq(grid)].assign(component="baseline8")
                calibrated = {"calibration_readers": {"baseline": record["calibration_readers"][grid]}}
                offsets, checks = shared.r8.exact_oof(calibrated, needed, train, check, TASK)
                raw = offsets.loc[fit.id].to_numpy()
                t, _ = rank.fit_temperature(fit, raw, TASK)
                temperature = t["temperature"]
                gamma = {key: r10.fit_fixed_direction_weight(in_q[grid][key], raw / temperature, truth, weight, spec["scale_C"])
                         for key in columns}
                active = constraint.load_constrained_panel(panel, fold, grid, physical, parent=parent)
                folder = trainer.fit_directory(parent, ordinary["reader_arm"], seed, fold, tag=tags[grid])
                base, runtime, scores = actual_heads(active, held, folder, record["outer_readers"][grid], device)
                held_q = coordinates(runtime, held, encoder, teacher)
                condition = dict(zero=held_q["replay_mean"], learned=gamma["true"] * held_q["true"],
                                 replay_order=gamma["true"] * held_q["replay_order"],
                                 encoder_unit=held_q["encoder"], encoder_learned=gamma["encoder"] * held_q["encoder"])
                for task, (_, points) in outer.items():
                    first = (scores / temperature if task == TASK else
                             trainer.decision.predict(base, runtime, task, points.index.to_numpy(), 32).to(device))
                    for name, residual in condition.items():
                        chosen = r10.EEGMarginOffset.offset_heads(first, residual) if task == TASK else first
                        torch.testing.assert_close(chosen[:, 1], first[:, 1], rtol=0, atol=0)
                        result = rank.event_scores(points, task, f"{grid}_{name}", chosen.mean(1).cpu())
                        predictions.append(result.assign(seed=seed, fold=fold, q=0. if task != TASK else residual.cpu().numpy()))
                draw_audit[seed]["grids"][grid] = dict(temperature=t, gamma=gamma, inner_support=checks,
                                                       ordinary=record["outer_readers"][grid])
        scores = pd.concat(predictions, ignore_index=True)
        people = pd.concat([rank.metrics(group).assign(seed=seed, fold=fold) for seed, group in scores.groupby("seed")]
                           + [controls], ignore_index=True)
        files = {"predictions.csv.gz": scores, "people.csv": people}
        for name, rows in files.items():
            trainer.full.csv_atomic(rows, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", scope=cfg["scope"], fold=fold, parent=parent, panel=lineage, measured=measured,
            config_sha256=file_sha256(path), implementation_sha256=file_sha256(__file__),
            scores=draw_audit, r10_teacher_sha256=file_sha256(paths / "summary.json"),
            r12_encoder_sha256=file_sha256(physical / "encoder.pt"),
            files={name: file_sha256(output / name) for name in files},
        ))
    return output


def summarize(parent, repeat):
    cfg, _, _, _, _, _, config_path = contract(parent, repeat=repeat)
    home = trainer.ROOT / cfg["output"]
    values, proof = [], {}
    for fold in cfg["outer_folds"]:
        path = home / "fit" / f"fold_{fold}"
        record = trainer.decision.a5.read(path / "summary.json")
        if (record["status"] != "completed" or record["scope"] != cfg["scope"] or record["fold"] != fold
                or record["config_sha256"] != file_sha256(config_path)
                or file_sha256(path / "people.csv") != record["files"]["people.csv"]):
            raise ValueError("only complete exact R12 held scores can be pooled")
        values.append(pd.read_csv(path / "people.csv"))
        proof[fold] = file_sha256(path / "summary.json")
    methods = ("constrained_learned", "constrained_encoder_learned")
    comparisons = [(name, ref) for name in methods for ref in (
        "constrained_zero", "constrained_replay_order", "constrained_encoder_unit", "r10_theta_learned",
        "r10_historical_zero", "r10_old_calibrated32", "nearest_learned", "rotated_constrained_learned",
        "rotated_constrained_encoder_learned",
    )] + [(methods[0], methods[1])]
    all_scores = rank.compare_summaries(pd.concat(values, ignore_index=True), comparisons)
    path = home / "evidence"
    with owner_lock(path):
        if (path / "summary.json").exists():
            raise FileExistsError("preserve pooled constrained evidence")
        for name, table in all_scores.items():
            trainer.full.csv_atomic(table, path / name)
        trainer.full.json_atomic(path / "summary.json", dict(
            status="completed", scope=cfg["scope"], sources=proof, config_sha256=file_sha256(config_path),
            files={name: file_sha256(path / name) for name in all_scores},
        ))
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("synthetic", "fit", "summarize"))
    p.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--parent", default="original", choices=("original", "independent"))
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.stage == "synthetic":
        contract(a.parent, repeat=a.repeat)
        shared.synthetic()
        print("Constrained shared-readout protocol and proper-score scalar passed")
    elif a.stage == "fit":
        print(score(a.fold, a.device, a.parent, a.repeat), flush=True)
    else:
        print(summarize(a.parent, a.repeat), flush=True)
