"""Fit score scales for the prospective R12 secondary using its exact held-person grids."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import fit_four_stream_shared_theta_deployment as primary
import score_four_stream_theta_constrained_shared_teacher as scorer
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256

ROOT, RUN, r10 = primary.ROOT, primary.RUN, primary.r10
trainer, rank, shared = primary.trainer, primary.rank, primary.shared
CONFIG = primary.CONFIG.with_name("four_stream_constrained_theta_deployment_v1.yaml")
GRIDS = ("constrained", "rotated_constrained")
MA = "mental_arithmetic"


def folder(parent, seed):
    return primary.OUT / f"r12_{parent}_{seed}"


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    prior = primary.contract()[0]
    if (cfg["family"] != prior["family"] or cfg["epoch"] != prior["epoch"] or tuple(cfg["grids"]) != GRIDS
            or cfg["scope"] != prior["scope"] or cfg["parents"] != {"original": [1201, 1217], "independent": [1201, 1217]}):
        raise ValueError("only shared θ on the prospectively declared R12 partner is deployable")
    return cfg


def admission():
    cfg = contract()
    registered = RUN / cfg["admission"]
    scope = trainer.decision.a5.read(registered)
    if scope["status"] != "registered_before_development":
        raise ValueError("the secondary rule must precede all development")
    proofs, tests = {}, {}
    for parent in cfg["parents"]:
        options = scorer.contract(parent)[0]
        root = ROOT / options["output"] / "evidence"
        path, scores = root / "summary.json", root / "contrasts.csv"
        receipt = trainer.decision.a5.read(path)
        if (receipt["status"] != "completed" or receipt["scope"] != shared.contract()["scope"]
                or receipt["config_sha256"] != file_sha256(scorer.CONFIG) or receipt["files"][scores.name] != file_sha256(scores)):
            raise ValueError("the predeclared R12 selection must use exact grouped held evidence")
        rows = pd.read_csv(scores)
        group = "within_person_mean" if parent == "original" else "1201"
        result = rows.loc[rows.task.eq(shared.TASK) & rows.arm.eq("constrained_learned") & rows.seed.astype(str).eq(group)]
        comparisons = result.set_index("reference")[["delta_ba", "delta_nll"]]
        tests[parent] = comparisons.to_dict("index")
        proofs[parent] = file_sha256(path)
    old = tests["original"]
    independent = tests["independent"]
    if (old["r10_historical_zero"]["delta_ba"] < .02 or old["r10_historical_zero"]["delta_nll"] > 0.
            or old["r10_theta_learned"]["delta_ba"] <= 0. or old["r10_theta_learned"]["delta_nll"] > 0.
            or independent["r10_historical_zero"]["delta_ba"] <= 0.
            or independent["rotated_constrained_learned"]["delta_ba"] <= 0.):
        raise ValueError("the locked secondary candidate missed the prospective held-person threshold")
    return dict(rule_sha256=file_sha256(registered), held_evidence_sha256=proofs, shared_path="constrained_learned",
                matching_comparisons=tests)


def held_fold(parent, seed, fold, panel, device, opts):
    repeat = parent == "independent" and seed == 1217
    spec, _, _, _, grid_root, _, config_path = scorer.contract(parent, repeat=repeat)
    groups = rank.each_fold(panel[0], len(spec["outer_folds"]))
    output = ROOT / spec["output"] / "fit" / f"fold_{fold}"
    summary = output / "summary.json"
    proof = trainer.decision.a5.read(summary)
    predictions = output / "predictions.csv.gz"
    if (proof["status"] != "completed" or proof["scope"] != spec["scope"] or proof["parent"] != parent
            or proof["fold"] != fold or proof["config_sha256"] != file_sha256(config_path)
            or proof["files"][predictions.name] != file_sha256(predictions)):
        raise ValueError("full R12 score calibration requires the selected signed held-person predictions")
    tested = pd.read_csv(predictions, dtype={"subject": str, "id": str}).query("seed == @seed")
    teacher_root = shared.OUT / parent / "fit" / f"fold_{fold}"
    teacher_path = teacher_root / "shared_teacher.pt"
    teacher_proof = trainer.decision.a5.read(teacher_root / "summary.json")
    if (file_sha256(teacher_path) != teacher_proof["files"][teacher_path.name]
            or file_sha256(teacher_root / "summary.json") != proof["r10_teacher_sha256"]):
        raise ValueError("R12 needs the same signed R10 fold-local measured template")
    pack = torch.load(teacher_path, map_location=device, weights_only=True)
    values, margins = {}, {}
    for grid in opts["grids"]:
        grids = scorer.constraint.load_constrained_panel(panel, fold, grid, grid_root / f"fold_{fold}", parent=parent)
        active = trainer.DevicePanel(grids, device)
        q = shared.hard_q(active, groups[shared.TASK][fold][1], pack["slope"], pack)
        shape = proof["scores"][str(seed)]["grids"][grid]
        selected = shape["ordinary"]
        nominal_path = ROOT / selected["receipt"]
        snapshot = nominal_path.parent / "predictions.csv"
        if (selected["fit_sha256"] != file_sha256(nominal_path)
                or selected["predictions_sha256"] != file_sha256(snapshot)):
            raise ValueError("the R12 raw ordinary score file differs from the exact held reader")
        prior = pd.read_csv(snapshot, dtype={"subject": str, "id": str}).query("output == 'fused' and epoch == 8")
        for task, folds in groups.items():
            train, held = folds[fold]
            cut = prior.loc[prior.task.eq(task)].set_index("id", verify_integrity=True).loc[held.id].reset_index()
            pd.testing.assert_frame_equal(cut[rank.EVENT], held[rank.EVENT].reset_index(drop=True))
            if set(train.subject) & set(held.subject):
                raise ValueError("held person included in her own R12 certificate")
            raw = cut[["logit_0", "logit_1"]].to_numpy()
            expected = tested.loc[tested.task.eq(task) & tested.method.eq(f"{grid}_zero")].set_index("id").loc[held.id]
            factor = shape["temperature"]["temperature"] if task == shared.TASK else 1.
            np.testing.assert_allclose(raw / factor, expected[["logit_0", "logit_1"]], rtol=4e-5, atol=6e-7)
            margins[grid, task] = pd.Series(np.diff(raw, axis=1).ravel(), index=held.id)
        check = tested.loc[tested.task.eq(shared.TASK) & tested.method.eq(f"{grid}_learned")]
        held = groups[shared.TASK][fold][1]
        np.testing.assert_allclose(q["true"].cpu().numpy() * shape["gamma"]["true"],
                                   check.set_index("id").loc[held.id].q, rtol=2e-8, atol=2e-8)
        values[grid] = pd.DataFrame({key: q[key].cpu().numpy() for key in shared.TEACHERS}, index=held.id)
    return values, margins, file_sha256(summary)


@torch.inference_mode()
def prepare(parent, seed, device):
    from score_four_stream_theta_constrained_train import full_folder, load_full_constrained_panel

    cfg = contract()
    if seed not in cfg["parents"][parent]:
        raise ValueError("unsupported trained R12 cell")
    criterion = admission()
    panel = r10.assignment.training_panel(parent)
    canonical = full_folder(parent)
    path = canonical / "summary.json"
    provenance = trainer.decision.a5.read(path)
    state = canonical / "encoder.pt"
    if (provenance["status"] != "completed" or provenance["parent"] != parent or provenance["tokenizer"] != panel[-1]
            or provenance["files"][state.name] != file_sha256(state)):
        raise ValueError("constrained input must use the exact signed full-train encoder")
    source = primary.OUT / parent
    current_receipt = trainer.decision.a5.read(source / "summary.json")
    current_state = source / "theta_head.pt"
    if current_receipt["theta_head_sha256"] != file_sha256(current_state):
        raise ValueError("the physically calibrated full-train R10 teacher buffer changed")
    model = torch.load(current_state, map_location="cpu", weights_only=True)
    encoder = torch.load(state, map_location="cpu", weights_only=True)
    torch.testing.assert_close(model["slope"], encoder["native_state"]["maps"][shared.TASK]["slope"], rtol=0, atol=0)
    all_grids = {arm: load_full_constrained_panel(panel, parent, arm, canonical) for arm in cfg["grids"]}
    model["train_code_identity"] = {grid: value[-1] for grid, value in all_grids.items()}
    result = folder(parent, seed)
    with owner_lock(result):
        if (result / "summary.json").exists():
            raise FileExistsError("retain the fitted R12 calibration")
        q_blocks, b_blocks, signatures = {}, {}, {}
        for fold in shared.contract()["outer_folds"]:
            q, raw, sha = held_fold(parent, seed, fold, panel, device, cfg)
            for arm, rows in q.items():
                q_blocks.setdefault(arm, []).append(rows)
            for key, margins in raw.items():
                b_blocks.setdefault(key, []).append(margins)
            signatures[fold] = sha
        points = {task: panel[0].loc[panel[0].task.eq(task)] for task in trainer.TASKS}
        options, ma_calibrations, features = {}, {}, {}
        for arm, rows in q_blocks.items():
            people = points[shared.TASK]
            q = pd.concat(rows, verify_integrity=True).loc[people.id]
            raw = pd.concat(b_blocks[arm, shared.TASK], verify_integrity=True).loc[people.id]
            ma_raw = pd.concat(b_blocks[arm, MA], verify_integrity=True).loc[points[MA].id]
            temperature, _ = rank.fit_temperature(people, raw.to_numpy(), shared.TASK)
            ma_fit, _ = rank.fit_temperature(points[MA], ma_raw.to_numpy(), MA)
            gains, audit = shared.fit_scales(people, raw, temperature["temperature"], q, shared.contract()["scale_C"])
            options[arm] = dict(temperature=temperature["temperature"], gains=gains, objective=audit,
                                calibration=temperature)
            ma_calibrations[arm] = dict(temperature=ma_fit["temperature"], proof=ma_fit,
                                        margin_sha256=shared.r8.DIGEST(ma_raw.to_numpy()), events=len(ma_raw))
            features[arm] = dict(raw_margin_sha256=shared.r8.DIGEST(raw.to_numpy()),
                                 theta_features_sha256=shared.r8.DIGEST(q.to_numpy()))
        model["scoring"] = {seed: options}
        for arm, asset in all_grids.items():
            runtime = trainer.DevicePanel(asset, device)
            teacher = {key: model[key].to(device) for key in ("scale", "slope")}
            teacher["weights"] = {key: values.to(device) for key, values in model["weights"].items()}
            q = shared.hard_q(runtime, points[shared.TASK], teacher["slope"], teacher)["true"]
            restored = primary.build_offset(model, runtime, seed, arm)
            words = runtime.ids[points[shared.TASK].index.to_numpy()]
            torch.testing.assert_close(restored.margin(words), options[arm]["gains"]["true"] * q, rtol=0, atol=0)
        output = result / "theta_head.pt"
        trainer.ordered.fixed.checkpoint(output, model)
        trainer.full.json_atomic(result / "summary.json", dict(
            status="prepared_train_only", scope=cfg["scope"], parent=parent, seed=seed, epoch=cfg["epoch"],
            model_family=cfg["family"], implementation=identities(), admitted=criterion,
            seed_grid_options=model["scoring"], ma_calibrations=ma_calibrations,
            theta_head_sha256=file_sha256(output), exact_training_input=model["train_code_identity"],
            proof=dict(
                proof_of_full_grids_sha256=file_sha256(path), r10_theta_state_sha256=file_sha256(current_state),
                outer_fold_sources=signatures, exact_Hb_c5_inherited_from_full_r10=provenance["R10_fit"],
                assigning_template_sha256=shared.r8.DIGEST(encoder["template"].numpy()),
                decision_teacher_coefficients_sha256=shared.r8.DIGEST(model["weights"]["true"].numpy()),
                q_and_nominal=features,
            ),
        ))
    return result


def identities():
    return dict(
        config_sha256=file_sha256(CONFIG), fit_source_sha256=file_sha256(__file__),
        forward_sha256=file_sha256(primary.forward.__file__), primary_fit_source_sha256=file_sha256(primary.__file__),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "fit"))
    parser.add_argument("--parent", choices=("original", "independent"), default="original")
    parser.add_argument("--seed", type=int, choices=(1201, 1217), default=1201)
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.stage == "synthetic":
        contract()
        primary.synthetic()
    else:
        print(prepare(a.parent, a.seed, a.device), flush=True)
