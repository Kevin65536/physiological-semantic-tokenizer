"""Prepare a shared θ teacher for full-train R10 four-stream readers without development data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_theta_shared_teacher as shared
import score_four_stream_theta_deployment as prior
from run_dual_component_tokenizer import owner_lock
from src.foundation import four_stream_theta_deployment as forward
from src.utils.io import file_sha256

ROOT, RUN, r10 = shared.ROOT, shared.RUN, shared.r10
TASK, GRIDS, TEACHERS = shared.TASK, shared.GRIDS, shared.TEACHERS
trainer, rank, slots, r8 = shared.trainer, shared.rank, shared.slots, shared.r8
CONFIG = shared.CONFIG.with_name("four_stream_shared_theta_deployment_v1.yaml")
OUT = shared.OUT / "deployment"


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    previous = shared.contract()
    if (ROOT / cfg["output"] != OUT or cfg["family"] != "shared_theta" or cfg["task"] != TASK
            or cfg["epoch"] != previous["reader_epoch"] or tuple(cfg["grids"]) != GRIDS
            or cfg["parents"] != previous["parents"] or cfg["scope"] != prior.contract()["scope"]):
        raise ValueError("unexpected shared theta deployment data scope and hyperparameters")
    return cfg, previous


def identities():
    return dict(
        config_sha256=file_sha256(CONFIG), fit_source_sha256=file_sha256(__file__),
        shared_teacher_source_sha256=file_sha256(shared.__file__),
        shared_teacher_config_sha256=file_sha256(shared.CONFIG),
        forward_sha256=file_sha256(forward.__file__),
        loader_sha256=file_sha256(r10.assignment.__file__),
        ordinary_trainer_sha256=file_sha256(trainer.__file__),
    )


def build_offset(state, graph, seed, grid, teacher="true", *, gain=None):
    options = state["scoring"][seed][grid]
    return forward.SharedThetaOffset(state["lookup"], state["scale"], state["weights"][teacher],
                                     options["gains"][teacher] if gain is None else gain).to(graph.device)


def held_args(panel, parent, device, previous, group_root, seed, fold, scope):
    releases = shared.OUT / parent / "fit" / f"fold_{fold}"
    earlier, _, _, _, _, old_config = r10.downstream_scope(parent)
    old = ROOT / earlier["output"] / "fit" / f"seed_{seed}" / f"fold_{fold}"
    receipt_path, old_receipt_path = releases / "summary.json", old / "summary.json"
    receipt = trainer.decision.a5.read(receipt_path)
    old_receipt = trainer.decision.a5.read(old_receipt_path)
    if (receipt["status"] != "completed" or receipt["parent"] != parent or receipt["pilot"]
            or receipt["fold"] != fold or seed not in receipt["seeds"] or receipt["scope"] != previous["scope"]
            or receipt["config_sha256"] != file_sha256(shared.CONFIG)
            or file_sha256(old_receipt_path) != receipt["ancestry"][str(seed)]["fixed_r9_receipt_sha256"]
            or old_receipt["config_sha256"] != file_sha256(old_config)):
        raise ValueError("statistical fit must use the official shared-teacher and exact-grid OOF releases")
    for folder, proof, names in (
        (releases, receipt, ("predictions.csv.gz", "shared_teacher.pt")),
        (old, old_receipt, ("predictions.csv.gz",)),
    ):
        if any(file_sha256(folder / name) != proof["files"][name] for name in names):
            raise ValueError("an exact outer-person fit asset changed")
    stored = torch.load(releases / "shared_teacher.pt", map_location=device, weights_only=True)
    history = pd.read_csv(old / "predictions.csv.gz", dtype={"subject": str, "id": str})
    q_score = pd.read_csv(releases / "predictions.csv.gz", dtype={"subject": str, "id": str})
    q_score = q_score.loc[q_score.task.eq(TASK) & q_score.seed.eq(seed)]
    grids = {"historical": panel, **r10.emitted_panels(panel, fold, group_root)}
    values, bases = {}, {}
    for method, asset in grids.items():
        fitting, held = scope
        provenance = receipt["ancestry"][str(seed)]["arms"][method]
        if method == "historical":
            prior_name = "old_raw8"
            if old_receipt["frozen_ordinary"]["baseline8"]["checkpoint_sha256"] != provenance["base"]["checkpoint_sha256"]:
                raise ValueError("historical γ checked another old e8 reader")
        else:
            prior_name = f"{method}_ordinary_raw"
            actual = old_receipt["assignment_grid"][method]["base"]
            if actual != provenance["base"] or actual["emitted"] != asset[-1]["exact_assignment_grid"]:
                raise ValueError("R11 and R10 fold scores come from different actual integer words")
        saved = history.loc[history.task.eq(TASK) & history.method.eq(prior_name)].set_index("id").loc[held.id].reset_index()
        pd.testing.assert_frame_equal(saved[rank.EVENT], held[rank.EVENT].reset_index(drop=True))
        margin = np.diff(saved[["logit_0", "logit_1"]].to_numpy(), axis=1).flatten()
        calibrated = q_score.loc[q_score.method.eq(f"{method}_zero")].set_index("id").loc[held.id]
        calibration = np.diff(calibrated[["logit_0", "logit_1"]].to_numpy(), axis=1).flatten()
        np.testing.assert_allclose(margin / provenance["temperature"], calibration, rtol=2e-5, atol=4e-7)
        runtime = trainer.DevicePanel(asset, device)
        q_values = shared.hard_q(runtime, held, stored["slope"], stored)
        expected = q_score.loc[q_score.method.eq(f"{method}_unit")].set_index("id").loc[held.id].residual_margin
        np.testing.assert_allclose(q_values["true"].cpu().numpy(), expected, rtol=2e-8, atol=2e-8)
        values[method] = pd.DataFrame({name: q_values[name].cpu().numpy() for name in TEACHERS}, index=held.id)
        bases[method] = pd.Series(margin, index=held.id)
        if set(fitting.subject) & set(held.subject):
            raise ValueError("full scoring coefficient received in-person calibration features")
    return values, bases, dict(
        fold=fold, teacher_fit_people=sorted(scope[0].subject.unique()), held_people=sorted(scope[1].subject.unique()),
        reader_receipt_sha256=file_sha256(old_receipt_path), features_receipt_sha256=file_sha256(receipt_path),
        held_events_sha256=r8.DIGEST(scope[1].id.to_numpy(dtype=str)),
    )


@torch.inference_mode()
def prepare(parent, device, *, verify=False):
    from score_four_stream_theta_assignment_full import load_full_assignment_panel

    cfg, previous = contract()
    _, _, _, group_root, _, _ = r10.downstream_scope(parent)
    panel, starting = rank.load_training_panel(r10.independent_assets) if parent == "independent" else rank.load_training_panel()
    bands, measurement = r10.bound_training_bands(panel, parent)
    canonical = group_root / "complete_train"
    source = canonical / "summary.json"
    state_file = canonical / "encoder.pt"
    release = trainer.decision.a5.read(source)
    if (release["status"] != "completed" or release["parent"] != parent or release["scope"] != previous["scope"]
            or release["emitted_assignment_arrays"] != 0 or release["ancestor"] != panel[-1]
            or release["encoder_sha256"] != file_sha256(state_file)):
        raise ValueError("expected the registered all-train native theta assigning map")
    ledger, _, _, dictionary, _ = panel
    all_people = ledger.loc[ledger.task.eq(TASK)]
    native = torch.as_tensor(bands[all_people.index, ..., :1], device=device)
    output = OUT / parent
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("the completed full-train shared theta fit is retained")
        frozen = torch.load(state_file, map_location=device, weights_only=True)
        fit = frozen["maps"][TASK]
        if (frozen["fold"] != "all_train" or fit["fit_subjects"] != sorted(all_people.subject.unique())
                or fit["held_subjects"] or set(ledger.split) != {"train"}):
            raise ValueError("full assigning map uses different or non-training people")
        slope = fit["slope"]
        lookup = torch.stack(r10.assignment.site_lookup(slope, dictionary[0], device))
        teacher, teacher_proof = shared.fit_teacher(native, all_people, previous["teacher_C"])
        grids = {"historical": panel, **{arm: load_full_assignment_panel(panel, parent, arm, canonical) for arm in r10.ARMS}}
        code_lineage = {arm: value[-1] for arm, value in grids.items()}
        for arm, active in grids.items():
            if (not np.array_equal(active[1][:, 2:], panel[1][:, 2:]) or not active[0].equals(ledger)
                    or (arm != "historical" and active[-1]["source"] != panel[-1])):
                raise ValueError("final candidates require the same actual training events, Hb words and base tokenizer")
        data, scores = {}, {}
        lineage, features, options = {}, {}, {}
        groups = rank.each_fold(ledger, len(previous["outer_folds"]))[TASK]
        for seed in cfg["parents"][parent]:
            lineage[seed], features[seed], options[seed] = [], {}, {}
            for fold in previous["outer_folds"]:
                x, branch, signature = held_args(panel, parent, device, previous, group_root, seed, fold, groups[fold])
                for arm in GRIDS:
                    data.setdefault((seed, arm), []).append(x[arm])
                    scores.setdefault((seed, arm), []).append(branch[arm])
                lineage[seed].append(signature)
            for arm in GRIDS:
                current = pd.concat(data[seed, arm], verify_integrity=True).loc[all_people.id]
                base = pd.concat(scores[seed, arm], verify_integrity=True).loc[all_people.id]
                thermal, _ = rank.fit_temperature(all_people, base.to_numpy(), TASK)
                temperature = thermal["temperature"]
                gains, proof = shared.fit_scales(all_people, base, temperature, current, previous["scale_C"])
                options[seed][arm] = dict(temperature=temperature, gains=gains, objective=proof, calibration=thermal)
                features[seed][arm] = dict(features_sha256=r8.DIGEST(current.to_numpy()),
                                           nominal_raw_sha256=r8.DIGEST(base.to_numpy()))
        stored = dict(scale=teacher["scale"].cpu(), weights={name: beta.cpu() for name, beta in teacher["weights"].items()},
                      lookup=lookup.cpu(), slope=slope.cpu(), scoring=options, train_code_identity=code_lineage)
        for arm, asset in grids.items():
            runtime = trainer.DevicePanel(asset, device)
            score = shared.hard_q(runtime, all_people, slope, teacher)
            words = runtime.ids[all_people.index.to_numpy()]
            for seed in cfg["parents"][parent]:
                mode = options[seed][arm]
                for control in TEACHERS:
                    model = build_offset(stored, runtime, seed, arm, control)
                    expected = score[control] * mode["gains"][control]
                    torch.testing.assert_close(model.margin(words), expected, rtol=0, atol=0)
        summary = dict(
            status="train_only_verified" if verify else "prepared_train_only", parent=parent, scope=cfg["scope"],
            model_family=cfg["family"], epoch=cfg["epoch"], seed_grid_options=options,
            implementation=identities(), exact_training_input=code_lineage,
            proof=dict(
                ancestral_panel=starting, measured_train=measurement, signed_outer=lineage, q_and_nominal=features,
                assigning_map_receipt_sha256=file_sha256(source), assigning_map_checkpoint_sha256=file_sha256(state_file),
                proof_of_full_grids_sha256=file_sha256(canonical / "release.json"),
                exact_Hb_C5=trainer.decision.a5.read(canonical / "release.json")["exact_Hb_C5"],
                population_sha256=r8.DIGEST(all_people.id.to_numpy(dtype=str)), population_events=len(all_people),
                population_people=all_people.subject.nunique(), teacher=teacher_proof,
            ),
        )
        if verify:
            return summary
        bundle = output / "theta_head.pt"
        trainer.ordered.fixed.checkpoint(bundle, stored)
        restored = torch.load(bundle, weights_only=True, map_location="cpu")
        for name in ("scale", "slope", "lookup"):
            torch.testing.assert_close(stored[name], restored[name], rtol=0, atol=0)
        trainer.full.json_atomic(output / "summary.json", summary | {"theta_head_sha256": file_sha256(bundle)})
    return output


def synthetic():
    contract()
    shared.synthetic()
    torch.manual_seed(12)
    words = torch.randint(512, (7, 4, 4, 15))
    latent = torch.randn(2, 512, 8, dtype=torch.float32)
    slope = torch.randn(4, 16, dtype=torch.float64)
    lookup = torch.stack(r10.assignment.site_lookup(slope, list(latent), "cpu"))
    state = dict(scale=torch.ones(4, 1), weights={"true": torch.randn(60, dtype=torch.float64)})
    expected_theta = r10.assignment.theta_predictions(words[:, :2].numpy(), slope, list(latent), "cpu")
    expected = shared.coordinates_q(expected_theta[..., None], words, dict(
        scale=state["scale"], weights=state["weights"],
    ))["true"]
    unit = forward.SharedThetaOffset(lookup, state["scale"], state["weights"]["true"], .4)
    torch.testing.assert_close(unit.margin(words), .4 * expected, rtol=0, atol=0)
    scores = torch.randn(len(words), 2, 2)
    refined = unit(TASK, None, scores, words)
    torch.testing.assert_close(refined[:, 1], scores[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(refined.mean(1).diff().flatten(), scores.mean(1).diff().flatten() + .4 * expected.to(scores))
    torch.testing.assert_close(unit.margin(words, kind="mean_only"), torch.zeros_like(expected), rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "verify-train", "fit"))
    parser.add_argument("--parent", choices=("original", "independent"), default="original")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "synthetic":
        synthetic()
        print("Native four-ID lookup, proper logit units and zero mean-check passed")
    else:
        result = prepare(args.parent, args.device, verify=args.stage == "verify-train")
        print(result if isinstance(result, Path) else result["status"], flush=True)
