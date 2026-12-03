"""Select sparse theta words under a registered per-event trajectory constraint."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_theta_assignment as r10
import score_four_stream_theta_assignment_downstream as downstream
import score_four_stream_theta_evidence_assignment as r11
from run_dual_component_tokenizer import owner_lock
from score_four_stream_hb_feasibility import c5_identity
from src.tokenizers.eeg_theta_constrained_assignment import select_site_mix
from src.utils.io import file_sha256, save_npz_atomic


ROOT, RUN, local, decision = r10.ROOT, r10.RUN, r10.local, r10.decision
CONFIG = r10.CONFIG.with_name("four_stream_theta_constrained_assignment_v1.yaml")
OUT = RUN / "theta_constrained_assignment"
INDEPENDENT_CONFIG = CONFIG.with_name("four_stream_theta_constrained_assignment_independent_v1.yaml")
INDEPENDENT_OUT = OUT.with_name("theta_constrained_assignment_independent")
TASK = "wg"
NEW = ("evidence", "rotated_template", "constrained", "rotated_constrained")
ARMS = r10.ARMS + NEW


def contract(parent="original"):
    cfg = yaml.safe_load(CONFIG.read_text())
    base = r10.contract()
    if (cfg["schema"] != "four_stream_theta_constrained_assignment_v1" or ROOT / cfg["output"] != OUT
            or ROOT / cfg["basis"] != r10.CONFIG or cfg["parent"] != base["parent"] or cfg["scope"] != base["scope"]
            or cfg["folds"] != base["folds"] or cfg["seeds"] != [1201, 1217]
            or cfg["task_routing"] != dict(mental_arithmetic="theta", wg="constrained")
            or cfg["minimum_event_trajectory_gain_fraction"] != 2 / 3):
        raise ValueError("unregistered constrained assignment contract")
    if parent == "independent":
        extension = yaml.safe_load(INDEPENDENT_CONFIG.read_text())
        if (extension["schema"] != "four_stream_theta_constrained_assignment_independent_v1"
                or ROOT / extension["basis"] != CONFIG or ROOT / extension["output"] != INDEPENDENT_OUT
                or extension["parent"] != parent):
            raise ValueError("the independent assignment must repeat the exact original contract")
        return dict(cfg, **extension), r10.contract(parent)
    return cfg, base


def config_hash(parent):
    return file_sha256(CONFIG if parent == "original" else INDEPENDENT_CONFIG)


def make_template(panel, bands, fit, fold, cfg, device):
    spec, _ = downstream.r9.contract()
    inner = decision.full.person_folds(fit, spec["inner_folds"])
    coefficients, sources = [], {}
    for seed in cfg["seeds"]:
        previous, margins, lineage = downstream.r9.oof_sources(spec, seed, fold, panel, downstream.EPOCH)
        beta, rms, proof = downstream.frozen_teacher(bands, fit, inner, margins, previous, seed, fold, spec, device)
        coefficients.append(beta.reshape(4, 15) / rms)
        sources[seed] = dict(proof, ordinary_oof=lineage)
    return torch.stack(coefficients).mean(0), sources


@torch.inference_mode()
def proposals(encoder, state, template, wave, events, books, device, batch):
    current, _ = r10.emitted(encoder, state, TASK, wave, events, device, batch)
    extra = r11.emit(encoder, state, template, wave, device, batch)
    calibration = state["maps"][TASK]
    centered = {arm: r10.theta_predictions(grid, calibration["slope"], books, device) for arm, grid in (current | extra).items()}
    targets = r10.centered_theta(wave).to(device)
    reports = {}
    for name, q_name, direction in (("constrained", "evidence", template), ("rotated_constrained", "rotated_template", template.roll(5, -1))):
        masks, audit = select_site_mix(centered["nearest"], centered["theta"], centered[q_name], targets,
                                       calibration["variance"].to(device), direction)
        choose = masks.cpu().numpy()
        extra[name] = np.where(choose[:, None, :, None], extra[q_name], current["theta"])
        reports[name] = {field: value.cpu().numpy() for field, value in audit.items()} | {"sites_from_q": choose.sum(-1)}
    return current | extra, reports


@torch.inference_mode()
def physical_components(encoder, state, template, books, fold, ledger, device, batch):
    cfg, _ = local.joint.anchors.config(local.joint.anchors.CONFIG)
    parts, plan = local.joint.anchors.anchors(dict(cfg, tasks=[TASK]), "train")
    keep = local.anchor_partitions(parts, local.split_people(ledger, str(fold)))[TASK]["held"]
    points = parts[TASK]["events"].iloc[keep]
    inputs = {key: val[local.joint.flat_sites(keep)] for key, val in parts[TASK]["wave"].items()}
    wave = inputs["x"].reshape(-1, 4, 15, 400)
    grids, _ = proposals(encoder, state, template, wave, (points.parent + "/" + points.offset.astype(str)).to_numpy(), books, device, batch)
    samples = {key: val.numpy() for key, val in inputs.items()}
    samples.update(o=samples["x"] - samples["s"], mask=np.ones_like(samples["x"], dtype=bool))
    results = []
    for arm in ("nearest", "theta", "constrained", "rotated_constrained"):
        metrics = []
        for start in range(0, len(wave), batch):
            grid = grids[arm][start:start+batch]
            target = {key: val[start*4:(start+len(grid))*4] for key, val in samples.items()}
            values = encoder.decode_ids(local.known_words(grid, device))
            torch.testing.assert_close(values["sum"], values["S"] + values["O"], atol=0, rtol=0)
            metrics.append(r10.base_training_metrics({key: val.cpu().numpy() for key, val in values.items()}, target, 1)["nmse"][:, :, 0])
        actual = np.concatenate(metrics).reshape(-1, 4, 3).mean(1)
        results.extend(pd.DataFrame(dict(subject=points.subject.to_numpy(), arm=arm, component=key, nmse=actual[:, i]))
                       for i, key in enumerate(r10.PHYSICAL))
    return pd.concat(results, ignore_index=True).groupby(["subject", "arm", "component"], as_index=False).nmse.mean(), plan


def run(cfg, base, fold, device, batch, pilot):
    began = time.monotonic()
    sources = {}
    for kind, relative in cfg["sources"].items():
        path = RUN / relative
        proof = local.read(path)
        if proof["scope"] != cfg["scope"] or proof["status"] != "completed":
            raise ValueError("R12 requires released R10 trajectory and R11 q evidence")
        sources[kind] = file_sha256(path)
    parent = cfg["parent"]
    panel = r10.training_panel(parent)
    ledger, _, _, books, origin = panel
    bands, measurements = downstream.bound_training_bands(panel, parent)
    folds = downstream.rank.each_fold(ledger, len(cfg["folds"]))
    fit, held = folds[TASK][fold]
    if parent == "original":
        template, teacher = make_template(panel, bands, fit, fold, cfg, device)
    else:
        from score_four_stream_theta_constrained_assignment_inner import lower_template

        left = {task: splits[fold][0] for task, splits in folds.items()}
        right = {task: splits[fold][1] for task, splits in folds.items()}
        torch.backends.mha.set_fastpath_enabled(True)
        template, teacher = lower_template(panel, bands, left, right, cfg, parent, device)
        torch.backends.mha.set_fastpath_enabled(False)
    base_path = ROOT / base["output"] / f"fold_{fold}"
    archived, _, old = r10.read_grid(base_path, panel, fold)
    state = torch.load(base_path / "encoder.pt", weights_only=True, map_location="cpu")
    calibration = state["maps"][TASK]
    (wave, _), scale, native = r10.measured_training_panel(ledger)
    if (native != old["native_source"] or state["assignment"] != base["assignment"]
            or calibration["fit_subjects"] != sorted(fit.subject.unique()) or calibration["held_subjects"] != sorted(held.subject.unique())):
        raise ValueError("R12 fixed physical encoder must be from the same fitting people")
    encoder = local.parent_model(parent, panel).nets[0].to(device)
    root = ROOT / cfg["output"] / ("pilot" if pilot else "") / f"fold_{fold}"
    with owner_lock(root):
        if (root / "summary.json").exists():
            raise FileExistsError("retain the signed R12 evidence")
        points = ledger.loc[ledger.task.eq(TASK)]
        indices = points.index.to_numpy()[:batch] if pilot else points.index.to_numpy()
        original, audit = proposals(encoder, state, template, wave[indices], ledger.id.iloc[indices].to_numpy(), books[0], device, batch)
        for arm in r10.ARMS:
            np.testing.assert_array_equal(original[arm], archived[arm][indices, :2])
        repeat, _ = proposals(encoder, state, template, wave[indices][:batch], ledger.id.iloc[indices][:batch].to_numpy(), books[0], device, batch)
        for arm in NEW:
            np.testing.assert_array_equal(repeat[arm], original[arm][:batch])
        stats = {arm: {key: float(value.mean()) for key, value in info.items()} for arm, info in audit.items()}
        proof = dict(status="completed", scope=cfg["scope"], fold=fold, pilot=pilot, sources=sources, teacher=teacher,
                     config_sha256=config_hash(parent), implementation_sha256=file_sha256(__file__), tokenizer=origin,
                     native_source=native, measured_theta=measurements, prior_grid_sha256=file_sha256(base_path / "summary.json"),
                     operator_sha256=file_sha256(select_site_mix.__code__.co_filename), selection=stats,
                     routing=cfg["task_routing"], windows=len(indices), service=os.environ.get("INVOCATION_ID"))
        if not pilot:
            grids = {arm: archived["theta"].copy() for arm in ARMS}
            for arm, grid in grids.items():
                grid[indices, :2] = original[arm]
                np.testing.assert_array_equal(grid[:, 2:], archived["nearest"][:, 2:])
                np.testing.assert_array_equal(grid[ledger.task.ne(TASK)], archived["theta"][ledger.task.ne(TASK)])
            exact, params = root / "assignments.npz", root / "encoder.pt"
            save_npz_atomic(exact, events=ledger.id.to_numpy(dtype=str), **grids)
            r10.FIXED.checkpoint(params, dict(template=template.cpu(), assignment=state["assignment"], slope=calibration["slope"],
                                               variance=calibration["variance"], fitting_people=calibration["fit_subjects"], fold=fold))
            beta, rms = template.flatten(), torch.ones(4, 1, dtype=template.dtype, device=device)
            with torch.inference_mode():
                q, physical, moved = r11.q_scores(panel, bands, wave, scale, {arm: grid[:, :2] for arm, grid in grids.items()},
                                                 fit, held, state, beta, rms, encoder, device, batch)
            components, plan = physical_components(encoder, state, template, books[0], fold, ledger, device, batch)
            both_fit = pd.concat([cohort[fold][0] for cohort in folds.values()])
            both_held = pd.concat([cohort[fold][1] for cohort in folds.values()])
            vocabulary = pd.concat([local.vocabulary(grid[both_fit.index], both_fit, grid[both_held.index], both_held,
                                                     base["measure"]["id_support"]).assign(arm=arm)
                                    for arm, grid in grids.items() if arm in ("nearest", "constrained", "rotated_constrained")])
            constraints = [points[["id", "subject"]].assign(arm=arm, **info) for arm, info in audit.items()]
            tables = {"q_events.csv.gz": q, "physiology.csv.gz": physical, "switches.csv.gz": moved,
                      "components_people.csv": components, "vocabulary.csv": vocabulary, "constraints.csv.gz": pd.concat(constraints)}
            for name, data in tables.items():
                decision.full.csv_atomic(data, root / name)
            proof.update(files={name: file_sha256(root / name) for name in (*tables, exact.name, params.name)},
                         hard_id_sha256={arm: decision.a5.digest(grid) for arm, grid in grids.items()},
                         component_plan=plan, exact_Hb_C5=c5_identity(parent, origin))
        proof["elapsed_seconds"] = time.monotonic() - began
        decision.full.json_atomic(root / "summary.json", proof)
    print(f"R12 fold={fold} n={len(indices)} {stats}", flush=True)


def load_constrained_panel(panel, fold, arm, path, *, parent="original"):
    cfg, base = contract(parent)
    folder = Path(path)
    if fold not in cfg["folds"] or arm not in ARMS or folder.resolve() != (ROOT / cfg["output"] / f"fold_{fold}").resolve():
        raise ValueError("expected an explicit constrained encoder fold and arm")
    proof = local.read(folder / "summary.json")
    source = ROOT / base["output"] / f"fold_{fold}"
    tensor, params = folder / "assignments.npz", folder / "encoder.pt"
    ledger, archived, xy, books, origin = panel
    if (proof["status"] != "completed" or proof["pilot"] or proof["scope"] != cfg["scope"] or proof["fold"] != fold
            or proof["tokenizer"] != origin or proof["config_sha256"] != config_hash(parent)
            or proof["routing"] != cfg["task_routing"] or proof["prior_grid_sha256"] != file_sha256(source / "summary.json")
            or proof["operator_sha256"] != file_sha256(select_site_mix.__code__.co_filename)
            or any(file_sha256(file) != proof["files"][file.name] for file in (tensor, params))):
        raise ValueError("changed constrained grid release")
    original, rows, _ = r10.read_grid(source, panel, fold)
    with np.load(tensor, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["events"], ledger.id.iloc[rows].to_numpy(dtype=str))
        grid = data[arm]
    if (grid.shape != original["theta"].shape or grid.dtype != np.uint16 or decision.a5.digest(grid) != proof["hard_id_sha256"][arm]
            or any(grid[:, index].max() >= book.shape[0] for index, book in enumerate(sum(books, [])))):
        raise ValueError("constrained grid has invalid IDs")
    np.testing.assert_array_equal(grid[:, 2:], archived[rows, 2:])
    ma = ledger.task.iloc[rows].eq("mental_arithmetic").to_numpy()
    np.testing.assert_array_equal(grid[ma], original["theta"][ma])
    words = archived.copy()
    words[rows] = grid
    stamp = dict(frozen_tokenizer=origin["tokenizer_sha256"], physical_encoder=proof["files"][params.name], hard_ids=proof["hard_id_sha256"][arm],
                 arm=arm, operator_sha256=proof["operator_sha256"], task_routing=cfg["task_routing"])
    task_ids = {task: dict(events=int(mask.sum()), sha256=decision.a5.digest(grid[mask]), Hb_lookup_mismatches=0)
                for task in r10.TASKS if (mask := ledger.task.iloc[rows].eq(task).to_numpy()).any()}
    identity = dict(origin, source=origin, tokenizer_sha256=sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest(),
                    intervention=arm, exact_assignment_grid=stamp, fold=fold, task_hard_ids=task_ids,
                    assigned_splits=["train"], assignment_receipt_sha256=file_sha256(folder / "summary.json"))
    return ledger, words, xy, books, identity


def assess(cfg, base):
    root = ROOT / cfg["output"]
    paths = [root / f"fold_{i}" for i in cfg["folds"]]
    for i, path in enumerate(paths):
        receipt = local.read(path / "summary.json")
        if (receipt["status"] != "completed" or receipt["fold"] != i or receipt["pilot"]
                or receipt["config_sha256"] != config_hash(cfg["parent"]) or receipt["scope"] != cfg["scope"]
                or any(file_sha256(path / name) != digest for name, digest in receipt["files"].items())):
            raise ValueError("incomplete R12 fold evidence")

    def read(name):
        return pd.concat([pd.read_csv(path / name) for path in paths], ignore_index=True)

    raw = read("q_events.csv.gz")
    if raw.id.nunique() != 782 or raw.duplicated(["arm", "map", "id"]).any():
        raise ValueError("R12 requires one result per arm/map for all 782 WG train trials")
    checks = read("constraints.csv.gz")
    if (checks.selected_gain + 1e-10 < (2 / 3) * checks.proposal_r10_gain).any():
        raise ValueError("physical constraint violated")
    stats = downstream.score_fixed_q_stats(raw)
    q = stats.groupby(["map", "arm"]).mean(numeric_only=True)
    physique = read("physiology.csv.gz").groupby(["arm", "readout", "subject"], as_index=False).mean(numeric_only=True)
    theta = physique.groupby(["arm", "readout"]).centered_nmse.mean().unstack()
    voltage = physique.loc[physique.readout.eq("actual_hard_decode")].groupby("arm").waveform_mse_uV2.mean()
    component = read("components_people.csv").groupby(["arm", "component"]).nmse.mean().unstack()
    usage = read("vocabulary.csv").query("task == 'wg'").groupby(["arm", "stream"]).supported_coverage.mean().unstack()
    guard = base["measure"]
    gate = cfg["selection"]
    main = "constrained"
    q_rmse = q.rms_error.unstack(level=0)
    voltage_delta = float(voltage[main] / voltage.nearest - 1)
    component_delta = component.loc[main] / component.loc["nearest"] - 1
    support = usage.loc[main] / usage.loc["nearest"]
    criteria = dict(
        q_gain=all(q_rmse.loc[arm, "selection_lookup"] - q_rmse.loc[main, "selection_lookup"] >= gate["minimum_q_rmse_gain_vs_theta_and_rotated"] for arm in ("theta", "rotated_constrained")),
        fresh_q_gain=q_rmse.loc[main, "fresh_retrained"] < q_rmse.loc["theta", "fresh_retrained"],
        fresh_theta=theta.loc[main, "fresh_retrained"] - theta.loc["theta", "fresh_retrained"] <= gate["maximum_fresh_theta_nmse_increase_vs_theta"],
        voltage=voltage_delta <= guard["maximum_relative_total_waveform_mse_increase"],
        components=(component_delta <= guard["maximum_relative_component_nmse_increase"]).all(),
        decoded_theta=theta.loc[main, "actual_hard_decode"] <= theta.loc["nearest", "actual_hard_decode"] * (1+guard["maximum_relative_decoded_theta_nmse_increase"]),
        usage=(support >= guard["minimum_training_supported_id_retention_ratio"]).all(),
    )
    contrasts = {arm: {source: r10.paired_subject_bootstrap(data.loc[data.arm.eq(main)].to_dict("records"),
                                                           data.loc[data.arm.eq(arm)].to_dict("records"), value="rms_error", seed=8939)
                       for source, data in stats.groupby("map")} for arm in ARMS if arm != main}
    with owner_lock(root, "assess"):
        if (root / "summary.json").exists():
            raise FileExistsError("retain the completed R12 decision")
        for name, data in (("q.csv", q.reset_index()), ("q_people.csv", stats), ("physiology_people.csv", physique)):
            decision.full.csv_atomic(data, root / name)
        decision.full.json_atomic(root / "summary.json", dict(
            status="completed", scope=cfg["scope"], criteria={key: bool(value) for key, value in criteria.items()},
            task_adaptation_feasible=bool(all(criteria.values())), paired_q_RMSE=contrasts,
            centered_theta_NMSE=theta.to_dict(), relative_total_voltage_MSE=voltage_delta,
            relative_component_NMSE=component_delta.to_dict(), support_ratio=support.to_dict(),
            constraint_events=checks.groupby("arm").size().to_dict(), minimum_feasible_masks=int(checks.feasible_masks.min()),
            sources={str(i): file_sha256(path / "summary.json") for i, path in enumerate(paths)},
        ))
    print({key: bool(value) for key, value in criteria.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dry-run", "pilot", "score", "assess"))
    p.add_argument("--parent", choices=local.PARENTS, default="original")
    p.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--batch", type=int, default=24)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    cfg, base = contract(a.parent)
    if a.stage == "dry-run":
        r10.synthetic(base)
    elif a.stage == "assess":
        assess(cfg, base)
    else:
        run(cfg, base, a.fold, torch.device(a.device), a.batch, a.stage == "pilot")


if __name__ == "__main__":
    main()
