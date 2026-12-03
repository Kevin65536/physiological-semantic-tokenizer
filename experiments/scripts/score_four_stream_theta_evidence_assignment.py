"""Check R11 evidence-directed reassignment on grouped held train observations."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_theta_assignment as r10
import score_four_stream_theta_assignment_downstream as downstream
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_centered_eeg_offset import centered_coordinates
from src.tokenizers.eeg_theta_evidence_assignment import assign_evidence
from src.utils.io import file_sha256, save_npz_atomic


ROOT, RUN, local = r10.ROOT, r10.RUN, r10.local
CONFIG = r10.CONFIG.with_name("four_stream_theta_evidence_assignment_v1.yaml")
OUT = RUN / "theta_evidence_assignment"
TASK, SEED = "wg", 1201
NEW = ("evidence", "rotated_template")
ARMS = r10.ARMS + NEW


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    base = r10.contract()
    design = CONFIG.with_name("four_stream_theta_evidence_assignment_draft.yaml")
    if (cfg["schema"] != "four_stream_theta_evidence_assignment_v1" or ROOT / cfg["output"] != OUT
            or ROOT / cfg["design"] != design or cfg["scope"] != base["scope"] or cfg["parent"] != base["parent"]
            or cfg["folds"] != base["folds"] or cfg["seed"] != SEED or tuple(cfg["arms"]) != ARMS):
        raise ValueError("unregistered sparse evidence assignment options")
    return cfg, base


def emit(encoder, state, template, wave, device, batch):
    table = r10.site_lookup(state["maps"][TASK]["slope"],
                            [encoder.branches[key]["quantizer"].codebook for key in ("S", "O")], device)
    options = state["assignment"]
    emitted = {arm: [] for arm in NEW}
    for lo in range(0, len(wave), batch):
        x = wave[lo:lo+batch].to(device)
        target = r10.centered_theta(x)
        words, costs = r10.nearest_words(encoder, x, options["nearest_candidates_per_branch"])
        candidates = assign_evidence(words, costs, table, target, template, options)
        if lo == 0:
            check = assign_evidence(words, costs, table, target, template, options)
            for key in NEW:
                torch.testing.assert_close(check[key], candidates[key], atol=0, rtol=0)
        for arm, result in candidates.items():
            swaps = (result != torch.stack([leg[..., 0] for leg in words], dim=1)).any(1)
            if swaps.sum(-1).max() > options["max_changed_slots_per_site"]:
                raise ValueError("selected more than the registered per-site quota")
            emitted[arm].append(result.cpu().numpy().astype(np.uint16))
    return {arm: np.concatenate(blocks) for arm, blocks in emitted.items()}


def q_scores(panel, bands, wave, scale, grids, fit, held, state, beta, rms, encoder, device, batch):
    measured = r10.centered_theta(wave).to(device)
    goal = centered_coordinates(downstream.native_theta(bands, held, device), rms) @ beta
    torch.testing.assert_close(centered_coordinates(measured[held.index, ..., None], rms) @ beta, goal,
                               atol=2e-4, rtol=2e-5)
    weights = torch.as_tensor(r10.slots.weights(fit), device=device)
    old_map = state["maps"][TASK]["slope"]
    qe, physiology, moved = [], [], []
    books = panel[3][0]
    nearest = grids["nearest"][held.index]
    variance = state["maps"][TASK]["variance"].to(device)
    for arm, grid in grids.items():
        refit = r10.fit_centered(grid, books, fit.index.to_numpy(), measured, weights, device)
        words = grid[held.index]
        decoded = r10.decode_event(encoder, words, batch, device).double()
        actual = r10.centered_theta(decoded).to(device)
        waveform_error = (((decoded - wave[held.index]) * scale[held.index, 0, :, None, None]).square().mean((1, 2, 3))).numpy()
        native_target = measured[held.index]
        for source, values in (("selection_lookup", r10.theta_predictions(words, old_map, books, device)),
                               ("fresh_retrained", r10.theta_predictions(words, refit, books, device)),
                               ("actual_hard_decode", actual)):
            result = centered_coordinates(values[..., None], rms) @ beta
            error = ((values - native_target).square() / variance[:, None]).mean((1, 2))
            qe.append(held[downstream.rank.EVENT].assign(seed=SEED, arm=arm, map=source, q_hard=result.cpu().numpy(), q_measured=goal.cpu().numpy()))
            physiology.append(held[["dataset", "subject", "id"]].assign(
                arm=arm, readout=source, centered_nmse=error.cpu().numpy(), waveform_mse_uV2=waveform_error))
        mask = (words != nearest).any(1)
        moved.append(held[["dataset", "subject", "id"]].assign(arm=arm, switches=mask.sum((1, 2)),
                                                              minimum_site_switches=mask.sum(-1).min(-1),
                                                              maximum_site_switches=mask.sum(-1).max(-1)))
    return pd.concat(qe, ignore_index=True), pd.concat(physiology, ignore_index=True), pd.concat(moved, ignore_index=True)


def component_scores(encoder, state, template, fold, ledger, device, batch):
    cfg, _ = local.joint.anchors.config(local.joint.anchors.CONFIG)
    parts, plan = local.joint.anchors.anchors(dict(cfg, tasks=[TASK]), "train")
    held = local.anchor_partitions(parts, local.split_people(ledger, str(fold)))[TASK]["held"]
    points = parts[TASK]["events"].iloc[held]
    source = {key: value[local.joint.flat_sites(held)] for key, value in parts[TASK]["wave"].items()}
    wave = source["x"].reshape(-1, 4, 15, 400)
    names = (points.parent + "/" + points.offset.astype(str)).to_numpy()
    grid, _ = r10.emitted(encoder, state, TASK, wave, names, device, batch)
    grid.update(emit(encoder, state, template, wave, device, batch))
    outputs = []
    for arm, words in grid.items():
        metrics = []
        for start in range(0, len(words), batch):
            chunk = words[start:start + batch]
            measure = {key: value[start*4:(start+len(chunk))*4].numpy() for key, value in source.items()}
            measure.update(o=measure["x"] - measure["s"], mask=np.ones_like(measure["x"], dtype=bool))
            values = encoder.decode_ids(local.known_words(chunk, device))
            torch.testing.assert_close(values["sum"], values["S"] + values["O"], atol=0, rtol=0)
            metrics.append(r10.base_training_metrics({key: value.cpu().numpy() for key, value in values.items()}, measure, 1)["nmse"][:, :, 0])
        result = np.concatenate(metrics).reshape(-1, 4, 3).mean(1)
        for index, key in enumerate(r10.PHYSICAL):
            outputs.append(pd.DataFrame(dict(subject=points.subject.to_numpy(), arm=arm, component=key, nmse=result[:, index])))
    return pd.concat(outputs).groupby(["subject", "arm", "component"], as_index=False).nmse.mean(), plan


@torch.inference_mode()
def run(cfg, base, fold, device, batch, pilot):
    began = time.monotonic()
    source_receipts = {}
    for kind, relative in cfg["sources"].items():
        result = RUN / relative
        proof = local.read(result)
        if proof["scope"] != cfg["scope"] or proof["status"] != "completed":
            raise ValueError("expected the signed R10 selection evidence before opening a train sample")
        source_receipts[kind] = file_sha256(result)
    panel = r10.training_panel("original")
    ledger = panel[0]
    r9, _ = downstream.r9.contract()
    bands, measurement = downstream.bound_training_bands(panel, "original")
    group = r10.decision.full.person_folds(ledger.loc[ledger.task.eq(TASK)], len(cfg["folds"]))
    fit, held = group[fold]
    inner = r10.decision.full.person_folds(fit, r9["inner_folds"])
    prior, oof, lineage = downstream.r9.oof_sources(r9, SEED, fold, panel, downstream.EPOCH)
    beta, rms, teacher = downstream.frozen_teacher(bands, fit, inner, oof, prior, SEED, fold, r9, device)
    template = beta.reshape(4, 15) / rms.reshape(4, 1)
    encoder = local.parent_model("original", panel).nets[0].to(device)
    (wave, _), scale, native = r10.measured_training_panel(ledger)
    released = r10.OUT / f"fold_{fold}"
    archived, _, prior_grid = r10.read_grid(released, panel, fold)
    state = torch.load(released / "encoder.pt", map_location="cpu", weights_only=True)
    membership = state["maps"][TASK]
    if (native != prior_grid["native_source"] or state["assignment"] != base["assignment"]
            or membership["fit_subjects"] != sorted(fit.subject.unique()) or membership["held_subjects"] != sorted(held.subject.unique())):
        raise ValueError("R11 pair selection must use the corresponding original R10 hard encoder")
    place = OUT / ("pilot" if pilot else "") / f"fold_{fold}"
    with owner_lock(place):
        if (place / "summary.json").exists():
            raise FileExistsError("retain signed R11 sparse evidence")
        rows = held.index[:16] if pilot else ledger.index[ledger.task.eq(TASK)]
        new = emit(encoder, state, template, wave[rows], device, batch)
        proof = dict(status="completed", scope=cfg["scope"], fold=fold, fit_subjects=membership["fit_subjects"],
                     held_subjects=membership["held_subjects"], template=teacher, r9_oof=lineage,
                     selected_from=source_receipts, config_sha256=file_sha256(CONFIG), pilot=pilot,
                     prior_grid_sha256=file_sha256(released / "summary.json"), grid_tokenizer=panel[-1],
                     native_source=native, measured_theta=measurement, service=os.environ.get("INVOCATION_ID"),
                     implementation_sha256=file_sha256(__file__), operator_sha256=file_sha256(assign_evidence.__code__.co_filename))
        if pilot:
            proof["changed_site_slots"] = {arm: int((grid != archived["nearest"][rows, :2]).any(1).sum()) for arm, grid in new.items()}
            proof["windows"] = len(rows)
        else:
            controls = {arm: grid[:, :2] for arm, grid in archived.items()}
            grids = {arm: archived["nearest"].copy() for arm in NEW}
            for arm, grid in new.items():
                grids[arm][rows, :2] = grid
                np.testing.assert_array_equal(grids[arm][:, 2:], archived["nearest"][:, 2:])
            exact = place / "assignments.npz"
            save_npz_atomic(exact, events=ledger.id.to_numpy(dtype=str), **grids)
            params = place / "template.pt"
            r10.FIXED.checkpoint(params, dict(beta=beta.cpu(), measured_rms=rms.cpu(), seed=SEED, fold=fold,
                                               cohort_sha256=r10.decision.a5.digest(fit.id.to_numpy(dtype=str))))
            tables, physical, moved = q_scores(panel, bands, wave, scale, controls | {arm: grid[:, :2] for arm, grid in grids.items()},
                                              fit, held, state, beta, rms, encoder, device, batch)
            components, plan = component_scores(encoder, state, template, fold, ledger, device, batch)
            from score_four_stream_hb_feasibility import c5_identity

            ma_fit, ma_held = r10.decision.full.person_folds(ledger.loc[ledger.task.eq("mental_arithmetic")], len(cfg["folds"]))[fold]
            fit_events, held_events = pd.concat([fit, ma_fit]), pd.concat([held, ma_held])
            support = [local.vocabulary(grid[fit_events.index], fit_events, grid[held_events.index], held_events,
                                        base["measure"]["id_support"]).assign(arm=arm)
                       for arm, grid in (archived | grids).items() if arm in ("nearest", *NEW)]
            files = {"q_events.csv.gz": tables, "physiology.csv.gz": physical, "switches.csv.gz": moved,
                     "components_people.csv": components, "vocabulary.csv": pd.concat(support, ignore_index=True)}
            for name, data in files.items():
                r10.decision.full.csv_atomic(data, place / name)
            proof.update(component_plan=plan, exact_Hb_C5=c5_identity("original", panel[-1]),
                         files={name: file_sha256(place / name) for name in (*files, exact.name, params.name)})
        proof["elapsed_seconds"] = time.monotonic() - began
        r10.decision.full.json_atomic(place / "summary.json", proof)
    print(f"R11 fold {fold}: {len(rows)} processed EEG windows", flush=True)


def assess(cfg, base):
    releases = [OUT / f"fold_{i}" for i in cfg["folds"]]
    records = [local.read(path / "summary.json") for path in releases]
    for i, (path, record) in enumerate(zip(releases, records, strict=True)):
        if (record["status"] != "completed" or record["fold"] != i or record["pilot"] or record["scope"] != cfg["scope"]
                or record["config_sha256"] != file_sha256(CONFIG)
                or any(file_sha256(path / name) != digest for name, digest in record["files"].items())):
            raise ValueError("incomplete or changed R11 fold evidence")
    def read(name):
        return pd.concat([pd.read_csv(path / name) for path in releases], ignore_index=True)

    raw = read("q_events.csv.gz")
    if len(raw) != len(raw[["arm", "map", "id"]].drop_duplicates()) or raw.id.nunique() != 782:
        raise ValueError("R11 requires all 782 unique held WG trials exactly once per arm")
    people = downstream.score_fixed_q_stats(raw)
    q = people.groupby(["map", "arm"]).mean(numeric_only=True)
    native = read("physiology.csv.gz").groupby(["arm", "readout", "subject"], as_index=False).mean(numeric_only=True)
    theta_error = native.groupby(["arm", "readout"]).centered_nmse.mean().unstack()
    wave = native.loc[native.readout.eq("actual_hard_decode")].groupby("arm").waveform_mse_uV2.mean()
    comp = read("components_people.csv").groupby(["arm", "component"]).nmse.mean().unstack()
    usage = read("vocabulary.csv")
    coverage = usage.loc[usage.task.eq(TASK)].groupby(["arm", "stream"]).supported_coverage.mean().unstack()
    choices = {}
    ref = "evidence"
    for control in ARMS:
        if control == ref:
            continue
        choices[control] = {}
        for source, group in people.groupby("map"):
            a, b = [group.loc[group.arm.eq(arm)] for arm in (ref, control)]
            choices[control][source] = r10.paired_subject_bootstrap(a.to_dict("records"), b.to_dict("records"),
                                                                   value="rms_error", seed=8939)
    bounds = cfg["selection"]
    waveform = float(wave[ref] / wave["nearest"] - 1)
    components = comp.loc[ref] / comp.loc["nearest"] - 1
    support = coverage.loc[ref] / coverage.loc["nearest"]
    limits = base["measure"]
    q_target = q.loc[("selection_lookup", ref), "rms_error"]
    checks = dict(
        fixed_q_gain=all(q.loc[("selection_lookup", name), "rms_error"] - q_target >= bounds["min_fixed_q_RMSE_reduction"] for name in ("theta", "rotated_template")),
        actual_q=q.loc[("actual_hard_decode", ref), "rms_error"] <= q.loc[("actual_hard_decode", "theta"), "rms_error"] * (1+bounds["max_actual_q_RMSE_relative_increase_vs_theta"]),
        fresh_q=q.loc[("fresh_retrained", ref), "rms_error"] <= q.loc[("fresh_retrained", "theta"), "rms_error"] * (1+bounds["max_fresh_q_RMSE_relative_increase_vs_theta"]),
        fresh_theta=theta_error.loc[ref, "fresh_retrained"] - theta_error.loc["theta", "fresh_retrained"] <= bounds["max_fresh_theta_NMSE_absolute_increase_vs_theta"],
        actual_theta=theta_error.loc[ref, "actual_hard_decode"] <= theta_error.loc["nearest", "actual_hard_decode"] * (1+limits["maximum_relative_decoded_theta_nmse_increase"]),
        native_voltage=waveform <= limits["maximum_relative_total_waveform_mse_increase"],
        native_components=bool((components <= limits["maximum_relative_component_nmse_increase"]).all()),
        usage=bool((support >= limits["minimum_training_supported_id_retention_ratio"]).all()),
    )
    with owner_lock(OUT, "assess"):
        if (OUT / "summary.json").exists():
            raise FileExistsError("retain the signed R11 conclusion")
        for name, data in (("q_people.csv", people), ("q.csv", q.reset_index()), ("physiology_people.csv", native)):
            r10.decision.full.csv_atomic(data, OUT / name)
        r10.decision.full.json_atomic(OUT / "summary.json", dict(
            status="completed", scope=cfg["scope"], conditions={name: bool(value) for name, value in checks.items()},
            task_adaptation_feasible=bool(all(checks.values())), paired_q_RMSE=choices,
            relative_total_voltage_MSE=waveform, relative_component_NMSE=components.to_dict(),
            centered_theta_NMSE=theta_error.to_dict(), support_retention=support.to_dict(),
            sources={str(i): file_sha256(path / "summary.json") for i, path in enumerate(releases)},
        ))
    print({name: bool(value) for name, value in checks.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dry-run", "pilot", "score", "assess"))
    p.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=24)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    cfg, base = contract()
    if a.stage == "dry-run":
        r10.synthetic(base)
    elif a.stage == "assess":
        assess(cfg, base)
    else:
        run(cfg, base, a.fold, torch.device(a.device), a.batch, a.stage == "pilot")


if __name__ == "__main__":
    main()
