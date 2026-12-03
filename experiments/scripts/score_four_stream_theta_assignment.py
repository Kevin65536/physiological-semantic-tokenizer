"""Evaluate bounded true-theta-guided hard assignment on grouped training people."""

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

import score_four_stream_eeg_slots as slots
import score_four_stream_theta_carrier as theta
import train_four_stream_local_dynamics as local
from run_dual_component_tokenizer import owner_lock
from src.analysis.dual_component_tokenizer import base_training_metrics, paired_subject_bootstrap
from src.foundation.four_stream_physical_readout import fit_site_affine
from src.tokenizers.eeg_theta_assignment import assign, center_slots, expand_pairs, nearest_words, pairs, ranked_choices
from src.utils.io import file_sha256, save_npz_atomic


ROOT, FIXED, decision = local.ROOT, local.FIXED, local.decision
RUN = decision.RUN.with_name("20261202_v5")
CONFIG = local.CONFIG.with_name("four_stream_theta_assignment_v1.yaml")
INDEPENDENT_CONFIG = CONFIG.with_name("four_stream_theta_assignment_independent_v1.yaml")
OUT = RUN / "theta_assignment"
INDEPENDENT_OUT = RUN / "theta_assignment_independent"
TASKS = local.TASKS
ARMS = ("nearest", "theta", "shuffled", "matched")
PHYSICAL = ("sum", "S", "O")


def contract(parent="original"):
    cfg = yaml.safe_load(CONFIG.read_text())
    scope = {"splits": ["train"], "validation": "forbidden", "test": "forbidden", "protected": "forbidden"}
    expected = dict(nearest_candidates_per_branch=6, max_branch_relative_distance=.20, max_changed_slots_per_site=3,
                    distance_penalty=.025, matched_displacement_ratio=1.25, control_seed=8939)
    if (cfg["schema"] != "four_stream_theta_assignment_v1" or ROOT / cfg["output"] != OUT
            or cfg["scope"] != scope or cfg["parent"] != "original" or tuple(cfg["tasks"]) != TASKS
            or cfg["folds"] != [0, 1, 2] or cfg["shape"] != dict(sites=4, slots=15, voltage_samples=400, hb_samples=40)
            or cfg["theta_hz"] != [4, 8] or cfg["assignment"] != expected):
        raise ValueError("unregistered EEG sparse assignment contract")
    if parent == "independent":
        extension = yaml.safe_load(INDEPENDENT_CONFIG.read_text())
        if (extension["schema"] != "four_stream_theta_assignment_independent_v1"
                or ROOT / extension["basis"] != CONFIG or ROOT / extension["output"] != INDEPENDENT_OUT
                or extension["parent"] != parent):
            raise ValueError("independent hard assignments must repeat the identical original rule")
        cfg = dict(cfg, **extension)
    return cfg


def config_hash(parent):
    return file_sha256(CONFIG if parent == "original" else INDEPENDENT_CONFIG)


def training_panel(parent):
    from score_four_stream_rank_skip import load_training_panel

    if parent == "independent":
        from score_four_stream_task_conditional_pool import independent_assets

        return load_training_panel(independent_assets)[0]
    return load_training_panel()[0]


def measured_training_panel(ledger):
    complete = FIXED.ledger()
    native, measurements, scale, proof = local.measured_panel(complete, "train")
    np.testing.assert_array_equal(complete.id.iloc[native], ledger.id)
    return measurements, scale, proof


def encoder_slope(task, fold, panel, fit):
    sources, values = [], []
    for seed in (1201, 1217):
        if task == "wg":
            folder = RUN / "centered_eeg_offset/e8" / f"seed_{seed}" / f"fold_{fold}"
            receipt = local.read(folder / "summary.json")
            weights = folder / "centered_eeg_offset.pt"
            expected = receipt["files"][weights.name]
            oof_path = RUN / "historical_nominal_oof" / f"seed_{seed}" / f"fold_{fold}" / "summary.json"
            oof = local.read(oof_path)
            nominal = receipt["nominal"]["baseline8"]
            nominal_path = (ROOT / nominal["checkpoint"]).with_name("fit.json")
            nominal_receipt = local.read(nominal_path)
            fit_sha = decision.a5.digest(fit.id.to_numpy(dtype=str))
            if (receipt["status"] != "completed" or receipt["epoch"] != 8 or receipt["fold"] != fold
                    or not receipt["exact_portable"] or oof["panel"] != receipt["panel"]
                    or oof["tokenizer"] != panel[-1] or nominal_receipt["identity"]["panel"] != panel[-1]
                    or file_sha256(oof_path) != receipt["oof"]["oof_receipt_sha256"]
                    or file_sha256(nominal_path) != nominal["receipt_sha256"]
                    or nominal_receipt["support"]["wg"]["fit_event_sha256"] != fit_sha
                    or expected != file_sha256(weights)):
                raise ValueError("WG physical map differs from the sealed R9 fold")
            state = torch.load(weights, map_location="cpu", weights_only=True)
            if state["nominal8_sha256"] != nominal["checkpoint_sha256"]:
                raise ValueError("WG physical map setup and nominal model provenance disagree")
            slope = state["route"]["calibrated"]["theta_centered"]["band.tasks.wg.slope"]
        else:
            folder = RUN / "reader/original/eeg_theta_slots8" / f"seed_{seed}" / f"fold_{fold}"
            receipt = local.read(folder / "fit.json")
            weights = folder / "model_epoch_2.pt"
            state = torch.load(weights, map_location="cpu", weights_only=True)
            expected = receipt["files"][weights.name]
            ids = decision.a5.digest(fit.id.to_numpy(dtype=str))
            proof = receipt["identity"]["physical_fit"]["fixture"][task]
            slope, context = state["physical_buffers"][f"tasks.{task}.slope"], receipt["identity"]["panel"]
            if context != panel[-1] or proof["fit_events_sha256"] != ids or state["epoch"] != 2:
                raise ValueError("MA physical map used another participant roster")
        if expected != file_sha256(weights) or slope.shape != (4, 256, 1) or not torch.isfinite(slope).all():
            raise ValueError("missing or changed frozen physical assignment slope")
        values.append(slope[..., 0].double())
        sources.append(dict(arm="R9_e8" if task == "wg" else "R7", reader_seed=seed,
                            path=str(weights.relative_to(ROOT)), sha256=expected))
    torch.testing.assert_close(*values, rtol=0, atol=1e-8)
    return values[0], sources


def centered_theta(x):
    return center_slots(theta.hann_db(x.double()))


def site_lookup(slope, books, device):
    return tuple(leg.to(device) @ book.to(device, dtype=torch.float64).T
                 for leg, book in zip(slope.chunk(2, dim=1), books, strict=True))


def shuffled_target(target, events, seed):
    orders = np.stack([
        np.random.default_rng(int.from_bytes(sha256(f"{seed}/{event}".encode()).digest()[:8], "little")).permutation(15)
        for event in events
    ])
    return target.gather(-1, torch.as_tensor(orders, device=target.device)[:, None].expand_as(target))


def infer_directed(encoder, state, task, waveform):
    """Actual labels-free nearest re-encoding and joint directed integer assignment."""
    slope = state["maps"][task]["slope"]
    books = [encoder.branches[key]["quantizer"].codebook for key in ("S", "O")]
    lookup = site_lookup(slope, books, waveform.device)
    config = state["assignment"]
    target = centered_theta(waveform)
    words, costs = nearest_words(encoder, waveform, config["nearest_candidates_per_branch"])
    variance = state["maps"][task]["variance"].to(waveform.device)[None, :, None, None]
    admissible = pairs(words, costs, lookup, config["max_branch_relative_distance"])
    selected, _ = ranked_choices(*admissible, target, variance, config["distance_penalty"],
                                 config["max_changed_slots_per_site"])
    return expand_pairs(words, selected)


@torch.inference_mode()
def infer_arms(encoder, state, task, waveform, events):
    slope = state["maps"][task]["slope"]
    books = [encoder.branches[key]["quantizer"].codebook for key in ("S", "O")]
    lookup = site_lookup(slope, books, waveform.device)
    config = state["assignment"]
    target = centered_theta(waveform)
    words, costs = nearest_words(encoder, waveform, config["nearest_candidates_per_branch"])
    variance = state["maps"][task]["variance"].to(waveform.device)[None, :, None, None]
    return assign(words, costs, lookup, target, shuffled_target(target, events, config["control_seed"]), variance, config)


def read_grid(folder, panel, fold):
    proof = local.read(folder / "summary.json")
    origin = panel[-1]
    parent = proof.get("parent", "original")
    tensor = folder / "assignments.npz"
    weights = folder / "encoder.pt"
    if (proof["status"] != "completed" or proof["fold"] != fold or proof["tokenizer"] != origin
            or proof["scope"] != contract(parent)["scope"] or proof["pilot"] is not False
            or proof["config_sha256"] != config_hash(parent)
            or proof["operator_sha256"] != file_sha256(Path(assign.__code__.co_filename))
            or file_sha256(tensor) != proof["files"][tensor.name]
            or file_sha256(weights) != proof["files"][weights.name]):
        raise ValueError("the actual reassignment grid or quantizer lineage changed")
    with np.load(tensor, allow_pickle=False) as data:
        ids = {name: data[name] for name in ARMS}
        events = data["events"]
    rows = local.panel_rows(panel[0], "train")
    np.testing.assert_array_equal(events, panel[0].id.iloc[rows])
    for name, grid in ids.items():
        if (grid.shape != (len(rows), 4, 4, 15) or grid.dtype != np.uint16
                or proof["hard_id_sha256"][name] != decision.a5.digest(grid)
                or any(grid[:, index].max() >= book.shape[0] for index, book in enumerate(sum(panel[3], [])))):
            raise ValueError("unregistered exact assignment grid")
        np.testing.assert_array_equal(grid[:, 2:], panel[1][rows, 2:])
    return ids, rows, proof


def load_assignment_panel(panel, requested_fold, arm, path):
    """Use one complete, coherent four-flow ID grid for all inference paths."""
    if str(requested_fold) not in {"0", "1", "2"} or arm not in ARMS:
        raise ValueError("theta assignment is registered for a specific training-person fold and arm")
    fold = int(requested_fold)
    folder = Path(path)
    ids, rows, release = read_grid(folder, panel, fold)
    if release.get("inner") is not None:
        raise ValueError("call the inner-fold loader for an inner map's cohort")
    ledger, archived, xy, books, origin = panel
    grid = archived.copy()
    grid[rows] = ids[arm]
    by_task = {}
    train = ledger.iloc[rows]
    for task in TASKS:
        positions = rows[train.task.eq(task).to_numpy()]
        by_task[task] = dict(events=len(positions), sha256=decision.a5.digest(grid[positions]),
                             Hb_lookup_mismatches=0)
    model_id = dict(frozen_tokenizer=origin["tokenizer_sha256"], physical_encoder=release["files"]["encoder.pt"],
                    hard_ids=release["hard_id_sha256"][arm], arm=arm, operator_sha256=release["operator_sha256"])
    return (
        ledger, grid, xy, books,
        dict(origin, source=origin, tokenizer_sha256=sha256(json.dumps(model_id, sort_keys=True).encode()).hexdigest(),
             intervention=arm, exact_assignment_grid=model_id, fold=fold, task_hard_ids=by_task,
             assigned_splits=["train"], assignment_receipt_sha256=file_sha256(folder / "summary.json")),
    )


def emitted(encoder, state, task, waves, events, device, batch):
    words, support = {name: [] for name in ARMS}, []
    for start in range(0, len(waves), batch):
        loc = slice(start, start + batch)
        block = waves[loc].to(device)
        variants, diagnostics = infer_arms(encoder, state, task, block, events[loc])
        repeat = start == 0
        if repeat:
            torch.testing.assert_close(infer_directed(encoder, state, task, block), variants["theta"], rtol=0, atol=0)
            second, _ = infer_arms(encoder, state, task, block, events[loc])
            for name in ARMS:
                torch.testing.assert_close(variants[name], second[name], rtol=0, atol=0)
        for name, v in variants.items():
            words[name].append(v.cpu().numpy().astype(np.uint16))
        support.append(dict(candidates=diagnostics["candidate_pairs"].cpu().numpy(),
                            distinct=diagnostics["matched_distinct"].cpu().numpy(),
                            directed=diagnostics["directed_slots"].cpu().numpy(),
                            **{name: diagnostics["selected_relative_distance"][name].cpu().numpy() for name in ARMS}))
    return {name: np.concatenate(tensors) for name, tensors in words.items()}, {
        key: np.concatenate([record[key] for record in support]) for key in support[0]
    }


def theta_predictions(words, slope, books, device):
    a, b = site_lookup(slope, books, device)
    sites = torch.arange(4, device=device)[None, :, None]
    ids = torch.as_tensor(words.astype(np.int64), device=device)
    return center_slots(a[sites, ids[:, 0]] + b[sites, ids[:, 1]])


def vectors(words, books, device):
    ids = torch.as_tensor(words.astype(np.int64), device=device)
    v = [book.to(device)[ids[:, i]] for i, book in enumerate(books)]
    return center_slots(torch.cat(v, dim=-1)).double()


def fresh_absolute_slope(panel, fit, events, goal, device):
    rows = events.index.get_indexer(fit.index)
    if (rows < 0).any() or not fit.split.eq("train").all():
        raise ValueError("absolute map fit cannot read events outside the named training people")
    words = torch.as_tensor(panel[1][fit.index, :2].astype(np.int64), device=device)
    books = [book.to(device) for book in panel[3][0]]
    values = torch.cat([book[words[:, j]] for j, book in enumerate(books)], dim=-1).double()
    target = torch.as_tensor(goal[rows, ..., :1], dtype=torch.float64, device=device)
    weight = torch.as_tensor(slots.weights(fit), device=device)
    slope, _ = fit_site_affine(values, target, weight, .01)
    return slope[..., 0].float().double().cpu(), dict(
        source="equal-person fit-only 0.01 additive absolute theta ridge",
        fit_event_sha256=decision.a5.digest(fit.id.to_numpy(dtype=str)),
        fit_words_sha256=decision.a5.digest(panel[1][fit.index, :2]),
    )


def setup_maps(cfg, panel, admitted, target, goal, fold_groups, fold, device):
    output = {}
    for task, (fit, held) in fold_groups.items():
        fit_rows = admitted.index.get_indexer(fit.index)
        if (fit_rows < 0).any() or set(fit.subject) & set(held.subject):
            raise ValueError("lookup calibrations must use fitting training people only")
        if cfg["parent"] == "original" and isinstance(fold, int):
            a, proof = encoder_slope(task, fold, panel, fit)
        else:
            a, proof = fresh_absolute_slope(panel, fit, admitted, goal, device)
        mean_variance = np.einsum("n,nst->s", slots.weights(fit) / 15, target[fit_rows].numpy() ** 2)
        output[task] = dict(slope=a.cpu(), variance=torch.from_numpy(mean_variance), source=proof,
                            fit_subjects=sorted(fit.subject.unique().tolist()), held_subjects=sorted(held.subject.unique().tolist()))
    return output


def fit_full(cfg, device):
    """Prepare a reversible fit on all admitted training people without emitting IDs."""
    parent = cfg["parent"]
    panel = training_panel(parent)
    ledger = panel[0]
    rows = local.panel_rows(ledger, "train")
    events = ledger.iloc[rows]
    groups = {task: (events.loc[events.task.eq(task)], events.iloc[:0]) for task in TASKS}
    goal, target_sha = slots.load_training_bands(events)
    target = center_slots(torch.from_numpy(goal[..., 0]).double())
    maps = setup_maps(cfg, panel, events, target, goal, groups, "all_train", device)
    destination = ROOT / cfg["output"] / "complete_train"
    with owner_lock(destination):
        path = destination / "summary.json"
        if path.is_file():
            raise ValueError("retain the existing all-train encoder preparation")
        weights = destination / "encoder.pt"
        state = dict(maps=maps, assignment=cfg["assignment"], original_tokenizer=panel[-1], fold="all_train")
        FIXED.checkpoint(weights, state)
        restored = torch.load(weights, weights_only=True, map_location="cpu")
        for task in TASKS:
            for key in ("slope", "variance"):
                torch.testing.assert_close(maps[task][key], restored["maps"][task][key], atol=0, rtol=0)
        decision.full.json_atomic(path, dict(
            status="completed", scope=cfg["scope"], parent=parent, source_target_sha256=target_sha,
            stage="fit training encoder map only", emitted_assignment_arrays=0,
            ancestor=panel[-1], encoder_sha256=file_sha256(weights), config_sha256=config_hash(parent),
            operator_sha256=file_sha256(Path(assign.__code__.co_filename)), subjects={task: v["fit_subjects"] for task, v in maps.items()},
        ))
    print(f"{parent} reversible full train encoder ready, no ID emission", flush=True)


def fit_centered(words, books, fit, target, weight, device):
    fit_words = words[fit]
    v = vectors(fit_words, books, device)
    slope, _ = fit_site_affine(v, target[fit][..., None], weight, .01)
    return slope[..., 0]


def decode_event(encoder, words, batch, device):
    total = []
    for start in range(0, len(words), batch):
        batch_words = words[start:start + batch]
        fields = encoder.decode_ids(local.known_words(batch_words, device))
        torch.testing.assert_close(fields["sum"], fields["S"] + fields["O"], atol=0, rtol=0)
        total.append(fields["sum"].reshape(-1, 4, 15, 400).cpu())
    return torch.cat(total)


def task_audit(wave, scale, target, choices, fit, held, meta, state, books, encoder, device, batch):
    results, details = [], []
    rng = state["maps"][meta.task.iloc[0]]
    var = rng["variance"].numpy()[None, :, None]
    weight = torch.as_tensor(slots.weights(meta.iloc[fit]), device=device)
    raw = wave[held].double().cpu()
    factors = scale[held].double().cpu()
    targets = target[held].cpu().numpy()
    frozen = fit_centered(choices["nearest"], books, fit, target, weight, device)
    for name, grid in choices.items():
        score = grid[held]
        refit = fit_centered(grid, books, fit, target, weight, device)
        estimates = {
            estimate: theta_predictions(score, slope, books, device).cpu().numpy()
            for estimate, slope in (("selection_lookup", rng["slope"]), ("fresh_frozen_nearest", frozen), ("fresh_retrained", refit))
        }
        wave_hat = decode_event(encoder, score, batch, device).double()
        estimates["actual_hard_decode"] = centered_theta(wave_hat).cpu().numpy()
        rms = (((wave_hat - raw) * factors[..., None, None]).square().mean((1, 2, 3))).numpy()
        for person, part in meta.iloc[held].groupby(decision.full.PERSON, sort=True).indices.items():
            identity = dict(zip(decision.full.PERSON, person, strict=True))
            details.append(dict(**identity, arm=name, waveform_mse_uV2=float(rms[part].mean()), windows=len(part)))
            for estimate, decoded in estimates.items():
                error = (decoded - targets) ** 2
                results.append(dict(**identity, arm=name, estimate=estimate, windows=len(part),
                                    centered_nmse=float((error[part] / var).mean()),
                                    rmse_db=float(error[part].mean() ** .5)))
    return pd.DataFrame(results), pd.DataFrame(details)


def component_audit(encoder, state, cfg, fold, requested, device, batch):
    anchor_cfg, _ = local.joint.anchors.config(local.joint.anchors.CONFIG)
    parts, plan = local.joint.anchors.anchors(dict(anchor_cfg, tasks=list(TASKS)), "train")
    assigned = local.anchor_partitions(parts, requested)
    rows = []
    for task, part in parts.items():
        selected = assigned[task]["held"]
        denominator = part["events"].iloc[selected].reset_index(drop=True)
        indices = local.joint.flat_sites(selected)
        values = {key: array[indices] for key, array in part["wave"].items()}
        reference = values["x"].reshape(-1, 4, 15, 400)
        held_keys = denominator.parent + "/" + denominator.offset.astype(str)
        words, _ = emitted(encoder, state, task, reference, held_keys.to_numpy(), device, batch)
        for arm, grid in words.items():
            data = []
            for start in range(0, len(grid), batch):
                sample = grid[start:start + batch]
                use = slice(start * 4, (start + len(sample)) * 4)
                measured = {key: value[use].numpy() for key, value in values.items()}
                measured.update(o=measured["x"] - measured["s"], mask=np.ones_like(measured["x"], dtype=bool))
                leaves = encoder.decode_ids(local.known_words(sample, device))
                torch.testing.assert_close(leaves["sum"], leaves["S"] + leaves["O"], rtol=0, atol=0)
                decoded = {key: value.cpu().numpy() for key, value in leaves.items()}
                score = base_training_metrics(decoded, measured, 1)
                data.append(score["nmse"][:, :, 0].reshape(-1, 4, 3).mean(1))
            sample = np.concatenate(data)
            for subject, ids in denominator.groupby("subject").indices.items():
                for j, component in enumerate(PHYSICAL):
                    rows.append(dict(task=task, fold=fold, arm=arm, subject=subject, component=component, anchors=len(ids),
                                     nmse=float(sample[ids, j].mean())))
    return pd.DataFrame(rows), dict(g0_plan=plan, anchors={key: len(v["held"]) for key, v in assigned.items()},
                                    excluded={task: part["excluded"] for task, part in parts.items()})


def guards(metrics, waveform, vocab, components, spec):
    limits = spec["measure"]
    paired, summary = [], {}
    for task in TASKS:
        outcomes = {}
        tests = metrics.loc[metrics.task.eq(task)]
        for estimate, portion in tests.groupby("estimate"):
            base = portion.loc[portion.arm.eq("theta")]
            values = {}
            for control in ("nearest", "shuffled", "matched"):
                ref = portion.loc[portion.arm.eq(control)]
                a, b = [points.set_index("subject").centered_nmse for points in (base, ref)]
                p = paired_subject_bootstrap(base.to_dict("records"), ref.to_dict("records"),
                                             value="centered_nmse", seed=8939)
                p["people_improved"] = int((a < b).sum())
                values[control] = p
                paired.append(dict(task=task, estimate=estimate, reference=control, **p))
            outcomes[estimate] = values
        physical = waveform.loc[waveform.task.eq(task)].groupby("arm").waveform_mse_uV2.mean()
        native = float(physical["theta"] / physical["nearest"] - 1)
        err = components.loc[components.task.eq(task)].groupby(["arm", "component"]).nmse.mean().unstack()
        fidelity = err.loc["theta"] / err.loc["nearest"] - 1
        usage = vocab.loc[vocab.task.eq(task)].groupby(["arm", "stream"]).supported_coverage.mean().unstack("arm")
        coverage = (usage.theta / usage.nearest).to_dict()
        decoded = tests.loc[tests.estimate.eq("actual_hard_decode")].groupby("arm").centered_nmse.mean()
        decoded_delta = float(decoded["theta"] / decoded["nearest"] - 1)
        practical = limits["practical_centered_nmse_gain"]
        refit = [outcomes["fresh_retrained"][reference] for reference in ("nearest", "matched", "shuffled")]
        gain = all(x["mean_difference"] <= -practical and x["people_improved"] > x["subjects"] / 2 for x in refit)
        passed = (native <= limits["maximum_relative_total_waveform_mse_increase"]
                  and fidelity.max() <= limits["maximum_relative_component_nmse_increase"]
                  and min(coverage.values()) >= limits["minimum_training_supported_id_retention_ratio"]
                  and decoded_delta <= limits["maximum_relative_decoded_theta_nmse_increase"])
        summary[task] = dict(theta=outcomes, total_voltage_mse_relative=native, component_nmse_relative=fidelity.to_dict(),
                             decoded_theta_nmse_relative=decoded_delta, supported_id_retention=coverage,
                             task_reader_feasible=bool(gain and passed), useful_independent_readout=bool(gain),
                             waveform_and_vocabulary_preserved=bool(passed))
    return pd.DataFrame(paired), summary


def run_one(cfg, fold, device, batch, pilot):
    began = time.monotonic()
    parent = cfg["parent"]
    panel = training_panel(parent)
    ledger, all_words, _, books, origin = panel
    admitted = ledger.iloc[local.panel_rows(ledger, "train")]
    fold_groups = {task: decision.full.person_folds(admitted.loc[admitted.task.eq(task)], 3)[fold] for task in TASKS}
    (wave, _), scale, measurements = measured_training_panel(ledger)
    goal, goal_sha = slots.load_training_bands(admitted)
    target = centered_theta(wave)
    stable = center_slots(torch.from_numpy(goal[..., 0]).double())
    torch.testing.assert_close(target, stable, atol=2e-4, rtol=1e-5)
    model = local.parent_model(parent, panel)
    encoder = model.nets[0].to(device)
    if bool(encoder.training):
        raise ValueError("assignment uses the frozen parent EEG encoder")
    destination = ROOT / cfg["output"] / ("pilot" if pilot else "") / f"fold_{fold}"
    original_words = all_words[admitted.index]
    with owner_lock(destination):
        if (destination / "summary.json").is_file():
            raise ValueError("completed bounded EEG assignment evidence is retained")
        maps = setup_maps(cfg, panel, admitted, target, goal, fold_groups, fold, device)
        state = dict(maps=maps, assignment=cfg["assignment"], original_tokenizer=origin, fold=fold)
        calibration = destination / "encoder.pt"
        FIXED.checkpoint(calibration, state)
        live = torch.load(calibration, map_location="cpu", weights_only=True)
        results, waveform, vocab, moved, replay = [], [], [], [], {}
        full_words = {arm: original_words.copy() for arm in ARMS}
        for task, (fit, held) in fold_groups.items():
            rows = np.flatnonzero(admitted.task.eq(task))
            all_meta = admitted.iloc[rows].reset_index(drop=True)
            training = pd.Index(all_meta.id).get_indexer(fit.id)
            assessment = pd.Index(all_meta.id).get_indexer(held.id)
            if pilot:
                evaluation = assessment[:16]
                turned, support = emitted(encoder, live, task, wave[rows][evaluation],
                                          all_meta.id.iloc[evaluation].to_numpy(), device, batch)
                match = (turned["nearest"] == original_words[rows][evaluation, :2]).mean((0, 2, 3))
                switch = (turned["nearest"] != turned["theta"]).any(1)
                replay[task] = {"historical_nearest_match": match.tolist(), "events": len(evaluation),
                                "changed_site_slots": int(switch.sum()), "matched_distinct": int(support["distinct"].sum()),
                                "max_site_switches": int(switch.sum(-1).max())}
                print(task, replay[task], flush=True)
                continue
            choices, trace = emitted(encoder, live, task, wave[rows], all_meta.id.to_numpy(), device, batch)
            match = (choices["nearest"] == original_words[rows, :2]).mean((0, 2, 3))
            if (match < cfg["measure"]["minimum_historical_nearest_id_agreement"]).any():
                raise ValueError("faithful live nearest replay drifts from the archived D1 words")
            for arm, grid in choices.items():
                full_words[arm][rows, :2] = grid
            scores, physical = task_audit(wave[rows], scale[rows, 0], target[rows].to(device), choices, training, assessment,
                                          all_meta, live, books[0], encoder, device, batch)
            results.append(scores.assign(fold=fold, task=task))
            waveform.append(physical.assign(fold=fold, task=task))
            for arm in ARMS:
                diff = (choices[arm][assessment] != choices["nearest"][assessment]).any(1)
                if diff.sum(-1).max() > cfg["assignment"]["max_changed_slots_per_site"]:
                    raise ValueError("emitted hard assignments exceeded the registered budget")
                shifts = trace[arm][assessment]
                for people, positions in all_meta.iloc[assessment].groupby(decision.full.PERSON).indices.items():
                    block = diff[positions]
                    moved.append(dict(task=task, fold=fold, arm=arm, subject=people[1], windows=len(block),
                                      changed_site_slots=int(block.sum()),
                                      selected_pair_distance=float(shifts[positions][block].mean()) if block.any() else 0.,
                                      max_site_switches=int(block.sum(-1).max()),
                                      mean_eligible_pairs=float(trace["candidates"][assessment][positions].mean()),
                                      control_different_slots=int(trace["distinct"][assessment][positions].sum())))
            replay[task] = {"historical_nearest_match": match.tolist(), "fit": len(training), "held": len(assessment)}
            print(task, replay[task], flush=True)
        if pilot:
            decision.full.json_atomic(destination / "summary.json", dict(
                status="completed", pilot=True, scope=cfg["scope"], runtime=time.monotonic()-began,
                cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
                nearest_replay=replay, implementation_sha256=file_sha256(__file__)))
            return
        all_fit = np.concatenate([admitted.index.get_indexer(fit.index) for fit, _ in fold_groups.values()])
        all_held = np.concatenate([admitted.index.get_indexer(held.index) for _, held in fold_groups.values()])
        for arm, array in full_words.items():
            np.testing.assert_array_equal(array[:, 2:], original_words[:, 2:])
            table = local.vocabulary(array[all_fit], admitted.iloc[all_fit], array[all_held], admitted.iloc[all_held],
                                     cfg["measure"]["id_support"])
            vocab.append(table.assign(fold=fold, arm=arm))
        components, source = component_audit(encoder, live, cfg, fold, local.split_people(ledger, str(fold)), device, batch)
        files = {"theta_people.csv": pd.concat(results, ignore_index=True),
                 "waveform_people.csv": pd.concat(waveform, ignore_index=True), "components_people.csv": components,
                 "vocabulary.csv": pd.concat(vocab, ignore_index=True), "switches_people.csv": pd.DataFrame(moved)}
        for name, data in files.items():
            decision.full.csv_atomic(data, destination / name)
        emitted_grid = destination / "assignments.npz"
        save_npz_atomic(emitted_grid, events=admitted.id.to_numpy(dtype=str), **full_words)
        decision.full.json_atomic(destination / "summary.json", dict(
            status="completed", scope=cfg["scope"], parent=parent, tokenizer=origin, config_sha256=config_hash(parent),
            implementation_sha256=file_sha256(__file__), operator_sha256=file_sha256(Path(assign.__code__.co_filename)),
            native_source=measurements, target_source_sha256=goal_sha, exact_Hb=True, pilot=False,
            assignment=cfg["assignment"], fold=fold, component_source=source, nearest_replay=replay,
            hard_id_sha256={name: decision.a5.digest(array) for name, array in full_words.items()},
            fit_maps={task: {name: vals for name, vals in details.items() if name not in ("slope", "variance")}
                      for task, details in maps.items()},
            files={name: file_sha256(destination / name) for name in (*files.keys(), emitted_grid.name, calibration.name)},
            elapsed_s=time.monotonic()-began, invocation=os.environ.get("INVOCATION_ID"),
            max_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        ))


def assess(cfg):
    tables = {key: [] for key in ("theta_people.csv", "waveform_people.csv", "vocabulary.csv", "components_people.csv", "switches_people.csv")}
    sources = {}
    destination = ROOT / cfg["output"]
    for fold in cfg["folds"]:
        folder = destination / f"fold_{fold}"
        summary = local.read(folder / "summary.json")
        for name in tables:
            path = folder / name
            if summary["status"] != "completed" or summary["files"][name] != file_sha256(path):
                raise ValueError("complete exact held assignment evidence is required")
            tables[name].append(pd.read_csv(path))
        sources[fold] = file_sha256(folder / "summary.json")
    tables = {name: pd.concat(block, ignore_index=True) for name, block in tables.items()}
    contrasts, result = guards(*(tables[name] for name in list(tables)[:4]), cfg)
    with owner_lock(destination, "assess"):
        tables["contrasts.csv"] = contrasts
        for name, table in tables.items():
            decision.full.csv_atomic(table, destination / name)
        decision.full.json_atomic(destination / "summary.json", dict(
            status="completed", scope=cfg["scope"], parent=cfg["parent"], tasks=result, sources=sources,
            config_sha256=config_hash(cfg["parent"]), files={name: file_sha256(destination / name) for name in tables}))
    print(json.dumps(result, indent=2))


def synthetic(cfg):
    torch.manual_seed(7391)
    words = (torch.arange(6)[None, None, None].expand(3, 4, 15, 6),) * 2
    costs = (torch.tensor([0., .13, .13, .14, .14, .15])[None, None, None].expand_as(words[0]),) * 2
    lookup = torch.linspace(-1., 1., 6).double().expand(4, 6)
    target = center_slots(torch.rand(3, 4, 15).double() * 2.)
    predictions, metrics = assign(words, costs, (lookup, lookup), target, target.flip(-1), torch.ones(1, 4, 1, 1),
                                  cfg["assignment"])
    assert predictions["theta"].shape == (3, 2, 4, 15)
    assert (predictions["theta"] != predictions["nearest"]).any(1).sum(-1).max() <= 3
    assert predictions["theta"].ne(predictions["nearest"]).any()
    torch.testing.assert_close(predictions["theta"].ne(predictions["nearest"]),
                               predictions["matched"].ne(predictions["nearest"]), atol=0, rtol=0)
    mse = lambda ids: (center_slots(lookup[0][ids[:, 0]] + lookup[0][ids[:, 1]]) - target).square().mean()
    assert mse(predictions["theta"]) < mse(predictions["nearest"])
    assert metrics["matched_distinct"].any()
    print("synthetic joint word search, matched branch control, exact centering and sparse budget passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dry-run", "pilot", "score", "assess", "fit-full"))
    parser.add_argument("--parent", choices=local.PARENTS, default="original")
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    if min(args.threads, args.batch) <= 0:
        parser.error("positive thread and batch counts required")
    torch.set_num_threads(args.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    cfg = contract(args.parent)
    if args.stage == "dry-run":
        synthetic(cfg)
    elif args.stage == "assess":
        assess(cfg)
    elif args.stage == "fit-full":
        with torch.inference_mode():
            fit_full(cfg, torch.device(args.device))
    else:
        with torch.inference_mode():
            run_one(cfg, args.fold, torch.device(args.device), args.batch, args.stage == "pilot")


if __name__ == "__main__":
    main()
