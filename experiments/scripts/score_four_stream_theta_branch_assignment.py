"""Replay R10 centered-theta assignment with only one editable EEG stream."""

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

import score_four_stream_theta_assignment as joint
from run_dual_component_tokenizer import owner_lock
from src.analysis.dual_component_tokenizer import base_training_metrics, paired_subject_bootstrap
from src.tokenizers.eeg_theta_assignment import center_slots, nearest_words
from src.tokenizers.eeg_theta_branch_assignment import one_branch
from src.utils.io import file_sha256, save_npz_atomic


CONFIG = joint.CONFIG.with_name("four_stream_theta_branch_assignment_v1.yaml")
OUT = joint.RUN / "theta_branch_assignment"
ARMS = (*joint.ARMS, "theta_o")
FILES = ("theta_people.csv", "waveform_people.csv", "components_people.csv", "vocabulary.csv", "switches_people.csv")


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    basis = joint.contract("original")
    if (joint.ROOT / cfg["output"] != OUT or joint.ROOT / cfg["predecessor"] != joint.CONFIG
            or any(cfg[key] != basis[key] for key in ("scope", "parent", "tasks", "folds"))
            or cfg["arms"] != dict(nearest="neither", theta="S", shuffled="S", matched="S", theta_o="O")):
        raise ValueError("expected the fixed single-branch follow-up to the original train-only R10")
    return cfg, basis


def infer(encoder, state, task, waveform, events=None):
    settings = state["assignment"]
    target = joint.centered_theta(waveform)
    words, costs = nearest_words(encoder, waveform, settings["nearest_candidates_per_branch"])
    v = state["maps"][task]
    variance = v["variance"].to(waveform.device)[None, :, None, None]
    books = [encoder.branches[component]["quantizer"].codebook for component in ("S", "O")]
    lookup = joint.site_lookup(v["slope"], books, waveform.device)
    shuffled = None if events is None else joint.shuffled_target(target, events, settings["control_seed"])
    source, s = one_branch(words, costs, lookup, target, variance, settings, 0, shuffled=shuffled)
    if events is None:
        return source["theta"]
    residual, o = one_branch(words, costs, lookup, target, variance, settings, 1)
    source["theta_o"] = residual["theta"]
    return source, dict(
        **s["relative_distance"], theta_o=o["relative_distance"]["theta"],
        candidates_s=s["candidate_pairs"], candidates_o=o["candidate_pairs"], distinct=s["distinct_matched"],
    )


def check_grid(choices, max_slots):
    nearest = choices["nearest"]
    for arm, values in choices.items():
        fixed = 0 if arm == "theta_o" else 1
        if not np.array_equal(values[:, fixed], nearest[:, fixed]):
            raise ValueError("branch-fixed assignment changed its nearest-only EEG stream")
        if ((values != nearest).any(axis=1).sum(axis=-1) > max_slots).any():
            raise ValueError("branch-fixed assignment exceeded its registered location budget")
    changed = choices["theta"] != nearest
    np.testing.assert_array_equal(changed, choices["matched"] != nearest)


@torch.inference_mode()
def emit(encoder, state, task, waves, events, device, batch):
    batches, diagnostics = [], []
    for start in range(0, len(waves), batch):
        loc = slice(start, start + batch)
        block = waves[loc].to(device)
        choices, support = infer(encoder, state, task, block, events[loc])
        if start == 0:
            torch.testing.assert_close(infer(encoder, state, task, block), choices["theta"], rtol=0, atol=0)
        batches.append({arm: values.cpu().numpy().astype(np.uint16) for arm, values in choices.items()})
        diagnostics.append({name: values.cpu().numpy() for name, values in support.items()})
    grids = {arm: np.concatenate([data[arm] for data in batches]) for arm in ARMS}
    controls = {key: np.concatenate([data[key] for data in diagnostics]) for key in diagnostics[0]}
    check_grid(grids, state["assignment"]["max_changed_slots_per_site"])
    return grids, controls


def g0_audit(encoder, state, ledger, fold, device, batch):
    # R10's G0 audit fixes its own joint emitter. Use the same anchors and metric with this restricted emitter.
    anchors = joint.local.joint.anchors
    config, _ = anchors.config(anchors.CONFIG)
    parts, plan = anchors.anchors(dict(config, tasks=list(joint.TASKS)), "train")
    membership = joint.local.split_people(ledger, str(fold))
    row_masks = joint.local.anchor_partitions(parts, membership)
    rows = []
    for task, data in parts.items():
        mask = row_masks[task]["held"]
        events = data["events"].iloc[mask].reset_index(drop=True)
        indices = joint.local.joint.flat_sites(mask)
        values = {key: array[indices] for key, array in data["wave"].items()}
        waves = values["x"].reshape(-1, 4, 15, 400)
        keys = (events.parent + "/" + events.offset.astype(str)).to_numpy()
        emitted, _ = emit(encoder, state, task, waves, keys, device, batch)
        for arm, grid in emitted.items():
            scores = []
            for lo in range(0, len(grid), batch):
                selected = grid[lo:lo + batch]
                sl = slice(lo * 4, (lo + len(selected)) * 4)
                measured = {key: value[sl].numpy() for key, value in values.items()}
                measured.update(o=measured["x"] - measured["s"], mask=np.ones_like(measured["x"], dtype=bool))
                result = encoder.decode_ids(joint.local.known_words(selected, device))
                torch.testing.assert_close(result["sum"], result["S"] + result["O"], atol=0, rtol=0)
                observed = {key: value.cpu().numpy() for key, value in result.items()}
                score = base_training_metrics(observed, measured, 1)
                scores.append(score["nmse"][:, :, 0].reshape(-1, 4, 3).mean(1))
            held_scores = np.concatenate(scores)
            for person, members in events.groupby("subject").indices.items():
                for component, error in zip(joint.PHYSICAL, held_scores[members].mean(0), strict=True):
                    rows.append(dict(task=task, fold=fold, arm=arm, subject=person, component=component,
                                     anchors=len(members), nmse=float(error)))
    return pd.DataFrame(rows), dict(g0_plan=plan, anchors={key: len(data["held"]) for key, data in row_masks.items()},
                                    excluded={task: data["excluded"] for task, data in parts.items()})


def r10_state(panel, fold):
    original = joint.OUT / f"fold_{fold}"
    words, rows, proof = joint.read_grid(original, panel, fold)
    state = torch.load(original / "encoder.pt", map_location="cpu", weights_only=True)
    if state["fold"] != fold or state["original_tokenizer"] != panel[-1] or state["assignment"] != proof["assignment"]:
        raise ValueError("released encoder does not match the corresponding R10 integer grid")
    return words, rows, state, proof, file_sha256(original / "summary.json")


def check_cohorts(state, task, fit, held):
    settings = state["maps"][task]
    for key, population in (("fit_subjects", fit), ("held_subjects", held)):
        if not population.split.eq("train").all() or settings[key] != sorted(population.subject.unique()):
            raise ValueError("R11 score population differs from the immutable R10 map cohort")


def switch_rows(meta, assessment, variants, trace):
    outputs = []
    directed = (variants["theta"] != variants["nearest"]).any(1)
    for arm, grid in variants.items():
        diff = (grid[assessment] != variants["nearest"][assessment]).any(1)
        matched = trace["distinct"][assessment]
        for subject, positions in meta.iloc[assessment].groupby(joint.decision.full.PERSON).indices.items():
            decisions = diff[positions]
            costs = trace[arm][assessment][positions]
            outputs.append(dict(
                **dict(zip(joint.decision.full.PERSON, subject, strict=True)), arm=arm, windows=len(positions),
                changed_site_slots=int(decisions.sum()), max_site_switches=int(decisions.sum(-1).max()),
                selected_distance=float(costs[decisions].mean()) if decisions.any() else 0,
                matched_distinct_slots=int(matched[positions].sum()),
                directed_s_slots=int(directed[assessment][positions].sum()),
                average_available=float(trace["candidates_o" if arm == "theta_o" else "candidates_s"][assessment][positions].mean()),
            ))
    return pd.DataFrame(outputs)


@torch.inference_mode()
def score(fold, device, batch, pilot):
    cfg, basis = contract()
    start = time.monotonic()
    panel = joint.training_panel("original")
    ledger, words, _, books, origin = panel
    prior_words, admitted, state, previous, receipt_sha = r10_state(panel, fold)
    (wave, _), scale, native = joint.measured_training_panel(ledger)
    if native != previous["native_source"]:
        raise ValueError("same-event branch comparison requires exact previous waveform support")
    stable, target_sha = joint.slots.load_training_bands(ledger.iloc[admitted])
    target = joint.centered_theta(wave)
    torch.testing.assert_close(target, center_slots(torch.from_numpy(stable[..., 0]).double()), atol=2e-4, rtol=1e-5)
    if target_sha != previous["target_source_sha256"]:
        raise ValueError("R11 must use the retained R10 theta target bank")
    encoder = joint.local.parent_model("original", panel).nets[0].to(device)
    destination = OUT / ("pilot" if pilot else "") / f"fold_{fold}"
    with owner_lock(destination):
        if (destination / "summary.json").exists():
            raise FileExistsError("retain the completed branch-restricted release")
        scored = {name: [] for name in FILES}
        blocks = {arm: words[admitted].copy() for arm in ARMS}
        roster = ledger.iloc[admitted].reset_index(drop=True)
        all_fit, all_held, findings = [], [], {}
        for task in joint.TASKS:
            ix = np.flatnonzero(roster.task.eq(task))
            meta = roster.iloc[ix].reset_index(drop=True)
            fit, held = joint.decision.full.person_folds(meta, 3)[fold]
            check_cohorts(state, task, fit, held)
            assess = held.index.to_numpy()
            training = fit.index.to_numpy()
            # Parity requires the same contiguous batch shape as the original R10 emission.
            selected = np.arange(batch if pilot else len(meta))
            variants, trace = emit(encoder, state, task, wave[ix][selected], meta.id.iloc[selected].to_numpy(), device, batch)
            np.testing.assert_array_equal(variants["nearest"], prior_words["nearest"][ix][selected, :2])
            findings[task] = dict(events=len(selected),
                                  switched_s=int((variants["theta"] != variants["nearest"]).any(1).sum()),
                                  switched_o=int((variants["theta_o"] != variants["nearest"]).any(1).sum()),
                                  matched_distinct_slots=int(trace["distinct"].sum()))
            print(task, findings[task], flush=True)
            if pilot:
                continue
            for arm, grid in variants.items():
                blocks[arm][ix, :2] = grid
            metrics, waveforms = joint.task_audit(wave[ix], scale[ix, 0], target[ix].to(device),
                                                  variants, training, assess, meta, state, books[0], encoder, device, batch)
            for output, table in zip(("theta_people.csv", "waveform_people.csv", "switches_people.csv"),
                                     (metrics, waveforms, switch_rows(meta, assess, variants, trace)), strict=True):
                scored[output].append(table.assign(task=task, fold=fold))
            all_fit.extend(ix[training])
            all_held.extend(ix[assess])
        payload = dict(status="completed", scope=cfg["scope"], parent="original", fold=fold, pilot=pilot, tokenizer=origin,
                       source_summary_sha256=receipt_sha, exact_nearest=True, measurements=native, diagnostics=findings,
                       r10_encoder_sha256=previous["files"]["encoder.pt"],
                       inference_batch=batch, cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
                       if device.type == "cuda" else None,
                       config_sha256=file_sha256(CONFIG), operator_sha256=file_sha256(one_branch.__code__.co_filename),
                       implementation_sha256=file_sha256(__file__), target_source_sha256=target_sha,
                       elapsed_s=time.monotonic() - start, invocation=os.environ.get("INVOCATION_ID"))
        if not pilot:
            for arm, grid in blocks.items():
                np.testing.assert_array_equal(grid[:, 2:], words[admitted, 2:])
                vocab = joint.local.vocabulary(grid[all_fit], roster.iloc[all_fit], grid[all_held], roster.iloc[all_held],
                                               basis["measure"]["id_support"])
                scored["vocabulary.csv"].append(vocab.assign(fold=fold, arm=arm))
            components, evidence = g0_audit(encoder, state, ledger, fold, device, batch)
            scored["components_people.csv"].append(components)
            for name, tables in scored.items():
                joint.decision.full.csv_atomic(pd.concat(tables, ignore_index=True), destination / name)
            save_npz_atomic(destination / "assignments.npz", events=roster.id.to_numpy(dtype=str), **blocks)
            payload.update(component_source=evidence, exact_Hb=True,
                           hard_id_sha256={arm: joint.decision.a5.digest(grid) for arm, grid in blocks.items()},
                           files={name: file_sha256(destination / name) for name in (*FILES, "assignments.npz")})
        joint.decision.full.json_atomic(destination / "summary.json", payload)


def read_release(panel, fold, arm, folder):
    cfg, _ = contract()
    if arm not in ARMS or fold not in cfg["folds"] or folder.resolve() != (OUT / f"fold_{fold}").resolve():
        raise ValueError("unregistered exact R11 grid requested")
    source = joint.local.read(folder / "summary.json")
    if (source["status"] != "completed" or source["pilot"] or not source["exact_Hb"]
            or source["scope"] != cfg["scope"] or source["fold"] != fold or source["tokenizer"] != panel[-1]
            or source["config_sha256"] != file_sha256(CONFIG)
            or source["operator_sha256"] != file_sha256(one_branch.__code__.co_filename)
            or source["source_summary_sha256"] != file_sha256(joint.OUT / f"fold_{fold}" / "summary.json")):
        raise ValueError("reader may only consume the signed actual R11 integer release")
    if (source["files"]["assignments.npz"] != file_sha256(folder / "assignments.npz")
            or source["r10_encoder_sha256"] != file_sha256(joint.OUT / f"fold_{fold}" / "encoder.pt")):
        raise ValueError("R11 deployed grid or its immutable R10 encoder source changed")
    indices = joint.local.panel_rows(panel[0], "train")
    with np.load(folder / "assignments.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["events"], panel[0].id.iloc[indices])
        nearest, selected = saved["nearest"], saved[arm]
    if (selected.shape != (len(indices), 4, 4, 15) or selected.dtype != np.uint16
            or joint.decision.a5.digest(selected) != source["hard_id_sha256"][arm]
            or joint.decision.a5.digest(nearest) != source["hard_id_sha256"]["nearest"]
            or any(selected[:, i].max() >= len(book) for i, book in enumerate(sum(panel[3], [])))):
        raise ValueError("R11 hard tensor has different IDs, shape or dictionaries")
    frozen = 0 if arm == "theta_o" else 1
    np.testing.assert_array_equal(selected[:, frozen], nearest[:, frozen])
    np.testing.assert_array_equal(selected[:, 2:], panel[1][indices, 2:])
    return selected, indices, source


def load_assignment_panel(panel, fold, arm, folder):
    """Bind a nominal reader to the coherent actual R11 integer grid for all streams."""
    selected, indices, receipt = read_release(panel, int(fold), arm, Path(folder))
    meta, original, xy, books, identity = panel
    words = original.copy()
    words[indices] = selected
    model = dict(original_tokenizer=identity["tokenizer_sha256"], hard_ids=receipt["hard_id_sha256"][arm],
                 physical_encoder=receipt["r10_encoder_sha256"], arm=arm, operator=receipt["operator_sha256"])
    proof = {task: dict(events=len(idx), sha256=joint.decision.a5.digest(words[idx]), Hb_lookup_mismatches=0)
             for task in joint.TASKS for idx in [indices[meta.task.iloc[indices].eq(task)]]}
    return meta, words, xy, books, dict(identity, source=identity, intervention=arm, fold=int(fold),
                                       tokenizer_sha256=sha256(json.dumps(model, sort_keys=True).encode()).hexdigest(),
                                       exact_assignment_grid=model, task_hard_ids=proof, assigned_splits=["train"],
                                       assignment_receipt_sha256=file_sha256(Path(folder) / "summary.json"))


def score_all():
    cfg, basis = contract()
    combined, prior_proof = {name: [] for name in FILES}, {}
    for fold in cfg["folds"]:
        folder = OUT / f"fold_{fold}"
        receipt = joint.local.read(folder / "summary.json")
        if receipt["status"] != "completed" or receipt["pilot"] or receipt["config_sha256"] != file_sha256(CONFIG):
            raise ValueError("expected the exact three held single-branch releases")
        prior_proof[fold] = file_sha256(folder / "summary.json")
        for name in FILES:
            if receipt["files"][name] != file_sha256(folder / name):
                raise ValueError(f"changed R11 evidence {name}")
            combined[name].append(pd.read_csv(folder / name, dtype={"subject": str}))
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in combined.items()}
    contrasts, guards = joint.guards(*(tables[name] for name in FILES[:2]),
                                     tables["vocabulary.csv"], tables["components_people.csv"], basis)
    previous = joint.local.read(joint.OUT / "summary.json")
    comparisons = []
    for file, fields, metric in (
        ("theta_people.csv", ["estimate"], "centered_nmse"),
        ("waveform_people.csv", [], "waveform_mse_uV2"),
        ("components_people.csv", ["component"], "nmse"),
    ):
        archive = joint.OUT / file
        if previous["files"][file] != file_sha256(archive):
            raise ValueError("registered R10 comparison table changed")
        earlier = pd.read_csv(archive, dtype={"subject": str})
        for keys, data in tables[file].groupby(["task", *fields]):
            task, *detail = keys if isinstance(keys, tuple) else (keys,)
            part = earlier.loc[earlier.task.eq(task)]
            for name, val in zip(fields, detail, strict=True):
                part = part.loc[part[name].eq(val)]
            for arm in ("theta", "theta_o"):
                for label, base in (("r10_joint", part.loc[part.arm.eq("theta")]),
                                    ("nearest", data.loc[data.arm.eq("nearest")])):
                    candidate = data.loc[data.arm.eq(arm)]
                    if not set(zip(candidate.subject, candidate.fold)) == set(zip(base.subject, base.fold)):
                        raise ValueError("R10 versus R11 needs identical held participant support")
                    values = paired_subject_bootstrap(candidate.to_dict("records"), base.to_dict("records"),
                                                      value=metric, seed=basis["assignment"]["control_seed"])
                    comparisons.append(dict(task=task, candidate=arm, reference=label, metric=metric,
                                            **dict(zip(fields, detail, strict=True)), **values))
    tables.update({"s_shuffled_contrasts.csv": contrasts, "branch_comparisons.csv": pd.DataFrame(comparisons)})
    with owner_lock(OUT, "assessment"):
        path = OUT / "summary.json"
        if path.exists():
            raise FileExistsError("retain the existing R11 assessment")
        for name, data in tables.items():
            joint.decision.full.csv_atomic(data, OUT / name)
        joint.decision.full.json_atomic(path, dict(status="completed", scope=cfg["scope"], parent="original",
            config_sha256=file_sha256(CONFIG), original_r10_summary_sha256=file_sha256(joint.OUT / "summary.json"),
            physical_guards=guards, releases=prior_proof, files={name: file_sha256(OUT / name) for name in tables}))
    print(pd.DataFrame(comparisons)[["task", "candidate", "reference", "metric", "mean_difference"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "score", "assess"))
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.mha.set_fastpath_enabled(False)
    if args.batch <= 0:
        parser.error("positive batch size required")
    if args.stage == "assess":
        score_all()
    else:
        score(args.fold, torch.device(args.device), args.batch, pilot=args.stage == "pilot")
