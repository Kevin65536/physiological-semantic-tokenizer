"""Replay frozen public source messages on the matched R11 and R12 bodies."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import torch

import fit_four_stream_assignment_full_reader as full_reader
import fit_four_stream_theta_shared_teacher_pairing_full as full
import score_four_stream_shared_theta_deployment as release
import score_four_stream_theta_shared_teacher_pairing as held
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_decision import donor_indices
from src.foundation.four_stream_eeg_offset import EEGMarginOffset
from src.utils.io import file_sha256


ROOT, trainer = full.ROOT, full.trainer
EFFECTS, REPLAY = held.effects, held.replay
FREEZE = trainer.RUN / "final_freeze.json"


def hash_mapping(mapping):
    return sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def public_folder(grid):
    return ROOT / full.contract(grid)["output"] / "public"


def paired_assets(seed, grid="theta"):
    root = full.folder(seed, grid=grid)
    path = root / "summary.json"
    cfg = full.contract(grid)
    record = trainer.decision.a5.read(path)
    identity = record["identity"]
    if (record["status"] != "prepared_train_only" or identity["pilot"] or identity["seed"] != seed
            or identity["scope"] != ["train"] or identity["epochs"] != cfg["reader_epochs"]
            or identity["config_sha256"] != file_sha256(full.config_path(grid))
            or identity["training_binding"] != full.training_binding(seed, grid)):
        raise ValueError("the exact full-train source-control fit certificate changed")
    details, receipts, draws = {}, {}, {}
    for role in held.ROLES:
        assets = root / role
        receipt = trainer.get_receipt(assets)
        fit = assets / "fit.json"
        if (record["fit_receipts"][role] != file_sha256(fit) or receipt["identity"]["arm"] != role
                or any(receipt["identity"][key] != value for key, value in identity.items())):
            raise ValueError("a paired-trained body is not the nominated complete train fit")
        receipts[role] = receipt
        draws[role] = pd.read_csv(assets / "draws.csv", dtype=str)
        checkpoint = assets / f"model_epoch_{cfg['reader_epochs']}.pt"
        details[role] = dict(fit=str(fit.relative_to(ROOT)), fit_sha256=file_sha256(fit),
                             checkpoint=str(checkpoint.relative_to(ROOT)),
                             checkpoint_sha256=receipt["files"][checkpoint.name])
    EFFECTS.verify_paired_exposure(
        receipts["paired_only"], receipts["mismatched"], draws["paired_only"], draws["mismatched"]
    )
    return record, details, file_sha256(path)


def public_binding(name, theta_job, seed, grid="theta"):
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", item) for item in (name, theta_job)):
        raise ValueError("use stable names for the existing root freeze")
    cfg = full.contract(grid)
    _, signatures, training = paired_assets(seed, grid)
    expected = release.public_binding(cfg["parent"], seed, grid, "learned")
    nominal = release.public_binding(cfg["parent"], seed, "historical", "learned")
    sources = (full.config_path(grid), full.__file__, held.__file__, REPLAY.__file__, EFFECTS.__file__, __file__)
    return dict(name=name, theta_job=theta_job, parent=cfg["parent"], seed=seed, grid=grid,
                epoch=cfg["reader_epochs"], candidate_binding_sha256=hash_mapping(expected),
                paired_fit_receipts=signatures, paired_training_summary_sha256=training,
                original_nominal_8_fit=nominal["training_fit"],
                original_nominal_8_binding_sha256=hash_mapping(nominal),
                sources={str(Path(source).relative_to(ROOT)): file_sha256(source) for source in sources})


def frozen_pairing(name):
    plan = trainer.decision.a5.read(FREEZE)
    cfg = full.contract()
    candidates = [entry for entry in plan.get(cfg["freeze_jobs"], ()) if entry.get("name") == name]
    if len(candidates) != 1:
        raise ValueError("public source replay requires its unique row in the existing root final freeze")
    job = candidates[0]
    if job != public_binding(name, job["theta_job"], job["seed"], job["grid"]):
        raise ValueError("the source-control weights or public route differ from the root freeze")
    target, existing, digest = release.frozen_job(job["theta_job"])
    ready = release.public_binding("original", job["seed"], job["grid"], "learned")
    if (existing != plan or digest != file_sha256(FREEZE)
            or hash_mapping(ready) != job["candidate_binding_sha256"]
            or any(target.get(key) != value for key, value in ready.items())):
        raise ValueError("source replays must use the same admitted normal candidate and public provider")
    return job, target, plan, digest


def restore_role(role, job, device):
    p = job["paired_fit_receipts"][role]
    file = ROOT / p["checkpoint"]
    receipt_path = ROOT / p["fit"]
    state = trainer.full.load_local_fit(file)
    receipt = trainer.decision.a5.read(receipt_path)
    identity = receipt["identity"]
    if (file_sha256(file) != p["checkpoint_sha256"] or file_sha256(receipt_path) != p["fit_sha256"]
            or state["identity"] != identity or state["epoch"] != job["epoch"]):
        raise ValueError("the paired-role weights differ from the signed source fit")
    old = full_reader.contract("constrained" if job["grid"] == "constrained" else "joint")[4]
    model = trainer.make_model(old, identity["design"], job["seed"]).to(device).eval()
    trainer.restore_weights(model, state)
    return model


def apply_head(logits, task, temperature, offset, ma_temperature=1.):
    if task != held.teacher.TASK:
        return logits / ma_temperature
    original = logits / temperature
    if offset is None:
        return original
    result = EEGMarginOffset.offset_heads(original, offset)
    torch.testing.assert_close(result[:, 1], original[:, 1], atol=0, rtol=0)
    return result


def public_frame(ledger, task, points, intact, replayed, temperature, offset, ma_temperature):
    rows = points.index.to_numpy()
    donor, eligible = donor_indices(ledger, rows)
    eligible = eligible.astype(bool)
    labels = trainer.ordered.TASKS[task]
    target = torch.as_tensor(pd.Categorical(points.condition, categories=labels).codes.astype(np.int64))
    metadata = points[EFFECTS.METADATA].assign(
        donor_id=[ledger.id.iloc[ix] if ix >= 0 else "" for ix in donor], donor_supported=eligible
    )
    normal = apply_head(intact, task, temperature, offset, ma_temperature)
    frames = [EFFECTS.event_records(metadata, labels, "intact", "both", normal, target)]
    use = offset[eligible] if offset is not None else None
    for name, target_head in zip(REPLAY.DONORS, (*EFFECTS.MODALITIES, "both"), strict=True):
        changed = apply_head(replayed[name], task, temperature, use, ma_temperature)
        frames.append(EFFECTS.event_records(metadata.iloc[eligible], labels, "donor_source_path",
                                            target_head, changed, target[eligible]))
    return pd.concat(frames, ignore_index=True)


def task_captures(runtime, model, ledger, task, points):
    indices = points.index.to_numpy()
    intact = trainer.decision.predict(model, runtime, task, indices, 32)
    donor, alternatives = REPLAY.replay_donors(runtime, model, ledger, ledger, task, indices, 32)
    torch.testing.assert_close(alternatives["theta"], intact[donor], atol=2e-6, rtol=2e-5)
    if not torch.equal(alternatives["theta"].mean(1).argmax(1), intact[donor].mean(1).argmax(1)):
        raise ValueError("common donor support changed an intact public decision")
    return intact, alternatives


def evidence(frames):
    comparisons = {"learned_theta": ("paired_theta", "wrong_theta"),
                   "nominal_only": ("paired_nominal", "wrong_nominal"),
                   "retained_theta_vs_historical8": ("retained_theta", "historical_nominal8"),
                   "retained_theta_vs_ordinary_e8": ("retained_theta", "retained_nominal"),
                   "ordinary_e8_vs_historical8": ("retained_nominal", "historical_nominal8")}
    people = []
    for method, names in comparisons.items():
        table = EFFECTS.compare_pairing_events(*(frames[name] for name in names), trainer.ordered.TASKS)
        people.append(table.assign(comparison=method))
    individuals = pd.concat(people, ignore_index=True)
    summary = pd.concat([EFFECTS.summarize_pairing(rows).assign(comparison=method)
                         for method, rows in individuals.groupby("comparison")], ignore_index=True)
    return individuals, summary


@torch.inference_mode()
def score(name, device):
    start = time.monotonic()
    job, main_job, plan, digest = frozen_pairing(name)
    from score_four_stream_theta_assignment_public import load_validation_panel

    seed, grid, parent = job["seed"], job["grid"], job["parent"]
    cfg = full.contract(grid)
    output = public_folder(grid) / name
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("the frozen public source replay is retained")
        historical, panel, proof, _ = load_validation_panel(main_job, plan, digest, device)
        module, runtime, technology = release.open_model(main_job, panel, device)
        old = trainer.DevicePanel(historical, device)
        ledger = panel[0]
        pd.testing.assert_frame_equal(ledger, historical[0])
        review = ledger.loc[ledger.split.eq("validation") & ledger.task.isin(trainer.TASKS)]
        nominal_job = release.public_binding(parent, seed, "historical", "learned")
        if hash_mapping(nominal_job) != job["original_nominal_8_binding_sha256"]:
            raise ValueError("historical calibration differs from the frozen original nominal path")
        nominal_state = release.bundle_folder(parent, seed, "historical") / "theta_head.pt"
        reference = torch.load(nominal_state, weights_only=True, map_location="cpu")["scoring"][seed]["historical"]
        nominal = release.ordinary_model(parent, seed, "historical", device)
        current = technology["scoring"][seed][grid]
        body = {role: restore_role(role, job, device) for role in held.ROLES}
        models = {"historical": (old, nominal), "retained": (runtime, module.ordinary),
                  "paired": (runtime, body["paired_only"]), "wrong": (runtime, body["mismatched"])}
        frames = {}
        for task in trainer.TASKS:
            events = review.loc[review.task.eq(task)]
            offsets = module.offset.margin(runtime.ids[events.index.to_numpy()]).cpu() if task == held.teacher.TASK else None
            for source, (data, model) in models.items():
                intact, replayed = task_captures(data, model, ledger, task, events)
                selected, signed = (reference, nominal_job) if source == "historical" else (current, main_job)
                t, ma_t = selected["temperature"], signed["ma_calibration"]["temperature"]
                cases = {source + "_nominal": None}
                if source == "historical":
                    cases = {"historical_nominal8": None}
                else:
                    cases[source + "_theta"] = offsets
                if source == "retained":
                    direct = module(task, runtime.ids[events.index.to_numpy()], runtime.xy[events.index.to_numpy()])
                    torch.testing.assert_close(apply_head(intact, task, t, offsets, ma_t), direct.cpu(), atol=2e-6, rtol=2e-5)
                for variation, offset in cases.items():
                    frame = public_frame(ledger, task, events, intact, replayed, t, offset, ma_t)
                    frames.setdefault(variation, []).append(frame)
        records = {name: pd.concat(data, ignore_index=True) for name, data in frames.items()}
        people, scores = evidence(records)
        outputs = {"people.csv": people, "by_task.csv": scores,
                   "events.csv.gz": pd.concat([events.assign(model=name) for name, events in records.items()],
                                              ignore_index=True)}
        for name, data in outputs.items():
            trainer.full.csv_atomic(data, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", final_freeze_sha256=digest, binding=job, provider=proof,
            scope=cfg["scope"], recipient_theta_fixed_under_source_replay=True,
            minutes=(time.monotonic()-start)/60,
            files={name: file_sha256(output / name) for name in outputs},
        ))


def assess(grid="theta"):
    cfg = full.contract(grid)
    plan = trainer.decision.a5.read(FREEZE)
    root_digest = file_sha256(FREEZE)
    jobs = sorted((job for job in plan.get(cfg["freeze_jobs"], ()) if job["grid"] == grid), key=lambda item: item["seed"])
    if [job["seed"] for job in jobs] != cfg["reader_seeds"]:
        raise ValueError("the original two matching reader initializations must be in the existing freeze")
    parent = public_folder(grid)
    target = parent / "evidence"
    with owner_lock(target):
        if (target / "summary.json").exists():
            raise FileExistsError("the public paired-source summary is retained")
        sources, parts = {}, []
        for job in jobs:
            signed, _, _, digest = frozen_pairing(job["name"])
            path = parent / job["name"] / "summary.json"
            receipt = trainer.decision.a5.read(path)
            if (root_digest != digest or receipt["status"] != "completed" or receipt["binding"] != signed
                    or receipt["final_freeze_sha256"] != digest
                    or any(file_sha256(path.parent / file) != expected for file, expected in receipt["files"].items())):
                raise ValueError("one original public source replay differs from the root freeze")
            sources[job["name"]] = file_sha256(path)
            parts.append(pd.read_csv(path.with_name("people.csv"), dtype={"subject": str}).assign(seed=job["seed"], fold=-1))
        by_seed = pd.concat(parts, ignore_index=True)
        pooled = pd.concat([EFFECTS.pool_pairing_seeds(data, cfg["reader_seeds"]).assign(comparison=name)
                            for name, data in by_seed.groupby("comparison")], ignore_index=True)
        results = pd.concat([EFFECTS.summarize_pairing(data).assign(comparison=name)
                             for name, data in pooled.groupby("comparison")], ignore_index=True)
        outputs = {"by_task.csv": results, "people.csv": pooled, "people_by_seed.csv": by_seed}
        for file, data in outputs.items():
            trainer.full.csv_atomic(data, target / file)
        trainer.full.json_atomic(target / "summary.json", dict(
            status="completed", final_freeze_sha256=root_digest, scope=cfg["scope"],
            input_receipts=sources, methodology="Average the paired seed effects within each participant before mean and interval.",
            files={file: file_sha256(target / file) for file in outputs},
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("binding", "score", "assess"))
    parser.add_argument("--name")
    parser.add_argument("--theta-job")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--grid", choices=("theta", "constrained"), default="theta")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "assess":
        assess(args.grid)
    elif args.name is None:
        parser.error("the named frozen source-control job is required")
    elif args.stage == "binding":
        if args.theta_job is None or args.seed is None:
            parser.error("the referenced candidate name and reader seed are required")
        print(json.dumps(public_binding(args.name, args.theta_job, args.seed, args.grid), indent=2))
    else:
        score(args.name, args.device)
