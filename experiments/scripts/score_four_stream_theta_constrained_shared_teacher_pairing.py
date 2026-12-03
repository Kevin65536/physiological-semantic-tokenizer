"""Fit and replay matched sources on the exact R12 held constrained-theta nominee."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import score_four_stream_theta_constrained_shared_teacher as r12
import score_four_stream_theta_shared_teacher_pairing as prior
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


ROOT, trainer, rank, effects = prior.ROOT, prior.trainer, prior.rank, prior.effects
CONFIG = r12.CONFIG.with_name("four_stream_theta_constrained_shared_teacher_pairing_v1.yaml")
OUT = r12.OUT / "pairing"
MODES = ("learned_theta", "nominal_only")


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    source, nominal, tags, _, grid_root, loader, _ = r12.contract()
    prior_plan = prior.contract()[0]
    phase = ROOT / nominal["reader_phase"]
    body, training, old = trainer.contract(phase)
    if (ROOT / cfg["output"] != OUT or cfg["scope"] != source["scope"] or cfg["parent"] != "original"
            or cfg["grid"] != "constrained" or cfg["folds"] != source["outer_folds"] or cfg["seeds"] != source["seeds"]
            or cfg["teacher"] != r12.CONFIG.name or cfg["pairing_engine"] != prior.CONFIG.name
            or cfg["epochs"] != nominal["epochs"] or cfg["epochs"] != prior_plan["reader_epochs"]
            or trainer.resolve_design(body["arms"][nominal["reader_arm"]]) != trainer.resolve_design(dict(width=8))):
        raise ValueError("R12 pairing requires the exact constrained fit, ordinary body and donor engine")
    return cfg, phase, training, old, nominal["reader_arm"], tags, grid_root, loader


def nominee(runtime, panel, outer, lineage, phase, arm, tag, grid_root, cfg, seed, fold):
    folder = r12.OUT / "fit" / f"fold_{fold}"
    path = folder / "summary.json"
    record = trainer.decision.a5.read(path)
    details = record["scores"][str(seed)]["grids"][cfg["grid"]]
    expected = details["ordinary"]
    predictions = folder / "predictions.csv.gz"
    encoder_path = grid_root / f"fold_{fold}" / "encoder.pt"
    old = prior.teacher.OUT / cfg["parent"] / "fit" / f"fold_{fold}"
    prior_teacher = trainer.decision.a5.read(old / "summary.json")
    state_path = old / "shared_teacher.pt"
    if (record["status"] != "completed" or record["scope"] != cfg["scope"] or record["parent"] != cfg["parent"]
            or record["fold"] != fold or record["panel"] != lineage or record["config_sha256"] != file_sha256(r12.CONFIG)
            or record["files"][predictions.name] != file_sha256(predictions)
            or record["r12_encoder_sha256"] != file_sha256(encoder_path)
            or record["r10_teacher_sha256"] != file_sha256(old / "summary.json")
            or prior_teacher["files"][state_path.name] != file_sha256(state_path)):
        raise ValueError("R12 constrained map and readout do not bind to the frozen fit")
    archived, _, signed_e8 = prior.replay.archived(
        arm, seed, fold, tag, cfg["epochs"], phase, panel[-1], cfg["grid"]
    )
    if (signed_e8["receipt_sha256"] != expected["fit_sha256"]
            or signed_e8["checkpoint_sha256"] != expected["checkpoint_sha256"]):
        raise ValueError("R12 scalar was fit with another actual held reader")
    encoder = torch.load(encoder_path, weights_only=True, map_location=runtime.device)
    teacher = torch.load(state_path, weights_only=True, map_location=runtime.device)
    if not torch.equal(encoder["slope"], teacher["slope"]):
        raise ValueError("R12 and archived standalone θ use a different physical map")
    temperature, gamma = float(details["temperature"]["temperature"]), float(details["gamma"]["true"])
    if not np.isfinite([temperature, gamma]).all() or temperature <= 0 or gamma < 0:
        raise ValueError("the signed nominee's scalar or temperature is invalid")
    _, held = outer[r12.TASK]
    q = r12.coordinates(runtime, held, encoder, teacher)["true"].cpu()
    before = prior.replay.archive_heads(archived, held, r12.TASK)
    actual = prior.adjusted_heads(before, r12.TASK, q, temperature, gamma).mean(1)
    scored = pd.read_csv(predictions, dtype={"id": str})
    reference = scored.loc[scored.task.eq(r12.TASK) & scored.seed.eq(seed)
                           & scored.method.eq("constrained_learned")]
    np.testing.assert_array_equal(held.id, reference.id)
    np.testing.assert_allclose(actual.numpy(), reference[["logit_0", "logit_1"]].to_numpy(), atol=6e-6, rtol=4e-5)
    np.testing.assert_array_equal(reference.prediction, np.asarray(trainer.ordered.TASKS[r12.TASK])[
        actual.argmax(1).numpy()
    ])
    return q, temperature, gamma, dict(
        verified_existing_nominee=True, existing_e8=signed_e8, r12_fit_receipt_sha256=file_sha256(path),
        r12_encoder_sha256=file_sha256(encoder_path), teacher_sha256=file_sha256(state_path),
        temperature=temperature, gamma=gamma, recipient_q_sha256=prior.DIGEST(q.numpy()),
    )


def cell(seed, fold, device, pilot):
    started = time.monotonic()
    cfg, phase, training, old, arm, tags, grid_root, loader = contract()
    if seed not in cfg["seeds"] or fold not in cfg["folds"] or torch.device(device).type != "cuda":
        raise ValueError("R12 pairing is registered on original two-seed held fits and CUDA")
    root = OUT / "pilot" if pilot else OUT
    path = root / f"seed_{seed}" / f"fold_{fold}"
    with owner_lock(path):
        if (path / "summary.json").exists():
            raise FileExistsError("retain the existing R12 paired fit")
        initial, lineage = rank.load_training_panel(loader)
        panel = r12.constraint.load_constrained_panel(initial, fold, cfg["grid"], grid_root / f"fold_{fold}")
        prior.replay.validate_dictionaries(panel)
        runtime = trainer.DevicePanel(panel, device)
        ledger = panel[0]
        outer = {task: groups[fold] for task, groups in rank.each_fold(ledger, len(cfg["folds"])).items()}
        index = rank.FIXED.ledger()
        support, donors = prior.paired_support(ledger, index, outer)
        q, t, gamma, signer = nominee(runtime, panel, outer, lineage, phase, arm, tags[cfg["grid"]],
                                      grid_root, cfg, seed, fold)
        epoch = 1 if pilot else cfg["epochs"]
        source = (CONFIG, __file__, prior.__file__, trainer.__file__, r12.__file__, r12.constraint.__file__,
                  prior.effects.__file__, rank.__file__, prior.replay.__file__)
        context = dict(experiment_id=cfg["experiment_id"], scope=cfg["scope"], seed=seed, fold=fold,
                       epochs=epoch, nominal=signer, panel=panel[-1],
                       sources={str(Path(path).relative_to(ROOT)): file_sha256(path) for path in source})
        truth = trainer.ordered.TASKS
        fit_receipts, draws, reports = {}, {}, {}
        torch.cuda.reset_peak_memory_stats(device)
        for role in prior.ROLES:
            target = path / role
            model, fit_receipts[role], draws[role] = prior.role_fit(
                target, runtime, old, training, ledger, support, donors, seed, epoch, role, context,
            )
            reports[role] = {}
            for mode, gain in zip(MODES, (gamma, 0.), strict=True):
                rows = [prior.output_records(
                    runtime, model, ledger, index, task, held, t, gain, q if task == r12.TASK else torch.zeros(len(held)),
                    training["batch"],
                ) for task, (_, held) in outer.items()]
                reports[role][mode] = pd.concat(rows, ignore_index=True)
                trainer.full.csv_atomic(reports[role][mode], target / f"{mode}_events.csv.gz")
            print(f"{role}, seed {seed}, fold {fold}: {epoch} epochs, exact calibrated and nominal replays", flush=True)
        a, b = prior.ROLES
        effects.verify_paired_exposure(fit_receipts[a], fit_receipts[b], draws[a], draws[b])
        people = pd.concat([
            effects.compare_pairing_events(reports[a][mode], reports[b][mode], truth).assign(mode=mode, seed=seed, fold=fold)
            for mode in MODES
        ], ignore_index=True)
        trainer.full.csv_atomic(people, path / "people.csv")
        files = ["people.csv", *(f"{role}/{mode}_events.csv.gz" for role in prior.ROLES for mode in MODES)]
        trainer.full.json_atomic(path / "summary.json", dict(
            status="completed", pilot=pilot, identity=context,
            fit_receipts={role: file_sha256(path / role / "fit.json") for role in prior.ROLES},
            elapsed_seconds=time.monotonic()-started, peak_cuda_mib=torch.cuda.max_memory_reserved(device)/2**20,
            invocation=os.environ.get("INVOCATION_ID"), files={name: file_sha256(path / name) for name in files},
        ))


def assess():
    cfg = contract()[0]
    target = OUT / "evidence"
    with owner_lock(target):
        if (target / "summary.json").exists():
            raise FileExistsError("retain the completed R12 pairing summary")
        cells, frames = {}, []
        for seed in cfg["seeds"]:
            for fold in cfg["folds"]:
                path = OUT / f"seed_{seed}" / f"fold_{fold}"
                record = trainer.decision.a5.read(path / "summary.json")
                identity = record["identity"]
                if (record["status"] != "completed" or record["pilot"] or identity["seed"] != seed
                        or identity["fold"] != fold or identity["epochs"] != cfg["epochs"]
                        or not identity["nominal"]["verified_existing_nominee"]
                        or file_sha256(path / "people.csv") != record["files"]["people.csv"]):
                    raise ValueError("the held R12 pairing roster is incomplete")
                frames.append(pd.read_csv(path / "people.csv", dtype={"subject": str}))
                cells[str(path.relative_to(OUT))] = file_sha256(path / "summary.json")
        both = pd.concat(frames, ignore_index=True)
        pooled = pd.concat([effects.pool_pairing_seeds(rows, cfg["seeds"]).assign(mode=mode)
                            for mode, rows in both.groupby("mode")], ignore_index=True)
        by_task = pd.concat([effects.summarize_pairing(rows).assign(mode=mode)
                             for mode, rows in pooled.groupby("mode")], ignore_index=True)
        outputs = {"people.csv": pooled, "by_task.csv": by_task, "people_by_seed.csv": both}
        for name, table in outputs.items():
            trainer.full.csv_atomic(table, target / name)
        trainer.full.json_atomic(target / "summary.json", dict(
            status="completed", scope=cfg["scope"], config_sha256=file_sha256(CONFIG), sources=cells,
            method="Reader seeds averaged within person before descriptive paired bootstrap intervals.",
            files={name: file_sha256(target / name) for name in outputs},
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "fit", "assess"))
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), action="append")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "assess":
        assess()
    elif args.fold:
        for fold in args.fold:
            cell(args.seed, fold, args.device, args.stage == "pilot")
    else:
        parser.error("provide one or more held folds")
