"""Prepare matched full-train bodies for the frozen R11 source comparison."""

import argparse
import os
from pathlib import Path
import time

import torch
import yaml

import fit_four_stream_assignment_full_reader as full_reader
import fit_four_stream_shared_theta_deployment as deployment
import fit_four_stream_constrained_theta_deployment as secondary
import score_four_stream_theta_assignment as assignment
import score_four_stream_theta_assignment_full as full_grid
import score_four_stream_theta_constrained_train as constrained_grid
import score_four_stream_theta_shared_teacher_pairing as held
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


ROOT, OUT, trainer = held.ROOT, held.OUT, held.trainer
CONFIG = held.CONFIG.with_name("four_stream_theta_shared_teacher_pairing_full_v1.yaml")


def config_path(grid):
    if grid == "theta":
        return CONFIG
    if grid == "constrained":
        return CONFIG.with_name("four_stream_theta_constrained_shared_teacher_pairing_full_v1.yaml")
    raise ValueError("unregistered full-train source grid")


def contract(grid="theta"):
    cfg = yaml.safe_load(config_path(grid).read_text())
    prior = held.contract()[0]
    if grid == "constrained":
        import score_four_stream_theta_constrained_shared_teacher_pairing as r12

        grid_scope, _, _, _, nominal, _, _, _ = r12.contract()
        output, paired, teacher = r12.OUT, r12.CONFIG, secondary.CONFIG
        deployed = secondary.contract()
        seeds, epochs = grid_scope["seeds"], grid_scope["epochs"]
    else:
        output, paired, teacher = OUT, held.CONFIG, deployment.CONFIG
        deployed = deployment.contract()[0]
        seeds, epochs, nominal = prior["reader_seeds"], prior["reader_epochs"], prior["reader_arm"]
    if (ROOT / cfg["output"] != output or cfg["parent"] != prior["parent"] or cfg["scope"] != deployed["scope"]
            or cfg["reader_seeds"] != seeds or cfg["reader_epochs"] != epochs
            or cfg["assignment"] != grid or cfg["reader_arm"] != nominal
            or cfg["train_comparison"] != paired.name or cfg["teacher_deployment"] != teacher.name
            or cfg["freeze_jobs"] != "theta_source_pairing_jobs"):
        raise ValueError("full-train source controls must use the exact signed R11 deployment")
    return cfg


def folder(seed, pilot=False, grid="theta"):
    root = ROOT / contract(grid)["output"] / "full_train"
    if pilot:
        root = root / "pilot"
    return root / f"seed_{seed}"


def training_binding(seed, grid="theta"):
    cfg = contract(grid)
    if seed not in cfg["reader_seeds"]:
        raise ValueError("unregistered full reader initialization")
    root = secondary.folder(cfg["parent"], seed) if grid == "constrained" else deployment.OUT / cfg["parent"]
    meta, weights = root / "summary.json", root / "theta_head.pt"
    candidate = trainer.decision.a5.read(meta)
    if (candidate["status"] != "prepared_train_only" or candidate["scope"] != cfg["scope"]
            or candidate["epoch"] != cfg["reader_epochs"] or candidate["parent"] != cfg["parent"]
            or candidate["theta_head_sha256"] != file_sha256(weights)):
        raise ValueError("the full-train R11 package changed")
    family = "constrained" if grid == "constrained" else "joint"
    reader = full_reader.complete_fit_proof(cfg["parent"], cfg["reader_arm"], seed, grid, grid_family=family)
    identity = candidate["exact_training_input"][cfg["assignment"]]
    if reader["training_tokenizer_sha256"] != identity["tokenizer_sha256"]:
        raise ValueError("ordinary e8 and learned theta were not fit on the same full words")
    return dict(teacher_receipt_sha256=file_sha256(meta), teacher_sha256=file_sha256(weights),
                ordinary_assignment_training_fit=reader, theta_grid=identity)


def fit(seed, device, pilot, grid="theta"):
    cfg = contract(grid)
    if torch.device(device).type != "cuda":
        raise ValueError("fitted full-train source bodies require CUDA")
    start = time.monotonic()
    target = folder(seed, pilot, grid)
    with owner_lock(target):
        if (target / "summary.json").exists():
            raise FileExistsError("the completed full-train source fit is retained")
        binding = training_binding(seed, grid)
        family = "constrained" if grid == "constrained" else "joint"
        _, _, _, optimization, old = full_reader.contract(family)
        base = assignment.training_panel(cfg["parent"])
        points = full_reader.training_support(base)
        loader = constrained_grid.load_full_constrained_panel if grid == "constrained" else full_grid.load_full_assignment_panel
        panel = loader(base, cfg["parent"], grid)
        if panel[-1] != binding["theta_grid"]:
            raise ValueError("the loaded all-train words differ from the frozen teacher")
        held.replay.validate_dictionaries(panel)
        ledger = panel[0]
        support, source = held.paired_support(
            ledger, held.rank.FIXED.ledger(), {task: (rows, rows.iloc[:0]) for task, rows in points.items()}
        )
        runtime = trainer.DevicePanel(panel, device)
        epochs = 1 if pilot else cfg["reader_epochs"]
        scopes = {task: dict(planned=len(points[task]), donor_eligible=len(rows)) for task, rows in support.items()}
        codes = (config_path(grid), __file__, held.__file__, full_reader.__file__, trainer.__file__,
                 loader.__code__.co_filename, held.effects.__file__, trainer.decision.__file__)
        context = dict(experiment_id=cfg["experiment_id"], config_sha256=file_sha256(config_path(grid)),
                       scope=cfg["scope"]["fit_splits"], seed=seed, epochs=epochs, pilot=pilot,
                       donor_support=scopes, training_binding=binding, panel=panel[-1],
                       sources={str(Path(path).relative_to(ROOT)): file_sha256(path) for path in codes})
        receipt, draws, proof = {}, {}, {}
        torch.cuda.reset_peak_memory_stats(device)
        for role in held.ROLES:
            sub = target / role
            _, receipt[role], draws[role] = held.role_fit(
                sub, runtime, old, optimization, ledger, support, source, seed, epochs, role, context
            )
            proof[role] = file_sha256(sub / "fit.json")
            print(f"{role}, full original training seed {seed}: {epochs} epochs", flush=True)
        a, b = held.ROLES
        held.effects.verify_paired_exposure(receipt[a], receipt[b], draws[a], draws[b])
        trainer.full.json_atomic(target / "summary.json", dict(
            status="prepared_train_only", identity=context, fit_receipts=proof,
            elapsed_seconds=time.monotonic()-start, invocation=os.environ.get("INVOCATION_ID"),
            peak_cuda_mib=torch.cuda.max_memory_reserved(device) / 2**20,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--grid", choices=("theta", "constrained"), default="theta")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.seed, args.device, args.pilot, args.grid)
