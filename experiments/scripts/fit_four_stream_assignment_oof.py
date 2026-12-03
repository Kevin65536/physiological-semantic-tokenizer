"""Fit strict nested nominal readers on R10's exact inner-fitted hard grids."""

import argparse
from functools import partial
import inspect
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import yaml

from run_dual_component_tokenizer import owner_lock
import fit_four_stream_historical_nominal_oof as nominal
import score_four_stream_rank_skip as rank
import train_four_stream_dynamics as trainer
from train_four_stream_local_dynamics import assignment_loader
from src.utils.io import file_sha256


ROOT, RUN = trainer.ROOT, trainer.RUN
CONFIG = trainer.CONFIG.with_name("four_stream_theta_assignment_nested_oof_v1.yaml")
INDEPENDENT_CONFIG = CONFIG.with_name("four_stream_theta_assignment_nested_oof_independent_v1.yaml")
INDEPENDENT_REPEAT = CONFIG.with_name("four_stream_theta_assignment_nested_oof_independent_repeat_v1.yaml")
BRANCH_CONFIG = CONFIG.with_name("four_stream_theta_branch_assignment_nested_oof_v1.yaml")
CONSTRAINED_CONFIG = CONFIG.with_name("four_stream_theta_constrained_assignment_nested_oof_v1.yaml")
CONSTRAINED_INDEPENDENT = CONFIG.with_name("four_stream_theta_constrained_assignment_nested_oof_independent_v1.yaml")
CONSTRAINED_REPEAT = CONFIG.with_name("four_stream_theta_constrained_assignment_nested_oof_independent_repeat_v1.yaml")
OUT = RUN / "theta_assignment_nested_oof"


def contract(parent="original", grid_family="joint", *, repeat=False):
    spec = yaml.safe_load(CONFIG.read_text())
    historical, training = nominal.contract()
    if repeat and (parent != "independent" or grid_family not in {"joint", "constrained"}):
        raise ValueError("only the corrected independent joint and constrained grids have repeat profiles")
    if grid_family == "constrained" and parent == "original":
        config_path, grid = CONSTRAINED_CONFIG, RUN / "theta_constrained_assignment"
        out, prior, asset_loader = grid / "nested_oof", nominal.OUT, rank.strong.d1_assets
    elif grid_family == "constrained" and parent == "independent":
        config_path = CONSTRAINED_REPEAT if repeat else CONSTRAINED_INDEPENDENT
        grid = RUN / "theta_constrained_assignment_independent"
        historical, training, prior, _, asset_loader = nominal.independent_scope(historical, training, repeat=repeat)
        out = grid / "nested_oof"
    elif grid_family == "branch" and parent == "original":
        config_path, grid = BRANCH_CONFIG, RUN / "theta_branch_assignment"
        out, prior, asset_loader = grid / "nested_oof", nominal.OUT, rank.strong.d1_assets
    elif grid_family == "joint" and parent == "independent":
        config_path = INDEPENDENT_REPEAT if repeat else INDEPENDENT_CONFIG
        out, grid = OUT / "independent", RUN / "theta_assignment_independent"
        historical, training, prior, _, asset_loader = nominal.independent_scope(historical, training, repeat=repeat)
    elif grid_family == "joint" and parent == "original":
        config_path, out, grid = CONFIG, OUT, RUN / "theta_assignment"
        prior, asset_loader = nominal.OUT, rank.strong.d1_assets
    else:
        raise ValueError("unregistered assignment parent or grid family")
    if config_path != CONFIG:
        profile = yaml.safe_load(config_path.read_text())
        if profile["extends"] != str(CONFIG.relative_to(ROOT)) or profile["scope"] != spec["scope"]:
            raise ValueError("assignment calibration cannot change training scope")
        spec = {**spec, **profile}
    phase = ROOT / spec["reader_phase"]
    cfg, optimizer, model = trainer.contract(phase)
    fit = cfg["phase_training"]
    if (ROOT / spec["output"] != out or spec["scope"] != historical["scope"]
            or spec["parent"] != parent or spec["parent"] != historical["parent"] or spec["epochs"] != historical["epochs"]
            or spec["reader_seeds"] != historical["reader_seeds"]
            or spec["outer_folds"] != historical["outer_folds"] or spec["inner_folds"] != historical["inner_folds"]
            or fit["fit_arms"] != [spec["reader_arm"]] or fit["epochs"] != spec["epochs"]
            or fit["folds"] != spec["outer_folds"] or list(fit["assignment_tags"]) != spec["assignment_arms"]
            or fit["reader_seeds_by_parent"].get(parent) != spec["reader_seeds"]):
        raise ValueError("assignment calibration differs from the registered exposure or held scope")
    design = trainer.resolve_design(cfg["arms"][spec["reader_arm"]])
    if design != trainer.resolve_design(dict(width=8)):
        raise ValueError("each assignment grid requires the unchanged nominal 8D task graph")
    return (spec, training, phase, fit["assignment_tags"], (design, model, optimizer),
            config_path, out, grid, prior, asset_loader)


def inner_source(load_grid, panel, outer_fold, inner_fold, arm, fit, held, grid):
    path = grid / "inner" / f"fold_{outer_fold}" / f"inner_{inner_fold}"
    actual = load_grid(panel, outer_fold, inner_fold, arm, path, fit, held)
    identity = actual[-1]
    return actual, dict(
        folder=str(path.relative_to(ROOT)), receipt_sha256=file_sha256(path / "summary.json"),
        assignment_arm=arm, tokenizer_sha256=identity["tokenizer_sha256"],
        exact_assignment_grid=identity["exact_assignment_grid"], task_hard_ids=identity["task_hard_ids"],
    )


def reused_theta(panel, outer, spec, parent, seed, fold, grid, load_outer, load_inner):
    """Reuse a joint reader only when the actual four-stream grids agree in both tasks."""
    from score_four_stream_theta_assignment_inner import load_inner_assignment_panel

    joint, _, _, tags, _, _, archive, joint_grid, _, _ = contract(
        parent, repeat=parent == "independent" and seed == 1217,
    )
    load_joint, _ = assignment_loader(parent, joint_grid)
    values = load_joint(panel, fold, "theta", joint_grid / f"fold_{fold}")
    constrained = load_outer(panel, fold, "theta", grid / f"fold_{fold}")
    np.testing.assert_array_equal(constrained[1], values[1])
    fit = nominal.outer_checkpoint(joint, values, outer, seed, fold, joint["reader_arm"], tags["theta"])
    receipt = archive / f"seed_{seed}" / f"fold_{fold}" / "summary.json"
    previous = trainer.decision.a5.read(receipt)
    if previous["outer_readers"]["theta"] != fit:
        raise ValueError("the reused theta calibration is bound to a different outer reader")
    nested = {task: trainer.full.person_folds(points, spec["inner_folds"])
              for task, (points, _) in outer.items()}
    proofs = []
    for index in range(spec["inner_folds"]):
        fit_by_task = {task: cells[index][0] for task, cells in nested.items()}
        held_by_task = {task: cells[index][1] for task, cells in nested.items()}
        args = panel, fold, index, "theta", fit_by_task, held_by_task
        before, proof = inner_source(partial(load_inner_assignment_panel, parent=parent), *args, joint_grid)
        after, stamp = inner_source(load_inner, *args, grid)
        np.testing.assert_array_equal(before[1], after[1])
        if previous["calibration_readers"]["theta"][index]["inner_input"] != proof:
            raise ValueError("the reused theta reader used a different inner integer release")
        proofs.append(dict(reused=proof, current=stamp))
    return dict(outer_reader=fit, prior_sha256=file_sha256(receipt), identical_inner_grids=proofs)


def fit(seed, fold, device, parent="original", grid_family="joint"):
    started = time.monotonic()
    cfg, schedule, phase, tags, model_config, config_path, out, grid, prior_dir, asset_loader = contract(
        parent, grid_family, repeat=parent == "independent" and seed == 1217,
    )
    if seed not in cfg["reader_seeds"] or fold not in cfg["outer_folds"]:
        raise ValueError("seed or fold differs from the registered assignment scope")
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("nested nominal fitting requires CUDA")
    if grid_family == "constrained":
        from score_four_stream_theta_constrained_assignment_inner import load_inner_constrained_panel

        load_inner_assignment_panel = load_inner_constrained_panel
        load_inner = partial(load_inner_assignment_panel, parent=parent)
    elif grid_family == "branch":
        from score_four_stream_theta_branch_assignment_inner import load_inner_assignment_panel

        load_inner = load_inner_assignment_panel
    else:
        from score_four_stream_theta_assignment_inner import load_inner_assignment_panel

        load_inner = partial(load_inner_assignment_panel, parent=parent)
    load_outer, grid_sources = assignment_loader(parent, grid)

    folder = out / f"seed_{seed}" / f"fold_{fold}"
    with owner_lock(folder):
        if (folder / "summary.json").exists():
            raise FileExistsError("completed assignment calibration evidence is retained")
        panel, lineage = rank.load_training_panel(asset_loader)
        groups = rank.each_fold(panel[0], len(cfg["outer_folds"]))
        outer = {task: folds[fold] for task, folds in groups.items()}
        prior = prior_dir / f"seed_{seed}" / f"fold_{fold}" / "summary.json"
        previous = trainer.decision.a5.read(prior)
        if (previous["status"] != "completed" or previous["scope"] != cfg["scope"] or previous["epoch"] != cfg["epochs"]
                or previous["panel"] != lineage or previous["tokenizer"] != panel[-1]
                or previous["seed"] != seed or previous["fold"] != fold or previous["parent"] != parent):
            raise ValueError("assignment calibration needs the exact historical inner comparison")
        grid_path = grid / f"fold_{fold}"
        actual_outer, actual_inner, all_temperatures, frames = {}, {}, {}, []
        reuse = (reused_theta(panel, outer, cfg, parent, seed, fold, grid, load_outer, load_inner)
                 if grid_family == "constrained" else None)
        for arm in cfg["assignment_arms"]:
            assigned = load_outer(panel, fold, arm, grid_path)
            actual_outer[arm] = nominal.outer_checkpoint(
                cfg, assigned, outer, seed, fold, cfg["reader_arm"], tags[arm],
            )

        torch.cuda.reset_peak_memory_stats(device)
        runtime = trainer.DevicePanel(panel, device)
        for arm in cfg["assignment_arms"]:
            # Construct and validate the genuine inner-fit grid before each reader is fitted.
            def source(index, fit_people, held_people):
                return inner_source(load_inner, panel, fold, index, arm, fit_people, held_people, grid)

            temperatures, oof, proof = rank.nested_reader_temperature(
                panel, runtime, outer, schedule, "baseline", 8, seed,
                configured_reader=(arm, *model_config), inner_panel=source,
            )
            nominal.verify_prefix(proof, previous["calibration_readers"]["baseline"], cfg["epochs"], cfg["epochs"])
            if not all(item["inner_input"]["assignment_arm"] == arm for item in proof):
                raise ValueError("nested reader training changed its registered assignment input")
            all_temperatures[arm], actual_inner[arm] = temperatures, proof
            frames.append(oof)
            print(f"{grid_family} {arm} seed={seed} outer={fold} inner_fits={len(proof)}", flush=True)
        archive = folder / "calibration_oof.csv.gz"
        trainer.full.csv_atomic(pd.concat(frames, ignore_index=True), archive)
        sources = (__file__, rank.__file__, nominal.__file__, trainer.__file__, inspect.getsourcefile(assignment_loader),
                   inspect.getsourcefile(load_inner_assignment_panel), *grid_sources)
        trainer.full.json_atomic(folder / "summary.json", dict(
            status="completed", experiment_id=cfg["experiment_id"], seed=seed, fold=fold, epoch=cfg["epochs"],
            scope=cfg["scope"], parent=cfg["parent"], panel=lineage, tokenizer=panel[-1],
            config_sha256=file_sha256(config_path), base_config_sha256=file_sha256(CONFIG),
            reader_phase_sha256=file_sha256(phase),
            assignment_arms=cfg["assignment_arms"], outer_readers=actual_outer, calibration_readers=actual_inner,
            reused_theta=reuse,
            temperatures=all_temperatures, paired_nominal_receipt_sha256=file_sha256(prior),
            files={archive.name: file_sha256(archive)}, elapsed_seconds=time.monotonic() - started,
            source_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            source_hashes={str(Path(path).relative_to(ROOT)): file_sha256(path) for path in sources},
            invocation=os.environ.get("INVOCATION_ID"), gpu=torch.cuda.get_device_name(device),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
        ))


def score(parent="original", grid_family="joint", *, repeat=False):
    spec, _, _, tags, _, config, out, _, prior, _ = contract(parent, grid_family, repeat=repeat)
    historical, _ = nominal.contract()
    _, _, controls = nominal.reader_cells(historical, False)
    cases = [(prior, key, arm, tag) for key, _, arm, tag, _ in controls]
    cases.extend((out, arm, spec["reader_arm"], tags[arm]) for arm in spec["assignment_arms"])
    if grid_family in {"branch", "constrained"}:
        joint, _, _, joint_tags, _, _, joint_out, _, _, _ = contract(parent, repeat=repeat)
        cases.extend((joint_out, arm, joint["reader_arm"], joint_tags[arm]) for arm in ("nearest", "theta"))
    evidence = out / ("evidence_1217" if repeat else "evidence")
    candidate = "constrained" if grid_family == "constrained" else "theta"
    return nominal.score_nested_temperatures(spec, cases, f'{spec["reader_arm"]}-{tags[candidate]}',
                                             evidence, config, __file__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fold", type=int, action="append")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parent", choices=("original", "independent"), default="original")
    parser.add_argument("--grid-family", choices=("joint", "branch", "constrained"), default="joint")
    parser.add_argument("--score", action="store_true", help="score existing signed outer/inner held evidence")
    parser.add_argument("--repeat", action="store_true", help="score the independent seed-1217 profile")
    args = parser.parse_args()
    if args.score:
        return score(args.parent, args.grid_family, repeat=args.repeat)
    if args.seed is None or not args.fold:
        parser.error("a measured fit requires the seed and at least one registered fold")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for fold in args.fold:
        fit(args.seed, fold, args.device, args.parent, args.grid_family)


if __name__ == "__main__":
    main()
