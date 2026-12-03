"""Fit nominal readers on the exact complete-training hard words, with no development access."""

import argparse
import os
from pathlib import Path
import subprocess
import time

import pandas as pd
import torch
import yaml

from run_dual_component_tokenizer import owner_lock
import score_four_stream_rank_skip as rank
import score_four_stream_theta_assignment as assignment
import score_four_stream_theta_assignment_full as full_grid
import train_four_stream_dynamics as trainer
from src.utils.io import file_sha256


ROOT, RUN = trainer.ROOT, trainer.RUN
CONFIG = trainer.CONFIG.with_name("four_stream_theta_assignment_full_reader_v1.yaml")
CONFIGS = {"joint": CONFIG, "constrained": CONFIG.with_name("four_stream_theta_constrained_full_reader_v1.yaml")}
CONSTRAINED_TAGS = {"constrained": "r12-constrained", "rotated_constrained": "r12-rotated"}
DRAW_COLUMNS = ("task", "epoch", "draws", "exact_draw_ids_sha256")


def contract(grid_family="joint"):
    spec = yaml.safe_load(CONFIGS[grid_family].read_text())
    phase = ROOT / spec["reader_phase"]
    config, training, old = trainer.contract(phase)
    constrained = grid_family == "constrained"
    if (spec["scope"] != rank.contract()["scope"] or spec["epochs"] != 8
            or spec["assignment_seeds"] != {"original": [1201, 1217], "independent": [1201, 1217]}
            or tuple(spec["assignment_arms"]) != (tuple(CONSTRAINED_TAGS) if constrained else assignment.ARMS)
            or spec["new_reference_seeds"] != ({} if constrained else {"independent": [1217]})
            or spec["new_reference_arms"] != ([] if constrained else ["historical_baseline8", "historical_baseline32"])):
        raise ValueError("invalid complete reader training scope or registered exposure")
    for width in (8, 32):
        arm = f"historical_baseline{width}"
        if trainer.resolve_design(config["arms"][arm]) != trainer.resolve_design(dict(width=width)):
            raise ValueError("complete training requires the unchanged historical task graph")
    return spec, phase, config, training, old


def assignment_tag(assignment_arm, grid_family):
    if assignment_arm is None:
        return ""
    return CONSTRAINED_TAGS[assignment_arm] if grid_family == "constrained" else f"r10-{assignment_arm}"


def fit_folder(parent, arm, seed, assignment_arm=None, *, grid_family="joint"):
    tag = assignment_tag(assignment_arm, grid_family)
    return trainer.fit_directory(parent, arm, seed, None, tag=tag).with_name("complete_train")


def complete_receipt(parent, arm, seed, assignment_arm=None, *, grid_family="joint"):
    folder = fit_folder(parent, arm, seed, assignment_arm, grid_family=grid_family)
    receipt = trainer.get_receipt(folder)
    identity = receipt["identity"]
    epoch = receipt["epochs"]
    expected = dict(parent=parent, arm=arm, seed=seed, assignment_arm=assignment_arm,
                    scope="complete_training_person", fold=None, terminal_epoch=epoch)
    if (any(identity[key] != value for key, value in expected.items()) or epoch != 8
            or identity.get("grid_family", "joint") != grid_family
            or receipt["checkpoint_epochs"] != [epoch]
            or set(receipt["files"]) != {f"model_epoch_{epoch}.pt", "curves.csv", "draws.csv"}):
        raise ValueError("expected the signed complete-training-only reader")
    return folder, receipt


def complete_fit_proof(parent, arm, seed, assignment_arm=None, *, grid_family="joint"):
    """Bind a prospective development job without reading development data or weights."""
    folder, receipt = complete_receipt(parent, arm, seed, assignment_arm, grid_family=grid_family)
    path = folder / "fit.json"
    return dict(training_fit=str(path.relative_to(ROOT)), training_fit_sha256=file_sha256(path),
                training_checkpoint_sha256=receipt["files"][f"model_epoch_{receipt['epochs']}.pt"],
                training_tokenizer_sha256=receipt["identity"]["panel"]["tokenizer_sha256"])


def load_fit(parent, arm, seed, assignment_arm=None, *, device="cpu", grid_family="joint"):
    """Return the verified ordinary reader trained exclusively on the complete train scope."""
    folder, receipt = complete_receipt(parent, arm, seed, assignment_arm, grid_family=grid_family)
    _, phase, config, _, old = contract(grid_family)
    identity = receipt["identity"]
    design = trainer.resolve_design(config["arms"][arm])
    if (identity["complete_training_config_sha256"] != file_sha256(CONFIGS[grid_family])
            or identity["phase_config_sha256"] != file_sha256(phase) or identity["design"] != design):
        raise ValueError("the fitted reader does not match its historical task graph and preparation design")
    checkpoint = trainer.full.load_local_fit(folder / f"model_epoch_{receipt['epochs']}.pt")
    if checkpoint["identity"] != identity or checkpoint["epoch"] != receipt["epochs"]:
        raise ValueError("the complete-training reader differs from the signed fit receipt")
    model = trainer.make_model(old, design, seed).to(device)
    trainer.restore_weights(model, checkpoint)
    return model.eval(), receipt


def training_support(panel):
    ledger = panel[0]
    if set(ledger.split) != {"train"} or set(ledger.task) != set(trainer.TASKS) or ledger.id.duplicated().any():
        raise ValueError("complete preparation accepts only unique admitted training events")
    support = {task: ledger.loc[ledger.task.eq(task)] for task in trainer.TASKS}
    for task, rows in support.items():
        if (set(rows.condition) != set(trainer.ordered.TASKS[task])
                or (rows.groupby(trainer.full.PERSON).condition.nunique() != 2).any()):
            raise ValueError(f"incomplete binary training support for {task}")
    return support


def verify_draws(panel, fit, seed, epoch, draws, parent):
    digest = trainer.decision.a5.digest
    actual = [row for rows in draws for row in rows]
    expected = [
        dict(task=task, epoch=current, draws=len(rows),
             exact_draw_ids_sha256=digest(panel[0].id.iloc[rows].to_numpy(dtype=str)))
        for current in range(1, epoch + 1)
        for task, rows in trainer.shared.draw_counts(fit, seed, current).items()
    ]
    if actual != expected:
        raise ValueError("complete training draw identities changed")
    if parent == "independent" and seed == 1217:
        return actual, None
    reference = trainer.decision.OUT / parent / "candidate" / "baseline" / f"seed_{seed}" / "complete"
    signed = trainer.decision.a5.read(reference / "fit.json")
    path = reference / "draws.csv"
    stamp = file_sha256(path)
    if (signed["draws_sha256"] != stamp
            or pd.read_csv(path)[list(DRAW_COLUMNS)].to_dict("records") != expected):
        raise ValueError("complete training differs from the original signed eight-epoch exposure")
    return actual, dict(path=str(path.relative_to(ROOT)), sha256=stamp)


def fit(parent, arm, seed, assignment_arm, device, *, grid_family="joint"):
    started = time.monotonic()
    spec, phase, config, training, old = contract(grid_family)
    scope_config = CONFIGS[grid_family]
    if assignment_arm is None:
        if seed not in spec["new_reference_seeds"].get(parent, ()) or arm not in spec["new_reference_arms"]:
            raise ValueError("complete nominal control is outside the newly trained independent scope")
    elif (arm != "historical_baseline8" or seed not in spec["assignment_seeds"].get(parent, ())
          or assignment_arm not in spec["assignment_arms"]):
        raise ValueError("complete assignment reader is outside the registered parent, seed or grid")
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("complete nominal training requires the registered CUDA path")
    folder = fit_folder(parent, arm, seed, assignment_arm, grid_family=grid_family)
    with owner_lock(folder):
        if (folder / "fit.json").exists():
            raise FileExistsError("completed full training evidence is retained")
        panel = assignment.training_panel(parent)
        fit_set = training_support(panel)
        release, grid_sources = None, []
        if grid_family == "constrained":
            import score_four_stream_theta_constrained_train as constrained_grid

            release = constrained_grid.full_folder(parent)
            panel = constrained_grid.load_full_constrained_panel(panel, parent, assignment_arm, release)
            grid_sources.extend((constrained_grid.__file__, constrained_grid.constrained.__file__,
                                 constrained_grid.constrained.select_site_mix.__code__.co_filename))
        elif assignment_arm is not None:
            release = full_grid.full_folder(parent)
            panel = full_grid.load_full_assignment_panel(panel, parent, assignment_arm, release)
        runtime = trainer.DevicePanel(panel, device)
        design = trainer.resolve_design(config["arms"][arm])
        epoch = spec["epochs"]
        torch.cuda.reset_peak_memory_stats(device)
        model, exposures, physical = rank.fit_reader(
            panel, runtime, dict(parent=parent, epochs=epoch), design, old, training, fit_set, seed,
        )
        if physical is not None:
            raise ValueError("complete nominal training must use the signed unmodified task graph")
        draws, archived_draws = verify_draws(panel, fit_set, seed, epoch, exposures, parent)
        paired_joint_draws = None
        if grid_family == "constrained":
            prior, joint = complete_receipt(parent, arm, seed, "theta")
            joint_path = prior / "draws.csv"
            if pd.read_csv(joint_path)[list(DRAW_COLUMNS)].to_dict("records") != draws:
                raise ValueError("complete constrained and joint theta exposures differ")
            paired_joint_draws = dict(path=str(joint_path.relative_to(ROOT)), sha256=joint["files"]["draws.csv"])
        curves = []
        for task, events in fit_set.items():
            output = trainer.decision.predict(model, runtime, task, events.index.to_numpy(), training["batch"])
            curves.extend(trainer.decision.curve_rows(output, events, task, epoch, "fit_training_person"))
        owner_files = [__file__, rank.__file__, assignment.__file__, *grid_sources]
        if release is not None:
            owner_files.extend((full_grid.__file__, assignment.assign.__code__.co_filename))
        sources = trainer.sources(design, parent)
        sources.update({str(Path(path).relative_to(ROOT)): file_sha256(path) for path in owner_files})
        identity = dict(
            experiment_id=spec["experiment_id"], scope="complete_training_person", parent=parent,
            arm=arm, assignment_arm=assignment_arm, tag=assignment_tag(assignment_arm, grid_family),
            fold=None, seed=seed, terminal_epoch=epoch, config_sha256=file_sha256(trainer.CONFIG),
            complete_training_config=str(scope_config.relative_to(ROOT)), complete_training_config_sha256=file_sha256(scope_config),
            **trainer.phase_bindings(config, phase), panel=panel[-1], design=design, sources=sources,
            local_tokenizer=None if release is None else str(release.relative_to(ROOT)),
            source_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        )
        if grid_family == "constrained":
            identity["grid_family"] = grid_family
        model.check_sharing()
        checkpoint = f"model_epoch_{epoch}.pt"
        trainer.ordered.fixed.checkpoint(folder / checkpoint, trainer.checkpoint_weights(model, identity, epoch))
        trainer.full.csv_atomic(pd.DataFrame(curves), folder / "curves.csv")
        trainer.full.csv_atomic(pd.DataFrame(draws), folder / "draws.csv")
        trainer.full.json_atomic(folder / "fit.json", dict(
            status="completed", identity=identity, epochs=epoch, checkpoint_epochs=[epoch],
            archived_draws=archived_draws, paired_joint_draws=paired_joint_draws, files={name: file_sha256(folder / name)
                                                for name in (checkpoint, "curves.csv", "draws.csv")},
            support={task: dict(fit_people=events.groupby(trainer.full.PERSON).ngroups, fit_events=len(events),
                                fit_event_sha256=trainer.decision.a5.digest(events.id.to_numpy(dtype=str)))
                     for task, events in fit_set.items()},
            active_parameters=sum(value.numel() for value in model.parameters() if value.requires_grad),
            invocation=os.environ.get("INVOCATION_ID"), elapsed_seconds=time.monotonic() - started,
            gpu=torch.cuda.get_device_name(device), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
        ))
    print(f"{parent}/{arm}/{seed}/{folder.parent.parent.name}: epoch {epoch} complete training only", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=("original", "independent"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", default="historical_baseline8")
    parser.add_argument("--assignment-arm", choices=(*assignment.ARMS, *CONSTRAINED_TAGS))
    parser.add_argument("--grid-family", choices=CONFIGS, default="joint")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fit(args.parent, args.arm, args.seed, args.assignment_arm, args.device, grid_family=args.grid_family)


if __name__ == "__main__":
    main()
