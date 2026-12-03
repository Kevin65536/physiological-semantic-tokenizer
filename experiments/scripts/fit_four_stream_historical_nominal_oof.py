"""Fit and verify genuine eight-epoch inner-person nominal predictions."""

import argparse
import inspect
import os
from pathlib import Path
import subprocess
import time

import pandas as pd
import torch
import yaml

from run_dual_component_tokenizer import owner_lock
import score_four_stream_rank_skip as rank
import train_four_stream_dynamics as trainer
from src.utils.io import file_sha256


ROOT = trainer.ROOT
CONFIG = trainer.CONFIG.with_name("four_stream_historical_nominal_oof_v1.yaml")
OUT = trainer.RUN / "historical_nominal_oof"
SLOT_CONFIG = trainer.CONFIG.with_name("four_stream_dynamics_eeg_slot_exposure_v1.yaml")
INDEPENDENT_CONFIG = CONFIG.with_name("four_stream_historical_nominal_oof_independent_v1.yaml")
INDEPENDENT_REPEAT = CONFIG.with_name("four_stream_historical_nominal_oof_independent_repeat_v1.yaml")


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    prior = rank.contract()
    if (ROOT / spec["output"] != OUT or spec["scope"] != prior["scope"] or spec["parent"] != prior["parent"]
            or spec["widths"] != prior["reader_widths"] or spec["tasks"] != prior["tasks"]
            or spec["outer_folds"] != prior["outer_folds"] or spec["inner_folds"] != prior["calibration_folds"]
            or spec["reader_seeds"] != prior["reader_seeds"] or spec["prefix_epochs"] != prior["epochs"]
            or spec["epochs"] != 8 or spec["historical_arms"] != {8: "historical_baseline8", 32: "historical_baseline32"}):
        raise ValueError("the historical nested protocol changed the signed training-only support or budgets")
    return spec, {**prior, "epochs": spec["epochs"]}


def reader_cells(spec, slot_exposure):
    if not slot_exposure:
        return OUT, CONFIG, [(key, width, spec["historical_arms"][width], "", None)
                             for width, key in ((8, "baseline"), (32, "baseline32"))]
    phase = yaml.safe_load(SLOT_CONFIG.read_text())
    cfg, training, old = trainer.contract(SLOT_CONFIG)
    schedule = cfg["phase_training"]
    output = ROOT / phase["nested_calibration"]
    if (output != trainer.RUN / "eeg_slot_exposure_oof"
            or schedule["reader_seeds_by_parent"] != {spec["parent"]: spec["reader_seeds"]}
            or schedule["folds"] != spec["outer_folds"] or schedule["epochs"] != spec["epochs"]):
        raise ValueError("theta exposure calibration requires its paired historical schedule")
    cells = []
    for arm in schedule["fit_arms"]:
        design = trainer.resolve_design(cfg["arms"][arm])
        if (design["width"] != 8 or design["architecture"] not in trainer.EEG_SLOT_ARCHITECTURES
                or design["pairing"] != "matched" or design["dynamic_weight"]):
            raise ValueError("theta exposure requests a different supervised graph")
        cells.append((arm, 8, arm, schedule["tag"], (arm, design, old, training)))
    return output, SLOT_CONFIG, cells


def independent_scope(spec, training, *, repeat=False):
    from score_four_stream_task_conditional_pool import OUT as independent_e2, independent_assets

    config_path = INDEPENDENT_REPEAT if repeat else INDEPENDENT_CONFIG
    profile = yaml.safe_load(config_path.read_text())
    output = ROOT / profile["output"]
    if (profile["extends"] != str(CONFIG.relative_to(ROOT)) or profile["parent"] != "independent"
            or profile["scope"] != spec["scope"] or profile["reader_seeds"] != ([1217] if repeat else [1201])
            or (repeat and profile["prefix_epochs"] != 0)
            or output != OUT / "independent"):
        raise ValueError("only the registered corrected independent nominal scope is admitted")
    prior = None if repeat else independent_e2 / "independent"
    return ({**spec, **profile}, {**training, "parent": profile["parent"]}, output, prior, independent_assets)


def verify_prefix(actual, retained, expected_epochs, prefix, *, match_physical=True):
    """Bind new training to exactly the old inner roster and paired draw prefix."""
    fields = ("calibration_fold", "fit_people", "held_people", "fits", "held")
    if match_physical:
        fields += ("physical_fit",)
    if len(actual) != len(retained):
        raise ValueError("nested inner fold count changed")
    for current, before in zip(actual, retained, strict=True):
        overlap = current["draws"][:prefix]
        legacy = before["draws"]
        # The original receipt stores task-to-hash dictionaries; recent fits also record draw counts.
        if legacy and isinstance(legacy[0], dict) and overlap and isinstance(overlap[0], list):
            overlap = [{row["task"]: row["exact_draw_ids_sha256"] for row in rows} for rows in overlap]
        if (any(current[name] != before[name] for name in fields)
                or len(current["draws"]) != expected_epochs or len(legacy) != prefix or overlap != legacy):
            raise ValueError("nested cohort, event order or exposure prefix differs from the retained fits")


def outer_checkpoint(spec, panel, outer, seed, fold, arm, tag):
    folder = trainer.fit_directory(spec["parent"], arm, seed, fold, tag=tag)
    receipt = trainer.get_receipt(folder)
    identity = receipt["identity"]
    expected = dict(panel=panel[-1], seed=seed, parent=spec["parent"], arm=arm, tag=tag, fold=fold,
                    terminal_epoch=spec["epochs"], scope="held_training_person")
    if any(identity[key] != value for key, value in expected.items()):
        raise ValueError("historical outer reader is outside the registered scope")
    for task, (fit, held) in outer.items():
        pointers = receipt["support"][task]
        if (pointers["fit_event_sha256"] != trainer.decision.a5.digest(fit.id.to_numpy(dtype=str))
                or pointers["scored_event_sha256"] != trainer.decision.a5.digest(held.id.to_numpy(dtype=str))):
            raise ValueError("historical outer reader requires the same grouped fit and held cohort")
    checkpoint = f"model_epoch_{spec['epochs']}.pt"
    return dict(arm=arm, tag=tag, receipt=str((folder / "fit.json").relative_to(ROOT)),
                fit_sha256=file_sha256(folder / "fit.json"), checkpoint_sha256=receipt["files"][checkpoint],
                predictions_sha256=receipt["files"]["predictions.csv"])


def fit(seed, fold, device, *, slot_exposure=False, parent="original"):
    started = time.monotonic()
    spec, training = contract()
    output_dir, config_path, cells = reader_cells(spec, slot_exposure)
    source_dir = OUT if slot_exposure else rank.OUT
    asset_loader = rank.strong.d1_assets
    if parent == "independent":
        if slot_exposure:
            raise ValueError("the slot exposure control was registered on the original D1 only")
        repeat = seed == 1217
        spec, training, output_dir, source_dir, asset_loader = independent_scope(spec, training, repeat=repeat)
        config_path = INDEPENDENT_REPEAT if repeat else INDEPENDENT_CONFIG
    if seed not in spec["reader_seeds"] or fold not in spec["outer_folds"]:
        raise ValueError("seed or outer fold differs from the frozen historical nested comparison")
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("nominal nested training requires the established CUDA path")
    folder = output_dir / f"seed_{seed}" / f"fold_{fold}"
    source = None if source_dir is None else source_dir / f"seed_{seed}" / f"fold_{fold}" / "summary.json"
    previous = None if source is None else trainer.decision.a5.read(source)
    configuration = file_sha256(config_path)
    with owner_lock(folder):
        output = folder / "calibration_oof.csv.gz"
        result = folder / "summary.json"
        if result.exists():
            completed = trainer.decision.a5.read(result)
            if (completed["status"] != "completed" or completed["config_sha256"] != configuration
                    or completed["files"][output.name] != file_sha256(output)):
                raise ValueError("completed historical nominal evidence changed")
            return completed
        panel, proof = rank.load_training_panel(asset_loader)
        groups = rank.each_fold(panel[0], len(spec["outer_folds"]))
        outer = {task: entries[fold] for task, entries in groups.items()}
        if previous is not None and (
            previous["status"] != "completed" or previous["scope"] != spec["scope"]
            or previous["seed"] != seed or previous["fold"] != fold or previous["tokenizer"] != panel[-1]
        ):
            raise ValueError("retained nested roster or tokenizer lineage changed")
        device_panel = trainer.DevicePanel(panel, device)
        torch.cuda.reset_peak_memory_stats(device)
        frames, checkpoints, calibration, temperatures = [], {}, {}, {}
        for key, width, arm, tag, configured in cells:
            checkpoints[key] = outer_checkpoint(spec, panel, outer, seed, fold, arm, tag)
            temperature, scores, details = rank.nested_reader_temperature(
                panel, device_panel, outer, training, "baseline", width, seed, configured_reader=configured,
            )
            reference = "baseline" if slot_exposure else key
            prefix = spec["epochs"] if slot_exposure else spec["prefix_epochs"]
            if slot_exposure and any(item["physical_fit"] is None for item in details):
                raise ValueError("a theta inner reader requires its fitted physical map")
            if previous is not None:
                retained = (previous["calibration_reader"][f"baseline{width}"] if parent == "independent"
                            else previous["calibration_readers"][reference])
                verify_prefix(details, retained, spec["epochs"], prefix, match_physical=not slot_exposure)
            calibration[key], temperatures[key] = details, temperature
            frames.append(scores)
            print(f"{arm} seed={seed} outer_fold={fold} inner_fits={len(details)}", flush=True)
        if not slot_exposure:
            verify_prefix(calibration["baseline32"], calibration["baseline"], spec["epochs"], spec["epochs"])
        trainer.full.csv_atomic(pd.concat(frames, ignore_index=True), output)
        receipt = dict(
            status="completed", experiment_id=spec["experiment_id"] if not slot_exposure else
                "TK-FOUR-STREAM-DYNAMICS-v5-R9-EEG-SLOT-EXPOSURE-OOF",
            parent=spec["parent"], scope=spec["scope"], seed=seed, fold=fold,
            width=8, widths=sorted({cell[1] for cell in cells}), epoch=spec["epochs"],
            tokenizer=panel[-1], panel=proof, outer_readers=checkpoints, calibration_readers=calibration,
            temperatures=temperatures, config_sha256=configuration, base_config_sha256=file_sha256(CONFIG),
            paired_prior_receipt=str(source.relative_to(ROOT)) if source is not None else None,
            paired_prior_receipt_sha256=file_sha256(source) if source is not None else None,
            files={output.name: file_sha256(output)}, source_head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            ).strip(), source_hashes={str(Path(path).relative_to(ROOT)): file_sha256(path)
                                     for path in (__file__, rank.__file__, trainer.__file__, inspect.getsourcefile(asset_loader))},
            elapsed_seconds=time.monotonic() - started, invocation=os.environ.get("INVOCATION_ID"),
            gpu=torch.cuda.get_device_name(device), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
        trainer.full.json_atomic(result, receipt)
    return receipt



def score_nested_temperatures(spec, cases, candidate, output, config, scorer):
    """Score raw and strictly inner-fitted temperatures on the same outer held events."""
    scoring = rank.evaluation
    support, _, ledger_sha256 = scoring.supports()
    people, receipts = [], {}
    for seed in spec["reader_seeds"]:
        for fold in spec["outer_folds"]:
            for root, key, arm, tag in cases:
                folder = root / f"seed_{seed}" / f"fold_{fold}"
                summary = folder / "summary.json"
                record = scoring.prior.read_json(summary)
                archive = folder / "calibration_oof.csv.gz"
                if (record["status"] != "completed" or record["seed"] != seed or record["fold"] != fold
                        or record["scope"] != spec["scope"] or record["epoch"] != spec["epochs"]
                        or record["files"][archive.name] != file_sha256(archive)):
                    raise ValueError("nested temperature scope or evidence hash changed")
                predictions, fit_receipt = scoring.read_fit(
                    trainer.RUN, spec["parent"], arm, seed, fold, tag,
                )
                source = record["outer_readers"][key]
                if fit_receipt["fit_sha256"] != source["fit_sha256"] or fit_receipt["epoch"] != spec["epochs"]:
                    raise ValueError("nested temperature and outer reader identify different fits")
                receipts[str(summary.relative_to(trainer.RUN))] = file_sha256(summary)
                _, trusted = scoring.score_snapshot(predictions.loc[predictions.epoch.eq(spec["epochs"])],
                                                    support[fold], "train")
                for task, events in trusted.loc[trusted.output.eq("fused")].groupby("task"):
                    target = support[fold].loc[lambda rows: rows.task.eq(task)]
                    raw, _ = scoring.prior.score_variant(events, target, task)
                    value = record["temperatures"][key][task]["temperature"]
                    calibrated, _ = scoring.prior.score_variant(scoring.temperature_rows(events, value), target, task)
                    if not raw[["ba", "macro_f1"]].equals(calibrated[["ba", "macro_f1"]]):
                        raise ValueError("positive temperature should preserve the nominal task decision")
                    fields = dict(arm=scoring.fit_label(arm, tag), task=task, seed=seed, fold=fold, epoch=spec["epochs"])
                    people.extend([raw.assign(**fields, variant="raw", temperature=1.0),
                                   calibrated.assign(**fields, variant="nested_temperature", temperature=value)])
    results = pd.concat(people, ignore_index=True)
    pairs, effects = [], []
    margins = scoring.statistics_margins()
    for (seed, task, variant), points in results.groupby(["seed", "task", "variant"]):
        actual = points.loc[points.arm.eq(candidate)]
        for arm, reference in points.loc[~points.arm.eq(candidate)].groupby("arm"):
            paired, effect = scoring.compare(
                actual, reference, margins, dict(arm=candidate, reference=arm, seed=seed, task=task, variant=variant),
            )
            pairs.append(paired)
            effects.append(effect)
    paired = pd.concat(pairs, ignore_index=True)
    repeats, repeat_effects = scoring.repeat_contrasts(paired, ["arm", "reference", "task", "variant"], margins)
    files = {
        "people.csv": results, "paired_people.csv": pd.concat([paired, *repeats], ignore_index=True),
        "contrasts.csv": pd.DataFrame(effects + repeat_effects),
    }
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("the matched nested-calibrated exposure score is retained")
        for name, frame in files.items():
            trainer.full.csv_atomic(frame, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", epoch=spec["epochs"], scope=spec["scope"], ledger_sha256=ledger_sha256,
            config_sha256=file_sha256(config), implementation_sha256=file_sha256(scorer),
            shared_scoring_sha256=file_sha256(__file__),
            receipts=receipts, files={name: file_sha256(output / name) for name in files},
        ))
    displayed_seed = spec["reader_seeds"][0] if len(spec["reader_seeds"]) == 1 else "within_person_mean"
    print(files["contrasts.csv"].loc[lambda f: f.seed.eq(displayed_seed),
          ["task", "reference", "variant", "delta_ba", "delta_nll", "positive_people"]].to_string(index=False))


def score_slot_exposure():
    spec, _ = contract()
    slot_root, _, slot_cells = reader_cells(spec, True)
    _, _, controls = reader_cells(spec, False)
    cases = [(root, key, arm, tag) for root, cells in ((OUT, controls), (slot_root, slot_cells))
             for key, _, arm, tag, _ in cells]
    return score_nested_temperatures(
        spec, cases, "eeg_theta_slots8-e8", slot_root / "evidence", SLOT_CONFIG, __file__,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--fold", action="append", type=int)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--parent", choices=("original", "independent"), default="original")
    cli.add_argument("--slot-exposure", action="store_true", help="fit the registered matched theta controls")
    cli.add_argument("--score-slot-exposure", action="store_true", help="score the signed outer and inner theta evidence")
    args = cli.parse_args()
    if args.score_slot_exposure:
        return score_slot_exposure()
    if args.seed is None or not args.fold:
        cli.error("a measured fit requires the seed and at least one registered fold")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for fold in args.fold:
        fit(args.seed, fold, args.device, slot_exposure=args.slot_exposure, parent=args.parent)


if __name__ == "__main__":
    main()
