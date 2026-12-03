"""Repeat the frozen WG theta template transfer on corrected independent D1 hard IDs."""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from fit_four_stream_eeg_slot_scoped import bound_training_bands
from run_dual_component_tokenizer import owner_lock
import score_four_stream_centered_eeg_offset as r9
import score_four_stream_eeg_offset as r8
import score_four_stream_rank_skip as rank
import score_four_stream_theta_orientation as orientation
import score_four_stream_eeg_slots as slots
from score_four_stream_task_conditional_pool import independent_assets
import train_four_stream_dynamics as trainer
from src.foundation.four_stream_eeg_offset import EEGMarginOffset
from src.utils.io import file_sha256


CONFIG = r9.CONFIG.with_name("four_stream_theta_orientation_independent_v1.yaml")
OUT = r9.OUT / "independent"
HISTORICAL = r9.HISTORICAL / "independent"
TASKS = trainer.TASKS
CONTROLS = (*r9.TREATMENTS, *r9.TIMING)
POSITIVES = ("measured_hard", "hard_hard")
REFERENCES = ("nominal8", "nominal32", "baseline32_raw", "baseline8_raw", *CONTROLS,
              "measured_measured", "hard_measured")
COMPARISONS = tuple((name, ref) for name in POSITIVES for ref in REFERENCES) + (
    ("measured_hard", "hard_hard"),
)


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    original, rank_spec = r9.contract()
    if (trainer.ROOT / spec["output"] != OUT or spec["scope"] != original["scope"] or spec["parent"] != "independent"
            or spec["seed"] != 1201 or spec["epoch"] != 8 or spec["mode"] != "calibrated"
            or spec["outer_folds"] != original["outer_folds"] or spec["inner_folds"] != original["inner_folds"]
            or spec["task"] != original["residual_task"] or (spec["base_width"], spec["wide_reference"]) != (8, 32)):
        raise ValueError("use the registered corrected D1 held-training replication")
    historical = "experiments/configs/physiology_semantic_tokenizer/four_stream_dynamics_historical_confirm_v1.yaml"
    return spec, original, rank_spec | {
        "parent": "independent", "epochs": spec["epoch"], "arm_contracts": {8: historical, 32: historical},
    }


def signed_nominal(runtime, panel, outer, spec, prior, fold):
    source = HISTORICAL / f"seed_{spec['seed']}" / f"fold_{fold}"
    receipt = source / "summary.json"
    observed = source / "calibration_oof.csv.gz"
    record = trainer.decision.a5.read(receipt)
    if (record["status"] != "completed" or record["scope"] != spec["scope"] or record["tokenizer"] != panel[-1]
            or record["width"] != 8 or record["seed"] != spec["seed"] or record["fold"] != fold
            or record["epoch"] != spec["epoch"] or record["parent"] != spec["parent"]
            or record["files"][observed.name] != file_sha256(observed)):
        raise ValueError("independent nominal OOF scores are not bound to the corrected D1")
    raw = pd.read_csv(observed, dtype={"id": str, "subject": str})
    raw["component"] = raw.component.str.removeprefix("historical_")
    task = spec["task"]
    fit, _ = outer[task]
    internal = trainer.full.person_folds(fit, spec["inner_folds"])
    train, holdout = map(list, zip(*internal, strict=True))
    offsets, temperatures, estimators, reports = {}, {}, {}, {}
    for width, key in ((8, "baseline"), (32, "baseline32")):
        offsets[width], proof = r8.exact_oof(record, raw, train, holdout, task, width)
        temperatures[width], _ = rank.fit_temperature(fit, offsets[width].loc[fit.id].to_numpy(), task)
        estimators[width], _, actual = rank.outer_reader(
            panel, runtime, outer, fold, prior, "historical_baseline", width, spec["seed"],
        )
        expected = record["outer_readers"][key]
        if (actual["arm"] != expected["arm"] or actual["checkpoint_sha256"] != expected["checkpoint_sha256"]
                or actual["receipt_sha256"] != expected["fit_sha256"]):
            raise ValueError("independent fitted and sealed reader checkpoints differ")
        reports[width] = dict(checkpoint=actual["checkpoint_sha256"], nominal_receipt=actual["receipt_sha256"],
                              verified_inner=proof, temperature=temperatures[width])
    return internal, offsets[8], temperatures, estimators, reports, file_sha256(receipt)


def details_for_events(task, held, nominal, wide, calibrated8, calibrated32, codes, ids, maps, crossed):
    predictions, values = [], []
    actual = {"nominal8": calibrated8, "nominal32": calibrated32, "baseline8_raw": nominal, "baseline32_raw": wide}
    if task == orientation.TASK:
        actual |= {name: EEGMarginOffset.offset_heads(calibrated8, margin) for name, margin in crossed.items()}
        actual |= {name: route(task, codes, calibrated8, ids) for name, route in maps.items()}
        actual |= {name: maps["theta_centered"](task, codes, calibrated8, ids, intervention=change)
                   for name, change in r9.TIMING.items()}
        torch.testing.assert_close(actual["theta_replay_mean"], calibrated8, rtol=0, atol=0)
    else:
        actual |= {name: nominal for name in (*orientation.METHODS, *CONTROLS)}
    for name, heads in actual.items():
        if name in (*orientation.METHODS, *CONTROLS):
            torch.testing.assert_close(heads[:, 1], calibrated8[:, 1], rtol=0, atol=0)
        result = rank.event_scores(held, task, name, heads.mean(1).cpu())
        if task == orientation.TASK and name in orientation.METHODS:
            result["eeg_timing_margin"] = crossed[name].cpu().numpy()
        elif name == "nominal8":
            result["eeg_timing_margin"] = 0.
        predictions.append(result)
        if name in (*orientation.METHODS, "nominal8"):
            values.append(result)
    return predictions, values


@torch.inference_mode()
def score(device):
    start = time.monotonic()
    spec, original, prior = contract()
    reference = trainer.RUN / spec["orientation_evidence"]
    proof = trainer.decision.a5.read(reference)
    if proof["status"] != "completed" or proof["scope"] != spec["scope"] or proof["epoch"] != spec["epoch"]:
        raise ValueError("original template-orientation evidence failed registration")
    with owner_lock(OUT):
        if (OUT / "summary.json").exists():
            raise FileExistsError("independent template transfer is already retained")
        panel, lineage = rank.load_training_panel(independent_assets)
        bands, binding = bound_training_bands(panel, "independent")
        runtime = trainer.DevicePanel(panel, device)
        layout = rank.each_fold(panel[0], len(spec["outer_folds"]))
        records, checkpoint = {}, {}
        predictions, contributions, donor_replays, descriptors = [], [], [], []
        task = spec["task"]
        seed = spec["seed"]
        for fold in spec["outer_folds"]:
            outer = {name: parts[fold] for name, parts in layout.items()}
            inner, offsets, heat, readers, receipts, oof_sha = signed_nominal(runtime, panel, outer, spec, prior, fold)
            fit, held = outer[task]
            features, nest = r9.crossfit(runtime, bands, task, inner, original)
            routes, raw_rms = r9.routes(runtime, bands, task, fit, original)
            teacher, objective = r9.fit_heads(
                routes, features, fit, offsets, spec["mode"], heat[8]["temperature"], original, runtime,
            )
            plain = readers[8][task].to(device) / heat[8]["temperature"]
            hard = routes["theta_centered"]
            ids = runtime.ids[held.index.to_numpy()]
            codes = trainer.ordered.vectors(runtime.books, ids)
            measured_native = torch.as_tensor(bands[held.index, ..., :1], device=device)
            hard_native = hard.band.describe(task, codes)
            position = hard.task_positions[task]
            crossed = orientation.cross_contributions(
                dict(hard=hard_native, measured=measured_native),
                dict(hard=hard.centered_rms[position], measured=raw_rms),
                dict(hard=hard.coefficients[position], measured=teacher),
            )
            # Freeze both orientations under the original independent nominal parameters.
            frozen = {key: value.cpu().clone() for key, value in hard.named_buffers()}
            frozen_teacher = {**frozen, "centered_rms": raw_rms.unsqueeze(0).cpu().clone(),
                              "coefficients": teacher.unsqueeze(0).cpu().clone()}
            checkpoint[fold] = dict(ordinary_checkpoint=receipts[8]["checkpoint"],
                                    temperature=heat[8]["temperature"], hard=frozen, measured=frozen_teacher)
            teacher_deploy = type(hard)(runtime.books[0][0].shape[-1], (task,), hard.band.architecture).to(device)
            for name, tensor in teacher_deploy.named_buffers():
                tensor.copy_(frozen_teacher[name])
            direct = teacher_deploy(task, codes, plain, ids)
            torch.testing.assert_close(direct, EEGMarginOffset.offset_heads(plain, crossed["measured_hard"]),
                                       atol=0, rtol=0)
            for name, (_, points) in outer.items():
                ordinary = readers[8][name].to(device)
                wide = readers[32][name].to(device)
                calibrated8 = ordinary / heat[8]["temperature"] if name == task else ordinary
                calibrated32 = wide / heat[32]["temperature"] if name == task else wide
                all_rows, selected = details_for_events(
                    name, points, ordinary, wide, calibrated8, calibrated32, codes, ids, routes, crossed,
                )
                predictions.extend(all_rows)
                if name == task:
                    contributions.extend(selected)
            for name, mapping in (("teacher_orientation", teacher_deploy), ("estimated_orientation", hard)):
                donor_replays.append(r9.donor_predictions(runtime, panel[0], held, plain, mapping, task)
                                     .assign(orientation=name, fold=fold))
            forecasts = {r8.TREATMENTS[r9.TREATMENTS[name][0]]: routes[name].band.describe(task, codes).cpu().numpy()
                         for name in ("theta_centered", "alpha_centered", "theta_target_shuffled")}
            descriptors.extend(dict(fold=fold, **item) for item in slots.descriptor_rows(
                bands[fit.index], bands[held.index], fit, held, forecasts,
            ))
            records[fold] = dict(nominal=receipts, oof_receipt=oof_sha, physical_nest=nest, objectives=objective,
                                 map_source=original["parent"], prior_original_orientation=reference.as_posix())
        output = pd.concat(predictions, ignore_index=True)
        side = pd.concat(contributions, ignore_index=True).assign(seed=seed, mode="calibrated")
        people = rank.metrics(output).assign(seed=seed)
        files = rank.compare_summaries(people, COMPARISONS)
        donor = pd.concat(donor_replays, ignore_index=True)
        files.update(predictions=output, contribution_people=orientation.contribution_agreement(side),
                     donor_people=pd.concat([rank.metrics(rows).assign(orientation=name)
                                             for name, rows in donor.groupby("orientation")], ignore_index=True),
                     measured_people=pd.DataFrame(descriptors))
        rendered = {}
        for name, frame in files.items():
            filename = {"predictions": "predictions.csv.gz"}.get(name, name if "." in name else f"{name}.csv")
            trainer.full.csv_atomic(frame, OUT / filename)
            rendered[filename] = file_sha256(OUT / filename)
        trainer.ordered.fixed.checkpoint(OUT / "offsets.pt", checkpoint)
        trainer.full.json_atomic(OUT / "summary.json", dict(
            status="completed", scope=spec["scope"], parent="independent", records=records,
            original_orientation_sha256=file_sha256(reference), panel=lineage, measured=binding,
            config_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(__file__),
            elapsed_seconds=time.monotonic() - start, invocation=os.environ.get("INVOCATION_ID"),
            files=rendered | {"offsets.pt": file_sha256(OUT / "offsets.pt")},
        ))
    return OUT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.synthetic:
        contract()
        orientation.synthetic()
        print("Independent contract and same-scale cross-feature forward passed.")
    else:
        print(score(args.device), flush=True)
