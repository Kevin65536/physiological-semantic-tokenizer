"""Evaluate a WG-only within-event θ residual on sealed 2- and 8-epoch bases."""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from run_dual_component_tokenizer import owner_lock
import score_four_stream_eeg_offset as old
import score_four_stream_eeg_slots as slots
import score_four_stream_rank_skip as rank
import train_four_stream_dynamics as trainer
from src.foundation.four_stream_centered_eeg_offset import (
    CenteredEEGMarginOffset,
    centered_coordinates,
    centered_scale,
)
from src.foundation.four_stream_decision import donor_indices
from src.foundation.four_stream_eeg_offset import EEGMarginOffset, balanced_offset_fit
from src.utils.io import file_sha256


ROOT, RUN = trainer.ROOT, trainer.RUN
CONFIG = slots.CONFIG.with_name("four_stream_dynamics_centered_eeg_offset_v1.yaml")
OUT = RUN / "centered_eeg_offset"
HISTORICAL = RUN / "historical_nominal_oof"
MODES = ("raw", "calibrated")
TREATMENTS = {
    "theta_centered": ("theta", True),
    "theta_absolute": ("theta", False),
    "alpha_centered": ("alpha", True),
    "theta_target_shuffled": ("theta_target_shuffled", True),
    "theta_order_shuffled": ("theta_order_shuffled", True),
}
TIMING = {"theta_replay_shuffled": "order_shuffled", "theta_replay_mean": "mean_only"}
BRANCHES = {"theta_keep": (), "theta_S_donor": (0,), "theta_O_donor": (1,), "theta_SO_donor": (0, 1)}
TREATMENT_COMPARE = tuple(("theta_centered", key) for key in (
    "baseline8", "baseline32", "raw_ordered", "hard_ordered", "rank4_calibrated", "measured_theta_oracle",
    "theta_absolute", "alpha_centered", "theta_target_shuffled", "theta_order_shuffled", *TIMING,
))
BRANCH_COMPARE = tuple(("theta_keep", key) for key in tuple(BRANCHES)[1:])
RIDGE_REFERENCES = ("raw_ordered", "hard_ordered")


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    preceding, rank_spec = old.contract()
    for key in ("scope", "parent", "tasks", "outer_folds", "inner_folds", "reader_seeds", "base_width",
                "nominal_wide_reference", "site_ridge_penalty", "logistic_c"):
        if spec[key] != preceding[key]:
            raise ValueError("centered stage must inherit the signed nested R8 scope and scales")
    historical, _, _ = trainer.contract(spec["historical_phase"])
    if (ROOT / spec["output"] != OUT or spec["residual_task"] != "wg" or spec["reader_epochs"] != [2, 8]
            or any(name not in historical["arms"] for name in ("historical_baseline8", "historical_baseline32"))):
        raise ValueError("new centered WG task model needs the fixed e2/e8 baseline rosters")
    return spec, rank_spec


def oof_sources(spec, seed, fold, panel, epoch):
    base = rank.OUT if epoch == 2 else HISTORICAL
    folder = base / f"seed_{seed}" / f"fold_{fold}"
    path = folder / "summary.json"
    source = folder / "calibration_oof.csv.gz"
    record = trainer.decision.a5.read(path)
    if (record["status"] != "completed" or record["scope"] != spec["scope"] or record["tokenizer"] != panel[-1]
            or record["width"] != 8 or record["seed"] != seed or record["fold"] != fold
            or record.get("epoch", 2) != epoch or file_sha256(source) != record["files"][source.name]):
        raise ValueError("nominal OOF offsets or protocol identity changed")
    raw = pd.read_csv(source, dtype={"id": str, "subject": str})
    if epoch == 8:
        # Historical producer records its actual arm names; normalize component labels for the common verifier.
        if raw.component.str.startswith("historical_").any():
            raw["component"] = raw.component.str.removeprefix("historical_")
    return record, raw, dict(oof_receipt_sha256=file_sha256(path), oof_sha256=file_sha256(source))


def routes(runtime, bands, task, points, spec):
    absolute = old.physical_routes(runtime, bands, {task: points}, spec)
    model_units = runtime.books[0][0].shape[-1]
    ordered = {}
    words = runtime.ids[points.index.to_numpy()]
    codes = trainer.ordered.vectors(runtime.books, words)
    mass = torch.as_tensor(slots.weights(points), device=runtime.device)
    for variant, (source, centered) in TREATMENTS.items():
        base = absolute[source]
        if centered:
            item = CenteredEEGMarginOffset(model_units, (task,), base.band.architecture).to(runtime.device)
            item.band.load_state_dict(base.band.state_dict())
            item.fit_scale(task, codes, mass)
        else:
            item = base
        ordered[variant] = item
    scale = centered_scale(torch.as_tensor(bands[points.index, ..., :1], device=runtime.device), mass)
    return ordered, scale


def normalized_routes(runtime, bands, task, check, prepared, oracle_scale):
    words = runtime.ids[check.index.to_numpy()]
    codes = trainer.ordered.vectors(runtime.books, words)
    measured = torch.as_tensor(bands[check.index, ..., :1], device=runtime.device)
    mapped = {name: route.coordinates(task, codes, words) for name, route in prepared.items()}
    mapped["measured_theta_oracle"] = centered_coordinates(measured, oracle_scale)
    return {name: frame.cpu().numpy() for name, frame in mapped.items()}


def crossfit(runtime, bands, task, inner, spec):
    values = {}
    source = []
    for fold, (fit, check) in enumerate(inner):
        if set(fit.subject) & set(check.subject):
            raise ValueError("inner physical scale uses a held participant")
        mapped, oracle_scale = routes(runtime, bands, task, fit, spec)
        for name, feature in normalized_routes(runtime, bands, task, check, mapped, oracle_scale).items():
            values.setdefault(name, []).append(pd.DataFrame(feature, index=check.id))
        source.append(dict(fold=fold, fit_sha256=old.DIGEST(fit.id.to_numpy(dtype=str)),
                           held_sha256=old.DIGEST(check.id.to_numpy(dtype=str)), fit_people=fit.subject.nunique(),
                           held_people=check.subject.nunique()))
    return {name: pd.concat(frames, verify_integrity=True) for name, frames in values.items()}, source


def outer_readers(runtime, panel, outer, signature, spec, rank_spec, seed, fold, epoch):
    source = dict(rank_spec)
    source["epochs"] = epoch
    if epoch == 8:
        source["arm_contracts"] = {8: spec["historical_phase"], 32: spec["historical_phase"]}
    component = "baseline" if epoch == 2 else "historical_baseline"
    operational = {}
    records = {}
    for width, method, key in ((8, "baseline8", "baseline"), (32, "baseline32", "baseline32")):
        operational[method], _, receipt = rank.outer_reader(panel, runtime, outer, fold, source, component, width, seed)
        reviewed = signature["outer_readers"][key]
        if epoch == 8:
            fit_path = ROOT / reviewed["receipt"]
            sealed = (
                fit_path.name == "fit.json"
                and reviewed["fit_sha256"] == receipt["receipt_sha256"] == file_sha256(fit_path)
                and reviewed["predictions_sha256"] == file_sha256(fit_path.parent / "predictions.csv")
                and reviewed["arm"] == receipt["arm"]
                and reviewed["checkpoint_sha256"] == receipt["checkpoint_sha256"]
            )
        else:
            sealed = all(receipt[name] == reviewed[name]
                         for name in ("arm", "fold", "checkpoint_sha256", "receipt_sha256", "draws"))
        if not sealed:
            raise ValueError("the exact frozen nominal model and OOF source use different exposure")
        records[method] = receipt
    return operational, records


def references(task, held, tokenizer, seed, fold):
    identity, scores, _, receipt = rank.rank.load_strong(task)
    if identity["tokenizer"] != tokenizer:
        raise ValueError("strong reference is paired to the wrong tokenizer")
    labels = np.asarray(trainer.ordered.TASKS[task])
    output = []
    for name in RIDGE_REFERENCES:
        current = scores.loc[scores.method.eq(name) & scores.outer_fold.eq(fold)]
        current = current.set_index("id").loc[held.id].reset_index()
        pd.testing.assert_frame_equal(current[rank.EVENT], held[rank.EVENT].reset_index(drop=True))
        coordinates = current[[f"score_{label}" for label in labels]].to_numpy()
        if (coordinates.shape != (len(held), 2) or not np.isfinite(coordinates).all()
                or not np.allclose(coordinates.sum(axis=1), 1.)
                or not np.array_equal(labels[coordinates.argmax(axis=1)], current.prediction)):
            raise ValueError("strong reference does not preserve the audited ridge coordinates")
        # The regression coordinates provide only the original decisions. Leave all probability endpoints absent.
        output.append(held[rank.EVENT + ["split"]].assign(
            method=name, output="fused", prediction=current.prediction.to_numpy(),
            ridge_coord_0=coordinates[:, 0], ridge_coord_1=coordinates[:, 1],
        ))
    rank_folder = rank.OUT / f"seed_{seed}" / f"fold_{fold}"
    rank_record_path = rank_folder / "summary.json"
    rank_record = trainer.decision.a5.read(rank_record_path)
    rank_file = rank_folder / "predictions.csv.gz"
    if (rank_record["status"] != "completed" or rank_record["tokenizer"] != tokenizer
            or rank_record["seed"] != seed or rank_record["fold"] != fold
            or rank_record["files"][rank_file.name] != file_sha256(rank_file)):
        raise ValueError("strong calibrated rank-four reference has a different fold")
    fixed = pd.read_csv(rank_file).loc[lambda f: f.task.eq(task) & f.method.eq("physical_ordered")]
    fixed = fixed.set_index("id").loc[held.id].reset_index()
    pd.testing.assert_frame_equal(fixed[rank.EVENT], held[rank.EVENT].reset_index(drop=True))
    temperature = rank_record["rank"][f"{task}/ordered"]["temperature"]["temperature"]
    margin = torch.as_tensor(fixed.rank_skip_margin.to_numpy(), dtype=torch.float64) / temperature
    logits = torch.stack((torch.zeros_like(margin), margin), dim=1)
    output.append(rank.event_scores(held, task, "rank4_calibrated", logits))
    return output, dict(strong_ridge_receipt=receipt, rank4_receipt=file_sha256(rank_record_path))


def only_wg_temperature(ordinary, temperatures, task, method, mode, wg):
    if mode == "calibrated" and task == wg:
        return ordinary[method][task] / temperatures[method]["temperature"]
    return ordinary[method][task]


def fit_heads(prepared, features, fit, offsets, mode, temperature, spec, runtime):
    base = offsets.loc[fit.id].to_numpy() / (temperature if mode == "calibrated" else 1.)
    truth = fit.condition.eq(trainer.ordered.TASKS[spec["residual_task"]][1]).astype(int).to_numpy()
    weights = slots.weights(fit, class_balanced=True)
    proofs, optical = {}, None
    for name, stored in features.items():
        selected = stored.loc[fit.id].to_numpy()
        coeff, evidence = balanced_offset_fit(selected, base, truth, weights, spec["logistic_c"])
        vector = torch.as_tensor(coeff, device=runtime.device)
        signature = evidence | dict(coefficients=len(coeff), coefficient_l2=float(np.linalg.norm(coeff)),
                                    feature_sha256=old.DIGEST(selected), offset_sha256=old.DIGEST(base))
        proofs[name] = signature
        if name in prepared:
            prepared[name].set_coefficients(spec["residual_task"], vector)
        else:
            optical = vector
    if optical is None:
        raise ValueError("the diagnostic measured oracle lacks a fit-side coefficient")
    return optical, proofs


def main_predictions(runtime, bands, outer, nominal, prepared, oracle, oracle_scale, temperatures,
                     mode, spec, reference_frames):
    wg = spec["residual_task"]
    rows = [part.assign(deployable=False) for part in reference_frames]
    for task, (_, held) in outer.items():
        methods = ("baseline8", "baseline32")
        nominal_scores = {name: only_wg_temperature(nominal, temperatures, task, name, mode, wg).to(runtime.device)
                          for name in methods}
        base = nominal_scores["baseline8"]
        methods = dict(nominal_scores)
        if task == wg:
            words = runtime.ids[held.index.to_numpy()]
            codes = trainer.ordered.vectors(runtime.books, words)
            methods |= {name: route(task, codes, base, words) for name, route in prepared.items()}
            methods |= {name: prepared["theta_centered"](task, codes, base, words, intervention=operation)
                        for name, operation in TIMING.items()}
            measured = torch.as_tensor(bands[held.index, ..., :1], device=runtime.device)
            physical = centered_coordinates(measured, oracle_scale) @ oracle
            methods["measured_theta_oracle"] = EEGMarginOffset.offset_heads(base, physical)
            torch.testing.assert_close(methods["theta_replay_mean"], base, atol=0, rtol=0)
        else:
            methods |= {name: base for name in (*prepared, *TIMING, "measured_theta_oracle")}
        for name, heads in methods.items():
            if name != "baseline32":
                torch.testing.assert_close(heads[:, 1], base[:, 1], atol=0, rtol=0)
                if task != wg:
                    torch.testing.assert_close(heads, nominal_scores["baseline8"], atol=0, rtol=0)
            logits = heads.mean(1)
            canonical = nominal_scores["baseline32"] if name == "baseline32" else base
            rows.append(rank.event_scores(held, task, name, logits.cpu()).assign(
                deployable=name != "measured_theta_oracle",
                nominal_margin=canonical.mean(1).diff(dim=1).flatten().cpu().numpy(),
                residual_margin=(logits - canonical.mean(1)).diff(dim=1).flatten().cpu().numpy(),
            ))
    return pd.concat(rows, ignore_index=True)


def donor_predictions(runtime, ledger, held, base, theta, task):
    owner = rank.FIXED.ledger()
    by_id = pd.Index(owner.id)
    recipient = by_id.get_indexer(held.id)
    if (recipient < 0).any():
        raise ValueError("replay does not belong to the exact full-ledger donor coordinates")
    donors, match = donor_indices(owner, recipient)
    fit_to_panel = pd.Index(ledger.id)
    approved = match.astype(bool)
    native_ids = owner.id.iloc[donors[approved]]
    donor_rows = fit_to_panel.get_indexer(native_ids)
    if (donor_rows < 0).any() or not set(native_ids).issubset(held.id):
        raise ValueError("eligible matched donors must belong to the same held group")
    positions = np.flatnonzero(approved)
    support = held.iloc[positions]
    words = runtime.ids[support.index.to_numpy()]
    codes = trainer.ordered.vectors(runtime.books, words)
    donor_codes = trainer.ordered.vectors(runtime.books, runtime.ids[donor_rows])
    scores = []
    participant_counts = support.groupby(trainer.full.PERSON).condition.nunique()
    if (participant_counts < 2).any() or len(participant_counts) != held.groupby(trainer.full.PERSON).ngroups:
        raise ValueError("matched donors lost an independent person or class")
    base = base.to(runtime.device)[positions]
    for name, changed in BRANCHES.items():
        replaced = [[donor_codes[0][branch] if branch in changed else codes[0][branch] for branch in (0, 1)], codes[1]]
        result = theta(task, replaced, base, words)
        torch.testing.assert_close(result[:, 1], base[:, 1], atol=0, rtol=0)
        scores.append(rank.event_scores(support, task, name, result.mean(1).cpu()).assign(
            donor_id=native_ids.to_numpy(dtype=str),
        ))
    return pd.concat(scores, ignore_index=True)


def restore_only(runtime, payload, task):
    width = runtime.books[0][0].shape[-1]
    result = {}
    for name, (source, centered) in TREATMENTS.items():
        architecture = old.TREATMENTS[source]
        wrapper = CenteredEEGMarginOffset if centered else EEGMarginOffset
        route = wrapper(width, (task,), architecture).to(runtime.device)
        if set(dict(route.named_buffers())) != set(payload[name]):
            raise ValueError("serialized decoder is missing an EEG map or margin parameter")
        for key, value in route.named_buffers():
            value.copy_(payload[name][key])
        result[name] = route
    return result


@torch.inference_mode()
def run(spec, rank_spec, seed, fold, epoch, device, *, pilot):
    if seed not in spec["reader_seeds"] or fold not in spec["outer_folds"] or epoch not in spec["reader_epochs"]:
        raise ValueError("run is outside the registered grouped R9 scope")
    start = time.monotonic()
    dest = (OUT / "pilot" if pilot else OUT) / f"e{epoch}" / f"seed_{seed}" / f"fold_{fold}"
    with owner_lock(dest):
        if (dest / "summary.json").exists():
            raise FileExistsError("signed R9 output already exists")
        panel, panel_proof = rank.load_training_panel()
        runtime = trainer.DevicePanel(panel, device)
        bands, band_sha = slots.load_training_bands(panel[0])
        if trainer.decision.a5.read(slots.OUT / "summary.json")["parent"] != panel[-1]:
            raise ValueError("measured EEG bank belongs to a different tokenizer scope")
        raw_record, raw_oof, lineage = oof_sources(spec, seed, fold, panel, epoch)
        outer = {task: choices[fold] for task, choices in rank.each_fold(panel[0], len(spec["outer_folds"])).items()}
        wg = spec["residual_task"]
        fit, held = outer[wg]
        inner = trainer.full.person_folds(fit, spec["inner_folds"])
        inner_fit, inner_held = map(list, zip(*inner, strict=True))
        signed, oof_proof = {}, {}
        temperatures = {}
        for name, width in (("baseline8", 8), ("baseline32", 32)):
            signed[name], oof_proof[name] = old.exact_oof(raw_record, raw_oof, inner_fit, inner_held, wg, width)
            temperatures[name], _ = rank.fit_temperature(fit, signed[name].loc[fit.id].to_numpy(), wg)
        nominal, reader_proof = outer_readers(runtime, panel, outer, raw_record, spec, rank_spec, seed, fold, epoch)
        features, nest = crossfit(runtime, bands, wg, inner, spec)
        prepared, oracle_scale = routes(runtime, bands, wg, fit, spec)
        reference_frames, reference_proof = [], {}
        for task, (_, points) in outer.items():
            frames, digest = references(task, points, panel[-1], seed, fold)
            reference_frames.extend(frames)
            reference_proof[task] = digest
        fitted, predictions, donor, oracle_weights, diagnostics = {}, [], [], {}, {}
        for mode in MODES:
            oracle, diagnostics[mode] = fit_heads(
                prepared, features, fit, signed["baseline8"], mode,
                temperatures["baseline8"]["temperature"], spec, runtime,
            )
            fitted[mode] = {name: {key: value.detach().cpu().clone() for key, value in route.named_buffers()}
                            for name, route in prepared.items()}
            oracle_weights[mode] = oracle
            predictions.append(main_predictions(runtime, bands, outer, nominal, prepared, oracle, oracle_scale,
                                                temperatures, mode, spec, reference_frames).assign(mode=mode))
        checkpoint = dest / "centered_eeg_offset.pt"
        trainer.ordered.fixed.checkpoint(checkpoint, {
            "route": fitted, "tempering": {method: rec["temperature"] for method, rec in temperatures.items()},
            "seed": seed, "epoch": epoch, "fold": fold, "nominal8_sha256": reader_proof["baseline8"]["checkpoint_sha256"],
        })
        exact = torch.load(checkpoint, weights_only=True, map_location=runtime.device)
        restored_temperatures = {name: {"temperature": value} for name, value in exact["tempering"].items()}
        if (exact["seed"], exact["epoch"], exact["fold"], exact["nominal8_sha256"]) != (
            seed, epoch, fold, reader_proof["baseline8"]["checkpoint_sha256"],
        ):
            raise ValueError("stored centered reader resume is bound to another checkpoint")
        for mode, first in zip(MODES, predictions, strict=True):
            deployment = restore_only(runtime, exact["route"][mode], wg)
            portable = main_predictions(runtime, bands, outer, nominal, deployment, oracle_weights[mode], oracle_scale,
                                        restored_temperatures, mode, spec, reference_frames).assign(mode=mode)
            pd.testing.assert_frame_equal(first, portable, check_exact=True)
            base = only_wg_temperature(nominal, restored_temperatures, wg, "baseline8", mode, wg)
            donor.append(donor_predictions(runtime, panel[0], held, base, deployment["theta_centered"], wg)
                         .assign(mode=mode))
        final, branches = pd.concat(predictions, ignore_index=True), pd.concat(donor, ignore_index=True)
        words = runtime.ids[held.index.to_numpy()]
        codes = trainer.ordered.vectors(runtime.books, words)
        vectors = {old.TREATMENTS[TREATMENTS[name][0]]: prepared[name].band.describe(wg, codes).cpu().numpy()
                   for name in ("theta_centered", "alpha_centered", "theta_target_shuffled")}
        measured = slots.descriptor_rows(bands[fit.index], bands[held.index], fit, held, vectors)

        def people(frame):
            score_rows = []
            for mode, chunk in frame.groupby("mode"):
                nominal = rank.metrics(chunk.loc[~chunk.method.isin(RIDGE_REFERENCES)])
                score_rows.append(nominal.assign(mode=mode))
                for (task, method), group in chunk.loc[chunk.method.isin(RIDGE_REFERENCES)].groupby(["task", "method"]):
                    labels = rank.prior.downstream.event_scores(group, group[rank.EVENT], task).reset_index()
                    score_rows.append(labels.assign(mode=mode, task=task, method=method,
                                                    nll=np.nan, brier=np.nan, confidence=np.nan))
            return pd.concat(score_rows, ignore_index=True)

        files = {"predictions.csv.gz": final, "people.csv": people(final),
                 "donor_predictions.csv.gz": branches, "donor_people.csv": people(branches),
                 "measured_people.csv": pd.DataFrame(measured).assign(task=wg)}
        for name, data in files.items():
            trainer.full.csv_atomic(data, dest / name)
        trainer.full.json_atomic(dest / "summary.json", dict(
            status="completed", pilot=pilot, seed=seed, fold=fold, epoch=epoch, scope=spec["scope"],
            experiment_id=spec["experiment_id"], exact_portable=True, nominal=reader_proof,
            oof=dict(**lineage, proofs=oof_proof), nested_physical=nest, objectives=diagnostics,
            bands_sha256=band_sha, references=reference_proof, temperatures=temperatures, panel=panel_proof,
            config_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(__file__),
            class_sha256=file_sha256(ROOT / "src/foundation/four_stream_centered_eeg_offset.py"),
            elapsed_seconds=time.monotonic() - start, invocation=os.environ.get("INVOCATION_ID"),
            gpu=torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else device,
            peak_gpu_bytes=torch.cuda.max_memory_reserved(device) if torch.device(device).type == "cuda" else None,
            files={name: file_sha256(dest / name) for name in (*files, checkpoint.name)},
        ))
    return dest


def summarize(spec):
    output = OUT / "evidence"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("retained R9 evidence summary already exists")
        folds, donors, measured, sources = [], [], [], {}
        for epoch in spec["reader_epochs"]:
            for seed in spec["reader_seeds"]:
                for fold in spec["outer_folds"]:
                    directory = OUT / f"e{epoch}" / f"seed_{seed}" / f"fold_{fold}"
                    path = directory / "summary.json"
                    record = trainer.decision.a5.read(path)
                    if (record["status"] != "completed" or record["pilot"] or record["seed"] != seed
                            or record["fold"] != fold or record["epoch"] != epoch or record["scope"] != spec["scope"]
                            or any(file_sha256(directory / name) != digest for name, digest in record["files"].items())):
                        raise ValueError("unsigned, incomplete or mismatched R9 fold")
                    for tables, name in zip((folds, donors, measured),
                                            ("people.csv", "donor_people.csv", "measured_people.csv"), strict=True):
                        tables.append(pd.read_csv(directory / name).assign(epoch=epoch, seed=seed, fold=fold))
                    sources[str(path.relative_to(RUN))] = file_sha256(path)

        def comparisons(pooled, pairs, prefix=""):
            results = {}
            for (epoch, mode), current in pd.concat(pooled, ignore_index=True).groupby(["epoch", "mode"]):
                outputs = rank.compare_summaries(current, pairs)
                for name, values in outputs.items():
                    results.setdefault(prefix + name, []).append(values.assign(epoch=epoch, mode=mode))
            return {name: pd.concat(values, ignore_index=True) for name, values in results.items()}

        files = comparisons(folds, TREATMENT_COMPARE) | comparisons(donors, BRANCH_COMPARE, "donor_")
        files["measured_people.csv"] = pd.concat(measured, ignore_index=True)
        for name, content in files.items():
            trainer.full.csv_atomic(content, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", scope=spec["scope"], experiment_id=spec["experiment_id"],
            sources=sources, files={name: file_sha256(output / name) for name in files},
        ))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "fit", "summarize"))
    parser.add_argument("--epoch", type=int, choices=(2, 8), default=8)
    parser.add_argument("--seed", type=int, choices=(1201, 1217), default=1201)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), action="append")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config, upstream = contract()
    if args.stage == "summarize":
        print(summarize(config), flush=True)
    else:
        for held_fold in args.fold or ([0] if args.stage == "pilot" else config["outer_folds"]):
            print(run(config, upstream, args.seed, held_fold, args.epoch, args.device,
                      pilot=args.stage == "pilot"), flush=True)
