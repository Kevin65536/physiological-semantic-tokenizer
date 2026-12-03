"""Fit and replay a proper-score EEG residual over sealed inner OOF reader logits."""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from run_dual_component_tokenizer import owner_lock
import score_four_stream_eeg_slots as slots
import score_four_stream_rank_skip as rank
import train_four_stream_dynamics as trainer
from src.foundation.four_stream_eeg_offset import EEGMarginOffset, balanced_offset_fit
from src.foundation.four_stream_eeg_slots import BAND_INDEX
from src.utils.io import file_sha256


ROOT, RUN = trainer.ROOT, trainer.RUN
CONFIG = slots.CONFIG.with_name("four_stream_dynamics_eeg_offset_v1.yaml")
OUT = RUN / "eeg_margin_offset"
BASE = "nominal8"
WIDE = "nominal32"
TREATMENTS = {
    "theta": "eeg_theta_slots",
    "alpha": "eeg_alpha_slots",
    "theta_target_shuffled": "eeg_theta_target_shuffled",
    "theta_order_shuffled": "eeg_theta_order_shuffled",
}
REPLAYS = {
    "theta_mean_only": "mean_only",
    "theta_centered": "replace_mean",
    "theta_replay_shuffled": "order_shuffled",
}
COMPARE = tuple(("theta", reference) for reference in (BASE, WIDE, *tuple(TREATMENTS)[1:], *REPLAYS))
DIGEST = trainer.decision.a5.digest


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    older = rank.contract()
    bands = slots.contract()[0]
    if (ROOT / spec["output"] != OUT or spec["scope"] != older["scope"] or spec["parent"] != older["parent"]
            or spec["tasks"] != older["tasks"] or spec["outer_folds"] != older["outer_folds"]
            or spec["inner_folds"] != older["calibration_folds"] or spec["reader_seeds"] != older["reader_seeds"]
            or spec["epoch"] != older["epochs"] or spec["base_width"] != 8 or spec["nominal_wide_reference"] != 32
            or spec["logistic_c"] != bands["logistic_c"] or spec["site_ridge_penalty"] != bands["site_ridge_penalty"]):
        raise ValueError("offset protocol must match the retained training-only θ, α, and nominal reader sources")
    return spec, older


def exact_oof(record, raw, fit, held, task, width=8):
    """Verify that every fit margin came from the corresponding disjoint inner subset."""
    key = "baseline" if width == 8 else "baseline32"
    ordered = raw.loc[raw.component.eq(f"baseline{width}") & raw.task.eq(task)].copy()
    audit = record["calibration_readers"][key]
    seen, proofs = [], []
    reference_fields = rank.EVENT + ["split"]
    if len(audit) != len(fit) or len(held) != len(fit):
        raise ValueError("inner offset fold roster changed")
    for i, (train, check, evidence) in enumerate(zip(fit, held, audit, strict=True)):
        if (set(train.subject) & set(check.subject) or set(train.id) & set(check.id)
                or sorted(train.subject.unique()) != evidence["fit_people"][task]
                or sorted(check.subject.unique()) != evidence["held_people"][task]
                or DIGEST(train.id.to_numpy(dtype=str)) != evidence["fits"][task]
                or DIGEST(check.id.to_numpy(dtype=str)) != evidence["held"][task]
                or evidence["calibration_fold"] != i or evidence["physical_fit"] is not None):
            raise ValueError("OOF offset cannot use a different calibration fit or held person")
        selected = ordered.loc[ordered.calibration_fold.eq(i)]
        pd.testing.assert_frame_equal(selected[reference_fields].reset_index(drop=True),
                                      check[reference_fields].reset_index(drop=True))
        y = check.condition.eq(trainer.ordered.TASKS[task][1]).to_numpy(dtype=int)
        if (not np.isfinite(selected.logit_1).all() or not selected.logit_0.eq(0.).all()
                or set(selected.output) != {"fused"} or not np.array_equal(selected.truth, y)):
            raise ValueError("expected nominal R6 logit margins and condition identities")
        seen.append(selected[["id", "logit_1"]])
        proofs.append(dict(
            fold=i, train_people=evidence["fit_people"][task], held_people=evidence["held_people"][task],
            fit_events_sha256=evidence["fits"][task], held_events_sha256=evidence["held"][task],
            fit_events=len(train), held_events=len(check),
        ))
    checked = pd.concat(seen, ignore_index=True)
    if len(checked) != len(ordered) or checked.id.duplicated().any():
        raise ValueError("nested nominal offset coverage has repeated or uncovered events")
    return checked.set_index("id").logit_1, proofs


def physical_routes(runtime, bands, fit, spec):
    """Fit only site maps, sharing the proper θ map with its chronology-only control."""
    width = runtime.books[0][0].shape[-1]
    task_names = tuple(fit)
    maps = {name: EEGMarginOffset(width, task_names, architecture).to(runtime.device)
            for name, architecture in TREATMENTS.items()}
    penalty = spec["site_ridge_penalty"]
    for task, points in fit.items():
        i = points.index.to_numpy()
        codes = trainer.ordered.vectors(runtime.books, runtime.ids[i])
        physical = torch.as_tensor(bands[i], device=runtime.device)
        masses = torch.as_tensor(slots.weights(points), device=runtime.device, dtype=torch.float64)
        for name in ("theta", "alpha", "theta_target_shuffled"):
            adapter = maps[name]
            column = BAND_INDEX[adapter.band.architecture]
            observed = physical[..., column:column + 1]
            if name == "theta_target_shuffled":
                observed = slots.scramble_slots(observed, points.id)
            adapter.band.fit_task(task, codes, observed, masses, penalty=penalty)
    maps["theta_order_shuffled"].band.load_state_dict(maps["theta"].band.state_dict())
    return maps


def oof_features(runtime, bands, inner, spec):
    scores = {task: {name: [] for name in TREATMENTS} for task in inner}
    for index in range(spec["inner_folds"]):
        maps = physical_routes(runtime, bands, {task: splits[index][0] for task, splits in inner.items()}, spec)
        for task, parts in inner.items():
            checked = parts[index][1]
            words = runtime.ids[checked.index.to_numpy()]
            codes = trainer.ordered.vectors(runtime.books, words)
            for name, route in maps.items():
                values = route.coordinates(task, codes, words).cpu().numpy()
                frame = pd.DataFrame(values, index=checked.id)
                scores[task][name].append(frame)
    return {task: {name: pd.concat(parts, verify_integrity=True) for name, parts in methods.items()}
            for task, methods in scores.items()}


def fit_residuals(maps, features, offsets, outer, spec):
    provenance = {}
    for task, (fit, _) in outer.items():
        mass = slots.weights(fit, class_balanced=True)
        base = offsets[task].loc[fit.id].to_numpy()
        y = fit.condition.eq(trainer.ordered.TASKS[task][1]).astype(int)
        for name, route in maps.items():
            prepared = features[task][name].loc[fit.id].to_numpy()
            coeff, details = balanced_offset_fit(prepared, base, y, mass, spec["logistic_c"])
            route.set_coefficients(task, torch.as_tensor(coeff))
            provenance[f"{task}/{name}"] = details | dict(
                coefficients=int(coeff.size), coefficient_l2=float(np.linalg.norm(coeff)),
                nominal_margins_sha256=DIGEST(base), standardized_oof_sha256=DIGEST(prepared),
                outer_fit_events=len(fit), outer_fit_people=int(fit.groupby(trainer.full.PERSON).ngroups),
            )
    return provenance


def apply_held(maps, runtime, bands, outer, readers):
    all_scores, descriptors = [], []
    for task, (fit, held) in outer.items():
        f, h = fit.index.to_numpy(), held.index.to_numpy()
        hard = runtime.ids[h]
        codes = trainer.ordered.vectors(runtime.books, hard)
        base = readers[BASE][task].to(runtime.device)
        methods = {BASE: base, WIDE: readers[WIDE][task].to(runtime.device)}
        methods |= {name: route(task, codes, base, hard) for name, route in maps.items()}
        methods |= {name: maps["theta"](task, codes, base, hard, intervention=intervention)
                    for name, intervention in REPLAYS.items()}
        no_signal = maps["theta"](task, codes, base, hard, intervention="fit_mean")
        torch.testing.assert_close(no_signal, base, rtol=0, atol=0)
        for method, heads in methods.items():
            if method != WIDE:
                torch.testing.assert_close(heads[:, 1], base[:, 1], rtol=0, atol=0)
            predicted = heads.mean(dim=1).cpu()
            normal = methods[WIDE] if method == WIDE else base
            contribution = (heads - normal)[:, 0, 1].cpu().numpy()
            native = (normal[:, :, 1] - normal[:, :, 0]).mean(dim=1).cpu().numpy()
            expected_margin = native + contribution
            np.testing.assert_allclose(predicted[:, 1] - predicted[:, 0], expected_margin, atol=3e-7, rtol=4e-6)
            rows = rank.event_scores(held, task, method, predicted)
            all_scores.append(rows.drop(columns=["reader_margin", "rank_skip_margin"]).assign(
                ordinary_margin=native, eeg_residual_margin=contribution,
            ))
        forecasts = {TREATMENTS[method]: maps[method].band.describe(task, codes).cpu().numpy()
                     for method in ("theta", "alpha", "theta_target_shuffled")}
        descriptors.extend(dict(task=task, **row) for row in slots.descriptor_rows(
            bands[f], bands[h], fit, held, forecasts,
        ))
    return pd.concat(all_scores, ignore_index=True), pd.DataFrame(descriptors)


def binding(seed, fold, panel, config):
    folder = rank.OUT / f"seed_{seed}" / f"fold_{fold}"
    receipt = folder / "summary.json"
    record = trainer.decision.a5.read(receipt)
    source = folder / "calibration_oof.csv.gz"
    if (record["status"] != "completed" or record["seed"] != seed or record["fold"] != fold
            or record["width"] != config["base_width"] or record["scope"] != config["scope"]
            or record["tokenizer"] != panel[-1] or record["files"][source.name] != file_sha256(source)):
        raise ValueError("the retained R6 nominal logits fail lineage verification")
    path_bands = slots.OUT / "summary.json"
    bands_record = trainer.decision.a5.read(path_bands)
    if bands_record["parent"] != panel[-1] or bands_record["pilot"]:
        raise ValueError("the θ/α targets do not belong to the retained train D1")
    return record, pd.read_csv(source, dtype={"id": str, "subject": str}), {
        "reader_r6_receipt_sha256": file_sha256(receipt), "nominal_oof_sha256": file_sha256(source),
        "bands_receipt_sha256": file_sha256(path_bands), "config_sha256": file_sha256(CONFIG),
        "implementation_sha256": file_sha256(__file__),
        "deployment_class_sha256": file_sha256(ROOT / "src/foundation/four_stream_eeg_offset.py"),
        "eeg_slot_method_sha256": file_sha256(slots.__file__),
        "eeg_slot_class_sha256": file_sha256(ROOT / "src/foundation/four_stream_eeg_slots.py"),
        "nominal_replay_source_sha256": file_sha256(rank.__file__),
    }


@torch.inference_mode()
def run(spec, older, seed, fold, device, *, pilot):
    started = time.monotonic()
    if seed not in spec["reader_seeds"] or fold not in spec["outer_folds"]:
        raise ValueError("seed or fold outside the registered R8 scope")
    dest = (OUT / "pilot" if pilot else OUT) / f"seed_{seed}" / f"fold_{fold}"
    with owner_lock(dest):
        if (dest / "summary.json").exists():
            raise FileExistsError("completed R8 evidence is retained")
        panel, panel_proof = rank.load_training_panel()
        runtime = trainer.DevicePanel(panel, device)
        offsets_receipt, oof, signature = binding(seed, fold, panel, spec)
        bands, bands_sha = slots.load_training_bands(panel[0])
        if bands_sha != signature["bands_receipt_sha256"]:
            raise ValueError("training bands receipt changed while binding")
        outer = {task: parts[fold] for task, parts in rank.each_fold(panel[0], len(spec["outer_folds"])).items()}
        inner = {task: trainer.full.person_folds(fit, spec["inner_folds"]) for task, (fit, _) in outer.items()}
        offsets, provenance = {}, {}
        for task, pairs in inner.items():
            fit, check = map(list, zip(*pairs, strict=True))
            offsets[task], provenance[task] = exact_oof(offsets_receipt, oof, fit, check, task)
            exact_oof(offsets_receipt, oof, fit, check, task, width=32)
        features = oof_features(runtime, bands, inner, spec)
        maps = physical_routes(runtime, bands, {task: fit for task, (fit, _) in outer.items()}, spec)
        reader_proof, nominal = {}, {}
        for width, method, key in ((8, BASE, "baseline"), (32, WIDE, "baseline32")):
            nominal[method], _, proof = rank.outer_reader(panel, runtime, outer, fold, older, "baseline", width, seed)
            expected = offsets_receipt["outer_readers"][key]
            fields = ("arm", "fold", "checkpoint_sha256", "receipt_sha256", "draws")
            if any(proof[name] != expected[name] for name in fields):
                raise ValueError("outer nominal reader differs from the signed R6 role")
            reader_proof[method] = proof
        reports = fit_residuals(maps, features, offsets, outer, spec)

        payload = {name: {key: value.detach().cpu() for key, value in route.named_buffers()}
                   for name, route in maps.items()}
        checkpoint = dest / "eeg_margin_offset.pt"
        trainer.ordered.fixed.checkpoint(checkpoint, payload)
        restored = torch.load(checkpoint, weights_only=True, map_location=device)
        for name, buffers in restored.items():
            reference = dict(maps[name].named_buffers())
            if set(buffers) != set(reference):
                raise ValueError("saved R8 route is missing a site or regression buffer")
            for key, value in buffers.items():
                torch.testing.assert_close(reference[key], value, rtol=0, atol=0)
        initial, _ = apply_held(maps, runtime, bands, outer, nominal)
        # Rebuild the deployed module from the frozen buffers and architecture.
        width = runtime.books[0][0].shape[-1]
        deployed = {name: EEGMarginOffset(width, spec["tasks"], TREATMENTS[name]).to(device) for name in maps}
        for name, portable in deployed.items():
            for key, value in portable.named_buffers():
                value.copy_(restored[name][key])
        scores, measured = apply_held(deployed, runtime, bands, outer, nominal)
        pd.testing.assert_frame_equal(initial, scores, check_exact=True)
        files = {
            "predictions.csv.gz": scores,
            "people.csv": rank.metrics(scores),
            "measured_people.csv": measured,
        }
        for name, frame in files.items():
            trainer.full.csv_atomic(frame, dest / name)
        trainer.full.json_atomic(dest / "summary.json", dict(
            status="completed", seed=seed, fold=fold, pilot=pilot, scope=spec["scope"], signature=signature,
            experiment_id=spec["experiment_id"], tokenizer=panel[-1], panel=panel_proof,
            nominal=reader_proof, nested=provenance, objectives=reports, portable_exact_logits=True,
            elapsed_seconds=time.monotonic() - started, invocation=os.environ.get("INVOCATION_ID"),
            gpu=torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else str(device),
            peak_gpu_reserved_bytes=(torch.cuda.max_memory_reserved(device) if torch.device(device).type == "cuda" else None),
            files={name: file_sha256(dest / name) for name in (*files, checkpoint.name)},
        ))
    return dest


def summarize(spec):
    output = OUT / "evidence"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("completed R8 evidence summary is retained")
        people, measurements, receipts = [], [], {}
        for seed in spec["reader_seeds"]:
            for fold in spec["outer_folds"]:
                path = OUT / f"seed_{seed}" / f"fold_{fold}"
                record = trainer.decision.a5.read(path / "summary.json")
                if (record["status"] != "completed" or record["pilot"] or record["seed"] != seed or record["fold"] != fold
                        or record["scope"] != spec["scope"] or record["signature"]["config_sha256"] != file_sha256(CONFIG)
                        or any(file_sha256(path / name) != digest for name, digest in record["files"].items())):
                    raise ValueError("held R8 result or checkpoint changed")
                people.append(pd.read_csv(path / "people.csv").assign(seed=seed, fold=fold))
                measurements.append(pd.read_csv(path / "measured_people.csv").assign(seed=seed, fold=fold))
                receipts[str((path / "summary.json").relative_to(RUN))] = file_sha256(path / "summary.json")
        measured = pd.concat(measurements, ignore_index=True)
        frozen = rank.compare_summaries(pd.concat(people, ignore_index=True), COMPARE)
        frozen["measured_people.csv"] = measured
        frozen["measured_summary.csv"] = measured.groupby(
            ["task", "method", "band", "coordinate"], as_index=False,
        )[["nmse", "rmse_db", "bias_db"]].mean()
        for name, frame in frozen.items():
            trainer.full.csv_atomic(frame, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", experiment_id=spec["experiment_id"], scope=spec["scope"], sources=receipts,
            files={name: file_sha256(output / name) for name in frozen},
        ))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "fit", "summarize"))
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), action="append")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec, older = contract()
    if args.stage == "summarize":
        print(summarize(spec), flush=True)
    else:
        for fold in args.fold or ([0] if args.stage == "pilot" else spec["outer_folds"]):
            print(run(spec, older, args.seed, fold, args.device, pilot=args.stage == "pilot"), flush=True)


if __name__ == "__main__":
    main()
