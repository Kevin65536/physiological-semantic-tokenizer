"""Probe short-time dynamics in actual reader inputs, grouped by fit and held people."""

import argparse
from pathlib import Path
import os
import time

import numpy as np
import pandas as pd
import torch

from run_dual_component_tokenizer import owner_lock
from four_stream_dynamics_panel import load_panel
from score_four_stream_dynamics_targets import (
    ALPHA, DESCRIPTIONS, FEATURES, PENALTY, RUN, TARGETS, TASKS,
    _restore_sidecar, fit_scale, load_targets, ridge_prediction,
)
import train_four_stream_dynamics as trainer
from src.data.four_stream_units import hb_native_scale
from src.utils.io import file_sha256, save_npz_atomic


decision = trainer.decision
PROBES = RUN / "dynamic_probes"
PERSON = decision.full.PERSON
MODAL_FEATURES = (slice(0, 1), slice(1, 3))


def graft_targets(base, original, changed, folder, split, local_export):
    """Replace only decoded EEG alpha using the actual local hard-ID replay."""
    from train_four_stream_local_dynamics import panel_rows, restored_archive

    rows = panel_rows(changed[0], split)
    if not np.array_equal(rows, panel_rows(original[0], split)):
        raise ValueError("local emit changes the public task ledger")
    prior, replay = original[0].iloc[rows], changed[0].iloc[rows]
    pd.testing.assert_frame_equal(prior, replay)
    result = load_targets(base, original, rows)
    receipt, values = restored_archive(local_export, split)
    ids = values["ids"]
    digest = decision.a5.digest
    identity = changed[-1]
    local_receipt = local_export / f"{split}.json"
    if (receipt["origin"] != original[-1] or receipt["tokenizer_sha256"] != identity["tokenizer_sha256"]
            or receipt["dictionaries"] != identity["dictionaries"]
            or receipt["Hb_model_state_sha256"] != identity["Hb_model_state_sha256"]):
        raise ValueError("local waveform audit lineage differs from the supplied reader panel")
    np.testing.assert_array_equal(values["events"], result["events"])
    np.testing.assert_array_equal(ids, changed[1][rows])
    np.testing.assert_array_equal(ids[:, 2:], original[1][rows, 2:])
    np.testing.assert_allclose(result["measured"][..., 0], values["alpha_measured"], rtol=0, atol=2e-5)
    result["decoded_native"][..., 0] = values["alpha_native"]
    result["decoded_code"][..., 0] = values["alpha_code"]
    signature = {
        "schema": "four_stream_dynamics_targets_v1", "tokenizer": identity,
        "split": split, "tasks": list(TASKS), "pilot": False, "events_sha256": digest(result["events"]),
        "hard_ids_sha256": digest(ids), "local_export_receipt_sha256": file_sha256(local_receipt),
        "base_targets_receipt_sha256": file_sha256(base / split / "summary.json"),
        "graft_implementation_sha256": file_sha256(__file__),
    }
    dest = folder / split
    with owner_lock(dest):
        path = dest / "summary.json"
        targets = dest / "targets.npz"
        if path.exists():
            prior = decision.a5.read(path)
            check = dict(signature, graft_implementation_sha256=prior["identity"]["graft_implementation_sha256"])
            if prior["identity"] != check or prior["status"] != "completed":
                raise ValueError("local dynamics receipt changed")
            if targets.is_file():
                if prior["targets_sha256"] != file_sha256(targets):
                    raise ValueError("retained local dynamics bytes changed")
            else:
                _restore_sidecar(targets, prior["targets_sha256"], result)
            return prior
        save_npz_atomic(targets, **result)
        summary = dict(status="completed", complete_support=True, identity=signature,
                       targets_sha256=file_sha256(targets), features=DESCRIPTIONS,
                       events_by_task=replay.task.value_counts().sort_index().to_dict())
        decision.full.json_atomic(path, summary)
        return summary


@torch.inference_mode()
def collect_features(model, device_panel, task, rows, batch):
    """Capture each context tensor before the task projection and each actual head input."""
    features = {key: [[], []] for key in ("hard_id", "context", "projected")}
    task_model = model.tasks[task] if model is not None else None
    logits, auxiliary = [], []
    context = []

    def capture(_module, args):
        context.append(args[0])

    hooks = ([head.register_forward_pre_hook(capture) for head in task_model.project]
             if task_model is not None else [])
    try:
        for start in range(0, len(rows), batch):
            selected = rows[start:start + batch]
            words = device_panel.ids[selected]
            for mod, books in enumerate(device_panel.books):
                ids = words[:, 2 * mod:2 * mod + 2]
                features["hard_id"][mod].append(torch.cat(
                    [book[ids[:, branch]] for branch, book in enumerate(books)], dim=-1).cpu())
            if task_model is None:
                continue
            scores, projected = device_panel.scores(model, task, selected, return_projections=True)
            logits.append(scores.cpu())
            if len(context) != 4:
                raise ValueError("expected four actual inputs to task projections")
            for mod, values in enumerate(projected):
                features["context"][mod].append(torch.cat(context[2 * mod:2 * mod + 2], dim=-1).cpu())
                features["projected"][mod].append(values.cpu())
            context.clear()
            if model.dynamic is not None:
                auxiliary.append(torch.cat([head(values) for head, values in zip(
                    model.dynamic, projected, strict=True)], dim=-1).cpu())
    finally:
        for handle in hooks:
            handle.remove()
    result = {
        key: tuple(torch.cat(modal) for modal in sets)
        for key, sets in features.items() if sets[0]
    }
    return result, torch.cat(logits) if logits else None, torch.cat(auxiliary) if auxiliary else None


def fit_code_affine(decoded, actual, fit_events, query, *, center_slots):
    """Simple hard-only linear calibration, no scale from scored people."""
    predictions = []
    for feature in range(actual.shape[-1]):
        column = slice(feature, feature + 1)
        predictions.append(ridge_prediction(
            decoded[..., column], actual[..., column], query[..., column], fit_events, center_slots=center_slots,
        ))
    return torch.cat(predictions, dim=-1)


def probe_predictions(values, features, fit_events, auxiliary=None, task_scale=None, *, ridge_device="cuda"):
    n = len(fit_events)
    measured = torch.from_numpy(values["measured"])
    decoded = torch.from_numpy(values["decoded_code"])
    targets = {"measured": measured, "decoded_code": decoded}
    predictions = {
        name: {"flat": torch.zeros_like(actual[n:])}
        for name, actual in targets.items()
    }
    native = torch.from_numpy(values["decoded_native"])
    predictions["measured"]["direct_decode_native"] = native[n:]
    predictions["measured"]["code_only_calibrated"] = torch.cat(
        [fit_code_affine(decoded[:n, ..., part], measured[:n, ..., part], fit_events,
                         decoded[n:, ..., part], center_slots=(mod == 0))
         for mod, part in enumerate(MODAL_FEATURES)], dim=-1)
    for stage, modality in features.items():
        by_mod = []
        for mod, (vectors, part) in enumerate(zip(modality, MODAL_FEATURES, strict=True)):
            paired_targets = torch.cat([actual[:n, ..., part] for actual in targets.values()], dim=-1)
            vectors = vectors.to(ridge_device)
            predicted = ridge_prediction(vectors[:n], paired_targets, vectors[n:], fit_events, center_slots=(mod == 0))
            by_mod.append(predicted.cpu().chunk(len(targets), dim=-1))
        for position, name in enumerate(targets):
            predictions[name][stage + "_ridge"] = torch.cat([data[position] for data in by_mod], dim=-1)
    if auxiliary is not None:
        scaling = torch.as_tensor(task_scale, dtype=auxiliary.dtype)[None, :, None]
        torch.testing.assert_close(scaling.squeeze(0).squeeze(1).double(), fit_scale(measured[:n], fit_events),
                                   rtol=2e-6, atol=1e-10)
        predictions["measured"]["learned_auxiliary"] = auxiliary[n:] * scaling
    return targets, predictions


def people_scores(fit_events, held, values, predictions):
    output = []
    for target, actual in values.items():
        n = len(fit_events)
        scale = fit_scale(actual[:n], fit_events)[None, :, None]
        target_held = actual[n:].double()
        for method, predicted in predictions[target].items():
            if predicted.shape != target_held.shape or not torch.isfinite(predicted).all():
                raise ValueError("invalid held dynamics prediction or sample support")
            pairs = held.groupby(PERSON, sort=True).indices.items()
            for person, index in pairs:
                reference, estimate = target_held[index], predicted[index].double()
                error = estimate - reference
                normalized = (error / scale).square().mean((0, 1, 2))
                raw_rmse = error.square().mean((0, 1, 2)).sqrt()
                r_true, r_estimate = reference / scale, estimate / scale
                # Center across scored coordinates to report Pearson, independently of native units.
                r_true, r_estimate = [value - value.mean((0, 1, 2)) for value in (r_true, r_estimate)]
                denominator = r_true.square().sum((0, 1, 2)).sqrt() * r_estimate.square().sum((0, 1, 2)).sqrt()
                corr = (r_true * r_estimate).sum((0, 1, 2)) / denominator
                for j, name in enumerate(FEATURES):
                    output.append(dict(zip(PERSON, person, strict=True), target=target, method=method,
                                       feature=name, events=len(index), sites=4, slots=15, nmse=float(normalized[j]),
                                       rmse=float(raw_rmse[j]), pearson=float(corr[j]) if denominator[j] > 0 else None,
                                       status="scored" if denominator[j] > 0 else "degenerate_correlation"))
    return output


def verify_logits(folder, task, held, logits, epoch):
    original = pd.read_csv(folder / "predictions.csv")
    points = original.loc[original.epoch.eq(epoch) & original.task.eq(task)]
    replay = pd.concat(list(decision.prediction_rows(logits, held, task)), ignore_index=True)
    columns = ["id", "output", "prediction"]
    np.testing.assert_array_equal(replay[columns].to_numpy(), points[columns].to_numpy())
    fields = [column for column in replay if column.startswith("logit_")]
    error = np.abs(replay[fields].to_numpy() - points[fields].to_numpy()).max()
    if error > 2e-5:
        raise ValueError(f"projection replay changes retained fitted logits (max deviation {error})")
    return float(error)


def score(parent, arm, seed, fold, *, device, batch, epoch, tag="", local_tokenizer=None):
    started = time.monotonic()
    scope = "validation" if fold is None else "train"
    targets = TARGETS / parent
    original = load_panel(parent)
    stage = "references" if arm is None else arm if not tag else f"{arm}-{tag}"
    folder = PROBES / parent / stage / f"seed_{seed}" / ("complete" if fold is None else f"fold_{fold}")
    if arm is None:
        if local_tokenizer is not None or epoch is not None:
            raise ValueError("reference-only probe uses fixed original hard IDs")
        model, panel, state, fit_receipt = None, original, None, None
    else:
        model, panel, state, fit_receipt = trainer.load_fit(parent, arm, seed, fold, device=device, epoch=epoch,
                                                            local_tokenizer=local_tokenizer, tag=tag)
        epoch = state["epoch"]
        folder = folder / f"epoch_{epoch}"
    if local_tokenizer is not None:
        adapted = TARGETS / parent / f"local_{tag}" / ("complete" if fold is None else f"fold_{fold}")
        for split in sorted({"train", scope}):
            graft_targets(targets, original, panel, adapted, split, local_tokenizer)
        targets = adapted
    ledger = panel[0]
    fit, held = trainer.split(ledger, fold)
    digest = decision.a5.digest
    identity = {
        "parent": parent, "arm": stage, "seed": seed, "fold": fold,
        "scope": "development" if fold is None else "held_training_person",
        "tokenizer": panel[-1], "reader_epoch": epoch,
        "checkpoint_sha256": None if arm is None else fit_receipt["files"][f"model_epoch_{epoch}.pt"],
        "target_receipts": {split: file_sha256(targets / split / "summary.json") for split in sorted({"train", scope})},
        "fit_events": {task: digest(events.id.to_numpy(dtype=str)) for task, events in fit.items()},
        "held_events": {task: digest(events.id.to_numpy(dtype=str)) for task, events in held.items()},
        "implementation_sha256": file_sha256(__file__),
        "fit_target_source_sha256": file_sha256(Path(__file__).with_name("score_four_stream_dynamics_targets.py")),
    }
    with owner_lock(folder):
        terminal = folder / "summary.json"
        if terminal.exists():
            previous = decision.a5.read(terminal)
            # Preserve the producing source hashes when verifying an immutable completed replay.
            provenance = ("implementation_sha256", "fit_target_source_sha256")
            check = dict(identity, **{key: previous["identity"][key] for key in provenance})
            if previous["identity"] != check or any(
                file_sha256(folder / name) != digest for name, digest in previous["outputs"].items()
            ):
                raise ValueError("completed dynamics probe no longer matches the frozen protocol")
            return previous
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        data = trainer.DevicePanel(panel, device)
        records, logit_error = [], {}
        for task in TASKS:
            fit_events, held_events = fit[task], held[task]
            rows = np.concatenate([fit_events.index, held_events.index])
            target_values = load_targets(targets, panel, rows)
            features, logits, auxiliary = collect_features(model, data, task, rows, batch)
            if model is not None:
                trainer_folder = trainer.fit_directory(parent, arm, seed, fold, tag=tag)
                logit_error[task] = verify_logits(trainer_folder, task, held_events, logits[len(fit_events):], epoch)
            aux_scale = None if auxiliary is None else fit_receipt["fit_scales"][task]
            if auxiliary is not None and fit_receipt["identity"]["design"]["pairing"] != "matched":
                raise ValueError("learned-auxiliary probe expects the matched supervised fit scale")
            actual, predicted = probe_predictions(target_values, features, fit_events, auxiliary, aux_scale,
                                                  ridge_device=device)
            records.extend(dict(task=task, **row) for row in people_scores(fit_events, held_events, actual, predicted))
        people = pd.DataFrame(records)
        gains = decision.a5.read(decision.ordered.fixed.PANEL_DIR / "panel.json")["gains"]
        for task in TASKS:
            measured_hb = people.task.eq(task) & people.target.eq("measured") & people.feature.isin(FEATURES[1:])
            people.loc[measured_hb, "rmse"] = hb_native_scale(people.loc[measured_hb, "rmse"], gains[task])
        means = people.groupby(["task", "target", "feature", "method"], sort=True).agg(
            nmse=("nmse", "mean"), pearson=("pearson", "mean"), people=("subject", "size"), events=("events", "sum"),
        ).reset_index()
        decision.full.csv_atomic(people, folder / "people.csv")
        decision.full.csv_atomic(means, folder / "means.csv")
        summary = {
            "status": "completed", "identity": identity, "fit_ridge_penalty": PENALTY, "alpha": ALPHA,
            "endpoint": "Within-person, mean over events, sites and slots of target-standardized squared error.",
            "target_scale": "RMS relative to zero dynamics, calculated over fit people with equal weight per person and site/feature.",
            "native_hb_rmse": True,
            "ridge": "Site-specific fit-person-only ridge on both branch vectors; centered within window for EEG.",
            "logit_replay_max_abs_difference": logit_error,
            "outputs": {name: file_sha256(folder / name) for name in ("people.csv", "means.csv")},
            "seconds": time.monotonic() - started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else None,
            "invocation": os.environ.get("INVOCATION_ID"),
        }
        decision.full.json_atomic(terminal, summary)
        return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", default="original", choices=("original", "independent"))
    p.add_argument("--arm")
    p.add_argument("--epoch", type=int)
    p.add_argument("--fold", nargs="+", choices=("0", "1", "2", "complete"), default=["0", "1", "2"])
    p.add_argument("--seed", type=int, default=1201)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tag", default="")
    p.add_argument("--local-tokenizer", type=Path)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    for value in args.fold:
        fold = None if value == "complete" else int(value)
        receipt = score(args.parent, args.arm, args.seed, fold, device=args.device, batch=args.batch,
                        epoch=args.epoch, tag=args.tag, local_tokenizer=args.local_tokenizer)
        print(f"{args.parent}/{args.arm or 'references'}/{value} {receipt['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
