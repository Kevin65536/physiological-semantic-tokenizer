"""Evaluate absolute and event-centered EEG theta/alpha readouts on training people only."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression

import score_four_stream_strong_oof as strong
from fit_four_stream_physical_readout import scramble_slots
from run_dual_component_tokenizer import owner_lock
from src.foundation.four_stream_eeg_slots import BAND_INDEX, EEGSlotReadout, change_slots
from src.utils.io import file_sha256, save_npz_atomic


ROOT, decision, targets = strong.ROOT, strong.decision, strong.targets
CONFIG = strong.CONFIG.with_name("four_stream_eeg_slots_diagnostic_v1.yaml")
OUT = targets.RUN / "eeg_slot_diagnostic"
RANKERS = ("eeg_theta_slots", "eeg_alpha_slots", "eeg_theta_target_shuffled")
FIT_CONDITIONS = ("ordered", "centered", "mean_only", "order_shuffled")
INTERVENTIONS = ("fit_mean", "replace_mean", "mean_only", "order_shuffled")


def contract():
    spec = yaml.safe_load(CONFIG.read_text())
    original, historical_path, historical = strong.contract()
    if (ROOT / spec["output"] != OUT or spec["scope"] != original["scope"] or spec["parent"] != "original"
            or spec["tasks"] != original["tasks"] or spec["folds"] != original["outer_folds"]
            or spec["shape"] != dict(sites=4, slots=15, seconds_per_slot=2)
            or spec["bands"] != dict(theta=[4, 8], alpha=[8, 13])
            or spec["raw_coordinates"] != [1, 2] or spec["site_ridge_penalty"] != targets.PENALTY
            or spec["logistic_c"] <= 0 or spec["bootstrap"]["replicates"] < 100):
        raise ValueError("EEG slots require the retained native training-only grid and spectral contract")
    return spec, historical_path, historical


def training_band_bank(retained_repo, spec, historical_path, historical, ledger, tokenizer):
    scope = ledger.split.eq("train") & ledger.task.isin(spec["tasks"])
    meta = ledger.loc[scope]
    parts, raw_receipts = [], {}
    for task in spec["tasks"]:
        rows = ledger.loc[ledger.task.eq(task)].reset_index(drop=True)
        num = strong.train_prefix(rows)
        raw, raw_receipts[task] = strong.raw_reference(
            retained_repo, historical, historical_path, task, rows, num, tokenizer,
        )
        data = raw[:, 0][..., spec["raw_coordinates"]]
        np.testing.assert_array_equal(rows.id.iloc[:num], meta.loc[meta.task.eq(task), "id"])
        parts.append((meta.index[meta.task.eq(task)].to_numpy(), data))
    order = np.argsort(np.concatenate([indices for indices, _ in parts]))
    bands = np.concatenate([values for _, values in parts])[order]
    if bands.shape != (len(meta), 4, 15, 2) or not np.isfinite(bands).all():
        raise ValueError("invalid retained measurement or paired support for slot fitting")
    if bands.dtype != np.float32:
        raise ValueError("retained native EEG descriptors changed storage precision")
    return meta.id.to_numpy(dtype=str), bands, raw_receipts


def load_training_bands(fit):
    """Load a physically pinned target for an admitted current-fold training slice."""
    if not fit.split.eq("train").all() or not fit.task.isin(targets.TASKS).all() or fit.id.duplicated().any():
        raise ValueError("slot band targets are available only for unique MA/WG train events")
    path = OUT / "summary.json"
    receipt = decision.a5.read(path)
    archive = OUT / "train_bands.npz"
    if receipt["status"] != "completed" or receipt["outputs"][archive.name] != file_sha256(archive):
        raise ValueError("training slot targets fail their archived checksum")
    with np.load(archive, allow_pickle=False) as data:
        events, observations = data["events"], data["absolute_db"]
    ids = pd.Index(events)
    offsets = ids.get_indexer(fit.id)
    if not ids.is_unique or (offsets < 0).any() or observations.shape != (len(events), 4, 15, 2):
        raise ValueError("physical band fit rows do not align with the sealed train-only diagnostic input")
    return observations[offsets], file_sha256(path)



@torch.no_grad()
def fit_eeg_slot_readout(readout, device_panel, original_panel, support, parent):
    """Fit task-specific absolute maps to the exact word grid before reader optimization."""
    if parent != "original" or set(support) != set(readout.tasks):
        raise ValueError("registered EEG slot reader fits use both tasks on the original D1 parent")
    ledger, original_words, _, _, identity = original_panel
    record = decision.a5.read(OUT / "summary.json")
    if record["pilot"] or record["parent"] != identity:
        raise ValueError("EEG slot target preparation uses a different original D1 tokenizer")
    column = BAND_INDEX[readout.architecture]
    penalty = contract()[0]["site_ridge_penalty"]
    provenance = {
        "band": ("theta_4_8", "alpha_8_13")[column], "architecture": readout.architecture,
        "target_receipt_sha256": file_sha256(OUT / "summary.json"),
        "site_ridge_penalty": penalty, "fixture": {}, "output_support": [4, 15, 1],
    }
    for task, fit in support.items():
        rows = fit.index.to_numpy()
        if not fit.task.eq(task).all() or not fit.id.equals(ledger.id.iloc[rows]):
            raise ValueError("slot target fit changes the task ledger event order")
        device = device_panel.device
        words = device_panel.ids[rows]
        np.testing.assert_array_equal(words.cpu().numpy(), original_words[rows])
        values, receipt = load_training_bands(fit)
        if receipt != provenance["target_receipt_sha256"]:
            raise ValueError("slot target receipt changed during fitting")
        measured = torch.as_tensor(values[..., column:column + 1], device=device)
        if readout.architecture == "eeg_theta_target_shuffled":
            measured = scramble_slots(measured, fit.id)
        codes = decision.ordered.vectors(device_panel.books, words)
        fit_weights = torch.as_tensor(weights(fit), device=device)
        readout.fit_task(task, codes, measured, fit_weights, penalty=penalty)
        state = readout.tasks[task]
        provenance["fixture"][task] = {
            "events": len(fit), "people": int(fit.groupby(decision.full.PERSON).ngroups),
            "fit_events_sha256": decision.a5.digest(fit.id.to_numpy(dtype=str)),
            "fit_hard_ids_sha256": decision.a5.digest(words.cpu().numpy()),
            "predicted_db_site_center": state.center.tolist(), "predicted_db_site_scale": state.scale.tolist(),
        }
    return provenance

def weights(meta, *, class_balanced=False):
    keys = [*decision.full.PERSON, "condition"] if class_balanced else decision.full.PERSON
    counts = meta.groupby(keys).id.transform("size").to_numpy()
    mass = 1. / counts
    return mass / mass.sum()


def slot_coordinates(value, kind):
    if kind == "absolute":
        return value
    if kind == "within_event_centered":
        return value - value.mean(axis=2, keepdims=True)
    return value.mean(axis=2, keepdims=True)


def site_mean_variance(values, mass):
    center = np.einsum("n,nstf->sf", mass / values.shape[2], values)
    variance = np.einsum("n,nstf->sf", mass / values.shape[2], (values - center[:, None]) ** 2)
    if not np.isfinite(variance).all() or np.any(variance <= 1e-12):
        raise ValueError("unexpected nonpositive site scale on the fit people")
    return center, variance


def descriptor_rows(fit_values, held_values, fit, held, predicted):
    rows = []
    mass = weights(fit)
    for coordinate in ("absolute", "within_event_centered", "event_mean"):
        observations, fit_coord = [slot_coordinates(value, coordinate) for value in (held_values, fit_values)]
        center, variance = site_mean_variance(fit_coord, mass)
        variants = {name: slot_coordinates(estimated, coordinate) for name, estimated in predicted.items()}
        variants["fit_mean"] = np.broadcast_to(center[:, None], observations.shape)
        for name, prediction in variants.items():
            column = BAND_INDEX[name] if name != "fit_mean" else None
            bands = ("theta", "alpha") if column is None else (("theta", "alpha")[column],)
            for offset, band in enumerate(bands):
                j = offset if column is None else column
                y = observations[..., j]
                yhat = prediction[..., j] if column is None else prediction[..., 0]
                error = yhat - y
                for person, indexes in held.groupby(decision.full.PERSON, sort=True).indices.items():
                    err = error[indexes]
                    rows.append(dict(
                        zip(decision.full.PERSON, person, strict=True), coordinate=coordinate, method=name,
                        band=band, events=len(indexes), nmse=float((err ** 2 / variance[None, :, None, j]).mean()),
                        rmse_db=float(np.sqrt((err ** 2).mean())), bias_db=float(err.mean()),
                    ))
    return rows


def logit_fit(train, people, labels, regularization):
    mass = weights(people, class_balanced=True)
    center, variance = site_mean_variance(train, mass)
    scale = variance ** 0.5
    target = pd.Categorical(people.condition, categories=labels).codes.astype(np.int64)
    normalized = ((train - center[:, None]) / scale[:, None]).reshape(len(train), -1)
    clf = LogisticRegression(C=regularization, solver="lbfgs", max_iter=400).fit(
        normalized, target, sample_weight=mass * len(train),
    )
    if np.any(clf.n_iter_ >= clf.max_iter):
        raise ValueError("the predeclared logistic fit failed to converge")
    return clf, center, scale


def evaluate_logits(fitted, value):
    classifier, center, scale = fitted
    query = ((value - center[:, None]) / scale[:, None]).reshape(len(value), -1)
    margin = classifier.decision_function(query)
    return torch.from_numpy(np.column_stack((-0.5 * margin, 0.5 * margin)))


def class_rows(fit, held, representations, fit_words, held_words, regularization, task):
    rows = []
    labels = decision.ordered.TASKS[task]
    for source, (x, test) in representations.items():
        def transformed(array, kind, words, center=None):
            return change_slots(torch.as_tensor(array), kind=kind, words=words, center=center).numpy()

        for kind in FIT_CONDITIONS:
            train_array = transformed(x, kind, fit_words)
            fitted = logit_fit(train_array, fit, labels, regularization)
            logits = evaluate_logits(fitted, transformed(test, kind, held_words))
            rows.extend(dict(source=source, condition=kind, model="fit", **row)
                        for row in decision.full.curve_person_rows(logits, held, labels))
            if kind == "ordered":
                for change in INTERVENTIONS:
                    center = torch.as_tensor(fitted[1], dtype=torch.as_tensor(test).dtype)
                    prediction = evaluate_logits(fitted, transformed(test, change, held_words, center))
                    rows.extend(dict(source=source, condition=change, model="replay", **row)
                                for row in decision.full.curve_person_rows(prediction, held, labels))
    return rows


@torch.inference_mode()
def fold_check(task, hard, codebooks, measurements, fold, fit, held, spec, device):
    train, test = fit.index.to_numpy(), held.index.to_numpy()
    words = torch.as_tensor(hard.astype(np.int64), device=device)
    vectors = [book.to(device)[words[:, j]] for j, book in enumerate(codebooks[:2])]
    fit_pairs, held_pairs = ([code[indices] for code in vectors] for indices in (train, test))
    fit_target = torch.from_numpy(measurements[train]).to(device)
    mass = torch.as_tensor(weights(fit), device=device)
    measured = {f"measured_{name}": (measurements[train, ..., j:j + 1], measurements[test, ..., j:j + 1])
                for j, name in enumerate(("theta", "alpha"))}
    estimates = {}
    for method in RANKERS:
        j = BAND_INDEX[method]
        data = fit_target[..., j:j + 1]
        if method == "eeg_theta_target_shuffled":
            data = scramble_slots(data, fit.id)
        reader = EEGSlotReadout(vectors[0].shape[-1], (task,), method).to(device)
        reader.fit_task(task, [fit_pairs], data, mass, penalty=spec["site_ridge_penalty"])
        estimates[method] = tuple(reader.describe(task, [pair]).cpu().numpy() for pair in (fit_pairs, held_pairs))
    descriptor = descriptor_rows(measurements[train], measurements[test], fit, held,
                                 {key: values[1] for key, values in estimates.items()})
    task_evidence = class_rows(fit, held, {**measured, **estimates}, words[train].cpu(), words[test].cpu(),
                               spec["logistic_c"], task)
    return (pd.DataFrame(descriptor).assign(fold=fold, task=task),
            pd.DataFrame(task_evidence).assign(fold=fold, task=task))


def summarize_people(people, spec):
    groups = ["task", "source", "condition", "model"]
    main = people.groupby(groups, as_index=False).agg(
        ba=("ba", "mean"), nll=("nll", "mean"), macro_f1=("macro_f1", "mean"),
        people=("subject", "size"), events=("events", "sum"),
    )
    paired = []
    rng = np.random.default_rng(spec["bootstrap"]["seed"])
    num = spec["bootstrap"]["replicates"]
    candidate = ("eeg_theta_slots", "ordered", "fit")
    comparisons = [("eeg_alpha_slots", "ordered", "fit"), ("eeg_theta_target_shuffled", "ordered", "fit"),
                   ("eeg_theta_slots", "mean_only", "fit"), ("eeg_theta_slots", "order_shuffled", "fit"),
                   ("measured_theta", "ordered", "fit")]
    comparisons.extend((candidate[0], kind, "replay") for kind in INTERVENTIONS)
    for task in targets.TASKS:
        scope = people.loc[people.task.eq(task)]
        values = scope.pivot(index=[*decision.full.PERSON, "fold"], columns=["source", "condition", "model"],
                             values=["ba", "nll", "macro_f1", "events"])
        if not np.isfinite(values.to_numpy()).all() or not values["events"].nunique(axis=1).eq(1).all():
            raise ValueError("slot diagnostic changed paired people or event support")
        draws = rng.integers(len(values), size=(num, len(values)))
        for comparison in comparisons:
            for metric in ("ba", "nll", "macro_f1"):
                a, b = values[(metric, *candidate)], values[(metric, *comparison)]
                delta = (b - a if metric == "nll" else a - b).to_numpy()
                lo, hi = np.quantile(delta[draws].mean(axis=1), (0.025, 0.975))
                paired.append(dict(
                    task=task, compare="/".join(comparison), metric=metric, benefit=float(delta.mean()),
                    low=float(lo), high=float(hi), improved=int((delta > 0).sum()), people=len(delta),
                ))
    return main, pd.DataFrame(paired)



def restore_train_bands(retained_repo, output=OUT):
    """Restore missing fit-only descriptor bytes from the unchanged retained raw owner."""
    spec, historical_path, historical = contract()
    archive = output / "train_bands.npz"
    with owner_lock(output):
        record = decision.a5.read(output / "summary.json")
        if record["status"] != "completed" or record["pilot"] or record["scope"] != spec["scope"]:
            raise ValueError("a completed non-pilot EEG slot diagnostic is required")
        checksum = record["outputs"][archive.name]
        if archive.is_file():
            if file_sha256(archive) != checksum:
                raise ValueError("retained slot bank contents changed")
            return checksum
        ledger = strong.FIXED.ledger()
        parent, _, _, lineages, target_source = strong.d1_assets(ledger)
        keys = ("parent", "hard_id_sources", "input_targets_receipt_sha256")
        if (parent, lineages, target_source) != tuple(record[key] for key in keys):
            raise ValueError("the retained slot bank input cohort or tokenizer changed")
        ids, bands, raw = training_band_bank(retained_repo, spec, historical_path, historical, ledger, parent)
        if raw != record["raw"]:
            raise ValueError("the immutable measured spectral source changed")
        targets._restore_sidecar(archive, checksum, dict(events=ids, absolute_db=bands))
        return checksum

def run(retained_repo, device, *, pilot=False):
    start = time.monotonic()
    spec, historical_path, historical = contract()
    output = OUT.with_name(OUT.name + "_pilot") if pilot else OUT
    with owner_lock(output):
        if (output / "summary.json").is_file():
            raise FileExistsError("the completed EEG slot diagnostic is retained")
        ledger = strong.FIXED.ledger()
        tokenizer, books, words, lineages, targets_receipt = strong.d1_assets(ledger)
        events, measurements, raw = training_band_bank(retained_repo, spec, historical_path, historical, ledger, tokenizer)
        bank = pd.Index(events)
        descriptor_parts, score_parts = [], []
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for task in spec["tasks"]:
            meta = ledger.loc[ledger.split.eq("train") & ledger.task.eq(task)].reset_index(drop=True)
            offsets = bank.get_indexer(meta.id)
            np.testing.assert_array_equal(events[offsets], meta.id)
            for fold, (fit, held) in enumerate(decision.full.person_folds(meta, 3)):
                desc, scores = fold_check(task, words[task], books, measurements[offsets],
                                          fold, fit, held, spec, device)
                descriptor_parts.append(desc)
                score_parts.append(scores)
                print(f"{task} fold {fold}: {len(fit)} fit and {len(held)} held events", flush=True)
                if pilot:
                    break
        descriptors = pd.concat(descriptor_parts, ignore_index=True)
        classifier = pd.concat(score_parts, ignore_index=True)
        desc_groups = ["task", "coordinate", "band", "method"]
        summary_desc = descriptors.groupby(desc_groups, as_index=False).agg(
            nmse=("nmse", "mean"), rmse_db=("rmse_db", "mean"), bias_db=("bias_db", "mean"),
            events=("events", "sum"), people=("subject", "size"),
        )
        summary_task, contrasts = summarize_people(classifier, spec)
        tables = {"descriptor_people.csv": descriptors, "descriptor_summary.csv": summary_desc,
                  "classifier_people.csv": classifier, "classifier_summary.csv": summary_task,
                  "classifier_contrasts.csv": contrasts}
        for name, frame in tables.items():
            decision.full.csv_atomic(frame, output / name)
        archive = output / "train_bands.npz"
        save_npz_atomic(archive, events=events, absolute_db=measurements)
        receipt = dict(
            status="completed", pilot=pilot, experiment_id=spec["experiment_id"], scope=spec["scope"],
            parent=tokenizer, hard_id_sources=lineages, input_targets_receipt_sha256=targets_receipt,
            raw=raw, config_sha256=file_sha256(CONFIG), code_sha256=file_sha256(__file__),
            outputs={name: file_sha256(output / name) for name in (*tables, archive.name)},
            descriptor_endpoint="Held per-person NMSE normalized by site variance on fit people in the scored coordinate; equal person weights.",
            classification_endpoint="Per-person balanced accuracy and class-balanced NLL; paired interval across held people, no multiplicity correction.",
            analysis=spec["classification"],
            examples=dict(sites=4, slots=15, events=len(events), bands=["theta", "alpha"]),
            resources=dict(seconds=time.monotonic()-start, threads=torch.get_num_threads(), device=str(device),
                           gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else None,
                           invocation=os.environ.get("INVOCATION_ID")),
        )
        decision.full.json_atomic(output / "summary.json", receipt)
        print(summary_task.loc[summary_task.model.eq("fit")].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retained-repo", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--restore-train-bands", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    retained = args.retained_repo.resolve(strict=True)
    if args.restore_train_bands:
        print(f"restored {restore_train_bands(retained)}")
    else:
        run(retained, args.device, pilot=args.pilot)
