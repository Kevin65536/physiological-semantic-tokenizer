"""Compare matched measured attributes across the frozen four-stream stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.model_selection import GroupKFold
import torch
import yaml

import evaluate_four_stream_tasks as previous
from score_four_stream_attribute_readout import NAMES
import train_fixed_span_reader as training
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = previous.ROOT
CONFIG = previous.CONFIG.with_name("four_stream_attribute_bridge_v2.yaml")
TASKS = ("mental_arithmetic", "wg")
BRANCHES = {"S": slice(0, 1), "O": slice(1, 2), "SO": slice(0, 2)}
MODALITIES = ("EEG", "Hb")


def validate(contract):
    previous.check()
    run = previous.OUT.parent.with_name("20261201_v2")
    if (
        contract["scope"] != previous.CFG["scope"]
        or contract["tensor"] != previous.CFG["tensor"]
        or contract["parent_seed"] != previous.CFG["parent_seed"]
        or set(contract["readers"]) != set(TASKS)
        or (ROOT / contract["input"]).resolve() != run / "readout"
        or (ROOT / contract["output"]).resolve() != run / "attribute_bridge"
    ):
        raise ValueError("attribute bridge requires the registered public v2 panel")
    settings = contract["readout"]
    if (
        settings["random_dimensions"] != previous.READOUT["coordinates_per_branch"]
        or settings["projection_seed"] != previous.CFG["projection_seed"]
        or settings["person_folds"] != previous.READOUT["person_folds"]
        or settings["pca_dimensions"] != [16, 32]
        or settings["ridge"] != [0.001, 0.01, 0.1, 1]
        or settings["practical_nmse_difference"] != 0.02
        or any(len(set(readers)) != 4 for readers in contract["readers"].values())
    ):
        raise ValueError("attribute bridge comparison grid changed")


def split_folds(meta, n_folds):
    people = meta.subject.to_numpy()
    train = np.flatnonzero(meta.split.eq("train"))
    dev = np.flatnonzero(meta.split.eq("validation"))
    if not len(train) or not len(dev) or len(train) + len(dev) != len(meta):
        raise ValueError("missing or unsupported partition")
    cv = GroupKFold(n_folds)
    folds = [(train[a], train[b]) for a, b in cv.split(train, groups=people[train])]
    if any(set(people[a]) & set(people[b]) for a, b in [*folds, (train, dev)]):
        raise ValueError("fit and score subjects overlap")
    return train, dev, folds


def center_scale(fitting, scoring):
    center = fitting.mean(axis=0)
    scale = fitting.std(axis=0)
    scale[scale < 1e-10] = 1
    return (fitting - center) / scale, (scoring - center) / scale


def branch_views(x, fit, score, modality, settings):
    """Fit a shared coordinate map across the fitting sites and slots in each stream."""
    result = {}
    widths = settings["pca_dimensions"]
    for branch in range(2):
        values = x[:, branch]
        fitting = values[fit].reshape(-1, values.shape[-1]).astype(np.float64)
        scoring = values[score].reshape(-1, values.shape[-1]).astype(np.float64)
        # Match the retained four-coordinate projection before fitting the scaler.
        rng = np.random.default_rng(settings["projection_seed"] + 2 * modality + branch)
        basis, _ = np.linalg.qr(rng.standard_normal((values.shape[-1], settings["random_dimensions"])))
        basis = basis.astype(np.float32)
        random = center_scale(fitting @ basis, scoring @ basis)
        full = center_scale(fitting, scoring)
        dimensions = max(widths)
        _, vectors = eigh(full[0].T @ full[0], subset_by_index=(values.shape[-1] - dimensions, values.shape[-1] - 1))
        pca = center_scale(full[0] @ vectors[:, ::-1], full[1] @ vectors[:, ::-1])
        designs = dict(random_4=random, full=full)
        designs.update({f"pca_{width}": tuple(array[:, :width] for array in pca) for width in widths})
        for view, pair in designs.items():
            result.setdefault(view, []).append(pair)
    return result


def ridge_paths(designs, target, fit, score, ridge):
    """Solve the same per-coordinate penalty on matching target samples."""
    prediction_shape = target[score].shape
    fitting = target[fit].reshape(-1, target.shape[-1]).astype(np.float64)
    center = fitting.mean(axis=0)
    for view, pairs in designs.items():
        for branch, subset in BRANCHES.items():
            z, q = [np.column_stack(parts) for parts in zip(*pairs[subset], strict=True)]
            gram = z.T @ z / len(z)
            values, vectors = eigh(gram)
            rhs = vectors.T @ (z.T @ (fitting - center) / len(z))
            projected = q @ vectors
            for alpha in ridge:
                prediction = projected @ (rhs / (values.clip(0)[:, None] + alpha)) + center
                yield (branch, view, alpha), prediction.reshape(prediction_shape)


def target_scale(target, fit):
    scale = target[fit].std(axis=(0, 1, 2), dtype=np.float64)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("non-finite or constant measured training attribute")
    return scale


def training_selection(x, target, people, folds, modality, settings):
    losses = {}
    for fit, held in folds:
        sd = target_scale(target, fit)
        views = branch_views(x, fit, held, modality, settings)
        for key, prediction in ridge_paths(views, target, fit, held, settings["ridge"]):
            per_event = (((prediction - target[held]) / sd) ** 2).mean(axis=(1, 2, 3))
            losses.setdefault(key, []).extend(
                per_event[people[held] == person].mean() for person in np.unique(people[held])
            )
    ordered = {key: float(np.mean(value)) for key, value in losses.items()}
    return ordered, {
        branch: min((key for key in ordered if key[0] == branch), key=ordered.get)
        for branch in BRANCHES
    }


def measure(person, prediction, target, scale, site_names):
    rows = []
    for subject in np.unique(person):
        loc = person == subject
        for site, name in [(slice(None), "all"), *enumerate(site_names)]:
            truth = target[loc, site].reshape(-1, target.shape[-1])
            estimate = prediction[loc, site].reshape(truth.shape)
            error = estimate - truth
            mse = (error ** 2).mean(axis=0)
            tc = truth - truth.mean(axis=0)
            pc = estimate - estimate.mean(axis=0)
            den = np.sqrt((tc ** 2).sum(axis=0) * (pc ** 2).sum(axis=0))
            corr = np.divide((tc * pc).sum(axis=0), den, out=np.full(len(den), np.nan), where=den > 1e-20)
            rows.extend(
                dict(person=subject, site=name, attribute_index=attribute, n_events=int(loc.sum()),
                     n_slots=len(truth), status="scored", nmse=nmse, rmse=rmse, bias=bias, pearson_r=r)
                for attribute, (nmse, rmse, bias, r) in
                enumerate(zip(mse / scale ** 2, np.sqrt(mse), error.mean(axis=0), corr, strict=True))
            )
    return pd.DataFrame(rows)


def units(task, modality):
    if modality == 0:
        return ["dB re 1 µV²"] * 5 + ["log µV²", "log µV²", "log µV"]
    hb = "relative Hb" if task == "mental_arithmetic" else "µM"
    return [hb] * 4 + [hb + "/s"] * 2 + [hb] * 2


def paired_deltas(people, readers, threshold):
    overall = people.loc[people.site.eq("all") & people.selected]
    key = ["person", "modality", "attribute", "branches"]
    effects = []
    pairs = [
        ("id", "latent"), *[(reader, "id") for reader in readers],
        *zip(readers[:2], readers[2:], strict=True),
    ]
    for later, earlier in pairs:
        a = overall.loc[overall.method.eq(later), key + ["nmse"]]
        b = overall.loc[overall.method.eq(earlier), key + ["nmse"]]
        difference = a.merge(b, on=key, how="outer", validate="one_to_one", suffixes=("_later", "_earlier"))
        if difference.isna().any(axis=None):
            raise ValueError("incomplete matched-person comparison")
        difference["stage_loss_nmse"] = difference.nmse_later - difference.nmse_earlier
        difference["later"] = later
        difference["earlier"] = earlier
        effects.append(difference)
    paired = pd.concat(effects, ignore_index=True)
    group = paired.groupby(["later", "earlier", "modality", "attribute", "branches"], sort=False)
    summary = group.stage_loss_nmse.agg(
        stage_loss_mean="mean", n_people="size", fraction_loss=lambda e: (e > 0).mean(),
        fraction_gain=lambda e: (e < 0).mean(),
    ).reset_index()
    summary["practical_abs_difference"] = summary.stage_loss_mean.abs() >= threshold
    return paired, summary


def load_array(path, expected_prefix, width=None):
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        value.shape[:-1] != expected_prefix
        or value.dtype != np.float32
        or (width is not None and value.shape[-1] != width)
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"unsupported representation {path}")
    return value


@torch.inference_mode()
def decode_attribute_rows(nets, ids, indices, native_scale, batch):
    """Regenerate v3 X from exact hard IDs on any validated subset of event rows."""
    results = []
    for offset in range(0, len(indices), batch):
        wave = []
        selected = ids[indices[offset:offset + batch]]
        for modality, net in enumerate(nets):
            seq = {
                name: torch.as_tensor(selected[:, 2 * modality + j].astype(np.int64)).flatten(0, 1)
                for j, name in enumerate("SO")
            }
            recon = net.decode_ids(seq)["sum"].reshape(len(selected), 4, 15, -1)
            scale = torch.as_tensor(native_scale[modality][None, :, None, None])
            wave.append(recon * scale)
        results.append(torch.stack(previous.raw_features(*wave), dim=1).numpy())
    return np.concatenate(results)


def retained_task_tokens(task, meta, seed):
    expected = training.ledger()
    rows = expected.loc[expected.task.eq(task)].reset_index(drop=True)
    np.testing.assert_array_equal(rows.id, meta.id)
    with np.load(training.parent_dir(seed) / "tokens.npz", allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["events"], expected.id)
        return reference["ids"][expected.task.eq(task).to_numpy()]


def decoded_attributes(task, meta, dev, native_scale, contract):
    model = training.load_parent(contract["parent_seed"])
    ids = retained_task_tokens(task, meta, contract["parent_seed"])
    return decode_attribute_rows(model.nets, ids, dev, native_scale, contract["resources"]["decoder_batch"])


def score_method(x, target, meta, train, dev, folds, modality, settings):
    people = meta.subject.to_numpy()
    losses, selected = training_selection(x, target, people, folds, modality, settings)
    views = branch_views(x, train, dev, modality, settings)
    by_view = {
        (branch, view): min(
            (key for key in losses if key[:2] == (branch, view)), key=losses.get,
        )
        for branch in BRANCHES
        for view in views
    }
    predictions = {
        key: prediction for key, prediction in ridge_paths(views, target, train, dev, settings["ridge"])
        if key == by_view[key[:2]]
    }
    tuning = [
        dict(branches=branch, view=view, ridge=alpha, training_cv_person_nmse=value,
             selected=selected[branch] == (branch, view, alpha))
        for (branch, view, alpha), value in losses.items()
    ]
    return predictions, selected, tuning


def figure(task, people, readers, path, *, symlog=False):
    primary = [("EEG", "alpha_dB"), ("Hb", "HbO_slope"), ("Hb", "HbR_slope")]
    methods = ["measured_X", "latent", "id", *readers, "decoded_X", "train_mean"]
    labels = ["X", "Continuous", "Integer", "Reader 1", "Reader 2",
              "No cross 1", "No cross 2", "Decoded X", "Train mean"]
    chosen = people.loc[people.selected & people.site.eq("all") & people.branches.eq("SO")]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.4), sharey=False, layout="constrained")
    for ax, (modality, feature) in zip(axes, primary, strict=True):
        values = chosen.loc[chosen.modality.eq(modality) & chosen.attribute.eq(feature)]
        lines = values.pivot(index="person", columns="method", values="nmse").loc[:, methods]
        positions = np.arange(len(methods))
        ax.plot(positions, lines.to_numpy().T, ".-", color="#9ba9b3", alpha=.62, linewidth=.8, markersize=3.5)
        ax.plot(positions, lines.mean().to_numpy(), "o-", color="#245b79", linewidth=1.5, markersize=4.3)
        ax.set_xticks(positions, labels, rotation=48, ha="right")
        ax.set_title({"alpha_dB": "EEG 8–13 Hz log-energy", "HbO_slope": "HbO slope",
                      "HbR_slope": "HbR slope"}[feature])
        ax.set_ylabel("MSE / training attribute variance")
        ax.grid(axis="y", alpha=.22)
        if symlog:
            ax.set_yscale("symlog", linthresh=.05)
        ax.set_ylim(bottom=0)
    title = {"mental_arithmetic": "Mental arithmetic", "wg": "Word generation"}[task]
    caption = "One light line per person. Dark line is the person mean."
    if symlog:
        caption += "\nVertical scale is linear through 0.05 and logarithmic above. Panel ranges vary."
    fig.suptitle(f"{title} · held-person measured attributes\n{caption}")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run_task(task, contract):
    start = time.monotonic()
    data_path = ROOT / contract["input"] / task
    representations = data_path / "representations"
    input_status = representations / "done.json"
    output = ROOT / contract["output"] / task
    settings = contract["readout"]
    readers = contract["readers"][task]
    with owner_lock(output):
        print(f"waiting for {input_status}", flush=True)
        while not input_status.is_file():
            if time.monotonic() - start > 2400:
                raise TimeoutError(f"no completed features at {input_status}")
            time.sleep(5)
        provenance = json.loads((data_path / "identity.json").read_text())
        fixed = training.panel_identity()
        if provenance["task"] != task or provenance["data"] != fixed or set(readers) - set(provenance["readers"]):
            raise ValueError("readout identity differs from the expected frozen panel")
        status = json.loads(input_status.read_text())
        if status["status"] != "completed":
            raise ValueError("readout representations are incomplete")
        identity = dict(
            panel=fixed,
            readout_sha256=file_sha256(data_path / "identity.json"),
            representations_sha256=file_sha256(input_status),
            config_sha256=file_sha256(CONFIG),
            source_sha256=file_sha256(Path(__file__)),
            git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        )
        path = output / "summary.json"
        if path.is_file():
            existing = json.loads(path.read_text())
            saved_source = output.parent / "source" / Path(__file__).name
            recorded = existing["identity"]
            source_matches = recorded["source_sha256"] == identity["source_sha256"] or (
                saved_source.is_file() and recorded["source_sha256"] == file_sha256(saved_source)
            )
            if (
                existing["status"] != "completed"
                or not source_matches
                or any(recorded[key] != value for key, value in identity.items() if key != "source_sha256")
            ):
                raise ValueError("completed bridge uses different inputs or code")
            return
        (output / "resolved.yaml").write_text(CONFIG.read_text())
        meta = pd.read_csv(data_path / "events.csv")
        official = training.ledger()
        fixed_rows = official.loc[official.task.eq(task)].reset_index(drop=True)
        # Metadata is validated before opening the measured arrays.
        keys = ["id", "split", "task", "dataset", "subject", "record", "condition", "eeg_start", "hb_start"]
        np.testing.assert_array_equal(meta[keys].to_numpy(), fixed_rows[keys].to_numpy())
        train, dev, folds = split_folds(meta, settings["person_folds"])
        person = meta.subject.to_numpy()[dev]
        prediction_keys = ["id", "task", "dataset", "subject", "record", "event", "eeg_start", "hb_start"]
        meta.iloc[dev][prediction_keys].to_csv(output / "events.csv", index=False)
        values = (len(meta), 2, 4, 15)
        raw = load_array(representations / "full__raw.npy", values, 8)
        sites = training.expanded.CFG["sites"][task]
        measurements, tuning, stored = [], [], {"measured_X": raw[dev]}

        def record(prediction, modality, method, branch, view, alpha, selected):
            target = raw[:, modality]
            measured = measure(person, prediction, target[dev], target_scale(target, train), sites[modality])
            measured["modality"] = MODALITIES[modality]
            measured["attribute"] = np.asarray(NAMES[modality])[measured.attribute_index]
            measured["unit"] = np.asarray(units(task, modality))[measured.attribute_index]
            measurements.append(measured.assign(
                task=task, method=method, branches=branch, view=view, ridge=alpha, selected=selected,
            ))

        for method in ["latent", "id", *readers]:
            latent = load_array(representations / f"full__{method}.npy", (len(meta), 4, 4, 15))
            for modality in range(2):
                inputs = latent[:, 2 * modality:2 * modality + 2]
                predictions, winners, selection = score_method(
                    inputs, raw[:, modality], meta, train, dev, folds, modality, settings,
                )
                tuning.extend(dict(method=method, modality=MODALITIES[modality], **row) for row in selection)
                for (branch, view, alpha), prediction in predictions.items():
                    selected = winners[branch] == (branch, view, alpha)
                    record(prediction, modality, method, branch, view, alpha, selected)
                    if selected:
                        stored[f"{method}__{MODALITIES[modality]}__{branch}"] = prediction.astype(np.float32)
            print(f"scored {task} {method} at {time.monotonic() - start:.1f}s", flush=True)

        native_scale = np.load(representations / "native_scale.npy", allow_pickle=False)
        if native_scale.shape != (2, 4) or not np.isfinite(native_scale).all() or (native_scale <= 0).any():
            raise ValueError("native scale must contain a positive value for each site and modality")
        reconstructed = decoded_attributes(task, meta, dev, native_scale, contract)
        stored["decoded_X"] = reconstructed
        for modality in range(2):
            truth = raw[dev, modality]
            normal = raw[train, modality].mean(axis=(0, 1, 2), dtype=np.float64)
            for method, prediction in (("measured_X", truth), ("decoded_X", reconstructed[:, modality]),
                                       ("train_mean", np.broadcast_to(normal, truth.shape))):
                record(prediction, modality, method, "SO", "direct", None, True)

        people = pd.concat(measurements, ignore_index=True)
        pairs, aggregate = paired_deltas(people, readers, settings["practical_nmse_difference"])
        people.to_csv(output / "people.csv", index=False)
        pairs.to_csv(output / "paired_people.csv", index=False)
        aggregate.to_csv(output / "stage_contrasts.csv", index=False)
        pd.DataFrame(tuning).to_csv(output / "selection.csv", index=False)
        save_npz_atomic(output / "predictions.npz", **stored)
        figure(task, people, readers, output / "measured_attributes.png")
        write_json(path, dict(
            status="completed", identity=identity, task=task, train_people=sorted(meta.subject.iloc[train].unique()),
            train_events=len(train), development_events=len(dev), development_people=sorted(set(person)),
            training_held_people=[sorted(meta.subject.iloc[held].unique()) for _, held in folds],
            development_slots_per_event=60, readers=readers,
            primary_attributes=["alpha_dB", "HbO_slope", "HbR_slope"],
            constant_or_undefined_pearson=int(people.pearson_r.isna().sum()),
            seconds=time.monotonic() - start, sources=provenance,
            predictions="predictions.npz", metrics="people.csv", primary_contrasts="stage_contrasts.csv",
        ))


def synthetic(contract):
    rng = np.random.default_rng(31)
    subjects = np.repeat([f"person_{i}" for i in range(8)], 3)
    meta = pd.DataFrame(dict(subject=subjects, split=np.repeat(["train", "validation"], [18, 6])))
    x = rng.normal(size=(len(meta), 2, 4, 15, 36)).astype(np.float32)
    # The real measurement is shared by both branches but available only by combining them.
    target = 2 * x[:, 0, ..., :2] - x[:, 1, ..., :2]
    train, dev, folds = split_folds(meta, contract["readout"]["person_folds"])
    predictions, chosen, _ = score_method(x, target, meta, train, dev, folds, 0, contract["readout"])
    errors = {
        branch: (((predictions[key] - target[dev]) / target_scale(target, train)) ** 2).mean()
        for branch, key in chosen.items()
    }
    assert errors["SO"] < 1e-5 and errors["S"] > 0.1 and errors["O"] > 0.5, errors
    formula = measure(subjects[dev], target[dev], target[dev], target_scale(target, train), list("ABCD"))
    assert len(formula) == 2 * 5 * 2 and formula.nmse.eq(0).all()
    assert np.allclose(formula.pearson_r, 1)
    permuted = meta.copy()
    permuted.loc[dev[0], "subject"] = subjects[0]
    try:
        split_folds(permuted, 3)
    except ValueError as error:
        assert str(error) == "fit and score subjects overlap"
    else:
        raise AssertionError("participant leakage must fail")
    print(json.dumps(dict(status="synthetic_passed", selected=chosen, nmse=errors)), flush=True)


def render(task, contract):
    output = ROOT / contract["output"] / task
    summary = json.loads((output / "summary.json").read_text())
    if summary["status"] != "completed" or summary["identity"]["config_sha256"] != file_sha256(CONFIG):
        raise ValueError("figure requires completed same-contract evidence")
    people = pd.read_csv(output / summary["metrics"])
    figure(task, people, summary["readers"], output / "measured_attributes_v2.png", symlog=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*TASKS, "synthetic"))
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    contract = yaml.safe_load(CONFIG.read_text())
    validate(contract)
    torch.set_num_threads(contract["resources"]["math_threads"])
    if args.task == "synthetic":
        synthetic(contract)
    elif args.render:
        render(args.task, contract)
    else:
        run_task(args.task, contract)


if __name__ == "__main__":
    main()
