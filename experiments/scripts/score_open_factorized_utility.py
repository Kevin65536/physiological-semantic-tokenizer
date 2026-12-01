"""Score exact 12-bit factorized Hb waveforms with the retained ordered reader."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import yaml

import score_open_codec_utility as utility
import train_open_hb_factorized as model
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = utility.CONFIG.with_name("open_factorized_utility_v1.yaml")
OUTPUT = utility.OUTPUT.with_name("factorized_utility")
CMX = OUTPUT.with_name("cmx_transfer") / "codec" / "summary.json"
shape, task = utility.shape, utility.task
ARM = "factorized_fit_grid"
REFS = {"raw_hb", "raw_eeg", "raw_wave", "local_decoded", "whole_residual_decoded"}


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    ref = utility.config()
    if (cfg["experiment_id"] != "TK-OPEN-FACTORIZED-UTILITY-v1"
            or CONFIG.with_name(cfg["source"]) != model.CONFIG
            or CONFIG.with_name(cfg["reference"]) != utility.CONFIG
            or (shape.fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["scope"] != ref["scope"] or cfg["codec"] != ARM
            or cfg["index_bits_per_6s"] != [4, 2, 2, 4] or tuple(cfg["seeds"]) != shape.SEEDS
            or cfg["training"]["folds"] != ref["training"]["folds"]
            or cfg["training"]["ridge"] != ref["training"]["ridge"]
            or cfg["evaluation"]["views"] != ["hb", "full", "full_shuffled_hb"]):
        raise ValueError("expected exact public factorized utility contract")
    return cfg


def fit_scale(values, weights):
    center = np.average(values.mean(1, dtype=np.float64), axis=0, weights=weights).astype(np.float32)
    return np.sqrt(np.average(np.square(values - center).mean(1, dtype=np.float64), axis=0,
                              weights=weights)).astype(np.float32)


def expand_codec(codec, values):
    ids = codec.encode(values, expanded=False)
    if ids.dtype != np.uint8 or ids.shape != (len(values), 4) or (ids >= np.array([16, 4, 4, 16])).any():
        raise ValueError("factorized input exceeds the separate level/amplitude/shape rate")
    # The receiver consumes only the four hard integer fields and frozen books.
    return ids, codec.decode(ids, expanded=False)


def score_one(name, seed, cfg, parent, training, development, eeg, gain, final, saved_ids, predecessors):
    out = OUTPUT / name / str(seed)
    with owner_lock(out):
        files = ["predictions.csv.gz", "selection.csv", "readout.npz", "physical.csv"]
        done = out / "done.json"
        if done.exists():
            old = json.loads(done.read_text())
            if (old["identity"] != predecessors or
                    any(file_sha256(out / f) != old["files"][f] for f in files)):
                raise ValueError("existing factorized reader changed provenance")
            return out
        t, train_wave, weight, _ = training
        d, dev_wave, _, _ = development
        meta = pd.concat((t, d), ignore_index=True)
        n = len(t)
        permutation = utility.permutation(len(meta), utility.config()["inputs"]["permutation_seed"])
        clip_index = np.arange(len(train_wave)).reshape(n, 20)
        fold_designs = []
        fold_people = []
        s = parent["shape_components"]
        for fit, held in task.ridge.folds_for(meta, cfg["training"]["folds"]):
            rows = clip_index[fit].ravel()
            inner, _ = model.model.FactorizedHBCodec.fit(
                train_wave[rows], weight[rows], fit_scale(train_wave[rows], weight[rows]), s["amplitudes"]["percentiles"],
                s["division_floor_training_percentile"], s["widened_top_grid_multiplier"], seed,
                parent["training"]["max_iterations_per_book"],
            )
            _, prediction = expand_codec(inner, train_wave)
            fold_designs.append((fit, held, utility.ordered_views(
                eeg[:n], utility.waveform_descriptors(prediction, gain), permutation[:n],
            )))
            fold_people.append(dict(fit=sorted(t.iloc[fit].subject.unique()),
                                    held=sorted(t.iloc[held].subject.unique()), scale=inner.scale.tolist()))
        ids, reconstructed = expand_codec(final, np.concatenate((train_wave, dev_wave)))
        np.testing.assert_array_equal(saved_ids, ids[n * 20:])
        curves, estimates, state = [], [], {}
        views = utility.ordered_views(eeg, utility.waveform_descriptors(reconstructed, gain), permutation)
        utility.readout_family(meta, ARM, seed, views, fold_designs, cfg, estimates, curves, state)
        pd.DataFrame(curves).to_csv(out / files[1], index=False)
        pd.concat(estimates).to_csv(out / files[0], index=False)
        save_npz_atomic(out / files[2], **state)
        metrics = shape.score_shapes(dev_wave, reconstructed[n * 20:], final.scale)
        physical = shape.person_metrics(d, metrics).assign(seed=seed, mode=ARM)
        physical.to_csv(out / files[3], index=False)
        write_json(done, dict(identity=predecessors, fold_people=fold_people,
                              files={f: file_sha256(out / f) for f in files}))
        print(f"{name}/{seed} exact archived Hb hard IDs and task ridge complete", flush=True)
        return out


def predecessor_models(stamp, train, dev):
    cfg, lineage = model.contract()
    archive = model.OUTPUT / "summary.json"
    saved = json.loads(archive.read_text())
    calibration = json.loads(CMX.read_text())
    if (saved["status"] != "completed" or saved["identity"] != lineage
            or saved["fixed_bits_per_clip"] != 12 or saved["scope"] != utility.config()["scope"]
            or calibration["status"] != "completed"
            or calibration["identity"]["factorized_summary_sha256"] != file_sha256(archive)):
        raise ValueError("factorized waveform/transfer receipts differ from this reader")
    parents, images, hashes = {}, {}, {}
    for name in shape.DATASETS:
        path = model.OUTPUT / f"{name}_ids.npz"
        if saved["files"][path.name] != file_sha256(path):
            raise ValueError("factorized ID archive changed")
        with np.load(path, allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["events"], dev[name][0].id)
            for seed in shape.SEEDS:
                images[name, seed] = arrays[f"codes_fit_{seed}"]
        for seed in shape.SEEDS:
            folder = model.fit_path(name, seed)
            parent_checkpoint = stamp["codec_weights"][f"{name}/{seed}"]
            expected = model.task_identity(lineage, parent_checkpoint, train[name][-1], name, seed)
            key = str((folder / "done.json").relative_to(model.OUTPUT))
            if file_sha256(folder / "done.json") != saved["files"][key]:
                raise ValueError("factorized terminal receipt changed")
            parents[name, seed] = model.read_fit(folder, expected)
            digest = file_sha256(folder / "arrays.npz")
            if name == "mental_arithmetic":
                known = calibration["source_models"][str(seed)]["factorized_checkpoint"]
                if digest != known:
                    raise ValueError("actual MA factorized checkpoint differs from the CMx transfer")
            hashes[f"{name}/{seed}"] = digest
    return cfg, parents, images, dict(checkpoints=hashes, factorized_summary=file_sha256(archive),
                                      cmx_transfer_summary=file_sha256(CMX))


def references():
    result = []
    hashes = {}
    review = utility.OUTPUT / "summary.json"
    for name, seed in product(shape.DATASETS, (*shape.SEEDS, -1)):
        origin = utility.OUTPUT / name / str(seed)
        path = origin / "predictions.csv.gz"
        held = json.loads((origin / "done.json").read_text())
        if held["files"]["predictions.csv.gz"] != file_sha256(path):
            raise ValueError("existing paired reader archive changed")
        frame = pd.read_csv(path, dtype={"subject": str})
        result.append(frame.loc[frame.arm.isin(REFS)])
        hashes[f"{name}/{seed}"] = file_sha256(path)
    return pd.concat(result), dict(utility_summary=file_sha256(review), predictions=hashes)


def comparisons(people, cfg):
    rows = []
    rng = np.random.default_rng(cfg["evaluation"]["bootstrap_seed"])
    for name, cohort in people.groupby("task"):
        group = cohort.groupby(["subject", "arm", "view"])[["ba", "f1"]].mean()
        arms = [("full", x, "full") for x in ("raw_hb", "raw_wave", "local_decoded", "whole_residual_decoded")]
        arms += [("hb", x, "hb") for x in ("raw_hb", "local_decoded", "whole_residual_decoded")]
        arms += [("full", "raw_eeg", "eeg"), ("full", ARM, "full_shuffled_hb")]
        for view, ref, other in arms:
            a = group.xs((ARM, view), level=["arm", "view"])
            b = group.xs((ref, other), level=["arm", "view"])
            if not a.index.equals(b.index):
                raise ValueError("retained reader and factorized cohorts differ")
            for metric in a.columns:
                effect = (a[metric] - b[metric]).to_numpy()
                draws = rng.integers(len(effect), size=(cfg["evaluation"]["bootstrap_draws"], len(effect)))
                lo, hi = np.quantile(effect[draws].mean(1), [.025, .975])
                rows.append(dict(task=name, view=view, reference=ref, reference_view=other, metric=metric,
                                 delta=effect.mean(), people=len(effect), positive=int((effect > 0).sum()),
                                 low=lo, high=hi))
    return pd.DataFrame(rows)


def render(person):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True, layout="constrained")
    for ax, (name, frame) in zip(axes, person.groupby("task"), strict=True):
        avg = frame.groupby(["subject", "arm", "view"]).ba.mean()
        candidate = avg.xs((ARM, "full"), level=["arm", "view"])
        for j, (ref, v, label) in enumerate((("raw_eeg","eeg","EEG only"), ("local_decoded","full","EEG + local"),
                                             ("whole_residual_decoded","full","EEG + whole"))):
            effect = candidate - avg.xs((ref, v), level=["arm", "view"])
            ax.scatter(100 * effect, np.full(len(effect), j), marker=("o", "s", "D")[j], label=label, alpha=.68)
            ax.scatter(100 * effect.mean(), j, marker="|", s=220, color="black", zorder=3)
        ax.axvline(0, color=".45", lw=.8)
        ax.set_yticks(range(3), ["EEG only", "EEG + local", "EEG + whole"])
        ax.set_title("Mental arithmetic" if name == "mental_arithmetic" else "Word generation")
        ax.set_xlabel("EEG + factorized Hb BA change (points)")
    fig.suptitle("Matched development participants. Bars mark the person mean.")
    fig.savefig(OUTPUT / "factorized_task_utility.png", dpi=220)
    plt.close(fig)


def run(workers):
    start = time.monotonic()
    cfg = config()
    with owner_lock(OUTPUT), threadpool_limits(limits=1):
        torch.set_num_threads(1)
        stamp, train, dev, descriptors, gain, _, _ = utility.load_sources()
        retained = json.loads((utility.OUTPUT / "summary.json").read_text())
        if retained["status"] != "completed" or retained["identity"] != stamp:
            raise ValueError("matched utility reference changed")
        parent, books, ids, source = predecessor_models(stamp, train, dev)
        prior, refs = references()
        provenance = dict(data=stamp, sources=source, reference=refs, config=file_sha256(CONFIG),
                          runner=file_sha256(Path(__file__)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = [pool.submit(score_one, name, seed, cfg, parent, train[name], dev[name], descriptors[name][:,0],
                                   gain[name], books[name, seed], ids[name, seed], provenance)
                       for name, seed in product(shape.DATASETS, shape.SEEDS)]
            paths = [p.result() for p in pending]
        estimate = pd.concat([pd.read_csv(p / "predictions.csv.gz", dtype={"subject": str}) for p in paths])
        for name, candidates in estimate.groupby("task"):
            events = set(candidates.id)
            if any(set(frame.id) != events for _, frame in prior[prior.task.eq(name)].groupby(["arm", "view", "seed"])):
                raise ValueError("development event support differs across comparators")
        person = task.people_scores(pd.concat((prior, estimate))).drop(columns=["nll"])
        person.to_csv(OUTPUT / "people.csv", index=False)
        values = comparisons(person, cfg)
        values.to_csv(OUTPUT / "contrasts.csv", index=False)
        physical = pd.concat([pd.read_csv(p / "physical.csv", dtype={"subject": str}) for p in paths])
        physical.to_csv(OUTPUT / "physical.csv", index=False)
        scores = person.groupby(["task", "subject", "arm", "view"])[["ba", "f1"]].mean().groupby(
            ["task", "arm", "view"]).mean().reset_index()
        scores.to_csv(OUTPUT / "scores.csv", index=False)
        render(person)
        write_json(OUTPUT / "summary.json", dict(
            status="completed", experiment=cfg["experiment_id"], provenance=provenance, scope=cfg["scope"],
            development=retained["development"], index_bits_per_6s=cfg["index_bits_per_6s"],
            scores=scores.to_dict("records"), paired=values.to_dict("records"), seconds=time.monotonic()-start,
         ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if args.command == "check":
        config()
        print("validated exact factorized utility experiment")
    else:
        run(args.workers)


if __name__ == "__main__":
    main()
