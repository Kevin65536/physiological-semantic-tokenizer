"""Test task utility of the verified fixed-rate Hb trajectory codebooks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
import torch
from threadpoolctl import threadpool_limits
import yaml

import train_open_hb_shape as shape
import train_open_task_reader as task
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = shape.CONFIG.with_name("open_codec_utility_v1.yaml")
OUTPUT = shape.OUTPUT.with_name("codec_utility")
ARMS = ("local", "whole_residual", "shape_residual")


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    training = cfg["training"]
    if (cfg["experiment_id"] != "TK-OPEN-CODEC-UTILITY-v1"
            or CONFIG.with_name(cfg["codec"]) != shape.CONFIG
            or CONFIG.with_name(cfg["task_descriptors"]) != task.DEFAULT
            or (shape.fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["scope"] != shape.config()["scope"]
            or tuple(cfg["codec_arms"]) != ARMS or tuple(cfg["seeds"]) != shape.SEEDS
            or training["folds"] != 3 or training["ridge"] != [0.01, 0.1, 1, 10]
            or cfg["inputs"]["hb_rate_bits_per_second_per_site"] != 2):
        raise ValueError("expected the frozen public Hb codec utility protocol")
    return cfg


def permutation(count, seed):
    return np.random.default_rng(seed).random((count, 5)).argsort(axis=1)


def shuffle_blocks(values, order):
    if values.shape[:3] != (len(order), 4, 5) or order.shape[1:] != (5,):
        raise ValueError("Hb ordering control expects five clips at each of four sites")
    return values[np.arange(len(order))[:, None, None], np.arange(4)[None, :, None], order[:, None, :]]


def event_clips(values):
    return values.reshape(-1, 4, 5, shape.codec.SAMPLES, shape.codec.COLORS)


def waveform_descriptors(wave, gain):
    # The per-event 5 s reference comes from this waveform's own visible samples.
    # The task gain is fixed for the dataset. No original amplitudes reach a decoder.
    x = torch.from_numpy(wave.reshape(-1, 4, 15, 40))
    visible = torch.zeros(x.shape[:3], dtype=torch.bool)
    view = task.observed_view(x, visible, 1, torch.full((4,), gain, dtype=x.dtype))
    _, attributes = task.raw_features(torch.zeros((1, 1, 1, 400), dtype=x.dtype), view)
    return attributes.numpy().reshape(-1, 4, 5, 3, 8)


def onehot_ids(ids, mode):
    count = ids.shape[0]
    if mode == "local" and ids.shape == (count, 4, 5, 3):
        return np.eye(16, dtype=np.float32)[ids]
    if mode != "local" and ids.shape == (count, 4, 5, 4):
        coarse = np.eye(64, dtype=np.float32)[ids[..., 0]]
        fine = np.eye(4, dtype=np.float32)[ids[..., 1:]].reshape(count, 4, 5, 12)
        return np.concatenate((coarse, fine), axis=-1)
    raise ValueError("hard IDs do not match the registered 12-bit clip rate")


def ordered_views(eeg, hb, order, *, shuffle=True):
    """Hold EEG fixed while changing the order of Hb clips."""
    n = len(eeg)
    eeg, hb_ordered = eeg.reshape(n, -1), hb.reshape(n, -1)
    views = {"hb": hb_ordered, "full": np.column_stack((eeg, hb_ordered))}
    if shuffle:
        shuffled = shuffle_blocks(hb, order).reshape(n, -1)
        views["full_shuffled_hb"] = np.column_stack((eeg, shuffled))
    return views


def codec_features(model, x, gain):
    ids = model.encode(x)
    prediction = model.decode(ids)["full"]
    typed = ids.reshape(-1, 4, 5, ids.shape[-1])
    return {"decoded": waveform_descriptors(prediction, gain),
            "integer": onehot_ids(typed, model.mode)}, ids, prediction


def readout_state(train_x, target, alpha):
    """Equivalent primal form of the existing trace-scaled dual ridge."""
    x = np.asarray(train_x, dtype=float)
    mean = x.mean(0)
    centered = x - mean
    scale = x.std(0)
    scale[scale == 0] = 1
    normalized = centered / scale
    kernel = normalized @ normalized.T
    denominator = max(np.diag(kernel).mean(), 1e-12)
    target_mean = target.mean(0)
    dual = solve(kernel / denominator + alpha * np.eye(len(x)), target - target_mean, assume_a="pos")
    return dict(center=mean, scale=scale, coefficients=normalized.T @ dual / denominator, bias=target_mean)


def predict_readout(values, state):
    return ((values - state["center"]) / state["scale"]) @ state["coefficients"] + state["bias"]


def readout(meta, fold_designs, final, ridge_values):
    labels = task.TASKS[meta.task.iloc[0]]["labels"]
    target = meta.condition.map(labels.index).to_numpy()
    one_hot = np.eye(len(labels))[target]
    people = meta.subject.to_numpy()
    train = np.flatnonzero(meta.split.eq("train"))
    dev = np.flatnonzero(meta.split.eq("validation"))
    risks = np.zeros(len(ridge_values))
    for fit, held, design in fold_designs:
        score = task.ridge.ridge_predictions(design[fit], design[held], one_hot[fit], ridge_values)
        risks += task.ridge.person_errors(score, one_hot[held], people[held])
    selected = int(risks.argmin())
    state = readout_state(final[train], one_hot[train], ridge_values[selected])
    score = predict_readout(final[dev], state)
    return labels, target, dev, score, state, selected, 1.0 - risks / len(np.unique(people[train]))


def readout_family(meta, group, seed, final, fold_designs, cfg, estimates, curve, state):
    options = cfg["training"]["ridge"]
    for view, values in final.items():
        designs = [(fit, held, each[view]) for fit, held, each in fold_designs]
        labels, target, dev, scores, weights, best, ba = readout(meta, designs, values, options)
        estimates.append(task.emit(meta, dev, target, scores, group, seed, view, labels,
                                   weights["coefficients"].size, trained=False))
        curve.extend(dict(arm=group, view=view, ridge=a, selected=i == best, held_ba=ba[i],
                          feature_columns=values.shape[-1]) for i, a in enumerate(options))
        state.update({f"{group}__{view}__{name}": value for name, value in weights.items()})


def reconstruction(meta, wave, predicted, scale, seed, mode):
    by_clip = shape.score_shapes(wave, predicted, scale)["wave_nmse"]
    by_event = by_clip.reshape(len(meta), 20, 2).mean(1)
    result = meta[["task", "dataset", "subject", "id"]].assign(
        HbO=by_event[:, 0], HbR=by_event[:, 1], seed=seed, mode=mode,
    )
    return result


def fit_bundle(cfg, name, seed, training, development, eeg, raw, gain, frozen, prior_ids, identity):
    folder = OUTPUT / name / str(seed)
    started = time.monotonic()
    with owner_lock(folder):
        done = folder / "done.json"
        files = ("predictions.csv.gz", "selection.csv", "readouts.npz", "wave.csv")
        if done.exists():
            value = json.loads(done.read_text())
            if (value["identity"] != identity or not all(file_sha256(folder / f) == value["files"][f] for f in files)):
                raise ValueError(f"completed reader identity changed: {folder}")
            return value
        train_meta, train_x, train_weight, _ = training
        dev_meta, dev_x, _, _ = development
        meta = pd.concat((train_meta, dev_meta), ignore_index=True)
        n = len(train_meta)
        folds = list(task.ridge.folds_for(meta, cfg["training"]["folds"]))
        order = permutation(len(meta), cfg["inputs"]["permutation_seed"])
        estimates, curve, wave, weights, fold_people = [], [], [], {}, []
        if seed < 0:
            families = {"raw_eeg": {"eeg": eeg.reshape(len(meta), -1)},
                        "raw_hb": ordered_views(eeg, raw, order),
                        "raw_wave": ordered_views(eeg, event_clips(np.concatenate((train_x, dev_x))), order, shuffle=False)}
            for group, final in families.items():
                readout_family(meta, group, seed, final, [(a, b, final) for a, b in folds],
                               cfg, estimates, curve, weights)
        else:
            x = np.concatenate((train_x, dev_x))
            clip_index = np.arange(len(train_x)).reshape(n, 20)
            budget = shape.config()["training"]
            for mode in ARMS:
                model = frozen[mode]
                features, ids, decoded = codec_features(model, x, gain)
                np.testing.assert_array_equal(ids[n * 20:], prior_ids[mode])
                wave.append(reconstruction(dev_meta, dev_x, decoded[n * 20:], model.scale, seed, mode))
                fold_features = []
                for fold, (fit, held) in enumerate(folds):
                    rows = clip_index[fit].reshape(-1)
                    fold_model, logs = shape.codec.HBCodec.fit(
                        train_x[rows], train_weight[rows], mode, seed,
                        budget["max_iterations_per_book"], budget["extra_coarse_centered_loss_weight"],
                    )
                    nested, _, _ = codec_features(fold_model, train_x, gain)
                    fold_features.append((fit, held, {
                        kind: ordered_views(eeg[:n], values, order[:n]) for kind, values in nested.items()
                    }))
                    fold_people.append(dict(mode=mode, fold=fold,
                                            fit=sorted(meta.iloc[fit].subject.unique().tolist()),
                                            held=sorted(meta.iloc[held].subject.unique().tolist()), fits=logs))
                for kind, values in features.items():
                    final = ordered_views(eeg, values, order)
                    fold_designs = [(a, b, views[kind]) for a, b, views in fold_features]
                    readout_family(meta, f"{mode}_{kind}", seed, final, fold_designs,
                                   cfg, estimates, curve, weights)
                print(f"{name} seed={seed} {mode} complete after {time.monotonic() - started:.2f}s", flush=True)
        pd.concat(estimates, ignore_index=True).to_csv(folder / files[0], index=False)
        pd.DataFrame(curve).assign(task=name, seed=seed).to_csv(folder / files[1], index=False)
        save_npz_atomic(folder / files[2], **weights)
        if wave:
            pd.concat(wave, ignore_index=True).to_csv(folder / files[3], index=False)
        else:
            pd.DataFrame(columns=["task","dataset","subject","id","HbO","HbR","seed","mode"]).to_csv(
                folder / files[3], index=False)
        result = dict(identity=identity, task=name, seed=seed, nested_people=fold_people,
                      files={f: file_sha256(folder / f) for f in files},
                      seconds=time.monotonic() - started)
        write_json(done, result)
        return result


def load_sources():
    shape_cfg, identity, training = shape.read_panel("train")
    folders = {(name, seed): shape.checkpoint_path(name, seed)
               for name, seed in product(shape.DATASETS, shape.SEEDS)}
    known = {key: shape.provenance(shape_cfg, identity, training[key[0]][-1]) for key in folders}
    frozen = {key: shape.get_fits(folder, known[key]) for key, folder in folders.items()}
    parent_summary = shape.OUTPUT / "summary.json"
    review = json.loads(parent_summary.read_text())
    if (review["status"] != "completed" or review["experiment"] != shape_cfg["experiment_id"]
            or review["scope"] != shape_cfg["scope"] or review["fixed_rate_bits_per_second"] != 2.0):
        raise ValueError("completed Hb codec review is required")
    _, development_identity, development = shape.read_panel("validation")
    if development_identity != identity:
        raise ValueError("Hb codec panel identity changed across splits")
    task_cfg = task.read_config(task.DEFAULT)
    task_summary = task.OUTPUT / "summary.json"
    measured = json.loads(task_summary.read_text())
    if (measured["status"] != "completed" or measured["experiment_id"] != task_cfg["experiment_id"]
            or measured["identity"]["panel"] != identity):
        raise ValueError("completed task descriptor review must use the same fixed panel")
    path = task.OUTPUT / "features.npz"
    if not path.is_file():
        raise ValueError("completed task descriptors are missing")
    task_meta, values = task.load_features(path, measured["identity"])
    if values.shape != (len(task_meta), 2, 4, 15, 8) or not np.isfinite(values).all():
        raise ValueError("retained task descriptors changed shape or finite support")
    gains = shape.fixed.base.read(shape.fixed.PANEL_DIR / "panel.json")["gains"]
    prior, descriptors, replays = {}, {}, {}
    columns = task.EVENT_COLUMNS + ["split"]
    for name in shape.DATASETS:
        both = pd.concat([training[name][0], development[name][0]], ignore_index=True)
        rows = task_meta.set_index("id", drop=False).index.get_indexer(both.id)
        if (rows < 0).any() or len(set(rows)) != len(rows):
            raise ValueError("task descriptor event is absent or duplicated")
        pd.testing.assert_frame_equal(both[columns], task_meta.iloc[rows][columns].reset_index(drop=True))
        descriptors[name] = values[rows]
        replay = shape.OUTPUT / f"{name}_replay.npz"
        with np.load(replay, allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["events"], development[name][0].id)
            for seed in shape.SEEDS:
                prior[name, seed] = {mode: arrays[f"{mode}_{seed}"] for mode in ARMS}
        replays[name] = file_sha256(replay)
    stamp = dict(panel=identity, codec_summary=file_sha256(parent_summary), task_summary=file_sha256(task_summary),
                 config=file_sha256(CONFIG), retained_task_descriptors=file_sha256(path),
                 codec_weights={f"{name}/{seed}": file_sha256(folder / "models.npz")
                                for (name, seed), folder in folders.items()},
                 waveforms={name: dict(train=training[name][-1], validation=development[name][-1]) for name in shape.DATASETS},
                 hard_id_replays=replays,
                 sources={str(Path(p).resolve().relative_to(shape.fixed.ROOT)): file_sha256(p)
                          for p in (__file__, shape.__file__, shape.codec.__file__, task.__file__,
                                    task.ridge.__file__, task.raw_features.__code__.co_filename,
                                    task.observed_view.__code__.co_filename)})
    return stamp, training, development, descriptors, gains, frozen, prior


def contrasts(people, cfg):
    rng = np.random.default_rng(cfg["evaluation"]["bootstrap_seed"])
    rows = []
    for name, frame in people.groupby("task"):
        means = frame.groupby(["subject", "arm", "view"])[["ba", "f1"]].mean()
        for arm in ("whole_residual_decoded", "whole_residual_integer", "shape_residual_decoded", "shape_residual_integer"):
            ref = "local_" + arm.rsplit("_", 1)[-1]
            for av, b, bv in [("full",ref,"full"), ("hb",ref,"hb"), ("full","raw_hb","full"),
                              ("hb","raw_hb","hb"), ("full","raw_eeg","eeg"), ("full",arm,"full_shuffled_hb")]:
                metric_columns = ["ba", "f1"]
                a = means.xs((arm, av), level=["arm", "view"])
                compare = means.xs((b, bv), level=["arm", "view"])
                if not a.index.equals(compare.index):
                    raise ValueError("development person support changed across arms")
                delta = a[metric_columns] - compare[metric_columns]
                sample = rng.integers(len(delta), size=(cfg["evaluation"]["bootstrap_draws"], len(delta)))
                for metric in metric_columns:
                    values = delta[metric].to_numpy()
                    low, high = np.quantile(values[sample].mean(axis=1), [.025, .975])
                    rows.append(dict(task=name, arm=arm, arm_view=av, reference=b, reference_view=bv,
                                     metric=metric, people=len(delta), mean_delta=values.mean(),
                                     positive=int((values > 0).sum()), low=low, high=high))
    return pd.DataFrame(rows)


def tradeoff_table(people, waveform):
    lb = people.loc[people.arm.eq("local_decoded") & people.view.eq("full")]
    whole = people.loc[people.arm.eq("whole_residual_decoded") & people.view.eq("full")]
    key = ["task", "dataset", "subject", "seed"]
    useful = whole.set_index(key).ba - lb.set_index(key).ba
    wave = waveform.groupby([*key, "mode"])[["HbO", "HbR"]].mean()
    saved = wave.xs("local", level="mode") - wave.xs("whole_residual", level="mode")
    paired = saved.rename(columns={"HbO": "hbo_nmse_gain", "HbR": "hbr_nmse_gain"}).join(useful.rename("ba_gain"), how="outer")
    if paired.isnull().any().any():
        raise ValueError("waveform and task model identities differ")
    return paired.reset_index()


def render(joint):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), layout="constrained", sharey=True)
    for ax, (name, frame) in zip(axes, joint.groupby("task"), strict=True):
        means = frame.groupby("subject")[["hbo_nmse_gain","hbr_nmse_gain","ba_gain"]].mean()
        symbols = ((means["hbo_nmse_gain"], "HbO", "o"), (means["hbr_nmse_gain"], "HbR", "D"))
        for x, color, marker in symbols:
            ax.scatter(x, means.ba_gain * 100, marker=marker, label=color, alpha=.88)
        ax.axhline(0, color="0.55", lw=.8)
        ax.axvline(0, color="0.55", lw=.8)
        ax.set_title("Mental arithmetic" if name == "mental_arithmetic" else "Word generation")
        ax.set_xlabel("Waveform NMSE reduction")
        ax.legend(frameon=False, loc="best")
    axes[0].set_ylabel("EEG + decoded Hb BA gain (points)")
    fig.suptitle("Whole-clip residual versus equal-rate local codec\nOne point per development participant and chromophore")
    fig.savefig(OUTPUT / "waveform_task_tradeoff.png", dpi=220)
    plt.close(fig)


def run(jobs):
    cfg = config()
    with owner_lock(OUTPUT), threadpool_limits(limits=1):
        torch.set_num_threads(1)
        stamp, training, development, descriptors, gains, frozen, prior = load_sources()
        write_json(OUTPUT / "resolved.json", dict(identity=stamp, config=cfg))
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            work = {
                (name, seed): pool.submit(
                    fit_bundle, cfg, name, seed, training[name], development[name], descriptors[name][:, 0],
                    descriptors[name][:, 1].reshape(-1, 4, 5, 3, 8), gains[name],
                    frozen.get((name, seed)), prior.get((name, seed)), stamp,
                )
                for name, seed in product(shape.DATASETS, (-1, *shape.SEEDS))
            }
            results = {key: fit.result() for key, fit in work.items()}
        folders = [OUTPUT / name / str(seed) for name, seed in results]
        predictions = pd.concat([pd.read_csv(p / "predictions.csv.gz", dtype={"subject": str}) for p in folders])
        waveform = pd.concat([pd.read_csv(p / "wave.csv", dtype={"subject": str}) for p in folders if p.name != "-1"])
        people = task.people_scores(predictions)
        paired = contrasts(people, cfg)
        joint = tradeoff_table(people, waveform)
        results_table = people.groupby(["task", "arm", "view", "subject"])[["ba", "f1"]].mean().groupby(
            ["task", "arm", "view"]).mean().reset_index()
        people.drop(columns=["nll"]).to_csv(OUTPUT / "people.csv", index=False)
        paired.to_csv(OUTPUT / "contrasts.csv", index=False)
        joint.to_csv(OUTPUT / "waveform_task.csv", index=False)
        results_table.to_csv(OUTPUT / "mean_scores.csv", index=False)
        render(joint)
        write_json(OUTPUT / "summary.json", dict(
            experiment=cfg["experiment_id"], status="completed", identity=stamp,
            scope=cfg["scope"], waveform_units=shape.UNITS, rate=2,
            development={name: dict(events=len(development[name][0]), people=development[name][0].subject.nunique())
                         for name in shape.DATASETS},
            timing={f"{name}/{seed}": result["seconds"] for (name, seed), result in results.items()},
            contrasts=paired.to_dict("records"), scores=results_table.to_dict("records"),
            ridge_fit="three groups with label-free fold codec refits, frozen full-train v2 codes for final",
            inherited_coordinates="offline whole-record preprocessing with train-only fixed panel scales and gains",
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.command == "check":
        config()
        print("valid public codec-utility contract")
    elif not 1 <= args.jobs <= 3:
        parser.error("expected one to three independent CPU jobs")
    else:
        run(args.jobs)


if __name__ == "__main__":
    main()
