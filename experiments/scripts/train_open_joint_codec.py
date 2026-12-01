"""Continue measured Hb codebooks toward task and waveform objectives."""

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
from run_dual_component_tokenizer import owner_lock
from src.foundation import hb_task_codec
from src.utils.io import file_sha256, save_npz_atomic, write_json


shape, task = utility.shape, utility.task
CONFIG = utility.CONFIG.with_name("open_joint_codec_v1.yaml")
OUTPUT = utility.OUTPUT.with_name("joint_codec")
MODES = ("local", "whole_residual")


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-JOINT-CODEC-v1"
            or CONFIG.with_name(cfg["source"]) != utility.CONFIG
            or (shape.fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["scope"] != utility.config()["scope"]
            or tuple(cfg["structures"]) != MODES or tuple(cfg["seeds"]) != shape.SEEDS
            or cfg["fixed_index_bits_per_site_per_6s"] != shape.codec.CLIP_BITS
            or cfg["optimizer"]["loss_to_centers"] != [0.0, 0.1, 0.3]
            or cfg["optimizer"]["steps"] != 96
            or cfg["selection"]["folds"] != 3):
        raise ValueError("expected the fixed public hard-code join training contract")
    return cfg


def label_shuffle(meta, labels, seed):
    changed = labels.copy()
    rng = np.random.default_rng(seed)
    for rows in meta.groupby(["subject", "record"], sort=True).indices.values():
        changed[rows] = labels[rng.permutation(rows)]
    return changed


def batches(meta, cfg, seed):
    groups = meta.groupby(["subject", "condition"]).id.transform("size").to_numpy()
    conditions = meta.groupby("subject").condition.transform("nunique").to_numpy()
    probability = 1 / (groups * conditions)
    probability /= probability.sum()
    rng = np.random.default_rng(seed)
    return rng.choice(len(meta), (cfg["steps"], cfg["events_per_step"]), p=probability)


def train_model(initial, raw, target, draws, influence, cfg):
    model = hb_task_codec.TaskHbCodec(initial)
    normalized = model.normalize(torch.as_tensor(raw)).reshape(-1, 20, 60, 2)
    y = torch.as_tensor(target)
    books = [p for p in (model.coarse, model.local) if p.requires_grad]
    optimizer = torch.optim.Adam([{"params": books, "lr": cfg["book_lr"]},
                                  {"params": model.head.parameters(), "lr": cfg["head_lr"]}])
    losses = []
    for step, rows in enumerate(draws, start=1):
        optimizer.zero_grad()
        objective, wave, classification = model.objective(normalized[rows].flatten(0, 1), y[rows], influence)
        if not torch.isfinite(objective):
            raise ValueError("nonfinite joined codec objective")
        objective.backward()
        # Clip book and head independently to keep head optimization matched.
        torch.nn.utils.clip_grad_norm_(books, cfg["gradient_clip"], error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        if step in cfg["landmarks"]:
            losses.append(dict(step=step, wave_loss=wave.item(), task_nll=classification.item()))
    head = {k: v.detach().cpu().numpy().copy() for k, v in model.head.state_dict().items()}
    return model.freeze(), head, losses


def design(codec, raw, gain, eeg):
    ids = codec.encode(raw)
    decoded = codec.decode(ids)["full"]
    hb = utility.waveform_descriptors(decoded, gain).reshape(len(eeg), -1)
    return ids, decoded, {"ridge_hb": hb, "ridge_full": np.column_stack((eeg.reshape(len(eeg), -1), hb))}


def risks_and_fit(codec, head, raw, gain, eeg, fit, held, target, people, alpha):
    _, decoded, features = design(codec, raw, gain, eeg)
    clips = np.arange(len(raw)).reshape(-1, 20)[held].reshape(-1)
    metrics = shape.score_shapes(raw[clips], decoded[clips], codec.scale)
    wave = metrics["wave_nmse"].reshape(len(held), 20, 2).mean((1, 2))
    compact = hb_task_codec.export_head_on_waveforms(decoded[clips], codec, head)
    compact_risk = task.ridge.person_errors(compact[None], target[held], people[held])[0]
    ridge_losses = {}
    for view, values in features.items():
        scores = task.ridge.ridge_predictions(values[fit], values[held], target[fit], alpha)
        ridge_losses[view] = task.ridge.person_errors(scores, target[held], people[held])
    return compact_risk, ridge_losses, pd.DataFrame(dict(subject=people[held], wave=wave)).groupby("subject").wave.mean()


def choose(weights, by_weight, cfg):
    baseline = by_weight[False, 0.0]
    positive = min(weights[1:], key=lambda w: (-by_weight[False, w]["fit_cv_ba"], w))
    accepted = [w for w in weights[1:]
                if by_weight[False, w]["fit_cv_ba"] >= baseline["fit_cv_ba"] + cfg["minimum_ba_gain"]
                and by_weight[False, w]["fit_cv_wave"] <= baseline["fit_cv_wave"] + cfg["waveform_margin"]]
    selected = min(accepted, key=lambda w: (-by_weight[False, w]["fit_cv_ba"], w), default=0.0)
    return selected, positive


def checkpoints(schema, clip_waves, train_weight, train, mode, seed):
    indexed = lambda rows: (20 * rows[:, None] + np.arange(20)).reshape(-1)
    chosen = indexed(train)
    opts = schema["training"]
    result, __ = shape.codec.HBCodec.fit(clip_waves[chosen], train_weight[chosen], mode, seed,
                                         opts["max_iterations_per_book"], opts["extra_coarse_centered_loss_weight"])
    return result, chosen


def inner_selection(cfg, train_meta, raw, train_weight, eeg, gain, labels, mode, seed):
    people = train_meta.subject.to_numpy()
    target = np.eye(2)[labels]
    alpha = cfg["selection"]["ridge"]
    opts = cfg["optimizer"]
    weights = opts["loss_to_centers"]
    trial = [(False, w) for w in weights] + [(True, w) for w in weights[1:]]
    inner = {key: dict(compact_risk=0, ridge_losses={}, waves=[]) for key in trial}
    curves, fold_identity = [], []
    for fold, (fit, held) in enumerate(task.ridge.folds_for(train_meta, cfg["selection"]["folds"])):
        initial, rows = checkpoints(shape.config(), raw, train_weight, fit, mode, seed)
        fit_meta = train_meta.iloc[fit].reset_index(drop=True)
        draw = batches(fit_meta, opts, seed + 32 * fold)
        swapped = label_shuffle(fit_meta, labels[fit], seed + 217 + fold)
        fold_identity.append(dict(fit=sorted(set(people[fit])), held=sorted(set(people[held])),
                                  shuffled_fraction=float(np.mean(swapped != labels[fit]))))
        for shuffle, weight in trial:
            known = swapped if shuffle else labels[fit]
            fitted, head, losses = train_model(initial, raw[rows], known, draw, weight, opts)
            curves.extend(dict(row, fold=fold, shuffle=shuffle, weight=weight) for row in losses)
            error, ridges, waves = risks_and_fit(fitted, head, raw, gain, eeg, fit, held, target, people, alpha)
            book = inner[shuffle, weight]
            book["compact_risk"] += error
            for view, loss in ridges.items():
                book["ridge_losses"][view] = book["ridge_losses"].get(view, 0) + loss
            book["waves"].append(waves)
    d = len(np.unique(people))
    rows = {}
    for key, item in inner.items():
        if pd.concat(item["waves"]).index.nunique() != d:
            raise ValueError("inner validation failed to score each training person")
        rows[key] = dict(fit_cv_ba=1 - item["compact_risk"] / d,
                         fit_cv_wave=float(pd.concat(item["waves"]).mean()),
                         alpha={view: alpha[int(loss.argmin())] for view, loss in item["ridge_losses"].items()})
    return rows, curves, fold_identity


def evaluate_final(meta, eeg, gain, raw, model, head, alphas, seed, arm, mode, initial, arrays):
    labels = task.TASKS[meta.task.iloc[0]]["labels"]
    truth = meta.condition.map(labels.index).to_numpy()
    train = np.flatnonzero(meta.split.eq("train"))
    dev = np.flatnonzero(meta.split.eq("validation"))
    start = len(train) * 20
    ids, predicted, features = design(model, raw, gain, eeg)
    label = f"{mode}_{arm}"
    reference = initial.encode(raw[start:])
    if ids[start:].shape != reference.shape:
        raise ValueError("the fine-tuned codec changed the declared hard index structure")
    compact = hb_task_codec.export_head_on_waveforms(predicted[start:], model, head)
    estimates = [task.emit(meta, dev, truth, compact, label, seed, "compact_hb", labels,
                           head["weight"].size + 2)]
    for view, val in features.items():
        oh = np.eye(2)[truth[train]]
        fitted_ridge = utility.readout_state(val[train], oh, alphas[view])
        estimates.append(task.emit(meta, dev, truth, utility.predict_readout(val[dev], fitted_ridge),
                                   label, seed, view, labels=labels,
                                   parameters=fitted_ridge["coefficients"].size, trained=False))
        for key, value in fitted_ridge.items():
            arrays[f"{arm}_{view}_{key}"] = value
    measures = shape.score_shapes(raw[start:], predicted[start:], model.scale)
    records = meta.iloc[dev][["task", "dataset", "subject", "id"]].assign(arm=label, seed=seed)
    for metric in ["wave_nmse", "centered_nmse", "slope_mse"]:
        both = measures[metric].reshape(len(dev), 20, 2).mean(1)
        records[f"{metric}_HbO"], records[f"{metric}_HbR"] = both.T
    records["changed_clip_fraction"] = (ids[start:] != reference).any(axis=-1).reshape(len(dev), 20).mean(1)
    arrays.update({f"{arm}_{key}": val for key, val in (("coarse", model.coarse), ("local", model.local),
                   ("location", model.location), ("scale", model.scale), ("head_weight", head["weight"]),
                   ("head_bias", head["bias"]), ("held_ids", ids[start:]))})
    return estimates, records


def fit_bundle(cfg, identity, name, mode, seed, train, dev, eeg, gain, initial):
    began = time.monotonic()
    folder = OUTPUT / name / mode / str(seed)
    with owner_lock(folder):
        receipt = folder / "done.json"
        files = ("predictions.csv.gz", "measurements.csv", "models.npz", "learning.csv")
        if receipt.exists():
            readout = json.loads(receipt.read_text())
            if (readout["identity"] != identity
                    or any(readout["files"][f] != file_sha256(folder / f) for f in files)):
                raise ValueError("existing joint-codec fit changed identity")
            return folder
        tmeta, train_raw, weights, _ = train
        dmeta, dev_raw, _, _ = dev
        y = tmeta.condition.map(task.TASKS[name]["labels"].index).to_numpy()
        all_meta = pd.concat((tmeta, dmeta), ignore_index=True)
        all_raw = np.concatenate((train_raw, dev_raw))
        opts = cfg["optimizer"]
        selected_on, curves, fold_identity = inner_selection(cfg, tmeta, train_raw, weights, eeg[:len(tmeta)], gain,
                                                             y, mode, seed)
        use, force = choose(opts["loss_to_centers"], selected_on, cfg["selection"])
        schedule = dict(wave=(False, 0.0), selected=(False, use), positive=(False, force), shuffled=(True, force))
        common = batches(tmeta, opts, seed)
        swapped = label_shuffle(tmeta, y, seed + 217)
        results, measures, arrays, trained = [], [], {}, {}
        for variant, key in schedule.items():
            shuffle, weight = key
            if key not in trained:
                fitted, head, logs = train_model(initial, train_raw, swapped if shuffle else y, common, weight, opts)
                trained[key] = fitted, head
                curves.extend(dict(row, fold="final", shuffle=shuffle, weight=weight) for row in logs)
            fitted, head = trained[key]
            prediction, table = evaluate_final(all_meta, eeg, gain, all_raw, fitted, head,
                                                selected_on[key]["alpha"], seed, variant, mode, initial, arrays)
            results.extend(prediction)
            measures.append(table)
        pd.concat(results, ignore_index=True).to_csv(folder / files[0], index=False)
        pd.concat(measures, ignore_index=True).to_csv(folder / files[1], index=False)
        save_npz_atomic(folder / files[2], events=dmeta.id.to_numpy(dtype=str), **arrays)
        pd.DataFrame(curves).to_csv(folder / files[3], index=False)
        write_json(receipt, dict(identity=identity, task=name, mode=mode, seed=seed,
                                 selected_weight=use, best_positive_weight=force,
                                 true_vs_shuffled_changed_labels=float(np.mean(swapped != y)),
                                 optimizer_steps=opts["steps"],
                                 center_parameters=int(initial.local.size + initial.coarse.size), head_parameters=482,
                                 fold_identity=fold_identity,
                                 selection=[dict(shuffle=k[0], weight=k[1], **value) for k, value in selected_on.items()],
                                 files={f: file_sha256(folder / f) for f in files}, seconds=time.monotonic() - began))
        print(f"{name}/{mode}/{seed} selected {use:g} (positive {force:g}) in {time.monotonic()-began:.1f}s", flush=True)
        return folder


def paired_tables(people, waves, cfg):
    key = ["task", "dataset", "subject", "arm", "seed"]
    metrics = [k for k in waves.columns if k.endswith(("HbO", "HbR"))] + ["changed_clip_fraction"]
    subject_waves = waves.groupby(key, as_index=False)[metrics].mean()
    joined = people.merge(subject_waves, on=key, validate="many_to_one")
    records = []
    rng = np.random.default_rng(cfg["evaluation"]["bootstrap_seed"])
    for (name, view), table in joined.groupby(["task", "view"]):
        macro = table.groupby(["subject", "arm"])[["ba", "f1", *metrics]].mean()
        for mode in MODES:
            for arm, ref in (("selected", "wave"), ("positive", "wave"), ("positive", "shuffled")):
                a = macro.xs(f"{mode}_{arm}", level="arm")
                b = macro.xs(f"{mode}_{ref}", level="arm")
                if not a.index.equals(b.index):
                    raise ValueError("missing matched development person")
                delta = a - b
                indices = rng.integers(len(delta), size=(cfg["evaluation"]["bootstrap_draws"], len(delta)))
                for metric, d in delta.items():
                    values = d.to_numpy()
                    lo, hi = np.quantile(values[indices].mean(1), [.025, .975])
                    records.append(dict(task=name, view=view, mode=mode, arm=arm, reference=ref, metric=metric,
                                        delta=values.mean(), low=lo, high=hi, positive=int((values > 0).sum()),
                                        people=len(delta)))
    return joined, pd.DataFrame(records)


def render(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.4), sharex=True, sharey=True, layout="constrained")
    for row, (name, d) in enumerate(results.groupby("task")):
        subset = d.loc[d.view.eq("ridge_full")]
        for col, mode in enumerate(MODES):
            ax = axes[row, col]
            both = subset.groupby(["subject", "arm"])[["ba", "wave_nmse_HbO", "wave_nmse_HbR"]].mean()
            baseline = both.xs(f"{mode}_wave", level="arm")
            for arm, label, marker in (("selected", "Train-selected", "o"), ("positive", "Positive weight", "D")):
                change = both.xs(f"{mode}_{arm}", level="arm") - baseline
                wave = change[["wave_nmse_HbO", "wave_nmse_HbR"]].mean(axis=1)
                ax.scatter(-wave, 100 * change.ba, label=label, marker=marker, alpha=.72)
            ax.axhline(0, c="0.62", lw=.8)
            ax.axvline(0, c="0.62", lw=.8)
            ax.set_title(f"{'Mental arithmetic' if name == 'mental_arithmetic' else 'Word generation'} · "
                         f"{'2s local' if mode == 'local' else '6s whole/residual'}")
            ax.legend(frameon=False, fontsize=8)
    fig.supylabel("EEG + decoded Hb balanced accuracy change (points)")
    fig.supxlabel("Hb waveform NMSE reduction (color mean)")
    fig.savefig(OUTPUT / "joined_objective_tradeoff.png", dpi=220)
    plt.close(fig)


def run(jobs):
    cfg = config()
    with owner_lock(OUTPUT), threadpool_limits(limits=1):
        torch.set_num_threads(1)
        stamp, training, development, descriptors, gains, frozen, _ = utility.load_sources()
        previous = utility.OUTPUT / "summary.json"
        review = json.loads(previous.read_text())
        if review["status"] != "completed" or review["identity"] != stamp:
            raise ValueError("joined objective requires the exact completed integration review")
        lineage = dict(utility=stamp, predecessor=file_sha256(previous), config=file_sha256(CONFIG),
                       model=file_sha256(hb_task_codec.__file__), source=file_sha256(Path(__file__)))
        write_json(OUTPUT / "resolved.json", dict(config=cfg, lineage=lineage))
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            pending = [pool.submit(fit_bundle, cfg, lineage, name, mode, seed, training[name], development[name],
                                   descriptors[name][:, 0], gains[name], frozen[name, seed][mode])
                       for name, mode, seed in product(shape.DATASETS, MODES, shape.SEEDS)]
            folders = [job.result() for job in pending]
        people = task.people_scores(pd.concat([pd.read_csv(p / "predictions.csv.gz", dtype={"subject": str})
                                               for p in folders]))
        waves = pd.concat([pd.read_csv(p / "measurements.csv", dtype={"subject": str}) for p in folders])
        joined, comparisons = paired_tables(people, waves, cfg)
        report = [json.loads((p / "done.json").read_text()) for p in folders]
        refs = pd.read_csv(utility.OUTPUT / "mean_scores.csv")
        refs[refs.arm.isin(["raw_eeg", "raw_hb", "raw_wave", "local_decoded", "whole_residual_decoded"])].to_csv(
            OUTPUT / "inherited_references.csv", index=False,
        )
        joined.to_csv(OUTPUT / "people.csv", index=False)
        comparisons.to_csv(OUTPUT / "contrasts.csv", index=False)
        render(joined)
        fields = ["task", "mode", "seed", "selected_weight", "best_positive_weight", "seconds",
                  "center_parameters", "head_parameters", "true_vs_shuffled_changed_labels"]
        write_json(OUTPUT / "summary.json", dict(
            experiment=cfg["experiment_id"], status="completed", lineage=lineage, scope=cfg["scope"],
            development=review["development"], rate_bits_per_site_per_second=2,
            optimization=[{f: row[f] for f in fields} for row in report], paired=comparisons.to_dict("records"),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.command == "check":
        config()
        print("valid hard-code task/waveform protocol")
    elif not 1 <= args.jobs <= 3:
        parser.error("expect one to three independent CPU jobs")
    else:
        run(args.jobs)


if __name__ == "__main__":
    main()
