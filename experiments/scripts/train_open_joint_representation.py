"""Joint masked measured reconstruction and low-label task utility on the public panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import train_open_task_reader as base
from run_dual_component_tokenizer import owner_lock
from src.foundation import ordered_masked_representation as architecture
from src.utils.io import file_sha256, save_npz_atomic, write_json


DEFAULT = base.DEFAULT.with_name("open_joint_representation_v1.yaml")
OUTPUT = base.OUTPUT.with_name("joint_representation")
ARMS = ("self", "paired")
DIRECTION = ("eeg", "hb")
ATTRIBUTES = ({"alpha": (2,)}, {"hbo_mean": (0,), "hbr_mean": (1,), "hbo_slope": (4,), "hbr_slope": (5,)})
HIDDEN_WIDTH = 3


def contract(path):
    cfg = yaml.safe_load(path.read_text())
    upstream = base.read_config(base.DEFAULT)
    tr = cfg["training"]
    masks = cfg["masks"]
    starts = np.asarray(masks["starts"])
    if (cfg["experiment_id"] != "TK-OPEN-JOINT-REPRESENTATION-v1" or cfg["parent"] != base.DEFAULT.name
            or cfg["scope"] != upstream["scope"] or tuple(cfg["arms"]) != ARMS
            or (base.fixed.ROOT / cfg["output"]).resolve() != OUTPUT or masks["width_slots"] != HIDDEN_WIDTH
            or starts.shape != (4, 2) or not np.issubdtype(starts.dtype, np.integer)
            or starts.min() < 1 or starts.max() + HIDDEN_WIDTH >= 15
            or np.min(np.abs(starts[:, 0] - starts[:, 1])) < HIDDEN_WIDTH
            or len(set(tr["seeds"])) != 2 or tr["folds"] != 3
            or sorted(set(tr["epochs"])) != tr["epochs"] or min(tr["epochs"]) != 1
            or not 2 <= max(tr["epochs"]) <= 64 or not 1 <= tr["rank"] <= 16
            or min(tr["batch"], tr["clip"], tr["lr"], tr["nmse_tolerance"], min(tr["own_ridge"])) <= 0
            or tr["weight_decay"] < 0 or cfg["utility"]["labeled_people"] != [4, 8, "all"]
            or len(set(cfg["utility"]["subset_seeds"])) < 2 or min(cfg["utility"]["ridge"]) <= 0):
        raise ValueError("required measured, asynchronous public panel contract")
    return cfg, upstream


def data_view(values):
    return torch.from_numpy(values.transpose(0, 1, 3, 2, 4).reshape(len(values), 2, 15, 32).copy())


def visibility(patterns, mask_spec):
    slots = torch.arange(15).view(1, 1, 15)
    start = torch.as_tensor(mask_spec["starts"])[patterns, :, None]
    return (slots < start) | (slots >= start + mask_spec["width_slots"])


def hidden(values, visible):
    height = values.shape[-1]
    return values[~visible].reshape(len(values), 2, HIDDEN_WIDTH, height)


def normalize(features, fit):
    train = features[fit].to(torch.float64)
    mean = train.mean((0, 2), keepdim=True).to(torch.float32)
    scale = train.std((0, 2), correction=0, keepdim=True).to(torch.float32)
    scale = torch.where(scale > 1e-7, scale, 1)
    return (features - mean) / scale, mean, scale


def fresh(arm, rank, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return architecture.OrderedMaskedRepresentation(rank, use_partner=arm == "paired")


def episodes(indices, cfg):
    choices = len(cfg["masks"]["starts"])
    return np.repeat(indices, choices), np.tile(np.arange(choices), len(indices))


@torch.inference_mode()
def reconstruct(model, values, at, show, batch, *, source=None, disable=False):
    if len(at) == 0:
        raise ValueError("missing reconstruction episodes")
    if model is not None:
        model.eval()
    predictions = []
    for start in range(0, len(at), batch):
        use = slice(start, start + batch)
        event = values[at[use]]
        mask = show[use]
        if model is None:
            prediction = architecture.interpolate_visible(event, mask)
        else:
            donor = None if source is None else values[source[use]]
            prediction, _ = model(event, mask, donor=donor, disable_auxiliary=disable)
        predictions.append(hidden(prediction, mask))
    return torch.cat(predictions)


def mean_person_loss(model, features, meta, partition, cfg):
    at, mode = episodes(partition, cfg)
    visible = visibility(mode, cfg["masks"])
    truth = hidden(features[at], visible)
    fitted = reconstruct(model, features, at, visible, 128)
    scores = (fitted - truth).square().mean((1, 2, 3)).numpy()
    return pd.DataFrame(dict(subject=meta.subject.iloc[at], loss=scores)).groupby("subject").loss.mean()


def fit(task, arm, seed, phase, cfg, signature, meta, values, trained, checking, landmarks):
    t = cfg["training"]
    model = fresh(arm, t["rank"], seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    folder = OUTPUT / "models" / task / arm / f"seed_{seed}" / phase
    identity = dict(signature, arm=arm, seed=seed, fit=meta.id.iloc[trained].tolist(),
                    held=meta.id.iloc[checking].tolist(), landmarks=landmarks)
    with owner_lock(folder):
        checkpoint = folder / "checkpoint.pt"
        normalized, mean, scale = normalize(values, trained)
        curves, logs, starting_epoch = [], [], 1
        if checkpoint.exists():
            prior = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if prior["identity"] != identity:
                raise ValueError("checkpoint participant or source identity changed")
            curves, logs, starting_epoch = prior["curves"], prior["logs"], prior["epoch"] + 1
            model.load_state_dict(prior["model"])
            optimizer.load_state_dict(prior["optimizer"])
        train = meta.iloc[trained]
        counts = train.groupby("subject").id.transform("count").to_numpy()
        probs = 1 / (train.subject.nunique() * counts)
        for epoch in range(starting_epoch, landmarks[-1] + 1):
            model.train()
            ordered = base.ordered_draws(train, probs, seed, epoch)
            phase_rng = np.random.default_rng(np.random.SeedSequence([epoch, seed, 13273]))
            mode = phase_rng.integers(len(cfg["masks"]["starts"]), size=len(train))
            objective = 0.0
            for start in range(0, len(ordered), t["batch"]):
                chosen = slice(start, start + t["batch"])
                sample = normalized[ordered[chosen]]
                mask = visibility(mode[chosen], cfg["masks"])
                fitted, _ = model(sample, mask)
                loss = (hidden(fitted, mask) - hidden(sample, mask)).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite masked reconstruction objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"], error_if_nonfinite=True)
                optimizer.step()
                objective += float(loss.detach()) * len(sample)
            logs.append(dict(epoch=epoch, draws=len(ordered), masked_nmse=objective / len(ordered)))
            if epoch in landmarks and len(checking):
                for panel, indices in (("fit", trained), ("held", checking)):
                    scores = mean_person_loss(model, normalized, meta, indices, cfg)
                    curves.extend([dict(epoch=epoch, panel=panel, subject=p, nmse=float(v)) for p, v in scores.items()])
            base.write_state(checkpoint, dict(identity=identity, epoch=epoch, model=model.state_dict(),
                                               optimizer=optimizer.state_dict(), mean=mean, scale=scale,
                                               curves=curves, logs=logs))
        write_json(folder / "done.json", dict(status="completed", identity=identity,
                                             trainable_parameters=sum(p.numel() for p in model.parameters()),
                                             checkpoint_sha256=file_sha256(checkpoint), training=logs))
    return curves, model, normalized, mean, scale


def fit_networks(task, arm, seed, cfg, identity, meta, raw, checkpoint_epoch=None):
    torch.set_num_threads(1)
    values = data_view(raw)
    if checkpoint_epoch is not None:
        trained = np.flatnonzero(meta.split.eq("train"))
        fit(task, arm, seed, "final", cfg, identity, meta, values, trained, np.array([], dtype=int),
            [checkpoint_epoch])
        return []
    rows = []
    for fold, (train, held) in enumerate(base.ridge.folds_for(meta, cfg["training"]["folds"])):
        results, *_ = fit(task, arm, seed, f"fold_{fold}", cfg, identity, meta, values, train, held,
                          cfg["training"]["epochs"])
        rows.extend(dict(task=task, arm=arm, seed=seed, fold=fold, **row) for row in results)
        print(f"{task} {arm} seed={seed} grouped fold={fold} complete", flush=True)
    return rows


def own_ridge(meta, values, cfg):
    """Fit ridge correction to linear interpolation using only the visible own measurements."""
    train = np.flatnonzero(meta.split.eq("train"))
    held = np.flatnonzero(meta.split.eq("validation"))
    alpha = cfg["training"]["own_ridge"]
    masks = np.arange(len(cfg["masks"]["starts"]))
    eval_at, eval_mode = episodes(held, cfg)
    forecast = torch.empty(len(eval_at), 2, HIDDEN_WIDTH, 32)
    selected = []
    for i, mod in enumerate(DIRECTION):
        for mask_number in masks:
            mask = visibility(np.full(len(meta), mask_number), cfg["masks"])
            cv = np.zeros(len(alpha))
            for fit, validate in base.ridge.folds_for(meta, cfg["training"]["folds"]):
                normalized, _, _ = normalize(values, fit)
                interpolation = architecture.interpolate_visible(normalized, mask)
                shown = normalized[:, i].masked_fill(~mask[:, i, :, None], 0)
                residual = hidden(normalized - interpolation, mask)[:, i].flatten(1).numpy()
                score = base.ridge.ridge_predictions(shown[fit].numpy(), shown[validate].numpy(), residual[fit], alpha)
                error = np.square(score - residual[validate]).mean(2)
                person_mse = pd.DataFrame(error.T, index=meta.subject.iloc[validate]).groupby(level=0).mean()
                cv += person_mse.sum().to_numpy()
            best = alpha[int(cv.argmin())]
            normalized, _, _ = normalize(values, train)
            interpolation = architecture.interpolate_visible(normalized, mask)
            shown = normalized[:, i].masked_fill(~mask[:, i, :, None], 0)
            residual = hidden(normalized - interpolation, mask)[:, i].flatten(1)
            score = base.ridge.ridge_predictions(shown[train].numpy(), shown[held].numpy(),
                                                 residual[train].numpy(), [best])[0]
            correction = torch.from_numpy(score.reshape(-1, HIDDEN_WIDTH, 32)).to(torch.float32)
            forecast[eval_mode == mask_number, i] = hidden(interpolation, mask)[held, i] + correction
            selected.append(dict(modality=mod, pattern=int(mask_number), alpha=best,
                                 fit_cv_nmse=(cv / meta.subject.iloc[train].nunique()).tolist()))
    return forecast, selected


def reconstruct_metrics(fitted, truth, trial, task, arm, seed):
    delta = (fitted - truth).reshape(len(truth), 2, HIDDEN_WIDTH, 4, 8)
    rows = []
    for mod, name in enumerate(DIRECTION):
        x = delta[:, mod]
        metrics = {"all": x.square().mean((1, 2, 3)),
                   "within_gap_first_difference": x.diff(dim=1).square().mean((1, 2, 3))}
        metrics.update({k: x[..., indices].square().mean((1, 2, 3)) for k, indices in ATTRIBUTES[mod].items()})
        for attr, values in metrics.items():
            rows.append(trial.assign(task=task, arm=arm, seed=seed, modality=name, endpoint=attr, nmse=values.numpy()))
    return pd.concat(rows, ignore_index=True)


@torch.inference_mode()
def retained_models(task, meta, values, cfg):
    for arm in ARMS:
        for seed in cfg["training"]["seeds"]:
            path = OUTPUT / "models" / task / arm / f"seed_{seed}" / "final" / "checkpoint.pt"
            receipt = json.loads(path.with_name("done.json").read_text())
            if receipt["status"] != "completed" or receipt["checkpoint_sha256"] != file_sha256(path):
                raise ValueError("unverified final masked model")
            state = torch.load(path, weights_only=True, map_location="cpu")
            train = np.flatnonzero(meta.split.eq("train"))
            normalized, mean, scale = normalize(values, train)
            torch.testing.assert_close(state["mean"], mean, rtol=0, atol=0)
            torch.testing.assert_close(state["scale"], scale, rtol=0, atol=0)
            model = fresh(arm, cfg["training"]["rank"], seed)
            model.load_state_dict(state["model"])
            model.eval()
            encoded = torch.cat([model(batch, torch.ones(batch.shape[:3], dtype=torch.bool))[1]
                                 for batch in normalized.split(128)]).numpy()
            yield arm, seed, model, encoded


def label_subsets(meta, cfg):
    people = np.array(sorted(meta.loc[meta.split.eq("train"), "subject"].unique()))
    for seed in cfg["utility"]["subset_seeds"]:
        shuffled = np.random.default_rng(seed).permutation(people)
        for count in (4, 8):
            selected = sorted(shuffled[:count])
            yield seed, count, np.flatnonzero(meta.subject.isin(selected)), selected
    yield -1, len(people), np.flatnonzero(meta.split.eq("train")), people.tolist()


def utility(meta, values, retained, task, cfg):
    labels = base.TASKS[task]["labels"]
    observed = meta.condition.map(labels.index).to_numpy()
    onehot = np.eye(2)[observed]
    checking = np.flatnonzero(meta.split.eq("validation"))
    tr = np.flatnonzero(meta.split.eq("train"))
    penalty = cfg["utility"]["ridge"]
    sources = dict(raw={-1: values.numpy()})
    raw = values.numpy()
    rank = 2 * cfg["training"]["rank"]
    sources["pca"] = {-1: np.stack([raw[:, m] @ base.ridge.pca_basis(raw[:, m], tr, rank) for m in range(2)], 1)}
    for arm, seed, _, encoder_values in retained:
        sources.setdefault(arm, {})[seed] = encoder_values
    all_predictions, receipt = [], []
    for draw, count, train, people in label_subsets(meta, cfg):
        for arm, seeds in sources.items():
            for seed, representation in seeds.items():
                folds = 2 if count <= 8 else 3
                cv = np.zeros(len(penalty))
                for fit, held in base.ridge.folds_for(meta, folds, tr=train):
                    score = base.ridge.ridge_predictions(representation[fit], representation[held], onehot[fit], penalty)
                    cv += base.ridge.person_errors(score, onehot[held], meta.subject.to_numpy()[held])
                alpha = penalty[int(cv.argmin())]
                prediction = base.ridge.ridge_predictions(representation[train], representation[checking],
                                                         onehot[train], [alpha])[0]
                emitted = base.emit(meta, checking, observed, prediction, arm, seed, "full", labels,
                                    np.nan, trained=False)
                all_predictions.append(emitted.assign(label_draw=draw, labeled_people=count))
                receipt.append(dict(task=task, arm=arm, seed=seed, label_draw=draw, labeled_people=count,
                                    labeled_subjects=people, ridge=alpha, train_only_cv_ba=(1 - cv / count).tolist()))
    return pd.concat(all_predictions, ignore_index=True), receipt


def evaluate(task, meta, raw, cfg):
    torch.set_num_threads(1)
    folder = OUTPUT / task
    folder.mkdir(exist_ok=True)
    values = data_view(raw)
    train = np.flatnonzero(meta.split.eq("train"))
    check = np.flatnonzero(meta.split.eq("validation"))
    cohort, _, _ = normalize(values, train)
    at, pattern = episodes(check, cfg)
    show = visibility(pattern, cfg["masks"])
    truth = hidden(cohort[at], show)
    chosen = meta.iloc[at][base.EVENT_COLUMNS].copy().reset_index(drop=True).assign(pattern=pattern)
    retained = list(retained_models(task, meta, values, cfg))
    fit_own_ridge, own_selection = own_ridge(meta, values, cfg)
    outputs = {
        ("interpolation", -1): reconstruct(None, cohort, at, show, 128),
        ("own_ridge", -1): fit_own_ridge,
    }
    for arm, seed, model, _ in retained:
        outputs[arm, seed] = reconstruct(model, cohort, at, show, 128)
    partner = meta.donor_index.to_numpy()[at]
    match = partner >= 0
    for arm, seed, model, _ in retained:
        if arm == "paired" and match.any():
            outputs["donor", seed] = reconstruct(model, cohort, at[match], show[match], 128, source=partner[match])
            outputs["paired_matched", seed] = outputs[arm, seed][match]
            outputs["no_aux", seed] = reconstruct(model, cohort, at[match], show[match], 128, disable=True)
    metrics = []
    for (arm, seed), array in outputs.items():
        matched = arm in {"donor", "paired_matched", "no_aux"}
        out_meta, targets = (chosen.loc[match].reset_index(drop=True), truth[match]) if matched else (chosen, truth)
        metrics.append(reconstruct_metrics(array, targets, out_meta, task, arm, seed))
    prediction, ridge_receipt = utility(meta, values, retained, task, cfg)
    write_json(folder / "own_ridge_selection.json", own_selection)
    write_json(folder / "task_ridge_selection.json", ridge_receipt)
    chosen.assign(matched=match, donor_event=np.where(match, meta.id.iloc[partner.clip(0)].to_numpy(), "")).to_csv(
        folder / "reconstruction_support.csv", index=False)
    # Keep physical coordinates and exact scoring windows so images can be regenerated.
    _, mean, scale = normalize(values, train)
    export = {f"{arm}__{seed}": array.numpy() for (arm, seed), array in outputs.items()}
    save_npz_atomic(folder / "masked_predictions.npz", truth=truth.numpy(), mean=mean.numpy(), scale=scale.numpy(),
                    pattern=pattern, matched=match, **export)
    return pd.concat(metrics, ignore_index=True), prediction


def contrasts(rec, cls, upstream):
    generator = np.random.default_rng(upstream["evaluation"]["seed"])
    records = []
    for (task, mod, endpoint), group in rec.groupby(["task", "modality", "endpoint"]):
        means = group.groupby(["subject", "arm"]).nmse.mean().unstack()
        for arm, control in (("paired", "self"), ("paired", "interpolation"), ("paired", "own_ridge"),
                             ("paired_matched", "donor"), ("paired_matched", "no_aux"), ("self", "own_ridge")):
            difference = (means[control] - means[arm]).dropna().to_numpy()
            if not len(difference):
                continue
            sample = generator.integers(len(difference), size=(upstream["evaluation"]["bootstrap_draws"], len(difference)))
            lo, hi = np.quantile(difference[sample].mean(1), [.025, .975])
            records.append(dict(task=task, arm=arm, reference=control, modality=mod, endpoint=endpoint,
                                people=len(difference), mean_reduction=difference.mean(), lower=lo, upper=hi,
                                people_improving=int(np.sum(difference > 0))))
    tasks = []
    for (name, count), group in cls.groupby(["task", "labeled_people"]):
        means = group.groupby(base.PERSON + ["arm"])[["ba", "f1"]].mean().unstack()
        for ref in ("raw", "pca", "self"):
            delta = means.xs("paired", axis=1, level=1) - means.xs(ref, axis=1, level=1)
            delta["nll"] = np.nan
            tasks.extend(dict(labeled_people=int(count), **row)
                         for row in base.delta("paired", ref, name, "full", delta, upstream, generator))
    return pd.DataFrame(records), pd.DataFrame(tasks)


def plots(curves, marks, gains, tasks, cohorts, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for task, (meta, raw) in cohorts.items():
        folder = OUTPUT / task
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
        data = curves.loc[curves.task.eq(task) & curves.panel.eq("held")]
        for arm, parts in data.groupby("arm"):
            score = parts.groupby("epoch").nmse.mean()
            axes[0].plot(score.index, score, marker="o", label=arm)
        axes[0].set(title="Grouped training people", xlabel="Epoch", ylabel="Masked attribute NMSE", xscale="log")
        axes[0].legend()
        key = gains.loc[gains.task.eq(task) & gains.endpoint.eq("all") & gains.reference.ne("no_aux")
                        & gains.arm.ne("self")]
        for i, (name, values) in enumerate(key.groupby("modality")):
            values = values.set_index("reference").loc[["self", "interpolation", "own_ridge", "donor"]]
            y = np.arange(len(values)) + (i - .5) * .15
            error = np.maximum(0, np.stack((values.mean_reduction - values.lower,
                                           values.upper - values.mean_reduction)))
            axes[1].errorbar(values.mean_reduction, y, xerr=error, fmt="o", label=name)
        axes[1].axvline(0, color=".5", lw=1)
        axes[1].set(title="Reused development people", yticks=np.arange(4),
                    yticklabels=["self", "interpolation", "own ridge", "donor"],
                    xlabel="Paired model NMSE reduction")
        axes[1].legend()
        reads = tasks.loc[tasks.task.eq(task)]
        for arm, rows in reads.groupby("arm"):
            axes[2].plot(rows.labeled_people, 100 * rows.ba, marker="o", label=arm)
        axes[2].set(title="Task readout, reused development", xlabel="Labeled training people",
                    ylabel="Balanced accuracy (%)", xticks=sorted(reads.labeled_people.unique()))
        axes[2].legend(fontsize=8)
        fig.savefig(folder / "masked_reconstruction_and_label_utility.png", dpi=220)
        plt.close(fig)

        lookup = pd.read_csv(folder / "reconstruction_support.csv")
        values = data_view(raw).numpy()
        exact = pd.Series(np.arange(len(meta)), index=meta.id)
        sample_losses = marks.loc[marks.task.eq(task) & marks.modality.eq("hb") & marks.arm.eq("paired")
                                  & marks.endpoint.eq("all")].groupby(["id", "pattern"]).nmse.mean()
        hard_id, hard_pattern = sample_losses.idxmax()
        hard = lookup.loc[lookup.id.eq(hard_id) & lookup.pattern.eq(hard_pattern)].iloc[0]
        cases = pd.DataFrame([lookup.iloc[0], lookup.sample(1, random_state=1319).iloc[0], hard])
        cases = cases.assign(rule=["fixed", "seeded", "maximum Hb NMSE"])
        cases.to_csv(folder / "cases.csv", index=True, index_label="array_row")
        fig, axes = plt.subplots(2, 3, figsize=(12, 5), sharex=True, layout="constrained")
        with np.load(folder / "masked_predictions.npz", allow_pickle=False) as archive:
            methods = {"interpolation": archive["interpolation__-1"], "own ridge": archive["own_ridge__-1"]}
            for arm in ARMS:
                methods[arm] = np.mean([archive[f"{arm}__{seed}"] for seed in cfg["training"]["seeds"]], axis=0)
            shift = archive["mean"][0, 1, 0]
            scale = archive["scale"][0, 1, 0]
            times = -4 + 2 * np.arange(15)
            for j, (array_row, case) in enumerate(cases.iterrows()):
                event = values[exact[case.id], 1]
                position = cfg["masks"]["starts"][case.pattern][1]
                track = slice(position, position + HIDDEN_WIDTH)
                for attr, color in enumerate(("HbO", "HbR")):
                    ax = axes[attr, j]
                    ax.plot(times, event[:, attr], color=".27", label="measured", lw=1.25)
                    ax.axvspan(times[position] - 1, times[position + HIDDEN_WIDTH - 1] + 1, color=".93")
                    for name, estimate in methods.items():
                        ax.plot(times[track], estimate[array_row, 1, :, attr] * scale[attr] + shift[attr],
                                marker=".", label=name)
                    if attr == 0:
                        ax.set_title(f"{case.rule}\n{case.subject} / event {case.event}")
                    if j == 0:
                        ax.set_ylabel(color + " retained units")
                    if attr == 1:
                        ax.set_xlabel("Slot center relative to cue (s)")
        axes[0, 0].legend(fontsize=7)
        fig.savefig(folder / "two_color_fixed_random_hard.png", dpi=220)
        plt.close(fig)


def run(config, jobs):
    start = time.monotonic()
    cfg, upstream = contract(config)
    torch.set_num_threads(1)
    with owner_lock(OUTPUT):
        previous = json.loads((base.OUTPUT / "summary.json").read_text())
        if previous["status"] != "completed" or previous["experiment_id"] != upstream["experiment_id"]:
            raise ValueError("a completed admitted source descriptor panel is required")
        origin = previous["identity"]
        observed = base.signatures(base.DEFAULT)
        if {k: v for k, v in origin.items() if k != "head"} != {k: v for k, v in observed.items() if k != "head"}:
            raise ValueError("registered measured panel drift")
        identity = dict(source_summary=file_sha256(base.OUTPUT / "summary.json"),
                        source_descriptors=file_sha256(base.OUTPUT / "features.npz"),
                        script=file_sha256(__file__), model=file_sha256(architecture.__file__), config=file_sha256(config))
        write_json(OUTPUT / "resolved.json", dict(config=cfg, identity=identity,
                                                  cpu_affinity=sorted(os.sched_getaffinity(0)), processes=jobs))
        meta, raw = base.load_features(base.OUTPUT / "features.npz", origin)
        cohorts = {}
        for task in base.TASKS:
            rows = np.flatnonzero(meta.task.eq(task))
            ledger = meta.iloc[rows].copy().reset_index(drop=True)
            inverse = pd.Series(np.arange(len(rows)), index=rows)
            ledger["donor_index"] = ledger.donor_index.map(inverse).fillna(-1).astype(int)
            cohorts[task] = ledger, raw[rows]
        planned = [(name, arm, seed) for name in cohorts for arm in ARMS for seed in cfg["training"]["seeds"]]
        write_json(OUTPUT / "progress.json", dict(status="running", stage="grouped_masked_training"))
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("fork")) as pool:
            work = [pool.submit(fit_networks, task, arm, seed, cfg, identity, *cohorts[task])
                    for task, arm, seed in planned]
            curves = pd.DataFrame(row for future in work for row in future.result())
            want = curves.loc[curves.panel.eq("held")].groupby(["task", "arm", "epoch"]).nmse.mean()
            chosen = {}
            for key, section in want.groupby(level=(0, 1)):
                qualify = section[section.le(section.min() + cfg["training"]["nmse_tolerance"])]
                chosen[key] = int(qualify.index.get_level_values("epoch").min())
            if set(chosen) != {(n, a) for n, a, _ in planned}:
                raise ValueError("incomplete grouped masked reconstruction selection")
            curves.to_csv(OUTPUT / "learning_curves.csv.gz", index=False)
            write_json(OUTPUT / "progress.json", dict(status="running", stage="training_and_scoring"))
            work = [pool.submit(fit_networks, task, arm, seed, cfg, identity, *cohorts[task], chosen[task, arm])
                    for task, arm, seed in planned]
            for job in work:
                job.result()
            tests = [pool.submit(evaluate, task, *cohorts[task], cfg) for task in cohorts]
            scored, prediction = zip(*(test.result() for test in tests), strict=True)
        records = pd.concat(scored, ignore_index=True)
        predictions = pd.concat(prediction, ignore_index=True)
        pieces = [base.people_scores(rows).assign(labeled_people=count, label_draw=draw)
                  for (draw, count), rows in predictions.groupby(["label_draw", "labeled_people"])]
        people = pd.concat(pieces, ignore_index=True)
        physiology, task_table = contrasts(records, people, upstream)
        records.to_csv(OUTPUT / "episode_reconstruction.csv.gz", index=False)
        predictions.to_csv(OUTPUT / "task_predictions.csv.gz", index=False)
        people.to_csv(OUTPUT / "task_people.csv", index=False)
        physiology.to_csv(OUTPUT / "physiology_contrasts.csv", index=False)
        task_table.to_csv(OUTPUT / "task_contrasts.csv", index=False)
        task_means = people.groupby(["task", "arm", "labeled_people"])[["ba", "f1"]].mean().reset_index()
        reconstruction = (records.groupby(["task", "arm", "modality", "endpoint", "subject"]).nmse.mean()
                          .groupby(level=(0, 1, 2, 3)).mean().reset_index())
        plots(curves, records, physiology, task_means, cohorts, cfg)
        out = dict(status="completed", experiment_id=cfg["experiment_id"], identity=identity,
                   training_epochs=[dict(task=task, arm=arm, epochs=epochs) for (task, arm), epochs in chosen.items()],
                   population=previous["population"], reconstruction=reconstruction.to_dict("records"),
                   task=task_means.to_dict("records"), seconds=time.monotonic() - start)
        write_json(OUTPUT / "summary.json", out)
        write_json(OUTPUT / "progress.json", dict(status="completed", stage="development_scored"))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT, type=Path)
    parser.add_argument("--jobs", default=4, type=int)
    args = parser.parse_args()
    if not 2 <= args.jobs <= 6 or args.jobs > len(os.sched_getaffinity(0)):
        parser.error("invalid worker or CPU-affinity budget")
    summary = run(args.config, args.jobs)
    print(json.dumps(dict(status=summary["status"], seconds=summary["seconds"])))
