"""Train a shared lag scorer directly on matched, short-outage Hb trial contrasts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch
import yaml

import train_open_lag as preceding
from run_dual_component_tokenizer import owner_lock
from src.foundation.open_lag import LagResidual
from src.utils.io import file_sha256, save_npz_atomic


ROOT = preceding.ROOT
CONFIG = preceding.CONFIG.with_name("open_lag_contrast_v2.yaml")
OUTPUT = preceding.OUTPUT.with_name("lag_contrast_v2_1")
TASKS = preceding.TASKS
SPLITS = ("train", "validation")
ARMS = ("paired", "hb_only", "donor_fit")
GROUPS = ["dataset", "task", "split", "subject", "record", "condition"]
CLOCKS = ["eeg_start", "hb_start"]
FIT = {}


def read_config(path=CONFIG):
    cfg = yaml.safe_load(path.read_text())
    public = preceding.read_config()
    support = dict(public["support"], gap_s=[5, 9], eeg_offsets_s=[1, 2, 4, 6, 8])
    fit = cfg["training"]
    if (cfg["experiment_id"] != "TK-OPEN-LAG-CONTRAST-v2" or (ROOT / cfg["output"]).resolve() != OUTPUT
            or (ROOT / cfg["export_recovery_from"]).resolve() != OUTPUT.with_name("lag_contrast")
            or cfg["tasks"] != TASKS or tuple(cfg["arms"]) != ARMS
            or cfg["scope"] != public["scope"] or support != cfg["support"]
            or cfg["panel_contract"] != public["panel_contract"] or cfg["predecessor"] != public["experiment_id"]
            or cfg["scoring"]["primary"] != ["hb_only", "paired_donor", "donor_fit"]
            or sorted(set(fit["epochs"])) != fit["epochs"] or len(fit["epochs"]) < 3
            or len(set(fit["seeds"])) < 2 or fit["person_folds"] < 2 or fit["batch"] < 1
            or min(fit["lr"], fit["hb_width"], fit["eeg_heads"], fit["eeg_head_width"], *fit["ridge_penalties"]) <= 0
            or cfg["resources"] != dict(workers=4, torch_threads=1, blas_threads=1)):
        raise ValueError("open lag contrast requires its guarded public short-outage contract")
    return cfg


def load_training_measurements():
    """Verify the owning fixed panel and open exactly its public training part."""
    fixed = preceding.fixed
    fixed.validate()
    record = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    if record["status"] != "completed" or record["identity"] != fixed.panel_identity():
        raise ValueError("retained fixed panel changed")
    meta = fixed.ledger()
    meta = meta.loc[meta.split.eq("train")].reset_index(drop=True)
    with np.load(fixed.PANEL_DIR / "train.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["events"], meta.id.to_numpy())
        hb = torch.from_numpy(archive["hb"])
        scale = torch.from_numpy(archive["scale"])
    return dict(m=meta, raw=(None, hb), scale=scale, gains=record["gains"])


def matched_blocks(meta, task, minimum_s, seed):
    """Use four nonoverlapping windows per matched block and every event at most once within task/condition."""
    panel = meta.loc[meta.task.eq(task)]
    if (panel.id.duplicated().any() or set(panel.dataset) != {TASKS[task]}
            or not set(panel.split) <= set(SPLITS) or not np.isfinite(panel[CLOCKS].to_numpy(dtype=float)).all()):
        raise ValueError(f"unverified public target ledger for {task}")
    pairs = []
    rejected = []
    for keys, rows in panel.groupby(GROUPS, sort=True):
        ordered = rows.sort_values([*CLOCKS, "id"])
        eligible, prev = [], None
        for ix, c1, c2 in ordered[CLOCKS].itertuples(index=True, name=None):
            clocks = np.array([c1, c2])
            if prev is not None and np.any(clocks - prev < minimum_s):
                rejected.append((ix, "overlaps_chronologically_preceding_retained_window"))
                continue
            eligible.append(ix)
            prev = clocks
        terminal = len(eligible) // 4 * 4
        rejected.extend((ix, "fewer_than_four_disjoint_remaining") for ix in eligible[terminal:])
        for start in range(0, terminal, 4):
            block = np.array(eligible[start:start + 4]).reshape(2, 2)
            first_id = meta.loc[block[0, 0], "id"]
            key = int.from_bytes(hashlib.blake2b(first_id.encode(), digest_size=8).digest(), "little")
            rng = np.random.default_rng([seed, key])
            for i, flip in enumerate(rng.integers(0, 2, 2)):
                if flip:
                    block[i] = block[i, ::-1]
            for i in (0, 1):
                rows_ab, donors = block[i], block[1 - i]
                ids = meta.loc[np.r_[rows_ab, donors], "id"].to_list()
                pairs.append(dict(zip(GROUPS, keys), block=first_id, half=(start // 4) % 2, pair=i,
                                  a=int(rows_ab[0]), b=int(rows_ab[1]), donor_a=int(donors[0]), donor_b=int(donors[1]),
                                  event_a=ids[0], event_b=ids[1], eeg_donor_a=ids[2], eeg_donor_b=ids[3]))
    pairs = pd.DataFrame(pairs)
    exclusions = pd.DataFrame(rejected, columns=["row", "reason"]).set_index("row").join(meta[GROUPS + ["id", *CLOCKS]])
    taken = pairs[["a", "b"]].to_numpy().flatten()
    if (len(np.unique(taken)) != len(taken) or not np.array_equal(np.sort(np.r_[taken, exclusions.index]), np.sort(panel.index))
            or (pairs.groupby("block").size() != 2).any()):
        raise ValueError("incomplete or duplicate matched trial blocks")
    kept = set(pairs.subject)
    if set(panel.subject) != kept:
        print(f"{task} people without complete blocks: {sorted(set(panel.subject) - kept)}", flush=True)
    return pairs, exclusions


def optical_features(hb, support):
    """Optical history covers ten seconds before the gap. Later samples provide targets only."""
    seconds, hidden, _ = preceding.grid(support)
    samples = support["sample_rates_hz"][1]
    wave = hb.reshape(len(hb), 4, len(seconds), samples, 2).permute(0, 2, 3, 1, 4).contiguous()
    history = wave[:, seconds < support["gap_s"][0]]
    reference = history[:, :5].mean((1, 2), keepdim=True)
    shown = history - reference
    means = shown.mean(2)
    time_seconds = (torch.arange(samples, dtype=hb.dtype) - (samples - 1) / 2) / samples
    slopes = torch.einsum("btsic,s->btic", shown, time_seconds) / time_seconds.square().sum()
    feature = torch.cat((means, slopes), dim=-1)
    grouped = feature.unflatten(1, (5, 2)).mean(2)
    grouped = torch.cat((grouped, (grouped[..., 2] - grouped[..., 3]).unsqueeze(-1)), dim=-1)
    target = (wave[:, hidden] - reference).mean(2).flatten(-2)
    last_level = means[:, -2:].mean(1).flatten(-2)[:, None].expand_as(target)
    return dict(visible=feature.flatten(1), hb_only=grouped.flatten(-2), target=target,
                persistence=last_level, wave=(wave[:, :14] - reference).flatten(1, 2))


def difference(values):
    return values[:, 0] - values[:, 1]


def materialize(panel, task, cfg, *, with_eeg):
    support = cfg["support"]
    meta, excluded = matched_blocks(panel["m"], task, support["donor_minimum_s"], cfg["scoring"]["seed"])
    event_rows = meta[["a", "b"]].to_numpy()
    positions = event_rows.ravel()
    donor_rows = pd.Series(np.arange(len(positions)), index=positions).loc[meta[["donor_a", "donor_b"]].to_numpy().ravel()]
    donor_rows = donor_rows.to_numpy().reshape(-1, 2)
    parts = {}
    for rows in np.array_split(positions, int(np.ceil(len(positions) / 96))):
        hb = preceding.samples_in_units(panel["raw"][1][rows], panel["scale"][rows, 1], panel["m"].iloc[rows], 1, panel)
        block = optical_features(hb, support)
        if with_eeg:
            eeg = preceding.samples_in_units(panel["raw"][0][rows], panel["scale"][rows, 0], panel["m"].iloc[rows], 0, panel)
            block["paired"] = preceding.eeg_lag_features(eeg, support)
        for key, arr in block.items():
            if not torch.isfinite(arr).all():
                raise ValueError(f"nonfinite {task} {key}")
            parts.setdefault(key, []).append(arr)
    data = {field: torch.cat(parts[field]).unflatten(0, (-1, 2)) for field in parts}
    for name in ("target", "persistence"):
        data[name] = difference(data[name])
    if with_eeg:
        paired = data["paired"]
        data["donor_fit"] = paired.flatten(0, 1)[donor_rows]
        data["hb_only"] = data["hb_only"][:, :, None].expand_as(paired)
        ids = panel["m"].id.iloc[positions].to_numpy()
        data["paired_scramble"] = preceding.scramble_lags(paired.flatten(0, 1), ids,
                                                         cfg["scoring"]["seed"]).unflatten(0, (-1, 2))
    return meta, excluded, data


def rescale(values):
    sd = values.std((0, 1), correction=0)
    if not (torch.isfinite(sd) & (sd > 0)).all():
        raise ValueError("missing fit-person contrast variance")
    return sd


def correlation(x, y):
    if len(x) < 2 or min(np.std(x), np.std(y)) <= np.finfo(float).eps:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def reliability(meta, data):
    """Compare measured residual moments between disjoint within-stratum blocks."""
    if set(meta.split) != {"train"}:
        raise ValueError("measurement reliability is training-only")
    scale = rescale(data["target"])
    residual = ((data["target"] - data["persistence"]) / scale).flatten(1).numpy().astype(float)
    groups, covariances, energies = [], {0: [], 1: []}, {0: [], 1: []}
    triu = np.triu_indices(residual.shape[-1], 1)
    for keys, sub in meta.groupby(GROUPS, sort=True):
        values = {i: residual[sub.index[sub.half.eq(i)]] for i in (0, 1)}
        row = dict(zip(GROUPS, keys), pairs_half0=len(values[0]), pairs_half1=len(values[1]), admitted=bool(min(map(len, values.values()))))
        if row["admitted"]:
            for half, items in values.items():
                energy = float(np.square(items).mean())
                row[f"energy_half{half}"] = energy
                covariances[half].append(items.T @ items / len(items))
                energies[half].append(energy)
        groups.append(row)
    covariance = {half: np.stack(values).mean(0) if values else np.zeros((residual.shape[-1],) * 2)
                  for half, values in covariances.items()}
    summary = dict(groups=len(groups), groups_with_disjoint_halves=len(energies[0]),
                   people=int(meta.subject.nunique()), pairs=len(meta),
                   residual_energy_across_groups=correlation(energies[0], energies[1]),
                   mean_covariance_off_diagonal_across_halves=correlation(covariance[0][triu], covariance[1][triu]),
                   mean_residual_power_profile_across_halves=correlation(covariance[0].diagonal(), covariance[1].diagonal()))
    return summary, pd.DataFrame(groups), covariance


def model_for(data, cfg):
    fit = cfg["training"]
    _, _, seconds, offsets, eeg_inputs = data["paired"].shape
    return LagResidual(data["visible"].shape[-1], eeg_inputs, seconds, data["target"].shape[-1], offsets,
                       fit["hb_width"], fit["eeg_heads"], fit["eeg_head_width"])


def transforms(data, arm, fit):
    return dict(scale=rescale(data["target"][fit]), optical=preceding.moments(data["visible"][fit], (0, 1)),
                source=preceding.moments(data[arm][fit], (0, 1, 2, 3)))


def predict_delta(model, visible, source, stats):
    o_mean, o_std = stats["optical"]
    s_mean, s_std = stats["source"]
    outputs = model(((visible - o_mean) / o_std).flatten(0, 1), ((source - s_mean) / s_std).flatten(0, 1))
    return difference(outputs.unflatten(0, (-1, 2)))


def predictions(model, data, stats, rows, arm):
    return data["persistence"][rows] + predict_delta(model, data["visible"][rows], data[arm][rows], stats) * stats["scale"]


def nmse(estimate, observed, scale):
    return ((estimate - observed) / scale).square()


def macro(error, subjects):
    return float(pd.Series(error.flatten(1).mean(1).numpy()).groupby(subjects.to_numpy(), sort=False).mean().mean())


def train(model, data, meta, training, seed, arm, fit, held, landmarks):
    stats = transforms(data, arm, fit)
    target = (data["target"] - data["persistence"]) / stats["scale"]
    weights = preceding.person_weights(meta, fit)
    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"])
    curves = []
    for epoch in range(1, landmarks[-1] + 1):
        model.train()
        for slots in torch.randperm(len(fit), generator=gen).split(training["batch"]):
            rows = fit[slots.numpy()]
            out = predict_delta(model, data["visible"][rows], data[arm][rows], stats)
            loss = ((out - target[rows]).square().mean((1, 2)) * weights[slots]).sum() / training["batch"]
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite contrast training loss in {arm} at {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        if epoch in landmarks:
            model.eval()
            with torch.inference_mode():
                rec = {"epoch": epoch}
                for kind, rows in (("fit", fit), ("held", held)):
                    if rows is not None:
                        err = nmse(predictions(model, data, stats, rows, arm), data["target"][rows], stats["scale"])
                        rec[kind] = macro(err, meta.subject.iloc[rows])
                curves.append(rec)
    return stats, optimizer.state_dict(), curves


def ridge_fit(data, meta, fit, held, penalty):
    design = difference(data["visible"])
    scale = rescale(data["target"][fit])
    std = preceding.moments(design[fit], 0)[1]
    response = (data["target"] - data["persistence"]) / scale
    # With no intercept, changing the orientation flips the predicted contrast.
    model = Ridge(alpha=penalty * len(fit), fit_intercept=False)
    model.fit((design[fit] / std).numpy(), response[fit].flatten(1).numpy(),
              sample_weight=preceding.person_weights(meta, fit).numpy())
    residual = torch.from_numpy(model.predict((design[held] / std).numpy())).reshape_as(response[held])
    estimates = data["persistence"][held] + residual * scale
    return estimates, dict(coef=model.coef_, optical_sd=std.numpy(), target_sd=scale.numpy())


def fit_job(task, phase, fold, seed, arm, landmarks):
    cfg = FIT["cfg"]
    meta, data, folds, public = FIT[task]
    fit, held = public if phase == "final" else folds[fold]
    path = OUTPUT / "fits" / task / phase / f"{fold}_{seed}_{arm}"
    path.mkdir(parents=True, exist_ok=True)
    done = path / "done.json"
    if done.exists():
        result = json.loads(done.read_text())
        if (result["status"], result["landmarks"]) != ("completed", landmarks):
            raise ValueError(f"changed contrast fit budget at {path}")
        if any(file_sha256(path / name) != checksum for name, checksum in result["content"].items()):
            raise ValueError(f"changed contrast fit content at {path}")
        return result
    started = time.monotonic()
    torch.manual_seed(seed)
    model = model_for(data, cfg)
    stats, optimizer, curves = train(model, data, meta, cfg["training"], seed, arm, fit,
                                     None if phase == "final" else held, landmarks)
    content = {}
    if phase == "final":
        model.eval()
        with torch.inference_mode():
            out = predictions(model, data, stats, held, arm)
            values = {arm: out.numpy()}
            if arm == "paired":
                values.update(paired_donor=predictions(model, data, stats, held, "donor_fit").numpy(),
                              paired_scramble=predictions(model, data, stats, held, "paired_scramble").numpy())
                reverse = predict_delta(model, data["visible"][held].flip(1), data[arm][held].flip(1), stats)
                reverse = data["persistence"][held] - reverse * stats["scale"]
                if not torch.equal(reverse, out):
                    torch.testing.assert_close(reverse, out, atol=1e-6, rtol=1e-5)
        if not all(np.isfinite(item).all() for item in values.values()):
            raise ValueError("nonfinite paired prediction")
        preceding.fixed.checkpoint(path / "model.pt", dict(model=model.state_dict(), optimizer=optimizer,
                                                          epoch=landmarks[-1], inputs=stats))
        save_npz_atomic(path / "predictions.npz", events=meta[["event_a", "event_b"]].iloc[held].to_numpy(dtype=str),
                        scale=stats["scale"].numpy(), **values)
        content = {name: file_sha256(path / name) for name in ("model.pt", "predictions.npz")}
    row = dict(status="completed", task=task, phase=phase, arm=arm, seed=seed, fold=fold, landmarks=landmarks,
               curves=curves, content=content, fit_rows=len(fit), held_rows=len(held),
               fit_people=sorted(set(meta.subject.iloc[fit])), held_people=sorted(set(meta.subject.iloc[held])),
               updates=int(landmarks[-1] * np.ceil(len(fit) / cfg["training"]["batch"])),
               trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               seconds=time.monotonic() - started, fit_path=str(path.relative_to(ROOT)))
    preceding.write_atomic(done, row)
    return row


def fit_many(executor, phase, cfg, budget):
    folds = (-1,) if phase == "final" else range(cfg["training"]["person_folds"])
    jobs = [executor.submit(fit_job, task, phase, fold, seed, arm, budget[task])
            for task, fold, seed, arm in product(TASKS, folds, cfg["training"]["seeds"], ARMS)]
    rows = []
    for job in as_completed(jobs):
        result = job.result()
        rows.append(result)
        print(f"{result['task']} {phase} fold={result['fold']} seed={result['seed']} {result['arm']} "
              f"epochs={result['landmarks'][-1]} updates={result['updates']} seconds={result['seconds']:.2f}", flush=True)
    return sorted(rows, key=lambda row: (row["task"], row["fold"], row["seed"], row["arm"]))


def choose_ridge(meta, data, folds, penalties):
    by_penalty = {}
    for penalty in penalties:
        scores = []
        for fit, held in folds:
            estimate, state = ridge_fit(data, meta, fit, held, penalty)
            error = nmse(estimate, data["target"][held], torch.from_numpy(state["target_sd"]))
            score = float(macro(error, meta.subject.iloc[held]))
            scores.append((score, meta.subject.iloc[held].nunique()))
        by_penalty[penalty] = float(np.average([score for score, _ in scores], weights=[people for _, people in scores]))
    return min(by_penalty, key=by_penalty.get), by_penalty


def evaluate(task, fits, cfg):
    meta, data, folds, (fit, held) = FIT[task]
    m = meta.iloc[held].reset_index(drop=True)
    path = OUTPUT / task
    path.mkdir(exist_ok=True)
    m.to_csv(path / "pairs.csv", index=False)
    ids = m[["event_a", "event_b"]].to_numpy(dtype=str)
    target = data["target"][held]
    wave = data["wave"][held].numpy()
    scales = rescale(data["target"][fit])
    penalty, tune = choose_ridge(meta, data, folds, cfg["training"]["ridge_penalties"])
    ridge, ridge_state = ridge_fit(data, meta, fit, held, penalty)
    save_npz_atomic(path / "ridge.npz", penalty=penalty, **ridge_state)
    models = {}
    for record in fits:
        if record["task"] != task:
            continue
        seed = record["seed"]
        with np.load(ROOT / record["fit_path"] / "predictions.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["events"], ids)
            np.testing.assert_array_equal(f["scale"], scales.numpy())
            models.setdefault(seed, {}).update({key: f[key] for key in f.files if key not in ("events", "scale")})
    seeds = cfg["training"]["seeds"]
    methods = {name: np.stack([models[s][name] for s in seeds]) for name in models[seeds[0]]}
    methods.update(persistence=np.repeat(data["persistence"][held].numpy()[None], len(seeds), axis=0),
                   history_ridge=np.repeat(ridge.numpy()[None], len(seeds), axis=0))
    save_npz_atomic(path / "measurements.npz", events=ids, target=target.numpy(), wave=wave, target_sd=scales.numpy(),
                    seeds=seeds, **methods)
    rows = []
    for i, seed in enumerate(seeds):
        for method, value in methods.items():
            errors = nmse(torch.from_numpy(value[i]), target, scales).reshape(len(m), 4, 4, 2).numpy()
            for person, selected in m.groupby("subject", sort=True):
                for loc in ("all", *range(4)):
                    site = slice(None) if loc == "all" else [loc]
                    for color, c in (("both", slice(None)), ("HbO", [0]), ("HbR", [1])):
                        rows.append(dict(task=task, subject=person, seed=seed, method=method, site=loc, color=color,
                                         nmse=float(errors[selected.index][:, :, site][..., c].mean()), pairs=len(selected)))
    people = pd.DataFrame(rows)
    people.to_csv(path / "person_scores.csv", index=False)
    return m, target, wave, scales, methods, people, dict(penalty=penalty, held_training_person_nmse=tune)


def summarize(people, cfg, task):
    effect = people[people.site.eq("all") & people.color.eq("both")]
    wide = effect.pivot(index=["subject", "seed"], columns="method", values="nmse")
    mean = wide.groupby(level="subject").mean()
    rng = np.random.default_rng(cfg["scoring"]["seed"])
    ix = rng.integers(0, len(mean), (cfg["scoring"]["bootstrap_people"], len(mean)))
    result = []
    for ref in cfg["scoring"]["references"]:
        values = mean[ref] - mean.paired
        ci = np.quantile(values.to_numpy()[ix].mean(1), (0.025, 0.975))
        row = dict(reference=ref, reference_nmse=float(mean[ref].mean()), paired_nmse=float(mean.paired.mean()),
                   delta_nmse=float(values.mean()), person_bootstrap_95=ci.tolist(), positive_people=int((values > 0).sum()),
                   seed_delta_nmse={int(seed): float((group[ref] - group.paired).mean())
                                    for seed, group in wide.groupby(level="seed")})
        if task == "wg" and "VP002" in values.index:
            row.update(vp002_delta_nmse=float(values.loc["VP002"]), without_vp002_delta_nmse=float(values.drop("VP002").mean()))
        result.append(row)
    primary = [row for row in result if row["reference"] in cfg["scoring"]["primary"]]
    return result, all(row["delta_nmse"] >= cfg["scoring"]["practical_margin_nmse"] and
                       min(row["seed_delta_nmse"].values()) > 0 for row in primary)


def render(task, result, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta, target, wave, scale, method, people, _ = result
    person = meta.subject
    error = nmse(torch.from_numpy(method["hb_only"][0]), target, scale).mean((1, 2)).numpy()
    rng = np.random.default_rng(cfg["scoring"]["seed"])
    cases = {"fixed": 0}
    for name, ids in (("random", rng.permutation(len(meta))), ("difficult", np.argsort(-error, kind="stable"))):
        chosen = set(person.iloc[list(cases.values())])
        cases[name] = int(next(i for i in ids if person.iloc[i] not in chosen))
    first_site = preceding.fixed.expanded.CFG["sites"][task][1][0]
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.4), layout="constrained")
    gap_x = np.arange(5.5, 9, 1)
    x = np.arange(140) / 10 - 5
    styles = {"hb_only": ("Fitted Hb", "#4477aa", ":"), "paired": ("Paired EEG", "#228833", "-"),
              "paired_donor": ("Intact EEG donor", "#cc6677", "-."), "history_ridge": ("Hb history ridge", "#777777", "--")}
    for (name, row), axs in zip(cases.items(), axes, strict=True):
        for j, ax in enumerate(axs):
            ax.axvspan(5, 9, color="#f2eee5", label="Hb outage")
            ax.plot(x, wave[row, 0, :, 0, j] - wave[row, 1, :, 0, j], color="black", label="Measured A − B")
            for arm, (label, color, style) in styles.items():
                ax.plot(gap_x, method[arm][0, row, :, j], color=color, ls=style, marker="o", ms=3, label=label)
            ax.set_title(f"{name.title()} | {person.iloc[row]} | {preceding.COLOR[j]}")
            ax.set_ylabel("µM" if task == "wg" else "relative concentration")
            ax.grid(alpha=.18)
    for ax in axes[-1]:
        ax.set_xlabel("Seconds relative to each event marker")
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle(f"{task} | {first_site} | Trial contrast A − B | Independent vertical scales")
    fig.savefig(OUTPUT / task / "waveforms.png", dpi=200)
    plt.close(fig)
    records = [dict(case=name, site=first_site, hb_only_pair_nmse=float(error[i]),
                    **meta.iloc[i][["subject", "event_a", "event_b", "eeg_donor_a", "eeg_donor_b"]].to_dict())
               for name, i in cases.items()]
    pd.DataFrame(records).to_csv(OUTPUT / task / "examples.csv", index=False)
    score = people[people.site.eq("all") & people.color.eq("both")].groupby(["subject", "method"]).nmse.mean().unstack()
    contrasts = ["history_ridge", "hb_only", "paired_donor", "donor_fit", "paired_scramble"]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for key, row in score.iterrows():
        ax.plot(range(len(contrasts)), row[contrasts] - row.paired, "o-", label=key)
    ax.set(xticks=range(len(contrasts)), xticklabels=["Hb history ridge", "Fitted Hb", "Intact EEG donor",
           "Fitted EEG donor", "Shuffled lag order"], title=f"{task} | each line is one person", ylabel="Reference − paired NMSE")
    ax.tick_params(axis="x", rotation=15)
    ax.axhline(0, color="black", lw=1)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=.18)
    fig.savefig(OUTPUT / task / "paired_effects.png", dpi=200)
    plt.close(fig)


def evidence_identity(config_path):
    fixed = preceding.fixed
    sources = (Path(__file__), Path(preceding.__file__), ROOT / "src/foundation/open_lag.py", Path(fixed.__file__))
    return dict(config_sha256=file_sha256(config_path), panel=fixed.panel_identity(),
                train_sha256=file_sha256(fixed.PANEL_DIR / "train.npz"),
                sources={str(path.relative_to(ROOT)): file_sha256(path) for path in sources})


def run_reliability(cfg, identity, runtime):
    panel = load_training_measurements()
    results = {}
    for task in TASKS:
        meta, excluded, data = materialize(panel, task, cfg, with_eeg=False)
        details, groups, covariance = reliability(meta, data)
        groups.to_csv(OUTPUT / f"{task}_reliability_groups.csv", index=False)
        save_npz_atomic(OUTPUT / f"{task}_reliability_covariance.npz", half0=covariance[0], half1=covariance[1])
        details["events_excluded"] = len(excluded)
        results[task] = details
        print(f"{task} training reliability: {json.dumps(details)}", flush=True)
    preceding.write_atomic(OUTPUT / "reliability.json", dict(status="completed", identity=identity, tasks=results, runtime=runtime))


def run_fit(cfg, identity, runtime):
    prefit = json.loads((OUTPUT / "reliability.json").read_text())
    if prefit["status"] != "completed" or prefit["identity"] != identity:
        raise ValueError("training-only reliability must precede the matching development replay")
    fixed = preceding.fixed
    validation_checksum = file_sha256(fixed.PANEL_DIR / "validation.npz")
    path = OUTPUT / "status.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    if previous and (previous["identity"] != identity or previous["validation_sha256"] != validation_checksum):
        raise ValueError("completed or partial fit used a different source or development array")
    if previous.get("status") == "completed":
        return
    status = dict(status="running", identity=identity, validation_sha256=validation_checksum, runtime=runtime)
    preceding.write_atomic(path, status)
    start = time.monotonic()
    try:
        panel = fixed.load_panel()
        FIT["cfg"] = cfg
        denominators = {}
        for task in TASKS:
            meta, excluded, data = materialize(panel, task, cfg, with_eeg=True)
            folds, public = preceding.panel_folds(meta, cfg["training"]["person_folds"])
            FIT[task] = meta, data, folds, public
            meta.to_csv(OUTPUT / f"{task}_admitted_pairs.csv", index=False)
            excluded.to_csv(OUTPUT / f"{task}_exclusions.csv", index=False)
            denominators[task] = {split: dict(pairs=len(keep), events=2 * len(keep), people=int(meta.subject.iloc[keep].nunique()),
                                              complete_blocks=int(meta.block.iloc[keep].nunique()),
                                              excluded_events=int(excluded.split.eq(split).sum()),
                                              excluded_reasons=excluded.loc[excluded.split.eq(split), "reason"].value_counts().to_dict())
                                  for split, keep in zip(SPLITS, public, strict=True)}
            print(f"{task} pair denominators: {json.dumps(denominators[task])}", flush=True)
        del panel
        cap = {task: cfg["training"]["epochs"] for task in TASKS}
        with ProcessPoolExecutor(max_workers=runtime["workers"], mp_context=get_context("fork")) as executor:
            selection = fit_many(executor, "selection", cfg, cap)
            budgets = {task: preceding.common_budget(selection, cfg, task) for task in TASKS}
            result = fit_many(executor, "final", cfg, {task: [row["epochs"]] for task, row in budgets.items()})
        preceding.write_atomic(OUTPUT / "fits.json", dict(selection=selection, final=result))
        outcomes = {}
        for task in TASKS:
            artifact = evaluate(task, result, cfg)
            render(task, artifact, cfg)
            effects, screen = summarize(artifact[-2], cfg, task)
            outcomes[task] = dict(denominators=denominators[task], budget=budgets[task], ridge=artifact[-1],
                                  effects=effects, screen_positive=screen)
        final_state = dict(status, status="completed", seconds=time.monotonic() - start)
        preceding.write_atomic(OUTPUT / "summary.json", dict(final_state, tasks=outcomes,
                                                             prefit_reliability_sha256=file_sha256(OUTPUT / "reliability.json")))
        preceding.write_atomic(path, final_state)
    except BaseException as err:
        failure = dict(status, status="failed", error=f"{type(err).__name__}: {err}")
        preceding.write_atomic(OUTPUT / f"failure_{time.time_ns()}.json", failure)
        preceding.write_atomic(path, failure)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "reliability", "run"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = read_config(args.config)
    if args.stage == "check":
        _, target, inputs = preceding.grid(cfg["support"])
        print(f"{cfg['experiment_id']} | {int(target.sum())} target seconds | {inputs.shape[1]} strictly leading EEG choices")
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ready = all(os.environ.get(key) == "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    if not ready or not os.environ.get("INVOCATION_ID"):
        raise ValueError("use the durable supervisor with one numerical-library thread per worker")
    workers = 1 if args.stage == "reliability" else cfg["resources"]["workers"]
    if workers > len(os.sched_getaffinity(0)):
        raise ValueError("insufficient CPU affinity for the fit contract")
    runtime = dict(unit=os.environ.get("PST_OPEN_LAG_CONTRAST_UNIT"), pid=os.getpid(),
                   invocation_id=os.environ["INVOCATION_ID"], cwd=str(Path.cwd()), command=os.sys.argv,
                   env=dict(OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1),
                   git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   affinity=sorted(os.sched_getaffinity(0)), workers=workers)
    with owner_lock(OUTPUT):
        identity = evidence_identity(args.config)
        target = OUTPUT / "resolved.yaml"
        if target.exists() and file_sha256(target) != identity["config_sha256"]:
            raise ValueError("retained v2 configuration changed")
        if not target.exists():
            target.write_text(args.config.read_text())
        if args.stage == "reliability":
            path = OUTPUT / "reliability.json"
            if path.exists():
                existing = json.loads(path.read_text())
                if existing["identity"] != identity:
                    raise ValueError("cannot replace measured reliability under a different identity")
                return
            run_reliability(cfg, identity, runtime)
        else:
            run_fit(cfg, identity, runtime)


if __name__ == "__main__":
    main()
