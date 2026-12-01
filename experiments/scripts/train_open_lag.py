"""Fit and audit distributed EEG lag for offline Hb gap recovery on the public panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
import yaml

import train_fixed_span_reader as fixed
from evaluate_four_stream_paths import samples_in_units
from run_dual_component_tokenizer import owner_lock
from score_four_stream_physical_pairing import paired_ledger
from src.foundation.open_lag import LagResidual
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = fixed.ROOT
CONFIG = fixed.BASE_CONFIG.with_name("open_lag_v1.yaml")
OUTPUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v4/lag"
TASKS = {"mental_arithmetic": "eeg_fnirs_single_trial", "wg": "simultaneous_eeg_nirs"}
ARMS = ("paired", "hb_only", "scrambled", "donor_fit")
CONTROL = ("paired_donor", "paired_scramble")
PERSON = ["dataset", "subject"]
COLOR = ("HbO", "HbR")
FIT = {}


def read_config(path=CONFIG):
    cfg = yaml.safe_load(path.read_text())
    support = cfg["support"]
    fit = cfg["training"]
    res = cfg["resources"]
    if (cfg["experiment_id"] != "TK-OPEN-LAG-v1" or (ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["panel_contract"] != fixed.BASE_CONFIG.name or fixed.CONFIG != fixed.BASE_CONFIG
            or cfg["scope"] != dict(splits=["train", "validation"], test="forbidden", protected="forbidden")
            or cfg["tasks"] != TASKS or tuple(cfg["arms"]) != ARMS
            or set(cfg["scoring"]["primary_contrasts"]) != {"hb_only", "scrambled", "paired_donor", "donor_fit"}
            or (support["start_s"], support["stop_s"], support["gap_s"], support["bin_s"]) != (-5, 25, [3, 15], 1)
            or support["sample_rates_hz"] != [200, 10] or support["sites_per_modality"] != 4
            or support["donor_minimum_s"] != 30 or support["eeg_offsets_s"] != [0, 1, 2, 4, 6, 8]
            or support["eeg_bands_hz"] != [[4, 8], [8, 13], [13, 30], [30, 45]]
            or sorted(set(fit["epochs"])) != fit["epochs"] or len(fit["epochs"]) < 3 or fit["epochs"][0] < 1
            or len(set(fit["seeds"])) < 2 or fit["person_folds"] < 2 or fit["batch"] < 1
            or min(fit["lr"], fit["hb_width"], fit["eeg_heads"], fit["eeg_head_width"]) <= 0
            or not 1 <= res["workers"] <= 8 or res["feature_batch"] < 1
            or res["torch_threads"] != 1 or res["blas_threads"] != 1):
        raise ValueError("open lag requires the registered public panel and paired fit contract")
    fixed.validate()
    return cfg


def grid(support):
    seconds = torch.arange(support["start_s"], support["stop_s"])
    hidden = (seconds >= support["gap_s"][0]) & (seconds < support["gap_s"][1])
    lag_idx = torch.where(hidden)[0][:, None] - torch.tensor(support["eeg_offsets_s"])
    if lag_idx.min() < 0 or lag_idx.max() >= len(seconds):
        raise ValueError("lagged EEG reaches outside the trial")
    return seconds, hidden, lag_idx


def optical_features(hb, support):
    """Create visible inputs and interpolation independently of gap targets."""
    seconds, hidden, _ = grid(support)
    samples = support["sample_rates_hz"][1]
    hb = hb.reshape(len(hb), 4, len(seconds) * samples, 2).transpose(1, 2).contiguous()
    support_in_samples = hidden.repeat_interleave(samples)
    start = int(torch.where(support_in_samples)[0][0])
    stop = int(torch.where(support_in_samples)[0][-1]) + 1
    reference = hb[:, :5 * samples].mean(1, keepdim=True)
    hb = hb - reference
    visible = hb[:, ~support_in_samples].reshape(len(hb), int((~hidden).sum()), samples, 4, 2)
    slope_time = (torch.arange(samples) - (samples - 1) / 2) / samples
    slopes = torch.einsum("btsic,s->btic", visible, slope_time) / slope_time.square().sum()
    means = visible.mean(2)
    features = torch.cat((means, slopes), dim=-1)
    # The optical control offers the same number of source dimensions and lag slots.
    chunks = ((0, 3), (3, 6), (6, 8), (8, 11), (11, 14), (14, 18))
    blocks = torch.stack([features[:, lo:hi].mean(1) for lo, hi in chunks], dim=1)
    blocks = torch.cat((blocks, (blocks[..., 2] - blocks[..., 3]).unsqueeze(-1)), dim=-1)
    fraction = torch.arange(1, stop - start + 1, dtype=hb.dtype) / (stop - start + 1)
    interpolated = torch.lerp(hb[:, start - 1:start], hb[:, stop:stop + 1], fraction[None, :, None, None])
    hidden_wave = hb[:, start:stop]

    def bin_average(value):
        return value.reshape(len(hb), int(hidden.sum()), samples, 4, 2).mean(2).flatten(-2)

    return dict(visible=features.flatten(1), optical_source=blocks.flatten(-2),
                target=bin_average(hidden_wave), linear=bin_average(interpolated), wave=hb)


def eeg_lag_features(wave, support):
    """One-second local log band powers and RMS at all accepted EEG sites."""
    seconds, _, idx = grid(support)
    samples = support["sample_rates_hz"][0]
    bins = wave.reshape(len(wave), 4, len(seconds), samples).transpose(1, 2)
    window = torch.hann_window(samples, periodic=False, dtype=bins.dtype)
    spectrum = torch.fft.rfft((bins - bins.mean(-1, keepdim=True)) * window)
    power = spectrum.abs().square() * (2 / (samples * window.square().sum()))
    bands = [power[..., low:high].sum(-1) for low, high in support["eeg_bands_hz"]]
    bands.append(bins.square().mean(-1))
    power_db = 10 * torch.stack(bands, dim=-1).clamp_min(1e-20).log10()
    return power_db.flatten(-2)[:, idx]


def scramble_lags(source, event_ids, seed):
    """Draw an independent fixed permutation per event and apply it to every query second."""
    count = source.shape[2]
    banks = []
    for event_id in event_ids:
        key = int.from_bytes(hashlib.blake2b(str(event_id).encode(), digest_size=8).digest(), "little")
        banks.append(np.random.default_rng([seed, key]).permutation(count))
    index = torch.from_numpy(np.stack(banks))[:, None, :, None].expand_as(source)
    return torch.gather(source, 2, index)


def load_task(panel, task, cfg):
    meta = panel["m"]
    pairs = paired_ledger(meta)
    pairs = pairs.loc[pairs.task.eq(task)].copy()
    if pairs.empty or set(pairs.dataset) != {TASKS[task]} or set(pairs.split) != {"train", "validation"}:
        raise ValueError(f"no complete pairs for registered public task {task}")
    ledger_rows = pairs.index.to_numpy()
    donor = pd.Series(np.arange(len(pairs)), index=ledger_rows).loc[pairs.donor].to_numpy()
    pairs["source_index"] = ledger_rows
    pairs["donor_id"] = meta.loc[pairs.donor, "id"].to_numpy()
    pairs = pairs.reset_index(drop=True)
    parts = {}
    for rows in np.array_split(ledger_rows, np.ceil(len(pairs) / cfg["resources"]["feature_batch"]).astype(int)):
        eeg, hb = [samples_in_units(panel["raw"][m][rows], panel["scale"][rows, m], meta.iloc[rows], m, panel)
                   for m in range(2)]
        features = optical_features(hb, cfg["support"])
        features["paired"] = eeg_lag_features(eeg, cfg["support"])
        for key, values in features.items():
            if not torch.isfinite(values).all():
                raise ValueError(f"nonfinite {task} {key}")
            parts.setdefault(key, []).append(values)
    data = {key: torch.cat(values) for key, values in parts.items()}
    eeg = data["paired"]
    data["scrambled"] = scramble_lags(eeg, pairs.id, cfg["scoring"]["seed"])
    data["donor_fit"] = eeg[donor]
    data["hb_only"] = data.pop("optical_source")[:, None].expand_as(eeg)
    excluded = meta.loc[meta.task.eq(task) & meta.donor.lt(0)].copy()
    excluded["reason"] = "no_disjoint_same_record_condition_donor"
    return pairs, data, excluded


def model_for(data, arm, cfg):
    fit = cfg["training"]
    target = data["target"]
    return LagResidual(data["visible"].shape[-1], data[arm].shape[-1], target.shape[-2], target.shape[-1],
                       data[arm].shape[-2], fit["hb_width"], fit["eeg_heads"], fit["eeg_head_width"])


def moments(values, dims):
    mean = values.mean(dims)
    std = values.std(dims, correction=0)
    return mean, torch.where(std > 1e-10, std, 1)


def transforms(data, arm, rows):
    target_sd = data["target"][rows].std((0, 1), correction=0)
    if not (torch.isfinite(target_sd) & (target_sd > 0)).all():
        raise ValueError("missing fit-person target variance")
    return dict(target_sd=target_sd, optical=moments(data["visible"][rows], 0),
                source=moments(data[arm][rows], (0, 1, 2)))


def prediction(model, data, stats, rows, arm, *, source=None):
    x_mean, x_sd = stats["optical"]
    s_mean, s_sd = stats["source"]
    if source is None:
        source = data[arm][rows]
    return model((data["visible"][rows] - x_mean) / x_sd, (source - s_mean) / s_sd)


def panel_folds(meta, count):
    train = np.flatnonzero(meta.split.eq("train"))
    val = np.flatnonzero(meta.split.eq("validation"))
    people = meta.loc[train, PERSON].astype(str).agg("/".join, axis=1)
    splitter = GroupKFold(count)
    folds = [(train[fit], train[held]) for fit, held in splitter.split(train, groups=people)]
    if set(meta.subject.iloc[train]) & set(meta.subject.iloc[val]):
        raise ValueError("held-person leakage across public splits")
    return folds, (train, val)


def person_weights(meta, rows):
    person = meta.iloc[rows].subject
    counts = person.value_counts()
    return torch.tensor(len(rows) / (len(counts) * person.map(counts).to_numpy()), dtype=torch.float32)


@torch.inference_mode()
def weights_response(model, data, rows, transform, arm):
    means, std = transform["optical"]
    state = model.optical((data["visible"][rows] - means) / std)
    values = {"lag_weights": model.lag_weights(state).numpy()}
    if arm == "paired":
        swaps = []
        for i in range(data[arm].shape[-2]):
            swapped = data[arm][rows].clone()
            swapped[:, :, i] = data["donor_fit"][rows, :, i]
            perturb = prediction(model, data, transform, rows, arm, source=swapped)
            swaps.append((data["linear"][rows] + perturb * transform["target_sd"]).numpy())
        values.update(lag_swaps=np.stack(swaps, axis=1),
                      paired_donor=(data["linear"][rows] + prediction(model, data, transform, rows, "donor_fit")
                                    * transform["target_sd"]).numpy(),
                      paired_scramble=(data["linear"][rows] + prediction(model, data, transform, rows, "scrambled")
                                       * transform["target_sd"]).numpy())
    return values


def score_people(model, data, stats, rows, meta, arm):
    scaled_residual = ((data["target"][rows] - data["linear"][rows]) / stats["target_sd"])
    error = (prediction(model, data, stats, rows, arm) - scaled_residual).square().mean((1, 2)).numpy()
    return float(pd.Series(error).groupby(meta.subject.iloc[rows].to_numpy(), sort=False).mean().mean())


def train(model, data, meta, training, seed, arm, fit, held, landmarks):
    stats = transforms(data, arm, fit)
    target = (data["target"] - data["linear"]) / stats["target_sd"]
    weights = person_weights(meta, fit)
    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"])
    curves = []
    for epoch in range(1, landmarks[-1] + 1):
        model.train()
        for positions in torch.randperm(len(fit), generator=gen).split(training["batch"]):
            chunk = fit[positions.numpy()]
            predicted = prediction(model, data, stats, chunk, arm)
            loss = ((predicted - target[chunk]).square().mean((1, 2)) * weights[positions]).sum() / training["batch"]
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite {arm} training loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        if epoch in landmarks:
            model.eval()
            with torch.inference_mode():
                row = dict(epoch=epoch, fit=score_people(model, data, stats, fit, meta, arm))
                if held is not None:
                    row["held"] = score_people(model, data, stats, held, meta, arm)
                curves.append(row)
    return stats, optimizer.state_dict(), curves


def predict_final(path, model, stats, data, meta, rows, arm, batch):
    parts = {}
    model.eval()
    with torch.inference_mode():
        for n in range(0, len(rows), batch):
            ix = rows[n:n + batch]
            values = weights_response(model, data, ix, stats, arm)
            values["prediction"] = (data["linear"][ix] + prediction(model, data, stats, ix, arm)
                                    * stats["target_sd"]).numpy()
            for key, field in values.items():
                parts.setdefault(key, []).append(field)
    result = {key: np.concatenate(chunks) for key, chunks in parts.items()}
    if not all(np.isfinite(array).all() for array in result.values()):
        raise ValueError(f"invalid validation predictions in {arm}")
    save_npz_atomic(path, events=meta.id.iloc[rows].to_numpy(dtype=str), target_sd=stats["target_sd"].numpy(), **result)


def write_atomic(path, data):
    temp = path.with_suffix(path.suffix + ".partial")
    write_json(temp, data, ensure_ascii=False)
    temp.replace(path)


def fit_job(task, phase, fold, seed, arm, landmarks):
    cfg = FIT["cfg"]
    meta, data, folds, public = FIT["tasks"][task]
    fit, held = folds[fold] if phase != "final" else public
    path = OUTPUT / "fits" / task / phase / f"{fold}_{seed}_{arm}"
    path.mkdir(parents=True, exist_ok=True)
    done = path / "done.json"
    if done.exists():
        result = json.loads(done.read_text())
        if (result["status"], result["landmarks"]) != ("completed", landmarks):
            raise ValueError(f"changed fit budget at {path}")
        if phase == "final" and any(file_sha256(path / name) != checksum
                                    for name, checksum in result["content"].items()):
            raise ValueError(f"changed retained fit at {path}")
        return result
    started = time.monotonic()
    torch.manual_seed(seed)
    model = model_for(data, arm, cfg)
    model.train()
    stats, optimizer, curves = train(model, data, meta, cfg["training"], seed, arm, fit,
                                     held if phase != "final" else None, landmarks)
    content = {}
    if phase == "final":
        fixed.checkpoint(path / "model.pt", dict(model=model.state_dict(), inputs=stats,
                                                 epoch=landmarks[-1], optimizer=optimizer))
        predict_final(path / "predictions.npz", model, stats, data, meta, held, arm, cfg["training"]["batch"])
        content = {name: file_sha256(path / name) for name in ("model.pt", "predictions.npz")}
    result = dict(status="completed", task=task, phase=phase, arm=arm, seed=seed, fold=fold,
                  landmarks=landmarks, curves=curves, content=content, fit_rows=len(fit), held_rows=len(held),
                  fit_people=sorted(set(meta.subject.iloc[fit])), held_people=sorted(set(meta.subject.iloc[held])),
                  total_updates=int(np.ceil(len(fit) / cfg["training"]["batch"]) * landmarks[-1]),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  seconds=time.monotonic() - started, worker_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  fit_path=str(path.relative_to(ROOT)))
    write_atomic(done, result)
    return result


def submit(executor, specs):
    futures = {executor.submit(fit_job, *arg): arg for arg in specs}
    result = []
    for future in as_completed(futures):
        row = future.result()
        print(f"{row['task']} {row['phase']} fold={row['fold']} seed={row['seed']} {row['arm']} "
              f"epochs={row['landmarks'][-1]} updates={row['total_updates']} seconds={row['seconds']:.1f} "
              f"rss_mib={row['worker_peak_rss_mib']:.0f}", flush=True)
        result.append(row)
    return sorted(result, key=lambda row: (row["task"], row["phase"], row["seed"], row["fold"], row["arm"]))


def common_budget(rows, cfg, task):
    curve = pd.DataFrame([dict(item, people=len(r["held_people"])) for r in rows if r["task"] == task
                          for item in r["curves"]])
    avg = (curve.held * curve.people).groupby(curve.epoch).sum() / curve.people.groupby(curve.epoch).sum()
    tolerance = cfg["training"]["selection_tolerance_nmse"]
    selected = int(avg[avg <= avg.min() + tolerance].index[0])
    return dict(epochs=selected, mean_held_nmse={int(epoch): value for epoch, value in avg.items()},
                still_improving_at_cap=bool(avg.iloc[:-1].min() - avg.iloc[-1] > tolerance))


def collect_results(task, final, cfg):
    meta, data, _, (_, held) = FIT["tasks"][task]
    event_info = meta.iloc[held].reset_index(drop=True)
    event_ids = event_info.id.to_numpy(dtype=str)
    truth = data["target"][held].numpy().reshape(len(held), 12, 4, 2)
    seeds = cfg["training"]["seeds"]
    unit = "µM" if task == "wg" else "relative concentration"
    all_preds = {}
    all_scale = {}
    all_swaps = {}
    for rec in final:
        if rec["task"] != task:
            continue
        with np.load(ROOT / rec["fit_path"] / "predictions.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["events"], event_ids)
            seed = rec["seed"]
            methods = all_preds.setdefault(seed, {"linear_hb": data["linear"][held].numpy()})
            methods[rec["arm"]] = f["prediction"]
            scale = all_scale.setdefault(seed, f["target_sd"].reshape(4, 2))
            np.testing.assert_array_equal(f["target_sd"].reshape(4, 2), scale)
            if rec["arm"] == "paired":
                methods.update({method: f[method] for method in CONTROL})
                all_swaps[seed] = f["lag_swaps"].reshape(len(held), -1, 12, 4, 2)
    rows, lags = [], []
    for seed in seeds:
        scale = all_scale[seed]
        methods = all_preds[seed]
        paired_error = ((methods["paired"].reshape(truth.shape) - truth) / scale) ** 2
        lag_error = ((all_swaps[seed] - truth[:, None]) / scale) ** 2 - paired_error[:, None]
        for person, group in event_info.groupby("subject", sort=True):
            ix = group.index
            for method, pred in methods.items():
                raw = pred.reshape(truth.shape)[ix] - truth[ix]
                normal = (raw / scale) ** 2
                for site in ("all", *range(4)):
                    selected = slice(None) if site == "all" else [site]
                    for color, color_ix in (("both", slice(None)), ("HbO", [0]), ("HbR", [1])):
                        rows.append(dict(task=task, seed=seed, subject=person, site=site, color=color, method=method,
                                         events=len(group), nmse=normal[:, :, selected][..., color_ix].mean(),
                                         mae=np.abs(raw[:, :, selected][..., color_ix]).mean(), units=unit))
            for i, offset in enumerate(cfg["support"]["eeg_offsets_s"]):
                delta = lag_error[ix, i].mean((0, 1, 2))
                for color, value in zip((*COLOR, "both"), (*delta, delta.mean()), strict=True):
                    lags.append(dict(task=task, seed=seed, subject=person, offset_s=offset, color=color, delta_nmse=value))
    pred = {method: np.stack([all_preds[s][method].reshape(truth.shape) for s in seeds]) for method in all_preds[seeds[0]]}
    target_path = OUTPUT / task
    target_path.mkdir(exist_ok=True)
    event_info.to_csv(target_path / "events.csv", index=False)
    wave = data["wave"][held].numpy()
    save_npz_atomic(target_path / "measurements.npz", events=event_ids, measured=truth, wave=wave, seeds=seeds,
                    scale=np.stack([all_scale[s] for s in seeds]), **pred)
    scores = pd.DataFrame(rows)
    lag_table = pd.DataFrame(lags)
    scores.to_csv(target_path / "person_scores.csv", index=False)
    lag_table.to_csv(target_path / "lag_response.csv", index=False)
    return event_info, truth, wave, pred, all_scale, scores, lag_table


def effects(scores, cfg):
    score = scores[scores.site.eq("all") & scores.color.eq("both")]
    wide = score.pivot(index=["seed", "subject"], columns="method", values="nmse")
    average = wide.groupby("subject").mean()
    results = []
    rng = np.random.default_rng(cfg["scoring"]["seed"])
    bootstrap = rng.integers(0, len(average), (cfg["scoring"]["bootstrap_people"], len(average)))
    for method in ("linear_hb", *cfg["scoring"]["primary_contrasts"], "paired_scramble"):
        value = (average[method] - average.paired).to_numpy()
        lo, hi = np.quantile(value[bootstrap].mean(axis=1), [.025, .975])
        results.append(dict(reference=method, people=len(value), positive_people=int((value > 0).sum()),
                            paired_nmse=float(average.paired.mean()), reference_nmse=float(average[method].mean()),
                            delta_nmse=float(value.mean()), person_bootstrap_95=[float(lo), float(hi)],
                            seed_delta_nmse={int(seed): float((rows[method] - rows.paired).mean())
                                             for seed, rows in wide.groupby(level="seed")}))
    return results


def render(task, result, fits, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = OUTPUT / task
    events, measured, wave, pred, scales, scores, lags = result
    methods = dict(linear_hb=("Linear Hb", "#777777", "--"), hb_only=("Fitted Hb", "#4477aa", ":"),
                   paired=("Paired lag", "#228833", "-"), paired_donor=("Donor at paired weights", "#cc6677", "-."))
    seed = cfg["training"]["seeds"][0]
    error = ((pred["hb_only"][0] - measured) / scales[seed]) ** 2
    sort = np.argsort(-error.mean((1, 2, 3)), kind="stable")
    rng = np.random.default_rng(cfg["scoring"]["seed"])
    cases = {"fixed": 0}
    for label, candidates in (("random", rng.permutation(len(events))), ("difficult", sort)):
        taken = [events.subject.iloc[i] for i in cases.values()]
        distinct_people = [i for i in candidates if events.subject.iloc[i] not in taken]
        cases[label] = int(next(iter(distinct_people), next(i for i in candidates if i not in cases.values())))
    unit = "µM" if task == "wg" else "relative concentration"
    fig, axes = plt.subplots(len(cases), 2, figsize=(12, 8.8), layout="constrained", sharex=True)
    times = np.arange(-5, 25, 0.1)
    bin_centers = np.arange(3.5, 15.0)
    for (name, ix), axes_row in zip(cases.items(), axes, strict=True):
        row = events.iloc[ix]
        for color, (name_color, ax) in enumerate(zip(COLOR, axes_row, strict=True)):
            ax.axvspan(3, 15, color="#f2eee5", label="Hb gap")
            ax.plot(times, wave[ix, :, 0, color], color="black", lw=1.05, label="Measured 10 Hz")
            for method, (label, hue, style) in methods.items():
                ax.plot(bin_centers, pred[method][0, ix, :, 0, color], color=hue, ls=style, label=label)
            ax.set(title=f"{name.title()} | {row.subject} | {name_color}", ylabel=unit)
            ax.grid(alpha=.18)
    axes[-1, 0].set(xlabel="Seconds relative to the event marker")
    axes[-1, 1].set(xlabel="Seconds relative to the event marker")
    axes[0, 0].legend(ncol=2, fontsize=8, loc="best")
    first_optical = fixed.expanded.CFG["sites"][task][1][0]
    fig.suptitle(f"{task} | {first_optical} | seed {seed}\nAll curves use the visible first-five-second reference")
    fig.savefig(folder / "waveforms.png", dpi=200)
    plt.close(fig)
    annotations = [dict(case=name, event_id=events.id.iloc[ix], donor_id=events.donor_id.iloc[ix],
                        person=events.subject.iloc[ix], site=first_optical, seed=seed,
                        hb_only_event_nmse=float(error[ix].mean())) for name, ix in cases.items()]
    pd.DataFrame(annotations).to_csv(folder / "examples.csv", index=False)

    effect_table = scores[scores.site.eq("all") & scores.color.eq("both")].groupby(["subject", "method"]).nmse.mean().unstack()
    refs = ["hb_only", "scrambled", "paired_donor", "donor_fit"]
    labels = ["Fitted Hb", "Fitted scrambled lag", "Donor at paired weights", "Fitted donor"]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.5), layout="constrained")
    for subject, row in effect_table.iterrows():
        axes[0].plot(range(len(refs)), row[refs].to_numpy() - row.paired, marker="o", lw=1, label=subject)
    axes[0].axhline(0, color="black", lw=.8)
    axes[0].set(xticks=range(len(refs)), xticklabels=labels, ylabel="Reference − paired NMSE", title="Each line is one person")
    axes[0].tick_params(axis="x", labelrotation=22)
    if len(effect_table) < 8:
        axes[0].legend(fontsize=8)
    for color, hue in (("HbO", "#bb5566"), ("HbR", "#004488")):
        local = lags[lags.color.eq(color)].groupby(["subject", "offset_s"]).delta_nmse.mean().unstack()
        axes[1].plot(local.columns, local.mean(), "o-", color=hue, lw=2, label=color)
    axes[1].axhline(0, color="black", lw=.8)
    axes[1].set(xlabel="EEG lead (s)", ylabel="Single-offset donor − paired NMSE", title="Paired model sensitivity")
    axes[1].legend()
    for arm in ARMS:
        local = pd.DataFrame([item for fit in fits if fit["task"] == task and fit["arm"] == arm
                              for item in fit["curves"]])
        axes[2].plot(local.groupby("epoch").held.mean(), "o-", label=arm)
    axes[2].set(xlabel="Epoch", ylabel="Held training-person NMSE", title="Training-person budget selection")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.18)
    fig.suptitle(f"{task} | Paired development effects, lag response and training curves")
    fig.savefig(folder / "diagnostics.png", dpi=200)
    plt.close(fig)


def run(cfg, config_path, stage, workers):
    torch.set_num_threads(cfg["resources"]["torch_threads"])
    torch.set_num_interop_threads(1)
    if not 1 <= workers <= cfg["resources"]["workers"] or workers > len(os.sched_getaffinity(0)):
        raise ValueError("parallel jobs exceed the registered process or CPU ceiling")
    if any(os.environ.get(key) != "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("set one numerical-library thread per worker before launching")
    owner_name = "controller"
    with owner_lock(OUTPUT, owner_name):
        started = time.monotonic()
        runtime = dict(cpu_affinity=sorted(os.sched_getaffinity(0)), workers=workers, numerical_threads=1,
                       unit=os.environ.get("PST_OPEN_LAG_UNIT"), pid=os.getpid(),
                       supervisor=os.environ.get("SYSTEMD_EXEC_PID"), invocation_id=os.environ.get("INVOCATION_ID"),
                       python=str(Path(os.sys.executable)), command=os.sys.argv, working_directory=str(Path.cwd()))
        if not runtime["invocation_id"]:
            raise ValueError("run measured fits in the durable user supervisor")
        status_file = OUTPUT / "status.json"
        status = dict(status="running", stage=stage, runtime=runtime)
        try:
            prior = json.loads(status_file.read_text()) if status_file.exists() else {}
            panel_identity = fixed.panel_identity()
            panel_identity["array_sha256"] = {s: file_sha256(fixed.PANEL_DIR / f"{s}.npz") for s in fixed.SPLITS}
            files = (Path(__file__), ROOT / "src/foundation/open_lag.py", Path(fixed.__file__))
            identity = dict(experiment_id=cfg["experiment_id"], panel=panel_identity, config_sha256=file_sha256(config_path),
                            sources={str(path.relative_to(ROOT)): file_sha256(path) for path in files},
                            git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
            pinned = {k: v for k, v in identity.items() if k != "git_head"}
            if prior.get("identity") and {k: v for k, v in prior["identity"].items() if k != "git_head"} != pinned:
                raise ValueError("resume requires the original source and public panel identities")
            if prior.get("status") == "completed":
                return
            status["identity"] = identity
            write_atomic(status_file, status)
            (OUTPUT / "resolved.yaml").write_text(config_path.read_text())
            panel = fixed.load_panel()
            FIT["cfg"] = cfg
            FIT["tasks"] = {}
            for task in cfg["tasks"]:
                meta, data, excluded = load_task(panel, task, cfg)
                folds, public = panel_folds(meta, cfg["training"]["person_folds"])
                FIT["tasks"][task] = meta, data, folds, public
                meta.to_csv(OUTPUT / f"{task}_admitted.csv", index=False)
                excluded.to_csv(OUTPUT / f"{task}_excluded.csv", index=False)
                print(f"{task} train={len(public[0])} validation={len(public[1])} no_donor={len(excluded)}", flush=True)
            del panel
            seeds = cfg["training"]["seeds"]
            n_folds = cfg["training"]["person_folds"]
            landmarks = cfg["training"]["epochs"]
            pilot_path = OUTPUT / "pilot.json"
            if stage == "pilot":
                with ProcessPoolExecutor(max_workers=1, mp_context=get_context("fork")) as executor:
                    specs = [(task, "pilot", 0, seeds[0], "paired", [2]) for task in cfg["tasks"]]
                    pilot = submit(executor, specs)
                for row in pilot:
                    row["events_per_second"] = row["fit_rows"] * row["landmarks"][-1] / row["seconds"]
                write_atomic(pilot_path, dict(runtime=runtime, rows=pilot))
                write_atomic(status_file, dict(status, status="pilot_completed", seconds=time.monotonic() - started))
                return
            if not pilot_path.is_file():
                raise ValueError("run the same-identity single-worker throughput pilot first")
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as executor:
                selection = submit(executor, [(*spec, landmarks) for spec in
                                               product(cfg["tasks"], ("selection",), range(n_folds), seeds, ARMS)])
                budgets = {task: common_budget(selection, cfg, task) for task in cfg["tasks"]}
                write_atomic(OUTPUT / "budget.json", budgets)
                final = submit(executor, [(*spec, [budgets[spec[0]]["epochs"]]) for spec in
                                           product(cfg["tasks"], ("final",), (-1,), seeds, ARMS)])
            write_atomic(OUTPUT / "fits.json", dict(selection=selection, final=final))
            tasks = {}
            for task in cfg["tasks"]:
                result = collect_results(task, final, cfg)
                render(task, result, selection, cfg)
                measure = effects(result[-2], cfg)
                contrasts = {row["reference"]: row for row in measure}
                margin = cfg["scoring"]["practical_margin_nmse"]
                tasks[task] = dict(events=len(result[0]), people=int(result[0].subject.nunique()), effects=measure,
                                   screen_positive=all(contrasts[method]["delta_nmse"] >= margin and
                                                       min(contrasts[method]["seed_delta_nmse"].values()) > 0
                                                       for method in cfg["scoring"]["primary_contrasts"]))
            summary = dict(status="completed", identity=identity, runtime=runtime, budget=budgets, tasks=tasks,
                           elapsed_seconds=time.monotonic() - started)
            write_atomic(OUTPUT / "summary.json", summary)
            write_atomic(status_file, dict(status, status="completed", stage="run", seconds=summary["elapsed_seconds"]))
        except BaseException as error:
            failure = dict(status, status="failed", error=f"{type(error).__name__}: {error}")
            write_atomic(OUTPUT / f"failure_{time.time_ns()}.json", failure)
            if "identity" in status or not status_file.exists():
                write_atomic(status_file, failure)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "pilot", "run"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    cfg = read_config(args.config)
    if args.stage == "check":
        seconds, hidden, lags = grid(cfg["support"])
        print(f"{cfg['experiment_id']} | {len(seconds)} observed seconds | {int(hidden.sum())} Hb gap seconds | {lags.shape[1]} offsets")
    else:
        default_workers = 1 if args.stage == "pilot" else cfg["resources"]["workers"]
        run(cfg, args.config, args.stage, default_workers if args.workers is None else args.workers)


if __name__ == "__main__":
    main()
