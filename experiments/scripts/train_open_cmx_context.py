"""Recognize matched-prompt CMx protocols across held people and visits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.signal import resample_poly, welch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import torch
from torch.nn import functional as F
import yaml

import score_open_cmx_codec as frozen
from run_dual_component_tokenizer import owner_lock
from src.foundation.cmx_context_reader import ContextReader, block_logits
from src.utils.io import file_sha256, save_npz_atomic


ROOT = frozen.source.ROOT
CONFIG = frozen.CONFIG.with_name("open_cmx_context_utility_v2.yaml")
REGISTERED_OUTPUT = frozen.OUTPUT.parents[1] / "cmx_context" / "utility"
OUTPUT = REGISTERED_OUTPUT
SOURCE = CONFIG.with_name("open_cmx_context_source_v2.yaml")
TASKS = ("mentalarithmetic", "nbackarithmetic")
SPLITS = {"train": ("ses-01", "ses-02"), "validation": ("ses-03",)}
GROUP = ["split", "subject", "session", "task"]
NEURAL = {"whole_joint": "whole", "whole_joint_dropout": "whole", "raw_joint": "raw", "local_joint": "local"}
SPECTRUM = ((2, 4), (4, 8), (8, 13), (13, 30), (30, 45), (49, 51))
SELECT = {}


def read_config(path=CONFIG):
    cfg = yaml.safe_load(path.read_text())
    inputs = cfg["input"]
    fit = cfg["training"]
    if (cfg["experiment_id"] != "TK-OPEN-CMX-CONTEXT-UTILITY-v2" or (ROOT / cfg["output"]).resolve() != REGISTERED_OUTPUT
            or CONFIG.with_name(cfg["source_contract"]) != SOURCE or CONFIG.with_name(cfg["frozen_codec_contract"]) != frozen.CONFIG
            or tuple(cfg["labels"]) != TASKS or set(cfg["source_people"]) != set(SPLITS)
            or (len(cfg["source_people"]["train"]), len(cfg["source_people"]["validation"])) != (9, 8)
            or len({i for values in cfg["source_people"].values() for i in values}) != 17
            or inputs["eeg_hz"] != 250 or inputs["hb_analysis_hz"] != 10 or inputs["hb_native_hz"] != [10, 50]
            or inputs["active_offsets_s"] != list(range(10, 161, 10)) or inputs["pretask_offsets_s"] != [-21, -15, -9]
            or inputs["window_s"] != 6 or inputs["anchor"] != "first_published_prompt_onset"
            or (inputs["prompt_count"], inputs["prompt_duration_s"], inputs["prompt_cadence_s"]) != (72, 1.5, 2.5)
            or tuple(inputs["hb_sites"]) != frozen.SITES or len(set(inputs["eeg_sites"])) != 8
            or tuple(fit["seeds"]) != frozen.upstream.SEEDS or fit["folds"] != 3
            or not 0 < fit["probability_floor"] < .01 or not 0 < fit["instrument_dropout_probability_each"] < .49):
        raise ValueError("CMx block utility requires the independent frozen public context contract")
    return cfg


def participants(cfg, split):
    return tuple(f"sub-{i:03d}" for i in cfg["source_people"][split])


def clock_anchor(events, task, cfg):
    support = cfg["input"]
    starts = events[events.trial_type.eq("start")]
    prompts = events[events.trial_type.isin(["target", "trigger"])]
    times = prompts.onset.to_numpy(dtype=float)
    duration = prompts.duration.to_numpy(dtype=float)
    targets = 72 if task == TASKS[0] else 18
    if (len(starts) != 1 or len(prompts) != support["prompt_count"] or len(events) != len(prompts) + 1
            or prompts.trial_type.eq("target").sum() != targets or not np.isfinite(times).all()
            or not np.isfinite(starts.onset.iloc[0]) or not 0 < times[0] - starts.onset.iloc[0] <= 1.1
            or not np.allclose(np.diff(times), support["prompt_cadence_s"], rtol=0, atol=1e-5)
            or not np.allclose(duration, support["prompt_duration_s"], rtol=0, atol=1e-5)):
        raise ValueError(f"unexpected shared prompt support for {task}")
    return float(times[0])


def optical_clip(times, wave, valid, start, hz, seconds):
    """Extract the native timestamps and reduce 50 Hz only inside the supplied clip."""
    n = int(hz * seconds)
    j = np.searchsorted(times, start - 1e-7)
    timestamps = times[j:j+n]
    values = wave[j:j+n]
    if (len(timestamps) != n or timestamps[0] < start - 1e-7 or timestamps[-1] >= start + seconds - 1e-7
            or not np.allclose(np.diff(timestamps), 1 / hz, atol=0.001, rtol=0)
            or not valid[j:j+n].all() or not np.isfinite(values).all()):
        raise ValueError("optical clip lies outside complete paired native support")
    if hz == 50:
        values = resample_poly(values, up=1, down=5, axis=0, padtype="line")
    if values.shape != (60, wave.shape[1], 2):
        raise ValueError("optical clip must be 6 s at 10 Hz")
    return values.transpose(1, 0, 2).astype(np.float32)


def eeg_features(wave, hz, limits=None):
    """Local EEG features in three two-second bins on calibrated native voltage."""
    if limits is None:
        limits = np.round(np.arange(0, 7, 2) * hz).astype(int)
    if (wave.ndim != 2 or abs(hz - 250) > .2 or not np.isfinite(wave).all() or len(limits) != 4
            or limits[0] != 0 or len(wave) != limits[-1] or np.any(np.abs(np.diff(limits) - 2 * hz) > 1.01)):
        raise ValueError("expected six native seconds of complete nominal-250 Hz EEG")
    segments = np.split(wave, limits[1:-1], axis=0)
    specs = [welch(each, fs=hz, nperseg=250, axis=0, scaling="density", detrend="constant") for each in segments]
    psd = np.stack([part for _, part in specs])
    # The verified EDF rate determines the periodogram. Stable nearest-Hz bin
    # roles avoid changing a band merely because a device sampled near 250 Hz.
    frequencies = np.round(specs[0][0])
    bands = [psd[:, (frequencies >= lo) & (frequencies < hi)].sum(axis=1) * (hz / 250) for lo, hi in SPECTRUM]
    db = 10 * np.log10(np.maximum(np.stack(bands[:-1], axis=-1), 1e-8))
    rms = np.log(np.stack([np.mean(each**2, axis=0) for each in segments]).clip(1e-8))
    dx = np.concatenate([np.diff(each, axis=0) for each in segments], axis=0)
    quality = [np.log(np.mean(wave**2).clip(1e-8)), np.log(np.mean(dx**2).clip(1e-8)),
               float((np.abs(wave) > 100).mean()), float((np.abs(dx) < 1e-8).mean()),
               float(np.log((bands[-1].mean() + 1e-8) / (np.stack(bands[:-1]).mean() + 1e-8)))]
    return np.concatenate((db, rms[..., None]), axis=-1).ravel().astype(np.float32), np.asarray(quality, dtype=np.float32)


def unavailable(split, subject, session, task, offsets, failure):
    return [(dict(split=split, subject=subject, session=session, task=task, view=view, offset_s=offset,
                  status=failure), None) for view, positions in offsets.items() for offset in positions]


def extract_record(subject, session, task, split, cfg, loader):
    support = cfg["input"]
    offsets = {key: support[f"{key}_offsets_s"] for key in ("active", "pretask")}
    try:
        record = loader(ROOT, subject, session, task, split=split)
        anchor = clock_anchor(record.events, task, cfg)
        optical = record.fnirs
        if optical.unit != frozen.UNIT:
            raise ValueError("source optical coordinates differ from frozen codec")
        times = np.asarray(optical.timestamps_s)
        hz = min(support["hb_native_hz"], key=lambda rate: abs(rate - 1 / np.median(np.diff(times))))
        if abs(hz - 1 / np.median(np.diff(times))) > .2:
            raise ValueError("unregistered native optical rate")
        pfc = [optical.pair_names.index(site) for site in support["hb_sites"]]
        wave, mask = optical.values[:, pfc], optical.valid_mask[:, pfc]
        e = record.eeg
        channels = [e.channel_names.index(site) for site in support["eeg_sites"]]
        native_eeg_hz = float(e.sample_rate_hz)
        if abs(native_eeg_hz - support["eeg_hz"]) > .2 or e.native_unit != "uV":
            raise ValueError("unexpected released EEG rate or physical unit")
    except (AttributeError, KeyError, OSError, ValueError) as error:
        failure = f"record_unavailable | {type(error).__name__}: {error}"
        return unavailable(split, subject, session, task, offsets, failure), None
    button_times = getattr(record, "button_edges_s", None)
    button_intervals = getattr(record, "button_intervals_s", None)
    result = []
    span = support["window_s"]
    for view, positions in offsets.items():
        for offset in positions:
            onset = anchor + offset
            row = dict(split=split, subject=subject, session=session, task=task, view=view, offset_s=offset,
                       file_clock_start_s=onset, prompt_anchor_s=anchor, native_optical_hz=hz,
                       native_eeg_hz=native_eeg_hz,
                       button_timing_valid=button_times is not None and task == TASKS[1], button_excluded=None, status="valid")
            if row["button_timing_valid"]:
                lo, hi = onset - support["button_margin_s"], onset + span + support["button_margin_s"]
                if button_intervals is None:
                    row["button_excluded"] = bool(((button_times >= lo) & (button_times < hi)).any())
                else:
                    row["button_excluded"] = bool(((button_intervals[:, 0] < hi) & (button_intervals[:, 1] >= lo)).any())
            try:
                hb = optical_clip(times, wave, mask, onset, hz, span)
                boundaries = np.ceil((onset + np.arange(0, span + 1, 2)) * native_eeg_hz - 1e-8).astype(int)
                j, stop = boundaries[[0, -1]]
                eeg, quality = eeg_features(e.values[j:stop, channels], native_eeg_hz, boundaries - j)
            except ValueError as error:
                result.append((dict(row, status=str(error)), None))
                continue
            speed = np.log(np.mean(np.diff(hb, axis=1) ** 2).clip(1e-12))
            amplitude = np.log(np.mean(hb**2).clip(1e-12))
            quality = np.r_[quality, speed, amplitude, hz / 10].astype(np.float32)
            result.append((row, (eeg, hb, quality)))
    order = SimpleNamespace(subject=subject, session=session, task=task, split=split,
                            _header_starts=getattr(record, "_header_starts", (None, None)))
    return result, order


def trim_paired(ledger, cfg):
    """Retain the same originally planned phase offsets for both protocols."""
    accepted = []
    for (_, _, _, view), item in ledger.groupby(["split", "subject", "session", "view"], sort=False):
        if set(item.task) != set(TASKS):
            raise ValueError("every planned person/visit must have both task blocks in the ledger")
        pass_table = item.pivot(index="offset_s", columns="task", values="status").eq("valid")
        match = pass_table.index[pass_table.all(axis=1)]
        if len(match) >= cfg["input"][f"minimum_{view}_windows"]:
            accepted.extend(item.index[item.offset_s.isin(match)].tolist())
    return np.asarray(sorted(accepted), dtype=int)


def device_order(ma, combined):
    """Measure each device's task-file order only within that participant visit."""
    result = {}
    for device, (left, right) in zip(("eeg", "nirs"), zip(ma._header_starts, combined._header_starts, strict=True), strict=True):
        gap = None
        if left is None or right is None or left.date() != right.date() or left.tzinfo != right.tzinfo:
            status = "unverified_header_clock"
        else:
            gap = (right - left).total_seconds()
            status = "plausible_single_device_order" if 215 <= abs(gap) <= 2400 else "out_of_visit_gap"
        result[f"{device}_status"] = status
        result[f"{device}_combined_after_ma"] = gap > 0 if status == "plausible_single_device_order" else None
        result[f"{device}_seconds_between_task_starts"] = abs(gap) if status == "plausible_single_device_order" else None
        usable = gap is not None and gap != 0
        result[f"{device}_export_status"] = "same_date_distinct_export_headers" if usable else "unverified_or_equal_header"
        result[f"{device}_export_combined_after_ma"] = gap > 0 if usable else None
    return result


def collect_inputs(cfg, loader, clock_order):
    plan = [(person, session, task, split) for split, sessions in SPLITS.items()
            for person, session, task in product(participants(cfg, split), sessions, TASKS)]
    with ThreadPoolExecutor(cfg["runtime"]["feature_workers"]) as pool:
        jobs = list(pool.map(lambda key: extract_record(*key, cfg, loader), plan))
    opened = [clip for job, _ in jobs for clip in job]
    ledger = pd.DataFrame([row for row, _ in opened])
    if ledger.duplicated([*GROUP, "view", "offset_s"]).any():
        raise ValueError("duplicate planned clip in CMx utility ledger")
    rows = trim_paired(ledger, cfg)
    ledger["matched"] = ledger.index.isin(rows)
    ledger.to_csv(OUTPUT / "planned_windows.csv", index=False)
    meta = ledger.iloc[rows].reset_index(drop=True)
    arrays = dict(zip(("eeg", "hb", "quality"), (np.stack(stream) for stream in zip(*(opened[i][1] for i in rows), strict=True)), strict=True))
    required = {(split, person, session) for person, session, _, split in plan}
    observed = set(meta.loc[meta.view.eq("active"), ["split", "subject", "session"]].itertuples(index=False, name=None))
    if required != observed:
        raise ValueError(f"planned active person/visit failed matched coverage: {sorted(required-observed)}")
    coordinate = dict(zip(plan, (proxy for _, proxy in jobs), strict=True))
    chronological = []
    for split, person, session in sorted(required):
        ma, combined = [coordinate[person, session, task, split] for task in TASKS]
        result = clock_order(ma, combined) if ma is not None and combined is not None else dict(
            status="record_unavailable", combined_after_ma=None, seconds_between_task_starts=None)
        if ma is not None and combined is not None:
            result.update(device_order(ma, combined))
        chronological.append(dict(split=split, subject=person, session=session, **result))
    chrono = pd.DataFrame(chronological)
    return ledger, meta, arrays, chrono


def block_axis(meta):
    groups, keys = pd.factorize(pd.MultiIndex.from_frame(meta[GROUP]), sort=True)
    blocks = keys.to_frame(index=False, name=GROUP)
    baseline = blocks.groupby(["split", "subject", "session"]).task.agg(set).map(set(TASKS).__eq__)
    if not baseline.all() or (np.bincount(groups) < 1).any():
        raise ValueError("block labels require two protocols at each retained visit")
    blocks["label"] = blocks.task.map(TASKS.index)
    blocks["clips"] = np.bincount(groups)
    return blocks, groups.astype(np.int64)


def weights(blocks, rows):
    people = blocks.iloc[rows].subject
    return 1 / (people.nunique() * people.map(people.value_counts()).to_numpy())


def visits(blocks, folds):
    train = np.flatnonzero(blocks.split.eq("train"))
    held = np.flatnonzero(blocks.split.eq("validation"))
    if (set(blocks.subject.iloc[train]) & set(blocks.subject.iloc[held])) or (set(blocks.session.iloc[train]) & set(blocks.session.iloc[held])):
        raise ValueError("CMx partition must hold both people and session out")
    groups = blocks.subject.iloc[train]
    inner = [(train[fit], train[dev]) for fit, dev in GroupKFold(folds).split(train, groups=groups)]
    return inner, (train, held)


def clip_rows(block_rows, membership):
    rows = np.flatnonzero(np.isin(membership, block_rows))
    ordered = np.full(int(membership.max()) + 1, -1, dtype=int)
    ordered[block_rows] = np.arange(len(block_rows))
    return rows, ordered[membership[rows]]


def mean_by_block(values, membership):
    result = np.zeros((int(membership.max()) + 1, *values.shape[1:]), dtype=values.dtype)
    np.add.at(result, membership, values)
    return result / np.bincount(membership).reshape((-1,) + (1,) * (values.ndim - 1))


def calibrate(values, blocks, membership, fit, source_location, source_scale):
    selected, groups = clip_rows(fit, membership)
    distribution = weights(blocks, fit)[groups] / blocks.clips.iloc[fit].to_numpy()[groups]
    clips = values[selected]
    mean = np.average(clips.mean((1, 2), dtype=np.float64), axis=0, weights=distribution)
    sd = np.sqrt(np.average(np.square(clips - mean).mean((1, 2), dtype=np.float64), axis=0, weights=distribution))
    if not (np.isfinite(sd) & (sd > 0)).all():
        raise ValueError("train-person paired optical scaling has insufficient variation")
    scale = source_scale / sd
    offset = source_location - scale * mean
    return (values * scale + offset).astype(np.float32), dict(scale=scale.tolist(), offset=offset.tolist(),
                                                              utility_train_mean=mean.tolist(), utility_train_sd=sd.tolist())


def variant_design(arrays, block, membership, fit, parents, location, scale, seed):
    hb, affine = calibrate(arrays["hb"], block, membership, fit, location, scale)
    flat = hb.reshape(-1, 60, 2)
    codes = {}
    decoded = {}
    for family, mode in (("whole", "whole_residual"), ("local", "local")):
        model = parents[seed][mode]
        codes[family] = model.encode(flat).reshape(len(hb), hb.shape[1], -1)
        decoded[family] = model.decode(codes[family].reshape(len(flat), -1))["full"].reshape(hb.shape)
    levels = np.eye(64, dtype=np.float32)[codes["whole"][..., 0]]
    details = np.eye(4, dtype=np.float32)[codes["whole"][..., 1:]].reshape(len(hb), hb.shape[1], 12)
    features = dict(eeg=arrays["eeg"], raw=hb.reshape(len(hb), -1), quality=arrays["quality"],
                    hard=np.concatenate((levels, details), -1).reshape(len(hb), -1))
    features.update({key: value.reshape(len(hb), -1) for key, value in decoded.items()})
    wave = {key: (((value - hb) / scale) ** 2).mean((1, 2)) for key, value in decoded.items()}
    return features, affine, codes, wave


def scaler(values, local_weight):
    x = np.asarray(values, dtype=np.float64)
    mean = np.average(x, axis=0, weights=local_weight)
    spread = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=local_weight))
    return mean, np.where(spread > 1e-8, spread, 1)


def ridge_fit(x, blocks, fit, penalty):
    w = weights(blocks, fit)
    mean, spread = scaler(x[fit], w)
    model = LogisticRegression(C=penalty, max_iter=1000)
    model.fit((x[fit] - mean) / spread, blocks.label.iloc[fit], sample_weight=w * len(fit))
    state = dict(center=mean, scale=spread, coefficient=model.coef_[0], intercept=model.intercept_[0], penalty=penalty)
    return state


def ridge_predict(x, state):
    return ((x - state["center"]) / state["scale"]) @ state["coefficient"] + state["intercept"]


def score(logits, labels, floor):
    p = np.clip(expit(logits), floor, 1 - floor)
    return p, -(labels * np.log(p) + (1 - labels) * np.log1p(-p)), (p >= .5) == labels


def fit_ridge(name, folds, final, floor, penalties):
    results = []
    for penalty in penalties:
        risks = []
        for x, blocks, fit, held in folds:
            state = ridge_fit(x, blocks, fit, penalty)
            _, loss, _ = score(ridge_predict(x[held], state), blocks.label.iloc[held].to_numpy(), floor)
            risks.append(np.average(loss, weights=weights(blocks, held)))
        results.append(dict(method=name, c=penalty, held_nll=float(np.mean(risks))))
    chosen = min(results, key=lambda row: row["held_nll"])["c"]
    x, blocks, fit, held = final
    state = ridge_fit(x, blocks, fit, chosen)
    return ridge_predict(x[held], state), state, results


def ridge_views(design, membership):
    e, r, h, w, q = (mean_by_block(design[k], membership) for k in ("eeg", "raw", "hard", "whole", "quality"))
    return dict(eeg_ridge=e, hb_raw_ridge=r, raw_fused_ridge=np.column_stack((e, r)), quality_ridge=q,
                decoded_fused_ridge=np.column_stack((e, w)), whole_hard_fused_ridge=np.column_stack((e, h)))


def tensors(values, blocks, membership, group, scalers):
    rows, inverse = clip_rows(group, membership)
    left, right = [torch.from_numpy(((x[rows] - center) / spread).astype(np.float32))
                   for x, (center, spread) in zip(values, scalers, strict=True)]
    return left, right, torch.from_numpy(inverse), torch.tensor(blocks.clips.iloc[group].to_numpy(), dtype=torch.float32)


def neural_setup(values, blocks, membership, fit):
    rows, inverse = clip_rows(fit, membership)
    per_clip = weights(blocks, fit)[inverse] / blocks.clips.iloc[fit].to_numpy()[inverse]
    return [scaler(x[rows], per_clip) for x in values]


def neural_logits(model, arrays, masks):
    left, right, inverse, counts = arrays
    return block_logits(model(left, right, masks[inverse]), inverse, counts)


def fit_neural(values, blocks, membership, train, inner_held, cfg, seed, dropout, landmarks):
    settings = cfg["training"]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 9107)
    scales = neural_setup(values, blocks, membership, train)
    model = ContextReader(values[0].shape[1], values[1].shape[1], settings["width"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    train_arrays = tensors(values, blocks, membership, train, scales)
    held_arrays = None if inner_held is None else tensors(values, blocks, membership, inner_held, scales)
    train_y = torch.tensor(blocks.label.iloc[train].to_numpy(), dtype=torch.float32)
    train_w = torch.tensor(weights(blocks, train), dtype=torch.float32)
    chance = settings["instrument_dropout_probability_each"] if dropout else 0
    curve = []
    for epoch in range(1, landmarks[-1] + 1):
        model.train()
        current = torch.rand(len(train), generator=generator)
        mask = torch.stack((current >= chance, (current < chance) | (current >= 2 * chance)), dim=1)
        logits = neural_logits(model, train_arrays, mask)
        objective = (F.binary_cross_entropy_with_logits(logits, train_y, reduction="none") * train_w).sum()
        if not torch.isfinite(objective):
            raise ValueError("nonfinite weighted protocol loss")
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if epoch in landmarks:
            item = dict(epoch=epoch, fit=float(objective.detach()))
            if held_arrays is not None:
                model.eval()
                with torch.inference_mode():
                    pred = neural_logits(model, held_arrays, torch.ones((len(inner_held), 2), dtype=torch.bool)).numpy()
                _, loss, _ = score(pred, blocks.label.iloc[inner_held].to_numpy(), settings["probability_floor"])
                item["held_nll"] = float(np.average(loss, weights=weights(blocks, inner_held)))
            curve.append(item)
    model.eval()
    return model, scales, curve


def select_neural(i, arm):
    features = SELECT["design"][i][0]
    fit, held = SELECT["folds"][i]
    cfg = SELECT["cfg"]
    seed = SELECT["seed"]
    _, _, curve = fit_neural((features["eeg"], features[NEURAL[arm]]), SELECT["blocks"], SELECT["membership"],
                            fit, held, cfg, seed, arm.endswith("dropout"), cfg["training"]["epochs"])
    return [dict(method=arm, fold=i, seed=seed, **one) for one in curve]


def selection_worker(state):
    SELECT.update(state)
    torch.set_num_threads(1)


def deployment(model, values, block, membership, held, scalers, availability=(True, True)):
    reviewed = tensors(values, block, membership, held, scalers)
    mask = torch.tensor(availability).expand(len(held), 2)
    with torch.inference_mode():
        return neural_logits(model, reviewed, mask).numpy()


def emitted(logit, blocks, held, method, seed, support, cfg):
    view = blocks.iloc[held].copy()
    probability, loss, agreement = score(logit, view.label.to_numpy(), cfg["training"]["probability_floor"])
    return view.assign(method=method, seed=seed, support=support, logit=logit, probability_nb_ma=probability,
                       nll=loss, correct=agreement)


def button_subset(meta, minimum):
    eligible = meta.loc[meta.task.eq(TASKS[1]) & meta.button_timing_valid.fillna(False)]
    safe = eligible.loc[~eligible.button_excluded.fillna(True).astype(bool)]
    groups = ["split", "subject", "session", "offset_s"]
    supported = safe.groupby(groups[:-1]).size()
    safe_groups = supported.index[supported >= minimum]
    sessions = pd.MultiIndex.from_frame(safe[groups[:-1]])
    matched = pd.MultiIndex.from_frame(safe.loc[sessions.isin(safe_groups), groups])
    return np.flatnonzero(pd.MultiIndex.from_frame(meta[groups]).isin(matched)), safe_groups


def alternate_eeg(meta, values, donor, split):
    selected = np.flatnonzero(meta.split.eq(split))
    key = ["subject", "session", "task", "offset_s"]
    partner = meta.copy()
    if donor == "cross_task":
        partner["task"] = partner.task.map({TASKS[0]: TASKS[1], TASKS[1]: TASKS[0]})
    else:
        roster = sorted(meta.subject.iloc[selected].unique())
        partner["subject"] = partner.subject.map(dict(zip(roster, roster[1:] + roster[:1], strict=True)))
    source = pd.Series(selected, index=pd.MultiIndex.from_frame(meta.iloc[selected][key]))
    compare = source.reindex(pd.MultiIndex.from_frame(partner.iloc[selected][key])).to_numpy()
    ok = np.isfinite(compare)
    if not ok.any():
        return None
    candidate = meta.iloc[selected[ok]]
    accepted = candidate.groupby(["subject", "session", "offset_s"]).task.transform("nunique").eq(2)
    rows = selected[ok][accepted.to_numpy()]
    donors = compare[ok][accepted.to_numpy()].astype(int)
    if not len(rows):
        return None
    return rows, values[donors]


def export_ridge(states, output):
    arrays = {f"{key}__{name}": np.asarray(value) for key, state in states.items() for name, value in state.items()}
    save_npz_atomic(output, **arrays)


def fit_experiment(meta, arrays, chronology, cfg, parents, loc, sd):
    active = np.flatnonzero(meta.view.eq("active"))
    pre = np.flatnonzero(meta.view.eq("pretask"))
    act = meta.iloc[active].reset_index(drop=True)
    aa = {k: x[active] for k, x in arrays.items()}
    pmeta = meta.iloc[pre].reset_index(drop=True)
    pp = {k: x[pre] for k, x in arrays.items()}
    block, membership = block_axis(act)
    pblock, pmembership = block_axis(pmeta)
    n_folds = cfg["training"]["folds"]
    folds, (train, held) = visits(block, n_folds)
    pfolds, (ptrain, pheld) = visits(pblock, n_folds)
    floor = cfg["training"]["probability_floor"]
    codes_manifest = []
    curves, estimates, linear_ckpts = [], [], {}
    net_curves, calibrations = [], {}
    fold_partitions = [dict(fit_people=sorted(set(block.subject.iloc[fit])), held_people=sorted(set(block.subject.iloc[dev])))
                       for fit, dev in folds]
    # Shared classifier budget is selected across all prespecified neural comparisons using training people only.
    for seed in cfg["training"]["seeds"]:
        selection = [variant_design(aa, block, membership, fit, parents, loc, sd, seed) for fit, _ in folds]
        calibrations[str(seed)] = {f"fold_{i}": state[1] for i, state in enumerate(selection)}
        state = dict(cfg=cfg, design=selection, folds=folds, membership=membership, blocks=block, seed=seed)
        jobs = list(product(range(len(folds)), NEURAL))
        with ProcessPoolExecutor(cfg["runtime"]["fit_workers"], mp_context=get_context("spawn"),
                                 initializer=selection_worker, initargs=(state,)) as executor:
            futures = [executor.submit(select_neural, *args) for args in jobs]
            for job in futures:
                net_curves.extend(job.result())
        variant, affine, ids, wave = variant_design(aa, block, membership, train, parents, loc, sd, seed)
        calibrations[str(seed)]["public_fit"] = affine
        codes_file = OUTPUT / f"codec_{seed}.npz"
        save_npz_atomic(codes_file, **{f"{key}_ids": value for key, value in ids.items()}, **{f"{key}_nmse": value for key, value in wave.items()})
        codes_manifest.append(dict(seed=seed, sha256=file_sha256(codes_file)))
        final = ridge_views(variant, membership)
        rd = [ridge_views(d[0], membership) for d in selection]
        for method, x in final.items():
            if method in ("eeg_ridge", "hb_raw_ridge", "raw_fused_ridge", "quality_ridge") and seed != cfg["training"]["seeds"][0]:
                continue
            fold_sets = [(each[method], block, fit, dev) for (fit, dev), each in zip(folds, rd, strict=True)]
            logits, state, trace = fit_ridge(method, fold_sets, (x, block, train, held), floor, cfg["training"]["ridge_C"])
            estimates.append(emitted(logits, block, held, method, seed, "active", cfg))
            linear_ckpts[f"{method}_{seed}"] = state
            curves.extend(dict(row, seed=seed) for row in trace)
    train_curve = pd.DataFrame(net_curves)
    avg = train_curve.groupby("epoch").held_nll.mean()
    budget = int(avg[avg <= avg.min() + cfg["training"]["budget_tolerance_nll"]].index[0])
    print(f"CMx shared train-only neural budget {budget} epochs", flush=True)
    codes_order = act[GROUP + ["offset_s"]]
    codes_order.to_csv(OUTPUT / "clip_identity.csv", index=False)
    # Pretask and optional audited chronology are standalone nuisance views.
    x = np.column_stack((mean_by_block(pp["eeg"], pmembership), mean_by_block(pp["hb"].reshape(len(pre), -1), pmembership)))
    name = "pretask_raw_fused_ridge"
    f = [(x, pblock, a, b) for a, b in pfolds]
    predict, state, trace = fit_ridge(name, f, (x, pblock, ptrain, pheld), floor, cfg["training"]["ridge_C"])
    linear_ckpts[name] = state
    estimates.append(emitted(predict, pblock, pheld, name, -1, "pretask", cfg))
    curves.extend(dict(row, seed=-1) for row in trace)
    order_stages = {}
    for prefix, expected in (("", "agrees_in_both_device_headers"), ("eeg_", "plausible_single_device_order"),
                             ("nirs_", "plausible_single_device_order"), ("eeg_export_", "same_date_distinct_export_headers"),
                             ("nirs_export_", "same_date_distinct_export_headers")):
        name = f"{prefix}elapsed_order_ridge"
        status = f"{prefix}status"
        direction = f"{prefix}combined_after_ma"
        gap = f"{prefix}seconds_between_task_starts"
        if status not in chronology:
            continue
        interpretable = chronology[chronology[status].eq(expected)]
        order = block.merge(interpretable, on=GROUP[:-1], how="inner").reset_index(drop=True)
        counts = order.groupby("split").subject.nunique()
        enough = int(counts.get("train", 0)) >= n_folds + 2 and int(counts.get("validation", 0)) >= 3
        order_stages[name] = dict(status="scored" if enough else "too_few_verified_people", people=counts.to_dict(),
                                  timing_status_counts={f"{split}|{reason}": int(count) for (split, reason), count in
                                                        chronology.groupby(["split", status]).size().items()},
                                  direction_counts={f"{split}|{'combined_later' if d else 'ma_later'}": int(count)
                                                    for (split, d), count in interpretable.groupby(["split", direction]).size().items()}
                                                    if len(interpretable) else {})
        if enough:
            is_combined_after = order[direction].to_numpy(dtype=bool)
            later = np.where(order.task.eq(TASKS[1]), is_combined_after, ~is_combined_after)
            if "export" in prefix:
                x = later[:, None]
            else:
                duration = order[gap].to_numpy()
                x = np.column_stack((later, np.log(duration), np.where(later, 1, -1) * np.log(duration)))
            order_folds, (otrain, oheld) = visits(order, n_folds)
            logits, state, trace = fit_ridge(name, [(x, order, a, b) for a, b in order_folds],
                                            (x, order, otrain, oheld), floor, cfg["training"]["ridge_C"])
            linear_ckpts[name] = state
            estimates.append(emitted(logits, order[block.columns], oheld, name, -1, "order", cfg))
            curves.extend(dict(row, seed=-1) for row in trace)
    export_ridge(linear_ckpts, OUTPUT / "readouts.npz")

    # Held diagnostics reuse the fitted full-signal weights on exactly matched retained positions.
    b_rows, b_groups = button_subset(act, cfg["input"]["minimum_button_free_windows"])
    b_rows = b_rows[act.split.iloc[b_rows].eq("validation").to_numpy()]
    source_donors = {name: alternate_eeg(act, aa["eeg"], name, "validation") for name in ("cross_task", "cross_person")}
    for seed in cfg["training"]["seeds"]:
        design, _, _, _ = variant_design(aa, block, membership, train, parents, loc, sd, seed)
        for arm, right in NEURAL.items():
            inputs = design["eeg"], design[right]
            model, scalers, trace = fit_neural(inputs, block, membership, train, None, cfg, seed, arm.endswith("dropout"), [budget])
            net_curves.extend(dict(method=arm, fold=-1, seed=seed, **one) for one in trace)
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            frozen.source.atomic_json(OUTPUT / f"{arm}_{seed}_receipt.json", dict(epochs=budget, parameters=parameters, affine=calibrations[str(seed)]["public_fit"]))
            frozen.upstream.fixed.checkpoint(OUTPUT / f"{arm}_{seed}.pt", dict(
                model=model.state_dict(), inputs=[[torch.as_tensor(v) for v in fit_scale] for fit_scale in scalers], epochs=budget))
            for tag, ports in (("active", (True, True)), ("eeg_only", (True, False)), ("hb_only", (False, True))):
                got = deployment(model, inputs, block, membership, held, scalers, ports)
                estimates.append(emitted(got, block, held, arm, seed, tag, cfg))
            if len(b_rows):
                bblock, binv = block_axis(act.iloc[b_rows].reset_index(drop=True))
                which = np.arange(len(bblock))
                b_inputs = tuple(value[b_rows] for value in inputs)
                pred = deployment(model, b_inputs, bblock, binv, which, scalers)
                estimates.append(emitted(pred, bblock, which, arm, seed, "button_free", cfg))
            for tag, alt in source_donors.items():
                if alt is None:
                    continue
                rows, donor_eeg = alt
                labeled, inverse = block_axis(act.iloc[rows].reset_index(drop=True))
                r = np.arange(len(labeled))
                for view, left in ((f"{tag}_paired", inputs[0][rows]), (f"{tag}_donor", donor_eeg)):
                    prediction = deployment(model, (left, inputs[1][rows]), labeled, inverse, r, scalers)
                    estimates.append(emitted(prediction, labeled, r, arm, seed, view, cfg))
    pd.DataFrame(curves).to_csv(OUTPUT / "ridge_selection.csv", index=False)
    pd.DataFrame(net_curves).to_csv(OUTPUT / "neural_learning_curves.csv", index=False)
    full = pd.concat(estimates, ignore_index=True)
    full.to_csv(OUTPUT / "block_predictions.csv", index=False)
    provenance = dict(budget=budget, inner_folds=fold_partitions, held_train_nll={int(k): float(v) for k, v in avg.items()},
                      still_improving_at_cap=bool(avg.iloc[:-1].min() - avg.iloc[-1] > cfg["training"]["budget_tolerance_nll"]),
                      affine=calibrations, codec_arrays=codes_manifest,
                      button_matched_visits={split: int(sum(key[0] == split for key in b_groups)) for split in SPLITS},
                      chronological_controls=order_stages)
    return full, provenance


def results(full, cfg):
    by_seed = full.groupby(["method", "support", "seed", "subject", "task"], as_index=False).agg(
        accuracy=("correct", "mean"), nll=("nll", "mean"), blocks=("correct", "size"))
    person_task = by_seed.groupby(["method", "support", "subject", "task"], as_index=False).agg(
        accuracy=("accuracy", "mean"), nll=("nll", "mean"), blocks=("blocks", "first"))
    people = person_task.groupby(["method", "support", "subject"], as_index=False).agg(
        ba=("accuracy", "mean"), nll=("nll", "mean"), blocks=("blocks", "sum"), tasks=("task", "nunique"))
    if not people.tasks.eq(len(TASKS)).all():
        raise ValueError("person-balanced scoring requires both protocols")
    people.to_csv(OUTPUT / "person_scores.csv", index=False)
    person_task.to_csv(OUTPUT / "person_task_scores.csv", index=False)
    aggregate = people.groupby(["method", "support"], as_index=False).agg(
        ba=("ba", "mean"), nll=("nll", "mean"), blocks=("blocks", "sum"), people=("subject", "nunique"))
    aggregate.to_csv(OUTPUT / "scores.csv", index=False)
    main = people[people.support.eq("active")].pivot(index="subject", columns="method", values=["ba", "nll"])
    if main.isna().any().any():
        raise ValueError("primary references require identical held participant coverage")
    rnd = np.random.default_rng(cfg["comparisons"]["seed"])
    picks = rnd.integers(len(main), size=(cfg["comparisons"]["bootstrap_people"], len(main)))
    rows = []
    for name in cfg["comparisons"]["candidates"]:
        for ref in (*cfg["comparisons"]["primary"], "decoded_fused_ridge", "whole_hard_fused_ridge", "quality_ridge"):
            ba = (main["ba", name] - main["ba", ref]).to_numpy()
            nll = (main["nll", ref] - main["nll", name]).to_numpy()
            for metric, improvement in (("balanced_accuracy", ba), ("nll_nats", nll)):
                lo, hi = np.quantile(improvement[picks].mean(axis=1), (.025, .975))
                rows.append(dict(candidate=name, reference=ref, metric=metric, people=len(main), gain=float(improvement.mean()),
                                 person_bootstrap_95=[float(lo), float(hi)], positive_people=int((improvement > 0).sum()),
                                 ties=int((improvement == 0).sum())))
    return aggregate, people, rows


def render(aggregate, people):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["eeg_ridge", "hb_raw_ridge", "raw_fused_ridge", "raw_joint", "local_joint", "whole_joint",
             "whole_joint_dropout", "decoded_fused_ridge", "quality_ridge", "pretask_raw_fused_ridge", "elapsed_order_ridge",
             "eeg_elapsed_order_ridge", "nirs_elapsed_order_ridge", "eeg_export_elapsed_order_ridge", "nirs_export_elapsed_order_ridge"]
    names = ["EEG", "Raw Hb", "Raw fusion", "Raw joint", "Local joint", "Whole joint", "Whole + dropout", "Decoded whole",
             "Quality", "Pretask raw", "Agreed order", "EEG order", "Hb order", "EEG file rank", "Hb file rank"]
    overview = aggregate[aggregate.support.isin(["active", "pretask", "order"])].set_index("method")
    present = [(key, name) for key, name in zip(order, names, strict=True) if key in overview.index]
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), layout="constrained", sharex=True)
    for axis, metric, label, baseline in ((ax[0], "ba", "Person-balanced accuracy", .5),
                                          (ax[1], "nll", "Mean block log loss (nats)", np.log(2))):
        for i, (name, short) in enumerate(present):
            individual = people[people.method.eq(name) & people.support.isin(["active", "pretask", "order"])].sort_values("subject")
            jitter = np.linspace(-.13, .13, len(individual))
            axis.scatter(i + jitter, individual[metric], color="#6699bb", alpha=.55, s=25)
            axis.scatter(i, overview.loc[name, metric], color="#222222", marker="D", s=33, zorder=5)
        axis.axhline(baseline, color="#999999", linestyle="--", linewidth=1)
        axis.set_ylabel(label)
        axis.grid(alpha=.15, axis="y")
    ax[-1].set(xticks=np.arange(len(present)), xticklabels=[f"{name}\n(n={int(overview.loc[key, 'people'])})" for key, name in present])
    ax[-1].tick_params(axis="x", labelsize=8)
    fig.suptitle("CMx held people in session 03 | one dot per person | diamond is the mean")
    fig.savefig(OUTPUT / "utility.png", dpi=200)
    plt.close(fig)


def run(cfg):
    from src.data import cmx7_mm_context as adapter

    worker = cfg["runtime"]
    if (not os.environ.get("INVOCATION_ID") or not all(os.environ.get(k) == str(worker["numerical_threads"])
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))):
        raise ValueError("run CMx measured preparation and fitting under its persistent supervisor")
    torch.set_num_threads(worker["numerical_threads"])
    torch.set_num_interop_threads(1)
    pinned = yaml.safe_load(SOURCE.read_text())
    manifest_file = ROOT / pinned["root"] / "source_manifest_task_context_v2.json"
    receipt = json.loads(manifest_file.read_text())
    if (receipt["status"] != "completed" or pinned["analysis_contract"] != CONFIG.name
            or any(pinned["scope"]["cohorts"][split] != dict(people=cfg["source_people"][split], sessions=list(SPLITS[split])) for split in SPLITS)):
        raise ValueError("utility run must match the independently acquired public task contextual scope")
    identities = dict(config_sha256=file_sha256(CONFIG), source_config_sha256=file_sha256(SOURCE),
                      source_manifest_sha256=file_sha256(manifest_file),
                      implementation={str(Path(path).relative_to(ROOT)): file_sha256(path) for path in
                                      (__file__, adapter.__file__, ROOT / "src/foundation/cmx_context_reader.py")})
    runtime = dict(unit=os.environ.get("PST_OPEN_CMX_UTILITY_UNIT"), pid=os.getpid(), invocation=os.environ["INVOCATION_ID"],
                   command=os.sys.argv, cwd=str(Path.cwd()), affinity=sorted(os.sched_getaffinity(0)),
                   git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   **worker)
    if OUTPUT != REGISTERED_OUTPUT:
        runtime["export_recovery_from"] = str(REGISTERED_OUTPUT.relative_to(ROOT))
    with owner_lock(OUTPUT):
        stat = OUTPUT / "status.json"
        if stat.exists():
            previous = json.loads(stat.read_text())
            if previous["identity"] != identities:
                raise ValueError("attempted to replace a retained task-context utility run")
            if previous["status"] == "completed":
                return
        state = dict(status="running", identity=identities, runtime=runtime)
        frozen.source.atomic_json(stat, state)
        started = time.monotonic()
        try:
            (OUTPUT / "resolved.yaml").write_text(CONFIG.read_text())
            parents, loc, sd, digests = frozen.frozen_models(frozen.config())
            ledger, meta, arrays, chrono = collect_inputs(cfg, adapter.load_cmx_context_record, adapter.paired_context_chronology)
            print(f"CMx planned {len(ledger)} local clips, {len(meta)} matched across protocol, {len(chrono)} paired person visits", flush=True)
            full, fit = fit_experiment(meta, arrays, chrono, cfg, parents, loc, sd)
            aggregate, people, contrasts = results(full, cfg)
            render(aggregate, people)
            denominators = meta.groupby(["split", "view"]).size()
            scores = aggregate.to_dict(orient="records")
            summary = dict(state, status="completed", seconds=time.monotonic() - started, frozen_hb=digests,
                           support={f"{split}|{view}": int(n) for (split, view), n in denominators.items()},
                           fit=fit, effects=contrasts, scores=scores)
            frozen.source.atomic_json(OUTPUT / "summary.json", summary)
            frozen.source.atomic_json(stat, dict(state, status="completed", seconds=summary["seconds"]))
        except BaseException as error:
            failure = dict(state, status="failed", error=f"{type(error).__name__}: {error}")
            frozen.source.atomic_json(OUTPUT / f"failure_{time.time_ns()}.json", failure)
            frozen.source.atomic_json(stat, failure)
            raise


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "run"))
    parser.add_argument("--export-recovery", action="store_true")
    args = parser.parse_args()
    cfg = read_config()
    if args.stage == "check":
        print(f"{cfg['experiment_id']} | 9 fit x 2 sessions | 8 held x session 03 | {len(TASKS)} matched protocols")
    else:
        if args.export_recovery:
            prior = json.loads((REGISTERED_OUTPUT / "status.json").read_text())
            if (prior["status"] != "failed" or prior["identity"]["config_sha256"] != file_sha256(CONFIG)
                    or "failed matched coverage" not in prior["error"]):
                raise ValueError("expected the retained nominal-rate export failure")
            OUTPUT = REGISTERED_OUTPUT.with_name("utility_v2_1")
        run(cfg)


if __name__ == "__main__":
    main()
