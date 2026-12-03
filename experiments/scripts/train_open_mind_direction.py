"""MIND early EEG-to-Hb recovery and held-participant directional readouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
from itertools import product
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
import torch
from torch.nn import functional as F
import yaml

from run_dual_component_tokenizer import owner_lock
from src.foundation.mind_direction import DirectionReadout, HistoryOnly, LagReadout
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_mind_direction_v5.yaml"
OUTPUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind"
SOURCE = CONFIG.with_name("open_mind_source_v5.yaml")
VENDOR_CONFIG = CONFIG.with_name("open_mind_direction_v5_1.yaml")
VENDOR_SOURCE = CONFIG.with_name("open_mind_source_v5_1.yaml")
VENDOR_OUTPUT = OUTPUT / "direction_vendor_v5_1"
VENDOR_SCHEMA = "mind_mi2d_sciencedb_v4_native_vendor_v2"
VENDOR_MANIFEST = "data/MIND_sciencedb34326_v4/source_manifest_v5_1.json"
COHORT = {"train": (1, 10, 11, 16, 17, 19, 20, 21, 23, 25, 26, 27, 28), "validation": (2, 3, 12, 18, 22, 24)}
RUNS = {"train": ("run-01", "run-02"), "validation": ("run-03",)}
CLOCKS = ["eeg_onset_s", "fnirs_onset_s"]
LEVEL = ["subject", "run", "session"]
DIRECTIONS = (4, 5, 6, 7)
SIDES = ("C3", "C4")
SHARED = {}
MECH_ARMS = ("paired", "history_capacity", "donor_fit", "opposite_eeg_side", "equal_time_weights")
PRACTICE_ARMS = ("fusion_trainable", "eeg_trainable", "hb_trainable", "low_label_fusion", "four_way_fusion")


def read_config(path=CONFIG):
    path = Path(path)
    incoming = yaml.safe_load(path.read_text())
    if incoming["experiment_id"] == "TK-OPEN-MIND-DIRECTION-v5.1":
        if (incoming["predecessor"] != CONFIG.name or incoming["predecessor_sha256"] != file_sha256(CONFIG)
                or incoming["source_contract"] != VENDOR_SOURCE.name or incoming["source_schema"] != VENDOR_SCHEMA
                or incoming["source_manifest"] != VENDOR_MANIFEST or (ROOT / incoming["output"]).resolve() != VENDOR_OUTPUT
                or incoming["auxiliary_sensitivity"]["channels"] != ["HEO", "VEO", "EKG", "EMG"]
                or incoming["auxiliary_sensitivity"]["windows"] != ["pre_cue", "cue", "early"]
                or incoming["auxiliary_sensitivity"]["minimum_people"] != {"train": 6, "validation": 3}):
            raise ValueError("requires the registered original vendor MIND coordinates and unchanged source roster")
        cfg = read_config(CONFIG)
        cfg.update(incoming)
        return cfg
    cfg = incoming
    support, fit = cfg["support"], cfg["training"]
    if (cfg["experiment_id"] != "TK-OPEN-MIND-DIRECTION-v5" or (ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["source_contract"] != SOURCE.name or cfg["release"] != dict(doi="10.57760/sciencedb.34326", version=4,
                                                                    license="CC-BY-NC-4.0", descriptor="10.1038/s41597-026-07807-x")
            or cfg["source_people"] != {key: list(value) for key, value in COHORT.items()}
            or cfg["source_runs"] != {key: list(value) for key, value in RUNS.items()}
            or cfg["labels"]["pairs"] != [[4, 5], [6, 7]] or tuple(cfg["labels"]["native"]) != DIRECTIONS
            or support["anchor"] != "separate_native_device_direction_marker_4_to_7" or support["pre_cue_s"] != [-5, -2]
            or support["operational_cue_s"] != [-2, 0] or support["early_eeg_s"] != [2, 5] or support["hb_history_s"] != [-5, 5]
            or support["delayed_hb_s"] != [5.5, 11.5] or support["utility_hb_s"] != support["early_eeg_s"]
            or support["max_relative_pulse_residual_s"] != .15 or support["marker_duration_s"] != 10
            or support["eeg_analysis_hz"] != 200 or support["donor_minimum_gap_s"] != 26
            or tuple(support["geometry_anchor_eeg"]) != SIDES or support["optical_sites_per_side"] != 4
            or fit["people_folds"] != 3 or len(set(fit["seeds"])) < 2 or fit["batch"] < 4):
        raise ValueError("requires the frozen public MIND automatic-marker scope and causal analysis coordinates")
    return cfg


def atomic(path, payload):
    stage = path.with_suffix(path.suffix + ".partial")
    write_json(stage, payload, ensure_ascii=False)
    stage.replace(path)


def matched_donors(meta, seed, conditional=True):
    """Use a one-to-one assignment of nearby disjoint source trials within one acquisition half."""
    if not meta.index.equals(pd.RangeIndex(len(meta))) or not np.isfinite(meta[CLOCKS].to_numpy(dtype=float)).all():
        raise ValueError("a canonical measured event ledger is required for donor matching")
    keys = [*LEVEL, "value"] if conditional else LEVEL
    rng = np.random.default_rng(seed)
    donors = np.full(len(meta), -1, dtype=np.int64)
    for _, group in meta.groupby(keys, sort=True):
        if len(group) < 2:
            continue
        native = group[CLOCKS].to_numpy()
        apart = (np.abs(native[:, None] - native[None]) >= 26.).all(-1)
        order = group.trial_ordinal.to_numpy()
        distance = np.abs(order[:, None] - order[None, :]) + rng.uniform(0, .01, (len(group), len(group)))
        # A dummy column leaves a target unmatched if the native-clock constraint admits no source.
        n = len(group)
        omission_cost = 1e3
        matrix = np.column_stack((np.where(apart, distance, omission_cost * 2), np.full((n, n), omission_cost)))
        rows, candidates = linear_sum_assignment(matrix)
        matched = candidates < n
        ids = group.index.to_numpy()
        donors[ids[rows[matched]]] = ids[candidates[matched]]
    return donors


def common_donor_support(meta, seed):
    """Keep a fixed comparison set with complete one-to-one mappings for both donor rules."""
    rows = np.arange(len(meta))
    while len(rows):
        pending = meta.iloc[rows].reset_index(drop=True)
        eligible = (matched_donors(pending, seed) >= 0) & (matched_donors(pending, seed, conditional=False) >= 0)
        if eligible.all():
            return rows
        rows = rows[eligible]
    return rows


def donor_state(meta, data, cfg, *, conditional):
    """Construct one complete donor panel without conditioning utility support on trial labels."""
    rows = np.arange(len(meta))
    seed = cfg["scoring"]["seed"]
    while len(rows):
        eligible = meta.iloc[rows].reset_index(drop=True)
        donor = matched_donors(eligible, seed, conditional=conditional)
        if (donor >= 0).all():
            break
        rows = rows[donor >= 0]
    else:
        raise ValueError("no shared native trial support for the registered comparison")
    for split in COHORT:
        people = eligible.loc[eligible.split.eq(split)].groupby("subject").value.agg(set)
        if len(people) != len(COHORT[split]) or not people.map(set(DIRECTIONS).__eq__).all():
            raise ValueError(f"public {split} roster lacks admitted trials for a planned person/direction")
    fields = {name: matrix[rows] for name, matrix in data.items()}
    folds, fit, held = partition(eligible, cfg)
    panel = dict(meta=eligible, data=fields, cfg=cfg, folds=folds, external=(fit, held))
    if conditional:
        panel["mechanism_donor"] = donor
    else:
        _, panel["utility_hb"] = covariates(eligible, fields, cfg)
        panel["utility_donor"] = donor
    return panel, rows


def time_views(support, pulse_delta):
    source = np.arange(*support["early_eeg_s"]) + .5
    future = np.arange(*support["delayed_hb_s"]) + .5
    delay = (future[:, None] - source[None, :] + pulse_delta).astype(np.float32)
    if delay.shape != (6, 3) or float(delay.min()) <= 0:
        raise ValueError("nominal delay support does not strictly precede delayed Hb")
    return delay


def hb_bins(time_axis, signal, valid, onset, support, native_hz):
    """Average every complete half-open native second without looking outside its interval."""
    edges = onset + np.linspace(*support, num=round(support[1] - support[0]) + 1)
    if len(time_axis) < 2 or edges[0] < time_axis[0] - 1e-8 or edges[-1] > time_axis[-1] + 1 / native_hz + 1e-8:
        raise ValueError("incomplete optical start or end support")
    cuts = np.searchsorted(time_axis, edges - 1e-8)
    values = []
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        x, t = signal[a:b], time_axis[a:b]
        if (b - a < int(native_hz) - 1 or not valid[a:b].all() or not np.isfinite(x).all()
                or not (np.diff(t) > 0).all() or (np.diff(t) > 1.6 / native_hz).any()):
            raise ValueError("missing or invalid paired optical samples within a native bin")
        values.append(np.mean(x, axis=0, dtype=np.float64))
    return np.array(values, dtype=np.float32)


def eeg_bins(signal, valid, rate, onset, support):
    """Reduce each observed native duration to the 200 Hz grid without adjacent samples."""
    if abs(rate - 1000.) > 1e-3:
        raise ValueError("the MIND BrainVision rates must support the registered factor-five reduction")
    edges = np.ceil((onset + np.arange(support[0], support[1] + 1)) * rate - 1e-8).astype(int)
    if edges[0] < 0 or edges[-1] > len(signal):
        raise ValueError("incomplete EEG start or end support")
    chunks = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        values = signal[a:b]
        if b - a != 1000 or not valid[a:b].all() or not np.isfinite(values).all():
            raise ValueError("incomplete admitted native EEG bin samples")
        reduced = resample_poly(values, 1, 5, axis=0, padtype="line")
        chunks.append(reduced.T)
    return np.asarray(chunks, dtype=np.float32)


def geometry_panel(electrodes, midpoints, pair_names, support, pair_valid=None):
    """Choose symmetric same-size site neighborhoods by cap-space distance to C3/C4."""
    if isinstance(electrodes, pd.DataFrame):
        coords = electrodes.set_index("name") if "name" in electrodes else electrodes
        point = {str(key).upper(): value for key, value in zip(coords.index, coords[["x", "y", "z"]].to_numpy(), strict=True)}
    else:
        point = {str(key).upper(): np.asarray(value, dtype=float) for key, value in electrodes.items()}
    anchors = np.array([point[key] for key in SIDES], dtype=float)
    mids = np.asarray(midpoints, dtype=float)
    pair_valid = np.ones(len(pair_names), dtype=bool) if pair_valid is None else np.asarray(pair_valid)
    if (pair_valid.shape != (len(pair_names),) or pair_valid.dtype != bool or mids.shape != (len(pair_names), 3)
            or not np.isfinite(anchors).all() or not np.isfinite(mids[pair_valid]).all()):
        raise ValueError("MIND geometry requires same-cap coordinates in meters")
    distances = np.full((len(pair_names), len(anchors)), np.inf)
    distances[pair_valid] = np.linalg.norm(mids[pair_valid, None] - anchors[None, :], axis=-1)
    side = distances.argmin(1)
    eligible = []
    for i, name in enumerate(SIDES):
        choices = np.flatnonzero((side == i) & (distances[:, i] <= support["maximum_midpoint_distance_m"]))
        order = np.argsort(distances[choices, i], kind="stable")
        found = choices[order[:support["optical_sites_per_side"]]]
        if len(found) != support["optical_sites_per_side"]:
            raise ValueError(f"verified optical cap has insufficient same-side neighborhood near {name}")
        eligible.append(found)
    panel = [(SIDES[side_i], pair_names[i], float(distances[i, side_i])) for side_i, rows in enumerate(eligible) for i in rows]
    return np.concatenate(eligible), panel


def flat_optical_pairs(values, valid):
    """Flag hardware pairs with complete finite support and constant values in both colors."""
    values, valid = np.asarray(values), np.asarray(valid)
    if values.ndim != 3 or values.shape[-1] != 2 or valid.shape != values.shape or valid.dtype != bool:
        raise ValueError("invalid paired optical value/mask interface")
    complete = valid.all(axis=(0, 2)) & np.isfinite(values).all(axis=(0, 2))
    flat = np.zeros(values.shape[1], dtype=bool)
    flat[complete] = (np.ptp(values[:, complete], axis=0) == 0).all(axis=-1)
    return flat


def auxiliary_trial(aux, onset):
    """Extract all measured nuisance channels on observed windows of the EEG clock."""
    from src.data.mind_aux import AUX_CHANNELS, WINDOWS, auxiliary_descriptors, native_window

    if aux is None:
        return np.full(len(WINDOWS) * len(AUX_CHANNELS) * 6, np.nan, dtype=np.float32)
    if tuple(aux["names"]) != AUX_CHANNELS or aux["sample_rate_hz"] != 1000:
        raise ValueError("MIND nuisance channels must have the registered identities and native EEG rate")
    values, rate = aux["values"], aux["sample_rate_hz"]
    sample = round(onset * rate)
    if values.ndim != 2 or values.shape[1] != len(AUX_CHANNELS) or abs(sample-onset*rate) > 1e-5:
        raise ValueError("MIND nuisance traces require exact channel and event sample identities")
    descriptors = []
    for window in WINDOWS.values():
        try:
            observed = values[native_window(len(values), sample, window, rate)]
        except ValueError:
            return auxiliary_trial(None, onset)
        if not np.isfinite(observed).all() or (np.ptp(observed, axis=0) == 0).any():
            return auxiliary_trial(None, onset)
        descriptors.append(auxiliary_descriptors(observed, rate).ravel())
    return np.concatenate(descriptors).astype(np.float32)


def spectral(eeg, bands):
    points = np.arange(eeg.shape[-1] // 2 + 1)
    spectra = np.fft.rfft((eeg - eeg.mean(-1, keepdims=True)) * np.hanning(eeg.shape[-1]), axis=-1)
    energy = spectra.real**2 + spectra.imag**2
    values = [np.log(energy[..., (points >= lo) & (points < hi)].sum(-1).clip(1e-10)) for lo, hi in bands]
    return np.stack(values, axis=-1).reshape(len(eeg), -1).astype(np.float32)


def condition_features(meta):
    labels = meta.value.to_numpy(dtype=int) - 4
    phase = meta.trial_ordinal.to_numpy(dtype=np.float32) / 20
    code = np.eye(4, dtype=np.float32)[labels]
    # Every mechanism arm sees identical condition and trial-in-half position.
    return np.column_stack((code, phase, phase**2, code * phase[:, None]))


def prepare_one(reader, subject, run, split, cfg):
    support = cfg["support"]
    record = reader(ROOT, subject, run, split=split, timing_bound_s=support["max_relative_pulse_residual_s"])
    eeg = record.eeg
    geometry = record.eeg_geometry
    optical = record.fnirs
    if eeg.native_unit != "uV" or optical.unit != "MIND_absorbance_Hb_indices":
        raise ValueError("expected independently verified MIND native µV EEG and relative optical indices")
    coords = {key: position for key, position, valid in zip(geometry["names"], geometry["xyz_m"], geometry["valid"], strict=True) if valid}
    names = tuple(str(name).upper() for name in eeg.channel_names)
    eeg_channels = [names.index(site) for site in (*support["eeg_core"], *support["eeg_cue_control"])]
    vendor = "support_amendment" in cfg
    quality = {}
    pair_valid = None
    if vendor:
        identity_verified = np.asarray(optical.geometry["pair_valid"])
        if identity_verified.shape != (len(optical.pair_names),) or identity_verified.dtype != bool:
            raise ValueError("MIND optical hardware identity support has invalid shape or type")
        flat = flat_optical_pairs(optical.values, optical.valid_mask)
        pair_valid = identity_verified & ~flat
        quality = dict(pairs_planned=len(pair_valid), pairs_identity_verified=int(identity_verified.sum()),
                       pairs_flat_complete=int(flat.sum()), pairs_available_for_geometry=int(pair_valid.sum()))
    optical_columns, locations = geometry_panel(coords, optical.geometry["pair_midpoint_xyz_m"],
                                                optical.pair_names, support, pair_valid)
    optical_lengths = optical.geometry.get("pair_distance_m")
    if vendor:
        if optical_lengths is None or not np.isfinite(np.asarray(optical_lengths)[optical_columns]).all():
            raise ValueError("MIND selected pairs lack verified source–detector template distances")
        geometry_only, _ = geometry_panel(coords, optical.geometry["pair_midpoint_xyz_m"], optical.pair_names,
                                          support, identity_verified)
        quality["selected_sites_changed_by_offline_flat_qc"] = not np.array_equal(geometry_only, optical_columns)
    time_axis = np.asarray(optical.timestamps_s)
    hz = float(1 / np.median(np.diff(time_axis)))
    valid_optical = optical.valid_mask[:, optical_columns]
    optical_values = optical.values[:, optical_columns]
    eeg_values = eeg.values[:, eeg_channels]
    mask = record.eeg_valid_mask
    valid_eeg = np.broadcast_to(mask, eeg.values.shape)[:, eeg_channels]
    events = record.events.reset_index(drop=True)
    expected = [10] * 4
    if (len(events) != 40 or events.groupby("value").size().reindex(DIRECTIONS).tolist() != expected
            or set(events.session) != {1, 2} or set(events.loc[events.session.eq(1), "value"]) != {4, 5}
            or set(events.loc[events.session.eq(2), "value"]) != {6, 7}):
        raise ValueError("MIND native directional scope is three runs of two fixed balanced pairs")
    ledger, parts = [], []
    for event in events.to_dict(orient="records"):
        low = float(event["relative_residual_s"])
        admitted = bool(event["timing_valid"]) and np.isfinite(low) and abs(low) <= support["max_relative_pulse_residual_s"]
        row = dict(event, subject=subject, run=run, split=split, status="valid" if admitted else "marker_timing_unavailable")
        if admitted:
            try:
                early = eeg_bins(eeg_values, valid_eeg, eeg.sample_rate_hz, event["eeg_onset_s"], support["early_eeg_s"])
                pre = eeg_bins(eeg_values, valid_eeg, eeg.sample_rate_hz, event["eeg_onset_s"], support["pre_cue_s"])
                cue = eeg_bins(eeg_values, valid_eeg, eeg.sample_rate_hz, event["eeg_onset_s"], support["operational_cue_s"])
                history = hb_bins(time_axis, optical_values, valid_optical, event["fnirs_onset_s"], support["hb_history_s"], hz)
                target = hb_bins(time_axis, optical_values, valid_optical, event["fnirs_onset_s"], support["delayed_hb_s"], hz)
                reference = history[:3].mean(0, keepdims=True)
                item = dict(eeg=early, pre=pre, cue=cue, history=history-reference, target=target-reference,
                            delay=time_views(support, low))
                if vendor:
                    try:
                        feature = auxiliary_trial(getattr(record, "auxiliary", None), event["eeg_onset_s"])
                        row["auxiliary_status"] = "valid" if np.isfinite(feature).all() else "incomplete_or_flat"
                    except ValueError as error:
                        feature = auxiliary_trial(None, event["eeg_onset_s"])
                        row["auxiliary_status"] = str(error)
                    item["auxiliary"] = feature
                parts.append(item)
            except ValueError as error:
                row["status"] = str(error)
        ledger.append(row)
    provenance = dict(record.provenance, native_optical_quality=quality,
                      selected_source_detector_m=None if optical_lengths is None else np.asarray(optical_lengths)[optical_columns].tolist())
    return ledger, parts, locations, provenance


def partition(meta, cfg):
    fit = np.flatnonzero(meta.split.eq("train"))
    held = np.flatnonzero(meta.split.eq("validation"))
    if (not len(fit) or not len(held) or set(meta.subject.iloc[fit]) & set(meta.subject.iloc[held])
            or set(meta.run.iloc[fit]) & set(meta.run.iloc[held])):
        raise ValueError("fit and evaluation must hold out both people and physical acquisitions")
    grouped = meta.iloc[fit].subject
    folds = [(fit[a], fit[b]) for a, b in GroupKFold(cfg["training"]["people_folds"]).split(fit, groups=grouped)]
    return folds, fit, held


def participant_weights(meta, rows):
    selected = meta.iloc[rows]
    strata = selected.groupby(["subject", "run", "session", "value"], sort=False).value.transform("size").to_numpy()
    groups = selected[["subject", "run", "session", "value"]].drop_duplicates().groupby("subject").size()
    scalar = 1 / (len(groups) * strata * selected.subject.map(groups).to_numpy())
    return scalar


def by_person(values, meta, rows):
    table = meta.iloc[rows][["subject", "run", "session", "value"]].copy()
    table["score"] = np.asarray(values).reshape(len(rows), -1).mean(-1)
    per_label = table.groupby(["subject", "run", "session", "value"], sort=True).score.mean()
    per_pair = per_label.groupby(level=["subject", "run", "session"]).mean()
    return per_pair.groupby(level=["subject", "run"]).mean().groupby(level="subject").mean()


def train_scale(values, rows, *, waveform=False):
    data = np.asarray(values[rows], dtype=np.float64)
    axes = (0, 1, 3) if waveform else (0,)
    mean = data.mean(axes)
    sd = data.std(axes)
    return mean, np.where(sd > 1e-8, sd, 1.)


def normalize(values, state, *, waveform=False):
    center, scale = state
    if waveform:
        center = center[None, None, :, None]
        scale = scale[None, None, :, None]
    return torch.from_numpy(np.ascontiguousarray((values-center)/scale, dtype=np.float32))


def ridge_regression(value, target, meta, fit, held, penalty):
    center, spread = train_scale(value, fit)
    x = (value-center)/spread
    w = participant_weights(meta, fit) * len(fit)
    model = Ridge(alpha=penalty * len(fit))
    model.fit(x[fit], target[fit].reshape(len(fit), -1), sample_weight=w)
    prediction = model.predict(x[held]).reshape(len(held), *target.shape[1:])
    return prediction, dict(center=center, scale=spread, coefficient=model.coef_, intercept=model.intercept_, penalty=penalty)


def paired_inputs(panel, meta, side, arm, donor):
    channels = np.array([0, 2, 4, 6]) if side == "C3" else np.array([1, 3, 5, 7])
    optical = slice(0, 4) if side == "C3" else slice(4, 8)
    if arm == "opposite_eeg_side":
        channels = channels ^ 1
    eeg = panel["eeg"][:, :, channels]
    if arm in ("donor_fit", "donor_replay"):
        eeg = eeg[donor]
    if arm == "pre_cue_eeg_replay":
        eeg = panel["pre"][:, :, channels]
    if arm == "reverse_early_bins":
        eeg = eeg[:, ::-1].copy()
    hist = np.column_stack((panel["history"].reshape(len(meta), -1), condition_features(meta)))
    if "nuisance" in panel:
        hist = np.column_stack((hist, panel["nuisance"]))
    target = panel["target"][:, :, optical].reshape(len(meta), 6, -1)
    return eeg, hist, target


def seed_batches(rows, rng, batch):
    return np.array_split(rng.permutation(rows), int(math.ceil(len(rows) / batch)))


def mechanism_fit(inputs, delay, meta, fit, held, cfg, seed, arm, landmarks):
    tr = cfg["training"]
    eeg, hist, target = inputs
    source = train_scale(eeg, fit, waveform=True)
    visible = train_scale(hist, fit)
    denom = target[fit].std((0, 1), dtype=np.float64)
    if not (np.isfinite(denom) & (denom > 1e-10)).all():
        raise ValueError("both colors and every side site require nonconstant fitting targets")
    records = (normalize(eeg, source, waveform=True), normalize(hist, visible), torch.from_numpy(delay))
    y = torch.as_tensor(target/denom, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = LagReadout(eeg.shape[2], hist.shape[1], target.shape[2], tr["width"], tr["bands"])
    if arm == "history_capacity":
        parameters = sum(v.numel() for v in model.parameters())
        hidden = max(tr["width"], round((parameters - 6 * target.shape[2]) / (hist.shape[-1] + 1 + 6 * target.shape[2])))
        model = HistoryOnly(hist.shape[1], target.shape[2], hidden)
    equal = arm == "equal_time_weights"

    def predict(rows):
        if arm == "history_capacity":
            return model(records[1][rows])
        return model(*(value[rows] for value in records), equal_time=equal)

    optimize = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
    person_weight = np.zeros(len(meta), dtype=np.float32)
    person_weight[fit] = (participant_weights(meta, fit) * len(fit)).astype(np.float32)
    curve = []
    for epoch in range(1, landmarks[-1] + 1):
        model.train()
        for ids in seed_batches(fit, rng, tr["batch"]):
            predicted = predict(ids)
            loss = ((predicted-y[ids]).square().mean((1, 2)) * torch.from_numpy(person_weight[ids])).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite mechanism objective in {arm}")
            optimize.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimize.step()
        if epoch in landmarks:
            model.eval()
            with torch.inference_mode():
                metrics = dict(epoch=epoch)
                for name, rows in (("fit", fit), ("held", held)):
                    if rows is not None:
                        error = (torch.cat([predict(i) for i in np.array_split(rows, max(1, math.ceil(len(rows) / 128)))]) - y[rows]).square()
                        metrics[f"{name}_nmse"] = float(by_person(error.numpy(), meta, rows).mean())
            curve.append(metrics)
    return model, dict(eeg=source, history=visible, target_sd=denom), curve


@torch.inference_mode()
def predict_mechanism(model, inputs, delay, state, held, arm):
    a, h, _ = inputs
    records = (normalize(a[held], state["eeg"], waveform=True), normalize(h[held], state["history"]),
               torch.from_numpy(delay[held]))
    model.eval()
    pieces = np.array_split(np.arange(len(held)), max(1, math.ceil(len(held) / 128)))
    if arm == "history_capacity":
        fit = [model(records[1][i]) for i in pieces]
    else:
        fit = [model(*(value[i] for value in records), equal_time=arm == "equal_time_weights") for i in pieces]
    return torch.cat(fit).numpy() * state["target_sd"]


def labels(meta, rows, four_way):
    y = meta.iloc[rows].value.to_numpy(dtype=np.int64) - 4
    return y if four_way else y % 2


def clip_probabilities(logit, floor):
    log_p = logit - logsumexp(logit, axis=1, keepdims=True)
    p = np.maximum(np.exp(log_p), floor)
    return p / p.sum(1, keepdims=True)


def utility_metrics(logit, meta, rows, four_way, floor):
    actual = labels(meta, rows, four_way)
    p = clip_probabilities(logit, floor)
    return dict(probability=p, correct=p.argmax(axis=1) == actual, nll=-np.log(p[np.arange(len(p)), actual]))


def covariance_bank(wave, bands, shrinkage):
    parts = []
    for lo, hi in bands:
        sos = butter(3, [lo, hi], fs=200, btype="bandpass", output="sos")
        filtered = sosfiltfilt(sos, wave, axis=-1)
        covariance = np.einsum("ntcs,ntds->ncd", filtered, filtered)
        normalized = covariance / np.trace(covariance, axis1=-2, axis2=-1).clip(1e-10)[:, None, None]
        d = wave.shape[2]
        parts.append((1-shrinkage)*normalized + shrinkage/d*np.eye(d))
    return np.stack(parts, axis=1)


def fit_csp(covariance, meta, fit, n):
    filters = []
    for a, b in ((4, 5), (6, 7)):
        members = [fit[meta.value.iloc[fit].eq(value).to_numpy()] for value in (a, b)]
        weights = [participant_weights(meta, group) for group in members]
        means = [np.average(covariance[group], axis=0, weights=w) for group, w in zip(members, weights, strict=True)]
        vectors = [eigh(left, left + right)[1] for left, right in zip(*means, strict=True)]
        filters.extend([vectors[i][:, np.r_[0:n, -n:0]] for i in range(len(vectors))])
    bank = np.stack(filters).reshape(2, covariance.shape[1], covariance.shape[2], 2 * n)
    first, second = [np.einsum("bck,nbcd,bdk->nbk", head, covariance, head) for head in bank]
    return np.log(np.concatenate([first, second], axis=-1).clip(1e-10)).reshape(len(meta), -1), bank


def ridge_classifier(feature, meta, fit, held, penalty, four_way=False):
    mean, spread = train_scale(feature, fit)
    x = (feature-mean)/spread
    coeffs = []
    sessions = meta.session.to_numpy(dtype=int)
    logit = np.empty((len(held), 4 if four_way else 2), dtype=float)
    masks = ((np.ones(len(fit), dtype=bool), np.ones(len(held), dtype=bool)),) if four_way else tuple(
        (sessions[fit] == i, sessions[held] == i) for i in (1, 2))
    for use_fit, use_held in masks:
        train = fit[use_fit]
        model = LogisticRegression(C=1 / penalty, max_iter=1000)
        model.fit(x[train], labels(meta, train, four_way), sample_weight=participant_weights(meta, train)*len(train))
        scores = model.decision_function(x[held[use_held]])
        logit[use_held] = scores if four_way else np.column_stack((-scores / 2, scores / 2))
        coeffs.append(dict(coef=model.coef_, intercept=model.intercept_))
    return logit, dict(center=mean, scale=spread, penalty=penalty, heads=coeffs)


def bounded_labels(meta, rows, cap):
    selected = []
    for _, group in meta.iloc[rows].sort_values("trial_ordinal").groupby([*LEVEL, "value"], sort=True):
        available = group.index.to_numpy()
        choose = np.linspace(0, len(available)-1, min(cap, len(available)), dtype=int)
        selected.extend(available[choose])
    return np.asarray(sorted(selected), dtype=int)


def train_utility(eeg, hb, meta, fit, held, cfg, seed, arm, landmarks, *, four_way=False, updates_per_epoch=None):
    tr = cfg["training"]
    source = None if arm == "hb_trainable" else train_scale(eeg, fit, waveform=True)
    optical = None if arm == "eeg_trainable" else train_scale(hb, fit)
    x = None if source is None else normalize(eeg, source, waveform=True)
    h = None if optical is None else normalize(hb, optical)
    y = torch.from_numpy(labels(meta, np.arange(len(meta)), four_way))
    paired = torch.from_numpy(meta.session.to_numpy(dtype=np.int64)-1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = DirectionReadout(eeg.shape[2] if x is not None else 0, hb.shape[-1] if h is not None else 0,
                             width=tr["width"], bands=tr["bands"], four_way=four_way)

    def predict(rows):
        return model(x[rows] if x is not None else None, h[rows] if h is not None else None,
                     None if four_way else paired[rows])

    opt = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
    weighted = np.zeros(len(meta), dtype=np.float32)
    weighted[fit] = (participant_weights(meta, fit)*len(fit)).astype(np.float32)
    curve = []
    for ep in range(1, landmarks[-1] + 1):
        model.train()
        batches = seed_batches(fit, rng, tr["batch"])
        if updates_per_epoch is not None:
            while len(batches) < updates_per_epoch:
                batches.extend(seed_batches(fit, rng, tr["batch"]))
            batches = batches[:updates_per_epoch]
        for ix in batches:
            objective = (F.cross_entropy(predict(ix), y[ix], reduction="none") * torch.from_numpy(weighted[ix])).mean()
            if not torch.isfinite(objective):
                raise ValueError(f"nonfinite utility fit in {arm}")
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
        if ep in landmarks:
            model.eval()
            row = dict(epoch=ep)
            with torch.inference_mode():
                for name, rows in (("fit", fit), ("held", held)):
                    if rows is not None:
                        joined = torch.cat([predict(i) for i in np.array_split(rows, max(1, math.ceil(len(rows)/128)))])
                        m = utility_metrics(joined.numpy(), meta, rows, four_way, cfg["scoring"]["probability_floor"])
                        row[f"{name}_nll"] = float(by_person(m["nll"], meta, rows).mean())
                        row[f"{name}_ba"] = float(by_person(m["correct"], meta, rows).mean())
            curve.append(row)
    return model, {"eeg": source, "hb": optical}, curve


@torch.inference_mode()
def predict_utility(model, state, eeg, hb, meta, rows, *, availability=(True, True), donors=None):
    source_rows = rows if donors is None else donors[rows]
    x = normalize(eeg[source_rows], state["eeg"], waveform=True) if state["eeg"] is not None else None
    h = normalize(hb[rows], state["hb"]) if state["hb"] is not None else None
    pair = torch.from_numpy(meta.session.iloc[rows].to_numpy(dtype=np.int64)-1)
    pieces = np.array_split(np.arange(len(rows)), max(1, math.ceil(len(rows)/128)))
    values = [model(x[i] if x is not None else None, h[i] if h is not None else None,
                    None if model.four_way else pair[i], observe=availability) for i in pieces]
    return torch.cat(values).numpy()


def load_prepared(reader, cfg, identity=None):
    paths = {name: OUTPUT / name for name in
             ("timing_and_support_local.csv", "cap_geometry.csv", "prepared_events_local.csv",
              "prepared_inputs_local.npz", "native_optical_quality.csv")}
    receipt = OUTPUT / "prepared_receipt.json"
    if identity is not None and receipt.is_file():
        prior = json.loads(receipt.read_text())
        if prior["identity"] != identity or not all(path.is_file() and file_sha256(path) == prior["files"][name]
                                                 for name, path in paths.items()):
            raise ValueError("retained MIND prepared inputs or their source lineage changed")
        with np.load(paths["prepared_inputs_local.npz"], allow_pickle=False) as pack:
            data = dict(pack)
        return (pd.read_csv(paths["timing_and_support_local.csv"]), pd.read_csv(paths["prepared_events_local.csv"]),
                data, pd.read_csv(paths["cap_geometry.csv"]))
    jobs = [(f"sub-{person:02d}", run, split) for split, people in COHORT.items() for person, run in product(people, RUNS[split])]
    planned, admitted, parts, geometry = [], [], [], []
    quality = []
    with ThreadPoolExecutor(cfg["runtime"]["prep_workers"]) as pool:
        tasks = [pool.submit(prepare_one, reader, *entry, cfg) for entry in jobs]
        for entry, future in zip(jobs, tasks, strict=True):
            try:
                ledger, rows, locations, provenance = future.result()
            except (OSError, ValueError, KeyError) as error:
                subject, run, split = entry
                ledger = [dict(subject=subject, run=run, split=split, session=p, trial_ordinal=i,
                               status=f"record_unavailable | {type(error).__name__}: {error}")
                          for p, i in product((1, 2), range(20))]
                rows, locations, provenance = [], [], {}
            print(f"MIND {entry[2]} {entry[0]} {entry[1]} admitted {len(rows)}/{len(ledger)}", flush=True)
            planned.extend(ledger)
            admitted.extend(row for row in ledger if row["status"] == "valid")
            parts.extend(rows)
            record_quality = provenance.get("native_optical_quality", {})
            lengths = provenance.get("selected_source_detector_m") or [None] * len(locations)
            geometry.extend(dict(subject=entry[0], run=entry[1], side=side, site=site, distance_m=dist,
                                 source_detector_m=length)
                            for (side, site, dist), length in zip(locations, lengths, strict=True))
            if "support_amendment" in cfg:
                quality.append(dict(subject=entry[0], run=entry[1], split=entry[2], **record_quality))
    full = pd.DataFrame(planned)
    full.to_csv(paths["timing_and_support_local.csv"], index=False)
    geo = pd.DataFrame(geometry, columns=("subject", "run", "side", "site", "distance_m", "source_detector_m"))
    geo.to_csv(paths["cap_geometry.csv"], index=False)
    pd.DataFrame(quality, columns=("subject", "run", "split", "pairs_planned", "pairs_identity_verified", "pairs_flat_complete",
                                  "pairs_available_for_geometry", "selected_sites_changed_by_offline_flat_qc")).to_csv(
        paths["native_optical_quality.csv"], index=False)
    if not admitted or len(admitted) != len(parts):
        raise ValueError("the public automatic-marker source does not supply any complete strict trial support")
    meta = pd.DataFrame(admitted)
    data = {key: np.stack([part[key] for part in parts]) for key in parts[0]}
    for split in COHORT:
        support = meta.loc[meta.split.eq(split)].groupby("subject").value.agg(set)
        if (len(support) != len(COHORT[split]) or not support.map(set(DIRECTIONS).__eq__).all()):
            raise ValueError(f"public {split} roster lost all eligible trials for a person/direction; retain failure in ledger")
    if identity is not None:
        meta.to_csv(paths["prepared_events_local.csv"], index=False)
        save_npz_atomic(paths["prepared_inputs_local.npz"], **data)
        atomic(receipt, dict(identity=identity, files={name: file_sha256(path) for name, path in paths.items()}))
    return full, meta, data, geo


def init_pool(state):
    SHARED.update(state)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def save_checkpoint(path, model, transform, budget):
    if type(transform) not in (dict,):
        raise ValueError("expected explicit preprocessing state")
    state = {k: (tuple(torch.as_tensor(x) for x in v) if isinstance(v, tuple) else torch.as_tensor(v) if v is not None else None)
             for k, v in transform.items()}
    temp = path.with_suffix(".partial")
    torch.save(dict(weights=model.state_dict(), fit_state=state, epochs=budget), temp)
    temp.replace(path)


def resumed_fit(family, arm, side, seed, fold, epochs, checkpoint, receipt, identity):
    """Restart at the first unfinished fit and validate any completed prediction files."""
    receipt = Path(receipt)
    expected = dict(identity=identity, family=family, arm=arm, side=side, seed=seed, fold=fold, epochs=epochs)
    if receipt.is_file():
        prior = json.loads(receipt.read_text())
        if prior["request"] != expected:
            raise ValueError("retained MIND fit differs from the scoped request")
        for path, digest in prior["files"].items():
            path = ROOT / path
            if not path.is_file() or file_sha256(path) != digest:
                raise ValueError("completed MIND fit has changed weights or predictions")
        return prior["result"]
    result = fit_trial_job(family, arm, side, seed, fold, epochs, checkpoint)
    files = {} if checkpoint is None else {str(p.relative_to(ROOT)): file_sha256(p)
                                          for p in (checkpoint.with_suffix(".pt"), checkpoint.with_suffix(".npz"))}
    atomic(receipt, dict(request=expected, result=result, files=files))
    return result


def fit_trial_job(family, arm, side, seed, fold, epochs, path):
    panel = SHARED["comparison_panels"][family] if "comparison_panels" in SHARED else SHARED
    meta, data, cfg = (panel[key] for key in ("meta", "data", "cfg"))
    fit, held = panel["folds"][fold] if fold >= 0 else panel["external"]
    start = time.monotonic()
    query = held if fold >= 0 else None
    if family == "mechanism":
        donor = panel["mechanism_donor"]
        rows = paired_inputs(data, meta, side, arm, donor)
        model, fit_state, trace = mechanism_fit(rows, data["delay"], meta, fit, query, cfg, seed, arm, epochs)
        if path is not None:
            values = {"paired" if arm == "paired" else arm: predict_mechanism(model, rows, data["delay"], fit_state, held, arm)}
            if arm == "paired":
                for view in ("donor_replay", "pre_cue_eeg_replay", "reverse_early_bins"):
                    override = paired_inputs(data, meta, side, view, donor)
                    values[view] = predict_mechanism(model, override, data["delay"], fit_state, held, "paired")
                with torch.inference_mode():
                    context = model.history(normalize(rows[1][held], fit_state["history"]))
                    values["lag_weights"] = model.lag_weights(context, torch.as_tensor(data["delay"][held])).numpy()
            values["truth"] = rows[-1][held]
            values["fitting_sd"] = fit_state["target_sd"]
    else:
        core = data["eeg"][:, :, :8]
        hb = panel["utility_hb"]
        actual_fit = (bounded_labels(meta, fit, cfg["training"]["max_low_label_trials_per_person_run_class"])
                      if arm == "low_label_fusion" else fit)
        same_updates = math.ceil(len(fit) / cfg["training"]["batch"]) if arm == "low_label_fusion" else None
        model, fit_state, trace = train_utility(core, hb, meta, actual_fit, query, cfg, seed, arm, epochs,
                                                four_way=arm == "four_way_fusion", updates_per_epoch=same_updates)
        if path is not None:
            values = {arm: predict_utility(model, fit_state, core, hb, meta, held)}
            if arm == "fusion_trainable":
                for name, ports in (("eeg_masked", (False, True)), ("hb_masked", (True, False))):
                    values[name] = predict_utility(model, fit_state, core, hb, meta, held, availability=ports)
                donor = panel["utility_donor"]
                usable = held[donor[held] >= 0]
                if not np.array_equal(usable, held):
                    raise ValueError("unexpected incomplete label-blind donor control")
                values["label_blind_eeg_donor"] = predict_utility(model, fit_state, core, hb, meta, held, donors=donor)
    if path is not None:
        location = Path(path)
        save_checkpoint(location.with_suffix(".pt"), model, fit_state, epochs[-1])
        if not all(np.isfinite(value).all() for value in values.values()):
            raise ValueError(f"nonfinite completed {family} predictions")
        save_npz_atomic(location.with_suffix(".npz"), held=held, **values)
    params = sum(v.numel() for v in model.parameters() if v.requires_grad)
    return dict(family=family, arm=arm, side=side, seed=seed, fold=fold, landmarks=epochs, curves=trace,
                seconds=time.monotonic()-start, parameters=params, chosen_rows=len(actual_fit) if family == "utility" else len(fit),
                path=str(Path(path).relative_to(ROOT)) if path is not None else None)


def launch_fits(state, cfg, identity, *, out=None, neural=None):
    out = OUTPUT if out is None else Path(out)
    target = out / "fit_checkpoints_local"
    receipts = out / "fit_receipts"
    target.mkdir(parents=True, exist_ok=True)
    receipts.mkdir(exist_ok=True)
    if neural is None:
        neural = [("mechanism", arm, side) for side, arm in product(SIDES, MECH_ARMS)] + [("utility", arm, "all") for arm in PRACTICE_ARMS]
    landmarks = cfg["training"]["epochs"]
    with ProcessPoolExecutor(cfg["runtime"]["fit_workers"], mp_context=get_context("spawn"),
                             initializer=init_pool, initargs=(state,)) as pool:
        futures = {}
        for job, seed, fold in product(neural, cfg["training"]["seeds"], range(len(state["folds"]))):
            key = "_".join(map(str, (*job, seed, fold)))
            task = pool.submit(resumed_fit, *job, seed, fold, landmarks, None, receipts / f"{key}.json", identity)
            futures[task] = (job, seed, fold)
        rows = []
        for task in as_completed(futures):
            item = task.result()
            rows.append(item)
            print(f"{item['family']} {item['side']}/{item['arm']} seed {item['seed']} fit fold {item['fold']} "
                  f"elapsed {item['seconds']:.1f}s", flush=True)
        rows.sort(key=lambda row: (row["family"], row["side"], row["arm"], row["seed"], row["fold"]))
        selected = {}
        for family, risk in (("mechanism", "held_nmse"), ("utility", "held_nll")):
            trace = pd.DataFrame([curve for row in rows if row["family"] == family for curve in row["curves"]])
            if trace.empty:
                continue
            score = trace.groupby("epoch")[risk].mean()
            allowed = score[score <= score.min()+.005]
            selected[family] = dict(epochs=int(allowed.index[0]), held_training_person=score.to_dict(),
                                    cap_censored=bool(score.iloc[:-1].min() - score.iloc[-1] > .005))
        atomic(out / "fit_selection.json", dict(selection=selected, fits=rows))
        final = []
        pending = []
        for job, seed in product(neural, cfg["training"]["seeds"]):
            key = "_".join(map(str, (*job, seed)))
            pending.append(pool.submit(resumed_fit, *job, seed, -1, [selected[job[0]]["epochs"]], target / key,
                                       receipts / f"{key}_final.json", identity))
        for task in as_completed(pending):
            item = task.result()
            final.append(item)
            print(f"{item['family']} {item['side']}/{item['arm']} seed {item['seed']} external fit "
                  f"elapsed {item['seconds']:.1f}s", flush=True)
        final.sort(key=lambda row: (row["family"], row["side"], row["arm"], row["seed"]))
    atomic(out / "fits.json", dict(selected=selected, final=final))
    return selected, final


def covariates(meta, data, cfg):
    p = meta.trial_ordinal.to_numpy(dtype=np.float32) / 20
    bands = cfg["support"]["eeg_spectral_hz"]
    core, hb = data["eeg"][:, :, :8], data["history"][:, -3:].reshape(len(meta), -1)
    eeg = spectral(core, bands)
    views = dict(protocol_phase=np.column_stack((p, p*p)), pre_cue_eeg=spectral(data["pre"], bands),
                 cue_eeg=spectral(data["cue"], bands), occipital_frontal_eeg=spectral(data["eeg"][:, :, 8:], bands),
                 eeg_spectral=eeg, hb_only=hb, raw_fusion=np.column_stack((eeg, hb)))
    return views, hb


def archive_linear(states, filename):
    packed = {}
    for name, data in states.items():
        for field, value in data.items():
            if isinstance(value, list) and all(isinstance(head, dict) for head in value):
                for i, head in enumerate(value):
                    packed.update({f"{name}__{field}{i}__{key}": array for key, array in head.items()})
            else:
                packed[f"{name}__{field}"] = value
    save_npz_atomic(filename, **packed)


def report_person_rows(values, meta, held, fields):
    return [dict(fields, subject=person, **{key: float(summary.loc[person]) for key, summary in values.items()},
                 trials=int(meta.subject.iloc[held].eq(person).sum())) for person in values[next(iter(values))].index]


def score_utility(state, final, cfg):
    meta, data = state["meta"], state["data"]
    fit, held = state["external"]
    folds = state["folds"]
    floor = cfg["scoring"]["probability_floor"]
    penalties = cfg["training"]["ridge_strengths"]
    views, _ = covariates(meta, data, cfg)
    bank = covariance_bank(data["eeg"][:, :, :8], cfg["support"]["eeg_spectral_hz"], cfg["training"]["csp_shrinkage"])
    n = cfg["training"]["csp_components_per_end"]
    csp = [fit_csp(bank, meta, f, n)[0] for f, _ in folds]
    views["filter_bank_csp"], csp_banks = fit_csp(bank, meta, fit, n)
    people, trials, selection, saved = [], [], [], {}

    def emit(method, seed, four_way, logit):
        metrics = utility_metrics(logit, meta, held, four_way, floor)
        gate = "four_way" if four_way else "known_pair"
        for pair in ("all", 1, 2):
            pick = np.arange(len(held)) if pair == "all" else np.flatnonzero(meta.session.iloc[held].eq(pair))
            values = {key: by_person(metrics[name][pick], meta, held[pick]) for key, name in (("ba", "correct"), ("nll", "nll"))}
            people.extend(report_person_rows(values, meta, held[pick], dict(method=method, seed=seed, task=gate, pair=pair)))
        rows = meta.iloc[held][[*LEVEL, "trial_ordinal", "value"]].copy()
        rows = rows.assign(method=method, seed=seed, task=gate, correct=metrics["correct"], nll=metrics["nll"],
                           prediction=(metrics["probability"].argmax(1) + (4 if four_way else 2 * rows.session.to_numpy()+2)))
        for i, p in enumerate(metrics["probability"].T):
            rows[f"p_{i}"] = p
        trials.append(rows)

    priors = np.full((len(held), 4), np.log(floor))
    pair = meta.session.iloc[held].to_numpy(dtype=int)-1
    priors[np.arange(len(held)), 2 * pair] = 0
    priors[np.arange(len(held)), 2 * pair+1] = 0
    emit("schedule", -1, True, priors)
    emit("schedule", -1, False, np.zeros((len(held), 2)))
    for method, x in views.items():
        directions = [False, True] if method in {"eeg_spectral", "hb_only", "raw_fusion"} else [False]
        for four_way in directions:
            name = f"{method}_{'four' if four_way else 'pair'}"
            cv = []
            for pen in penalties:
                values = []
                for i, (sub, internal) in enumerate(folds):
                    feature = csp[i] if method == "filter_bank_csp" else x
                    prediction, _ = ridge_classifier(feature, meta, sub, internal, pen, four_way)
                    scored = utility_metrics(prediction, meta, internal, four_way, floor)
                    values.extend(by_person(scored["nll"], meta, internal).to_list())
                risk = float(np.mean(values))
                cv.append((risk, pen))
                selection.append(dict(method=name, held_training_person_nll=risk, penalty=pen))
            selected = min(cv)[1]
            guess, model = ridge_classifier(x, meta, fit, held, selected, four_way)
            saved[name] = model
            emit(method, -1, four_way, guess)
    saved["filter_bank_csp_pair"]["filter_bank"] = csp_banks
    archive_linear(saved, OUTPUT / "utility_readouts_local.npz")
    pd.DataFrame(selection).to_csv(OUTPUT / "utility_ridge_selection.csv", index=False)
    for record in final:
        if record["family"] != "utility":
            continue
        with np.load((ROOT / record["path"]).with_suffix(".npz"), allow_pickle=False) as field:
            np.testing.assert_array_equal(field["held"], held)
            for method in set(field.files)-{"held"}:
                emit(method, record["seed"], record["arm"] == "four_way_fusion", field[method])
    pd.concat(trials, ignore_index=True).to_csv(OUTPUT / "utility_predictions_local.csv", index=False)
    table = pd.DataFrame(people)
    table.to_csv(OUTPUT / "utility_people.csv", index=False)
    return table


def score_mechanism(state, final, cfg, *, out=None, sides=SIDES):
    out = OUTPUT if out is None else Path(out)
    meta, data = state["meta"], state["data"]
    fit, held = state["external"]
    folds = state["folds"]
    donor = state["mechanism_donor"]
    people, all_values, states, selected = [], {}, {}, []
    for side in sides:
        _, history, target = paired_inputs(data, meta, side, "paired", donor)
        sd = target[fit].std((0, 1), dtype=np.float64)
        if not (np.isfinite(sd) & (sd > 0)).all():
            raise ValueError(f"MIND {side} target has missing or flat fit-only score coordinate")
        candidates = []
        for penalty in cfg["training"]["ridge_strengths"]:
            checks = []
            for sub, inner in folds:
                prediction, _ = ridge_regression(history, target, meta, sub, inner, penalty)
                scale = target[sub].std((0, 1), dtype=np.float64)
                checks.extend(by_person(((prediction-target[inner])/scale)**2, meta, inner).to_list())
            candidates.append((float(np.mean(checks)), penalty))
        risk, pen = min(candidates)
        selected.append(dict(side=side, penalty=pen, held_training_person_nmse=risk))
        predict, states[side] = ridge_regression(history, target, meta, fit, held, pen)
        all_values[(side, "history_ridge", -1)] = predict
        all_values[(side, "truth", -1)] = target[held]
        for record in final:
            if record["family"] != "mechanism" or record["side"] != side:
                continue
            with np.load((ROOT / record["path"]).with_suffix(".npz"), allow_pickle=False) as field:
                np.testing.assert_array_equal(field["held"], held)
                np.testing.assert_array_equal(field["fitting_sd"], sd)
                np.testing.assert_array_equal(field["truth"], target[held])
                for key in set(field.files)-{"held", "truth", "fitting_sd"}:
                    all_values[(side, key, record["seed"])] = field[key]
        for (use_side, method, seed), pred in all_values.items():
            if use_side != side or method in {"truth", "lag_weights"}:
                continue
            scaled = ((pred-target[held])/sd)**2
            for color, indexes in (("both", slice(None)), ("HbO", slice(0, None, 2)), ("HbR", slice(1, None, 2))):
                measures = dict(nmse=by_person(scaled[..., indexes], meta, held))
                people.extend(report_person_rows(measures, meta, held, dict(side=side, method=method, seed=seed, color=color)))
    archive_linear(states, out / "mechanism_history_readouts_local.npz")
    pd.DataFrame(selected).to_csv(out / "mechanism_history_selection.csv", index=False)
    save_npz_atomic(out / "mechanism_predictions_local.npz", **{"__".join(map(str, key)): value for key, value in all_values.items()})
    table = pd.DataFrame(people)
    table.to_csv(out / "mechanism_people.csv", index=False)
    return table, all_values


def score_auxiliary(state, cfg, identity):
    """Control all C3 forecast arms with the same measured nuisance history."""
    out = OUTPUT / "auxiliary_sensitivity"
    out.mkdir(exist_ok=True)
    parent_meta, parent_data = state["meta"], state["data"]
    observed = np.flatnonzero(np.isfinite(parent_data["auxiliary"]).all(axis=1))
    all_classes = parent_meta.iloc[observed].groupby("subject").value.agg(set)
    supported_people = all_classes.index[all_classes.map(set(DIRECTIONS).__eq__)]
    observed = observed[parent_meta.subject.iloc[observed].isin(supported_people)]
    candidates = parent_meta.iloc[observed].reset_index(drop=True)
    kept = observed[common_donor_support(candidates, cfg["scoring"]["seed"])]
    meta = parent_meta.iloc[kept].reset_index(drop=True)
    counts = {
        split: int(part.groupby("subject").value.agg(set).map(set(DIRECTIONS).__eq__).sum())
        for split in COHORT for part in [meta.loc[meta.split.eq(split)]]
    }
    if any(counts[split] < minimum for split, minimum in cfg["auxiliary_sensitivity"]["minimum_people"].items()):
        result = dict(status="insufficient_complete_nuisance_support", people=counts, trials=len(meta))
        atomic(out / "summary.json", result)
        return result
    kept = kept[meta.subject.map(meta.groupby("subject").value.agg(set).map(set(DIRECTIONS).__eq__))]
    meta = parent_meta.iloc[kept].reset_index(drop=True)
    data = {key: arrays[kept] for key, arrays in parent_data.items()}
    data["nuisance"] = data["auxiliary"]
    donors = matched_donors(meta, cfg["scoring"]["seed"])
    if (donors < 0).any():
        raise ValueError("auxiliary control lost matched donor opportunities")
    subsets = dict(state, meta=meta, data=data, cfg=cfg, mechanism_donor=donors)
    folds, fit, held = partition(meta, cfg)
    subsets.update(folds=folds, external=(fit, held))
    meta.assign(primary_row_index=kept, complete_case_donor=donors).to_csv(out / "complete_case_events_local.csv", index=False)
    arm_identity = dict(parent=identity, primary_row_indices_sha256=hashlib.sha256(kept.tobytes()).hexdigest())
    eligible_arms = [("mechanism", arm, "C3") for arm in ("paired", "history_capacity", "donor_fit")]
    selected, final = launch_fits(subsets, cfg, arm_identity, out=out, neural=eligible_arms)
    mechanism, _ = score_mechanism(subsets, final, cfg, out=out, sides=("C3",))

    frozen_views, _ = covariates(meta, data, cfg)
    utility_inputs = {k: frozen_views[k] for k in ("eeg_spectral", "hb_only", "raw_fusion")}
    utility_inputs["auxiliary_only"] = data["nuisance"]
    for key in ("eeg_spectral", "hb_only", "raw_fusion"):
        utility_inputs[key + "_plus_auxiliary"] = np.column_stack((utility_inputs[key], data["nuisance"]))
    floor = cfg["scoring"]["probability_floor"]
    selection, utility, states = [], [], {}
    for method, features in utility_inputs.items():
        scores = []
        for penalty in cfg["training"]["ridge_strengths"]:
            fold_people = []
            for inner_fit, inner_held in folds:
                logits, _ = ridge_classifier(features, meta, inner_fit, inner_held, penalty)
                losses = utility_metrics(logits, meta, inner_held, False, floor)["nll"]
                fold_people.extend(by_person(losses, meta, inner_held).to_list())
            scores.append((float(np.mean(fold_people)), penalty))
        risk, penalty = min(scores)
        logits, states[method] = ridge_classifier(features, meta, fit, held, penalty)
        metrics = utility_metrics(logits, meta, held, False, floor)
        averages = {name: by_person(metrics[field], meta, held) for name, field in (("ba", "correct"), ("nll", "nll"))}
        utility.extend(report_person_rows(averages, meta, held, dict(method=method)))
        selection.append(dict(method=method, selected_penalty=penalty, held_training_person_nll=risk))
    table = pd.DataFrame(utility)
    table.to_csv(out / "utility_people.csv", index=False)
    pd.DataFrame(selection).to_csv(out / "utility_selection.csv", index=False)
    archive_linear(states, out / "utility_readouts_local.npz")
    mechs = mechanism[mechanism.color.eq("both")].groupby(["method", "subject"]).nmse.mean().unstack(0)
    methods = ("history_ridge", "history_capacity", "donor_fit", "donor_replay")
    rng = np.random.default_rng(cfg["scoring"]["seed"])
    draws = cfg["scoring"]["bootstrap_people"]
    paired = {method: paired_interval(mechs[method] - mechs["paired"], draws, rng) for method in methods}
    combined = "raw_fusion_plus_auxiliary"
    practical = {}
    for name, sign in (("ba", 1), ("nll", -1)):
        wide = table.pivot(index="subject", columns="method", values=name)
        practical[name] = {ref: paired_interval(sign * (wide[combined] - wide[ref]), draws, rng)
                           for ref in wide if ref != combined}
    result = dict(status="completed", people=counts, trials=len(meta), fit_trials=len(fit), held_trials=len(held),
                  selected=selected, mechanism_nmse=mechs.mean().to_dict(), mechanism_person_paired_gains=paired,
                  utility=table.groupby("method")[["ba", "nll"]].mean().to_dict(orient="index"), utility_person_paired_gains=practical)
    atomic(out / "summary.json", result)
    return result


def paired_interval(difference, draws, rng):
    values = np.asarray(difference, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("paired contrasts require finite effects on identical participants")
    resampled = rng.integers(len(values), size=(draws, len(values)))
    return dict(people=len(values), gain=float(values.mean()), favorable=int((values > 0).sum()),
                participant_bootstrap_95=np.quantile(values[resampled].mean(1), (.025,.975)).tolist())


def paired_contrasts(mechanism, utility, cfg):
    b = cfg["scoring"]["bootstrap_people"]
    rng = np.random.default_rng(cfg["scoring"]["seed"])

    def compare(wide, candidate, reference, quantity, sign):
        return dict(quantity=quantity, candidate=candidate, reference=reference,
                    **paired_interval(sign * (wide[candidate] - wide[reference]), b, rng))

    values = mechanism[mechanism.color.eq("both")].groupby(["side", "subject", "method"]).nmse.mean()
    coupling = []
    for side in SIDES:
        table = values.loc[side].unstack()
        coupling.extend(dict(side=side, **compare(table, "paired", ref, "nmse", -1))
                        for ref in table.columns if ref != "paired")
    # The side contrast subtracts nonlocal model improvement under matched scoring conditions.
    for reference in ("history_ridge", "donor_fit", "donor_replay"):
        left, right = [values.loc[side].unstack() for side in SIDES]
        gains = pd.DataFrame({"C3": left[reference] - left.paired, "C4": right[reference] - right.paired})
        coupling.append(dict(side="C3_minus_C4", **compare(gains, "C3", "C4", f"{reference}_nmse_gain", 1)))
    p = utility[utility.pair.eq("all")].groupby(["task", "subject", "method"])[["ba", "nll"]].mean()
    mechanisms = pd.DataFrame(coupling)
    practical = []
    for task, method in (("known_pair", "fusion_trainable"), ("four_way", "four_way_fusion")):
        table = p.loc[task].unstack()
        for quantity, sign in (("ba", 1), ("nll", -1)):
            wide = table[quantity]
            practical.extend(dict(task=task, **compare(wide, method, ref, quantity, sign))
                             for ref in wide.columns if ref != method)
    return mechanisms, pd.DataFrame(practical)


def render(mechanism, utility, values, state, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta, support = state["meta"], cfg["support"]
    _, held = state["external"]
    first = cfg["training"]["seeds"][0]
    m = mechanism[mechanism.color.eq("both")].groupby(["side", "method"]).nmse.mean().unstack(0)
    u = utility[utility.pair.eq("all")].groupby(["task", "method"]).ba.mean().unstack(0)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    m.sort_index(ascending=False).plot.barh(ax=ax[0], color=["#4477aa", "#cc6677"], width=.75)
    ax[0].set(xlabel="Participant-balanced NMSE", ylabel="", title="Delayed relative Hb forecast")
    u.sort_index(ascending=False).plot.barh(ax=ax[1], color=["#228833", "#aa4499"], width=.75)
    ax[1].axvline(.50, color="#555555", ls="--", label="schedule chance")
    ax[1].set(xlabel="Participant-balanced accuracy", ylabel="", title="Known-pair and unconditioned direction")
    fig.suptitle("MIND | independent people in acquisition 03")
    fig.savefig(OUTPUT / "paired_endpoints.png", dpi=200)
    plt.close(fig)

    truth = values[("C3", "truth", -1)]
    baseline = values[("C3", "history_ridge", -1)]
    residual = np.square(baseline-truth).mean((1, 2))
    choices = {"fixed": 0}
    people = meta.iloc[held].subject.reset_index(drop=True)
    rng = np.random.default_rng(cfg["scoring"]["seed"])
    for label, ids in (("random", rng.permutation(len(held))), ("difficult", np.argsort(-residual, kind="stable"))):
        prior = set(people.iloc[list(choices.values())])
        choices[label] = int(next(i for i in ids if people.iloc[i] not in prior))
    t = np.arange(*support["delayed_hb_s"]) + .5
    fh, axes = plt.subplots(3, 2, figsize=(10, 7.4), sharex=True, layout="constrained")
    rows = []
    for (case, i), row in zip(choices.items(), axes, strict=True):
        for color, axis in enumerate(row):
            line = [truth, baseline, values[("C3", "paired", first)], values[("C3", "donor_replay", first)]]
            for v, legend, style in zip(line, ("Measured", "Hb history", "Paired EEG", "EEG donor"), ("k-", "--", "-", "-."), strict=True):
                axis.plot(t, v[i, :, color], style, label=legend)
            axis.set(title=f"{case} | {people.iloc[i]} | {(('HbO','HbR')[color])}", ylabel="Relative absorbance Hb index")
            axis.grid(alpha=.2)
        rows.append(dict(case=case, held_row=int(held[i]), seed=first, side="C3", method="one_predeclared_C3_site"))
    axes[0, 0].legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Seconds from native directional marker")
    fh.suptitle("MIND | same-site held future-bin means following the visible cutoff")
    fh.savefig(OUTPUT / "waveforms_local.png", dpi=200)
    plt.close(fh)
    pd.DataFrame(rows).to_csv(OUTPUT / "waveform_cases_local.csv", index=False)

    seeds = cfg["training"]["seeds"]
    subject_index = people.to_numpy()
    early = np.arange(*support["early_eeg_s"]) + .5
    weight_by_side = {}
    for side in SIDES:
        fields = np.stack([values[side, "lag_weights", seed] for seed in seeds])
        # Each heat-map cell averages over model channels, seeds, and equal
        # held-person means of trial weights. Rows remain probability mixtures.
        weights = fields.mean(axis=(0, 4))
        weight_by_side[side] = np.stack([weights[subject_index == name].mean(0) for name in np.unique(subject_index)]).mean(0)
        np.testing.assert_allclose(weight_by_side[side].sum(1), 1., atol=2e-6)
    lag, panels = plt.subplots(1, 2, figsize=(8, 5), sharey=True, layout="constrained")
    for side, panel in zip(SIDES, panels, strict=True):
        image = panel.imshow(weight_by_side[side], origin="lower", aspect="auto", vmin=0, vmax=1, cmap="viridis")
        panel.set(title=f"{side} neighborhood", xlabel="Early EEG bin center (s)",
                  xticks=range(len(early)), xticklabels=early, yticks=range(len(t)), yticklabels=t)
        for (late, source), weight in np.ndenumerate(weight_by_side[side]):
            panel.text(source, late, f"{weight:.2f}", ha="center", va="center", color="black" if weight > .6 else "white")
    panels[0].set_ylabel("Delayed optical bin center (s)")
    lag.colorbar(image, ax=panels, label="Average model weight", shrink=.75)
    lag.suptitle("Fixed directional-marker clock | model mixing across early EEG bins")
    lag.savefig(OUTPUT / "learned_lag_weights.png", dpi=220)
    plt.close(lag)

    grouped = mechanism[mechanism.color.eq("both")].groupby(["side", "subject", "method"]).nmse.mean()
    references = {"history_ridge": "History ridge", "history_capacity": "History, matched capacity",
                  "donor_fit": "Donor, independently fitted", "donor_replay": "Donor, replaced EEG",
                  "opposite_eeg_side": "Opposite EEG neighborhood", "equal_time_weights": "Equal early-bin weights"}
    fit_figure, comparisons = plt.subplots(1, 2, figsize=(12, 5.3), sharey=True, layout="constrained")
    for side, axis in zip(SIDES, comparisons, strict=True):
        same = grouped.loc[side].unstack()
        for row, (method, _) in enumerate(references.items()):
            gain = same[method] - same["paired"]
            axis.scatter(gain, np.full(len(gain), row), s=20, color="#4477aa", alpha=.75)
            axis.scatter(gain.mean(), row, marker="D", s=45, color="#aa3377")
        axis.axvline(0, ls="--", color="#333333", linewidth=.8)
        axis.set(title=f"{side} neighborhood", xlabel="Reference NMSE − paired EEG NMSE",
                 yticks=range(len(references)), yticklabels=list(references.values()))
        axis.grid(axis="x", alpha=.2)
    fit_figure.suptitle("Held-participant EEG effects | circles represent people and diamonds represent means")
    fit_figure.savefig(OUTPUT / "mechanism_paired_people.png", dpi=220)
    plt.close(fit_figure)


def gated_source(cfg, config_path):
    source_path = config_path.with_name(cfg["source_contract"])
    source = yaml.safe_load(source_path.read_text())
    vendor = "source_schema" in cfg
    release = yaml.safe_load(SOURCE.read_text())["release"] if vendor else source["release"]
    if (source["analysis_contract"] != config_path.name or source["root"] != "data/MIND_sciencedb34326_v4"
            or release["license"] != "CC-BY-NC-4.0"
            or (vendor and (source["schema"] != VENDOR_SCHEMA or source["predecessor"] != SOURCE.name))):
        raise ValueError("unexpected MIND source contract")
    base = ROOT / cfg["source_manifest"] if "source_manifest" in cfg else ROOT / source["root"] / "source_manifest.json"
    receipt = json.loads(base.read_text())
    if (receipt["status"] != "completed" or receipt["schema"] != cfg.get("source_schema", "mind_mi2d_sciencedb_v4_automatic_v1")
            or receipt["release"] != release
            or (vendor and receipt.get("phase") != "complete_native")
            or receipt["analysis_contract_sha256"] != file_sha256(config_path)
            or receipt["source_contract_sha256"] != file_sha256(source_path)
            or len(receipt["records"]) != sum(len(people) * len(RUNS[split]) for split, people in COHORT.items())
            or set((p["subject"], p["run"], p["split"]) for p in receipt["records"]) !=
            {(f"sub-{person:02d}", run, split) for split, people in COHORT.items() for person, run in product(people, RUNS[split])}):
        raise ValueError("MIND source release does not match the pinned automatic analysis scope")
    return base


def verified_optical_recovery(cfg):
    if "optical_audit" not in cfg:
        return None
    audit = ROOT / cfg["optical_audit"]["path"]
    if file_sha256(audit) != cfg["optical_audit"]["sha256"] or json.loads(audit.read_text())["status"] != "completed":
        raise ValueError("MIND vendor optical amendment lacks the prefit coordinate audit")
    return cfg["optical_audit"]["sha256"]


def supervised_environment(cfg):
    if (not os.environ.get("INVOCATION_ID") or any(os.environ.get(key) != "1"
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))):
        raise ValueError("launch measured jobs under a durable supervisor with one numerical thread")
    if max(cfg["runtime"]["prep_workers"], cfg["runtime"]["fit_workers"]) > len(os.sched_getaffinity(0)):
        raise ValueError("required physical CPU allocation is smaller than the registered worker pool")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return dict(pid=os.getpid(), unit=os.environ.get("PST_OPEN_MIND_UNIT"), invocation_id=os.environ["INVOCATION_ID"],
                command=os.sys.argv, cwd=str(Path.cwd()), affinity=sorted(os.sched_getaffinity(0)), **cfg["runtime"],
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())


def run_experiment(cfg, adapter, config_path=CONFIG):
    rt = supervised_environment(cfg)
    optics_audit = verified_optical_recovery(cfg)
    manifest = gated_source(cfg, config_path)
    sources = (Path(__file__), ROOT / "src/foundation/mind_direction.py", Path(adapter.__file__))
    if optics_audit is not None:
        sources += (ROOT / "src/data/mind_aux.py", ROOT / "src/data/mind_optical_audit.py")
    identity = dict(experiment=cfg["experiment_id"], config_sha256=file_sha256(config_path),
                    source_manifest_sha256=file_sha256(manifest), optical_audit_sha256=optics_audit,
                    sources={str(p.relative_to(ROOT)): file_sha256(p) for p in sources})
    with owner_lock(OUTPUT):
        status = OUTPUT / "status.json"
        if status.exists():
            old = json.loads(status.read_text())
            if old["identity"] != identity:
                raise ValueError("retained measured effects cannot be written with a new source identity")
            if old["status"] == "completed":
                return
        record = dict(status="running", runtime=rt, identity=identity)
        atomic(status, record)
        started = time.monotonic()
        try:
            (OUTPUT / "resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            loader = adapter.load_mind_vendor_record if optics_audit is not None else adapter.load_mind_record
            ledger, meta, data, geometry = load_prepared(loader, cfg, identity)
            panels = {}
            for mode, conditional in (("mechanism", True), ("utility", False)):
                panel, retained = donor_state(meta, data, cfg, conditional=conditional)
                panels[mode] = panel
                panel["meta"].assign(source_trial_row=retained, donor=panel[mode + "_donor"]).to_csv(
                    OUTPUT / f"{mode}_events_local.csv", index=False)
            state = dict(folds=panels["mechanism"]["folds"], comparison_panels=panels)
            budget, fits = launch_fits(state, cfg, identity)
            mechanism, values = score_mechanism(panels["mechanism"], fits, cfg)
            utility = score_utility(panels["utility"], fits, cfg)
            m, u = paired_contrasts(mechanism, utility, cfg)
            m.to_csv(OUTPUT / "mechanism_contrasts.csv", index=False)
            u.to_csv(OUTPUT / "utility_contrasts.csv", index=False)
            render(mechanism, utility, values, panels["mechanism"], cfg)
            auxiliary = score_auxiliary(panels["mechanism"], cfg, identity) if optics_audit is not None else None
            counts = {split: dict(planned=int(ledger.split.eq(split).sum()), strict_support=int(meta.split.eq(split).sum()),
                                  mechanism_scored=int(panels["mechanism"]["meta"].split.eq(split).sum()),
                                  utility_scored=int(panels["utility"]["meta"].split.eq(split).sum()),
                                  people=int(meta.loc[meta.split.eq(split), "subject"].nunique()),
                                  trial_quality=ledger.loc[ledger.split.eq(split), "status"].value_counts().to_dict())
                      for split in COHORT}
            quality = pd.read_csv(OUTPUT / "native_optical_quality.csv")
            native_qc = [{**dict(split=split, records_by_geometry=len(block.pairs_planned.dropna())),
                          **block[["pairs_planned", "pairs_identity_verified", "pairs_flat_complete",
                                   "pairs_available_for_geometry"]].sum().astype(int).to_dict(),
                          "records_with_selected_site_change": int(block.selected_sites_changed_by_offline_flat_qc.eq(True).sum())}
                         for split, block in quality.groupby("split")]
            payload = dict(record, status="completed", seconds=time.monotonic()-started, denominators=counts, budget=budget,
                           geometry=geometry.groupby("side").distance_m.agg(["min", "median", "max"]).to_dict(),
                           source_detector_m=geometry.groupby("side").source_detector_m.agg(["min", "median", "max"]).to_dict(),
                           native_optical_quality=native_qc,
                           chronology={"p95_abs_relative_s": float(meta.relative_residual_s.abs().quantile(.95)),
                                       "constant_offset_known": False},
                           mechanism=m.to_dict(orient="records"), utility=u.to_dict(orient="records"),
                           auxiliary_sensitivity=auxiliary)
            atomic(OUTPUT / "summary.json", payload)
            atomic(status, dict(record, status="completed", seconds=payload["seconds"]))
        except BaseException as error:
            failure = dict(record, status="failed", error=f"{type(error).__name__}: {error}")
            atomic(OUTPUT / f"failure_{time.time_ns()}.json", failure)
            atomic(status, failure)
            raise


def run_pilot(cfg, adapter, config_path=CONFIG):
    rt = supervised_environment(cfg)
    optics_audit = verified_optical_recovery(cfg)
    source_reader = adapter.load_mind_vendor_pilot_record if optics_audit is not None else adapter.load_mind_pilot_record
    with owner_lock(OUTPUT, "analysis_pilot"):
        def load_registered_pilot(root, subject, run, *, split, timing_bound_s):
            if (subject, run, split) != ("sub-01", "run-01", "train"):
                raise ValueError("only the already registered technical pilot is admissible")
            return source_reader(root, timing_bound_s=timing_bound_s)

        t = time.monotonic()
        try:
            planned, values, locations, source = prepare_one(load_registered_pilot, "sub-01", "run-01", "train", cfg)
        except (ValueError, OSError, KeyError) as error:
            atomic(OUTPUT / f"analysis_pilot_failure_{time.time_ns()}.json",
                   dict(status="failed_before_feature_materialization", error=f"{type(error).__name__}: {error}",
                        config_sha256=file_sha256(config_path), optical_audit_sha256=optics_audit))
            raise
        elapsed = time.monotonic() - t
        status = [row["status"] for row in planned]
        if len(values) < 20:
            raise ValueError(f"pilot strict event support needs diagnosis: {pd.Series(status).value_counts().to_dict()}")
        cache = OUTPUT / "analysis_pilot.json"
        aux_status = [row.get("auxiliary_status", "unavailable") for row in planned]
        atomic(cache, dict(status="completed", total=len(planned), supported=len(values), units="relative HbO/HbR indices", locations=locations,
                           optical_quality=source.get("native_optical_quality"),
                           selected_source_detector_m=source.get("selected_source_detector_m"),
                           max_abs_relative_timing_s=max(abs(float(row["relative_residual_s"])) for row in planned if row["status"] == "valid"),
                           auxiliary_reasons=pd.Series(aux_status).value_counts().to_dict(),
                           reasons=pd.Series(status).value_counts().to_dict(), runtime=rt, elapsed_seconds=elapsed,
                           source_manifest_sha256=source.get("source_manifest_sha256"), config_sha256=file_sha256(config_path),
                           optical_audit_sha256=optics_audit))
        print(f"MIND native analysis pilot {len(values)}/{len(planned)} strict usable trials, {elapsed:.2f}s", flush=True)


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "pilot", "run"))
    parser.add_argument("--vendor", action="store_true", help="use the registered original vendor signal amendment")
    parser.add_argument("--fit-workers", type=int, help="override measured CPU concurrency without changing the fit budget")
    args = parser.parse_args()
    config_path = VENDOR_CONFIG if args.vendor else CONFIG
    cfg = read_config(config_path)
    if args.fit_workers is not None:
        if args.stage != "run" or not args.vendor or not 1 <= args.fit_workers <= 24:
            parser.error("fit worker override is limited to actual native vendor fitting with 1–24 CPU workers")
        cfg["runtime"]["fit_workers"] = args.fit_workers
    OUTPUT = ROOT / cfg["output"]
    if args.stage == "check":
        print(f"{cfg['experiment_id']}: 32 planned acquisitions, 13 fit and six held people, dual native clocks")
    else:
        from src.data import mind_mi2d as adapter

        if args.stage == "pilot":
            run_pilot(cfg, adapter, config_path)
        else:
            run_experiment(cfg, adapter, config_path)


if __name__ == "__main__":
    main()
