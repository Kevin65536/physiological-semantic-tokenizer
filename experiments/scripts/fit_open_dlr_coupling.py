"""Fit physically matched early EEG and long/short fNIRS controls on DLR code-2 events."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import GroupKFold
import yaml

from run_dual_component_tokenizer import owner_lock
from src.data.homer2_preprocessing import modified_beer_lambert
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_dlr_coupling_v1.yaml"
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/dlr_coupling"
SUBJECTS = ("01", "03", "04", "05", "06", "08", "11", "14", "16", "17", "18", "19", "20")
MODES = ("history", "history_capacity", "early", "wrong_geometry", "donor")
CONTROLS = (*MODES, "early_donor_test", "early_reverse_test")
TARGETS = ("raw_long", "projected_long", "short", "pre_event")


class UnsupportedRecord(ValueError):
    """A verified recording lacks the sensor coverage required by this study."""


def configuration(path):
    cfg = yaml.safe_load(path.read_text())
    limits = cfg["timing"]
    f = cfg["features"]
    study = cfg["fitting"]
    if (cfg["experiment_id"] != "TK-OPEN-DLR-COUPLING-v1" or ROOT / cfg["output"] != OUT
            or cfg["source"] != dict(DOI="10.17605/OSF.IO/YXRKE", license="CC BY 4.0",
                                    role="public exploratory train only", accepted_pseudonyms=list(SUBJECTS),
                                    recorded_events="same-code EEG S2 and SNIRF 2", published_protocol_commands=104)
            or f["primary_long"] != [[1, 1], [1, 6]] or f["primary_short"] != [1, 8]
            or f["frontal_eeg"] != ["F3", "Fz", "F4"] or f["remote_eeg"] != ["P3", "Pz", "P4"]
            or not 0 < limits["max_clock_mismatch_seconds"] < limits["optical_late_target"][0] - limits["early_eeg"][-1]
            or study["outer_folds"] != 3 or study["inner_folds"] != 2 or not 8 <= study["minimum_people"] <= len(SUBJECTS)
            or study["kernels"][0] != 0 or min(study["alpha"]) <= 0 or study["bootstrap_draws"] < 1000):
        raise ValueError("fixed DLR public pulse-only scientific contract")
    parts = [limits[x] for x in ("eeg_reference", "early_eeg", "optical_history", "optical_late_target",
                                 "optical_pre_control_history", "optical_pre_control_target")]
    if any(sorted(set(v)) != v or v[0] < limits["complete_episode"][0]
           or v[-1] > limits["complete_episode"][1] for v in parts):
        raise ValueError("ordered prospective acquisition windows")
    return cfg


def sample_ranges(time_values, center, edges):
    if not time_values[0] <= center + edges[0] <= center + edges[-1] <= time_values[-1]:
        return None
    ticks = np.searchsorted(time_values, center + np.asarray(edges), side="left")
    return [slice(int(a), int(b)) for a, b in zip(ticks[:-1], ticks[1:], strict=True)]


def eeg_window(values, time_values, anchor, channels, cfg):
    settings = cfg["features"]
    bins = sample_ranges(time_values, anchor, [-2, -1, 0, 1, 2])
    fields = np.zeros((len(channels), 2), dtype=np.float32)
    if bins is None:
        return fields, False
    spectra = []
    for interval in bins:
        part = values[interval][:, channels].astype(np.float64, copy=True)
        if not 498 <= len(part) <= 502 or not np.isfinite(part).all():
            return fields, False
        part -= np.mean(part, axis=0)
        if (np.max(np.abs(part)) > settings["max_eeg_robust_peak_uv"]
                or np.max(np.abs(np.diff(part, axis=0))) > settings["max_eeg_delta_uv"]):
            return fields, False
        tapered = part * np.hanning(len(part))[:, None]
        frequency = np.fft.rfftfreq(len(part), d=1 / 500)
        lower, higher = settings["band_hz"]
        spectral = np.abs(np.fft.rfft(tapered, axis=0)) ** 2 / len(part) ** 2
        energy = spectral[(frequency >= lower) & (frequency < higher)].sum(0)
        spectra.append(10 * np.log10(np.maximum(energy, 1e-12)))
    powers = np.stack(spectra, axis=-1)
    return (powers[:, 2:] - powers[:, :2].mean(-1, keepdims=True)).astype(np.float32), True


def optical_windows(values, time_values, anchor, transforms, cfg):
    settings = cfg["features"]
    edges = [-10, -8, -6, -4, -2, 0, 2.25, 4.25, 6.25, 8.25, 10.25]
    count = values.shape[1]
    windowed = sample_ranges(time_values, anchor, edges)
    out = np.zeros((count, 9, 2), dtype=np.float32)
    if windowed is None or any((sl.stop - sl.start) < 18 for sl in windowed):
        return out, np.zeros(count, bool)
    retained = windowed[:5] + windowed[6:]
    good = np.ones(count, bool)
    series = []
    for segment in retained:
        wave = values[segment]
        usable = np.isfinite(wave) & (wave > 0)
        good &= usable.all((0, 2))
        series.append(np.log(np.where(usable, wave, 1)).mean(0, dtype=np.float64))
    path = np.stack(series, 1)
    density = path[:, :1] - path
    good &= (np.abs(density) <= settings["max_abs_od"]).all((1, 2))
    return (density @ transforms.transpose(0, 2, 1)).astype(np.float32), good


def optical_transform(pairs, wave, cfg):
    transforms = []
    for pair in pairs:
        _, record = modified_beer_lambert(np.zeros((4, 1, 2)), wavelengths_nm=wave,
                                         source_detector_distance_cm=pair["distance_mm"] / 10,
                                         partial_pathlength_factor=cfg["features"]["relative_mbll_assumed_dpf"])
        transforms.append(record["transform"])
    return np.asarray(transforms)


def substitute(meta, support, width):
    """Maximal one-to-one shared support for intact same-block, phase-preserving donors."""
    outputs = np.full(len(meta), -1, int)
    early = meta.groupby(["subject", "block"]).ordinal.transform("max") // 2
    phases = meta.ordinal.gt(early)
    ordered = meta.assign(phase=phases)
    for _, frame in ordered.loc[support].groupby(["subject", "block", "phase"]):
        index = frame.index.to_numpy()
        if len(index) < 2:
            continue
        ev = frame[["eeg_time", "optical_time"]].to_numpy()
        gap = np.abs(ev[:, None] - ev[None, :])
        valid = np.min(gap, -1) >= width
        # Diagonal fallback excludes that target and donor, preserving a permutation
        # on the largest common set of independently valid opportunities.
        w = np.where(valid, gap.mean(-1), 1e9)
        np.fill_diagonal(w, 1e6)
        a, b = linear_sum_assignment(w)
        used = valid[a, b]
        outputs[index[a[used]]] = index[b[used]]
    ok = outputs >= 0
    if not np.array_equal(np.flatnonzero(ok), np.sort(outputs[ok])):
        raise ValueError("donor and recipient ledgers differ")
    return outputs


def validate_optics(pairs, cfg):
    identities = {(int(x["source"]), int(x["detector"])): i for i, x in enumerate(pairs)}
    if len(identities) != len(pairs):
        raise UnsupportedRecord("duplicate native optical pair")
    low, high = cfg["features"]["short_mm"], cfg["features"]["long_mm"]
    short = {x["source"]: i for i, x in enumerate(pairs) if low[0] <= x["distance_mm"] < low[1]}
    long = {i: short.get(x["source"]) for i, x in enumerate(pairs)
            if x["role"] == "long" and high[0] <= x["distance_mm"] <= high[1]}
    if len(short) != 8 or len(long) != 17 or any(j is None for j in long.values()) or len(pairs) != 25:
        raise UnsupportedRecord("record needs same-source eight short and 17 long paths")
    requested = [identities.get(tuple(key)) for key in cfg["features"]["primary_long"]]
    requested_short = identities.get(tuple(cfg["features"]["primary_short"]))
    if requested_short is None or any(long.get(i) != requested_short for i in requested):
        raise UnsupportedRecord("short control is not native same-source for both primary paths")
    return long, requested


def scalar_history(long, short, nuisance, target):
    interval = slice(0, 3) if target == "pre_event" else slice(2, 5)
    raw = np.column_stack((long[:, interval].reshape(len(long), -1), short[:, interval].reshape(len(short), -1),
                           nuisance))
    alternative = np.square(np.column_stack((long[:, interval].reshape(len(long), -1),
                                              short[:, interval].reshape(len(short), -1))))[:, :6]
    return raw, alternative


def current_outcome(long, short, fit, target):
    normal = long[:, 5:]
    if target == "raw_long":
        return normal, dict()
    if target == "short":
        return short[:, 5:], dict()
    if target == "pre_event":
        return long[:, 3:5], dict()
    l = long[fit, :3].reshape(-1, 2).astype(np.float64)
    s = short[fit, :3].reshape(-1, 2).astype(np.float64)
    joint = np.column_stack((np.ones(len(s)), s))
    beta = np.linalg.lstsq(joint, l, rcond=None)[0]
    held = normal - (short[:, 5:] @ beta[1:] + beta[0])
    return held, dict(beta=beta.tolist(), training_short_r_squared=(1 - np.square(l - joint @ beta).sum(0)
                                                                   / np.square(l - l.mean(0)).sum(0)).tolist())


def scale_block(values, fit, held):
    x = values[fit].astype(np.float64, copy=True)
    mean = x.mean(0)
    sd = np.maximum(x.std(0), 1e-9)
    den = sd * np.sqrt(x.shape[1])
    return (x - mean) / den, (values[held] - mean) / den


def solve_pair(history, sources, truth, fit, held, alpha, weight, *, evaluated=None):
    base_fit, base_held = scale_block(history, fit, held)
    if weight > 0:
        if evaluated is None:
            evaluated = sources
        extra_fit, _ = scale_block(sources, fit, held)
        mean = sources[fit].mean(0, dtype=np.float64)
        den = np.maximum(sources[fit].std(0, dtype=np.float64), 1e-9) * np.sqrt(sources.shape[1])
        extra_held = (evaluated[held] - mean) / den
        base_fit = np.column_stack((base_fit, np.sqrt(weight) * extra_fit))
        base_held = np.column_stack((base_held, np.sqrt(weight) * extra_held))
    fit_targets = truth[fit].reshape(len(fit), -1).astype(np.float64)
    center = fit_targets.mean(0)
    denom = fit_targets.std(0)
    if (denom < 1e-12).any():
        raise ValueError("invalid fitted target scale")
    matrix = base_fit.T @ base_fit + alpha * len(fit) * np.eye(base_fit.shape[1])
    coefficients = solve(matrix, base_fit.T @ (fit_targets - center), assume_a="pos")
    return (base_held @ coefficients + center).reshape(len(held), *truth.shape[1:]), denom.reshape(truth.shape[1:])


def partitions(meta, available, count):
    owners = meta.subject.to_numpy()
    for train, held in GroupKFold(count).split(available, groups=owners[available]):
        train, held = available[train], available[held]
        if set(owners[held]) & set(owners[train]):
            raise ValueError("DLR held-participant tuning leak")
        yield train, held


def person_loss(meta, held, y, pred, scale):
    err = (y - pred) / scale
    actual = np.square(y - pred).mean(1)
    norm = np.square(err).mean(1)
    rows = pd.DataFrame(dict(subject=meta.subject.iloc[held].to_numpy(),
                             nmse=norm.mean(1), raw_mse=actual.mean(1), events=1,
                             hbo_nmse=norm[:, 0], hbr_nmse=norm[:, 1],
                             hbo_raw_mse=actual[:, 0], hbr_raw_mse=actual[:, 1]))
    groups = rows.groupby("subject")
    return groups.mean().assign(events=groups.events.sum())


def nested_endpoint(meta, long_values, short_values, source, remote, nuisance, donors, eligible, target, cfg):
    survey = cfg["fitting"]
    history, capacity = scalar_history(long_values, short_values, nuisance, target)
    inputs = dict(history=None, history_capacity=capacity, early=source,
                  wrong_geometry=remote, donor=source[donors.clip(0)])
    swapped = source.reshape(len(source), 3, 2)[..., ::-1].reshape(len(source), -1)
    choices = []
    all_person = []
    arrays = {"events": eligible, "predicted": {}, "measured": None, "scale": None}
    for fold, (fit, held) in enumerate(partitions(meta, eligible, survey["outer_folds"])):
        y, projected = current_outcome(long_values, short_values, fit, target)
        if projected:
            beta = np.asarray(projected["beta"])
            held_l = long_values[held, :3].reshape(-1, 2)
            held_s = short_values[held, :3].reshape(-1, 2)
            fit_mean = long_values[fit, :3].mean((0, 1))
            error = np.square(held_l - (held_s @ beta[1:] + beta[0])).sum(0)
            reference = np.square(held_l - fit_mean).sum(0)
            projected["held_short_pre_event_r_squared"] = (1 - error / reference.clip(1e-14)).tolist()
        at = np.searchsorted(eligible, held)
        if arrays["measured"] is None:
            array_shape = (len(eligible), *y.shape[1:])
            arrays["measured"] = np.empty(array_shape, dtype=np.float64)
            arrays["scale"] = np.empty(array_shape, dtype=np.float64)
            arrays["predicted"] = {m: np.empty(array_shape, dtype=np.float64) for m in CONTROLS}
        arrays["measured"][at] = y[held]
        inner = []
        for training, select in partitions(meta, fit, survey["inner_folds"]):
            truth, _ = current_outcome(long_values, short_values, training, target)
            inner.append((training, select, truth))
        for method, data in inputs.items():
            weights = [0] if method == "history" else survey["kernels"]
            grid = [(alpha, w) for w in weights for alpha in survey["alpha"]]
            pe = []
            for alpha, w in grid:
                errors = []
                for training, select, truth in inner:
                    estimates, den = solve_pair(history, data, truth, training, select, alpha, w)
                    errors.extend(person_loss(meta, select, truth[select], estimates, den).nmse)
                pe.append(float(np.mean(errors)))
            best = int(np.argmin(pe))
            select_alpha, select_weight = grid[best]
            outcome, scale = solve_pair(history, data, y, fit, held, select_alpha, select_weight)
            arrays["scale"][at] = scale
            actual = y[held]
            parts = [(method, outcome)]
            if method == "early":
                for label, input_design in (("early_donor_test", inputs["donor"]), ("early_reverse_test", swapped)):
                    predictions, _ = solve_pair(history, data, y, fit, held, select_alpha, select_weight,
                                                evaluated=input_design)
                    parts.append((label, predictions))
            for label, estimate in parts:
                arrays["predicted"][label][at] = estimate
                all_person.append(person_loss(meta, held, actual, estimate, scale)
                                  .assign(analysis=target, fold=fold, method=label).reset_index())
            choices.append(dict(analysis=target, fold=fold, method=method, alpha=select_alpha,
                                mixing=select_weight, inner_person_nmse=pe,
                                train_people=sorted(meta.subject.iloc[fit].unique().tolist()),
                                held_people=sorted(meta.subject.iloc[held].unique().tolist()), **projected))
    return pd.concat(all_person, ignore_index=True), choices, arrays


def measured_features(record, subject, cfg):
    """Receive one exact released record from the project's DLR input owner."""
    labels = {name.casefold(): i for i, name in enumerate(record.eeg_channels)}
    front = [labels.get(name.casefold()) for name in cfg["features"]["frontal_eeg"]]
    distant = [labels.get(name.casefold()) for name in cfg["features"]["remote_eeg"]]
    if (None in front + distant or len(set(front + distant)) != 6
            or record.eeg_rate_hz != 500 or record.subject != subject):
        raise UnsupportedRecord("fixed native sensor support or EEG rate changed")
    pairs = record.pairs
    long, region = validate_optics(pairs, cfg)
    transforms = optical_transform(pairs, record.wavelengths_nm, cfg)
    optical_time = record.optical_time_s
    eeg_time = np.arange(len(record.eeg_values_uv)) / record.eeg_rate_hz
    events = record.events
    bounds = {r["block"]: r for r in record.blocks}
    e, h, shared, optical_good, rows = [], [], [], [], []
    interval = cfg["timing"]["complete_episode"]
    for event in events:
        eeg_at, optical_at = event["eeg_onset_s"], event["optical_onset_s"]
        local_coverage = (eeg_time[0] <= eeg_at + interval[0] < eeg_at + interval[1] <= eeg_time[-1]
                          and optical_time[0] <= optical_at + interval[0]
                          < optical_at + interval[1] <= optical_time[-1])
        ee, valid_eeg = eeg_window(record.eeg_values_uv, eeg_time, eeg_at, front + distant, cfg)
        hb, valid_hb = optical_windows(record.optical_intensity, optical_time, optical_at, transforms, cfg)
        block = bounds[event["block"]]
        within = (block["optical_start_s"] <= optical_at + interval[0]
                  and optical_at + interval[1] <= block["optical_end_s"]
                  and block["eeg_start_s"] <= eeg_at + interval[0]
                  and eeg_at + interval[1] <= block["eeg_end_s"])
        e.append(ee)
        h.append(hb)
        joint_valid = local_coverage and within and valid_eeg
        shared.append(joint_valid)
        optical_good.append(valid_hb)
        rows.append(dict(subject=subject, block=int(event["block"]), ordinal=int(event["event"]),
                         eeg_time=float(eeg_at), optical_time=float(optical_at), eeg_valid=bool(valid_eeg),
                         optical_record_available=bool(local_coverage), full_support_within_block=bool(within),
                         valid_optical_paths=int(np.sum(valid_hb)),
                         complete_primary_support=bool(joint_valid and valid_hb[[*region, long[region[0]]]].all())))
    book = [(int(p["source"]), int(p["detector"])) for p in pairs]
    return rows, np.stack(e), np.stack(h), np.asarray(shared), np.stack(optical_good), book, long, region


def prepare_from_records(cfg, manifest):
    from src.data import load_dlr_record

    receipts = manifest["records"]
    data = []
    exclusions = {}
    for subject in SUBJECTS:
        row = receipts.get(subject)
        if row is None or row.get("status") != "completed":
            if subject not in manifest["exclusions"]:
                raise ValueError("a planned DLR participant lacks terminal acquisition accounting")
            exclusions[subject] = manifest["exclusions"][subject]["reason"]
            continue
        clock = row["qualification"]["alignment"]
        if max(clock[k] for k in ("fit_max_abs_residual_s", "held_s8_max_abs_residual_s",
                                  "block_start_max_abs_residual_s")) > cfg["timing"]["max_clock_mismatch_seconds"]:
            exclusions[subject] = "cross_clock_bound"
            continue
        restored = load_dlr_record(ROOT, subject, split="train")
        try:
            data.append(measured_features(restored, subject, cfg))
        except UnsupportedRecord as err:
            exclusions[subject] = str(err)
            print(f"excluded public code {subject}: {err}", flush=True)
            continue
        print(f"prepared waveform bounds and relative optical descriptors for public code {subject}", flush=True)
    if not data:
        raise ValueError("no independently validated DLR cohort records")
    names = data[0][5:8]
    if any(x[5:8] != names for x in data[1:]):
        raise ValueError("qualified DLR long/short template ordering differs")
    headers = pd.DataFrame(row for record in data for row in record[0])
    eeg, optical, common, valid = (np.concatenate(arrays) for arrays in list(zip(*data, strict=True))[1:5])
    return headers, eeg, optical, common, valid, *names, exclusions


def make_trial(meta, common, valid, path_group, min_support, episode_width, min_people):
    planned = common & valid[:, path_group].all(1)
    donor = substitute(meta, planned, episode_width)
    counts = meta.loc[donor >= 0].groupby("subject").size()
    keep = counts[counts >= min_support].index
    eligible = np.flatnonzero((donor >= 0) & meta.subject.isin(keep).to_numpy())
    if len(keep) < min_people:
        return donor, eligible, planned, False
    return donor, eligible, planned, True


def experiment(meta, eeg, hb, common, valid, names, mapping, region, cfg):
    t = cfg["timing"]
    s = cfg["fitting"]
    width = t["complete_episode"][1] - t["complete_episode"][0]
    front = eeg[:, :3].reshape(len(eeg), -1)
    remote = eeg[:, 3:].reshape(len(eeg), -1)
    block_width = meta.groupby(["subject", "block"]).ordinal.transform("max").clip(lower=1)
    nuisance = np.column_stack((meta.block, meta.ordinal / block_width))
    pairs = {}
    ledger, metrics, choices, cases = [], [], [], {}
    primary = tuple(region)
    targets = {("primary", j): TARGETS for j in primary} | {("all_long", j): ("raw_long",) for j in mapping}
    for (scope, long), arms in targets.items():
        sensors = [*primary, mapping[primary[0]]] if scope == "primary" else [long, mapping[long]]
        donor, at, supported, okay = make_trial(meta, common, valid, sensors, s["minimum_event_pairs_per_person"],
                                                width, s["minimum_people"])
        path_name = f"S{names[long][0]}-D{names[long][1]}"
        pairs[scope, path_name] = dict(waveform_valid=int(supported.sum()), matched=int((donor >= 0).sum()),
                                     scored=len(at), people=int(meta.subject.iloc[at].nunique()), eligible=okay)
        if scope == "primary" and not okay:
            raise ValueError("primary DLR matched-valid cohort is below declared data/independent-person requirement")
        full = meta[["subject", "block", "ordinal", "eeg_time", "optical_time"]]
        ledger.append(full.assign(scope=scope, channel=path_name, raw_valid=supported, donor_index=donor,
                                  scored=np.isin(np.arange(len(meta)), at)))
        if not okay:
            continue
        for arm in arms:
            data, selection, wave = nested_endpoint(meta, hb[:, long], hb[:, mapping[long]], front, remote,
                                                    nuisance, donor, at, arm, cfg)
            metrics.append(data.assign(scope=scope, channel=path_name))
            choices.extend(dict(scope=scope, channel=path_name, **row) for row in selection)
            if scope == "primary":
                cases[path_name, arm] = wave
        print(f"{scope} {path_name}: {len(at)} matched events in {meta.subject.iloc[at].nunique()} people", flush=True)
    return pd.concat(metrics, ignore_index=True), choices, pd.concat(ledger, ignore_index=True), cases, pairs


def inference(people, settings):
    result = []
    rng = np.random.default_rng(settings["bootstrap_seed"])
    for (scope, analysis), data in people.groupby(["scope", "analysis"]):
        for selector, rows in [("pooled", data), *data.groupby("channel")]:
            participant = rows.groupby(["subject", "method"])[["nmse", "raw_mse"]].mean().unstack(level=1)
            for arm in [x for x in CONTROLS if x != "early"]:
                contrast = participant["nmse"][arm] - participant["nmse"]["early"]
                unscaled = participant["raw_mse"][arm] - participant["raw_mse"]["early"]
                pairs = contrast.to_numpy()
                lo, high = np.quantile(pairs[rng.integers(len(pairs), size=(settings["bootstrap_draws"], len(pairs)))]
                                      .mean(1), [.025, .975])
                result.append(dict(scope=scope, analysis=analysis, selection=selector, method="early", reference=arm,
                                   people=len(pairs), mean_nmse_reduction=float(pairs.mean()), low=float(lo),
                                   high=float(high), unscaled_mean_mse_reduction=float(unscaled.mean()),
                                   n_positive=int((pairs > 0).sum()), passes=bool(
                                       np.mean(pairs) >= settings["minimum_nmse_gain"]
                                       and (pairs > 0).mean() >= settings["positive_participant_fraction"])))
    return pd.DataFrame(result)


def plotting(cases, meta, scores, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = OUT / "figures"
    out.mkdir(exist_ok=True)
    p = scores.loc[scores.scope.eq("primary") & scores.selection.eq("pooled")]
    focus = p[p.reference.isin(("history", "history_capacity", "donor", "wrong_geometry"))]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True, layout="constrained")
    for ax, (name, table) in zip(axes.ravel(), focus.groupby("analysis"), strict=True):
        ax.errorbar(table.mean_nmse_reduction, np.arange(len(table)),
                    xerr=np.maximum(0, np.stack((table.mean_nmse_reduction - table.low,
                                                  table.high - table.mean_nmse_reduction))), fmt="o")
        ax.axvline(0, color=".4", lw=1)
        ax.axvline(cfg["fitting"]["minimum_nmse_gain"], color=".6", lw=1, linestyle=":")
        ax.set(title=name.replace("_", " "), yticks=np.arange(len(table)), yticklabels=table.reference,
               xlabel="Paired reduction in participant NMSE")
    fig.savefig(out / "paired_endpoints.png", dpi=230)
    plt.close(fig)

    payload, registry = {}, []
    for (channel, target), wave in cases.items():
        if target != "raw_long":
            continue
        key = channel.replace("-", "_")
        active = wave["events"]
        for name, value in wave["predicted"].items():
            payload[f"{key}__{name}"] = value
        payload[f"{key}__measured"] = wave["measured"]
        payload[f"{key}__scale"] = wave["scale"]
        payload[f"{key}__events"] = active
        score = np.square((wave["measured"] - wave["predicted"]["early"]) / wave["scale"]).mean((1, 2))
        rng = np.random.default_rng(27314)
        picked = [0, int(rng.integers(len(active))), int(score.argmax())]
        edges = cfg["timing"]["optical_late_target"]
        x = (np.asarray(edges[1:]) + edges[:-1]) / 2
        fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharex=True, layout="constrained")
        fig.suptitle(f"{channel} measured long path · vertical scales vary by case and color")
        for j, (rule, selected) in enumerate(zip(("first", "seeded", "largest early-model NMSE"), picked, strict=True)):
            row = meta.iloc[active[selected]]
            registry.append(dict(channel=channel, subject=row.subject, block=int(row.block), ordinal=int(row.ordinal),
                                 choice=rule, event=int(active[selected])))
            for color, label in enumerate(("HbO", "HbR")):
                ax = axes[color, j]
                ax.plot(x, wave["measured"][selected, :, color], lw=1.5, marker="o", color=".25", label="measured")
                for arm in ("history", "early", "donor"):
                    ax.plot(x, wave["predicted"][arm][selected, :, color], lw=1.25, marker=".", label=arm)
                if color == 0:
                    ax.set_title(f"{rule}\n{row.subject} | block {row.block} | event {row.ordinal}")
                if j == 0:
                    ax.set_ylabel(f"{label}, relative units")
                if color == 1:
                    ax.set_xlabel("Seconds after recorded code 2")
        axes[0, 0].legend(fontsize=8)
        fig.savefig(out / f"{key}_fixed_random_hard.png", dpi=230)
        plt.close(fig)
    pd.DataFrame(registry).to_csv(out / "cases.csv", index=False)
    save_npz_atomic(OUT / "primary_waveform_predictions.npz", **payload)


def prepare(cfg, manifest, identity):
    output = OUT / "features.npz"
    support = OUT / "source_and_waveform_census.json"
    ledger = OUT / "shared_event_window_support.csv"
    if output.is_file() and support.is_file() and ledger.is_file():
        record = json.loads(support.read_text())
        if (record["identity"] != identity or file_sha256(output) != record["features_sha256"]
                or file_sha256(ledger) != record["ledger_sha256"]):
            raise ValueError("DLR feature lineage changed")
        with np.load(output, allow_pickle=False) as features:
            arrays = [features[k] for k in ("eeg", "optical", "common", "valid")]
        return (pd.read_csv(ledger, dtype={"subject": str}), *arrays, record["pairs"],
                {int(k): v for k, v in record["local_short"].items()}, record["region"], record)
    features = prepare_from_records(cfg, manifest)
    meta, eeg, optical, common, valid, pairs, mapping, region, exclusions = features
    meta.to_csv(ledger, index=False)
    save_npz_atomic(output, eeg=eeg, optical=optical, common=common, valid=valid)
    checked = sorted(meta.subject.unique().tolist())
    diagnostics = {}
    for subject in checked:
        native = manifest["records"][subject]["qualification"]
        diagnostics[subject] = dict(clocks={k: native["alignment"][k] for k in (
            "fit_eeg_count", "fit_optical_count", "fit_max_abs_residual_s", "held_s8_max_abs_residual_s",
            "block_start_max_abs_residual_s", "held_s8_count", "unmatched_optical_count", "unmatched_eeg_count",
            "unmatched_within_block")}, optics=native["pairs"])
    record = dict(identity=identity, eligible_pseudonyms=checked,
                  exclusion_reasons=exclusions, upstream_excluded={key: value["reason"]
                                                                   for key, value in manifest["exclusions"].items()},
                  features_sha256=file_sha256(output), ledger_sha256=file_sha256(ledger),
                  source_candidate_people=list(SUBJECTS), recorded_events=len(meta),
                  primary_window_support=int(meta.complete_primary_support.sum()), pairs=pairs,
                  local_short=mapping, region=region, source_and_geometry=diagnostics)
    write_json(support, record)
    return (*features[:-1], record)


def run(path):
    start = time.monotonic()
    cfg = configuration(path)
    source = OUT / "input/source_manifest.json"
    with owner_lock(OUT, "fitting"):
        manifest = json.loads(source.read_text())
        if (manifest["status"] != "completed" or manifest["split"] != "train"
                or set(manifest["candidate_people"]) != set(SUBJECTS)
                or set(manifest["records"]) - set(SUBJECTS)):
            raise ValueError("whole qualified cohort source receipt must precede wave access or fitted work")
        identity = dict(source_manifest=file_sha256(source), contract=file_sha256(path), implementation=file_sha256(__file__))
        output = OUT / "summary.json"
        if output.is_file():
            previous = json.loads(output.read_text())
            if previous["identity"] != identity:
                raise ValueError("the completed DLR study retains a fixed source and model identity")
            return previous
        write_json(OUT / "progress.json", dict(status="running", stage="native_signal_window_checks"))
        meta, eeg, optical, common, valid, pairs, mapping, region, census = prepare(cfg, manifest, identity)
        f, t = cfg["fitting"], cfg["timing"]
        width = t["complete_episode"][1] - t["complete_episode"][0]
        _, primary_index, primary_support, okay = make_trial(meta, common, valid, [*region, mapping[region[0]]],
                                                            f["minimum_event_pairs_per_person"], width, f["minimum_people"])
        summary = dict(status="completed", experiment_id=cfg["experiment_id"], identity=identity,
                       source=cfg["source"], qualified_recorded_events=len(meta),
                       qualified_people=int(meta.subject.nunique()), common_primary_waveforms=int(primary_support.sum()),
                       primary_matched_scored_events=len(primary_index),
                       primary_scored_people=int(meta.subject.iloc[primary_index].nunique()),
                       waveform_exclusions=census["exclusion_reasons"],
                       published_104_is_protocol_design=True, retained_event_semantics="native shared code 2",
                       model_params="Closed-form two-block kernel ridge with inner person selection",
                       optical_scale="relative Hb using repo approximate extinction, native geometry and common DPF 6",
                       max_observed_cross_clock_mismatch_seconds=max(
                           value["clocks"][key] for value in census["source_and_geometry"].values() for key
                           in ("fit_max_abs_residual_s", "held_s8_max_abs_residual_s", "block_start_max_abs_residual_s")),
                       primary_span_after_recorded_code_s=[t["optical_late_target"][0], t["optical_late_target"][-1]],
                       late_phase_rule="Same-source long/short complete matched native task block, early/late ordinal halves")
        if okay:
            write_json(OUT / "progress.json", dict(status="running", stage="grouped_people_fits"))
            scores, choices, trial_ledger, cases, counts = experiment(meta, eeg, optical, common, valid,
                                                                      pairs, mapping, region, cfg)
            effects = inference(scores, f)
            scores.to_csv(OUT / "people.csv", index=False)
            effects.to_csv(OUT / "paired_contrasts.csv", index=False)
            trial_ledger.to_csv(OUT / "common_donor_support.csv", index=False)
            write_json(OUT / "training_selection.json", choices)
            primary = effects.loc[effects.scope.eq("primary") & effects.selection.eq("pooled")
                                  & effects.analysis.eq("raw_long")]
            direct = primary.set_index("reference")["passes"]
            summary.update(primary_evaluated=True,
                           primary_support_nonzero_specificity=bool(direct[["history", "history_capacity", "donor"]].all()),
                           primary_effects=primary.to_dict("records"),
                           diagnostic_pooled_effects=effects.loc[effects.scope.eq("primary") &
                                                                effects.selection.eq("pooled") &
                                                                effects.analysis.ne("raw_long")].to_dict("records"),
                           geometry_support={k: v for k, v in census.items() if k in ("pairs", "region", "local_short")},
                           secondary_long_paths={j: counts[("all_long", j)] for k, j in counts if k == "all_long"})
            plotting(cases, meta, effects, cfg)
        else:
            summary.update(primary_evaluated=False, reason="insufficient matched-valid independent participants")
        summary["seconds"] = time.monotonic() - start
        write_json(output, summary)
        write_json(OUT / "progress.json", dict(status="completed", stage="scientific_endpoint" if okay else "measured_qc"))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    opts = parser.parse_args()
    outcome = run(opts.config)
    print(json.dumps(dict(status=outcome["status"], primary_evaluated=outcome["primary_evaluated"],
                          seconds=outcome["seconds"])))
