"""Matched native motor-imagery blocks with signed EEG/Hb and ocular controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.signal import detrend
from threadpoolctl import threadpool_limits
import yaml

import train_fixed_span_reader as fixed
import train_open_hb_shape as shape
from run_dual_component_tokenizer import owner_lock
from src.analysis.four_stream_bridge import grouped_folds
from src.data.downstream_input_cache import DownstreamInputDataset
from src.data.event_alignment import window_within_alignment_support
from src.data.physiology_measurement_adapter import measurement_unit_conversion
from src.data.unified_physiology import load_cached_fnirs_record, load_native_eeg_record
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = fixed.ROOT
CONFIG = fixed.CONFIG.with_name("open_mi_lateralization_v1.yaml")
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v4/mi_lateralization"
SOURCE = fixed.expanded.PARENTS[0]
DATASET, TASK = "eeg_fnirs_single_trial", "motor_imagery"
SPLITS = ("train", "validation")
RECORDS = ("session_00", "session_02", "session_04")
LABELS = ("LMI", "RMI")
TIMES = {"baseline_s": [-5, -2], "cue_s": [-2, 0], "early_eeg_s": [2, 6],
         "late_hb_s": [6, 12], "prior_hb_s": [-2, 2]}
SITES = {"eeg_motor": ["FCC3h", "FCC4h"], "eeg_frontal": ["F3", "F4"], "eeg_posterior": ["P3", "P4"],
         "hb_motor": ["FC3C3", "FC4C4"], "hb_frontal": ["AF3Fp1", "AF4Fp2"], "auxiliary": ["HEOG", "VEOG"]}
EEG_SITES = sum((SITES[key] for key in ("eeg_motor", "eeg_frontal", "eeg_posterior")), [])
HB_SITES = SITES["hb_motor"] + SITES["hb_frontal"]
PHENOTYPES = ("EEG_mu", "HbO", "HbR", "EEG_cue", "EEG_frontal", "EEG_posterior", "HbO_frontal", "HbR_frontal")
MODELS = ("nuisance", "motor", "frontal", "posterior", "contra", "ipsi", "donor", "motor_donor_input",
          "donor_true_input", "concurrent_optical", "concurrent_optical_motor")


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-MI-LATERALIZATION-v1"
            or cfg["research_version"] != "TK-OPEN-RESEARCH-v4" or ROOT / cfg["output"] != OUT
            or cfg["scope"] != dict(dataset=DATASET, task=TASK, splits=list(SPLITS), test="forbidden", protected="forbidden")
            or cfg["sites"] != SITES or any(cfg["timing"][name] != value for name, value in TIMES.items())
            or tuple(cfg["timing"]["sessions"]) != RECORDS or cfg["timing"]["donor_separation_s"] != 30
            or cfg["evaluation"]["primary_hb_color"] != "HbO"):
        raise ValueError("MI lateralization scope or physical definitions changed")
    return cfg


def original_blocks(rows):
    keys = ["subject", "record"]
    if rows.id.duplicated().any() or rows.groupby("subject").split.nunique().max() != 1:
        raise ValueError("duplicate of one MI event or incompatible public partitions")
    audit = []
    for _, group in rows.groupby(keys, sort=False):
        group = group.sort_values("event")
        if not np.array_equal(group.event, np.arange(20)):
            raise ValueError("missing planned original MI ordinal; pair before QC")
        for block, pair in group.groupby(group.event // 2, sort=False):
            expected = set(pair.condition) == set(LABELS)
            for r in pair.itertuples():
                audit.append(dict(id=r.id, block=int(block), order=r.event % 2, valid_original_block=expected,
                                  pair_id=f"{r.subject}|{r.record}|{block:02d}"))
    return rows.merge(pd.DataFrame(audit), on="id", validate="one_to_one", sort=False)


def relative_segment(signal, rate, onset, interval):
    start, stop = np.ceil((onset + np.asarray(interval)) * rate - 1e-7).astype(int)
    if start < 0 or stop > len(signal) or stop <= start:
        raise ValueError("outside_native_clock")
    segment = signal[start:stop]
    if not np.isfinite(segment).all():
        raise ValueError("nonfinite_native_support")
    return segment


def power_db(window, rate=200):
    z = window - window.mean(0)
    taper = np.hanning(len(z))
    tf = abs(np.fft.rfft(taper[:, None] * z, axis=0)) ** 2
    hz = np.fft.rfftfreq(len(z), 1 / rate)
    amplitude = tf[(hz >= 8) & (hz < 13)].sum(0) / (rate * np.square(taper).sum()) * (rate / len(z)) * 2
    return 10 * np.log10(np.maximum(amplitude, 1e-12))


def signed_lateralization(eeg, hb, label):
    ipsi = LABELS.index(label)
    contra = 1 - ipsi
    # Locations use [left,right]. Inhibition means a larger fall in contra power.
    alpha = eeg[ipsi] - eeg[contra]
    optical = (hb[contra] - hb[ipsi]) * np.array([1., -1.])
    return alpha, optical


@lru_cache(maxsize=None)
def source_hash(path):
    return file_sha256(path)


def extract_record(job):
    key, rows, record, device, samples = job
    start = time.monotonic()
    subject, record_id = key
    expected_folder = subject.replace("_", " ")
    path = ROOT / "data/EEG+NIRS Single-Trial/EEG_01-29" / expected_folder / "with occular artifact/cnt.mat"
    measurements = record.manifest["measurement"]
    state = measurements["eeg_preprocessing_state"]
    paths = {Path(item["path"]): item["sha256"] for item in record.manifest["source_files"]}
    if (path.resolve() != path or path not in paths or paths[path] != source_hash(path)
            or Path(state["source_path"]) != path or state["native_sample_rate_hz"] != 200
            or state["auxiliary_channel_names"] != ["VEOG", "HEOG"]):
        raise ValueError(f"wrong registered raw EEG or auxiliary identity in {key}")
    raw = load_native_eeg_record(ROOT, record)
    h = load_cached_fnirs_record(ROOT, record)
    unit = measurement_unit_conversion(raw.native_unit, quantity="electric_potential", evidence=raw.unit_evidence,
                                       group=raw.native_unit)
    if (raw.source_path != path or raw.sample_rate_hz != 200 or set(raw.auxiliary_channel_names) != set(SITES["auxiliary"])
            or unit["unit_status"] != "verified" or unit["output_unit"] != "uV"
            or h["provenance"]["output_unit"] != "relative_Hb_repo_approximation" or h["sample_rate_hz"] != 10):
        raise ValueError("native source units, EEG or EOG channels changed")
    eeg = raw.values[:, [raw.channel_names.index(n) for n in EEG_SITES]] * unit["factor"]
    eog = raw.auxiliary_values[:, [raw.auxiliary_channel_names.index(n) for n in SITES["auxiliary"]]] * unit["factor"]
    indices = [h["channel_names"].index(f"{site}_HbO") // 2 for site in HB_SITES]
    hb = h["values"][:, indices]
    traces = []
    for row in rows.itertuples():
        sample = samples[row.id]
        event = sample["event"]
        native = event["metadata"]
        e_onset, h_onset = event["eeg_time_ms"] / 1000, event["fnirs_time_ms"] / 1000
        if (sample["subject"] != subject or sample["record"] != record_id or sample["event_index"] != row.event
                or sample["condition"] != row.condition or sample["split"] != row.split
                or event["alignment_role"] != "paired_eeg_fnirs_marker"
                or (native["eeg_source_index"], native["fnirs_source_index"]) != (row.event, row.event)
                or (native["eeg_label"], native["fnirs_label"]) != (row.condition, row.condition)
                or not np.allclose([e_onset - 5, h_onset - 5], [row.eeg_start, row.hb_start], atol=1e-6, rtol=0)
                or not window_within_alignment_support(event, -5, 30)):
            raise ValueError(f"unverified native MI event identity or device clock in {row.id}")
        try:
            ref = power_db(relative_segment(eeg, 200, e_onset, TIMES["baseline_s"]))
            early = power_db(relative_segment(eeg, 200, e_onset, TIMES["early_eeg_s"])) - ref
            cue = power_db(relative_segment(eeg, 200, e_onset, TIMES["cue_s"])) - ref
            eog_ref = relative_segment(eog, 200, e_onset, TIMES["baseline_s"])
            ocular = np.concatenate([
                np.concatenate((wave.mean(0) - eog_ref.mean(0), np.sqrt(np.square(detrend(wave, axis=0)).mean(0)),
                                np.abs(detrend(wave, axis=0)).max(0)))
                for wave in [eog_ref, *(relative_segment(eog, 200, e_onset, TIMES[name]) for name in ("cue_s", "early_eeg_s"))]
            ])
            before = relative_segment(hb, 10, h_onset, TIMES["baseline_s"]).mean(0)
            prior = relative_segment(hb, 10, h_onset, TIMES["prior_hb_s"]).mean(0) - before
            late = relative_segment(hb, 10, h_onset, TIMES["late_hb_s"]).mean(0) - before
            actual = relative_segment(hb, 10, h_onset, [-5, 25])
        except ValueError as error:
            traces.append(dict(id=row.id, measurement_status=str(error)))
            continue
        alpha, optical = signed_lateralization(early[:2], late[:2], row.condition)
        frontal, optical_wrong = signed_lateralization(early[2:4], late[2:], row.condition)
        post, _ = signed_lateralization(early[4:], late[:2], row.condition)
        cue_alpha, _ = signed_lateralization(cue[:2], late[:2], row.condition)
        side = LABELS.index(row.condition)
        traces.append(dict(id=row.id, measurement_status="scored_raw", EEG_mu=alpha, HbO=optical[0], HbR=optical[1],
                           EEG_cue=cue_alpha, EEG_frontal=frontal, EEG_posterior=post, HbO_frontal=optical_wrong[0],
                           HbR_frontal=optical_wrong[1], contra=-early[1 - side], ipsi=-early[side], ocular=ocular,
                           prior=np.concatenate((before.mean(0), prior[:2].mean(0), prior[2:].mean(0))),
                           late_optical=late[2:].mean(0), hb_actual=actual.astype(np.float32)))
    lineage = dict(subject=subject, record=record_id, EEG_source=str(path.relative_to(ROOT)), eeg_sha256=paths[path],
                   EEG_auxiliary=list(SITES["auxiliary"]), EEG_rate=200, Hb_rate=10, geometry=device,
                   cached_hb=h["provenance"], elapsed_s=time.monotonic() - start)
    return traces, lineage


def read_split(split, workers):
    if split not in SPLITS:
        raise ValueError("closed MI split")
    if (fixed.base.read(SOURCE / "verification.json")["status"] != "passed"
            or fixed.base.read(fixed.native.CACHE / "verification.json")["status"] != "passed"):
        raise ValueError("MI source input measurements or registered legacy event identities are unverified")
    plan = pd.read_csv(SOURCE / "support.csv")
    scoped = plan.loc[plan.task.eq(TASK) & plan.split.eq(split)].reset_index(drop=True)
    if set(scoped.dataset) != {DATASET} or set(scoped.record) != set(RECORDS):
        raise ValueError("unexpected MI dataset/record cohort")
    view = DownstreamInputDataset(fixed.native.CACHE, split=split, task=TASK)
    rows = original_blocks(scoped)
    lookup = {item["id"]: item for item in view.samples}
    enrolled = set(view.plan["subject_partitions"][DATASET][split])
    if set(rows.subject) - enrolled:
        raise ValueError("MI roster includes a subject outside its allowed split")
    eligible = rows.status.eq("complete") & rows.valid_original_block
    jobs = []
    for key, group in rows.loc[eligible].groupby(["subject", "record"], sort=False):
        subject, record_id = key
        join = "|".join((DATASET, subject, record_id))
        record = view.records[join]
        expected_cache = fixed.native.CACHE / "records" / DATASET / subject / record_id
        if (Path(record.npz_path).resolve() != expected_cache or set(group.id) - lookup.keys()
                or any(lookup[r]["join_key"] != join for r in group.id)):
            raise ValueError("MI measurement records or split drifted")
        g = view.geometry.for_channels(record=record, modality="fnirs", channel_names=[s + "_HbO" for s in HB_SITES])
        e = view.geometry.for_channels(record=record, modality="eeg", channel_names=EEG_SITES)
        direction = np.tile([-1, 1], len(HB_SITES) // 2)
        if (not np.array_equal(np.sign([p["x"] for p in g]), direction)
                or not np.array_equal(np.sign([p["x"] for p in e]), np.tile([-1, 1], len(EEG_SITES) // 2))
                or any(len(set(p[field] for p in g)) != len(HB_SITES) for field in ("source_index", "detector_index"))):
            raise ValueError("mirrored sensor or hardware-disjoint control identity changed")
        device = dict(hb=[(s, p["x"], p["source_index"], p["detector_index"]) for s, p in zip(HB_SITES, g)],
                      eeg=[(s, p["x"]) for s, p in zip(EEG_SITES, e)])
        jobs.append((key, group, record, device, lookup))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yields = list(pool.map(extract_record, jobs))
    measured, provenance = zip(*yields)
    values = pd.DataFrame([row for part in measured for row in part])
    rows = rows.merge(values, on="id", how="left", validate="one_to_one")
    rows["measurement_status"] = rows.measurement_status.fillna(rows.status)
    rows.loc[~rows.valid_original_block, "measurement_status"] = "invalid_original_LR_block"
    ok = rows.measurement_status.eq("scored_raw")
    rows["complete_pair"] = ok & rows.assign(valid=ok).groupby("pair_id").valid.transform("sum").eq(2)
    return rows, list(provenance)


def bootstrap(values, cfg):
    if not len(values):
        return dict(mean=None, low=None, high=None, positive=0, people=0)
    q = np.asarray(values, dtype=float)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    samples = q[rng.integers(len(q), size=(cfg["bootstrap_draws"], len(q)))].mean(1)
    low, high = np.quantile(samples, (0.025, 0.975))
    return dict(mean=float(q.mean()), low=float(low), high=float(high), positive=int((q > 0).sum()), people=len(q))


def repeat_stats(rows, cfg):
    admissible = rows.loc[rows.complete_pair].copy()
    reference = rows.loc[rows.measurement_status.eq("scored_raw") & rows.split.eq("train")]
    threshold = float(np.median(np.stack(reference.ocular)[:, -4:].max(1))) if len(reference) else np.nan
    quantities = [*PHENOTYPES, "EEG_specificity", "HbO_specificity", "HbR_specificity"]
    admissible["EEG_specificity"] = admissible.EEG_mu - admissible.EEG_frontal
    for c in shape.COLORS:
        admissible[c + "_specificity"] = admissible[c] - admissible[c + "_frontal"]
    admissible["quiet"] = np.stack(admissible.ocular)[:, -4:].max(1) <= threshold if len(admissible) else False
    subjects, results = [], {}
    for view in ("all", "quiet_pairs"):
        panel = admissible
        if view == "quiet_pairs":
            panel = panel.loc[panel.groupby("pair_id").quiet.transform("all")]
        by_pair = panel.groupby(["subject", "record", "pair_id"], as_index=False)[quantities].mean()
        by_record = by_pair.groupby(["subject", "record"], as_index=False).agg(total=("pair_id", "size"),
                                                                               **{x: (x, "mean") for x in quantities})
        accepted = by_record.loc[by_record.total.ge(cfg["repeat_min_pairs_per_session"])]
        one = accepted.loc[accepted.record.eq(RECORDS[0])].set_index("subject")
        repeat = accepted.loc[accepted.record.isin(RECORDS[1:])].groupby("subject")[quantities].mean()
        matched = one.index.intersection(repeat.index)
        results[view] = {}
        for name in quantities:
            a, b = one.loc[matched, name], repeat.loc[matched, name]
            subjects.extend(dict(subject=person, view=view, metric=name, first=x, repeat=y)
                            for person, x, y in zip(matched, a, b, strict=True))
            results[view][name] = dict(first=bootstrap(a, cfg), repeat=bootstrap(b, cfg),
                                       positive_both=int(((a > 0) & (b > 0)).sum()), people=len(a))
    results["train_EOG_quiet_threshold_uV"] = threshold if np.isfinite(threshold) else None
    flags = {}
    for name in ("EEG_mu", "HbO", "HbR"):
        record = results["all"][name]
        flags[name] = bool(record["people"] >= cfg["repeat_min_people"]
                           and record["positive_both"] / record["people"] >= cfg["repeat_positive_fraction"]
                           and record["first"]["mean"] > 0 and record["repeat"]["mean"] > 0)
    results["repeat_gate"] = flags
    return pd.DataFrame(subjects, columns=["subject", "view", "metric", "first", "repeat"]), results


def pair_matrix(rows):
    pairs = rows.loc[rows.complete_pair].reset_index(drop=True)
    donors = fixed.expanded.pair_donors(pairs)
    have = pd.Series(donors >= 0, index=pairs.index)
    paired = pairs.loc[have.groupby(pairs.pair_id).transform("all")]
    ix = np.stack([p.sort_values("condition").index.to_numpy() for _, p in paired.groupby("pair_id", sort=False)])
    meta = pairs.iloc[ix[:, 0]][["subject", "record", "pair_id", "block", "split"]].reset_index(drop=True)
    meta["left_first"] = pairs.order.to_numpy()[ix[:, 0]] == 0
    meta["event_lmi"] = pairs.id.to_numpy()[ix[:, 0]]
    meta["event_rmi"] = pairs.id.to_numpy()[ix[:, 1]]
    meta["donor_lmi"] = pairs.id.to_numpy()[donors[ix[:, 0]]]
    meta["donor_rmi"] = pairs.id.to_numpy()[donors[ix[:, 1]]]
    planned = rows.sort_values(["subject", "record", "event"]).set_index("id")
    previous = pairs.id.map(planned.groupby(["subject", "record"]).condition.shift())
    record_columns = meta.record.to_numpy()[:, None] == np.asarray(RECORDS)
    schedule = np.column_stack((meta.left_first, meta.block, record_columns,
                                previous.eq("LMI").to_numpy()[ix]))

    def combine(values):
        pair = values[ix]
        return np.column_stack((pair.mean(1), pair[:, 0] - pair[:, 1]))

    eye = np.stack(pairs.ocular)
    prior = np.stack(pairs.prior)
    nuisance = np.column_stack((schedule, combine(eye), combine(prior), combine(pairs.EEG_cue.to_numpy())))
    concurrent = np.column_stack((nuisance, combine(np.stack(pairs.late_optical))))
    motor = pairs.EEG_mu.to_numpy()
    design = {name: source[ix].mean(1)[:, None] for name, source in
              (("motor", motor), ("frontal", pairs.EEG_frontal.to_numpy()), ("posterior", pairs.EEG_posterior.to_numpy()),
               ("contra", pairs.contra.to_numpy()), ("ipsi", pairs.ipsi.to_numpy()), ("donor", motor[donors.clip(0)]))}
    y = pairs[["HbO", "HbR"]].to_numpy()[ix].mean(1)
    x = {name: np.column_stack((nuisance, block)) for name, block in design.items()}
    x.update(nuisance=nuisance, concurrent_optical=concurrent,
             concurrent_optical_motor=np.column_stack((concurrent, design["motor"])))
    return meta, x, y


def ridge(x, y, people, train, held, alpha, query=None):
    name, inverse, counts = np.unique(people[train], return_inverse=True, return_counts=True)
    weights = 1 / (counts[inverse] * len(name))
    x_mean = weights @ x[train]
    x_std = np.sqrt(weights @ np.square(x[train] - x_mean))
    x_std[x_std < 1e-10] = 1
    fit = (x[train] - x_mean) / x_std
    center = weights @ y[train]
    system = fit.T * weights
    coefficients = np.linalg.solve(system @ fit + alpha * np.eye(fit.shape[1]), system @ (y[train] - center))
    observed = x if query is None else query
    return center + (observed[held] - x_mean) / x_std @ coefficients


def fit_incidental(rows, cfg, held_rows=None):
    meta, designs, target = pair_matrix(rows)
    fit_rows = np.arange(len(meta))
    if held_rows is not None:
        held_meta, held_design, held_target = pair_matrix(held_rows)
        if set(meta.subject) & set(held_meta.subject):
            raise ValueError("validation MI participants appear in training")
        meta = pd.concat((meta, held_meta), ignore_index=True)
        designs = {name: np.concatenate((values, held_design[name])) for name, values in designs.items()}
        target = np.concatenate((target, held_target))
    people = meta.subject.to_numpy()
    predictions = np.full((len(meta), len(MODELS), 2), np.nan)
    scale = np.full_like(target, np.nan)
    training_ledger = []
    folds = grouped_folds(people, fit_rows, cfg["person_folds"])
    if held_rows is not None:
        folds.append((fit_rows, np.arange(len(fit_rows), len(meta))))
    for tr, ev in folds:
        scale[ev] = target[tr].std(0)
        for model, values in designs.items():
            risk = []
            for alpha in cfg["ridges"]:
                loss = []
                for fit, held in grouped_folds(people, tr, cfg["inner_folds"]):
                    expected = ridge(values, target, people, fit, held, alpha)
                    normed = np.square((target[held] - expected) / target[fit].std(0)).mean(1)
                    loss.extend(normed[people[held] == name].mean() for name in np.unique(people[held]))
                risk.append(float(np.mean(loss)))
            alpha = cfg["ridges"][np.argmin(risk)]
            predictions[ev, MODELS.index(model)] = ridge(values, target, people, tr, ev, alpha)
            swap = {"motor": ("motor_donor_input", "donor"), "donor": ("donor_true_input", "motor")}
            if model in swap:
                arm, query = swap[model]
                predictions[ev, MODELS.index(arm)] = ridge(values, target, people, tr, ev, alpha, designs[query])
            training_ledger.append(dict(held_people=np.unique(people[ev]).tolist(), fit_people=np.unique(people[tr]).tolist(),
                                        fit_arm=model, ridge=alpha, inner_risk=risk))
    if not np.isfinite(predictions).all() or not (scale > 0).all():
        raise ValueError("invalid nuisance-conditioned MI out-of-fold design")
    results = []
    for model, i in zip(MODELS, range(len(MODELS)), strict=True):
        for j, color in enumerate(shape.COLORS):
            nmse = np.square((predictions[:, i, j] - target[:, j]) / scale[:, j])
            results.append(meta.assign(mode=model, color=color, nmse=nmse, measured=target[:, j],
                                       predicted=predictions[:, i, j], train_scale=scale[:, j]))
    events = pd.concat(results, ignore_index=True)
    score = events.groupby(["split", "subject", "record", "mode", "color"], as_index=False).nmse.mean()
    people_table = score.groupby(["split", "subject", "mode", "color"], as_index=False).nmse.mean()
    comparisons = []
    for (split, c), panel in people_table.groupby(["split", "color"]):
        wide = panel.pivot(index="subject", columns="mode", values="nmse")
        for ref in ("nuisance", "frontal", "posterior", "ipsi", "contra", "donor", "motor_donor_input"):
            gain = wide[ref] - wide.motor
            comparisons.append(dict(split=split, color=c, candidate="motor", reference=ref, ref_nmse=float(wide[ref].mean()),
                                    motor_nmse=float(wide.motor.mean()), **bootstrap(gain, cfg)))
        gain = wide.concurrent_optical - wide.concurrent_optical_motor
        comparisons.append(dict(split=split, color=c, candidate="concurrent_optical_motor", reference="concurrent_optical",
                                ref_nmse=float(wide.concurrent_optical.mean()),
                                motor_nmse=float(wide.concurrent_optical_motor.mean()), **bootstrap(gain, cfg)))
    return events, people_table, comparisons, training_ledger


def frozen_retention(rows):
    receipt = json.loads((shape.OUTPUT / "summary.json").read_text())
    shape.verify_completed(receipt)
    lineage = receipt["coverage"]["mental_arithmetic"]["training_provenance"]
    selected = rows.loc[rows.complete_pair].reset_index(drop=True)
    raw = np.stack(selected.hb_actual)
    values = raw.transpose(0, 2, 1, 3).reshape(-1, 60, 2)
    outputs = []
    for seed in shape.SEEDS:
        path = shape.checkpoint_path("mental_arithmetic", seed)
        if receipt["training_receipts"][f"mental_arithmetic/{seed}"] != file_sha256(path / "done.json"):
            raise ValueError("released MI hard-code parent differs from frozen MA source")
        model = shape.get_fits(path, lineage)["whole_residual"]
        ids = model.encode(values)
        estimate = model.decode(ids)["full"].reshape(len(raw), len(HB_SITES), 300, 2).transpose(0, 2, 1, 3)
        levels = estimate[:, 110:170].mean(1) - estimate[:, :30].mean(1)
        signed = [signed_lateralization(np.zeros(2), h[:2], event)[1]
                  for h, event in zip(levels, selected.condition, strict=True)]
        frame = selected[["id", "subject", "pair_id", "record", "condition", "split", "HbO", "HbR"]].copy()
        frame[["hard_HbO", "hard_HbR"]] = np.stack(signed)
        outputs.append(frame.assign(seed=seed))
    return pd.concat(outputs, ignore_index=True)


def render_people(table):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for arm, axes_panel, unit in zip(("EEG_mu", "HbO", "HbR"), axes, ("dB", "Relative Hb", "Relative Hb"), strict=True):
        for frame in (table.loc[table.view.eq("all") & table.metric.eq(arm)],):
            axes_panel.scatter(frame["first"], frame["repeat"], color="#176C69", s=32)
            for row in frame.itertuples():
                axes_panel.annotate(row.subject.removeprefix("subject_"), (row.first, row.repeat), fontsize=7,
                                    xytext=(3, 2), textcoords="offset points")
        axes_panel.axhline(0, color=".65", linewidth=.8)
        axes_panel.axvline(0, color=".65", linewidth=.8)
        axes_panel.set(title=arm.replace("_", " "), xlabel=f"First recording ({unit})", ylabel=f"Repeat ({unit})")
        axes_panel.grid(alpha=.13)
    fig.suptitle("Motor imagery · signed original left/right pairs\n"
                 "First session 00 versus mean of sessions 02 and 04 · point = participant")
    fig.savefig(OUT / "pair_people.png", dpi=215)
    plt.close(fig)


def render_cases(rows, cfg):
    import matplotlib.pyplot as plt

    selected = rows.loc[rows.complete_pair].reset_index(drop=True)
    groups = list(selected.groupby("pair_id", sort=False))
    if not groups:
        return []
    effect = np.asarray([abs(group.HbO.mean()) for _, group in groups])
    rng = np.random.default_rng(cfg["case_seed"])
    picks = (0, int(rng.integers(len(groups))), int(effect.argmax()))
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), layout="constrained")
    t = -5 + np.arange(300) / 10
    cases = []
    for kind, n, row in zip(("First", "Seeded sample", "Largest |paired HbO|"), picks, axes, strict=True):
        pair_id, group = groups[n]
        for event in group.itertuples():
            h = event.hb_actual - event.hb_actual[:30].mean(0)
            k = LABELS.index(event.condition)
            for color, j in zip(shape.COLORS, range(2), strict=True):
                signal = (h[:, 1 - k, j] - h[:, k, j]) * (-1 if j else 1)
                if event.condition == "LMI":
                    row[j].set(title=f"{kind} · {event.subject} · {color}")
                row[j].plot(t, signal, label=event.condition)
            cases.append(dict(case=kind, pair_id=pair_id, event=event.id, condition=event.condition,
                              subject=event.subject, record=event.record))
        for ax in row:
            ax.axvspan(6, 12, alpha=.12, color="#A25A3B")
            ax.axvspan(-2, 0, alpha=.18, color="#AAAAAA")
            ax.axhline(0, color=".65", linewidth=.8)
            ax.set(xlabel="Seconds from task marker", ylabel="Signed relative Hb", xlim=(-5, 20))
            ax.grid(alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Motor imagery · sensor-paired HbO/HbR after sitewise reference\n"
                 "Gray = arrow cue · tinted = scored late window · plot-specific scales")
    fig.savefig(OUT / "pair_waveforms.png", dpi=215)
    plt.close(fig)
    pd.DataFrame(cases).to_csv(OUT / "cases.csv", index=False)
    return ["pair_waveforms.png", "cases.csv"]


def support(rows):
    planned = len(rows)
    admitted = rows.loc[rows.complete_pair]
    return dict(planned_events=planned, planned_pairs=rows.pair_id.nunique(), planned_people=rows.subject.nunique(),
                event_failures=rows.measurement_status.value_counts().to_dict(),
                paired_events=len(admitted), pairs=admitted.pair_id.nunique(), people=admitted.subject.nunique(),
                records=len(admitted[["subject", "record"]].drop_duplicates()),
                by_record=admitted.groupby(["subject", "record"]).pair_id.nunique().rename("pairs")
                .reset_index().to_dict("records"))


def run(cfg, workers):
    with owner_lock(OUT, "lateralization"), threadpool_limits(limits=1):
        start = time.monotonic()
        identity = dict(config=file_sha256(CONFIG), source=file_sha256(__file__),
                        source_support=file_sha256(SOURCE / "support.csv"),
                        cache_verification=file_sha256(fixed.native.CACHE / "verification.json"))
        path = OUT / "summary.json"
        if path.exists():
            read = json.loads(path.read_text())
            if (read["identity"] != identity
                    or any(file_sha256(OUT / f) != digest for f, digest in read["files"].items())):
                raise ValueError("retained MI result belongs to another contract or data identity")
            return
        e = cfg["evaluation"]
        train, records = read_split("train", workers)
        print(f"Extracted training-only pairs {support(train)['pairs']} at {time.monotonic()-start:.1f}s", flush=True)
        train_people, raw = repeat_stats(train, e)
        supported = raw["repeat_gate"]["EEG_mu"] and raw["repeat_gate"][e["primary_hb_color"]]
        held = None
        support_receipt = {"train": support(train)}
        if supported:
            held, released = read_split("validation", workers)
            if set(train.subject) & set(held.subject):
                raise ValueError("MI subject partition crossed")
            records.extend(released)
            support_receipt["validation"] = support(held)
        ids = pd.concat([train, held], ignore_index=True) if held is not None else train
        tables = {"pair_people.csv": train_people,
                  "event_support.csv": ids.drop(columns=["ocular", "prior", "late_optical", "hb_actual"])}
        write_json(OUT / "records.json", records)
        files = ["records.json"]
        if len(train_people):
            render_people(train_people)
            files.append("pair_people.png")
        files.extend(render_cases(train, e))
        scores, people, comparisons, tuning = fit_incidental(train, e, held)
        tables.update({"donor_pair_scores.csv": scores, "coupling_people.csv": people,
                       "coupling_contrasts.csv": pd.DataFrame(comparisons)})
        write_json(OUT / "tuning.json", tuning)
        files.append("tuning.json")
        if held is not None:
            retention = frozen_retention(held)
            tables["hard_retention.csv"] = retention
        for name, frame in tables.items():
            frame.to_csv(OUT / name, index=False)
        files.extend(tables)
        content = dict(status="completed", experiment=cfg["experiment_id"], identity=identity, coverage=support_receipt,
                       repeatability=raw, coupling=comparisons,
                       coupling_pair_counts=scores.groupby("split").pair_id.nunique().to_dict(),
                       hard_retention_run=held is not None, public_validation_used=held is not None,
                       files={name: file_sha256(OUT / name) for name in files}, seconds=time.monotonic() - start)
        pending = path.with_suffix(".json.pending")
        write_json(pending, content)
        pending.replace(path)
        print(json.dumps({k: content[k] for k in ("status", "coupling_pair_counts", "hard_retention_run", "seconds")}),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "run"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    cfg = config()
    if args.stage == "check":
        print(json.dumps(dict(status="passed", scope=cfg["scope"], timings=cfg["timing"])))
    else:
        run(cfg, args.workers)


if __name__ == "__main__":
    main()
