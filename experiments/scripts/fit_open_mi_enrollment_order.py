"""Evaluate two-trial offline direction order after six enrollment labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from fetch_open_cmx import atomic_json
import open_mi_lateralization_v1 as parent
from run_dual_component_tokenizer import owner_lock
from src.foundation import mi_enrollment_order as order
from src.utils.io import file_sha256, save_npz_atomic


ROOT = parent.ROOT
CONFIG = parent.CONFIG.with_name("open_mi_enrollment_order_v1.yaml")
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v7/mi_enrollment_order_v1"
EXPERIMENT = "TK-OPEN-MI-ENROLLMENT-ORDER-v1"
RECORDS = parent.RECORDS
KEY = ["subject", "record", "block"]
VIEWS = ("eeg", "hb", "fusion", "eog", "cue", "eog_cue", "nonmotor")
SINGLE_PORTS = ("eeg", "hb")
METADATA = ["task", "dataset", "split", "subject", "record", "event", "id", "condition", "eeg_start", "hb_start",
            "status", "block", "order", "valid_original_block", "pair_id", "measurement_status", "complete_pair"]


def load_contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    paths = {"summary_sha256": "summary.json", "verification_sha256": "verification.json",
             "support_sha256": "event_support.csv", "records_sha256": "records.json"}
    identity = {key: file_sha256(parent.OUT / name) for key, name in paths.items()}
    if (cfg["experiment_id"] != EXPERIMENT or (ROOT / cfg["output"]) != OUT
            or cfg["source"]["contract"] != parent.CONFIG.name
            or any(cfg["source"][key] != value for key, value in identity.items())):
        raise ValueError("wrong frozen enrollment protocol or MI source receipts")
    verification = json.loads((parent.OUT / "verification.json").read_text())
    summary = json.loads((parent.OUT / "summary.json").read_text())
    if (verification["status"] != "passed" or summary["status"] != "completed" or summary["public_validation_used"]
            or verification["summary_sha256"] != identity["summary_sha256"]
            or summary["identity"]["config"] != file_sha256(parent.CONFIG)
            or summary["identity"]["source"] != file_sha256(parent.__file__)
            or summary["identity"]["cache_verification"] != file_sha256(parent.fixed.native.CACHE / "verification.json")):
        raise ValueError("MI extraction owner or its verified training-only receipts changed")
    identity.update(config_sha256=file_sha256(CONFIG), runner_sha256=file_sha256(__file__),
                    model_sha256=file_sha256(order.__file__))
    return cfg, summary, identity


def eligible_people(blocks, minimum):
    coverage = blocks.groupby(["subject", "record"]).size().unstack(fill_value=0).reindex(columns=RECORDS, fill_value=0)
    return tuple(coverage.index[coverage.ge(minimum).all(axis=1)])


def source_plan(summary, minimum):
    rows = pd.read_csv(parent.OUT / "event_support.csv", usecols=METADATA)
    if (set(rows.split) != {"train"} or set(rows.task) != {parent.TASK} or set(rows.dataset) != {parent.DATASET}
            or set(rows.record) != set(RECORDS) or len(rows) != summary["coverage"]["train"]["planned_events"]):
        raise ValueError("unexpected source outside the frozen ordinary MI training roster")
    clean = rows.drop(columns=["block", "order", "valid_original_block", "pair_id"])
    comparison = parent.original_blocks(clean).set_index("id").loc[rows.id]
    columns = ["block", "order", "valid_original_block", "pair_id"]
    np.testing.assert_array_equal(rows[columns].to_numpy(), comparison[columns].to_numpy())
    complete = rows.loc[rows.complete_pair]
    if (complete.groupby(KEY).size().ne(2).any() or len(complete) != summary["coverage"]["train"]["paired_events"]
            or not complete.measurement_status.eq("scored_raw").all()):
        raise ValueError("MI source-pair qualification changed")
    people = eligible_people(complete.drop_duplicates(KEY), minimum)
    return rows, complete.loc[complete.subject.isin(people)], people


def band_power_db(wave, fs, bands):
    window = np.hanning(len(wave))
    values = (wave - wave.mean(axis=0)) * window[:, None]
    freqs = np.fft.rfftfreq(len(window), 1 / fs)
    spectrum = 2 * np.square(np.abs(np.fft.rfft(values, axis=0))) / (len(wave) * np.square(window).sum())
    return np.stack([10 * np.log10(np.maximum(spectrum[(freqs >= lo) & (freqs < hi)].sum(axis=0), 1e-12))
                     for lo, hi in bands])


def measurements(eeg, eog, hb, e_onset, h_onset, spec):
    """Features know the two clock positions, never the cued direction."""
    segment = parent.relative_segment
    ref_eeg = band_power_db(segment(eeg, 200, e_onset, spec["refer_s"]), 200, spec["eeg_bands_hz"])
    active = np.stack([band_power_db(segment(eeg, 200, e_onset, interval), 200, spec["eeg_bands_hz"]) - ref_eeg
                       for interval in spec["eeg_active_s"]])
    cue = band_power_db(segment(eeg, 200, e_onset, spec["cue_s"]), 200, spec["eeg_bands_hz"]) - ref_eeg
    sides = active[..., ::2] - active[..., 1::2]

    ref_hb = segment(hb, 10, h_onset, spec["refer_s"]).mean(axis=0)
    late = np.stack([segment(hb, 10, h_onset, interval).mean(axis=0) - ref_hb for interval in spec["hb_late_s"]])
    differences = late[:, ::2] - late[:, 1::2]

    reference = segment(eog, 200, e_onset, spec["refer_s"])
    intervals = [spec["refer_s"], spec["cue_s"], *spec["eeg_active_s"]]
    ocular = []
    for interval in intervals:
        wave = segment(eog, 200, e_onset, interval)
        centered = parent.detrend(wave, axis=0)
        ocular.extend((wave.mean(0) - reference.mean(0), np.sqrt(np.square(centered).mean(0)),
                       np.abs(centered).max(0)))
    motor, optical = sides[..., 0].ravel(), differences[:, 0].ravel()
    eye, cue = np.concatenate(ocular), cue.ravel()
    return dict(eeg=motor, hb=optical, fusion=np.r_[motor, optical], eog=eye, cue=cue,
                eog_cue=np.r_[eye, cue], nonmotor=np.r_[sides[..., 1:].ravel(), differences[:, 1].ravel()])


def extract_record(work, spec, view, samples, lineage):
    record_key, rows = work
    subject, session = record_key
    expected = lineage[record_key]
    join = "|".join((parent.DATASET, subject, session))
    record = view.records[join]
    path = ROOT / expected["EEG_source"]
    cache_path = parent.fixed.native.CACHE / "records" / parent.DATASET / subject / session
    if (Path(record.npz_path).resolve() != cache_path or path.resolve() != path
            or parent.source_hash(path) != expected["eeg_sha256"]
            or any(samples[row.id]["join_key"] != join for row in rows.itertuples())):
        raise ValueError("MI raw electrical source or cached optical record identity changed")
    raw = parent.load_native_eeg_record(ROOT, record)
    h = parent.load_cached_fnirs_record(ROOT, record)
    unit = parent.measurement_unit_conversion(raw.native_unit, quantity="electric_potential",
                                              evidence=raw.unit_evidence, group=raw.native_unit)
    if (raw.source_path != path or raw.sample_rate_hz != 200
            or unit["unit_status"] != "verified" or unit["output_unit"] != "uV"
            or set(raw.auxiliary_channel_names) != set(parent.SITES["auxiliary"]) or h["sample_rate_hz"] != 10
            or h["provenance"] != expected["cached_hb"]):
        raise ValueError("MI units, electrode names or v5/none cached optical provenance changed")
    origin_eeg = view.geometry.for_channels(record=record, modality="eeg", channel_names=parent.EEG_SITES)
    origin_hb = view.geometry.for_channels(record=record, modality="fnirs",
                                           channel_names=[name + "_HbO" for name in parent.HB_SITES])
    eeg_geo = [[name, item["x"]] for name, item in zip(parent.EEG_SITES, origin_eeg, strict=True)]
    hb_geo = [[name, item["x"], item["source_index"], item["detector_index"]]
              for name, item in zip(parent.HB_SITES, origin_hb, strict=True)]
    if expected["geometry"] != {"eeg": eeg_geo, "hb": hb_geo}:
        raise ValueError("MI named EEG or optical path geometry changed")
    eeg = raw.values[:, [raw.channel_names.index(n) for n in parent.EEG_SITES]] * unit["factor"]
    eog = raw.auxiliary_values[:, [raw.auxiliary_channel_names.index(n) for n in parent.SITES["auxiliary"]]] * unit["factor"]
    hb_slots = [h["channel_names"].index(f"{site}_HbO") // 2 for site in parent.HB_SITES]
    hb = np.where(h["valid_mask"][:, hb_slots], h["values"][:, hb_slots], np.nan)
    features, failures = {}, {}
    for row in rows.itertuples():
        sample = samples[row.id]
        event = sample["event"]
        native = event["metadata"]
        e_onset, h_onset = event["eeg_time_ms"] / 1000, event["fnirs_time_ms"] / 1000
        if (sample["subject"] != subject or sample["record"] != session or sample["event_index"] != row.event
                or sample["split"] != "train" or sample["condition"] != row.condition
                or event["alignment_role"] != "paired_eeg_fnirs_marker"
                or (native["eeg_source_index"], native["fnirs_source_index"]) != (row.event, row.event)
                or (native["eeg_label"], native["fnirs_label"]) != (row.condition, row.condition)
                or not np.allclose([e_onset - 5, h_onset - 5], [row.eeg_start, row.hb_start], atol=1e-6, rtol=0)
                or not parent.window_within_alignment_support(event, -5, 30)):
            raise ValueError("MI event identity or native clock changed")
        try:
            features[row.id] = measurements(eeg, eog, hb, e_onset, h_onset, spec)
        except ValueError as exc:
            failures[row.id] = str(exc)
    return features, failures


@dataclass(frozen=True)
class Pairs:
    table: pd.DataFrame
    features: dict


def chronological_pairs(chosen, features):
    rows, values = [], {key: [] for key in VIEWS}
    for key, group in chosen.groupby(KEY, sort=True):
        pair = group.sort_values("order")
        if list(pair.order) != [0, 1] or set(pair.condition) != set(parent.LABELS):
            raise ValueError("invalid frozen original chronological pair")
        first, second = pair.itertuples()
        if first.id not in features or second.id not in features:
            continue
        rows.append(dict(zip(KEY, key), first_left=first.condition == "LMI", first_id=first.id, second_id=second.id))
        for arm in VIEWS:
            values[arm].append(features[first.id][arm] - features[second.id][arm])
    return Pairs(pd.DataFrame(rows), {key: np.stack(value) for key, value in values.items()})


def read_features(chosen, spec, workers):
    view = parent.DownstreamInputDataset(parent.fixed.native.CACHE, split="train", task=parent.TASK)
    people = set(chosen.subject)
    if people - set(view.plan["subject_partitions"][parent.DATASET]["train"]):
        raise ValueError("unregistered subjects in the MI enrollment path")
    samples = {sample["id"]: sample for sample in view.samples if sample["subject"] in people}
    source = json.loads((parent.OUT / "records.json").read_text())
    lineage = {(row["subject"], row["record"]): row for row in source}
    jobs = list(chosen.groupby(["subject", "record"], sort=True))
    features, failures = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract_record, job, spec, view, samples, lineage) for job in jobs]
        for future in futures:
            measured, errors = future.result()
            features.update(measured)
            failures.update(errors)
    return chronological_pairs(chosen, features), failures


def split_indices(table, people, minimum):
    """Freeze per-person enrollment and scored recordings from chronological blocks."""
    calibration, evaluation = {}, {}
    for person in people:
        rows = table.loc[table.subject.eq(person)]
        calibration[person] = rows.loc[rows.record.eq(RECORDS[0])].sort_values("block").index.to_numpy()[:minimum]
        evaluation[person] = rows.loc[rows.record.isin(RECORDS[1:])].index.to_numpy()
        if len(calibration[person]) != minimum or rows.loc[evaluation[person]].record.nunique() != 2:
            raise ValueError("not enough independent calibration and later recordings")
    return calibration, evaluation


def sample_weights(table, rows):
    selected = table.iloc[rows]
    by_record = selected.groupby(["subject", "record"]).block.transform("size")
    visits = selected.groupby("subject").record.transform("nunique")
    return (1 / (by_record * visits * selected.subject.nunique())).to_numpy()


def mean_person_loss(table, rows, probabilities, truth):
    values = order.binary_log_loss(truth[rows], probabilities)
    return table.iloc[rows][["subject", "record"]].assign(loss=values).groupby(
        ["subject", "record"]).loss.mean().groupby("subject").mean()


def inner_parameters(table, x, truth, people, calibration, evaluation, cfg):
    s = cfg["selection"]
    groups = np.array_split(np.asarray(sorted(people)), 3)
    penalties, blends = s["ridge"], s["blend"]
    search = {(penalty, blend): [] for penalty in penalties for blend in blends}
    for held in groups:
        fit = np.flatnonzero(table.subject.isin(set(people) - set(held)))
        weight = sample_weights(table, fit)
        for penalty in penalties:
            model = order.fit_population(x[fit], truth[fit], weight, penalty)
            for person in held:
                c, v = calibration[person], evaluation[person]
                template = model.template(x[c], truth[c], s["personal_ridge"])
                for blend in blends:
                    pred = model.predict(x[v], template, blend)
                    search[penalty, blend].extend(mean_person_loss(table, v, pred, truth).to_numpy())
    risk = {key: float(np.mean(values)) for key, values in search.items()}
    ridge, blend = min(risk, key=lambda key: (risk[key], key[1], -key[0]))
    return ridge, blend, risk[ridge, blend], [
        dict(ridge=penalty, blend=amount, log_loss=loss) for (penalty, amount), loss in risk.items()
    ]


def schedule_probability(table, fit, held):
    slots = table.iloc[fit].groupby(["record", "block"]).first_left.agg(["sum", "size"])
    probability = (slots["sum"] + 1) / (slots["size"] + 2)
    index = pd.MultiIndex.from_frame(table.iloc[held][["record", "block"]])
    return probability.reindex(index, fill_value=.5).to_numpy()


def prediction_rows(table, rows, names, truth):
    outputs = []
    for method, prediction in names.items():
        repeated = prediction[:, None] if prediction.ndim == 1 else prediction
        point = table.iloc[rows][KEY].copy()
        y = truth[rows, None]
        outputs.append(point.assign(
            method=method, first_left=truth[rows], probability_left=repeated.mean(axis=1),
            log_loss=order.binary_log_loss(y, repeated).mean(axis=1),
            correct=np.where(repeated == .5, .5, (repeated > .5) == y).mean(axis=1),
            donor_opportunities=repeated.shape[1] if prediction.ndim > 1 else 0,
        ))
    return pd.concat(outputs, ignore_index=True)


def outer_evaluation(person, eligible, pair, calibration, evaluation, cfg):
    table, truth = pair.table, pair.table.first_left.to_numpy()
    c, v = calibration[person], evaluation[person]
    train_people = sorted(set(eligible) - {person})
    fit = np.flatnonzero(table.subject.isin(train_people))
    weight = sample_weights(table, fit)
    predictions = dict(uniform=np.full(len(v), .5), schedule=schedule_probability(table, fit, v))
    retained, nearest = {}, {}
    for arm in VIEWS:
        x = pair.features[arm]
        ridge, blend, loss, grid = inner_parameters(table, x, truth, train_people, calibration, evaluation, cfg)
        model = order.fit_population(x[fit], truth[fit], weight, ridge)
        template = model.template(x[c], truth[c], cfg["selection"]["personal_ridge"])
        flipped = model.template(x[c], ~truth[c], cfg["selection"]["personal_ridge"])
        np.testing.assert_allclose(flipped, -template, atol=1e-14, rtol=0)
        true = model.predict(x[v], template, blend)
        np.testing.assert_allclose(model.predict(-x[v], template, blend), 1 - true, atol=2e-14, rtol=0)
        others = [model.template(x[calibration[donor]], truth[calibration[donor]],
                                 cfg["selection"]["personal_ridge"]) for donor in train_people]
        predictions.update({
            arm: true,
            f"{arm}_unadapted": model.predict(x[v]),
            f"{arm}_personal_only": model.predict(x[v], template, blend=1.),
            f"{arm}_flipped_calibration": model.predict(x[v], flipped, blend),
            f"{arm}_other_person": np.column_stack([model.predict(x[v], donor, blend) for donor in others]),
        })
        retained[arm] = dict(ridge=ridge, blend=blend, inner_loss=loss, grid=grid, scale=model.scale.tolist(),
                             population=model.population.tolist(), template=template.tolist())
        nearest[arm] = loss
    best = min(SINGLE_PORTS, key=lambda arm: (nearest[arm], arm))
    predictions["best_enrolled_unimodal"] = predictions[best]
    retained.update(subject=person, fitted_people=len(train_people), enrolled_labels=2 * len(c),
                    last_enrollment_block=int(table.iloc[c].block.max()),
                    best_unimodal=best, exact_swapped_predictions=len(v) * len(VIEWS))
    return prediction_rows(table, v, predictions, truth), retained


def aggregate(frame):
    keys = ["subject", "record", "method"]
    per_session = frame.groupby(keys)[["log_loss", "correct"]].mean()
    counts = frame.groupby([*keys, "first_left"]).correct.mean().unstack()
    if len(counts.columns) == 2:
        per_session["balanced_accuracy"] = counts.mean(axis=1).where(counts.notna().all(axis=1))
    else:
        per_session["balanced_accuracy"] = np.nan
    per_person = per_session.groupby(["subject", "method"]).mean()
    return per_session.reset_index(), per_person.reset_index()


def effects(people, reference, seed):
    scores = people.pivot(index="subject", columns="method", values="log_loss")
    delta = scores[reference] - scores.fusion
    a = delta.to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(a), size=(4000, len(a)))
    return dict(reference=reference, gain=float(a.mean()), favorable=int((a > 0).sum()), people=len(a),
                ci95=np.quantile(a[draws].mean(axis=1), [.025, .975]).tolist())


def score_summary(per_session, people):
    references = ("best_enrolled_unimodal", "eeg", "hb", "fusion_unadapted", "fusion_personal_only",
                  "fusion_flipped_calibration", "fusion_other_person", "eog", "cue", "eog_cue", "nonmotor",
                  "schedule", "uniform")
    metrics = {}
    for method, group in people.groupby("method"):
        balanced = group.balanced_accuracy.dropna()
        metrics[method] = dict(log_loss=float(group.log_loss.mean()), accuracy=float(group.correct.mean()),
                               people=len(group), balanced_accuracy=float(balanced.mean()) if len(balanced) else None,
                               balanced_accuracy_people=len(balanced))
    return dict(methods=metrics, paired=[effects(people, ref, 7132) for ref in references],
                by_record={name: [effects(group, ref, 7132) for ref in references]
                           for name, group in per_session.groupby("record")})


def save_cases(predictions, out):
    first = predictions.loc[predictions.method.eq("best_enrolled_unimodal")].sort_values(KEY)
    rng = np.random.default_rng(7132)
    picked = first.loc[[first.index[0], rng.choice(first.index), first.log_loss.idxmax()], KEY].copy()
    picked["case"] = ["fixed_first", "seeded_uniform", "largest_unimodal_log_loss"]
    measures = predictions.loc[predictions.method.isin(
        ["fusion", "best_enrolled_unimodal", "fusion_unadapted", "eog_cue", "schedule"])]
    cases = picked.merge(measures, on=KEY, validate="many_to_many")
    cases.to_csv(out / "cases_local.csv", index=False)
    return cases


def render(per_person, cases, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
    a, b = axes
    wide = per_person.pivot(index="subject", columns="method", values="log_loss")
    labels = {"best_enrolled_unimodal": "Best calibrated sensor", "fusion_unadapted": "Uncalibrated fusion",
              "fusion_other_person": "Other-person template", "fusion_flipped_calibration": "Flipped calibration",
              "eog_cue": "EOG and cue", "schedule": "Schedule"}
    for index, (method, name) in enumerate(labels.items()):
        values = (wide[method] - wide.fusion).to_numpy()
        a.scatter(values, np.full(len(values), index), s=20, color="#346c90")
        a.scatter([values.mean()], [index], s=36, color="#a64439", marker="D")
    a.axvline(0, color=".5", linestyle="--")
    a.set(yticks=np.arange(len(labels)), yticklabels=list(labels.values()),
          xlabel="Lower fusion log loss (reference minus fusion)", title="One point per held participant")
    hard = cases.loc[cases.case.eq("largest_unimodal_log_loss")].set_index("method")
    rows = ["fusion", "best_enrolled_unimodal", "fusion_unadapted", "eog_cue", "schedule"]
    p_true = hard.loc[rows, "probability_left"].to_numpy()
    if not hard.first_left.iloc[0]:
        p_true = 1 - p_true
    b.barh(np.arange(len(rows)), p_true, color=["#a64439", *["#346c90"] * 4])
    b.axvline(.5, color=".5", linestyle="--")
    b.set(yticks=np.arange(len(rows)), yticklabels=["Fusion", *(labels[name] for name in rows[1:])],
          xlim=(0, 1), xlabel="Predicted probability of measured order", title="Difficult block, fixed by reference loss")
    fig.savefig(out / "enrollment_diagnostics.png", dpi=240)
    plt.close(fig)


def run(workers, check):
    cfg, source, identity = load_contract()
    minimum = cfg["selection"]["calibration_pairs"]
    full, chosen, earlier_people = source_plan(source, minimum)
    if check:
        print(f"verified primary source plan: {len(earlier_people)} eligible people, {len(chosen) // 2} complete blocks")
        return
    started = time.monotonic()
    with owner_lock(OUT), threadpool_limits(limits=1):
        terminal = OUT / "summary.json"
        state = OUT / "run_status.json"
        if terminal.exists():
            saved = json.loads(terminal.read_text())
            if saved["identity"] != identity or any(file_sha256(OUT / name) != digest for name, digest in saved["files"].items()):
                raise ValueError("retained enrollment results differ from their frozen identity")
            return
        atomic_json(state, dict(status="running", identity=identity))
        try:
            pair, failures = read_features(chosen, cfg["measurement"], workers)
            eligible = eligible_people(pair.table, minimum)
            if len(eligible) < 8 or set(eligible) - set(earlier_people):
                raise ValueError("insufficient verified people after named sensor validity checks")
            calibration, evaluation = split_indices(pair.table, eligible, minimum)
            model_rows = pair.table.copy()
            model_rows["scope"] = "unavailable_enrollment"
            model_rows.loc[np.concatenate(list(calibration.values())), "scope"] = "six_label_enrollment"
            model_rows.loc[np.concatenate(list(evaluation.values())), "scope"] = "later_evaluation"
            model_rows.loc[model_rows.record.eq(RECORDS[0]) & model_rows.subject.isin(eligible)
                           & model_rows.scope.eq("unavailable_enrollment"), "scope"] = "earlier_source_only"
            model_rows.to_csv(OUT / "blocks_local.csv", index=False)
            ledger = full[["subject", "record", "block", "id", "order", "measurement_status", "complete_pair"]].copy()
            ledger["selected_source"] = ledger.id.isin(chosen.id)
            ledger["used_native_measurement"] = ledger.id.isin(set(pair.table.first_id) | set(pair.table.second_id))
            ledger["extraction_failure"] = ledger.id.map(failures).fillna("")
            ledger.to_csv(OUT / "support_local.csv", index=False)
            save_npz_atomic(OUT / "features_local.npz", **pair.features)
            print(f"native features ready for {len(eligible)} people and {sum(map(len, evaluation.values()))} later blocks", flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(outer_evaluation, person, eligible, pair, calibration, evaluation, cfg) for person in eligible]
                results = [job.result() for job in jobs]
            predictions = pd.concat([result[0] for result in results], ignore_index=True)
            estimates = [result[1] for result in results]
            per_session, per_person = aggregate(predictions)
            predictions.to_csv(OUT / "predictions_local.csv", index=False)
            per_session.to_csv(OUT / "sessions_local.csv", index=False)
            per_person.to_csv(OUT / "people_local.csv", index=False)
            atomic_json(OUT / "fits_local.json", estimates)
            cases = save_cases(predictions, OUT)
            render(per_person, cases, OUT)
            files = {p.name: file_sha256(p) for p in [*OUT.glob("*_local.*"), OUT / "enrollment_diagnostics.png"]}
            enrollment_blocks = [result["last_enrollment_block"] + 1 for result in estimates]
            atomic_json(terminal, dict(status="completed", experiment_id=EXPERIMENT, identity=identity, files=files,
                training_scope="previously qualified ordinary train records only",
                planned_people=full.subject.nunique(), planned_pairs=full.pair_id.nunique(),
                source_qualified_people=len(earlier_people), scored_people=len(eligible),
                scored_later_blocks={r: int(model_rows.loc[model_rows.scope.eq("later_evaluation")].record.eq(r).sum())
                                     for r in RECORDS[1:]},
                calibration=dict(labels_per_person=2 * minimum, minimum_planned_groups_to_enroll=min(enrollment_blocks),
                    median_planned_groups_to_enroll=float(np.median(enrollment_blocks)),
                    maximum_planned_groups_to_enroll=max(enrollment_blocks),
                    participant_donors_per_target=len(eligible) - 1),
                first_label_second_order_oracle_accuracy=1., extraction_failures=len(failures),
                swapped_signal_probability_checks=sum(x["exact_swapped_predictions"] for x in estimates),
                evaluation=score_summary(per_session, per_person), elapsed_s=time.monotonic() - started))
            atomic_json(state, dict(status="completed", identity=identity))
        except BaseException as exc:
            atomic_json(state, dict(status="failed", identity=identity, error=f"{type(exc).__name__}: {exc}"))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    args = parser.parse_args()
    run(args.workers, args.command == "check")
