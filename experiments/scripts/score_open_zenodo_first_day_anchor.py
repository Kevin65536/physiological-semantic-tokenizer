"""Frozen first-day offset corrections on unread later-date public records."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data import zenodo_first_day_anchor as source
from src.foundation import cardiac_rate, cardiac_transport
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / source.OUT
PRIOR = ROOT / source.transport.OUT
ARMS = ("physical_optical", "optical", "fusion")
SEED = 2602


def original_anchors(cfg, selection):
    checkpoint_path = PRIOR / "source_checkpoint_local.json"
    reference_path = PRIOR / "record_predictions_local.csv"
    expected = cfg["predecessor"]
    if (file_sha256(checkpoint_path) != expected["source_checkpoint_sha256"]
            or file_sha256(reference_path) != expected["record_predictions_sha256"]):
        raise ValueError("The retained source coefficients or first-day predictions changed")
    checkpoint = json.loads(checkpoint_path.read_text())
    if (checkpoint["source_records"] != 36 or checkpoint["source_people"] != 9
            or checkpoint["feature_sha256"] != file_sha256(cardiac_transport.__file__)):
        raise ValueError("Later-day tests require the original frozen source feature port")
    anchors = {}
    with reference_path.open() as stream:
        for row in csv.DictReader(stream):
            if row["ordinal"] != "1":
                continue
            subject, target = row["subject"], float(row["target_bpm"])
            initial = {arm: float(row[arm]) for arm in ARMS}
            if subject in anchors or not np.isfinite([target, *initial.values()]).all():
                raise ValueError("Missing, invalid or duplicate first-day record anchor")
            anchors[subject] = dict(first_day_polar_bpm=target, first_day_estimates_bpm=initial,
                                    offsets_bpm={arm: target - rate for arm, rate in initial.items()})
    if len(anchors) != 7 or set(anchors) != {record["subject"] for record in selection["records"]}:
        raise ValueError("First-day anchors differ from the seven registered recipients")
    return checkpoint, dict(status="first_day_offsets_frozen_before_body", experiment_id=source.EXPERIMENT,
                            selection_sha256=file_sha256(OUT / "selection_local.json"),
                            source_checkpoint_sha256=expected["source_checkpoint_sha256"],
                            first_day_source_sha256=expected["record_predictions_sha256"], anchors=anchors)


def correction_arms(raw_bpm, person, arm, anchors):
    individual = anchors[person]
    elsewhere = {other: record["offsets_bpm"][arm] for other, record in anchors.items() if other != person}
    estimates = dict(uncalibrated=raw_bpm, persistence=individual["first_day_polar_bpm"],
                     personal=raw_bpm + individual["offsets_bpm"][arm],
                     pooled=raw_bpm + float(np.median(list(elsewhere.values()))))
    return estimates, {other: raw_bpm + offset for other, offset in elsewhere.items()}


def fit_estimate(arm, observation, models):
    eeg, optical = observation
    if optical is None or not optical.pooled.available:
        return None
    if arm == "physical_optical":
        return optical.physical_bpm
    if arm == "fusion" and (eeg is None or not eeg.pooled.available):
        return None
    e = [eeg.pooled] if arm == "fusion" else None
    return float(models[arm].predict(e, [optical.pooled]).item())


def extract_observation(archive, record, eeg_feature):
    metadata = dict(subject=record["subject"], ordinal=record["ordinal"],
                    days_since_anchor=record["days_since_anchor"], mat_duration_s=None, mat_failure=None)
    try:
        received = archive.read(record, "mat")
        if received is None:
            raise ValueError("Planned later-date MAT is unavailable")
        t, eeg, optical, _, hz = received
        metadata["mat_duration_s"] = float(t[-1] + 1 / hz)
        e = cardiac_transport.record_rate_evidence(eeg, hz, feature=eeg_feature)
        o = cardiac_transport.record_rate_evidence(optical, hz, feature="optical")
        metadata.update(eeg_windows=e.used_windows, optical_windows=o.used_windows, planned_windows=o.planned_windows)
        return metadata, (e, o)
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        metadata["mat_failure"] = str(exc)
        return metadata, (None, None)


def make_predictions(metadata, features, anchors, models):
    true, wrong_anchor, sensor_swap = [], [], []
    for index, (row, observed) in enumerate(zip(metadata, features, strict=True)):
        person = row["subject"]
        for arm in ARMS:
            raw = fit_estimate(arm, observed, models)
            primary = dict(record_row=index, subject=person, ordinal=row["ordinal"], arm=arm)
            if raw is None:
                true.append(dict(primary, uncalibrated=None, personal=None, pooled=None,
                                 persistence=anchors[person]["first_day_polar_bpm"]))
                continue
            estimates, wrong = correction_arms(raw, person, arm, anchors)
            true.append(dict(primary, **estimates))
            wrong_anchor.extend(dict(primary, wrong_subject=other, estimate_bpm=estimate)
                                for other, estimate in wrong.items())
            offset = anchors[person]["offsets_bpm"][arm]
            for j, other in enumerate(metadata):
                if other["subject"] == person or other["ordinal"] != row["ordinal"]:
                    continue
                other_eeg, other_optical = features[j]
                replacement = {"optical": (observed[0], other_optical)}
                if arm == "fusion":
                    replacement["eeg"] = (other_eeg, observed[1])
                for port, observation in replacement.items():
                    replaced = fit_estimate(arm, observation, models)
                    if replaced is not None:
                        sensor_swap.append(dict(primary, donor_record_row=j, exchanged=port,
                                                estimate_bpm=replaced + offset))
    return true, wrong_anchor, sensor_swap


def add_target_metadata(archive, metadata):
    for record, row in zip(archive.records, metadata, strict=True):
        row.update(target_bpm=None, polar_duration_s=None, duration_difference_s=None,
                   polar_update_median_s=None, polar_update_max_s=None, polar_failure=None)
        try:
            received = archive.read(record, "polar")
            if received is None:
                raise ValueError("Planned later-date Polar is unavailable")
            t, rate = received
            use = np.isfinite(rate) & (rate > 0)
            elapsed, updates = float(t[-1] - t[0]), np.diff(t)
            row.update(polar_duration_s=elapsed, polar_update_median_s=float(np.median(updates[updates > 0])),
                       polar_update_max_s=float(updates.max()), polar_updates=len(rate), polar_usable_updates=int(use.sum()))
            if row["mat_duration_s"] is not None:
                row["duration_difference_s"] = row["mat_duration_s"] - elapsed
            if not use.any():
                raise ValueError("Polar file has no usable independent rate report")
            row["target_bpm"] = float(np.median(rate[use]))
        except (csv.Error, KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
            row["polar_failure"] = str(exc)


def error_summary(effects, groups):
    usable = pd.DataFrame(dict(effects=effects, groups=groups)).dropna()
    if usable.empty:
        return dict(records=0, people=0, mean_bpm=None, ci95_bpm=None, per_person={})
    by_person = usable.groupby("groups").effects.mean()
    rng = np.random.default_rng(SEED)
    indices = rng.integers(len(by_person), size=(4000, len(by_person)))
    ci = np.quantile(by_person.to_numpy()[indices].mean(axis=1), [.025, .975])
    return dict(records=len(usable), people=len(by_person), mean_bpm=float(by_person.mean()),
                ci95_bpm=ci.tolist(), per_person=by_person.to_dict())


def score(metadata, forecasts, wrong, sensors):
    targets = pd.DataFrame(metadata).target_bpm
    predictions = pd.DataFrame(forecasts)
    common = ("record_row", "subject", "ordinal", "arm", "estimate_bpm")
    wrong_anchors = pd.DataFrame(wrong, columns=(*common, "wrong_subject"))
    substitutions = pd.DataFrame(sensors, columns=(*common, "donor_record_row", "exchanged"))
    for table in (predictions, wrong_anchors, substitutions):
        table["target_bpm"] = targets.iloc[table.record_row.astype(int)].to_numpy()
    wrong_anchors["loss"] = (wrong_anchors.estimate_bpm - wrong_anchors.target_bpm).abs()
    substitutions["loss"] = (substitutions.estimate_bpm - substitutions.target_bpm).abs()
    primary, paired = {}, {}
    for panel, ordinal_limit in (("all_later", 6), ("shared_3_to_5", 5)):
        primary[panel], paired[panel] = {}, {}
        for arm in ARMS:
            rows = predictions.loc[(predictions.arm == arm) & (predictions.ordinal <= ordinal_limit)].set_index("record_row")
            alternatives = ("uncalibrated", "personal", "pooled", "persistence")
            loss = rows.loc[:, alternatives].sub(rows.target_bpm, axis=0).abs()
            loss["wrong_person"] = wrong_anchors.loc[wrong_anchors.arm == arm].groupby("record_row").loss.mean()
            loss = loss.dropna()
            groups = rows.subject.loc[loss.index]
            primary[panel][arm] = {name: error_summary(loss[name], groups) for name in loss}
            paired[panel][arm] = {name: error_summary(loss[name] - loss.personal, groups) for name in loss if name != "personal"}
    displacements = defaultdict(dict)
    for (arm, port), rows in substitutions.groupby(["arm", "exchanged"]):
        avg = rows.groupby("record_row").loss.mean().dropna()
        reference = predictions.loc[predictions.arm == arm].set_index("record_row").loc[avg.index]
        intact = (reference.personal - reference.target_bpm).abs()
        displacements[arm][port] = dict(opportunities=int(rows.loss.notna().sum()),
                                        displaced=error_summary(avg, reference.subject),
                                        personal=error_summary(intact, reference.subject),
                                        displaced_minus_personal=error_summary(avg - intact, reference.subject))
    return dict(primary=primary, paired_alternative_minus_personal=paired, current_input_displacement=dict(displacements)), (
        predictions, wrong_anchors, substitutions)


def public(stats):
    """Keep participant-specific values in the retained private comparisons."""
    return {key: public(value) if isinstance(value, dict) else value
            for key, value in stats.items() if key != "per_person"}


def describe(rows, key):
    series = pd.Series([row.get(key) for row in rows], dtype=float).dropna()
    return dict(count=len(series), median=float(series.median()), min=float(series.min()), max=float(series.max())) if len(series) else dict(count=0)


def render_summary(stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    focus = stats["primary"]["all_later"]["physical_optical"]
    order = ("uncalibrated", "pooled", "wrong_person", "persistence", "personal")
    names = ("No correction", "Other anchors, median", "Other anchors, individual", "Day 1 carried forward", "Own day 1 correction")
    for key, name in zip(order, names, strict=True):
        row = focus[key]
        value = row["mean_bpm"]
        if value is not None:
            bounds = np.asarray(row["ci95_bpm"])
            axes[0].barh(name, value, xerr=np.abs(bounds - value)[:, None], color="#25775f" if key == "personal" else "#416587")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Participant-averaged absolute error (bpm)")
    for method, label in (("physical_optical", "Physical optical"), ("optical", "Learned optical"), ("fusion", "Fusion")):
        for port, modes in stats["current_input_displacement"].get(method, {}).items():
            row = modes["displaced_minus_personal"]
            value = row["mean_bpm"]
            if value is not None:
                bounds = np.asarray(row["ci95_bpm"])
                axes[1].errorbar(value, f"{label}: replace {port}", xerr=np.abs(bounds - value)[:, None], fmt="o")
    axes[1].axvline(0, color="0.4", linewidth=1)
    axes[1].set_xlabel("Increase in corrected absolute error (bpm)")
    fig.savefig(OUT / "aggregate_anchors_public.png", dpi=200)
    plt.close(fig)


def preserve_or_write(path, payload):
    if path.exists():
        if payload != json.loads(path.read_text()):
            raise ValueError(f"Attempted to change retained identity at {path.name}")
    else:
        atomic_json(path, payload)


def run():
    cfg = source.config(ROOT)
    with owner_lock(OUT):
        result = OUT / "summary_public.json"
        if result.exists():
            raise ValueError("Completed later-date evidence is retained at this path")
        _, selection = source.plan(ROOT)
        selection_path = OUT / "selection_local.json"
        preserve_or_write(selection_path, selection)
        checkpoint, anchors = original_anchors(cfg, selection)
        anchor_path = OUT / "first_day_offsets_local.json"
        preserve_or_write(anchor_path, anchors)
        print("Archive selection, unchanged source model identity, and seven day-1 offsets frozen before any later body", flush=True)
        archive = source.FutureArchive(ROOT, selection, anchors)
        models = {arm: cardiac_rate.CardiacRateReadout(np.asarray(checkpoint["models"][arm]["coefficients"]), True)
                  for arm in ("optical", "fusion")}
        eeg = checkpoint["models"]["fusion"]["selected"]["eeg_feature"]
        metadata, features = [], []
        for i, item in enumerate(archive.records, 1):
            info, signals = extract_observation(archive, item, eeg)
            metadata.append(info)
            features.append(signals)
            if i % 4 == 0 or i == len(archive.records):
                print(f"Later-date MAT inputs accounted for {i}/{len(archive.records)}", flush=True)
        estimates, wrong, sensors = make_predictions(metadata, features, anchors["anchors"], models)
        prediction_path = OUT / "predictions_before_polar_local.json"
        preserve_or_write(prediction_path, dict(status="predictions_before_later_polar", forecasts=estimates,
                                                wrong_anchors=wrong, sensor_substitutions=sensors))
        print("All later-date estimates and sensor swaps recorded before later-date Polar references", flush=True)
        add_target_metadata(archive, metadata)
        stats, tables = score(metadata, estimates, wrong, sensors)
        for name, table in zip(("record_predictions", "wrong_anchor_predictions", "sensor_swap_predictions"), tables, strict=True):
            table.to_csv(OUT / f"{name}_local.csv", index=False)
        pd.DataFrame(metadata).to_csv(OUT / "record_support_local.csv", index=False)
        atomic_json(OUT / "comparison_local.json", stats)
        render_summary(stats)
        atomic_json(result, dict(status="completed", experiment_id=source.EXPERIMENT,
                    contract_sha256=file_sha256(ROOT / source.CONFIG),
                    external_selection_sha256=file_sha256(selection_path),
                    source_checkpoint_sha256=cfg["predecessor"]["source_checkpoint_sha256"],
                    first_day_offsets_sha256=file_sha256(anchor_path), pre_reference_predictions_sha256=file_sha256(prediction_path),
                    planned_records=len(metadata), planned_people=len({x["subject"] for x in metadata}),
                    records_with_polar=sum(x["target_bpm"] is not None for x in metadata),
                    mat_failures=sum(x["mat_failure"] is not None for x in metadata),
                    polar_failures=sum(x["polar_failure"] is not None for x in metadata),
                    timing={key: describe(metadata, key) for key in ("days_since_anchor", "mat_duration_s", "polar_duration_s",
                                                                     "duration_difference_s", "polar_update_median_s", "polar_update_max_s")},
                    **public(stats)))
        complete = stats["primary"]["all_later"]["physical_optical"]["personal"]
        print(f"Terminal outcome: {complete['records']} later-date records and {complete['people']} people scored", flush=True)


if __name__ == "__main__":
    run()
