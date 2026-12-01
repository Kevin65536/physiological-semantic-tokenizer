"""Fit source-only CMx cardiac readers and score whole-record Zenodo transport."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data import cmx7_mm_context, cmx_cardiac, cmx_cardiac_observations, zenodo_record_transport as zenodo
from src.foundation import cardiac_rate, cardiac_transport
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / zenodo.OUT
SEED = 2602
RIDGES = (.01, .1, 1.)
N_BOOTSTRAP = 4000
WORKERS = 6
EEG_FEATURES = ("eeg_voltage", "eeg_energy")
ARMS = ("eeg", "optical", "fusion")
SOURCE_LABEL_FILE = ROOT / cmx_cardiac.PANEL_INPUT / "reference_export_v2/ecg_reference_local.json"
SOURCE_INTAKE_FILE = ROOT / cmx_cardiac.PANEL_INPUT / "source_manifest.json"


def registered_config():
    cfg = yaml.safe_load((ROOT / zenodo.CONFIG).read_text())
    if (cfg["experiment_id"] != zenodo.EXPERIMENT or cfg["status"] != "frozen"
            or Path(cfg["output"]) != zenodo.OUT or cfg["external"]["release"]["md5"] != zenodo.pilot.ASSET["md5"]):
        raise ValueError("Zenodo transport contract does not match its declared public study")
    return cfg


def prepare_source_roster(cfg):
    _, roster, identity = cmx_cardiac.panel_roster(ROOT)
    source = cfg["source"]
    if (identity["context_manifest_sha256"] != source["context_manifest_sha256"]
            or file_sha256(SOURCE_INTAKE_FILE) != source["ecg_intake_manifest_sha256"]
            or file_sha256(SOURCE_LABEL_FILE) != source["ecg_reference_sha256"]):
        raise ValueError("The registered CMx training context or reference receipt changed")
    train = [row for row in roster if row["split"] == "train"]
    if len(train) != 36 or len({r["subject"] for r in train}) != 9:
        raise ValueError("Zenodo transport uses only the exact 36 CMx source fitting acquisitions")
    # In the frozen ledger the training records precede all validation records.
    # Decode only that prefix so the source fit never receives their labels.
    block = SOURCE_LABEL_FILE.read_text().split('"records": [', 1)[1]
    decoder = json.JSONDecoder()
    labels = []
    for source_record in train:
        row, end = decoder.raw_decode(block.lstrip())
        block = block.lstrip()[end:].lstrip().removeprefix(",")
        if any(row[key] != val for key, val in source_record.items()) or row["full"]["status"] != "supported":
            raise ValueError("CMx training label prefix differs from the frozen source order and support")
        labels.append(float(row["full"]["bpm"]))
    return train, np.asarray(labels), identity


def predictor_features(eeg, fs_eeg, optical, fs_optical, optical_valid=None):
    features = {}
    if eeg is not None:
        for method in EEG_FEATURES:
            features[method] = cardiac_transport.record_rate_evidence(eeg, fs_eeg, feature=method)
    if optical is not None:
        features["optical"] = cardiac_transport.record_rate_evidence(
            optical, fs_optical, feature="optical", valid=optical_valid)
    return features


def prepare_source_record(record):
    observations = cmx_cardiac_observations.load_cmx_cardiac_observations(ROOT, **record)
    eeg = observations.eeg
    try:
        optical, _, _ = cmx7_mm_context.load_cmx_context_optical_record(ROOT, **record)
    except (OSError, ValueError) as exc:
        optical = None
        observations.source_errors["optical"] = str(exc)
    value_matrix = optical.values.reshape(len(optical.values), -1) if optical is not None else None
    valid = optical.valid_mask.reshape(value_matrix.shape) if optical is not None else None
    optical_rate = float(1 / np.median(np.diff(optical.timestamps_s))) if optical is not None else None
    evidence = predictor_features(eeg.values if eeg is not None else None,
                                  eeg.sample_rate_hz if eeg is not None else None,
                                  value_matrix, optical_rate, valid)
    return evidence, observations.source_errors


def participants_weights(rows):
    session_count = Counter((row["subject"], row["session"]) for row in rows)
    people = Counter(person for person, _ in session_count)
    return np.asarray([1 / (people[row["subject"]] * session_count[row["subject"], row["session"]]) for row in rows])


def ports(features, arm, eeg_kind):
    eeg = [row[eeg_kind].pooled for row in features] if arm != "optical" else None
    optical = [row["optical"].pooled for row in features] if arm != "eeg" else None
    return eeg, optical


def select_arm(train, features, y, folds, arm):
    trials = []
    for kind in EEG_FEATURES if arm != "optical" else (EEG_FEATURES[0],):
        for ridge in RIDGES:
            residuals = np.full(len(train), np.nan)
            for people in folds:
                valid = [i for i, row in enumerate(train) if row["subject"] in people]
                subset = [i for i, row in enumerate(train) if row["subject"] not in people]
                reader = cardiac_rate.fit_rate_readout(*ports([features[i] for i in subset], arm, kind), y[subset],
                                                       weights=participants_weights([train[i] for i in subset]), ridge=ridge)
                residuals[valid] = np.abs(reader.predict(*ports([features[i] for i in valid], arm, kind)) - y[valid])
            if not np.isfinite(residuals).all():
                raise ValueError("Source grouped CV did not score all retained fitting participants")
            trials.append(dict(eeg_feature=kind, ridge=ridge, mae_bpm=float(np.average(residuals, weights=participants_weights(train)))))
    best = min(trials, key=lambda candidate: candidate["mae_bpm"])
    model = cardiac_rate.fit_rate_readout(*ports(features, arm, best["eeg_feature"]), y,
                                         weights=participants_weights(train), ridge=best["ridge"])
    return dict(selected=best, trials=trials, coefficients=model.coefficients.tolist())


def source_checkpoint(cfg, saved_selection):
    train, y, identity = prepare_source_roster(cfg)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        prepared = []
        for index, row in enumerate(pool.map(prepare_source_record, train), 1):
            prepared.append(row)
            if index % 6 == 0:
                print(f"CMx training features {index}/{len(train)}", flush=True)
    admitted = [i for i, (row, _) in enumerate(prepared) if set(row) == {*EEG_FEATURES, "optical"}
                and all(feature.pooled.available for feature in row.values())]
    chosen = [train[i] for i in admitted]
    identities = np.array(sorted({r["subject"] for r in chosen}))
    if len(identities) < 6:
        raise ValueError("Too few supported source people for three grouped fitting folds")
    np.random.default_rng(SEED).shuffle(identities)
    folds = [group.tolist() for group in np.array_split(identities, 3)]
    weights = participants_weights(chosen)
    rank = np.argsort(y[admitted])
    center = int(np.searchsorted(np.cumsum(weights[rank]), weights.sum() / 2))
    fit = {arm: select_arm(chosen, [prepared[i][0] for i in admitted], y[admitted], folds, arm) for arm in ARMS}
    statuses = [dict(row, supported=i in admitted, errors=prepared[i][1]) for i, row in enumerate(train)]
    return dict(status="source_frozen_before_external", experiment_id=zenodo.EXPERIMENT,
                contract_sha256=file_sha256(ROOT / zenodo.CONFIG), selection_sha256=file_sha256(saved_selection),
                source_identity=identity, source_label_sha256=file_sha256(SOURCE_LABEL_FILE),
                runner_sha256=file_sha256(__file__), feature_sha256=file_sha256(cardiac_transport.__file__),
                training_record_audit=statuses, source_people=len(identities), source_records=len(chosen),
                source_only_folds=folds, models=fit, population_median_bpm=float(y[admitted][rank[center]]))


def available(row, key):
    return key in row and row[key].pooled.available


def predict_with(model, eeg, optical):
    return float(model.predict([eeg] if eeg else None, [optical] if optical else None).item())


def score_external_inputs(container):
    views, data, beta = [], [], []
    for index, record in enumerate(container.records, 1):
        metadata = dict(subject=record["subject"], ordinal=record["ordinal"], mat_duration_s=None,
                        mat_hz=None, optical_hold_fraction=None, mat_failure=None)
        try:
            observed = container.read(record, "mat")
            if observed is None:
                raise ValueError("Selected MAT member is absent or ambiguous")
            timing, eeg, optical, _, hz = observed
            metadata.update(mat_duration_s=float(timing[-1] + 1 / hz), mat_hz=hz,
                            optical_hold_fraction=float(np.mean(np.all(np.diff(optical, axis=0) == 0, axis=1))))
            row = predictor_features(eeg, hz, optical, hz)
            mid = len(timing) // 2
            window = slice(mid, min(len(timing), mid + round(6 * hz)))
            view = (timing[window] - timing[mid], eeg[window, 0], optical[window, 0])
        except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
            metadata["mat_failure"], row, view = str(exc), {}, None
        for port in (*EEG_FEATURES, "optical"):
            metadata[f"{port}_planned_windows"] = row[port].planned_windows if port in row else 0
            metadata[f"{port}_used_windows"] = row[port].used_windows if port in row else 0
        data.append(metadata)
        beta.append(row)
        views.append(view)
        print(f"External predictor files accounted for {index}/{len(container.records)}", flush=True)
    return data, beta, views


def attach_references(container, data):
    for record, metadata in zip(container.records, data, strict=True):
        metadata.update(target_bpm=None, polar_duration_s=None, polar_report_count=0,
                        polar_valid_rates=0, polar_update_median_s=None, polar_update_max_s=None,
                        duration_difference_s=None, polar_failure=None)
        try:
            report = container.read(record, "polar")
            if report is None:
                raise ValueError("Selected Polar member is absent or ambiguous")
            t, raw = report
            good = np.isfinite(raw) & (raw > 0)
            gaps = np.diff(t)
            duration = float(t[-1] - t[0])
            metadata.update(polar_duration_s=duration, polar_report_count=len(raw), polar_valid_rates=int(good.sum()),
                            polar_update_median_s=float(np.median(gaps[gaps > 0])), polar_update_max_s=float(gaps.max()),
                            duration_difference_s=(metadata["mat_duration_s"] - duration)
                            if metadata["mat_duration_s"] is not None else None)
            if not good.any():
                raise ValueError("Independent chest export contains no finite positive rate")
            metadata["target_bpm"] = float(np.median(raw[good]))
        except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
            metadata["polar_failure"] = str(exc)


def run_readouts(data, features, checkpoint):
    models = {arm: cardiac_rate.CardiacRateReadout(np.asarray(stored["coefficients"]), True)
              for arm, stored in checkpoint["models"].items()}
    picked = {arm: checkpoint["models"][arm]["selected"]["eeg_feature"] for arm in ARMS}
    fusion_e = picked["fusion"]
    keys = [(row["subject"], row["ordinal"]) for row in data]
    donors, donor_rows = cardiac_transport.same_ordinal_donors(keys), []
    probability = np.full((len(data), len(cardiac_rate.BPM_GRID)), np.nan)
    for i, (row, evidence) in enumerate(zip(data, features, strict=True)):
        row["population_median"] = checkpoint["population_median_bpm"]
        for port in (*EEG_FEATURES, "optical"):
            row[f"physical_{port}"] = evidence[port].physical_bpm if available(evidence, port) else None
        eeg, optical = picked["eeg"], "optical"
        row["eeg"] = predict_with(models["eeg"], evidence[eeg].pooled, None) if available(evidence, eeg) else None
        row["optical"] = predict_with(models["optical"], None, evidence[optical].pooled) if available(evidence, optical) else None
        row["fusion"], row["physical_fusion"] = None, None
        if not (available(evidence, fusion_e) and available(evidence, optical)):
            continue
        e, o = evidence[fusion_e].pooled, evidence[optical].pooled
        row["fusion"] = predict_with(models["fusion"], e, o)
        row["physical_fusion"] = cardiac_rate.consensus_rate(e, o)
        probability[i] = models["fusion"].predict_proba([e], [o])[0]
        for j in donors[i]:
            replay = features[j]
            for label, donor_eeg, donor_optical in (("eeg", True, False), ("optical", False, True), ("both", True, True)):
                if (donor_eeg and not available(replay, fusion_e)) or (donor_optical and not available(replay, optical)):
                    continue
                swap_e = replay[fusion_e].pooled if donor_eeg else e
                swap_o = replay[optical].pooled if donor_optical else o
                donor_rows.append(dict(recipient=i, donor=j, exchanged=label,
                                       estimate_bpm=predict_with(models["fusion"], swap_e, swap_o)))
    return donor_rows, probability


def absolute_error_stats(values, people):
    table = pd.DataFrame(dict(error=values, person=people)).dropna()
    if table.empty:
        return dict(records=0, people=0, estimate_bpm=None, ci95_bpm=None)
    by_person = table.groupby("person")["error"].mean().to_numpy()
    draws = np.random.default_rng(SEED).integers(0, len(by_person), size=(N_BOOTSTRAP, len(by_person)))
    interval = np.quantile(by_person[draws].mean(axis=1), [.025, .975])
    return dict(records=len(table), people=len(by_person), estimate_bpm=float(by_person.mean()),
                ci95_bpm=interval.tolist())


def score_statistics(frame, donor_rows):
    arms = ("population_median", "physical_eeg_voltage", "physical_eeg_energy", "physical_optical",
            "physical_fusion", "eeg", "optical", "fusion")
    truth = frame.target_bpm
    # Hold exactly the common fusion support for the reported primary table.
    complete = frame[[*arms, "target_bpm"]].notna().all(axis=1)
    errors = {arm: (frame[arm] - truth).abs() for arm in arms}
    statistics = {arm: dict(common=absolute_error_stats(errors[arm][complete], frame.subject[complete]),
                            all_available=absolute_error_stats(errors[arm], frame.subject)) for arm in arms}
    paired = {arm: absolute_error_stats((errors[arm] - errors["fusion"])[complete], frame.subject[complete])
              for arm in arms if arm != "fusion"}
    donor_results = {}
    for mode in ("eeg", "optical", "both"):
        comparisons = [dict(item, error_bpm=abs(item["estimate_bpm"] - truth.iloc[item["recipient"]]))
                       for item in donor_rows if item["exchanged"] == mode and pd.notna(truth.iloc[item["recipient"]])]
        donor_frame = pd.DataFrame(comparisons)
        if donor_frame.empty:
            donor_results[mode] = dict(opportunities=0)
            continue
        averaged = donor_frame.groupby("recipient").error_bpm.mean()
        participants = frame.subject.iloc[averaged.index]
        actual = errors["fusion"].iloc[averaged.index]
        donor_results[mode] = dict(opportunities=len(donor_frame),
                                   true_mae=absolute_error_stats(actual, participants),
                                   donor_mae=absolute_error_stats(averaged, participants),
                                   donor_minus_true=absolute_error_stats(averaged - actual, participants))
    repeats = {}
    for arm in (*arms, "no_change"):
        key = "fusion" if arm == "no_change" else arm
        from_date = frame.pivot(index="subject", columns="ordinal", values=[key, "target_bpm"]).dropna()
        true_change = from_date["target_bpm"][2] - from_date["target_bpm"][1]
        prediction = 0 if arm == "no_change" else from_date[key][2] - from_date[key][1]
        repeats[arm] = absolute_error_stats(np.abs(prediction - true_change), from_date.index)
    return statistics, paired, donor_results, repeats


def render_figures(frame, views, probability, statistics, donors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ("population_median", "physical_optical", "physical_fusion", "eeg", "optical", "fusion")
    values = [statistics[name]["common"]["estimate_bpm"] for name in methods]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    readable = ("CMx median", "Optical physical", "Physical fusion", "EEG readout", "Optical readout", "Fusion readout")
    if all(value is not None for value in values):
        errorbars = np.asarray([statistics[name]["common"]["ci95_bpm"] for name in methods]).T
        axes[0].barh(readable, values, xerr=np.abs(errorbars - np.asarray(values)))
    axes[0].set_xlabel("Participant-averaged absolute error (bpm)")
    axes[0].invert_yaxis()
    for exchange, result in donors.items():
        if result["opportunities"]:
            estimate = result["donor_minus_true"]["estimate_bpm"]
            bounds = np.asarray(result["donor_minus_true"]["ci95_bpm"])
            axes[1].errorbar(estimate, exchange, xerr=np.abs(bounds - estimate)[:, None], fmt="o")
    axes[1].axvline(0, color="0.4", lw=1)
    axes[1].set_xlabel("Displaced minus true fusion absolute error (bpm)")
    fig.savefig(OUT / "aggregate_error_public.png", dpi=200)
    plt.close(fig)

    candidates = [i for i in range(len(frame)) if views[i] is not None and np.isfinite(probability[i]).all()
                  and pd.notna(frame.target_bpm.iloc[i])]
    if not candidates:
        return []
    seeded = int(np.random.default_rng(SEED).choice(candidates))
    hardest = max(candidates, key=lambda i: abs(frame.fusion.iloc[i] - frame.target_bpm.iloc[i]))
    examples = [(label, i) for label, i in (("Fixed", candidates[0]), ("Seeded", seeded), ("Highest error", hardest))]
    fig, grid = plt.subplots(len(examples), 3, figsize=(12, 2.6 * len(examples)), constrained_layout=True)
    for (label, i), (left, mid, right) in zip(examples, grid, strict=True):
        t, eeg, optical = views[i]
        left.plot(t, eeg, lw=.7)
        left.set_ylabel(label)
        mid.plot(t, optical, lw=.7, color="#20836b")
        right.plot(cardiac_rate.BPM_GRID, probability[i], lw=1, color="#315b85")
        right.axvline(frame.target_bpm.iloc[i], color="#aa5135", lw=1, label="Whole-file Polar")
        right.axvline(frame.fusion.iloc[i], color="#315b85", ls="--", lw=1, label="Model median")
    grid[0, 0].set_title("Released scalp trace, first lead")
    grid[0, 1].set_title("Released optical trace, first channel")
    grid[0, 2].set_title("Frozen candidate probabilities")
    grid[0, 2].legend(loc="upper right", fontsize=7)
    for ax in grid[-1, :2]:
        ax.set_xlabel("Elapsed seconds within the fixed MAT view")
    grid[-1, 2].set_xlabel("Whole-record candidate rate (bpm)")
    fig.savefig(OUT / "fixed_random_hard_cases_local.png", dpi=200)
    plt.close(fig)
    return [dict(selection=label, record_row=i) for label, i in examples]


def describe_available(frame, column):
    values = frame[column].dropna()
    if values.empty:
        return dict(count=0, min=None, median=None, max=None)
    return dict(count=len(values), min=float(values.min()), median=float(values.median()), max=float(values.max()))


def run():
    cfg = registered_config()
    with owner_lock(OUT):
        output_path = OUT / "summary_public.json"
        if output_path.exists():
            raise ValueError("This registered Zenodo transport evidence is already completed")
        _, planned = zenodo.selection_receipt(ROOT)
        selection_path = OUT / "selection_local.json"
        if selection_path.exists():
            if json.loads(selection_path.read_text()) != planned:
                raise ValueError("Retained selection differs from the preread selection policy")
        else:
            atomic_json(selection_path, planned)
        print("Source and external site selection recorded; no external member read", flush=True)
        checkpoint_path = OUT / "source_checkpoint_local.json"
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text())
            if (checkpoint["feature_sha256"] != file_sha256(cardiac_transport.__file__)
                    or checkpoint["source_label_sha256"] != file_sha256(SOURCE_LABEL_FILE)):
                raise ValueError("Source checkpoint has incompatible feature or ECG reference identity")
        else:
            checkpoint = source_checkpoint(cfg, selection_path)
            atomic_json(checkpoint_path, checkpoint)
        print(f"Frozen source checkpoint from {checkpoint['source_records']} records, {checkpoint['source_people']} people", flush=True)
        entries = zenodo.SelectedTransportFiles(ROOT, checkpoint, planned)
        records, features, views = score_external_inputs(entries)
        replays, probability = run_readouts(records, features, checkpoint)
        attach_references(entries, records)
        rows = pd.DataFrame(records)
        rows.to_csv(OUT / "record_predictions_local.csv", index=False)
        pd.DataFrame(replays).to_csv(OUT / "donor_predictions_local.csv", index=False)
        stats, paired, donors, repeats = score_statistics(rows, replays)
        cases = render_figures(rows, views, probability, stats, donors)
        atomic_json(OUT / "plot_selection_local.json", cases)
        scored_people = rows.loc[rows.target_bpm.notna(), "subject"].nunique()
        atomic_json(output_path, dict(
            status="completed", experiment_id=zenodo.EXPERIMENT, source_checkpoint_sha256=file_sha256(checkpoint_path),
            external_selection_sha256=file_sha256(selection_path), contract_sha256=file_sha256(ROOT / zenodo.CONFIG),
            source_training_records=checkpoint["source_records"], source_training_people=checkpoint["source_people"],
            external_planned_records=len(rows), external_planned_people=rows.subject.nunique(),
            external_reference_records=int(rows.target_bpm.notna().sum()), external_reference_people=int(scored_people),
            mat_decode_failures=int(rows.mat_failure.notna().sum()), polar_decode_failures=int(rows.polar_failure.notna().sum()),
            source_models={key: value["selected"] for key, value in checkpoint["models"].items()},
            error_by_arm=stats, paired_comparator_minus_fusion=paired, matched_donor=donors, between_dates=repeats,
            instrument_spans={name: describe_available(rows, name) for name in (
                "mat_duration_s", "polar_duration_s", "duration_difference_s", "polar_update_median_s", "polar_update_max_s")},
            interpretation="Named-record prediction of a chest device's whole-file reported median rate on independent instrument intervals."))
        print(f"Terminal external score with {stats['fusion']['common']['records']} common files and {stats['fusion']['common']['people']} people", flush=True)


if __name__ == "__main__":
    run()
