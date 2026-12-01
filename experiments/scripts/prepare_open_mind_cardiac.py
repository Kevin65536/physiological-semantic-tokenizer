"""Prepare native MIND cardiac-rate windows and separate ECG labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data import mind_cardiac, mind_mi2d
from src.foundation import cardiac_rate
from src.utils.io import file_sha256, save_npz_atomic


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_mind_cardiac_rate_v1.yaml"
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v6/mind_cardiac_rate_v1"
SCREEN_CONFIG = CONFIG.with_name("open_mind_cardiac_reference_screen_v1.yaml")
SCREEN_OUT = OUT.with_name("mind_cardiac_reference_screen_v1")
PILOT_REFERENCE = OUT.with_name("mind_cardiac_pilot") / "ecg_reference_v2.json"
SOURCE_ROOT = ROOT / "data/MIND_sciencedb34326_v4"
MANIFEST = SOURCE_ROOT / "source_manifest_v5_1.json"
MODALITIES = ("eeg", "optical", "eeg_car")
KEYS = tuple(f"{m}_{f}" for m in MODALITIES for f in ("scores", "quality", "available"))


def source_plan():
    cfg = yaml.safe_load(CONFIG.read_text())
    source_contract = ROOT / mind_mi2d.VENDOR_SOURCE_CONTRACT
    source = yaml.safe_load(source_contract.read_text())
    prior = yaml.safe_load((ROOT / mind_mi2d.SOURCE_CONTRACT).read_text())
    manifest = json.loads(MANIFEST.read_text())
    scope = source.get("scope", prior["scope"])
    expected = {(f"sub-{i:02d}", r, split) for split, people in scope["source_people"].items()
                for i in people for r in scope["source_runs"][split]}
    records = {(x["subject"], x["run"], x["split"]) for x in manifest["records"]}
    if (cfg["experiment_id"] != "TK-OPEN-MIND-CARDIAC-RATE-v1"
            or cfg["source_contract"] != source_contract.name or (ROOT / cfg["output"]).resolve() != OUT
            or manifest["schema"] != mind_mi2d.VENDOR_SCHEMA or manifest["status"] != "completed"
            or manifest["phase"] != "complete_native" or manifest["scope"] != scope
            or manifest["source_contract_sha256"] != file_sha256(source_contract)
            or file_sha256(MANIFEST) != cfg["source_manifest_sha256"]
            or records != expected or len(manifest["records"]) != len(expected)):
        raise ValueError("MIND cardiac preparation source contract, native receipt, or cohort mismatch")
    identity = dict(
        contract_sha256=file_sha256(CONFIG), source_manifest_sha256=cfg["source_manifest_sha256"],
        vendor_adapter_sha256=file_sha256(mind_mi2d.__file__),
        window_and_ecg_sha256=file_sha256(mind_cardiac.__file__),
        waveform_feature_sha256=file_sha256(cardiac_rate.__file__),
        preparation_sha256=file_sha256(__file__),
    )
    order = {"train": 0, "validation": 1}
    return sorted(records, key=lambda rec: (order[rec[2]], rec[0], rec[1])), identity


def native_evidence(record, window):
    """Create predictor features using only the two permitted native waveforms."""
    e = record.eeg
    t = record.fnirs.timestamps_s
    optical_rate = float(1 / np.median(np.diff(t)))
    absorbance = record.fnirs.absorbance[window.optical]
    optical_mask = (record.fnirs.valid_mask[window.optical].all(axis=-1)[..., None]
                    & record.fnirs.geometry["pair_valid"][None, :, None]
                    & np.isfinite(absorbance))
    eeg_mask = record.eeg_valid_mask[window.eeg]
    scalp = e.values[window.eeg]
    return (
        cardiac_rate.eeg_rate_evidence(scalp, e.sample_rate_hz, valid=eeg_mask),
        cardiac_rate.optical_rate_evidence(absorbance, optical_rate, valid=optical_mask),
        cardiac_rate.eeg_rate_evidence(scalp, e.sample_rate_hz, valid=eeg_mask, remove_common=True),
    )


def reference_peaks(record):
    lead = record.auxiliary
    if lead is None or "EKG" not in lead["names"]:
        return None, "missing_ecg_lead"
    slot = lead["names"].index("EKG")
    if lead["units"][slot] not in ("uV", "µV", "μV") or lead["sample_rate_hz"] != record.eeg.sample_rate_hz:
        return None, "unsupported_ecg_coordinate"
    values = lead["values"][:, slot]
    if len(values) != len(record.eeg.values) or not np.isfinite(values).all() or np.ptp(values) == 0:
        return None, "nonfinite_flat_or_misaligned_ecg"
    try:
        return mind_cardiac.detect_ecg_peaks(values, record.eeg.sample_rate_hz), None
    except (RuntimeError, ValueError):
        return None, "ecg_detection_error"


def window_row(record_key, window, peaks, reason, sample_rate_hz, evidence):
    subject, run, split = record_key
    if peaks is None:
        label = mind_cardiac.ECGLabel(np.nan, np.nan, np.nan, 0, 0, 0, 0, reason)
    else:
        label = mind_cardiac.make_ecg_label(peaks, window.eeg, sample_rate_hz, clock_valid=window.clock_valid)
    row = dict(subject=subject, run=run, half=window.half, window_index=window.window_index, split=split,
               ecg_valid=label.status == "supported", native_clock_valid=window.clock_valid)
    data = asdict(label)
    row.update(target_bpm=data.pop("bpm"), ecg_status=data.pop("status"), **data)
    for name, ev in zip(MODALITIES, evidence, strict=True):
        row[f"{name}_available"] = bool(ev.available)
        row[f"{name}_status"] = "available" if ev.available else "insufficient_native_feature_support"
    return row


def prepare_record(record_key):
    subject, run, split = record_key
    base = dict(subject=subject, run=run, split=split, retained_windows=0)
    try:
        record = mind_mi2d.load_mind_vendor_record(ROOT, subject, run, split=split, timing_bound_s=.15)
        windows = list(mind_cardiac.plan_cardiac_windows(
            record.events, len(record.eeg.values), record.eeg.sample_rate_hz, record.fnirs.timestamps_s
        ))
    except ValueError as exc:
        # Integrity failures affect the dataset rather than a participant's score.
        if "checksum" in str(exc) or "receipt" in str(exc):
            raise
        return dict(base, record_status="unsupported_native_record", record_error=str(exc)), [], {}
    evidence = {key: [] for key in KEYS}
    peaks, reason = reference_peaks(record)
    rows = []
    for window in windows:
        observed = native_evidence(record, window)
        rows.append(window_row(record_key, window, peaks, reason, record.eeg.sample_rate_hz, observed))
        for name, view in zip(MODALITIES, observed, strict=True):
            evidence[f"{name}_scores"].append(view.scores)
            evidence[f"{name}_quality"].append(view.quality)
            evidence[f"{name}_available"].append(view.available)
    return dict(base, record_status="prepared", record_error="", retained_windows=len(rows)), rows, evidence


def write_table(path, table):
    temporary = path.with_suffix(".pending")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def save_preparation(results, identity):
    records, windows, features = [], [], {key: [] for key in KEYS}
    for record, rows, batch in results:
        records.append(record)
        windows.extend(rows)
        for key, values in batch.items():
            features[key].extend(values)
    for key, values in features.items():
        if len(values) != len(windows):
            raise ValueError("MIND cardiac window/feature evidence row mismatch")
    shapes = {
        "scores": (len(cardiac_rate.BPM_GRID), len(cardiac_rate.SCORE_NAMES)),
        "quality": (len(cardiac_rate.QUALITY_NAMES),),
        "available": (),
    }
    arrays = {}
    for name, values in features.items():
        kind = name.rsplit("_", 1)[1]
        arrays[name] = np.asarray(values, dtype=bool if kind == "available" else np.float32).reshape(
            len(windows), *shapes[kind]
        )
    tables = {"windows_local.csv": pd.DataFrame(windows), "records_local.csv": pd.DataFrame(records)}
    tables["windows_local.csv"].index.name = "feature_row"
    tables["windows_local.csv"].reset_index(inplace=True)
    for name, table in tables.items():
        write_table(OUT / name, table)
    save_npz_atomic(OUT / "prepared.npz", bpm_grid=cardiac_rate.BPM_GRID, **arrays)
    files = {name: file_sha256(OUT / name) for name in ("prepared.npz", *tables)}
    atomic_json(OUT / "prepared_receipt.json", dict(
        status="completed", identity=identity, files=files, work_unit="registered native run",
        records=len(records), prepared_records=sum(r["record_status"] == "prepared" for r in records),
        planned_windows=len(windows), ecg_qualified_windows=sum(w["ecg_valid"] for w in windows),
        grid_hz_name="bpm_grid", score_names=list(cardiac_rate.SCORE_NAMES),
        quality_names=list(cardiac_rate.QUALITY_NAMES), modalities=list(MODALITIES),
    ))


def inspect_reference(subject):
    """Apply the frozen ECG recipe on one explicitly screened training record."""
    run = "run-01"
    try:
        record = mind_mi2d.load_mind_vendor_record(ROOT, subject, run, split="train", timing_bound_s=.15)
        fs = record.eeg.sample_rate_hz
        windows = list(mind_cardiac.plan_cardiac_windows(record.events, len(record.eeg.values), fs,
                                                        record.fnirs.timestamps_s))
    except ValueError as exc:
        if "checksum" in str(exc) or "receipt" in str(exc):
            raise
        return dict(subject=subject, run=run, status="unsupported_native_record", reason=str(exc),
                    planned_windows=0, supported_windows=0, window_audit=[])
    peaks, reason = reference_peaks(record)
    rows, counts = [], {}
    for window in windows:
        if peaks is None:
            label = mind_cardiac.ECGLabel(np.nan, np.nan, np.nan, 0, 0, 0, 0, reason)
        else:
            label = mind_cardiac.make_ecg_label(peaks, window.eeg, fs, clock_valid=window.clock_valid)
        total = max(label.mne_count, label.energy_count)
        row = dict(half=window.half, window_index=window.window_index, status=label.status,
                   mne_count=label.mne_count, energy_count=label.energy_count,
                   matched_count=label.matched_count, clean_rr_count=label.clean_interval_count,
                   match_fraction=label.matched_count / total if total else None)
        rows.append(row)
        counts[label.status] = counts.get(label.status, 0) + 1
    plotted = []
    if peaks is not None:
        lead = record.auxiliary
        values = lead["values"][:, lead["names"].index("EKG")]
        plotted = plot_reference_views(subject, windows, values, fs, peaks)
    global_agreement = {}
    if peaks is not None:
        pairs = mind_cardiac.match_beat_indices(peaks.mne, peaks.energy,
                                               round(mind_cardiac.ECG_MATCH_SECONDS * fs))
        global_agreement = dict(detected_mne=len(peaks.mne), detected_energy=len(peaks.energy),
                                matched=len(pairs),
                                match_fraction=len(pairs) / max(len(peaks.mne), len(peaks.energy), 1))
    return dict(subject=subject, run=run, status="completed", planned_windows=len(windows),
                supported_windows=counts.get("supported", 0), window_status_counts=counts,
                fixed_view_windows=plotted, reference_detector_agreement=global_agreement, window_audit=rows)


def plot_reference_views(subject, windows, ecg, fs, peaks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import butter, sosfiltfilt

    selected = [windows[i] for i in np.linspace(0, len(windows) - 1, num=6, dtype=int)]
    coeff = butter(6, [.5, 35], fs=fs, btype="bandpass", output="sos")
    filtered = sosfiltfilt(coeff, mind_cardiac.notch_mains(ecg, fs))
    fig, axes = plt.subplots(len(selected), 2, figsize=(11, 1.65 * len(selected)),
                             sharex="col", squeeze=False)
    for row, window in zip(axes, selected, strict=True):
        start = window.eeg.start + round(10 * fs)
        stop = start + round(4 * fs)
        time = np.arange(stop - start) / fs
        raw = ecg[start:stop]
        row[0].plot(time, raw - np.median(raw), color="#45618a", lw=.75)
        row[1].plot(time, filtered[start:stop], color="#1b7859", lw=.75)
        row[0].set_ylabel(f"H{window.half}, W{window.window_index+1}\nµV")
        row[1].set_ylabel("µV")
        for detects, ax, color in ((peaks.mne, row[0], "#942f23"), (peaks.energy, row[1], "#9b692e")):
            for pulse in detects[(detects >= start) & (detects < stop)]:
                ax.axvline((pulse - start) / fs, color=color, alpha=.45, lw=.8)
    axes[0, 0].set_title("Raw lead, MNE candidate marks")
    axes[0, 1].set_title("50 Hz notch with display bandpass, derivative-energy marks")
    for ax in axes[-1]:
        ax.set_xlabel("Time within fixed four-second view (s)")
    fig.tight_layout()
    fig.savefig(SCREEN_OUT / f"{subject}_ecg_views_local.png", dpi=200)
    plt.close(fig)
    return [[w.half, w.window_index] for w in selected]


def reference_screen(plan, identity, workers):
    cfg = yaml.safe_load(SCREEN_CONFIG.read_text())
    training_people = sorted({person for person, _, split in plan if split == "train"})
    expected = ["sub-01", "sub-17", "sub-23", "sub-28"]
    if (cfg["experiment_id"] != "TK-OPEN-MIND-CARDIAC-REFERENCE-SCREEN-v1"
            or cfg["parent"] != "open_research_v6.yaml" or (ROOT / cfg["output"]).resolve() != SCREEN_OUT
            or cfg["source_contract"] != "open_mind_source_v5_1.yaml"
            or cfg["source_manifest_sha256"] != identity["source_manifest_sha256"]
            or cfg["records"] != expected or training_people[::4] != expected or cfg["run"] != "run-01"
            or not all((person, "run-01", "train") in plan for person in expected)
            or file_sha256(PILOT_REFERENCE) != cfg["reuse_sub01_reference_sha256"]):
        raise ValueError("MIND technical reference screen differs from the four frozen training records")
    previous = json.loads(PILOT_REFERENCE.read_text())
    if previous["cardiac_label_source_sha256"] != file_sha256(mind_cardiac.__file__):
        raise ValueError("ECG detector source changed after the single-record pilot")
    screen_identity = dict(
        contract_sha256=file_sha256(SCREEN_CONFIG), source_manifest_sha256=identity["source_manifest_sha256"],
        window_and_ecg_sha256=previous["cardiac_label_source_sha256"],
        entrypoint_sha256=file_sha256(__file__), reused_pilot_sha256=cfg["reuse_sub01_reference_sha256"],
    )
    with owner_lock(SCREEN_OUT):
        receipt = SCREEN_OUT / "summary.json"
        if receipt.exists():
            if json.loads(receipt.read_text())["identity"] != screen_identity:
                raise ValueError("retained technical ECG screen identity changed")
            return
        reused = dict(
            subject=expected[0], run="run-01", status="reused_prior_technical_audit",
            planned_windows=previous["planned_windows"],
            supported_windows=previous["window_status_counts"].get("supported", 0),
            window_status_counts=previous["window_status_counts"], window_audit=previous["window_audit"],
            fixed_view_windows=previous["fixed_print_intervals"],
            reference_detector_agreement=dict(detected_mne=previous["mne_detected_count"],
                                              detected_energy=previous["derivative_energy_detected_count"],
                                              matched=previous["matched_at_60ms"]),
        )
        if workers == 1:
            observed = list(map(inspect_reference, expected[1:]))
        else:
            with ProcessPoolExecutor(min(workers, 3)) as executor:
                observed = list(executor.map(inspect_reference, expected[1:], chunksize=1))
        rows = [reused, *observed]
        windows = [dict(subject=r["subject"], run=r["run"], **window)
                   for r in rows for window in r["window_audit"]]
        write_table(SCREEN_OUT / "window_audit_local.csv", pd.DataFrame(windows))
        atomic_json(receipt, dict(
            status="completed", identity=screen_identity,
            planned_records=len(expected), new_records=len(observed),
            planned_windows=sum(r["planned_windows"] for r in rows),
            supported_windows=sum(r["supported_windows"] for r in rows),
            agreement_threshold=mind_cardiac.ECG_MIN_AGREEMENT,
            pair_tolerance_ms=1000 * mind_cardiac.ECG_MATCH_SECONDS,
            scope="training-only technical ECG reference quality",
            performance_scored=False,
            records=rows,
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "prepare", "reference-screen"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    plan, identity = source_plan()
    if args.command == "check":
        print(f"verified MIND cardiac source plan with {len(plan)} registered records")
        return
    if args.command == "reference-screen":
        reference_screen(plan, identity, args.workers)
        return
    with owner_lock(OUT):
        receipt_path = OUT / "prepared_receipt.json"
        if receipt_path.exists():
            prior = json.loads(receipt_path.read_text())
            if (prior["identity"] != identity or any(
                    file_sha256(OUT / name) != sha for name, sha in prior["files"].items())):
                raise ValueError("an existing MIND cardiac preparation has a different identity")
            return
        if args.workers == 1:
            save_preparation(map(prepare_record, plan), identity)
        else:
            with ProcessPoolExecutor(args.workers) as workers:
                save_preparation(workers.map(prepare_record, plan, chunksize=1), identity)


if __name__ == "__main__":
    main()
