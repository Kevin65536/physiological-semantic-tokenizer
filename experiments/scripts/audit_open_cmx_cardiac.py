"""Qualify the independent ECG in one registered CMx technical record."""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import asdict
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import yaml

from fetch_open_cmx import atomic_json, request
from run_dual_component_tokenizer import owner_lock
from src.data import cmx7_mm, cmx_cardiac, mind_cardiac
from src.data.registry import get_dataset_registration
from src.data.unified_physiology import load_cmx_record
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_cmx_cardiac_pilot_v1.yaml"
PILOT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v6/cmx_cardiac_pilot"
OUT = PILOT / "export_v2"
DATA = (ROOT / get_dataset_registration(cmx7_mm.DATASET).default_root).resolve()


def plan():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-CMX-CARDIAC-PILOT-v1"
            or cfg["predecessor_source"] != "open_cmx_source_v1.yaml"
            or (ROOT / cfg["root"]).resolve() != DATA or ROOT / cfg["output"] != PILOT
            or cfg["base_url"] != cmx7_mm.RELEASE_URL or cfg["release"]["license"] != "CC0"
            or cfg["release"]["version"] != "1.0.0"
            or tuple(row["path"] for row in cfg["assets"]) != cmx_cardiac.ASSET_PATHS):
        raise ValueError("CMx ECG request differs from the registered single-record pilot")
    return cfg, dict(contract_sha256=file_sha256(CONFIG), entrypoint_sha256=file_sha256(__file__),
                     ecg_reader_sha256=file_sha256(cmx_cardiac.__file__),
                     ecg_gate_sha256=file_sha256(mind_cardiac.__file__))


def acquire(asset):
    destination = DATA / asset["path"]
    if destination.resolve() != destination:
        raise ValueError("CMx ECG path redirects from its registered location")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)

        def save(response):
            content = response.read(asset["bytes"] + 1)
            if len(content) != asset["bytes"] or hashlib.sha256(content).hexdigest() != asset["sha256"]:
                raise ValueError(f"download differs from registered ECG identity: {asset['path']}")
            with NamedTemporaryFile(dir=destination.parent, prefix=".cmx-ecg-") as pending:
                pending.write(content)
                pending.flush()
                destination.hardlink_to(pending.name)

        request(asset["path"], save)
    cmx_cardiac.verify_asset(destination, asset)
    return dict(asset, url=cmx7_mm.RELEASE_URL + asset["path"])


def timing_summary(record, ecg):
    eeg, optical = record.eeg, record.fnirs
    step = float(np.median(np.diff(optical.timestamps_s)))
    events = record.events
    start, targets = events.iloc[0], events[events.trial_type == "target"]
    return dict(
        ecg_origin_s=ecg.start_s, ecg_end_exclusive_s=ecg.start_s + len(ecg.values_mv) / ecg.sample_rate_hz,
        eeg_origin_s=eeg.channel_identity["timestamp_origin_s"], eeg_samples=len(eeg.values),
        eeg_rate_hz=eeg.sample_rate_hz, eeg_end_exclusive_s=len(eeg.values) / eeg.sample_rate_hz,
        optical_origin_s=float(optical.timestamps_s[0]), optical_samples=len(optical.timestamps_s),
        optical_rate_hz=1 / step, optical_end_exclusive_s=float(optical.timestamps_s[-1]) + step,
        wavelengths_nm=list(cmx7_mm.WAVELENGTHS),
        published_start_cue_onset_s=float(start.onset),
        published_start_cue_end_s=float(start.onset + start.duration),
        published_target_count=len(targets),
        published_last_target_end_s=float((targets.onset + targets.duration).max()),
        eeg_optical_release_phase=record.provenance["timing"],
        optical_empty_native_stim=record.provenance["optical_empty_native_stim"],
        publisher_acquisition_sync="LabRecorder LSL/XDF per data descriptor",
        released_ecg_timing="BIDS StartTime and header sample frequency, ECG amplitude only",
        released_ecg_software="n/a in the ECG sidecar; no manufacturer timing or raw synchronized XDF in the authorized release files",
        verified_shared_hardware_clock=False, hardware_offset_s=None, hardware_drift_s_per_s=None,
    )


def plot_local_views(path, ecg, peaks, window_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import butter, sosfiltfilt

    rate, values = ecg.sample_rate_hz, ecg.values_mv
    selected = np.linspace(0, window_count - 1, num=min(6, window_count), dtype=int)
    fig, axes = plt.subplots(len(selected), 2, figsize=(11, len(selected) * 1.65), squeeze=False, sharex=True)
    band = butter(6, [.5, 35], fs=rate, btype="bandpass", output="sos")
    for index, (raw_ax, filtered_ax) in zip(selected, axes, strict=True):
        start = int(np.ceil((index * mind_cardiac.WINDOW_SECONDS + 10) * rate))
        stop = start + round(4 * rate)
        time = np.arange(stop - start) / rate
        waveform = values[start:stop]
        raw_ax.plot(time, waveform, lw=.75, color="#315d89")
        context = values[start - round(5 * rate):stop + round(5 * rate)]
        if np.isfinite(context).all() and np.ptp(context) > 0:
            filtered = sosfiltfilt(band, mind_cardiac.notch_mains(context, rate))
            filtered_ax.plot(time, filtered[round(5 * rate):round(5 * rate) + len(time)], lw=.75, color="#25785e")
        else:
            filtered_ax.text(.05, .85, "Insufficient finite nonconstant context", transform=filtered_ax.transAxes)
        raw_ax.set_ylabel(f"Window {index + 1}\nmV")
        filtered_ax.set_ylabel("mV")
        for ax, found in ((raw_ax, peaks.mne), (filtered_ax, peaks.energy)):
            for sample in found[(found >= start) & (found < stop)]:
                ax.axvline((sample - start) / rate, color="#9c5741", alpha=.5, lw=.7)
    axes[0, 0].set_title("Released ECG and amplitude detector")
    axes[0, 1].set_title("50 Hz notch, display bandpass and energy detector")
    for ax in axes[-1]:
        ax.set_xlabel("Time in four-second view (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return (selected + 1).tolist()


def run():
    cfg, identity = plan()
    with owner_lock(OUT):
        summary_path = OUT / "summary_public.json"
        if summary_path.is_file():
            raise RuntimeError("completed CMx ECG evidence is retained at its registered output path")
        with ThreadPoolExecutor(max_workers=2) as pool:
            receipt = list(pool.map(acquire, cfg["assets"]))
        record = load_cmx_record(ROOT, cmx_cardiac.SUBJECT, split="calibration", include_eeg=True)
        atomic_json(OUT / "source_receipt_local.json", dict(identity, release=cfg["release"], assets=receipt,
                    eeg_optical=record.provenance, subject=cmx_cardiac.SUBJECT, status="verified"))
        ecg = cmx_cardiac.load_ecg(DATA, cfg["assets"])
        timing = timing_summary(record, ecg)
        atomic_json(OUT / "timing_local.json", timing)
        print(f"Verified two ECG assets and three native record clocks. ECG samples {len(ecg.values_mv)}.", flush=True)
        peaks = cmx_cardiac.detector_peaks(ecg)
        rows = list(cmx_cardiac.audit_windows(ecg, peaks))
        pd.DataFrame(rows).to_csv(OUT / "ecg_windows_local.csv", index=False)
        selected = plot_local_views(OUT / "ecg_views_local.png", ecg, peaks, len(rows)) if rows else []
        missing = int(np.count_nonzero(~np.isfinite(ecg.values_mv)))
        full = mind_cardiac.make_ecg_label(peaks, slice(0, len(ecg.values_mv)), ecg.sample_rate_hz)
        full_label = asdict(full)
        if missing:
            full_label = dict(full_label, status="nonfinite_ecg_samples")
        for key in ("bpm", "mean_period_s", "median_period_s"):
            if full_label["status"] != "supported":
                full_label[key] = None
        statuses = Counter(row["status"] for row in rows)
        remainder = timing["ecg_end_exclusive_s"] - ecg.start_s - len(rows) * mind_cardiac.WINDOW_SECONDS
        summary = dict(
            status="completed", experiment_id=cfg["experiment_id"], identity=identity,
            report_revision=2, revision_note="Distinguish the start cue end from the last annotated target end.",
            records_audited=1, ecg_channels=1, ecg_unit="mV", ecg_device=ecg.device_description,
            ecg_header_rate_hz=ecg.sample_rate_hz, ecg_detector_rate_hz=cmx_cardiac.DETECTOR_RATE_HZ,
            ecg_samples=len(ecg.values_mv), ecg_nonfinite_samples=missing,
            ecg_zero_samples=int(np.count_nonzero(ecg.values_mv == 0)), ecg_omitted_tail_seconds=remainder,
            ecg_full_windows=len(rows), ecg_supported_windows=statuses.get("supported", 0),
            ecg_window_status_counts=dict(statuses), ecg_local_fixed_views=len(selected),
            ecg_whole_record=full_label, timing=timing,
            interpretation="Independent ECG quality only; the release does not verify beat or short-window alignment.",
        )
        atomic_json(summary_path, summary)
        print(f"ECG quality {statuses.get('supported', 0)}/{len(rows)} complete native windows, "
              f"{missing} nonfinite samples, whole recording {full_label['status']}.", flush=True)


if __name__ == "__main__":
    run()
