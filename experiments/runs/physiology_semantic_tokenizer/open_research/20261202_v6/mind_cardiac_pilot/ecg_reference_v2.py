"""Recheck the ECG independently in the same technical record."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from src.data.mind_cardiac import (WINDOW_SECONDS, detect_ecg_peaks, make_ecg_label, match_beat_indices,
                                  notch_mains, plan_cardiac_windows)
from src.data.mind_mi2d import load_mind_vendor_pilot_record
from src.utils.io import file_sha256


ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
record = load_mind_vendor_pilot_record(ROOT, timing_bound_s=.15)
assert (record.subject, record.run, record.split) == ("sub-01", "run-01", "train")
channels = record.auxiliary
index = channels["names"].index("EKG")
assert channels["units"][index] == "uV"
signal = channels["values"][:, index].astype(float)
fs = record.eeg.sample_rate_hz
filtered = notch_mains(signal, fs)
coef = butter(6, [.5, 35], fs=fs, btype="bandpass", output="sos")
shape = sosfiltfilt(coef, filtered)
windows = list(plan_cardiac_windows(record.events, len(signal), fs, record.fnirs.timestamps_s))
sample_window = [windows[i] for i in np.linspace(0, len(windows)-1, num=6, dtype=int)]
fig, ax = plt.subplots(len(sample_window), 2, figsize=(11, 1.55*len(sample_window)), sharex="col")
for i, window in enumerate(sample_window):
    start = window.eeg.start + int(10*fs)
    stop = start + int(4*fs)
    t = np.arange(stop-start) / fs
    trace = signal[start:stop]
    ax[i, 0].plot(t, trace - np.median(trace), color="#42608a", lw=.8)
    ax[i, 1].plot(t, shape[start:stop], color="#1b7859", lw=.8)
    ax[i, 0].set_ylabel(f"Half {window.half}, W{window.window_index+1}\nuV")
    ax[i, 1].set_ylabel("uV")
ax[0, 0].set_title("Native ECG centered within view")
ax[0, 1].set_title("ECG after fixed 50 Hz rejection and display bandpass")
for a in ax[-1]:
    a.set_xlabel("Time within fixed inspection interval (s)")
fig.tight_layout()
fig.savefig(OUT / "reference_waveforms_v2.png",dpi=200)
plt.close(fig)


def band_rms(x, band):
    freq, power = welch(x, fs=fs, nperseg=int(16*fs))
    ix = (freq >= band[0]) & (freq <= band[1])
    return float(np.sqrt(power[ix].sum() * (freq[1] - freq[0])))


relations = {}
qrs = butter(3, [8, 24], fs=fs, btype="bandpass", output="sos")
lead_qrs = sosfiltfilt(qrs, filtered)
for i, name in enumerate(channels["names"]):
    if name == "EKG":
        continue
    other = channels["values"][:, i]
    other_qrs = sosfiltfilt(qrs, notch_mains(other, fs))
    relations[name] = dict(exact_duplicate=bool(np.array_equal(signal, other)),
                           r_raw=float(np.corrcoef(signal, other)[0,1]),
                           r_qrs_band=float(np.corrcoef(lead_qrs, other_qrs)[0,1]))

peaks = detect_ecg_peaks(signal, fs)
matched = match_beat_indices(peaks.mne, peaks.energy, round(.06*fs))
err = peaks.mne[matched[:,0]] - peaks.energy[matched[:,1]]
window_audit = []
for window in windows:
    label = make_ecg_label(peaks, window.eeg, fs, clock_valid=window.clock_valid)
    n = max(label.mne_count, label.energy_count)
    window_audit.append(dict(half=window.half, window_index=window.window_index, status=label.status,
                             mne_count=label.mne_count, energy_count=label.energy_count,
                             matched_count=label.matched_count, clean_rr_count=label.clean_interval_count,
                             match_fraction=label.matched_count/n if n else None))

fate = {}
for window in window_audit:
    fate[window["status"]] = fate.get(window["status"], 0) + 1
scope = dict(
    status="completed", technical_scope="sole original training pilot; no fitting or endpoint scoring",
    window_seconds=WINDOW_SECONDS, fixed_print_intervals=[(win.half,win.window_index) for win in sample_window],
    detector_wall_thresholds=dict(line_notch_hz=50, tolerance_ms=60, agreement_fraction=.90),
    reference_lead=dict(name=channels["names"][index], number_within_aux=index+1, unit=channels["units"][index],
                        reference_relations=relations, raw_bands_rms_uv={f"{a:g}-{b:g}":band_rms(signal, (a,b))
                                                                          for a,b in ((.5,2.5),(8,24),(45,55))},
                        notch_45_55_rms_uv=band_rms(filtered,(45,55))),
    mne_detected_count=len(peaks.mne), derivative_energy_detected_count=len(peaks.energy),
    matched_at_60ms=len(matched), median_abs_matched_delta_ms=float(np.median(np.abs(err)) * 1e3 / fs),
    planned_windows=len(windows), window_status_counts=fate, window_audit=window_audit,
    prior_visual_and_numeric_evidence_sha256=file_sha256(OUT / "summary.json"),
    cardiac_label_source_sha256=file_sha256(ROOT / "src/data/mind_cardiac.py"),
    syntax_and_scope_sha256=file_sha256(__file__),
)
(OUT / "ecg_reference_v2.json").write_text(json.dumps(scope, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
