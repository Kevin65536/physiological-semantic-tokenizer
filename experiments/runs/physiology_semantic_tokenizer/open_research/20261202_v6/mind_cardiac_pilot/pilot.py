"""Inspect cardiac-rate support in the single registered MIND technical record."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, detrend, find_peaks, periodogram, sosfiltfilt

from src.data.mind_mi2d import load_mind_vendor_pilot_record
from src.utils.io import file_sha256


ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
BAND = (0.5, 2.5)
WINDOWS_S = (20, 30, 40)
EDGE_S = .5


def independent_ecg_labels(values, rate):
    data = mne.io.RawArray((values * 1.e-6)[None], mne.create_info(["EKG"], rate, "ecg"), verbose="ERROR")
    events = mne.preprocessing.find_ecg_events(data, ch_name="EKG", l_freq=5, h_freq=35, verbose="ERROR")[0][:, 0]
    qrs = sosfiltfilt(butter(3, [8, 24], fs=rate, btype="bandpass", output="sos"), values)
    energy = uniform_filter1d(qrs ** 2, max(3, round(.065 * rate)))
    med, high = np.quantile(energy, [.5, .95])
    centers, _ = find_peaks(energy, distance=round(.3 * rate), prominence=.20 * (high - med))
    half = round(.055 * rate)
    centers = centers[(centers >= half) & (centers < len(qrs) - half)]
    peaks = np.array([k - half + np.abs(qrs[k-half:k+half+1]).argmax() for k in centers])
    return events, peaks, qrs


def greedy_matches(a, b, tolerance):
    i, j, matched = 0, 0, []
    while i < len(a) and j < len(b):
        error = b[j] - a[i]
        if abs(error) <= tolerance:
            matched.append(error)
            i, j = i + 1, j + 1
        elif error < 0:
            j += 1
        else:
            i += 1
    return np.array(matched, dtype=int)


def cardiac_spectrum(values, rate):
    bins, power = periodogram(detrend(values, axis=0), window="hann", fs=rate, axis=0)
    chosen = (bins >= BAND[0]) & (bins <= BAND[1])
    power = power[chosen]
    normalized = power / np.maximum(power.sum(axis=0), np.finfo(float).tiny)
    return bins[chosen], normalized


def spectrum_overview(bins, power):
    trace = np.median(power.reshape(len(bins), -1), axis=1)
    return trace, float(bins[np.argmax(trace)])


def pilot():
    record = load_mind_vendor_pilot_record(ROOT, timing_bound_s=.15)
    if (record.subject, record.run, record.split) != ("sub-01", "run-01", "train"):
        raise ValueError("wrong MIND technical record")
    scalp = record.eeg
    optical = record.fnirs
    aux = record.auxiliary
    eeg_rate = int(scalp.sample_rate_hz)
    optical_rate = float(1 / np.median(np.diff(optical.timestamps_s)))
    ekg = np.asarray(aux["values"][:, aux["names"].index("EKG")], dtype=float)
    if tuple(aux["names"]) != ("HEO", "VEO", "EKG", "EMG") or not np.isfinite(ekg).all():
        raise ValueError("the verified native EKG lead is required")
    eeg_mark = record.events.eeg_onset_s.to_numpy()
    opt_mark = record.events.fnirs_onset_s.to_numpy()
    if len(eeg_mark) != 40 or not record.events.timing_valid.all():
        raise ValueError("missing independently verified native paired marker support")
    slope, shift = np.polyfit(eeg_mark, opt_mark, 1)
    residual = opt_mark - (slope * eeg_mark + shift)
    raw_abs = optical.absorbance
    optical_samples_valid = np.broadcast_to(optical.valid_mask.all(axis=-1), raw_abs.shape[:2])
    optical_pairs = np.asarray(optical.geometry["pair_valid"], dtype=bool)
    ecg_a, ecg_b, qrs = independent_ecg_labels(ekg, eeg_rate)
    agreement = greedy_matches(ecg_a, ecg_b, round(.06 * eeg_rate))
    window_studies = {}
    first_common = float(eeg_mark[0])
    last_common = float(eeg_mark[-1])
    for seconds in WINDOWS_S:
        counts = []
        eeg_ok, optical_ok, ecg_ok = [], [], []
        starts = np.arange(np.ceil(first_common), last_common - seconds, seconds)
        for start in starts:
            e0, e1 = np.rint(np.array([start, start + seconds]) * eeg_rate).astype(int)
            core0, core1 = np.rint(np.array([start + EDGE_S, start + seconds - EDGE_S]) * eeg_rate).astype(int)
            o0, o1 = np.searchsorted(optical.timestamps_s, slope * np.array([start, start + seconds]) + shift)
            a = ecg_a[(ecg_a >= core0) & (ecg_a < core1)]
            b = ecg_b[(ecg_b >= core0) & (ecg_b < core1)]
            counts.append(len(a))
            nboth = len(greedy_matches(a, b, round(.06 * eeg_rate)))
            ecg_ok.append(bool(len(a) and len(b) and nboth / max(len(a), len(b)) >= .9))
            eeg_ok.append(int(record.eeg_valid_mask[e0:e1].all(axis=0).sum()))
            supported = optical_pairs & optical_samples_valid[o0:o1].all(0)
            nonflat = np.ptp(raw_abs[o0:o1], axis=0).min(1) > 0
            optical_ok.append(int((supported & nonflat).sum()))
        window_studies[str(seconds)] = dict(
            planned_windows=len(starts), ecg_detector_agreement_ge_90pct=int(sum(ecg_ok)),
            all_supported_windows=int(np.count_nonzero(np.asarray(ecg_ok) & (np.asarray(eeg_ok) > 0)
                                                         & (np.asarray(optical_ok) > 0))),
            ecg_beats_min_med_max=[float(x) for x in np.quantile(counts, [0, .5, 1])],
            scalp_channels_min=int(min(eeg_ok)), optical_triplets_min=int(min(optical_ok)),
        )

    start = int(np.ceil(first_common))
    seconds = 40
    e0, e1 = np.rint(np.array([start, start + seconds]) * eeg_rate).astype(int)
    o0, o1 = np.searchsorted(optical.timestamps_s, slope * np.array([start, start + seconds]) + shift)
    e_valid = record.eeg_valid_mask[e0:e1].all(0)
    o_valid = optical_pairs & optical_samples_valid[o0:o1].all(0) & (np.ptp(raw_abs[o0:o1], axis=0).min(1) > 0)
    f_e, p_e = cardiac_spectrum(np.asarray(scalp.values[e0:e1, e_valid], dtype=float), eeg_rate)
    f_o, p_o = cardiac_spectrum(raw_abs[o0:o1, o_valid], optical_rate)
    s_e, peak_e = spectrum_overview(f_e, p_e)
    s_o, peak_o = spectrum_overview(f_o, p_o)
    a = ecg_a[(ecg_a > e0 + eeg_rate) & (ecg_a < e1 - eeg_rate)]
    time = np.arange(-round(.2 * eeg_rate), round(.3 * eeg_rate)) / eeg_rate
    wave = np.median(ekg[a[:, None] + np.rint(time * eeg_rate).astype(int)], axis=0)
    width = np.diff(a) / eeg_rate
    rr_bpm = float(60 / np.median(width))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.15))
    ax[0].plot(time, wave, color="#35666d")
    ax[0].set(xlabel="Time from detected R peak (s)", ylabel="Median ECG (uV)", title="Reference lead")
    ax[0].axvline(0, color=".5", lw=.75)
    ax[1].plot(f_e, s_e, color="#455c84")
    ax[1].axvline(rr_bpm / 60, color="#963d2f", linestyle="--", lw=1.0, label="ECG frequency")
    ax[1].set(xlabel="Frequency (Hz)", ylabel="Median normalized spectral mass", title="Scalp EEG")
    ax[2].plot(f_o, s_o, color="#1b7a57")
    ax[2].axvline(rr_bpm / 60, color="#963d2f", linestyle="--", lw=1.0)
    ax[2].set(xlabel="Frequency (Hz)", ylabel="Median normalized spectral mass", title="Native optical absorbance")
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "spectral_support.png", dpi=220)
    plt.close(fig)
    beat_reference = dict(
        detector_mne_count=len(ecg_a), detector_qrs_energy_count=len(ecg_b),
        matched_within_60ms=len(agreement),
        median_abs_agreement_ms=float(np.median(np.abs(agreement)) * 1000 / eeg_rate),
        label_interbeat_s_iqr=[float(x) for x in np.quantile(np.diff(ecg_a) / eeg_rate, [.25, .5, .75])],
    )
    result = dict(
        status="completed", scope="single-record engineering inspection", native_record="sub-01/run-01",
        scalp_channels=len(scalp.channel_names), eeg_rate_hz=eeg_rate, eeg_samples=len(scalp.values),
        optical_native_samples=len(optical.timestamps_s), median_optical_rate_hz=optical_rate,
        vendor_nominal_optical_rate_hz=47.62,
        optical_channels=raw_abs.shape[1], geometry_qualified_optical_pairs=int(optical_pairs.sum()),
        clock=dict(anchor_count=len(eeg_mark), relative_slope=slope, relative_intercept_s=shift,
                   max_abs_marker_residual_s=float(np.max(np.abs(residual))),
                   support_inside_bracketing_pulses=True, hardware_or_transit_delay_identified=False),
        beat_reference=beat_reference, window_studies_s=window_studies,
        spectral_example=dict(window_seconds=seconds, earliest_supported_window=True, measured_bpm=rr_bpm,
                              scalp_aggregate_peak_hz=peak_e, optical_aggregate_peak_hz=peak_o,
                              scalp_channels=int(e_valid.sum()), optical_pairs=int(o_valid.sum())),
        engineering_only=True, formal_models_fitted=False, performance_scored=False,
        source_provenance=record.provenance, source_contract_sha256=file_sha256(ROOT / "experiments/configs/physiology_semantic_tokenizer/open_research_v6.yaml"),
        pilot_sha256=file_sha256(__file__),
    )
    # Preserve the finite method and count summary without paths or occurrence-level outputs.
    result["source_provenance"] = {k: v for k, v in record.provenance.items()
                                  if k not in {"assets", "record", "source_paths"} and "path" not in k}
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")


if __name__ == "__main__":
    pilot()
