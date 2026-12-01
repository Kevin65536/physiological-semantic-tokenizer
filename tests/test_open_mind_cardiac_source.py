from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data.mind_cardiac import CardiacWindow, ECGPeaks, make_ecg_label, plan_cardiac_windows
from src.foundation import cardiac_rate


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import prepare_open_mind_cardiac as prep


def test_native_window_axes_are_reanchored_by_half_and_disjoint():
    eeg = np.r_[20. + np.arange(20) * 27, 720. + np.arange(20) * 27]
    optical = np.r_[28. + np.arange(20) * 27, 727. + np.arange(20) * 27]
    events = pd.DataFrame(dict(session=np.repeat([1, 2], 20), eeg_onset_s=eeg, fnirs_onset_s=optical,
                               timing_valid=True))
    optical_time = np.arange(61_000) * .021
    windows = list(plan_cardiac_windows(events, 1_280_000, 1000, optical_time))
    assert len(windows) == 34
    first, second = windows[0], windows[17]
    assert first.eeg == slice(20_000, 50_000) and second.eeg == slice(720_000, 750_000)
    for win, anchor in ((first, 28.), (second, 727.)):
        assert win.window_index == 0
        assert optical_time[win.optical.start] >= anchor > optical_time[win.optical.start - 1]
        assert optical_time[win.optical.stop] >= anchor + 30 > optical_time[win.optical.stop - 1]
    assert windows[16].eeg.stop < second.eeg.start
    events.loc[20, "timing_valid"] = False
    windows = list(plan_cardiac_windows(events, 1_280_000, 1000, optical_time))
    assert all(w.clock_valid for w in windows[:17]) and not any(w.clock_valid for w in windows[17:])


def test_ecg_agreement_is_a_hard_window_gate_and_rr_uses_adjacent_beats():
    anchored = np.arange(900, 30_000, 800, dtype=int)
    agreed = ECGPeaks(anchored, anchored + 17)
    out = make_ecg_label(agreed, slice(0, 30_000), 1000)
    assert out.status == "supported" and out.bpm == pytest.approx(75.)
    assert out.median_period_s == pytest.approx(.8) and out.mean_period_s == pytest.approx(.8)
    assert out.matched_count == out.mne_count == out.energy_count
    assert out.clean_interval_count == out.matched_count - 1
    out = make_ecg_label(ECGPeaks(anchored, anchored + 300), slice(0, 30_000), 1000)
    assert out.status == "ecg_detector_disagreement" and np.isnan(out.bpm)
    out = make_ecg_label(ECGPeaks(anchored, np.delete(anchored, [5, 16])), slice(0, 30_000), 1000)
    assert out.status == "supported" and out.bpm == pytest.approx(75.)
    assert out.clean_interval_count == out.matched_count - 3


def test_native_features_are_read_without_aux_and_keep_invalid_wavelengths(monkeypatch):
    class PredictorRecord:
        @property
        def auxiliary(self):
            raise AssertionError("auxiliary data reached a predictor")

    rec = PredictorRecord()
    rec.eeg = SimpleNamespace(values=np.ones((4, 64)), sample_rate_hz=1000)
    rec.eeg_valid_mask = np.ones((4, 64), dtype=bool)
    rec.fnirs = SimpleNamespace(timestamps_s=.021 * np.arange(4), absorbance=np.ones((4, 2, 3)),
                                valid_mask=np.ones((4, 2, 2), dtype=bool),
                                geometry={"pair_valid": np.array([True, False])})
    rec.fnirs.absorbance[1, 0, 2] = np.nan
    seen = []

    def eeg(samples, rate, valid, remove_common=False):
        seen.append((samples.shape, rate, valid.sum(), remove_common))
        return ("eeg", remove_common)

    def optical(samples, rate, valid):
        seen.append((samples.shape, rate, valid.sum()))
        return "optical"

    monkeypatch.setattr(cardiac_rate, "eeg_rate_evidence", eeg)
    monkeypatch.setattr(cardiac_rate, "optical_rate_evidence", optical)
    win = CardiacWindow(1, 0, slice(1, 4), slice(1, 4), True)
    assert prep.native_evidence(rec, win) == (("eeg", False), "optical", ("eeg", True))
    assert seen[0] == ((3, 64), 1000, 192, False)
    assert seen[1][0] == (3, 2, 3) and seen[1][2] == 8
    assert seen[2] == ((3, 64), 1000, 192, True)


def test_prepared_evidence_leaves_independent_ecg_labels_in_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(prep, "OUT", tmp_path)
    evidence = [
        cardiac_rate.RateEvidence(np.zeros((163, len(cardiac_rate.SCORE_NAMES))),
                                  np.zeros(len(cardiac_rate.QUALITY_NAMES)), available)
        for available in (True, False, True)
    ]
    window = CardiacWindow(1, 0, slice(0, 30_000), slice(0, 1429), True)
    key = "sub-01", "run-01", "train"
    matched = ECGPeaks(np.arange(900, 30_000, 800), np.arange(900, 30_000, 800))
    row = prep.window_row(key, window, matched, None, 1000, evidence)
    features = {f"{name}_{field}": [getattr(arm, field)] for name, arm in zip(prep.MODALITIES, evidence, strict=True)
                for field in ("scores", "quality", "available")}
    records = [
        (dict(subject="sub-01", run="run-01", split="train", record_status="prepared"), [row], features),
        (dict(subject="sub-02", run="run-03", split="validation", record_status="unsupported_native_record"), [], {}),
    ]
    prep.save_preparation(records, {"test": True})
    with np.load(tmp_path / "prepared.npz", allow_pickle=False) as saved:
        assert set(saved) == {"bpm_grid", *prep.KEYS}
        assert len(saved["bpm_grid"]) == 163 and saved["eeg_scores"].shape[0] == 1
        assert not saved["optical_available"][0] and saved["eeg_available"][0]
    meta = pd.read_csv(tmp_path / "windows_local.csv")
    assert bool(meta.ecg_valid.iloc[0]) and meta.target_bpm.iloc[0] == pytest.approx(75.)
    assert len(pd.read_csv(tmp_path / "records_local.csv")) == 2
