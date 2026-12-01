import gzip
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import cmx_cardiac, mind_cardiac
from src.utils.io import file_sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from audit_open_cmx_cardiac import timing_summary
from fetch_open_cmx_cardiac_panel import plan_assets, verify_publisher_bytes


def test_registered_single_column_and_integrity(tmp_path):
    columns = {"Description": "Continuous recording using Avanti EKG wireless sensor", "Units": "mV"}
    sidecar = tmp_path / cmx_cardiac.ASSET_PATHS[0]
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps({"ecg": columns, "Columns": ["ecg"], "StartTime": 0,
                                  "SamplingFrequency": cmx_cardiac.NATIVE_RATE_HZ,
                                  "Manufacturer": "Delsys, USA", "TaskName": "mentalarithmetic"}))
    body = tmp_path / cmx_cardiac.ASSET_PATHS[1]
    body.write_bytes(gzip.compress(b"1.0\n0.0\nn/a\n-2.0\n"))
    assets = [{"path": str(path.relative_to(tmp_path)), "bytes": path.stat().st_size,
               "sha256": file_sha256(path)} for path in (sidecar, body)]
    loaded = cmx_cardiac.load_ecg(tmp_path, assets)
    assert loaded.sample_rate_hz == cmx_cardiac.NATIVE_RATE_HZ
    np.testing.assert_equal(loaded.values_mv, [1, 0, np.nan, -2])
    body.write_bytes(gzip.compress(b"1.0\t0.0\n"))
    with pytest.raises(ValueError, match="pinned length or digest"):
        cmx_cardiac.load_ecg(tmp_path, assets)
    assets[1].update(bytes=body.stat().st_size, sha256=file_sha256(body))
    with pytest.raises(ValueError, match="one TSV field"):
        cmx_cardiac.load_ecg(tmp_path, assets)
    body.write_bytes(gzip.compress(b"1.0\n0.0\n"))
    assets[1].update(bytes=body.stat().st_size, sha256=file_sha256(body))
    metadata = json.loads(sidecar.read_text())
    metadata["SamplingFrequency"] = 83.34
    sidecar.write_text(json.dumps(metadata))
    assets[0].update(bytes=sidecar.stat().st_size, sha256=file_sha256(sidecar))
    assert cmx_cardiac._load_ecg(tmp_path, assets, "mentalarithmetic").sample_rate_hz == 83.34
    with pytest.raises(ValueError, match="registered native signal identity"):
        cmx_cardiac.load_ecg(tmp_path, assets)


def test_frozen_detector_receives_1khz_uv_and_results_return_to_native(monkeypatch):
    rate = cmx_cardiac.NATIVE_RATE_HZ
    values = 2 + .2 * np.sin(np.arange(round(rate * 61)) / rate * 6)
    values[0] = np.nan
    old_calls = []

    def detector(uv, fs):
        old_calls.append((fs, len(uv), np.median(uv)))
        sample = np.arange(1000, 61_000, 800)
        return mind_cardiac.ECGPeaks(sample, sample + 30)

    monkeypatch.setattr(mind_cardiac, "detect_ecg_peaks", detector)
    ecg = cmx_cardiac.CMxECG(values, rate, 0, "synthetic")
    peaks = cmx_cardiac.detector_peaks(ecg)
    assert len(old_calls) == 1 and old_calls[0][0] == 1000
    assert old_calls[0][2] == pytest.approx(2000, abs=2)
    assert peaks.mne[0] == round(rate) + 1
    assert peaks.energy[0] == round(1.030 * rate) + 1
    first, second = list(cmx_cardiac.audit_windows(ecg, peaks))
    assert first["stop_sample_exclusive"] == second["start_sample"]
    assert first["status"] == "nonfinite_ecg_samples" and first["nonfinite_samples"] == 1
    assert second["status"] == "supported" and second["bpm"] == pytest.approx(75, abs=.05)


def test_windows_retain_detector_disagreement_and_omit_partial_tail():
    rate = cmx_cardiac.NATIVE_RATE_HZ
    values = np.arange(int(89.5 * rate), dtype=float)
    samples = np.rint(rate * np.arange(1, 90, .8)).astype(int)
    noisy = np.rint(samples + .12 * rate).astype(int)
    ecg = cmx_cardiac.CMxECG(values, rate, 0, "synthetic")
    rows = list(cmx_cardiac.audit_windows(ecg, mind_cardiac.ECGPeaks(samples, noisy)))
    assert [row["status"] for row in rows] == ["ecg_detector_disagreement"] * 2
    assert rows[-1]["stop_s"] == 60


def test_timing_keeps_cue_duration_separate_from_annotated_task_support():
    eeg = SimpleNamespace(channel_identity={"timestamp_origin_s": 0}, sample_rate_hz=250,
                          values=np.zeros((54_000, 32)))
    optical = SimpleNamespace(timestamps_s=np.arange(2151) / 10)
    record = SimpleNamespace(eeg=eeg, fnirs=optical, provenance={
        "timing": "aligned_by_published_BIDS_phase", "optical_empty_native_stim": True},
        events=pd.DataFrame({"onset": [25, 26, 203.5], "duration": [.5, 1.5, 1.5],
                             "trial_type": ["start", "target", "target"]}))
    ecg = cmx_cardiac.CMxECG(np.zeros(404_728), cmx_cardiac.NATIVE_RATE_HZ, 0, "synthetic")
    out = timing_summary(record, ecg)
    assert out["published_start_cue_end_s"] == 25.5
    assert out["published_last_target_end_s"] == 205
    assert out["ecg_end_exclusive_s"] == pytest.approx(215.00028)
    assert not out["verified_shared_hardware_clock"] and out["hardware_offset_s"] is None


def test_panel_plan_keeps_publishers_checksum_types_and_missing_pair():
    first = dict(subject="sub-001", session="ses-01", task="mentalarithmetic", split="train")
    second = dict(first, task="nbackarithmetic")
    relative = cmx_cardiac.panel_asset_paths(first)
    half_pair, _ = cmx_cardiac.panel_asset_paths(second)
    content = b"example"
    git = hashlib.sha1(b"blob 7\0" + content).hexdigest()
    sha = hashlib.sha256(content).hexdigest()
    catalog = [dict(path=path, bytes_url=cmx_cardiac.cmx7_mm.RELEASE_URL + path, size=7,
                    checksum_algorithm=algorithm, checksum=identity)
               for path, algorithm, identity in ((relative[0], "git", git), (relative[1], "sha256", sha),
                                                  (half_pair, "git", git))]
    catalog.append({"path": "unrelated/physio.tsv.gz"})
    planned, total = plan_assets([first, second], catalog)
    assert total == 14 and planned[1]["status"] == "missing_ecg_assets"
    assert planned[1]["missing_paths"] == [cmx_cardiac.panel_asset_paths(second)[1]]
    assert [x["checksum_algorithm"] for x in planned[0]["assets"]] == ["git_blob_sha1", "sha256"]
    assert all(verify_publisher_bytes(content, asset) == sha for asset in planned[0]["assets"])
    with pytest.raises(ValueError, match="pinned publisher checksum"):
        verify_publisher_bytes(b"example?", planned[0]["assets"][0])


def test_file_ecg_endpoint_pools_only_accepted_continuous_rr(monkeypatch):
    rate = 1000.
    first = np.arange(600, 29_400, 500)
    second = np.arange(30_600, 59_400, 1000)
    third = np.arange(60_600, 89_400, 800)
    a = np.r_[first, second, third]
    monkeypatch.setattr(cmx_cardiac, "detector_peaks", lambda _: mind_cardiac.ECGPeaks(a, np.r_[first, second, third + 100]))
    ecg = cmx_cardiac.CMxECG(np.arange(91_000, dtype=float), rate, 0, "synthetic")
    labels = cmx_cardiac.label_panel_ecg(ecg)
    assert labels["full"]["status"] == "supported" and labels["full"]["bpm"] == pytest.approx(120)
    assert labels["full"]["clean_interval_count"] == len(first) + len(second) - 2
    assert labels["central"]["qualified_windows"] == 1 and labels["central"]["bpm"] == pytest.approx(60)
    assert labels["windows"][2]["status"] == "ecg_detector_disagreement"
    assert labels["windows"][2]["bpm"] is None


def test_peak_mapping_collision_rejects_just_its_window():
    fs = 1000.
    ecg = cmx_cardiac.CMxECG(np.arange(91_000, dtype=float), fs, 0, "synthetic")
    regular = np.arange(1000, 89_000, 800)
    duplicate = np.sort(np.append(regular, regular[10]))
    report = cmx_cardiac.label_panel_ecg(ecg, peaks=mind_cardiac.ECGPeaks(duplicate, regular))
    first = report["windows"][0]
    assert first["status"] == "ecg_peak_sample_collision"
    assert first["mne_count"] == first["energy_count"] + 1 and first["match_fraction"] is None
    assert report["full"]["qualified_windows"] == 2 and report["full"]["bpm"] == pytest.approx(75)
