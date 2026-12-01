"""Native CMx streams, independent window support, and receipt-bound scoring rows."""

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import h5py
import numpy as np
import pandas as pd
import pytest

from src.data import cmx7_mm as native, cmx7_mm_context as context, cmx_cardiac_observations as cmx
from src.foundation import cardiac_rate
from src.utils.io import file_sha256

from test_cmx7_mm import _fixture as native_fixture
from test_cmx7_mm_context import _fixture as context_fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import prepare_open_cmx_cardiac_records as prep


def test_native_optical_preserves_two_wavelengths_and_positive_support(tmp_path):
    _, paths = native_fixture(tmp_path)
    with h5py.File(paths["signal"], "r+") as file:
        ports = file["nirs/data1/dataTimeSeries"]
        ports[3, :4] = [3, 4, 5, 6]
        ports[4, :2] = [0, -1]
    events = native._events(paths["events"])
    optical = cmx._read_native_optical({("nirs", key): value for key, value in paths.items()}, native.TASK, events)
    assert optical.path_keys == native.PAIR_KEYS and optical.wavelengths_nm == (760, 850)
    assert optical.sample_rate_hz == pytest.approx(10)
    np.testing.assert_array_equal(optical.values_v[3, :2], [[4, 3], [6, 5]])
    assert not optical.valid[4, 0].any() and optical.valid[4, 1:].all()


def test_verified_native_observations_do_not_open_button_files(tmp_path, monkeypatch):
    manifest, _ = context_fixture(tmp_path)
    request = ("sub-007", "ses-03", "nbackarithmetic")
    paths = context._role_paths(*request)
    for key, relative in paths.items():
        if key[0] == "beh":
            (manifest.parent / relative).unlink()
    monkeypatch.setattr(context, "_events", lambda *_: "events")
    monkeypatch.setattr(context, "_eeg", lambda *_: "scalp")

    def unreadable_optical(*_):
        raise ValueError("optical coordinate unsupported")

    monkeypatch.setattr(cmx, "_read_native_optical", unreadable_optical)
    record = cmx.load_cmx_cardiac_observations(tmp_path, *request, split="validation")
    assert record.eeg == "scalp" and record.optical is None
    assert record.source_errors == {"optical": "optical coordinate unsupported"}
    assert record.source_manifest_sha256 == file_sha256(manifest)
    (manifest.parent / paths["eeg", "signal"]).write_text("invalid receipt")
    with pytest.raises(ValueError, match="EEG asset differs from its receipt"):
        cmx.load_cmx_cardiac_observations(tmp_path, *request, split="validation")


def test_synthetic_periodicity_and_central_support_use_separate_device_durations():
    assert list(cmx.record_windows(930, 10)) == [
        (slice(0, 300), False), (slice(300, 600), True), (slice(600, 900), False),
    ]
    assert list(cmx.record_windows(7500, 100)) == [(slice(0, 3000), True), (slice(3000, 6000), True)]
    scalp_time = np.arange(100 * 20) / 20
    scalp = (3 * np.sin(2 * np.pi * 1.35 * scalp_time[:, None])
             + .7 * np.sin(2 * np.pi * 1.9 * scalp_time[:, None]) * np.linspace(-1, 1, 32))
    optical_time = np.arange(63 * 10) / 10
    optical_values = np.exp(.05 * np.sin(2 * np.pi * 1.57 * optical_time[:, None, None])
                            * np.linspace(.5, 1.5, 32).reshape(16, 2))
    optical_valid = np.ones_like(optical_values, dtype=bool)
    optical_valid[:300] = False
    optical_values[:300] = np.nan
    record = cmx.RecordObservations(SimpleNamespace(values=scalp, sample_rate_hz=20),
                                    cmx.NativeOpticalIntensity(optical_values, 10, optical_valid), {}, "fixture")
    outcome = cmx.summarize_observations(record)
    assert outcome["full", "eeg"].planned_windows == 3
    assert outcome["full", "eeg"].available_windows == 3
    assert outcome["full", "eeg"].physical_bpm == pytest.approx(81, abs=2)
    assert outcome["full", "eeg_car"].physical_bpm == pytest.approx(114, abs=2)
    full, central = outcome["full", "optical"], outcome["central", "optical"]
    assert (full.planned_windows, full.available_windows, full.evidence.available) == (2, 1, False)
    assert np.isnan(full.physical_bpm)
    assert (central.planned_windows, central.available_windows, central.evidence.available) == (2, 1, True)
    assert central.physical_bpm == pytest.approx(94, abs=2)
    assert central.evidence.quality[cardiac_rate.QUALITY_NAMES.index("wavelength_consensus")] > 0


def test_prepared_row_identity_and_label_missingness_are_preserved(tmp_path):
    first = dict(subject="sub-001", session="ses-01", task="mentalarithmetic", split="train")
    second = dict(first, task="nbackarithmetic")
    zero = cmx.summarize_observations(cmx.RecordObservations(None, None, {"optical": "failed"}, "fixture"))
    accepted = dict(status="supported", bpm=72., planned_windows=3, qualified_windows=2, clean_interval_count=70)
    missing = dict(status="missing_ecg_assets", bpm=None, planned_windows=0, qualified_windows=0, clean_interval_count=0)
    reference = [dict(first, full=accepted, central=dict(accepted, planned_windows=2, qualified_windows=1), windows=[
        {"central": False, "status": "supported"}, {"central": True, "status": "supported"},
        {"central": True, "status": "ecg_detector_disagreement"},
    ]), dict(second, full=missing, central=missing, windows=[])]
    inputs = [(row, zero, "fixture") for row in (first, second)]
    with pytest.raises(ValueError, match="record order"):
        prep.assemble(inputs, reference[::-1], "fixture")
    records, arrays = prep.assemble(inputs, reference, "fixture")
    prep._save(tmp_path, records, arrays, {"context_manifest_sha256": "fixture"}, technical_only=True)
    assert prep._existing_output(tmp_path, {"context_manifest_sha256": "fixture"})
    with np.load(tmp_path / "prepared.npz", allow_pickle=False) as saved:
        assert set(saved) == {"bpm_grid"} | {f"{support}_{modality}_{field}" for support in cmx.SUPPORTS
                            for modality in cmx.MODALITIES for field in ("scores", "quality", "available", "physical_bpm")}
        assert saved["full_optical_scores"].shape == (2, len(cardiac_rate.BPM_GRID), len(cardiac_rate.SCORE_NAMES))
        assert not saved["full_optical_available"].any() and np.isnan(saved["central_eeg_car_physical_bpm"]).all()
    table = pd.read_csv(tmp_path / "records_local.csv")
    assert table.record_row.tolist() == [0, 1]
    assert table.full_ecg_valid.tolist() == [True, False]
    assert table.full_target_bpm.iloc[0] == 72. and np.isnan(table.full_target_bpm.iloc[1])
    assert table.full_optical_status.tolist() == ["invalid_native_source", "invalid_native_source"]


def test_formal_label_audit_requires_current_export_and_source_identity(tmp_path):
    receipt = tmp_path / "source_manifest.json"
    receipt.write_text("{}")
    label_path = tmp_path / "ecg_reference_local.json"
    roster = [dict(subject="sub-001", session="ses-01", task="mentalarithmetic", split="train")]
    audit = dict(status="completed", experiment_id=prep.cmx_cardiac.PANEL_ID,
                 reference_export_version=prep.REFERENCE_EXPORT_VERSION,
                 ecg_reader_sha256=file_sha256(prep.cmx_cardiac.__file__),
                 ecg_gate_sha256=file_sha256(prep.mind_cardiac.__file__),
                 source_manifest_sha256=file_sha256(receipt), records=roster)
    label_path.write_text(json.dumps(audit))
    records, identity = prep.read_label_audit(label_path, receipt, roster)
    assert records == roster and identity["ecg_label_audit_sha256"] == file_sha256(label_path)
    label_path.write_text(json.dumps(dict(audit, reference_export_version=1)))
    with pytest.raises(ValueError, match="labels differ"):
        prep.read_label_audit(label_path, receipt, roster)
    label_path.write_text(json.dumps(dict(audit, source_manifest_sha256="changed")))
    with pytest.raises(ValueError, match="labels differ"):
        prep.read_label_audit(label_path, receipt, roster)
