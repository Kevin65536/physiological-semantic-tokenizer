"""Native-window controls and historical record binding for the CMx transient probe."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data import cmx_cardiac_observations as observations
from src.foundation import cardiac_rate, cardiac_transient
from src.utils.io import file_sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import prepare_open_cmx_cardiac_transient as prep


def test_channelwise_circular_shift_preserves_each_power_spectrum_and_mask():
    values = np.zeros((1500, 32))
    values[150, :] = np.arange(1., 33.)
    valid = values == 0
    shifted, shifted_mask = prep.shifted_leads(values, valid)
    assert len(set(np.argmax(shifted, axis=0))) == 32
    np.testing.assert_array_equal(shifted_mask, shifted == 0)
    np.testing.assert_allclose(np.abs(np.fft.rfft(shifted, axis=0)), np.abs(np.fft.rfft(values, axis=0)))
    np.testing.assert_array_equal(prep.shifted_leads(values, valid)[0], shifted)


def test_native_arms_share_only_their_own_windows(monkeypatch):
    events_seen = []
    scores = np.zeros((len(cardiac_rate.BPM_GRID), len(cardiac_rate.SCORE_NAMES)))
    scores[43] = 1
    template = cardiac_rate.RateEvidence(scores, np.ones(len(cardiac_rate.QUALITY_NAMES)))

    def eeg(samples, rate, *, valid, remove_common=False, spatial=True):
        assert rate == 250. and samples.shape == (7500, 32)
        events_seen.append(("scalp", samples[0, 0], remove_common, spatial))
        np.testing.assert_array_equal(valid, np.isfinite(samples))
        return template

    def harmonic(base, rate, *, absorbance, valid):
        assert rate == 10. and absorbance.shape == (300, 16, 2)
        assert np.isfinite(absorbance[valid]).all() and np.isnan(absorbance[~valid]).all()
        events_seen.append(("optical", valid.all()))
        return base

    monkeypatch.setattr(cardiac_transient, "eeg_transient_rate_evidence", eeg)
    monkeypatch.setattr(cardiac_transient, "optical_harmonic_rate_evidence", harmonic)
    scalp = np.broadcast_to(np.arange(250 * 93.)[:, None], (250 * 93, 32)).copy()
    time = np.arange(630) / 10
    optical = np.broadcast_to(np.exp(.1 * np.sin(2 * np.pi * 1.3 * time[:, None, None])), (630, 16, 2)).copy()
    optical[:300] = np.nan
    record = observations.RecordObservations(SimpleNamespace(values=scalp, sample_rate_hz=250.),
        observations.NativeOpticalIntensity(optical, 10., np.isfinite(optical)), {}, "native-receipt")
    output = prep.native_window_evidence(record)
    assert events_seen[:3] == [("scalp", 0., False, True), ("scalp", 0., True, True), ("scalp", 0., False, False)]
    assert events_seen[3][1] != 0. and events_seen[-2:] == [("optical", False), ("optical", True)]
    assert output["full", "eeg"].planned_windows == 3
    assert output["central", "eeg_channel"].planned_windows == 1
    assert output["central", "eeg_shifted"].physical_bpm == 79.
    assert output["full", "optical"].available_windows == 1
    assert not output["full", "optical"].evidence.available
    assert output["central", "optical"].evidence.available


def test_parent_hash_and_feature_rows_use_only_record_identity(tmp_path):
    parent = tmp_path / prep.PARENT
    parent.mkdir(parents=True)
    (parent / "summary.json").write_text("{}")
    (parent / "prepared.npz").write_bytes(b"synthetic parent arrays")
    source = tmp_path / prep.get_dataset_registration(prep.cmx7_mm.DATASET).default_root / prep.context.MANIFEST
    source.parent.mkdir(parents=True)
    source.write_text("{}")
    cohorts = {"train": {"people": list(range(1, 10)), "sessions": ["ses-01", "ses-02"]},
               "validation": {"people": list(range(10, 18)), "sessions": ["ses-03"]}}
    tasks = list(prep.context.TASKS)
    (tmp_path / prep.context.CONTRACT).parent.mkdir(parents=True)
    (tmp_path / prep.context.CONTRACT).write_text(yaml.safe_dump(dict(scope=dict(cohorts=cohorts, tasks=tasks))))
    keys = [(f"sub-{person:03d}", session, task, split)
             for split, cohort in cohorts.items() for person in cohort["people"] for session in cohort["sessions"]
             for task in tasks]
    roster = pd.DataFrame(keys, columns=prep.RECORD_KEYS).assign(record_row=range(52), full_target_bpm="unused")
    records = parent / "records_local.csv"
    roster.to_csv(records, index=False)
    receipt = parent / "prepared_receipt.json"
    source_identity = dict(context_manifest_sha256=file_sha256(source),
                           observations_reader_sha256=file_sha256(observations.__file__),
                           context_loader_sha256=file_sha256(prep.context.__file__),
                           native_loader_sha256=file_sha256(prep.cmx7_mm.__file__),
                           waveform_feature_sha256=file_sha256(cardiac_rate.__file__))
    receipt.write_text(json.dumps(dict(experiment_id="TK-OPEN-CMX-RECORD-CARDIAC-v1", status="completed", records=52,
        technical_only=False, identity=source_identity,
        files={name: file_sha256(parent / name) for name in ("prepared.npz", "records_local.csv")})))
    (tmp_path / prep.CONFIG).write_text(yaml.safe_dump(dict(experiment_id="TK-OPEN-CMX-CARDIAC-TRANSIENT-v1",
        parent="open_cmx_record_cardiac_v1.yaml", output=str(prep.OUT), parent_result_sha256=file_sha256(parent / "summary.json"),
        parent_preparation_sha256=file_sha256(receipt), parent_records_sha256=file_sha256(records),
        parent_arrays_sha256=file_sha256(parent / "prepared.npz"))))
    plan, identity = prep.read_parent_plan(tmp_path)
    assert plan == [(i, *key) for i, key in enumerate(keys)]
    assert identity["parent_records_sha256"] == file_sha256(records)

    views = prep.native_window_evidence(observations.RecordObservations(None, None, {"eeg": "test failed"}, "fixture"))
    with pytest.raises(ValueError, match="parent row sequence"):
        prep.assemble([(1, "fixture", views, {})], plan[:1], "fixture")
    arrays, counts, errors = prep.assemble([(0, "fixture", views, {"eeg": "test failed"})], plan[:1], "fixture")
    assert len(arrays) == 41
    assert arrays["full_eeg_scores"].shape == (1, 163, 5) and arrays["central_optical_quality"].shape == (1, 8)
    assert arrays["full_eeg_available"].dtype == bool and not arrays["full_eeg_available"][0]
    assert counts["central_eeg_car"]["status"] == ["invalid_native_source"] and errors == {"0": {"eeg": "test failed"}}
    roster.assign(full_target_bpm="changed").to_csv(records, index=False)
    with pytest.raises(ValueError, match="historical preparation identity changed"):
        prep.read_parent_plan(tmp_path)
