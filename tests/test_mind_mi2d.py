"""Synthetic MIND signal, receipt, and event contracts with local fixture data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data import mind_mi2d as mind
from src.data.registry import get_dataset_registration
from src.utils.io import file_sha256


def test_signed_three_wavelength_projection_and_missing_support():
    traces = np.array([[[1., -1.], [0., 3.]], [[-4., 2.], [1., -1.]]])
    measured = traces @ mind.EXTINCTION.T
    measured[0, 1, 1] = np.nan
    flags = np.ones_like(measured, dtype=bool)
    flags[1, 0, 2] = False
    indices, valid, provenance = mind.absorbance_hb_indices(measured, flags)
    assert provenance["data_coordinate"] == mind.HB_UNIT
    assert not provenance["distance_or_DPF_calibration"]
    assert not valid[0, 1].any() and not valid[1, 0].any()
    np.testing.assert_array_equal(np.isnan(indices), ~valid)
    np.testing.assert_allclose(indices[valid], traces[valid])


def test_native_time_unit_preserves_decimal_grid_and_refuses_missing_or_unspecified():
    time = np.arange(200) / 47.62
    np.testing.assert_allclose(mind.native_optical_clock(time * 1000., "ms", 47.62), time)
    for invalid, units in ((time, "unknown"), (np.delete(time, 15), "s"), (-time, "s")):
        with pytest.raises(ValueError, match="timestamp"):
            mind.native_optical_clock(invalid, units, 47.62)


def event_table():
    return pd.DataFrame(dict(value=[1, 3, 4, 5, 3, 6, 7], onset=[0., 60., 62., 89., 130., 132., 159.],
                             duration=[60., 2., 10., 10., 2., 10., 10.],
                             trial_type=["rest_open", "mi_start", "mi_l2r", "mi_t2b", "mi_start", "mi_ul2lr", "mi_ur2ll"]))


def test_separate_clocks_sessions_preserve_residual_failures_and_refuse_deleted_marker():
    eeg = event_table()
    hb = eeg.assign(onset=eeg.onset + 18.)
    hb.loc[[3, 6], "onset"] += [.1, .4]
    join = mind.match_trial_events(eeg, hb, timing_bound_s=.25)
    assert join.session.tolist() == [1, 1, 2, 2]
    assert join.trial_ordinal.tolist() == [1, 2, 1, 2]
    np.testing.assert_allclose(join.relative_residual_s, [0., .1, 0., .4])
    assert join.timing_valid.tolist() == [True, True, True, False]
    with pytest.raises(ValueError, match="paired directional-marker"):
        mind.match_trial_events(eeg, hb.drop(index=3), timing_bound_s=.25)
    with pytest.raises(ValueError, match="MI session anchors"):
        mind.match_trial_events(eeg, hb.drop(index=1), timing_bound_s=.25)


def _brainvision(tmp_path):
    paths = [tmp_path / ("test." + ext) for ext in ("vhdr", "vmrk", "eeg")]
    channels = "\n".join(f"Ch{i}=X{i},,1,µV" for i in range(1, 65))
    paths[0].write_text("Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\n"
                        "Codepage=UTF-8\nDataFile=test.eeg\nMarkerFile=test.vmrk\nDataFormat=BINARY\n"
                        "DataOrientation=MULTIPLEXED\nNumberOfChannels=64\nSamplingInterval=1000\n"
                        "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\n" + channels)
    paths[1].write_text("Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\n"
                        "Codepage=UTF-8\nDataFile=test.eeg\n[Marker Infos]\n"
                        "Mk1=New Segment,,1,1,0\nMk2=Comment,4,40,0,0\n")
    return paths


def test_brainvision_path_pair_and_units_checked_without_reading_signal(tmp_path):
    header, marker, signal = _brainvision(tmp_path)
    names, rate, marks = mind.brainvision_links(header, marker, signal)
    assert len(names) == 64 and rate == 1000
    assert marks.to_numpy().tolist() == [[4, 39]]
    source = header.read_text()
    header.write_text(source.replace("DataFile=test.eeg", "DataFile=../test.eeg"))
    with pytest.raises(ValueError, match="outside the registered"):
        mind.brainvision_links(header, marker, signal)
    header.write_text(source.replace("µV", "mV"))
    with pytest.raises(ValueError, match="calibrated"):
        mind.brainvision_links(header, marker, signal)


def test_brainvision_mne_calibrates_native_microvolts(tmp_path):
    header, marker, signal = _brainvision(tmp_path)
    samples = np.arange(64 * 100, dtype="<f4").reshape(100, 64)
    samples.tofile(signal)
    names, rate, _ = mind.brainvision_links(header, marker, signal)
    record = mind._raw_eeg(header, names, rate)
    np.testing.assert_allclose(record.values, samples)
    assert record.native_unit == "uV" and record.sample_rate_hz == 1000.


def _receipted(tmp_path):
    contract = tmp_path / mind.SOURCE_CONTRACT
    contract.parent.mkdir(parents=True)
    root_name = get_dataset_registration(mind.DATASET).default_root
    raw = tmp_path / root_name
    raw.mkdir(parents=True)
    plan = dict(source_people={"train": [1], "validation": [2]},
                source_runs={"train": ["run-01"], "validation": ["run-03"]})
    study = contract.with_name("study.yaml")
    study.write_text(yaml.safe_dump(plan))
    release = dict(archive=mind.ARCHIVE_URL, record="https://doi.org/10.57760/sciencedb.34326",
                   archive_bytes=74409645600, archive_etag='"6a9a3f08-1153291620"',
                   license=mind.LICENSE, version="V4", use="academic_noncommercial")
    scope = dict(plan, status="healthy_public_automatic_markers", task="mi2d",
                 automatic_people=[int(s[-2:]) for s in mind.AUTO],
                 prohibited=["manual_marker_records", "other_unspecified_runs", "test", "protected", "full_archive"])
    contract.write_text(yaml.safe_dump(dict(experiment_id="TK-OPEN-MIND-SOURCE-v5", scope=scope,
                                        analysis_contract="study.yaml", root=root_name, release=release)))
    records = [("sub-01", "run-01", "train"), ("sub-02", "run-03", "validation")]
    assets = []
    for subject, run, split in records:
        for (port, role), member in mind._role_paths(subject, run).items():
            local = raw / member
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text("synthetic verified byte identity")
            assets.append(dict(path=member, subject=subject, run=None if role in mind.SHARED[port] else run,
                               split=split, modality=port, role=role, bytes=local.stat().st_size,
                               sha256=file_sha256(local)))
    manifest = raw / "source_manifest.json"
    payload = dict(acquisition="fetch", status="completed", dataset_id=mind.DATASET,
                   schema=mind.SCHEMA, source_contract_sha256=file_sha256(contract),
                   analysis_contract_sha256=file_sha256(study), release=release, scope=scope,
                   records=[dict(subject=p, run=r, split=s) for p, r, s in records], assets=assets)
    manifest.write_text(json.dumps(payload))
    return raw, manifest, payload


def test_manual_split_deleted_member_and_hash_guard_precede_payload(tmp_path, monkeypatch):
    raw, manifest, payload = _receipted(tmp_path)
    hashed = []

    def hash_only_metadata(path):
        hashed.append(Path(path).suffix)
        assert Path(path).suffix not in (".eeg", ".snirf")
        return file_sha256(path)

    monkeypatch.setattr(mind, "file_sha256", hash_only_metadata)
    paths, _, _ = mind._verified_paths(tmp_path, "sub-01", "run-01", "train")
    assert ("eeg", "signal") in paths and ".eeg" not in hashed
    with pytest.raises(ValueError, match="automatic-marker"):
        mind._verified_paths(tmp_path, "sub-04", "run-01", "train")
    with pytest.raises(ValueError, match="outside the acquired"):
        mind._verified_paths(tmp_path, "sub-01", "run-01", "validation")
    payload["assets"].pop()
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="exact archive member identities"):
        mind._verified_paths(tmp_path, "sub-01", "run-01", "train")


def test_geometry_keeps_missing_locations_and_converts_only_actual_units(tmp_path):
    path = tmp_path / "geometry.tsv"
    path.write_text("name\tx\ty\tz\nC3\t-3\t2\t1\nC4\tn/a\t2\t1\n")
    actual = mind._read_geometry(path, ("C3", "C4"), dict(EEGCoordinateSystem="Other", EEGCoordinateUnits="cm"), "EEG")
    actual["pair_ids"] = (("C3", "C4"),)
    alt, _ = mind._geometry(actual, {"coordinate_unit": "unspecified"})
    assert alt["valid"].tolist() == [True, False]
    np.testing.assert_allclose(alt["xyz_m"][0], [-.03, .02, .01])
    assert np.isnan(alt["pair_distance_m"]).all()


def test_native_snirf_column_indices_and_mask_are_joined_by_identity(tmp_path):
    import h5py

    pairs = [(f"S{i // 18 + 1}", f"D{i % 18 + 1}") for i in range(51)]
    stored_waves = (830, 780, 805)
    table = pd.DataFrame([
        dict(name=f"Ch{i+1:02d}_{wave}", type="NIRSCWAMPLITUDE", source=source, detector=detector,
             wavelength_nominal=wave, units="a.u.", sampling_frequency=47.62,
             status="bad" if (i, wave) == (1, 805) else "good")
        for i, (source, detector) in enumerate(pairs) for wave in stored_waves
    ])
    channels = tmp_path / "channels.tsv"
    table.to_csv(channels, index=False, sep="\t")
    plan = mind._nirs_plan(channels)
    expected = np.linspace(-1, 1, 12 * 51 * 3).reshape(12, 51, 3)
    raw = expected[:, :, [2, 0, 1]].reshape(12, -1)
    path = tmp_path / "optical.snirf"
    with h5py.File(path, "w") as f:
        f["nirs1/probe/wavelengths"] = mind.WAVELENGTHS
        f["nirs1/probe/sourceLabels"] = [f"S{i}".encode() for i in range(1, 19)]
        f["nirs1/probe/detectorLabels"] = [f"D{i}".encode() for i in range(1, 19)]
        f["nirs1/metaDataTags/TimeUnit"] = b"s"
        f["nirs1/data1/time"] = np.arange(12) / 47.62
        f["nirs1/data1/dataTimeSeries"] = raw
        for i, r in enumerate(table.itertuples(), 1):
            node = f.create_group(f"nirs1/data1/measurementList{i}")
            node["sourceIndex"] = int(r.source[1:])
            node["detectorIndex"] = int(r.detector[1:])
            node["wavelengthIndex"] = mind.WAVELENGTHS.index(r.wavelength_nominal) + 1
            node["dataType"] = 1
    _, observed, relative, valid, provenance = mind._read_nirs(path, plan)
    np.testing.assert_array_equal(observed, expected)
    assert provenance["raw_unit_field"] == "a.u."
    assert not valid[:, 1].any() and np.isnan(relative[:, 1]).all()
    assert valid[:, 0].all()
    # Independent released labels must fix the order before reading values.
    with h5py.File(path, "r+") as f:
        f["nirs1/data1/measurementList1/wavelengthIndex"][()] = 1
    with pytest.raises(ValueError, match="identities"):
        mind._read_nirs(path, plan)
