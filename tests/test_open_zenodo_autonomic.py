import hashlib
import io
import json
from pathlib import Path
from dataclasses import asdict
import zipfile

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from src.data import zenodo_autonomic as source


def test_repository_plan_has_one_official_publisher_asset():
    project = Path(__file__).resolve().parents[1]
    cfg, archive, out = source.plan(project)
    assert cfg["asset"] == source.ASSET
    assert archive.path.name == "original_data_and_metada.zip"
    assert archive.size == 545_751_208 and archive.md5 == source.ASSET["md5"]
    assert out == project / source.OUT


def test_central_directory_checks_publisher_identity_before_indexing(tmp_path):
    path = tmp_path / "fixture.zip"
    with zipfile.ZipFile(path, "w") as stream:
        stream.writestr("p1/10.2.2025_c1/trial.mat", "fixture")
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    archive = source.RawArchive(path, path.stat().st_size, digest)
    rows = source.central_directory(archive)
    assert len(rows) == 1 and rows[0]["bytes"] == 7
    with pytest.raises(ValueError, match="publisher MD5"):
        source.central_directory(source.RawArchive(path, archive.size, "0" * 32))


def test_fixed_selection_keeps_missing_first_record_and_sorts_natural_ids():
    name = source.POLAR_HR_NAME
    rows = [f"root/p10/1.2.2025_c1/{name}", "root/p10/1.2.2025_c1/trial.mat",
            "root/p2/21.2.2025_c1/trial.mat", f"root/p2/21.2.2025_c1/{name}",
            "root/p2/4.2.2025_c1/trial.mat", "root/p2/4.2.2025_c1/unrelated.csv"]
    choices = source.select_first_record([dict(path=path) for path in rows])
    assert choices.status == "first_record_file_missing_or_ambiguous"
    assert choices.directory == "root/p2/4.2.2025_c1" and choices.hr_path is None
    rows += ["root/p2/28.2.2025_baseline/trial.mat", f"root/p2/28.2.2025_baseline/{name}"]
    baseline = source.select_first_record([dict(path=path) for path in rows])
    assert baseline.status == "selected" and baseline.directory == "root/p2/28.2.2025_baseline"


def test_author_rows_and_polar_independence_exclude_pulse(tmp_path):
    n, fs = 5000, 250
    t = np.arange(n) / fs
    matrix = np.zeros((35, n))
    matrix[0] = t
    held = np.repeat(np.sin(np.arange(n // 25) * .3), 25)
    matrix[1:17] = held
    matrix[17:33] = np.sin(2 * np.pi * 12 * t)
    matrix[33] = 123.  # Deliberately different from the independently reported chest rate.
    matrix[34, 2500:] = 1
    archive = io.BytesIO()
    savemat(archive, {"Out": matrix})
    archive.seek(0)
    mat = source.read_mat(archive)
    polar = source.read_polar_hr(io.BytesIO(b"timestamp;HR\n1730000000000;71\n1730000001000;72\n1730000002500;73\n"))
    summary = source.summarize_record(mat, polar)
    assert summary.polar["median_reported_bpm"] == 72
    assert summary.polar["median_positive_update_interval_s"] == 1.25
    assert summary.optical["all_channels_same_as_previous_fraction"] == pytest.approx(.96, abs=.001)
    assert summary.optical["median_interval_between_changes_export_samples"] == 25
    assert summary.timing["mat_grid_hz"] == pytest.approx(250)
    assert summary.timing["matrix_marker_transitions"] == 1 and not summary.timing["absolute_time_shared"]


def test_verified_reader_requires_matching_selection_and_opens_only_two_members(tmp_path, monkeypatch):
    fake = tmp_path / "fixture.zip"
    date = "p1/10.2.2025_c1"
    table = np.tile(np.sin(np.arange(400) / 250.), (35, 1))
    table[0] = np.arange(400) / 250.
    mat = io.BytesIO()
    savemat(mat, {"Out": table})
    with zipfile.ZipFile(fake, "w") as stream:
        stream.writestr(f"{date}/source.mat", mat.getvalue())
        stream.writestr(f"{date}/{source.POLAR_HR_NAME}", "timestamp,HR\n1730000000000,71\n1730000001000,72\n")
        stream.writestr(f"{date}/questionnaire.csv", "NEVER OPEN")
        stream.writestr("p2/10.2.2025_c1/source.mat", "NEVER OPEN")
    archive = source.RawArchive(fake, fake.stat().st_size, hashlib.md5(fake.read_bytes()).hexdigest())
    monkeypatch.setattr(source, "plan", lambda _: ({}, archive, tmp_path))
    choice = source.select_first_record(source.central_directory(archive))
    ledger = tmp_path / "selection_local.json"
    ledger.write_text(json.dumps(dict(archive_md5=archive.md5, selection=asdict(choice))))
    opened = []
    open_member = zipfile.ZipFile.open

    def track(archive_file, name, *args, **kwargs):
        opened.append(name)
        return open_member(archive_file, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", track)
    assert source.load_zenodo_autonomic_pilot(tmp_path).polar["median_reported_bpm"] == 71.5
    assert opened == [choice.mat_path, choice.hr_path]
    ledger.write_text(json.dumps({}))
    with pytest.raises(ValueError, match="frozen archive naming rule"):
        source.load_zenodo_autonomic_pilot(tmp_path)
    assert len(opened) == 2


def test_mat_v73_replays_the_same_documented_layout(tmp_path):
    payload = tmp_path / "v73.mat"
    t = np.arange(250) / 250
    table = np.tile(t, (35, 1))
    table[1:17] *= 2
    table[17:33] *= 3
    with h5py.File(payload, "w", userblock_size=512) as hdf:
        hdf["Out"] = table.T
        hdf["unrelated"] = np.arange(100)
    with payload.open("r+b") as stream:
        stream.write(b"MATLAB 7.3 MAT-file".ljust(124, b" ") + b"\x00\x02IM")
        stream.seek(0)
        time, eeg, optical, markers, rate = source.read_mat(stream)
    assert rate == pytest.approx(250)
    np.testing.assert_array_equal(time, t)
    np.testing.assert_array_equal(eeg[:, 0], 3 * t)
    np.testing.assert_array_equal(optical[:, 0], 2 * t)
    np.testing.assert_array_equal(markers, t)
