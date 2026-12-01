from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import audit_open_dlr_alignment as audit
from src.data import dlr_release as dlr


def test_range_directory_and_allowed_member_never_fetch_the_waveform():
    file = BytesIO()
    with ZipFile(file, "w", compression=ZIP_DEFLATED) as zipped:
        zipped.writestr("01.vmrk", "[Marker Infos]\nMk1=Stimulus,S  2,3,1,0\n")
        zipped.writestr("01.eeg", bytes(np.random.default_rng(17).integers(256, size=10000, dtype=np.uint8)))
    stream = file.getvalue()
    requests = []

    def fetch(url, total, *, start, stop, expected_etag=None):
        assert total == len(stream) and 0 <= start <= stop < total
        requests.append((start, stop))
        return stream[start:stop + 1], {"etag": "m"}

    archive = dlr.RemoteZip.open("https://osf.io/download/mr5y3/", len(stream), 10000, fetch)
    entries = audit.selected_members(archive, audit.EEG_MEMBER)
    assert entries == {"01": "01.vmrk"}
    before = len(requests)
    with pytest.raises(ValueError, match="declared role"):
        archive.member("01.eeg", 100, 100, fetch)
    assert len(requests) == before
    raw = archive.member(entries["01"], 100, 100, fetch)[0]
    events, segments = dlr.brainvision_markers(raw)
    assert events == [{"type": "Stimulus", "code": "S 2", "sample": 3, "duration_samples": 1}]
    assert segments == 0


def test_optical_reader_uses_geometry_and_event_times_without_access_to_sample_data():
    storage = BytesIO()
    with h5py.File(storage, "w") as file:
        nirs = file.create_group("nirs")
        tags = nirs.create_group("metaDataTags")
        tags["TimeUnit"], tags["LengthUnit"], tags["Name"] = b"s", b"cm", b"unneeded"
        probe = nirs.create_group("probe")
        probe["sourcePos3D"] = [[0., 0., 0.]]
        probe["detectorPos3D"] = [[.8, 0., 0.], [3., 0., 0.]]
        probe["wavelengths"] = [760., 850.]
        observed = nirs.create_group("data1")
        observed["time"] = np.arange(100) / 10
        observed.create_dataset("dataTimeSeries", shape=(100, 4), dtype="float64",
                                external=[("fixture-raw-file-does-not-exist", 0, 100 * 4 * 8)])
        for index, (site, color) in enumerate(((1, 1), (1, 2), (2, 1), (2, 2)), 1):
            m = observed.create_group(f"measurementList{index}")
            m["sourceIndex"], m["detectorIndex"], m["wavelengthIndex"], m["dataType"] = 1, site, color, 1
        stim = nirs.create_group("stim1")
        stim["name"] = b"2"
        stim["data"] = [[1.1, 0., 1.], [2.5, 0., 1.], [4.1, 0., 1.]]
    report = dlr.inspection(storage.getvalue())
    assert [x["distance_mm"] for x in report["pairs"]] == [8., 30.]
    assert [x["short_below_15mm"] for x in report["pairs"]] == [True, False]
    events = [{"code": "S 2", "sample": q} for q in (501, 1201, 2001)]
    info, matches = audit.marker_comparison(events, report, 500)
    assert matches == {"S 2": "stim1"}
    assert info[0]["max_drift_adjusted_residual_s"] < 1e-12
    assert audit.marker_comparison(events[:-1], report, 500)[1] == {}
