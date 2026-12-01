"""Public read guards, SNIRF coordinates and dual-color conversion on synthetic files."""
import json

import h5py
import numpy as np
import pandas as pd
import pytest

from src.data import get_dataset_registration, load_cmx_record
from src.data import cmx7_mm as cmx
from src.data.homer2_preprocessing import DEFAULT_EXTINCTION_COEFFICIENTS
from src.utils.io import file_sha256


def _fixture(root, subject="sub-001"):
    base = root / get_dataset_registration(cmx.DATASET).default_root
    paths = {r: base / cmx._asset_path(subject, "nirs", r) for r in cmx.ROLES}
    paths["signal"].parent.mkdir(parents=True)
    wavelengths = (850, 760)
    columns = [(a, b, w) for a, b in cmx.PAIR_KEYS for w in wavelengths]
    pd.DataFrame([dict(name=f"Ch{i // 2 + 1}", type="NIRSCWAMPLITUDE", source=a, detector=b,
                       wavelength_nominal=w, units="V", short_channel="false")
                  for i, (a, b, w) in enumerate(columns)]).to_csv(paths["channels"], sep="\t", index=False)
    pd.DataFrame(dict(onset=np.r_[25., 26. + 2.5 * np.arange(72)], duration=np.r_[.5, np.full(72, 1.5)],
                      trial_type=["start"] + ["target"] * 72)).to_csv(paths["events"], sep="\t", index=False)
    time = np.arange(2151) / 10
    paths["metadata"].write_text(json.dumps(dict(TaskName=cmx.TASK, NIRSChannelCount=16, SamplingFrequency=10,
                                                 RecordingDuration=215.1)))
    with h5py.File(paths["signal"], "w") as f:
        f["nirs/probe/sourceLabels"] = [a.encode() for a, _ in cmx.PAIR_KEYS]
        f["nirs/probe/detectorLabels"] = [b"D1", b"D2", b"D3", b"D4"]
        f["nirs/probe/wavelengths"] = cmx.WAVELENGTHS
        f["nirs/probe/detectorPos2D"] = [[.4, .6], [-.4, .6], [.4, 0.], [-.4, 0.]]
        f["nirs/metaDataTags/TimeUnit"] = b"unknown"
        f["nirs/data1/time"] = time
        f["nirs/data1/dataTimeSeries"] = np.ones((len(time), len(columns)))
        for i, (source, detector, wavelength) in enumerate(columns, start=1):
            group = f.create_group(f"nirs/data1/measurementList{i}")
            group["dataType"] = 1
            group["sourceIndex"] = int(source[1:])
            group["detectorIndex"] = int(detector[1:])
            group["wavelengthIndex"] = cmx.WAVELENGTHS.index(wavelength) + 1
    manifest = base / "source_manifest.json"
    _receipt(manifest, paths, subject)
    return manifest, paths


def _receipt(manifest, paths, subject, **kwargs):
    data = dict(
        dataset_id=cmx.DATASET, schema=cmx.SCHEMA, task=cmx.TASK, session=cmx.SESSION, status="completed",
        release=dict(base_url=cmx.RELEASE_URL, origin="OpenNeuro ds007554 v1.0.0",
                     mirror="NEMAR on007554 v1.0.0", license="CC0"),
        scope=dict(session=cmx.SESSION, task=cmx.TASK, participants=[1, 30], inclusion="healthy_public",
                   excluded_both=[8], unusable_eeg=[10, 11, 12, 13, 14],
                   excluded_eeg_technical_validation=[17, 19]),
        subjects=[{"subject": p, "eligible": ["nirs"] if p == subject else [],
                   "available": ["nirs"] if p == subject else []} for p in cmx.PARTICIPANTS],
        assets=[dict(subject=subject, modality="nirs", role=role,
                     path=str(p.relative_to(manifest.parent)),
                     url=cmx.RELEASE_URL + str(p.relative_to(manifest.parent)),
                     bytes=p.stat().st_size, sha256=file_sha256(p)) for role, p in paths.items()]
    )
    data.update(kwargs)
    manifest.write_text(json.dumps(data))


def test_public_reader_decodes_native_coordinates(tmp_path):
    _, _ = _fixture(tmp_path)
    record = load_cmx_record(tmp_path, "sub-001", split="calibration")
    assert (record.subject, record.split, record.fnirs.unit) == ("sub-001", "calibration", "relative_Hb_repo_approximation")
    assert record.eeg is None
    assert record.fnirs.regions == ("PFC",) * 8 + ("SMC",) * 8
    assert record.fnirs.pair_names[8] == "S9_D3"
    assert record.provenance["hardware_offset_s"] is None
    assert len(record.events) == 73
    assert np.isclose(record.fnirs.measurement["sample_rate_hz"], 10)
    assert record.fnirs.valid_mask.all()
    np.testing.assert_array_equal(record.fnirs.values, np.zeros_like(record.fnirs.values))


def test_scope_and_altered_receipt_fail_before_waveform(tmp_path, monkeypatch):
    manifest, _ = _fixture(tmp_path)
    monkeypatch.setattr(cmx, "_read_nirs", lambda *_: pytest.fail("read before scope validation"))
    with pytest.raises(ValueError, match="registered subject and assessment partition"):
        load_cmx_record(tmp_path, "sub-001", split="development")
    with pytest.raises(ValueError, match="registered subject and assessment partition"):
        load_cmx_record(tmp_path, "sub-001", split="test")
    with pytest.raises(ValueError, match="lacks eligible nirs and eeg"):
        load_cmx_record(tmp_path, "sub-001", split="calibration", include_eeg=True)
    bad = json.loads(manifest.read_text())
    bad["assets"][0]["url"] = "https://example.invalid/foreign.edf"
    manifest.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="source URI"):
        load_cmx_record(tmp_path, "sub-001", split="calibration")


@pytest.mark.parametrize("field,value", [("units", "uM"), ("type", "NIRSHBO"), ("short_channel", "true")])
def test_bad_modality_units_flags_fail_before_waveform(tmp_path, monkeypatch, field, value):
    manifest, paths = _fixture(tmp_path)
    columns = pd.read_csv(paths["channels"], sep="\t", dtype=str)
    columns.loc[0, field] = value
    columns.to_csv(paths["channels"], sep="\t", index=False)
    _receipt(manifest, paths, "sub-001")
    monkeypatch.setattr(cmx, "_read_nirs", lambda *_: pytest.fail("read before channel validation"))
    with pytest.raises(ValueError, match="long-separation CW intensity in V"):
        load_cmx_record(tmp_path, "sub-001", split="calibration")


def test_masked_dual_color_transform_recovers_known_waveforms():
    time = np.arange(350) / 10
    relative = np.zeros((len(time), 2, 2))
    relative[250:, 0, 0] = np.linspace(0, .04, 100)
    relative[250:, 0, 1] = -relative[250:, 0, 0] / 2
    extinction = np.array([DEFAULT_EXTINCTION_COEFFICIENTS[w] for w in cmx.WAVELENGTHS])
    optical = np.exp(-(relative @ extinction.T) * 18)
    optical[25, 1, 1] = -1          # Well before baseline.
    optical[260, 0, 0] = np.nan
    optical[210, 1, 1] = 0          # Inside pair's required pre-task reference.
    values, mask, meta = cmx.optical_to_relative_hb(time, optical, 25.)
    assert meta["baseline"]["seconds"] == [20., 25.]
    assert not mask[260, 0].any()
    assert not mask[:, 1].any()
    assert np.isnan(values[~mask]).all()
    np.testing.assert_allclose(values[mask], relative[mask], atol=1e-13)
