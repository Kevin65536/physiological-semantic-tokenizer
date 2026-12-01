import importlib
import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
fetch = importlib.import_module("fetch_open_cmx")


def test_publisher_exclusion_is_optical_specific_and_no_other_task_is_admitted(monkeypatch):
    def list_complete(directory):
        subject, session, modality, _ = directory.split("/")
        task = f"{subject}_{session}_task-mentalarithmetic"
        unrelated = f"{subject}_{session}_task-nback"
        assets = fetch.config()["assets"][modality]
        return {name: 100 for name in [*(f"{task}_{suffix}" for suffix in assets),
                                        *(f"{unrelated}_{suffix}" for suffix in assets),
                                        f"{subject}_{session}_optodes.tsv"]}
    monkeypatch.setattr(fetch, "listing", list_complete)
    suspect, assets = fetch.record_assets(fetch.config(), 10)
    assert suspect["eligible"] == ["nirs"]
    assert suspect["reasons"]["eeg"] == "publisher_EEG_device_issue"
    assert len(assets) == 5
    assert {field["role"] for field in assets} == {"signal", "events", "channels", "metadata", "geometry"}
    assert all("nback" not in field["path"] and field["modality"] == "nirs" for field in assets)
    assert fetch.record_assets(fetch.config(), 8)[1] == []


def test_install_resumes_only_for_identical_pinned_bytes(tmp_path, monkeypatch):
    class Payload(io.BytesIO):
        headers = {}

        def geturl(self):
            return fetch.URL + relative

    monkeypatch.setattr(fetch, "DATA", tmp_path / "data")
    monkeypatch.setattr(fetch, "OUT", tmp_path / "run")
    relative = "sub-001/ses-01/nirs/sub-001_ses-01_task-mentalarithmetic_nirs.snirf"
    row = dict(path=relative, bytes=8, url=fetch.URL + relative)
    monkeypatch.setattr(fetch, "request", lambda *_a: _a[-1](Payload(b"ABCDEFGH")))
    receipt = fetch.install(row, None)
    assert fetch.install(row, receipt) == receipt
    (fetch.DATA / relative).unlink()
    monkeypatch.setattr(fetch, "request", lambda *_a: _a[-1](Payload(b"87654321")))
    with pytest.raises(ValueError, match="source bytes changed"):
        fetch.install(row, receipt)
    assert not (fetch.DATA / relative).exists()


def test_offloaded_source_keys_encode_size_and_checksum():
    prefix = "https://nemar.s3.us-east-2.amazonaws.com/on007554/objects/SHA256E-s"
    key = "a" * 64
    assert fetch.vendor_object(prefix + "900--" + key + ".edf?X-Amz-Signature=opaque") == (900, key)
    with pytest.raises(ValueError, match="unrecognized"):
        fetch.vendor_object(prefix.replace("nemar.", "different.") + "900--" + key)
