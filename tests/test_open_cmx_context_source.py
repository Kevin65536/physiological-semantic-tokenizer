import importlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
source = importlib.import_module("fetch_open_cmx_context")


def test_source_scope_keeps_held_people_from_prior_calibration_and_train():
    valid = {"train": {"people": [1, 2, 18], "sessions": ["ses-01", "ses-02"]},
             "validation": {"people": [7, 9], "sessions": ["ses-03"]}}
    source.check_scope(valid)
    for invalid in ([2, 7], [3, 7], [7, 10]):
        with pytest.raises(ValueError, match="unregistered"):
            source.check_scope(dict(valid, validation=dict(valid["validation"], people=invalid)))


def test_reused_v1_source_is_hashed_read_only(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    raw = root / "a.edf"
    raw.write_bytes(b"known")
    path = "a.edf"
    pinned = {path: {"sha256": source.file_sha256(raw)}}
    asset = {"path": path, "bytes": 5, "origin": "verified_v1_MA"}
    monkeypatch.setattr(source, "DATA", root)
    monkeypatch.setattr(source, "receive", lambda *_args: pytest.fail("read-only source must never be fetched"))
    assert source.retrieve(asset, pinned)["sha256"] == pinned[path]["sha256"]
    raw.write_bytes(b"other")
    with pytest.raises(ValueError, match="read-only"):
        source.retrieve(asset, pinned)


def test_prescribed_public_assets_exclude_other_task_and_behavior(monkeypatch):
    current = source.record("train", 1, "ses-01")

    def listing(directory):
        modality = directory.rstrip("/").rsplit("/", 1)[-1]
        raw = "sub-001_ses-01_task-"
        return {raw + t + "_" + suffix: 190 for t in (*source.TASKS, "nback")
                for suffix in source.ASSET_SUFFIXES[modality].values()}

    monkeypatch.setattr(source.ma_source, "listing", listing)
    rows = source.list_assets(current)
    assert len(rows) == 18
    assert {row["task"] for row in rows} == set(source.TASKS)
    assert {(row["modality"], row["task"]) for row in rows if row["modality"] == "beh"} == {("beh", "nbackarithmetic")}
