import importlib
from pathlib import Path
import sys
from zipfile import ZipInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
source = importlib.import_module("fetch_open_mind")


def test_source_versions_and_participant_and_acquisition_disjointness():
    cfg, _ = source.settings()
    groups = cfg["scope"]["source_people"]
    assert set(groups["train"]).isdisjoint(groups["validation"])
    assert len(groups["train"]) == 13 and len(groups["validation"]) == 6
    assert all(x not in groups["train"] + groups["validation"] for x in source.MANUAL)
    assert set(source.RUNS["train"]).isdisjoint(source.RUNS["validation"])


def test_only_same_run_pilot_curry_headers_are_allowed():
    index = {}
    for tag in ("01", "02"):
        for suffix in ("ceo", "rs3", "dap", "dat"):
            name = f"MIND_BIDS/sourcedata/sub-01/eeg/sub-01_task-mi2d_run-{tag}.{suffix}"
            member = ZipInfo(name)
            member.file_size = 10
            member.compress_size = 8
            member.CRC = 4
            index[name] = member
    chosen = source.curry_metadata(index, "sub-01", "run-01")
    assert {Path(x["path"]).suffix for x in chosen} == {".ceo", ".rs3", ".dap"}
    assert {Path(x["path"]).stem for x in chosen} == {"sub-01_task-mi2d_run-01"}
    with pytest.raises(ValueError, match="could not be joined"):
        source.curry_metadata(index, "sub-01", "run-03")


def test_supplements_require_same_record_and_pin_all_raw_members():
    cfg, _ = source.settings()
    spec = source.supplement_settings(cfg)
    record = spec["record"]
    entries = spec["vendor_optical"]["assets"] + spec["curry"]["assets"]
    index = {}
    for row in entries:
        member = ZipInfo(row["path"])
        member.file_size, member.compress_size = row["bytes"], row["compressed_bytes"]
        member.CRC = int(row["archive_crc32"], 16)
        index[member.filename] = member
    for extension in ("ceo", "dap", "rs3"):
        name = f"MIND_BIDS/sourcedata/sub-01/eeg/sub-01_task-mi2d_run-01.{extension}"
        member = ZipInfo(name)
        member.file_size, member.compress_size, member.CRC = 10, 8, 42
        index[name] = member
    pilot = dict(status="completed", acquisition="pilot", records=[record],
                 assets=source.curry_metadata(index, "sub-01", "run-01"))
    selected = source.supplement_assets(index, spec, pilot)
    assert set(selected) == {"vendor_optical", "curry"}
    assert len(selected["vendor_optical"]) == 2 and len(selected["curry"]) == 4
    changed = dict(pilot, records=[dict(record, run="run-02")])
    with pytest.raises(ValueError, match="primary source pilot"):
        source.supplement_assets(index, spec, changed)
    index[entries[0]["path"]].CRC = 1
    with pytest.raises(ValueError, match="pinned source version"):
        source.supplement_assets(index, spec, pilot)
