import io
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))

import fetch_open_mind_v5_1 as intake


class LocalArchive:
    def __init__(self, data):
        self.data = data
        self.calls = []

    def member_start(self, _member):
        return 0

    def read(self, offset, width):
        self.calls.append((offset, width))
        return self.data[offset:offset + width]


def test_scope_keeps_old_metadata_and_only_native_measurements():
    design, predecessor, _ = intake.settings()
    assert design["predecessor"] == intake.previous.CONFIG.name
    assert {role for roles in intake.BIDS_ROLES.values() for role in roles} >= {"channels", "events"}
    assert all("signal" not in roles for roles in intake.BIDS_ROLES.values())
    assert set(intake.NATIVE_ROLES["eeg"]) == {"curry_ceo", "curry_dap", "curry_rs3", "curry_dat"}
    assert set(intake.NATIVE_ROLES["nirs"]) == {"vendor_optical_txt", "vendor_optical_csv"}
    assert set(predecessor["scope"]["source_people"]["train"]).isdisjoint(
        predecessor["scope"]["source_people"]["validation"]
    )


def test_range_resume_redownloads_only_unverified_tail_and_checks_zip_crc(tmp_path):
    payload = bytes(range(256)) * 8
    archive = io.BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipped:
        zipped.writestr("signal", payload)
    with ZipFile(archive) as zipped:
        member = zipped.getinfo("signal")
    offset = member.header_offset + 30 + len(member.filename)
    compressed = archive.getvalue()[offset:offset + member.compress_size]
    source = LocalArchive(compressed)
    part = tmp_path / "member.part"
    part.write_bytes(compressed[:32] + b"aborted")
    intake.download_from_checkpoint(source, member, part, chunk_bytes=16)
    assert source.calls[0] == (32, 16)
    assert part.read_bytes() == compressed
    target = io.BytesIO()
    intake.verify_expanded(member, part, target)
    assert target.getvalue() == payload
    member.CRC ^= 1
    with pytest.raises(ValueError, match="ZIP CRC"):
        intake.verify_expanded(member, part, io.BytesIO())


def test_retained_plan_cannot_be_substituted(tmp_path):
    target = tmp_path / "planned.json"
    intake.preserve_exact(target, {"waveform": "registered"})
    with pytest.raises(ValueError, match="frozen acquisition artifact"):
        intake.preserve_exact(target, {"waveform": "unregistered"})
