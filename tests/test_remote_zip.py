import io
import zipfile

import pytest

from src.utils import remote_zip


class Response(io.BytesIO):
    def __init__(self, payload, headers, status=206):
        super().__init__(payload)
        self.headers = headers
        self.status = status


def test_range_index_and_bounded_member(monkeypatch):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("permitted/trial_events.tsv", "time\tlabel\n0\tstart\n")
        archive.writestr("other/waveform.eeg", b"outside scope")
    zipped = raw.getvalue()
    tag = '"verified"'

    def mock(request, timeout):
        assert request.get_header("If-match") == tag
        start, stop = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        return Response(zipped[start:stop+1], {
            "Content-Range": f"bytes {start}-{stop}/{len(zipped)}",
            "ETag": tag,
        })

    monkeypatch.setattr(remote_zip, "urlopen", mock)
    source = remote_zip.PublicZip("https://example.org/open-v4.zip", len(zipped), tag)
    index = source.index()
    assert set(index) == {"permitted/trial_events.tsv", "other/waveform.eeg"}
    member = index["permitted/trial_events.tsv"]
    assert source.metadata(member) == b"time\tlabel\n0\tstart\n"
    with pytest.raises(ValueError, match="bounded"):
        source.metadata(member, limit=10)
    member.CRC ^= 1
    with pytest.raises(ValueError, match="CRC"):
        source.metadata(member)


def test_public_range_does_not_consume_full_archive_on_server_fallback(monkeypatch):
    class WholeArchive(Response):
        def read(self, *args):
            pytest.fail("a full archive response must not be consumed")

    monkeypatch.setattr(remote_zip, "urlopen", lambda *a, **k: WholeArchive(b"whole", {}, 200))
    source = remote_zip.PublicZip("https://example.org/open-v4.zip", 50, "tag")
    with pytest.raises(ValueError, match="pinned archive range"):
        source.read(0, 2)
