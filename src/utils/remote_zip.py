"""Read the index and allowlisted members of a versioned public ZIP archive."""
from contextlib import contextmanager
from dataclasses import dataclass
import io
from pathlib import PurePosixPath
import struct
from urllib.error import URLError
from urllib.request import Request, urlopen
import time
import zipfile
import zlib


@dataclass(frozen=True)
class PublicZip:
    url: str
    size: int
    etag: str

    @contextmanager
    def response(self, start, width):
        """Require a matching byte-range response before reading any body."""
        if not 0 <= start < self.size or not 0 < width <= self.size - start:
            raise ValueError("public archive range outside the pinned length")
        stop = start + width - 1
        request = Request(self.url, headers={
            "Range": f"bytes={start}-{stop}",
            "If-Match": self.etag,
            "Accept-Encoding": "identity",
            "User-Agent": "PST-public-archive/1.0",
        })
        for attempt in range(5):
            try:
                response = urlopen(request, timeout=20)
                break
            except (OSError, URLError) as failure:
                if getattr(failure, "code", 0) in (401, 403, 404, 412) or attempt == 4:
                    raise
                time.sleep(attempt + 1)
        with response:
            expected_range = f"bytes {start}-{stop}/{self.size}"
            if (response.status != 206 or response.headers.get("Content-Range") != expected_range
                    or response.headers.get("ETag") != self.etag):
                raise ValueError("server did not return the requested pinned archive range")
            yield response

    def read(self, start, width):
        if width == 0:
            return b""
        with self.response(start, width) as response:
            value = response.read(width + 1)
        if len(value) != width:
            raise OSError("short public archive metadata read")
        return value

    def index(self):
        with zipfile.ZipFile(_MetadataFile(self)) as archive:
            entries = [row for row in archive.infolist() if not row.is_dir()]
        names = [row.filename for row in entries]
        if len(set(names)) != len(names):
            raise ValueError("ambiguous duplicate members in the public archive")
        return dict(zip(names, entries, strict=True))

    def member_start(self, info):
        fields = struct.unpack("<4s5H3L2H", self.read(info.header_offset, 30))
        signature, _, flags, method, *_, name_len, extra_len = fields
        if signature != b"PK\x03\x04" or method != info.compress_type or (flags & 1):
            raise ValueError("local member header disagrees with archive index")
        filename = self.read(info.header_offset + 30, name_len)
        encoding = "utf-8" if flags & 0x800 else "cp437"
        path = PurePosixPath(info.filename)
        if filename.decode(encoding) != info.filename or path.is_absolute() or ".." in path.parts:
            raise ValueError("invalid path identity in archive member header")
        return info.header_offset + 30 + name_len + extra_len

    def metadata(self, info, *, limit=100_000):
        if not 0 < info.file_size <= limit:
            raise ValueError("member exceeds bounded metadata read")
        output = io.BytesIO()
        self.write_member(info, output)
        return output.getvalue()

    def write_member(self, info, output):
        """Stream one member and verify its ZIP length and CRC using its central-directory record."""
        start = self.member_start(info)
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("unsupported compression for selected public asset")
        unzip = zlib.decompressobj(-zlib.MAX_WBITS) if info.compress_type == zipfile.ZIP_DEFLATED else None
        written = 0
        compressed = 0
        crc = 0
        with self.response(start, info.compress_size) as stream:
            for chunk in iter(lambda: stream.read(256 * 1024), b""):
                compressed += len(chunk)
                values = unzip.decompress(chunk) if unzip else chunk
                written += len(values)
                if written > info.file_size or compressed > info.compress_size:
                    raise ValueError("public member exceeds expected ZIP extent")
                crc = zlib.crc32(values, crc)
                output.write(values)
        if compressed != info.compress_size:
            raise OSError("truncated public member transfer")
        if (written != info.file_size or crc != info.CRC
                or (unzip is not None and (not unzip.eof or unzip.unused_data))):
            raise ValueError("public member failed full extent or CRC verification")


class _MetadataFile(io.RawIOBase):
    """Seek/read interface limited to the small reads ZipFile needs for indexing."""

    def __init__(self, archive):
        self.archive = archive
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, position, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.archive.size}[whence]
        new = origin + position
        if not 0 <= new <= self.archive.size:
            raise ValueError("ZIP metadata seek out of range")
        self.position = new
        return new

    def read(self, width=-1):
        remaining = self.archive.size - self.position
        width = remaining if width < 0 else min(remaining, width)
        if width > 2_000_000:
            raise ValueError("index exceeds the bounded public metadata budget")
        value = self.archive.read(self.position, width)
        self.position += len(value)
        return value
