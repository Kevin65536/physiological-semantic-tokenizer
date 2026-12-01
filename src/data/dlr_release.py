"""Bounded raw DLR member access and metadata-only EEG/SNIRF timing inspection."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
import re
import struct
from time import sleep
from urllib.parse import urlparse
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import zlib

import h5py
import numpy as np
import requests
from urllib3.exceptions import HTTPError as TransportError


ALLOWED_ORIGIN = re.compile(r"^https://osf\.io/download/[a-z0-9]{5}/$")
ALLOWED_EVENT = re.compile(r"^\s*[SR]\s*\d{1,4}\s*$")
PLAIN_NAME = re.compile(r"^[A-Za-z0-9_.() /-]+$")


def fetch_bytes(url, size, *, start=None, stop=None, expected_etag=None):
    """Read exactly the declared metadata length or an authenticated-size range."""
    if not ALLOWED_ORIGIN.fullmatch(url) or size <= 0:
        raise ValueError("unexpected author-release endpoint or size")
    headers = {"Accept-Encoding": "identity"}
    length = size
    if start is not None:
        if not 0 <= start <= stop < size:
            raise ValueError("out-of-archive byte range")
        length = stop - start + 1
        headers["Range"] = f"bytes={start}-{stop}"
    for attempt in range(3):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(8, 20)) as response:
                if response.status_code in (408, 429, 500, 502, 503, 504):
                    raise requests.HTTPError("temporary public download failure")
                if start is not None:
                    expected = f"bytes {start}-{stop}/{size}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("origin did not return the exact requested partial range")
                elif response.status_code != 200:
                    raise ValueError("origin metadata file is unavailable")
                etag = response.headers.get("ETag")
                if expected_etag is not None and etag != expected_etag:
                    raise ValueError("public archive changed during the bounded read")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("unverified network encoding or range")
                content = response.raw.read(length + 1)
                if len(content) != length:
                    raise ValueError("returned bytes do not match declared boundary")
                host = urlparse(response.url).hostname
                return content, dict(etag=etag, host=host, bytes=length,
                                     range=None if start is None else [start, stop])
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError, OSError, TransportError):
            if attempt == 2:
                raise RuntimeError("public source request failed after three bounded attempts") from None
            sleep(1 + attempt)
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class RemoteZip:
    url: str
    size: int
    etag: str
    members: tuple
    metadata: dict

    @classmethod
    def open(cls, url, size, directory_limit, fetch=fetch_bytes):
        tail, record = fetch(url, size, start=size - 22, stop=size - 1)
        magic, disk, central_disk, disk_files, count, length, offset, comment = struct.unpack("<4s4H2IH", tail)
        if (magic != b"PK\x05\x06" or disk or central_disk or disk_files != count or not count
                or comment or not 0 < length <= directory_limit or offset + length != size - 22
                or not record["etag"]):
            raise ValueError("unsupported or oversized ZIP central directory")
        directory, remote = fetch(url, size, start=offset, stop=offset + length - 1, expected_etag=record["etag"])
        patched = struct.pack("<4s4H2IH", magic, 0, 0, count, count, length, 0, 0)
        with ZipFile(BytesIO(directory + patched)) as compressed:
            names = compressed.infolist()
        if (len(names) != count or len({m.filename for m in names}) != count
                or any(not PLAIN_NAME.fullmatch(m.filename) or PurePosixPath(m.filename).is_absolute()
                       or ".." in PurePosixPath(m.filename).parts for m in names)):
            raise ValueError("unverified ZIP member inventory")
        metadata = dict(original_bytes=size, etag=record["etag"], directory_offset=offset, directory=remote,
                        directory_sha256=sha256(directory).hexdigest(), member_count=count)
        return cls(url, size, record["etag"], tuple(names), metadata)

    def member(self, name, compressed_limit, expanded_limit, fetch=fetch_bytes):
        entries = [member for member in self.members if member.filename == name]
        if len(entries) != 1:
            raise ValueError("member is outside the reviewed archive inventory")
        item = entries[0]
        if (not 0 < item.compress_size <= compressed_limit or not 0 < item.file_size <= expanded_limit
                or item.flag_bits & 1 or item.compress_type not in (ZIP_STORED, ZIP_DEFLATED)):
            raise ValueError("member exceeds its declared role or uses unsupported encoding")
        at = item.header_offset
        header, meta = fetch(self.url, self.size, start=at, stop=at + 29, expected_etag=self.etag)
        magic, version, flags, codec, tm, dt, _, _, _, names, extra = struct.unpack("<4s5H3I2H", header)
        if (magic != b"PK\x03\x04" or flags != item.flag_bits or codec != item.compress_type
                or names != len(item.filename.encode("utf-8")) or extra > 4096):
            raise ValueError("local ZIP member and central directory disagree")
        begin = at + 30 + names + extra
        if begin + item.compress_size > self.metadata["directory_offset"]:
            raise ValueError("member overlaps directory or exceeds approved archive")
        payload, download = fetch(self.url, self.size, start=begin, stop=begin + item.compress_size - 1,
                                  expected_etag=self.etag)
        if codec == ZIP_DEFLATED:
            decoder = zlib.decompressobj(-15)
            body = decoder.decompress(payload, expanded_limit + 1)
            if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
                raise ValueError("incomplete or oversized ZIP member expansion")
        else:
            body = payload
        check = f"{zlib.crc32(body):08x}"
        if len(body) != item.file_size or check != f"{item.CRC:08x}":
            raise ValueError("raw member checksum or length mismatch")
        return body, dict(member=name, raw_bytes=len(body), crc32=check, sha256=sha256(body).hexdigest(),
                          header=meta, payload=download)


def brainvision_markers(payload):
    """Extract only published in-record samples and pseudonymous event codes."""
    in_markers = False
    seen_marker_section = False
    segments = 0
    rows = []
    for line in payload.decode("utf-8-sig", errors="replace").splitlines():
        if line.startswith("["):
            in_markers = line.strip() == "[Marker Infos]"
            seen_marker_section |= in_markers
        if not in_markers or not re.match(r"^Mk\d+=", line):
            continue
        fields = line.split("=", 1)[1].split(",")
        kind, name = fields[:2]
        if kind == "New Segment":
            segments += 1
            continue
        if kind not in ("Stimulus", "Response") or not ALLOWED_EVENT.fullmatch(name):
            continue
        sample, length = (int(value) for value in fields[2:4])
        if sample < 1 or length < 0:
            raise ValueError("invalid published BrainVision marker coordinate")
        rows.append(dict(type=kind, code=" ".join(name.split()), sample=sample, duration_samples=length))
    if not seen_marker_section or any(a["sample"] > b["sample"] for a, b in zip(rows, rows[1:])):
        raise ValueError("missing or unordered BrainVision marker metadata")
    return rows, segments


def _string(group, name):
    field = group[name][()]
    if np.ndim(field):
        if np.size(field) != 1:
            raise ValueError("invalid SNIRF metadata string")
        field = np.asarray(field).item()
    return field.decode("ascii") if isinstance(field, bytes) else str(field)


def _records(group, name):
    return sorted((key for key in group if re.fullmatch(name + r"\d+", key)),
                  key=lambda key: int(key.removeprefix(name)))


def inspection(payload):
    """Read only timing, stimulus, measurement-list and probe geometry metadata."""
    with h5py.File(BytesIO(payload), "r") as file:
        group_name = "nirs" if "nirs" in file else "nirs1"
        nirs = file[group_name]
        tag = nirs["metaDataTags"]
        time_unit = _string(tag, "TimeUnit")
        length_unit = _string(tag, "LengthUnit")
        if time_unit != "s" or length_unit not in ("mm", "cm", "m"):
            raise ValueError("unsupported SNIRF clock or physical unit")
        probe = nirs["probe"]
        source = np.asarray(probe["sourcePos3D"])
        detector = np.asarray(probe["detectorPos3D"])
        wave = np.asarray(probe["wavelengths"])
        factor = {"mm": 1, "cm": 10, "m": 1000}[length_unit]
        if (source.ndim != 2 or source.shape[-1] != 3 or detector.ndim != 2
                or detector.shape[-1] != 3 or len(wave) != 2 or not np.isfinite(source).all()
                or not np.isfinite(detector).all() or not np.isfinite(wave).all()):
            raise ValueError("unverified two-wavelength probe geometry")
        if _records(nirs, "data") != ["data1"]:
            raise ValueError("a single native optical time base is required")
        block = nirs["data1"]
        time = np.asarray(block["time"], dtype=float).reshape(-1)
        shape = block["dataTimeSeries"].shape
        if time.shape != (shape[0],) or not 2 < len(time) <= 500000 or not np.all(np.diff(time) > 0):
            raise ValueError("unexpected SNIRF sample clock or monotonicity")
        offsets = np.diff(time)
        lists = _records(block, "measurementList")
        if len(lists) != shape[1]:
            raise ValueError("optical data columns and measurement descriptions disagree")
        channel = Counter()
        for key in lists:
            member = block[key]
            s, d, w = (int(np.asarray(member[name]).item())
                       for name in ("sourceIndex", "detectorIndex", "wavelengthIndex"))
            kind = int(np.asarray(member["dataType"]).item())
            if not 1 <= s <= len(source) or not 1 <= d <= len(detector) or not 1 <= w <= len(wave) or kind != 1:
                raise ValueError("measurement list has an unsupported position, wavelength or data kind")
            channel[s, d, w] += 1
        pairs = []
        for s, d in sorted({(s, d) for s, d, w in channel}):
            if any(channel[s, d, w] != 1 for w in range(1, len(wave) + 1)):
                raise ValueError("a source-detector pair has incomplete wavelength support")
            distance = float(np.linalg.norm(source[s - 1] - detector[d - 1]) * factor)
            pairs.append(dict(source=s, detector=d, distance_mm=distance,
                              short_below_15mm=0 < distance < 15))
        stimuli = {}
        for path in _records(nirs, "stim"):
            group = nirs[path]
            name = _string(group, "name")
            if not re.fullmatch(r"[A-Za-z0-9 _-]{1,24}", name):
                raise ValueError("unexpected stimulus-code label")
            data = np.asarray(group["data"], dtype=float)
            if (data.ndim != 2 or not 3 <= data.shape[1] <= 10 or len(data) > 10000
                    or not np.isfinite(data).all() or (np.diff(data[:, 0]) < 0).any()):
                raise ValueError("unverified SNIRF stimulus timing data")
            stimuli[path] = dict(code=name, columns=data.shape[1], onset_s=data[:, 0].tolist(),
                                 duration_s=data[:, 1].tolist(), value=data[:, 2].tolist())
    return dict(samples=len(time), columns=shape[1], first_sample_s=float(time[0]), last_sample_s=float(time[-1]),
                median_interval_s=float(np.median(offsets)), interval_max_deviation_s=float(np.max(np.abs(
                    offsets - np.median(offsets)))), wavelengths_nm=wave.tolist(), pairs=pairs,
                time_unit=time_unit, geometry_unit=length_unit, stimuli=stimuli)
