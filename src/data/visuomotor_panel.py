"""Pinned original OSF cfdsz inputs and strictly prestimulus trial coordinates."""

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from urllib.parse import urlparse

import numpy as np
import requests
from urllib3.exceptions import HTTPError as TransportError

from .dlr_release import RemoteZip
from .mind_aux import _fields, _read, _sections, read_curry_events
from .visuomotor import eeg_timing


DATASET = "osf_cfdsz_visuomotor"
DIRECTORY = "https://api.osf.io/v2/nodes/cfdsz/files/osfstorage/662788f3d8960707481b163d/"
IDS = tuple(range(1, 25))
BLOCKS = (2, 5)
TRIALS = 172
EEG_WINDOW = (-2.5, -.5)
OPTICAL_WINDOW = (-13., -1.)
AUXILIARY = ("EKG", "Trigger")
MEMBER_SUFFIX = {"behavior": ".mat", "optical_1": "_P1.csv", "optical_2": "_P2.csv"}


@dataclass(frozen=True)
class EEGLayout:
    samples: int
    fs: float
    channels: int
    scalp: tuple[str, ...]

    @property
    def frame_bytes(self):
        return self.channels * 4

    def groups(self, chosen):
        return {region: [self.scalp.index(name) for name in names] for region, names in chosen.items()}


def read_label_groups(path):
    tables = _sections(_read(path), "LABELS", list_section=True)
    labels = {key: tuple(body.split()) for key, body in tables}
    if len(labels) != len(tables):
        raise ValueError("duplicate native Curry channel label list")
    return labels.get("LABELS", ()), labels.get("LABELS_OTHERS", ())


def read_layout(path, *, missing_m1_reference=None):
    header = _read(path)
    parameters = {}
    for name in ("DATA_PARAMETERS", "DEVICE_PARAMETERS"):
        sections = _sections(header, name)
        matches = [values for key, values in sections if key == name]
        if len(matches) != 1:
            raise ValueError(f"missing or duplicate original Curry {name}")
        parameters.update(_fields(matches[0]))
    required = dict(DataSampOrder="SAMP", DataByteOrder="INTEL", DataFormat="6",
                    NumLinesSkip="0", NumColumnsSkip="0", FrequencyDomain="0", DataUnit="uV",
                    CommonScale="1", CommonOffset="0")
    if any(parameters.get(key) != value for key, value in required.items()):
        raise ValueError("Curry source is outside the admitted native float32 µV layout")
    scalp, auxiliary = read_label_groups(path)
    spec = eeg_timing(Path(path))
    reference = set(missing_m1_reference or ())
    matches_standard = spec.channels == 34 and len(scalp) == 32 and (not reference or set(scalp) == reference)
    matches_missing_m1 = (spec.channels == 33 and len(scalp) == 31 and len(reference) == 32
                          and "M1" in reference and set(scalp) == reference - {"M1"})
    if (not (matches_standard or matches_missing_m1) or len(set(scalp)) != len(scalp)
            or auxiliary != AUXILIARY or parameters.get("NumChanThisGroup") != str(len(scalp))):
        raise ValueError("Curry scalp and auxiliary layout differs from the versioned source contract")
    return EEGLayout(spec.samples, spec.fs, spec.channels, scalp)


def retry_delay(header, attempt):
    if header:
        try:
            return max(0., float(header))
        except ValueError:
            try:
                return max(0., (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                pass
    return 2. ** attempt


def fetch(url, size=None, *, start=None, stop=None, expected_etag=None, object_sha256=None):
    """Read only exact approved HTTP object extents, retrying transient failures."""
    if size is not None and (size <= 0 or (start is not None and not 0 <= start <= stop < size)):
        raise ValueError("invalid approved transfer extent")
    headers = {"Accept-Encoding": "identity", "User-Agent": "PST-research-source/8.0"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{stop}"
    if size is not None:
        length = size if start is None else stop - start + 1
    for attempt in range(5):
        wait = retry_delay(None, attempt)
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(12, 95)) as response:
                if response.status_code in (408, 425, 429, 500, 502, 503, 504):
                    wait = retry_delay(response.headers.get("Retry-After"), attempt)
                    raise OSError(f"temporary HTTP {response.status_code}")
                if size is None:
                    response.raise_for_status()
                    return response.json()
                tag = response.headers.get("ETag")
                identity = Path(urlparse(response.url).path).name
                if (response.status_code != (200 if start is None else 206)
                        or (start is not None and response.headers.get("Content-Range")
                            != f"bytes {start}-{stop}/{size}")
                        or response.headers.get("Content-Length") != str(length)
                        or response.headers.get("Content-Encoding", "identity") != "identity"
                        or not tag or tag.startswith("W/")
                        or (expected_etag is not None and tag != expected_etag)
                        or (object_sha256 is not None and object_sha256 != identity)):
                    raise ValueError(f"unverified published HTTP identity or extent (status {response.status_code})")
                payload = response.raw.read(length + 1)
                if len(payload) != length:
                    raise OSError("truncated OSF transfer")
                receipt = dict(bytes=length, etag=tag, object_sha256=identity,
                               range=[start, stop] if start is not None else None,
                               sha256=sha256(payload).hexdigest(),
                               status=response.status_code)
                return payload, receipt
        except (requests.ConnectionError, requests.Timeout, OSError, TransportError):
            if attempt == 4:
                raise
            time.sleep(wait)
    raise AssertionError("unreachable")


def member_name(subject, role):
    return f"sub{subject}{MEMBER_SUFFIX[role]}"


def archive_index(source):
    def bounded(url, size, **kwargs):
        pinned = kwargs.pop("expected_etag", source["etag"])
        return fetch(url, size, expected_etag=pinned, object_sha256=source["sha256"], **kwargs)
    archive = RemoteZip.open(source["url"], source["size"], 100_000, fetch=bounded)
    return archive, bounded


def list_inventory(archive_sources):
    """Read official directory and ZIP central metadata; avoid all selected member bodies."""
    url = DIRECTORY + "?page%5Bsize%5D=100"
    candidates = {}
    while url:
        if not url.startswith(DIRECTORY):
            raise ValueError("unexpected next page for the pinned OSF native directory")
        page = fetch(url)
        for item in page["data"]:
            attrs = item["attributes"]
            match = re.fullmatch(r"sub([1-9][0-9]*)\.cdt(?:\.(ceo|dpa))?", attrs["name"])
            if not match or int(match[1]) not in IDS:
                continue
            role = match[2] or "cdt"
            key = (int(match[1]), role)
            path = f"/EEG/RAW/{attrs['name']}"
            digest = attrs["extra"]["hashes"]["sha256"]
            download = item["links"]["download"]
            revision = attrs["current_version"]
            if (key in candidates or attrs["materialized_path"] != path
                    or attrs["kind"] != "file" or attrs["provider"] != "osfstorage"
                    or not re.fullmatch(r"[a-f0-9]{64}", digest) or not attrs["size"] > 0
                    or revision != 1 or not download.startswith("https://osf.io/download/")):
                raise ValueError(f"unverified published native entry {path}")
            candidates[key] = dict(name=attrs["name"], path=path, id=item["id"], size=attrs["size"],
                                   sha256=digest, md5=attrs["extra"]["hashes"]["md5"],
                                   revision=revision, url=download + f"?revision={revision}")
        url = page["links"]["next"]

    central = {}
    archives = {}
    for name, source in archive_sources.items():
        archive, _ = archive_index(source)
        central[name] = {m.filename: m for m in archive.members}
        archives[name] = dict(source, central=archive.metadata)
    rows = []
    for subject in IDS:
        native = {role: candidates.get((subject, role)) for role in ("dpa", "ceo", "cdt")}
        pieces = {}
        for role, archive_id in (("behavior", "BEH"), ("optical_1", "NIR"), ("optical_2", "NIR")):
            name = member_name(subject, role)
            member = central[archive_id].get(name)
            pieces[role] = (dict(archive=archive_id, name=name, crc32=f"{member.CRC:08x}",
                                 size=member.file_size, compressed=member.compress_size,
                                 header_offset=member.header_offset) if member else None)
        files = dict(native, **pieces)
        rows.append(dict(subject=subject, split="train" if subject % 2 else "assessment",
                         files=files, missing_roles=[role for role, file in files.items() if file is None]))
    return dict(schema="osf_cfdsz_visuomotor_inventory_v1", dataset=DATASET,
                archives=archives, records=rows)


def source_bytes(layout, start, stop):
    """The half-open native sample window maps to an inclusive HTTP range."""
    if not 0 <= start < stop <= layout.samples:
        raise ValueError("outside continuous original EEG sample support")
    return start * layout.frame_bytes, stop * layout.frame_bytes - 1


def scalp_prefix(byte_view, layout, offset_samples, count):
    """Expose only the requested sample rows and scalp columns as floats."""
    if not 0 <= offset_samples or not 0 < count or (offset_samples + count) * layout.frame_bytes > byte_view.nbytes:
        raise ValueError("scalp prefix exceeds its verified native byte extent")
    return np.ndarray((count, len(layout.scalp)), dtype="<f4", buffer=byte_view,
                      offset=offset_samples * layout.frame_bytes, strides=(layout.frame_bytes, 4))


def response_blocks(path, layout, tags):
    """Qualify each original block independently against task tags and raw response codes."""
    events = read_curry_events(path, layout)
    starts, ends = (events[events[:, 1] == code, 0] for code in (252, 253))
    if len(starts) == 6:
        boundaries = [(a, ends[(ends > a) & (ends < ceiling)])
                      for a, ceiling in zip(starts, np.r_[starts[1:], layout.samples + 1], strict=True)]
    elif len(ends) == 6:
        boundaries = [(b, starts[(starts > floor) & (starts < b)])
                      for b, floor in zip(ends, np.r_[-1, ends[:-1]], strict=True)]
    else:
        raise ValueError("missing original task block marker lattice")
    result = {}
    for i, (anchor, others) in enumerate(boundaries):
        if len(others) != 1:
            result[i + 1] = dict(status="bad_eeg_block_boundaries")
            continue
        a, b = sorted((anchor, others[0]))
        inside = events[(events[:, 0] > a) & (events[:, 0] < b)]
        target = inside[(inside[:, 1] >= 81) & (inside[:, 1] <= 86)]
        response = inside[np.isin(inside[:, 1], [249, 250, 251])]
        if len(target) != TRIALS or not np.array_equal(target[:, 1] - 80, tags[i]):
            result[i + 1] = dict(status="bad_eeg_target_identity")
            continue
        # Native target samples stay identified even if one response edge is unpaired.
        response_sample = np.full(TRIALS, np.nan)
        response_code = np.zeros(TRIALS, dtype=np.int64)
        for j, onset in enumerate(target[:, 0]):
            stop = target[j + 1, 0] if j + 1 < TRIALS else b
            selected = response[(response[:, 0] > onset) & (response[:, 0] < stop)]
            if len(selected) == 1:
                response_sample[j], response_code[j] = selected[0]
        result[i + 1] = dict(status="ok", onset=target[:, 0], response_s=response_sample / layout.fs,
                             response_code=response_code, block_start=a, block_end=b)
    return result


def optical_anchors(marker, tags, fs=10.):
    """Pair exact native trial markers. Preserve complete independently numbered task blocks."""
    rest = np.flatnonzero(marker == 10)
    if len(rest) != 12:
        raise ValueError("expected six native optical rest-marker pairs")
    out = {}
    # Task follows each original rest pair and ends at the next rest start.
    for b, (a, z) in enumerate(zip(rest[1::2], np.r_[rest[2::2], len(marker)], strict=True)):
        row = marker[a:z]
        trial = a + np.flatnonzero((row >= 1) & (row <= 6))
        if len(trial) != 2 * TRIALS:
            continue
        trial = trial.reshape(TRIALS, 2)
        if all(np.array_equal(marker[trial[:, phase]], tags[b]) for phase in (0, 1)):
            out[b + 1] = (trial[:, 0] + 1) / fs
    return out


def clock_fits(response, optical):
    """Fit the published one-trial shift using only earlier qualifying blocks."""
    within = np.r_[0:42, 43:171]
    anchors = {}
    for block, record in response.items():
        if record["status"] != "ok" or block not in optical:
            continue
        eeg = record["response_s"][within]
        nir = optical[block][within + 1]
        keep = np.isfinite(eeg) & np.isfinite(nir)
        anchors[block] = (eeg[keep], nir[keep])
    out = {}
    for block in BLOCKS:
        history = [other for other in sorted(anchors) if other < block and len(anchors[other][0]) == len(within)]
        if block not in anchors or not history or len(anchors[block][0]) != len(within):
            out[block] = dict(status="incomplete_independent_clock_anchors", fitting_blocks=history,
                              retained_anchors=len(anchors.get(block, ([], []))[0]), planned_anchors=len(within))
            continue
        train_x = np.concatenate([anchors[earlier][0] for earlier in history])
        train_y = np.concatenate([anchors[earlier][1] for earlier in history])
        slope, offset = np.polyfit(train_x, train_y, 1)
        held_x, held_y = anchors[block]
        residual = (held_y - offset) / slope - held_x
        p95 = float(np.quantile(np.abs(residual), .95))
        status = "ok" if np.isfinite(p95) and slope > 0 and p95 <= .2 else "clock_p95_exceeds_threshold"
        out[block] = dict(status=status, fitting_blocks=history, fitting_anchors=len(train_x),
                          retained_anchors=len(residual), planned_anchors=len(within),
                          slope=float(slope), offset_s=float(offset), p95_abs_s=p95,
                          maximum_abs_s=float(np.max(np.abs(residual))),
                          median_signed_s=float(np.median(residual)),
                          residual_s=residual.tolist())
    return out


def eeg_prefix(onset, layout):
    left, right = (int(round(t * layout.fs)) for t in EEG_WINDOW)
    return int(onset) + left, int(onset) + right


def optical_prefix(grid, stim, fit):
    """Invert the earlier-block map and select exact half-open EEG-clock bounds."""
    slope, offset = fit["slope"], fit["offset_s"]
    bounds = (stim + np.asarray(OPTICAL_WINDOW)) * slope + offset
    lo, hi = map(int, np.searchsorted(grid, bounds, side="left"))
    if lo < hi:
        z = (grid[lo:hi] - offset) / slope - stim
        # Recheck after inverse arithmetic so an exact right edge never enters.
        a, b = np.searchsorted(z, OPTICAL_WINDOW, side="left")
        return slice(lo + a, lo + b), z[a:b]
    return slice(lo, hi), np.empty(0)
