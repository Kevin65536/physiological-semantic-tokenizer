"""Boundary and readers for the first authorized Zenodo autonomic record."""

from dataclasses import dataclass
import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np
from scipy.io import loadmat
from scipy.signal import welch
import yaml

from .registry import get_dataset_registration, require_dataset_loader


DATASET = "zenodo_17735692_autonomic"
EXPERIMENT_ID = "TK-OPEN-ZENODO-AUTONOMIC-PILOT-v1"
CONFIG = Path("experiments/configs/physiology_semantic_tokenizer/open_zenodo_autonomic_pilot_v1.yaml")
OUT = Path("experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v6/zenodo_autonomic_pilot")
ASSET = dict(name="original_data_and_metada.zip",
             official_url="https://zenodo.org/api/records/17735692/files/original_data_and_metada.zip/content",
             bytes=545_751_208, md5="3e06129daae87d25fdf7fe9a94aefc3a")
POLAR_HR_NAME = "HR_EC_71_B1_97_83_8E.csv"
PARTICIPANT = re.compile(r"p(\d+)$", re.IGNORECASE)
DATED_RECORD = re.compile(r"(\d{1,2})\.(\d{1,2})\.(\d{4})(?:[_ -](.*))?$")
REST_RECORD = re.compile(r"(?:^|[_ -])(?:rest|resting|baseline)(?:$|[_ -])", re.IGNORECASE)


@dataclass(frozen=True)
class PilotSelection:
    status: str
    directory: str | None = None
    mat_path: str | None = None
    hr_path: str | None = None
    rule: str = "first anonymous number; documented rest first, otherwise first recorded date"


@dataclass(frozen=True)
class PilotAudit:
    status: str
    selected_anonymous_records: int
    planned_anonymous_records: int = 1
    eeg: dict | None = None
    optical: dict | None = None
    polar: dict | None = None
    timing: dict | None = None
    failure_reason: str | None = None


@dataclass(frozen=True)
class RawArchive:
    path: Path
    size: int
    md5: str

    def verify(self):
        if not self.path.is_file() or self.path.resolve() != self.path.absolute() or self.path.stat().st_size != self.size:
            raise ValueError("Zenodo original archive differs from its pinned path or size")
        with self.path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "md5").hexdigest()
        if checksum != self.md5:
            raise ValueError("Zenodo original archive fails its publisher MD5")


def plan(project):
    """Resolve the one allowed raw archive and its predeclared output directory."""
    project = Path(project).resolve()
    require_dataset_loader(DATASET, "pilot_native")
    cfg = yaml.safe_load((project / CONFIG).read_text())
    registered = get_dataset_registration(DATASET)
    release = cfg["release"]
    if (cfg["experiment_id"] != EXPERIMENT_ID or cfg["root"] != registered.default_root
            or Path(cfg["output"]) != OUT or cfg["asset"] != ASSET or release["record"] != 17735692
            or release["doi"] != "10.5281/zenodo.17735692" or release["license"] != "CC-BY-4.0"):
        raise ValueError("request differs from the registered Zenodo raw technical pilot")
    archive = project / cfg["root"] / ASSET["name"]
    return cfg, RawArchive(archive, ASSET["bytes"], ASSET["md5"]), project / OUT


def central_directory(archive):
    """Verify the complete publisher asset before enumerating local ZIP metadata."""
    archive.verify()
    with zipfile.ZipFile(archive.path) as stream:
        members = [row for row in stream.infolist() if not row.is_dir()]
    names = {row.filename for row in members}
    if len(names) != len(members):
        raise ValueError("Zenodo raw ZIP contains ambiguous duplicate file paths")
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError("Zenodo raw ZIP contains an unsafe archive path")
    return [{"path": row.filename, "bytes": row.file_size, "compressed_bytes": row.compress_size,
             "crc32": f"{row.CRC:08x}"} for row in members]


def select_first_record(entries):
    """Choose solely by anonymous directories, dates, and the producer's pairing rule."""
    owned = []
    for item in entries:
        path = PurePosixPath(item["path"])
        for i, part in enumerate(path.parts[:-1]):
            person = PARTICIPANT.fullmatch(part)
            if person:
                owned.append((int(person.group(1)), i, path))
                break
    if not owned:
        return PilotSelection("no_anonymous_record_directories")

    first_id = min(item[0] for item in owned)
    directories = {}
    for person, index, path in owned:
        if person != first_id or len(path.parts) != index + 3:
            continue
        day_name = path.parent.name
        day = DATED_RECORD.fullmatch(day_name)
        rest = REST_RECORD.search(day_name) is not None
        if day is None and not rest:
            continue
        if day is not None:
            try:
                order = date(int(day[3]), int(day[2]), int(day[1]))
            except ValueError:
                continue
        else:
            order = date.min
        key = (not rest, order, _natural_key(day_name), str(path.parent))
        directories.setdefault(key, []).append(path)
    if not directories:
        return PilotSelection("first_anonymous_participant_has_no_documented_record_order")

    key = min(directories)
    files = directories[key]
    mat = [str(path) for path in files if path.suffix.lower() == ".mat"]
    hr = [str(path) for path in files if path.name.casefold() == POLAR_HR_NAME.casefold()]
    status = "selected" if len(mat) == len(hr) == 1 else "first_record_file_missing_or_ambiguous"
    return PilotSelection(status, key[-1], mat[0] if len(mat) == 1 else None, hr[0] if len(hr) == 1 else None)


def _natural_key(value):
    return tuple(int(part) if i % 2 else part.casefold() for i, part in enumerate(re.split(r"(\d+)", value)))


def read_mat(stream):
    """Use the producer's Out layout. Row 34 and auxiliary MAT variables stay out of the reader output."""
    try:
        out = loadmat(stream, variable_names=["Out"])["Out"]
    except NotImplementedError:
        import h5py

        stream.seek(0)
        with h5py.File(io.BytesIO(stream.read()), "r") as mat:
            out = mat["Out"][()].T  # MATLAB v7.3 stores array dimensions in reverse order.
    if out.ndim != 2 or out.shape[0] != 35 or out.shape[1] < 2 or not np.issubdtype(out.dtype, np.floating):
        raise ValueError("MAT Out differs from the documented 35-row recording")
    t = out[0] - out[0, 0]
    dt = np.diff(t)
    if not np.isfinite(t).all() or np.any(dt <= 0):
        raise ValueError("MAT Out lacks a strictly increasing measured time coordinate")
    fs = float(1 / np.median(dt))
    if abs(fs - 250.) > .5 or not np.allclose(dt, 1 / fs, atol=.00025, rtol=0.):
        raise ValueError("MAT Out time row does not verify the documented shared 250 Hz export grid")
    return t, out[17:33].T, out[1:17].T, out[34], fs


def read_polar_hr(stream):
    """Use only the original Polar report's first two columns, in Unix ms and bpm."""
    text = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    probe = text.read(2048)
    text.seek(0)
    dialect = csv.Sniffer().sniff(probe, delimiters=",;\t")
    time, bpm = [], []
    for index, row in enumerate(csv.reader(text, dialect)):
        if not row or not row[0].strip():
            continue
        try:
            stamp = float(row[0])
        except ValueError:
            if index == 0 and re.search(r"(?:time|čas)", row[0], re.IGNORECASE):
                continue
            raise ValueError("Polar HR has an unrecognized timestamp field")
        if len(row) < 2:
            raise ValueError("Polar HR is missing its rate column")
        number = row[1].strip()
        value = float(number.replace(",", ".")) if number and number.lower() not in ("n/a", "na") else np.nan
        time.append(stamp)
        bpm.append(value)
    timestamps = np.asarray(time, dtype=float)
    if (len(timestamps) < 2 or not np.isfinite(timestamps).all() or timestamps.min() < 1.e12
            or np.any(np.diff(timestamps) < 0) or timestamps[-1] <= timestamps[0]):
        raise ValueError("Polar HR timestamps do not verify the documented Unix millisecond coordinate")
    return (timestamps - timestamps[0]) / 1000., np.asarray(bpm, dtype=float)


def summarize_optical(values, fs_hz):
    """Measure hold and linear-fill signatures without assuming they recover the device clock."""
    finite = np.isfinite(values).all(axis=0)
    nonflat = finite & (np.ptp(values, axis=0) > 0)
    x = values[:, nonflat]
    if x.shape[1] == 0:
        return dict(channels=values.shape[1], nonflat_finite_channels=0)

    steps = np.diff(x, axis=0)
    keep = np.any(steps != 0., axis=1)
    advances = np.flatnonzero(keep)
    differing = np.diff(steps, axis=0)
    near_line = np.all(np.abs(differing) <= 16 * np.finfo(x.dtype).eps * np.max(np.abs(x), axis=0), axis=1)
    freq, power = welch(x, fs=fs_hz, nperseg=min(len(x), round(20 * fs_hz)), axis=0)
    lower = power[(freq >= .05) & (freq <= 4.5)].sum(axis=0)
    physiological = power[(freq >= .6) & (freq <= 3.3)].sum(axis=0)
    ratio = np.divide(physiological, lower, out=np.zeros_like(lower), where=lower > 0)
    return dict(channels=values.shape[1], nonflat_finite_channels=x.shape[1],
                finite_fraction=float(np.isfinite(values).mean()), all_channels_same_as_previous_fraction=float(1 - keep.mean()),
                median_per_channel_exact_hold_fraction=float(np.median((steps == 0).mean(axis=0))),
                median_interval_between_changes_export_samples=float(np.median(np.diff(advances))) if len(advances) > 1 else None,
                matched_consecutive_slope_fraction=float(near_line.mean()) if len(near_line) else None,
                median_0_6_to_3_3_hz_power_fraction_of_0_05_to_4_5_hz=float(np.median(ratio)),
                coordinate="released 16 fNIRS hemoglobin channels, rows 2–17; native wavelength intensities unavailable",
                author_device_configuration="forehead array with eight emitters and two detectors",
                manufacturer_nominal_device_rate_hz=10,
                manufacturer_nominal_device_reference="https://www.gtec.at/product/gnautilus-wireless-eeg-fnirs/",
                recorded_hardware_channel_order_and_units="unverified in selected MAT Out matrix")


def summarize_record(mat, polar):
    t, eeg, optical, markers, fs_hz = mat
    chest_t, chest_bpm = polar
    usable_hr = np.isfinite(chest_bpm) & (chest_bpm > 0)
    positive_time_steps = np.diff(chest_t)
    mat_support = float(t[-1] - t[0] + 1 / fs_hz)
    polar_support = float(chest_t[-1] - chest_t[0])
    return PilotAudit(
        status="completed" if usable_hr.any() else "polar_hr_not_usable", selected_anonymous_records=1,
        eeg=dict(channels=eeg.shape[1], finite_fraction=float(np.isfinite(eeg).mean()),
                 coordinate="released 16 scalp channels, rows 18–33",
                 author_device_configuration="g.Nautilus, 10–20 cap, 16 EEG leads at 250 Hz",
                 recorded_hardware_channel_order_and_units="unverified in selected MAT Out matrix"),
        optical=summarize_optical(optical, fs_hz),
        polar=dict(source="Polar chest strap export through Sensetio GO", reported_samples=len(chest_t),
                   finite_positive_rates=int(usable_hr.sum()),
                   median_reported_bpm=float(np.median(chest_bpm[usable_hr])) if usable_hr.any() else None,
                   median_positive_update_interval_s=float(np.median(positive_time_steps[positive_time_steps > 0])),
                   duplicate_export_timestamps=int(np.count_nonzero(positive_time_steps == 0)),
                   longest_update_gap_s=float(positive_time_steps.max())),
        timing=dict(mat_grid_hz=fs_hz, mat_samples=len(t), mat_elapsed_s=mat_support, polar_elapsed_s=polar_support,
                    mat_and_polar_duration_difference_s=abs(mat_support - polar_support),
                    matrix_marker_transitions=int(np.count_nonzero(np.diff(markers) != 0)),
                    absolute_time_shared=False,
                    endpoint_scope="same named recording; stage and window correspondence unverified",
                    nominal_stage_seconds=[60, 180, 60]),
    )


def load_zenodo_autonomic_pilot(project):
    """Open exactly the two independently predeclared central-directory members."""
    from dataclasses import asdict

    _, archive, out = plan(project)
    entries = central_directory(archive)
    expected = select_first_record(entries)
    registered = json.loads((out / "selection_local.json").read_text())
    if registered != dict(archive_md5=archive.md5, selection=asdict(expected)):
        raise ValueError("registered pilot selection differs from the frozen archive naming rule")
    if expected.status != "selected":
        return PilotAudit(expected.status, 0)
    with zipfile.ZipFile(archive.path) as stream:
        with stream.open(expected.mat_path) as member:
            mat = read_mat(member)
        with stream.open(expected.hr_path) as member:
            polar = read_polar_hr(member)
    return summarize_record(mat, polar)
