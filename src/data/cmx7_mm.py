"""Verified native CMx7-MM mental-arithmetic input from OpenNeuro ds007554 v1.0.0."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import file_sha256
from .homer2_preprocessing import modified_beer_lambert


DATASET = "cmx7_mm"
SCHEMA = "cmx7_mm_public_mentalarithmetic_v1"
SESSION = "ses-01"
TASK = "mentalarithmetic"
RELEASE_URL = "https://data.nemar.org/on007554/v1.0.0/"
WAVELENGTHS = (760, 850)
ROLES = ("channels", "events", "metadata", "signal")
PARTICIPANTS = tuple(f"sub-{i:03d}" for i in range(1, 31))
ASSESSMENT = {"calibration": PARTICIPANTS[:6], "development": PARTICIPANTS[6:]}
PAIR_KEYS = tuple((f"S{i}", f"D{(i - 1) // 4 + 1}") for i in range(1, 17))


@dataclass(frozen=True)
class CMxOpticalRecord:
    timestamps_s: np.ndarray
    values: np.ndarray
    valid_mask: np.ndarray
    pair_names: tuple[str, ...]
    source_detector_pairs: tuple[tuple[str, str], ...]
    regions: tuple[str, ...]
    unit: str
    measurement: dict[str, Any]


@dataclass(frozen=True)
class CMxRecord:
    subject: str
    split: str
    events: pd.DataFrame
    fnirs: CMxOpticalRecord
    eeg: Any | None
    provenance: dict[str, Any]


def _asset_path(subject, modality, role):
    suffix = {"channels": "channels.tsv", "events": "events.tsv", "metadata": f"{modality}.json",
              "signal": {"eeg": "eeg.edf", "nirs": "nirs.snirf"}[modality]}[role]
    return f"{subject}/{SESSION}/{modality}/{subject}_{SESSION}_task-{TASK}_{suffix}"


def _verified_record_paths(root, subject, split, include_eeg):
    if split not in ASSESSMENT or subject not in ASSESSMENT[split]:
        raise ValueError("CMx record is outside its registered subject and assessment partition")
    root = root.resolve()
    manifest = root / "source_manifest.json"
    receipt = json.loads(manifest.read_text())
    release = receipt["release"]
    if (
        receipt["schema"] != SCHEMA or receipt["dataset_id"] != DATASET
        or receipt["status"] != "completed" or receipt["session"] != SESSION or receipt["task"] != TASK
        or release["base_url"] != RELEASE_URL or release["license"] != "CC0"
        or release["origin"] != "OpenNeuro ds007554 v1.0.0" or release["mirror"] != "NEMAR on007554 v1.0.0"
    ):
        raise ValueError("CMx requires completed acquisition against the registered CC0 release")
    subjects = {row["subject"]: row for row in receipt["subjects"]}
    if len(receipt["subjects"]) != len(subjects) or set(subjects) != set(PARTICIPANTS):
        raise ValueError("CMx source manifest roster changed")
    scopes = receipt["scope"]
    if (
        scopes != {"session": SESSION, "task": TASK, "participants": [1, 30], "inclusion": "healthy_public",
                   "excluded_both": [8], "unusable_eeg": [10, 11, 12, 13, 14],
                   "excluded_eeg_technical_validation": [17, 19]}
        or any(key not in ("eeg", "nirs") for row in subjects.values() for key in row["eligible"])
        or any(not set(row["eligible"]) <= set(row["available"]) for row in subjects.values())
    ):
        raise ValueError("CMx public acquisition scope changed")
    excluded_eeg = scopes["excluded_both"] + scopes["unusable_eeg"] + scopes["excluded_eeg_technical_validation"]
    if any("eeg" in subjects[f"sub-{i:03d}"]["eligible"] for i in excluded_eeg) or subjects["sub-008"]["eligible"]:
        raise ValueError("CMx source manifest contradicts the registered modality exclusions")
    allowed = tuple(port for port in ("nirs", "eeg") if port == "nirs" or include_eeg)
    if set(allowed) - set(subjects[subject]["eligible"]):
        raise ValueError(f"{subject} lacks eligible {' and '.join(allowed)} in the release manifest")
    expected = {
        _asset_path(person, port, role): (person, port, role)
        for person, row in subjects.items() for port in row["eligible"] for role in ROLES
    }
    by_path = {row["path"]: row for row in receipt["assets"]}
    if len(receipt["assets"]) != len(by_path) or by_path.keys() != expected.keys():
        raise ValueError("CMx source manifest has unregistered, duplicate or missing BIDS paths")
    for key, (person, port, role) in expected.items():
        item = by_path[key]
        if (item["subject"], item["modality"], item["role"], item["url"]) != (person, port, role, RELEASE_URL + key):
            raise ValueError("CMx source URI or BIDS identity changed")
        if type(item["bytes"]) is not int or item["bytes"] <= 0 or not re.fullmatch("[0-9a-f]{64}", item["sha256"]):
            raise ValueError("CMx source file is missing its integrity identity")
    paths = {}
    for port in allowed:
        for role in ROLES:
            key = _asset_path(subject, port, role)
            path = root / key
            if not path.is_file() or path.resolve() != path or path.stat().st_size != by_path[key]["bytes"]:
                raise ValueError(f"CMx registered {port} {role} is missing or points outside its native BIDS path")
            paths[port, role] = path
    for (port, role), path in paths.items():
        info = by_path[_asset_path(subject, port, role)]
        if file_sha256(path) != info["sha256"]:
            raise ValueError(f"CMx altered {port} {role} does not match its verified release receipt")
    return paths, dict(
        dataset_id=DATASET, schema=SCHEMA, native_task=TASK, session=SESSION, release=release,
        source_manifest_sha256=file_sha256(manifest), files=[by_path[str(p.relative_to(root))] for p in paths.values()],
    )


def _events(path):
    result = pd.read_csv(path, sep="\t", usecols=["onset", "duration", "trial_type"])
    expected = pd.DataFrame(dict(onset=np.r_[25., 26. + 2.5 * np.arange(72)],
                                 duration=np.r_[.5, np.full(72, 1.5)],
                                 trial_type=["start"] + ["target"] * 72))
    try:
        pd.testing.assert_frame_equal(result, expected, check_dtype=False, check_exact=True)
    except AssertionError as exc:
        raise ValueError("CMx event axis differs from the released MA block and its 72 prompts") from exc
    return result


def _nirs_columns(path):
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = {"name", "type", "source", "detector", "wavelength_nominal", "units", "short_channel"}
    if not required <= set(table):
        raise ValueError("CMx fNIRS channel sidecar lacks measurement fields")
    if (
        len(table) != 32 or not table.type.eq("NIRSCWAMPLITUDE").all()
        or not table.units.eq("V").all() or not table.short_channel.str.lower().eq("false").all()
    ):
        raise ValueError("CMx fNIRS must be the released long-separation CW intensity in V")
    triples = list(zip(table.source, table.detector, map(int, table.wavelength_nominal), strict=True))
    order = [(source, detector, wavelength) for source, detector in PAIR_KEYS for wavelength in WAVELENGTHS]
    if set(triples) != set(order) or (table.groupby(["source", "detector"]).name.nunique() != 1).any():
        raise ValueError("CMx fNIRS positions and two-wavelength identities changed")
    return triples, np.array([triples.index(triple) for triple in order])


def _scalar(group, name):
    return np.asarray(group[name][()]).item()


def _decode_text(value):
    return value.decode("ascii") if isinstance(value, bytes) else str(value)


def _read_nirs(path, columns, order):
    import h5py

    with h5py.File(path, "r") as handle:
        nirs, data = handle["nirs"], handle["nirs/data1"]
        if any(name.startswith("data") and name != "data1" for name in nirs):
            raise ValueError("CMx expects one continuous SNIRF measurement block")
        probe = nirs["probe"]
        src = tuple(map(_decode_text, probe["sourceLabels"][()]))
        det = tuple(map(_decode_text, probe["detectorLabels"][()]))
        wl = tuple(probe["wavelengths"][()].tolist())
        if (src, det, wl) != (tuple(s for s, _ in PAIR_KEYS), ("D1", "D2", "D3", "D4"), WAVELENGTHS):
            raise ValueError("CMx SNIRF source, detector or wavelength coordinates changed")
        # Validate the layout documented by the publisher without interpreting
        # the drawing coordinates as physical millimeters.
        positions = probe["detectorPos2D"][()]
        if positions.shape != (4, 2) or not np.isfinite(positions).all() or min(positions[:2, 1]) <= max(positions[2:, 1]):
            raise ValueError("CMx frontal/central drawing positions changed")
        triples = []
        for i in range(len(columns)):
            m = data[f"measurementList{i + 1}"]
            indices = [_scalar(m, k) for k in ("sourceIndex", "detectorIndex", "wavelengthIndex")]
            limits = (len(src), len(det), len(wl))
            if _scalar(m, "dataType") != 1 or any(not 1 <= j <= lim or int(j) != j for j, lim in zip(indices, limits, strict=True)):
                raise ValueError("CMx SNIRF measurements must be raw continuous-wave amplitude")
            a, b, c = [int(j) - 1 for j in indices]
            triples.append((src[a], det[b], wl[c]))
        if triples != columns:
            raise ValueError("CMx SNIRF column order differs from the BIDS channel sidecar")
        time = np.asarray(data["time"][()], dtype=float)
        optical = np.asarray(data["dataTimeSeries"][()], dtype=float)
        time_unit = _decode_text(_scalar(nirs["metaDataTags"], "TimeUnit"))
    if time.ndim != 1 or len(time) < 2 or optical.shape != (len(time), len(columns)):
        raise ValueError("CMx SNIRF time and data coordinates disagree")
    return time, optical[:, order].reshape(len(time), len(PAIR_KEYS), 2), time_unit


def _clock(time, unit, metadata, events):
    if unit not in ("unknown", "s", "seconds") or not np.isfinite(time).all() or abs(time[0]) > 1e-8:
        raise ValueError("CMx optical record clock origin or unit changed")
    distance = np.diff(time)
    step = float(np.median(distance))
    if step <= 0 or not (np.abs(distance / step - 1) < .015).all():
        raise ValueError("CMx optical record timestamps must follow its continuous native grid")
    rate = 1 / step
    duration = float(metadata["RecordingDuration"])
    if (
        min(abs(rate - 10), abs(rate - 50)) > .2 or not np.isfinite(duration)
        or abs(time[-1] + step - duration) > .25
        or (events.onset + events.duration).max() > time[-1] or events.onset.min() - 5 < time[0]
    ):
        raise ValueError("CMx optical timestamps disagree with released BIDS duration or task support")
    return rate


def optical_to_relative_hb(time, intensity, onset):
    """Log-ratio and paired valid support on the source codec's relative coordinate."""
    if intensity.ndim != 3 or intensity.shape[-1] != 2 or intensity.shape[0] != len(time):
        raise ValueError("CMx intensity must be time by native pair by ordered wavelength")
    pre = (time >= onset - 5) & (time < onset)
    if np.count_nonzero(pre) < 2:
        raise ValueError("CMx pre-task intensity reference has insufficient support")
    valid = np.isfinite(intensity) & (intensity > 0)
    supported_pair = valid[pre].all(axis=(0, 2))
    reference = np.median(np.where(valid[pre], intensity[pre], np.nan), axis=0)
    pair_valid = supported_pair[None, :] & valid.all(axis=2)
    safe = np.where(pair_valid[..., None], intensity, 1.)
    denominator = np.where(supported_pair[:, None], reference, 1.)
    od = np.log(denominator[None]) - np.log(safe)
    hb, transform = modified_beer_lambert(od, wavelengths_nm=WAVELENGTHS,
                                         source_detector_distance_cm=3.0, partial_pathlength_factor=6.0)
    mask = np.broadcast_to(pair_valid[..., None], hb.shape).copy()
    hb[~mask] = np.nan
    return hb, mask, dict(
        transform, baseline=dict(kind="per_record_optical_median", seconds=[float(onset - 5), float(onset)],
                                 samples=int(np.count_nonzero(pre)), full_baseline_pair_required=True),
        filtered=False, resampled=False, native_intensity_unit="V", colors=["HbO", "HbR"],
        native_geometry_kind="published_relative_optode_drawing", assumed_path_not_geometric_distance=True,
        producer_distance_mm={"PFC": 35, "SMC": 30},
    )


def _load_optical(paths, events):
    metadata = json.loads(paths["nirs", "metadata"].read_text())
    if (metadata["TaskName"], metadata["NIRSChannelCount"]) != (TASK, 16):
        raise ValueError("CMx optical sidecar task or channel count changed")
    columns, order = _nirs_columns(paths["nirs", "channels"])
    time, intensity, time_unit = _read_nirs(paths["nirs", "signal"], columns, order)
    rate = _clock(time, time_unit, metadata, events)
    hb, mask, transform = optical_to_relative_hb(time, intensity, float(events.onset.iloc[0]))
    transform.update(sample_rate_hz=rate, native_time_unit_field=time_unit,
                     sidecar_nominal_sample_rate_hz=metadata["SamplingFrequency"],
                     time_coordinate="seconds_supported_by_native_grid_and_published_BIDS_duration",
                     position_region_basis="publisher_PFC_SMC_device_layout_and_SNIRF_detector_drawing")
    return CMxOpticalRecord(
        timestamps_s=time, values=hb, valid_mask=mask, unit=transform["output_unit"],
        pair_names=tuple("_".join(pair) for pair in PAIR_KEYS), source_detector_pairs=PAIR_KEYS,
        regions=tuple("PFC" if detector in ("D1", "D2") else "SMC" for _, detector in PAIR_KEYS),
        measurement=transform,
    )


def _load_eeg(paths, events):
    from .unified_physiology import NativeEEGRecord, _read_edf, canonical_channel_name

    columns = pd.read_csv(paths["eeg", "channels"], sep="\t", dtype=str, keep_default_na=False)
    metadata = json.loads(paths["eeg", "metadata"].read_text())
    if (
        (metadata["TaskName"], metadata["EEGChannelCount"], metadata["TriggerChannelCount"]) != (TASK, 32, 0)
        or len(columns) != 32 or columns.name.duplicated().any() or not columns.type.eq("EEG").all()
        or not columns.units.eq("uV").all()
    ):
        raise ValueError("CMx EEG sidecar must specify the native 32-channel uV EEG")
    path = paths["eeg", "signal"]
    values, rate, names, units = _read_edf(path)
    status = [i for i, name in enumerate(names) if name == "Status"]
    if len(status) != 1:
        raise ValueError("CMx EDF requires its undeclared Status auxiliary column")
    scalp = [i for i in range(len(names)) if i != status[0]]
    names, units = [names[i] for i in scalp], [units[i] for i in scalp]
    values = values[:, scalp]
    if (
        names != columns.name.tolist() or units != columns.units.tolist() or abs(rate - 250) > .2
        or abs(rate - float(metadata["SamplingFrequency"])) > .2
        or (events.onset + events.duration).max() > (len(values) - 1) / rate
        or abs(len(values) / rate - float(metadata["RecordingDuration"])) > 1.1
    ):
        raise ValueError("CMx EDF channels, EEG clock or task support differ from BIDS")
    return NativeEEGRecord(
        values=values, sample_rate_hz=rate, channel_names=tuple(map(canonical_channel_name, names)),
        native_unit="uV", source_path=path, unit_evidence="EDF physical calibration and BIDS channels.tsv",
        channel_units=tuple(units), reference=metadata["EEGReference"],
        channel_identity=dict(native_names=names, dropped_auxiliary=["Status"], sampling="native_EDF", timestamp_origin_s=0.),
    )


def load_native_cmx_record(project_root, subject, *, split, include_eeg=False):
    """Read one declared public record, including physical channel and time support."""
    from .registry import get_dataset_registration

    root = Path(project_root) / get_dataset_registration(DATASET).default_root
    paths, provenance = _verified_record_paths(root, subject, split, include_eeg)
    events = _events(paths["nirs", "events"])
    if include_eeg:
        eeg_events = _events(paths["eeg", "events"])
        if not events.equals(eeg_events):
            raise ValueError("CMx modalities disagree on released BIDS task timing")
    provenance.update(
        timing="aligned_by_published_BIDS_phase", optical_empty_native_stim=True,
        hardware_offset_s=None, hardware_drift_s_per_s=None, split=split,
        observation="one continuous auditory MA block, not independent prompt trials",
    )
    optical = _load_optical(paths, events)
    eeg = _load_eeg(paths, events) if include_eeg else None
    return CMxRecord(subject, split, events, optical, eeg, provenance)
