"""Native automatic-marker MIND MI2D input for ScienceDB release V4."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import yaml

from src.utils.io import file_sha256
from .registry import get_dataset_registration, require_dataset_loader
from .unified_physiology import NativeEEGRecord


DATASET = "mind_mi2d"
SCHEMA = "mind_mi2d_sciencedb_v4_automatic_v1"
SOURCE_CONTRACT = Path("experiments/configs/physiology_semantic_tokenizer/open_mind_source_v5.yaml")
VENDOR_SOURCE_CONTRACT = SOURCE_CONTRACT.with_name("open_mind_source_v5_1.yaml")
VENDOR_SCHEMA = "mind_mi2d_sciencedb_v4_native_vendor_v2"
ARCHIVE_URL = "https://china.scidb.cn/getZipFile?dataSetId=d0f67f38c5bc4416bdcce619f33e57da&version=V4"
LICENSE = "CC-BY-NC-4.0"
AUTO = tuple(f"sub-{i:02d}" for i in (1, 2, 3, 10, 11, 12, *range(16, 29)))
WAVELENGTHS = (780., 805., 830.)
DIRECTIONS = (4, 5, 6, 7)
TRIAL_TYPES = {4: "mi_l2r", 5: "mi_t2b", 6: "mi_ul2lr", 7: "mi_ur2ll"}
HB_UNIT = "MIND_absorbance_Hb_indices"
# Prahl / OMLC HbO then HbR, with linear interpolation halfway from 804 to 806 nm.
# A common factor sets the coefficient convention. Device optical pathlength and
# absolute concentration calibration are unknown for this absorbance view.
EXTINCTION = np.array([[710., 1075.44], [840., 733.68], [974., 693.04]]) / 1000.
EXTINCTION_SOURCE = "https://omlc.org/spectra/hemoglobin/summary.html"


@dataclass(frozen=True)
class MindOpticalRecord:
    timestamps_s: np.ndarray
    absorbance: np.ndarray
    values: np.ndarray
    valid_mask: np.ndarray
    pair_names: tuple[str, ...]
    source_detector_pairs: tuple[tuple[str, str], ...]
    unit: str
    measurement: dict
    geometry: dict


@dataclass(frozen=True)
class MindRecord:
    subject: str
    run: str
    split: str
    eeg: NativeEEGRecord
    fnirs: MindOpticalRecord
    events: pd.DataFrame
    eeg_events: pd.DataFrame
    fnirs_events: pd.DataFrame
    provenance: dict
    eeg_valid_mask: np.ndarray
    eeg_geometry: dict
    auxiliary: dict | None = None

    @property
    def markers(self):
        return {"eeg": self.eeg_events, "fnirs": self.fnirs_events}


def absorbance_hb_indices(absorbance, valid=None):
    """Fixed three-wavelength projection preserving missing optical support."""
    values = np.asarray(absorbance, dtype=float)
    if values.ndim != 3 or values.shape[-1] != len(WAVELENGTHS) or not values.size:
        raise ValueError("MIND expects native absorbance [time, pair, wavelength]")
    observed = np.isfinite(values)
    if valid is not None:
        flags = np.asarray(valid)
        if flags.dtype.kind != "b" or flags.shape != values.shape:
            raise ValueError("MIND wavelength mask must match the measurement tensor")
        observed &= flags
    supported = observed.all(-1)
    transform = np.linalg.pinv(EXTINCTION)
    hb = np.where(observed, values, 0.) @ transform.T
    mask = np.broadcast_to(supported[..., None], hb.shape).copy()
    hb[~mask] = np.nan
    return hb, mask, dict(
        input_kind="publisher_LABNIRS_absorbance", wavelengths_nm=list(WAVELENGTHS),
        data_coordinate=HB_UNIT, color_order=["HbO", "HbR"], extinction_source=EXTINCTION_SOURCE,
        absorbance_to_relative_indices=transform.tolist(), distance_or_DPF_calibration=False,
        signed_absorbance_preserved=True, temporally_filtered=False, resampled=False,
    )


def native_optical_clock(time, unit, sample_rate_hz):
    if unit in ("s", "sec", "seconds"):
        multiplier = 1.
    elif unit in ("ms", "milliseconds"):
        multiplier = .001
    else:
        raise ValueError("MIND optical timestamps require explicit seconds or milliseconds")
    time = np.asarray(time, dtype=float) * multiplier
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or abs(time[0]) > 1.e-5
            or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0):
        raise ValueError("MIND optical native time support invalid")
    steps = np.diff(time)
    # Allow finite decimal export precision but never interpolate a missing sample.
    if np.any(steps <= 0) or np.max(np.abs(steps * sample_rate_hz - 1.)) > .04:
        raise ValueError("MIND optical timestamps disagree with its declared native sample rate")
    return time


def _brainvision_sections(path):
    # BrainVision metadata permits ANSI and UTF-8 encodings. Both encodings
    # share ASCII section names and file references in this release.
    contents = Path(path).read_bytes()
    try:
        decoded = contents.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = contents.decode("cp1252")
    sections = {}
    group = None
    for line in decoded.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1]
            if name == "Comment":
                break
            if name in sections:
                raise ValueError(f"duplicate BrainVision section {name}")
            group = sections.setdefault(name, {})
        elif group is not None and line and not line.startswith(";") and "=" in line:
            key, value = (piece.strip() for piece in line.split("=", 1))
            if key in group:
                raise ValueError(f"duplicate BrainVision field {key}")
            group[key] = value
    return sections


def brainvision_links(header_path, marker_path, signal_path):
    header, marker = map(_brainvision_sections, (header_path, marker_path))
    common = header.get("Common Infos", {})
    marker_common = marker.get("Common Infos", {})
    if (
        common.get("DataFile") != signal_path.name or common.get("MarkerFile") != marker_path.name
        or marker_common.get("DataFile") != signal_path.name
    ):
        raise ValueError("MIND BrainVision header points outside the registered file tuple")
    try:
        rate = 1000000. / float(common["SamplingInterval"])
        channels = int(common["NumberOfChannels"])
        collection = header["Channel Infos"]
        fields = [collection[f"Ch{i}"].split(",") for i in range(1, channels + 1)]
        names = [r[0] for r in fields]
        units = [r[3] for r in fields]
        resolution = np.array([float(r[2]) for r in fields])
    except (KeyError, ValueError, ZeroDivisionError, IndexError) as exc:
        raise ValueError("invalid MIND BrainVision EEG channel calibration fields") from exc
    if (
        not np.isfinite(rate) or abs(rate - 1000.) > .05 or channels != 64
        or len(collection) != channels or len(set(names)) != channels
        or any(unit not in ("μV", "µV", "uV") for unit in units)
        or not np.isfinite(resolution).all() or np.any(resolution <= 0)
    ):
        raise ValueError("MIND BrainVision needs 64 uniquely named 1000 Hz scalp voltages calibrated in µV")
    rows = []
    for key, value in marker.get("Marker Infos", {}).items():
        if not re.fullmatch(r"Mk\d+", key):
            raise ValueError("unexpected BrainVision marker identity")
        parts = value.split(",")
        if len(parts) < 5:
            raise ValueError("incomplete BrainVision marker")
        if parts[0] == "New Segment":
            continue
        code = re.fullmatch(r"(?:S\s*)?(\d+)", parts[1].strip())
        if code is None:
            continue
        sample = int(parts[2]) - 1
        if sample < 0:
            raise ValueError("invalid one-based BrainVision sample marker")
        rows.append((int(code[1]), sample))
    if not rows or np.any(np.diff([row[1] for row in rows]) < 0):
        raise ValueError("BrainVision numerical markers must retain native temporal order")
    return names, rate, pd.DataFrame(rows, columns=["value", "sample"])


def _raw_eeg(header, names, rate):
    import mne

    raw = mne.io.read_raw_brainvision(header, preload=True, verbose="ERROR")
    if list(raw.ch_names) != names or not np.isclose(rate, raw.info["sfreq"]):
        raise ValueError("MIND MNE header decoder differs from verified BrainVision metadata")
    values = raw.get_data(units="uV").T
    return NativeEEGRecord(
        values, rate, tuple(names), "uV", header,
        unit_evidence="BrainVision channel resolution and unit field via MNE",
        channel_units=("uV",) * len(names), reference="publisher_parietal",
        channel_identity=dict(raw_format="BrainVision", time_unit="s", time_origin_s=0.),
    )


def _text(value):
    scalar = np.asarray(value).item()
    return scalar.decode("utf-8") if isinstance(scalar, bytes) else str(scalar)


def _strict_time_events(table, identity):
    required = {"onset", "duration", "value"}
    if not required <= set(table):
        raise ValueError(f"{identity} events lack onset, duration or numeric marker")
    values = pd.to_numeric(table.value, errors="raise").to_numpy(dtype=float)
    time = table[["onset", "duration"]].apply(pd.to_numeric, errors="raise").to_numpy()
    if (not len(time) or not np.isfinite(time).all() or not np.isfinite(values).all()
            or np.any(time < 0) or np.any(np.diff(time[:, 0]) < 0)
            or not np.equal(values, np.round(values)).all()):
        raise ValueError(f"{identity} events lack monotonic native timing or exact marker values")
    return table.assign(onset=time[:, 0], duration=time[:, 1], value=values.astype(int))


def match_trial_events(eeg, optical, *, timing_bound_s):
    """Match complete physical direction sequences within each released MI session."""
    eeg = _strict_time_events(eeg, "EEG")
    optical = _strict_time_events(optical, "optical")
    if not np.isfinite(timing_bound_s) or timing_bound_s <= 0:
        raise ValueError("the timing bound must be positive and declared")

    def directions(axis):
        starts = axis.loc[axis.value.eq(3), "onset"].to_numpy()
        numbered = axis.assign(session=axis.value.eq(3).cumsum())
        scoped = numbered[numbered.value.isin(DIRECTIONS)].reset_index(drop=True)
        if (
            not len(starts) or np.any(np.diff(starts) <= 0) or not len(scoped)
            or set(scoped.session) != set(range(1, len(starts) + 1))
            or np.any(np.diff(scoped.onset) <= 0)
        ):
            raise ValueError("MIND direction markers do not have unique ordered MI session anchors")
        return scoped, starts

    se, start_e = directions(eeg)
    so, start_o = directions(optical)
    if (
        not (len(se) == len(so) and len(start_e) == len(start_o))
        or not np.array_equal(se[["value", "session"]], so[["value", "session"]])
    ):
        raise ValueError("MIND lacks an exact automatic paired directional-marker sequence")
    join = pd.DataFrame(dict(
        value=se.value, session=se.session, trial_ordinal=se.groupby("session").cumcount() + 1,
        eeg_onset_s=se.onset, fnirs_onset_s=so.onset, eeg_duration_s=se.duration, fnirs_duration_s=so.duration,
        eeg_session_marker_s=start_e[se.session - 1], fnirs_session_marker_s=start_o[se.session - 1],
    ))
    if "trial_type" in se and "trial_type" in so:
        if not np.array_equal(se.trial_type, so.trial_type):
            raise ValueError("MIND BIDS directions disagree across native instruments")
        join["task"] = se.trial_type
    drift = join.fnirs_onset_s - join.eeg_onset_s
    join["relative_residual_s"] = drift - drift.groupby(join.session).transform("first")
    join["timing_valid"] = join.relative_residual_s.abs() <= timing_bound_s
    return join


def _verify_eeg_event_markers(events, markers, rate):
    coded = events[events.value.isin(DIRECTIONS)]
    native = markers[markers.value.isin(DIRECTIONS)]
    if (
        len(coded) != len(native) or not np.array_equal(coded.value, native.value)
        or not np.allclose(coded.onset, native["sample"] / rate, atol=1. / rate, rtol=0.)
    ):
        raise ValueError("MIND EEG BIDS events disagree with their receipted BrainVision marker samples")


def _read_geometry(path, expected, sidecar, prefix):
    table = pd.read_csv(path, sep="\t", keep_default_na=False)
    if not {"name", "x", "y", "z"} <= set(table) or table.name.duplicated().any():
        raise ValueError(f"MIND {prefix} geometry lacks unique position coordinates")
    indexed = table.set_index("name")
    if not set(expected) <= set(indexed.index):
        raise ValueError(f"MIND {prefix} geometry lacks required sensor identities")
    # BIDS allows n/a per position. It stays unavailable instead of receiving
    # a coordinate from a generic head model.
    rows = indexed.loc[list(expected), ["x", "y", "z"]]
    xyz = rows.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    coordinate = sidecar.get(f"{prefix}CoordinateSystem", "unspecified")
    unit = sidecar.get(f"{prefix}CoordinateUnits", "unspecified")
    coordinate_valid = np.isfinite(xyz).all(1)
    return dict(names=list(expected), xyz=xyz, valid=coordinate_valid,
                coordinate_system=coordinate, coordinate_unit=unit)


def _nirs_plan(path):
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = {"name", "type", "source", "detector", "wavelength_nominal", "units", "sampling_frequency", "status"}
    if not required <= set(table) or len(table) != 153 or table.name.duplicated().any():
        raise ValueError("MIND optical BIDS expects 153 distinct labeled absorbance columns")
    values = table.wavelength_nominal.astype(float)
    rates = table.sampling_frequency.astype(float).to_numpy()
    if (set(values) != set(WAVELENGTHS) or not np.isfinite(rates).all() or not np.allclose(rates, 47.62, atol=.05)
            or not table.status.isin(["good", "bad", "n/a"]).all()):
        raise ValueError("MIND optical wavelengths, clock rate, or channel statuses differ from release")
    # Preserve the correct physical role from the publisher and BIDS unit evidence.
    # Some SNIRF writer versions used a continuous-wave storage type for absorbance.
    if len(set(table.type)) != 1 or not table.type.isin(["NIRSCWOPTICALDENSITY", "NIRSCWAMPLITUDE"]).all():
        raise ValueError("MIND optical data type differs from the publisher absorbance release")
    if len(set(table.units)) != 1 or not table.units.isin(["a.u.", "OD", "1", "n/a", "dimensionless"]).all():
        raise ValueError("MIND absorbance requires its pinned relative optical unit")
    labels = list(zip(table.source, table.detector, values, strict=True))
    pairs = tuple(dict.fromkeys((source, detector) for source, detector, _ in labels))
    desired = [(source, detector, wave) for source, detector in pairs for wave in WAVELENGTHS]
    if len(pairs) != 51 or len(set(labels)) != len(labels) or set(desired) != set(labels):
        raise ValueError("MIND optical channels lack their complete source-detector wavelength triplets")
    order = np.array([labels.index(row) for row in desired])
    patterned = table.name.str.extract(r"^Ch([0-9]+)_(780|805|830)$")
    if patterned.isna().any().any() or not np.array_equal(patterned[1].astype(float), values):
        raise ValueError("MIND declared channel numbers do not identify the optical wavelengths")
    channel_numbers = patterned[0].astype(int).to_numpy()[order].reshape(len(pairs), 3)
    if not np.equal(channel_numbers, channel_numbers[:, :1]).all() or set(channel_numbers[:, 0]) != set(range(1, 52)):
        raise ValueError("MIND optical channel numbers do not define 51 unique complete triplets")
    available = table.status.ne("bad").to_numpy()[order].reshape(len(pairs), 3)
    return labels, pairs, order, available, dict(status=table.status.tolist(), native_storage_type=table.type.iloc[0],
                                                 raw_unit_field=table.units.iloc[0], sampling_rate_hz=float(rates[0]),
                                                 channel_numbers=channel_numbers[:, 0].tolist())


def _read_nirs(path, plan):
    import h5py

    labels, pairs, order, available, meta = plan
    with h5py.File(path, "r") as file:
        groups = [name for name in file if re.fullmatch(r"nirs\d*", name)]
        if len(groups) != 1 or not isinstance(file.get(groups[0], getlink=True), h5py.HardLink):
            raise ValueError("MIND optical file must have one local released NIRS record")
        group = file[groups[0]]
        data_groups = [name for name in group if re.fullmatch(r"data\d+", name)]
        if data_groups != ["data1"] or not isinstance(group.get("data1", getlink=True), h5py.HardLink):
            raise ValueError("MIND optical file must have one local released native time-series")
        data = group["data1"]
        meta_group, probe = group["metaDataTags"], group["probe"]
        time = native_optical_clock(data["time"][()], _text(meta_group["TimeUnit"][()]), meta["sampling_rate_hz"])
        sources = [_text(v) for v in probe["sourceLabels"][()]]
        detectors = [_text(v) for v in probe["detectorLabels"][()]]
        waves = probe["wavelengths"][()].tolist()
        if len(sources) != 18 or len(detectors) != 18 or set(waves) != set(WAVELENGTHS):
            raise ValueError("MIND optical probe identities differ from the published cap")
        header_labels = []
        for raw_idx in range(1, len(labels) + 1):
            row = data[f"measurementList{raw_idx}"]
            i, j, k, tag = (np.asarray(row[name][()]).item()
                            for name in ("sourceIndex", "detectorIndex", "wavelengthIndex", "dataType"))
            if (any(integer != int(integer) or integer < 1 or integer > length
                    for integer, length in zip((i, j, k), (len(sources), len(detectors), len(waves)), strict=True))
                    or (tag != 1 and (tag != 99999 or "dataTypeLabel" not in row
                                      or _text(row["dataTypeLabel"][()]) not in ("dOD", "OD")))):
                raise ValueError("unrecognized MIND native absorbance storage measurement")
            header_labels.append((sources[int(i)-1], detectors[int(j)-1], waves[int(k)-1]))
        if labels != header_labels:
            raise ValueError("MIND SNIRF column identities differ from the BIDS table")
        if not isinstance(data.get("dataTimeSeries", getlink=True), h5py.HardLink):
            raise ValueError("MIND SNIRF optical values must be local to its receipted file")
        raw = data["dataTimeSeries"]
        if raw.is_virtual or raw.external or raw.shape != (len(time), len(labels)):
            raise ValueError("MIND optical values disagree with local file identity or native clocks")
        arr = raw[()].astype(float)[:, order].reshape(len(time), len(pairs), 3)
    native_mask = np.broadcast_to(available, arr.shape) & np.isfinite(arr)
    hb, hb_mask, transform = absorbance_hb_indices(arr, native_mask)
    return time, arr, hb, hb_mask, dict(meta, **transform)


PER_RUN = {
    "eeg": {
        "signal": "eeg.eeg", "header": "eeg.vhdr", "marker": "eeg.vmrk", "metadata": "eeg.json",
        "events": "events.tsv", "channels": "channels.tsv", "event_schema": "events.json",
    },
    "nirs": {
        "signal": "nirs.snirf", "metadata": "nirs.json", "events": "events.tsv", "channels": "channels.tsv",
        "event_schema": "events.json",
    },
}
SHARED = {"eeg": ("electrodes", "coordsystem"), "nirs": ("optodes", "coordsystem")}


def _role_paths(subject, run):
    result = {}
    for port, roles in PER_RUN.items():
        prefix = f"MIND_BIDS/{subject}/{port}/{subject}"
        for role, suffix in roles.items():
            result[port, role] = f"{prefix}_task-mi2d_{run}_{suffix}"
        for role in SHARED[port]:
            result[port, role] = f"{prefix}_{role}.{'json' if role == 'coordsystem' else 'tsv'}"
    return result


def _vendor_payload_paths(subject, run):
    base = f"MIND_BIDS/sourcedata/{subject}"
    stem = f"{subject}_task-mi2d_{run}"
    return {
        ("eeg", f"curry_{role}"): f"{base}/eeg/{stem}.{role}" for role in ("ceo", "dap", "rs3", "dat")
    } | {
        ("nirs", "vendor_optical_txt"): f"{base}/nirs/{stem}.TXT",
        ("nirs", "vendor_optical_csv"): f"{base}/nirs/{stem}.csv",
    }


def _vendor_role_paths(subject, run):
    sidecars = {k: path for k, path in _role_paths(subject, run).items() if k[1] != "signal"}
    return sidecars | _vendor_payload_paths(subject, run)


def read_mind_vendor_design(analysis_path):
    """Resolve the one frozen v5.1 analysis amendment over its v5 parent."""
    amendment = yaml.safe_load(analysis_path.read_text())
    previous = analysis_path.with_name("open_mind_direction_v5.yaml")
    if (amendment.get("predecessor") != previous.name
            or amendment.get("predecessor_sha256") != file_sha256(previous)
            or amendment.get("source_contract") != VENDOR_SOURCE_CONTRACT.name
            or amendment.get("source_schema") != VENDOR_SCHEMA):
        raise ValueError("MIND analysis amendment does not identify its frozen original coordinate")
    parent = yaml.safe_load(previous.read_text())
    return parent | amendment


def _verified_paths(project, subject, run, split, *, pilot=False, vendor=False, optical_only=False):
    if split not in ("train", "validation") or subject not in AUTO or run not in ("run-01", "run-02", "run-03"):
        raise ValueError("MIND request outside its automatic-marker public record partitions")
    if vendor and pilot:
        return _vendor_pilot_paths(project, subject, run, split)
    reg = get_dataset_registration(DATASET)
    contract = project / (VENDOR_SOURCE_CONTRACT if vendor else SOURCE_CONTRACT)
    source = yaml.safe_load(contract.read_text())
    if vendor:
        if (source.get("predecessor") != SOURCE_CONTRACT.name or source.get("schema") != VENDOR_SCHEMA
                or source.get("source_stages") != dict(optical_and_metadata="source_optical_v5_1.json",
                                                     complete_native="source_manifest_v5_1.json")):
            raise ValueError("MIND optical coordinate amendment changed its parent or stage identities")
        original = yaml.safe_load((project / SOURCE_CONTRACT).read_text())
        source = original | source
    root = (project / reg.default_root).resolve()
    if vendor:
        manifest_name = "source_optical_v5_1.json" if optical_only else "source_manifest_v5_1.json"
    else:
        manifest_name = "source_pilot.json" if pilot else "source_manifest.json"
    manifest_path = root / manifest_name
    receipt = json.loads(manifest_path.read_text())
    release = receipt["release"]
    schema = VENDOR_SCHEMA if vendor else SCHEMA
    experiment_id = "TK-OPEN-MIND-SOURCE-v5.1" if vendor else "TK-OPEN-MIND-SOURCE-v5"
    if vendor:
        phase = "optical_and_metadata" if optical_only else "complete_native"
        phase_supported = receipt["acquisition"] == "native_vendor" and receipt["phase"] == phase
    else:
        phase_supported = receipt["acquisition"] == ("pilot" if pilot else "fetch")
    if (
        receipt["schema"] != schema or receipt["dataset_id"] != DATASET or receipt["status"] != "completed"
        or receipt["source_contract_sha256"] != file_sha256(contract) or receipt["scope"] != source["scope"]
        or release != source["release"] or release.get("license") != LICENSE
        or source["root"] != reg.default_root or source["experiment_id"] != experiment_id
        or (release.get("version"), release.get("use")) != ("V4", "academic_noncommercial")
        or not phase_supported
    ):
        raise ValueError("MIND requires a completed ScienceDB v4 source receipt pinned to CC BY-NC 4.0")
    if (
        release["archive"] != ARCHIVE_URL or release["record"] != "https://doi.org/10.57760/sciencedb.34326"
        or release.get("archive_bytes") != 74_409_645_600 or release.get("archive_etag") != '"6a9a3f08-1153291620"'
    ):
        raise ValueError("MIND acquisition receipt does not identify the official archive")
    experiment = contract.with_name(source["analysis_contract"])
    if receipt["analysis_contract_sha256"] != file_sha256(experiment):
        raise ValueError("MIND source inputs differ from the frozen analysis contract")
    design = read_mind_vendor_design(experiment) if vendor else yaml.safe_load(experiment.read_text())
    scope = source["scope"]
    if (
        scope["status"] != "healthy_public_automatic_markers" or scope["task"] != "mi2d"
        or {f"sub-{i:02d}" for i in scope["automatic_people"]} != set(AUTO)
        or scope["prohibited"] != ["manual_marker_records", "other_unspecified_runs", "test", "protected", "full_archive"]
        or design["source_people"] != scope["source_people"] or design["source_runs"] != scope["source_runs"]
    ):
        raise ValueError("MIND scope does not match the approved automatic-marker source/analysis plan")
    declared = {(f"sub-{i:02d}", r, s) for s, people in scope["source_people"].items()
                for i in people for r in scope["source_runs"][s]}
    if pilot:
        declared = {(source["pilot"]["subject"], source["pilot"]["run"], "train")}
        if declared != {("sub-01", "run-01", "train")}:
            raise ValueError("MIND pilot allows only the predeclared training record")
    records = {(r["subject"], r["run"], r["split"]) for r in receipt["records"]}
    if (
        records != declared or len(records) != len(receipt["records"])
        or any(p not in AUTO or s not in ("train", "validation") or r not in ("run-01", "run-02", "run-03")
               for p, r, s in records)
        or {person for person, _, s in records if s == "train"} & {person for person, _, s in records if s == "validation"}
    ):
        raise ValueError("MIND source receipt includes unsupported, duplicate or split-overlapping identities")
    if (subject, run, split) not in records:
        raise ValueError("MIND requested record outside the acquired subject cohort")
    expected = {}
    role_paths = _vendor_role_paths if vendor else _role_paths
    for person, record_run, partition in records:
        for (port, role), path in role_paths(person, record_run).items():
            if optical_only and role == "curry_dat":
                continue
            expected[path] = (person, None if role in SHARED[port] else record_run, partition, port, role)
    if pilot:
        prefix = "MIND_BIDS/sourcedata/sub-01/eeg/"
        extra = [item for item in receipt["assets"] if item["path"] not in expected]
        if (
            len(extra) != 3 or {x["role"] for x in extra} != {"curry_ceo", "curry_dap", "curry_rs3"}
            or any(not x["path"].startswith(prefix) or Path(x["path"]).parent.as_posix() != prefix.rstrip("/")
                   or Path(x["path"]).suffix != "." + x["role"].split("_")[1] for x in extra)
        ):
            raise ValueError("MIND source pilot native Curry metadata roles changed")
        expected.update({x["path"]: ("sub-01", "run-01", "train", "eeg", x["role"]) for x in extra})
    lookup = {r["path"]: r for r in receipt["assets"]}
    if len(lookup) != len(receipt["assets"]) or lookup.keys() != expected.keys():
        raise ValueError("MIND source receipt lacks exact archive member identities")
    for path, identity in expected.items():
        info = lookup[path]
        if (
            tuple(info[k] for k in ("subject", "run", "split", "modality", "role")) != identity
            or type(info["bytes"]) is not int or info["bytes"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", info["sha256"])
        ):
            raise ValueError("MIND source member identities or byte digests changed")
    paths, assets = {}, {}
    for key, member in role_paths(subject, run).items():
        if optical_only and key[1] == "curry_dat":
            continue
        path, info = root / member, lookup[member]
        if not path.is_file() or path.resolve() != path or path.stat().st_size != info["bytes"]:
            raise ValueError(f"MIND source member is absent or outside the verified path: {member}")
        paths[key], assets[key] = path, info
    for k, path in paths.items():
        if k[1] not in ("signal", "curry_dat", "vendor_optical_txt") and file_sha256(path) != assets[k]["sha256"]:
            raise ValueError(f"MIND metadata does not match the source receipt: {assets[k]['path']}")
    return paths, assets, dict(
        dataset_id=DATASET, release=release, source_manifest_sha256=file_sha256(manifest_path),
        source_contract_sha256=receipt["source_contract_sha256"], analysis_contract_sha256=receipt["analysis_contract_sha256"],
        marker_policy="official_automatic_dual_hardware_marker_participant_roster",
        subject=subject, run=run, split=split, files=list(assets.values()),
    )


def _vendor_pilot_paths(project, subject, run, split):
    paths, assets, provenance = _verified_paths(project, subject, run, split, pilot=True)
    paths = {k: path for k, path in paths.items() if k[1] != "signal"}
    assets = {k: row for k, row in assets.items() if k[1] != "signal"}
    reg = get_dataset_registration(DATASET)
    root = (project / reg.default_root).resolve()
    scope_path = project / SOURCE_CONTRACT.with_name("open_mind_source_supplements_v5.yaml")
    contract = yaml.safe_load(scope_path.read_text())
    record = {"subject": subject, "run": run, "split": split}
    expected_paths = _vendor_payload_paths(subject, run)
    for port, supplement in (("eeg", "curry"), ("nirs", "vendor_optical")):
        spec = contract[supplement]
        manifest_path = root / spec["manifest"]
        manifest = json.loads(manifest_path.read_text())
        if (manifest["schema"] != spec["schema"] or manifest["status"] != "completed"
                or manifest["record"] != record or manifest["dataset_id"] != DATASET
                or manifest["release"] != provenance["release"]
                or manifest["primary_pilot_manifest_sha256"] != provenance["source_manifest_sha256"]
                or manifest["source_contract_sha256"] != file_sha256(scope_path)):
            raise ValueError("MIND vendor pilot requires the exact two completed same-record supplements")
        expected = {k: name for k, name in expected_paths.items() if k[0] == port}
        found = {(item["modality"], item["role"]): item for item in manifest["assets"]}
        if len(found) != len(manifest["assets"]) or found.keys() != expected.keys():
            raise ValueError("MIND vendor pilot supplemental member roles changed")
        for key, name in expected.items():
            item = found[key]
            path = root / name
            if (item["path"] != name or any(item[k] != v for k, v in record.items())
                    or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
                    or not path.is_file() or path.resolve() != path or path.stat().st_size != item["bytes"]):
                raise ValueError("MIND supplemental file identity or native path changed")
            if key[1] not in ("curry_dat", "vendor_optical_txt") and file_sha256(path) != item["sha256"]:
                raise ValueError("MIND vendor pilot metadata differs from its exact receipt")
            paths[key], assets[key] = path, item
        provenance[f"{supplement}_receipt_sha256"] = file_sha256(manifest_path)
    provenance["files"] = list(assets.values())
    return paths, assets, provenance


def _geometry(optical, eeg):
    metres = {"m": 1., "cm": .01, "mm": .001}
    labels = optical["names"]
    source_idx = np.array([labels.index(a) for a, _ in optical["pair_ids"]])
    detector_idx = np.array([labels.index(b) for _, b in optical["pair_ids"]])
    xyz = optical["xyz"]
    optical["pair_midpoint_xyz"] = (xyz[source_idx] + xyz[detector_idx]) / 2
    optical["pair_distance_native"] = np.linalg.norm(xyz[source_idx] - xyz[detector_idx], axis=1)
    for geometry in (optical, eeg):
        unit = geometry["coordinate_unit"]
        if unit in metres:
            geometry["xyz_m"] = geometry["xyz"] * metres[unit]
    if optical["coordinate_unit"] in metres:
        scale = metres[optical["coordinate_unit"]]
        optical["pair_midpoint_xyz_m"] = optical["pair_midpoint_xyz"] * scale
        optical["pair_distance_m"] = optical["pair_distance_native"] * scale
    return optical, eeg


def _native_eeg_event_times(bids_events, markers, sample_rate_hz):
    keys = (3, *DIRECTIONS)
    qualified = bids_events[bids_events.value.isin(keys)].reset_index(drop=True)
    native = markers[markers.value.isin(keys)].reset_index(drop=True)
    if not len(native) or not np.array_equal(qualified.value, native.value):
        raise ValueError("MIND requires exact same-order native Curry and BIDS task identities")
    return qualified.assign(onset=native["sample"] / sample_rate_hz)


def _load_mind_record(project_root, subject, run, *, split, timing_bound_s, pilot, vendor=False, optical_only=False,
                      optical_max_distance_m=.065):
    """Load one receipted continuous MIND automatic-marker recording."""
    project = Path(project_root).resolve()
    require_dataset_loader(DATASET, "unified_native")
    paths, assets, provenance = _verified_paths(project, subject, run, split, pilot=pilot, vendor=vendor,
                                                optical_only=optical_only)
    read = lambda port, role: json.loads(paths[port, role].read_text())
    e_meta, o_meta = read("eeg", "metadata"), read("nirs", "metadata")
    for port in ("eeg", "nirs"):
        levels = read(port, "event_schema").get("trial_type", {}).get("Levels", {})
        if not set(TRIAL_TYPES.values()) | {"mi_start"} <= set(levels):
            raise ValueError("MIND event sidecar lacks the released directional labels")
    if (
        e_meta.get("TaskName") != "mi2d" or o_meta.get("TaskName") != "mi2d"
        or e_meta.get("SamplingFrequency") != 1000 or o_meta.get("SamplingFrequency") != 47.62
        or e_meta.get("EEGChannelCount") != 64 or o_meta.get("NIRSChannelCount") != 153
        or any(e_meta.get(k) != 0 for k in ("EOGChannelCount", "ECGChannelCount", "EMGChannelCount", "TriggerChannelCount"))
        or tuple(o_meta.get("Wavelengths", ())) != WAVELENGTHS
    ):
        raise ValueError("MIND signal sidecar does not describe the scoped native measurements")
    header, marker = paths["eeg", "header"], paths["eeg", "marker"]
    names, rate, markers = brainvision_links(header, marker, header.with_suffix(".eeg"))
    channel = pd.read_csv(paths["eeg", "channels"], sep="\t", dtype=str, keep_default_na=False)
    if (
        channel.name.tolist() != names or not channel.type.eq("EEG").all()
        or not channel.units.eq("uV").all() or not channel.status.isin(["good", "bad", "n/a"]).all()
        or not np.allclose(channel.sampling_frequency.astype(float), rate, atol=.05)
    ):
        raise ValueError("MIND EEG BIDS metadata disagrees with native voltage channels")
    eeg_events, nirs_events = (_strict_time_events(pd.read_csv(paths[m, "events"], sep="\t"), m) for m in ("eeg", "nirs"))
    _verify_eeg_event_markers(eeg_events, markers, rate)
    if not vendor:
        events = match_trial_events(eeg_events, nirs_events, timing_bound_s=timing_bound_s)
        _check_mind_task(events)
    opt_plan = _nirs_plan(paths["nirs", "channels"])
    pairs = opt_plan[1]
    opt_names = tuple(dict.fromkeys([p[0] for p in pairs] + [p[1] for p in pairs]))
    eeg_geometry = _read_geometry(paths["eeg", "electrodes"], names, read("eeg", "coordsystem"), "EEG")
    nirs_geometry = _read_geometry(paths["nirs", "optodes"], opt_names, read("nirs", "coordsystem"), "NIRS")
    nirs_geometry["pair_ids"] = pairs
    nirs_geometry, eeg_geometry = _geometry(nirs_geometry, eeg_geometry)
    waveform_roles = (("eeg", "curry_dat"), ("nirs", "vendor_optical_txt")) if vendor else (("eeg", "signal"), ("nirs", "signal"))
    for port, role in waveform_roles:
        if optical_only and port == "eeg":
            continue
        if file_sha256(paths[port, role]) != assets[port, role]["sha256"]:
            raise ValueError(f"MIND verified {port} waveform byte checksum changed")
    auxiliary = None
    if vendor:
        from .mind_vendor_optical import read_mind_vendor_optical

        (time, absorbance, hb, optical_valid, nirs_events, native_pairs,
         pair_valid, measurement) = read_mind_vendor_optical(paths["nirs", "vendor_optical_txt"], opt_plan, nirs_events)
        pair_valid &= np.isfinite(nirs_geometry["pair_midpoint_xyz"]).all(axis=1)
        for field in ("pair_midpoint_xyz", "pair_midpoint_xyz_m", "pair_distance_native", "pair_distance_m"):
            if field in nirs_geometry:
                nirs_geometry[field][~pair_valid] = np.nan
        nirs_geometry.update(pair_valid=pair_valid, native_pair_ids=native_pairs)
        if optical_only:
            events = match_trial_events(_native_eeg_event_times(eeg_events, markers, rate), nirs_events,
                                        timing_bound_s=timing_bound_s)
            _check_mind_task(events)
            return _vendor_optical_summary(measurement, time, optical_valid, nirs_geometry, eeg_geometry, events,
                                           optical_max_distance_m)

        from .mind_aux import load_curry_scalp

        eeg, eeg_valid, native_eeg, marker_audit, auxiliary = load_curry_scalp(paths, names, markers, channel.status.to_numpy())
        eeg_events = _native_eeg_event_times(eeg_events, native_eeg, eeg.sample_rate_hz)
        events = match_trial_events(eeg_events, nirs_events, timing_bound_s=timing_bound_s)
        _check_mind_task(events)
        provenance.update(native_curry_anchors=marker_audit, raw_optical_role="signed_vendor_absorbance_TXT")
    else:
        time, absorbance, hb, optical_valid, measurement = _read_nirs(paths["nirs", "signal"], opt_plan)
        eeg = _raw_eeg(header, names, rate)
        eeg_valid = np.isfinite(eeg.values) & channel.status.ne("bad").to_numpy()
        provenance["raw_optical_role"] = "signed_vendor_absorbance"
        native_pairs = pairs
    if events.eeg_onset_s.max() > (len(eeg.values) - 1) / rate or events.fnirs_onset_s.max() > time[-1]:
        raise ValueError("MIND directional markers exceed native record support")
    measurement.update(
        template_nominal_distance_m=o_meta.get("SourceDetectorDistance"),
        paired_three_wavelength_support=True,
        optical_artifact_review="native_status_plus_finite_samples",
    )
    fnirs = MindOpticalRecord(time, absorbance, hb, optical_valid, tuple(f"{a}_{b}" for a, b in native_pairs),
                              native_pairs, HB_UNIT, measurement, nirs_geometry)
    provenance.update(
        event_join="complete_ordered_directions_and_session_index_on_separate_clocks",
        absolute_interdevice_offset_known=False, scalp_voltage_unit="uV", timing_bound_s=timing_bound_s,
    )
    if not vendor:
        provenance["brainvision_calibrated_unit"] = "uV"
    return MindRecord(subject, run, split, eeg, fnirs, events, eeg_events, nirs_events, provenance,
                      eeg_valid, eeg_geometry, auxiliary)


def _check_mind_task(events):
    if "task" not in events or not events.value.map(TRIAL_TYPES).eq(events.task).all() or set(events.session) != {1, 2}:
        raise ValueError("MIND paired native directions or block grouping is not the released MI2D task")


def _vendor_optical_summary(measurement, time, valid, optical, eeg, events, max_distance_m):
    names = eeg["names"]
    anchor = np.stack([eeg["xyz_m"][names.index(k)] for k in ("C3", "C4")])
    midpoint = optical["pair_midpoint_xyz_m"]
    distances = np.linalg.norm(midpoint[:, None] - anchor[None, :], axis=-1)
    usable = optical["pair_valid"] & ~np.isin(measurement["channel_numbers"], measurement["exact_flat_two_color_channel_numbers"])
    closest = np.where(usable[:, None], distances, np.inf).argmin(axis=1)
    geometry_neighborhood = np.stack([(closest == k) & (distances[:, k] <= max_distance_m) & usable
                                      for k in range(anchor.shape[0])])
    return dict(
        optical_samples=len(time), optical_pairs=valid.shape[1], observed_pair_time_fraction=float(valid.all(-1).mean()),
        geometry_pairs_verified=measurement["geometry_match_count"],
        geometry_conflict_channel_numbers=measurement["geometry_conflict_channel_numbers"],
        exact_flat_two_color_channel_numbers=measurement["exact_flat_two_color_channel_numbers"],
        geometry_eligible_c3_c4_counts=geometry_neighborhood.sum(axis=1).astype(int).tolist(),
        directions=len(events), directions_within_timing_bound=int(events.timing_valid.sum()),
        max_abs_first_referenced_native_alignment_s=float(events.relative_residual_s.abs().max()),
        max_abs_vendor_vs_bids_marker_discrepancy_s=measurement["vendor_vs_bids_marker_max_abs_s"],
    )


def load_mind_record(project_root, subject, run, *, split, timing_bound_s=.25):
    """Load a record from the completed automatic-marker public experiment cohort."""
    return _load_mind_record(project_root, subject, run, split=split, timing_bound_s=timing_bound_s, pilot=False)


def load_mind_pilot_record(project_root, *, timing_bound_s=.25):
    """Smoke-test the separately receipted first training record and its native contract."""
    return _load_mind_record(project_root, "sub-01", "run-01", split="train",
                             timing_bound_s=timing_bound_s, pilot=True)


def load_mind_vendor_record(project_root, subject, run, *, split, timing_bound_s=.25):
    """Load the receipted v5.1 native Curry scalp/auxiliary and LABNIRS record."""
    return _load_mind_record(project_root, subject, run, split=split, timing_bound_s=timing_bound_s,
                             pilot=False, vendor=True)


def load_mind_vendor_pilot_record(project_root, *, timing_bound_s=.25):
    """Load the unchanged first training record through its two native supplements."""
    return _load_mind_record(project_root, "sub-01", "run-01", split="train",
                             timing_bound_s=timing_bound_s, pilot=True, vendor=True)


def qualify_mind_vendor_optical(project_root, subject, run, *, split, pilot=False, timing_bound_s=.25,
                                max_distance_m=.065):
    """Audit the optical-only phase against receipted EEG markers before EEG transport."""
    return _load_mind_record(project_root, subject, run, split=split, timing_bound_s=timing_bound_s,
                             pilot=pilot, vendor=True, optical_only=True, optical_max_distance_m=max_distance_m)
