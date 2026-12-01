"""Verified native CMx task-context records for the pinned public v2 study."""

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import yaml

from src.utils.io import file_sha256
from . import cmx7_mm as native
from .registry import get_dataset_registration, require_dataset_loader
from .unified_physiology import NativeEEGRecord, _read_edf


SCHEMA = "cmx7_mm_public_matched_context_v2"
CONTRACT = Path("experiments/configs/physiology_semantic_tokenizer/open_cmx_context_source_v2.yaml")
MANIFEST = "source_manifest_task_context_v2.json"
TASKS = ("mentalarithmetic", "nbackarithmetic")
SESSIONS = {"train": ["ses-01", "ses-02"], "validation": ["ses-03"]}
SUFFIXES = {
    port: dict(signal=f"{port}.{'edf' if port == 'eeg' else 'snirf'}", metadata=f"{port}.json",
               channels="channels.tsv", events="events.tsv")
    for port in ("eeg", "nirs")
}
SUFFIXES["beh"] = dict(pushbutton="recording-pushbutton_physio.tsv.gz",
                       pushbutton_metadata="recording-pushbutton_physio.json")


@dataclass(frozen=True)
class CMxContextRecord:
    subject: str
    session: str
    task: str
    split: str
    events: pd.DataFrame
    fnirs: native.CMxOpticalRecord
    eeg: NativeEEGRecord
    button_edges_s: np.ndarray | None
    button_intervals_s: np.ndarray | None
    provenance: dict
    _header_starts: tuple[datetime | None, datetime | None] = field(repr=False)


def _role_paths(subject, session, task):
    return {
        (port, role): f"{subject}/{session}/{port}/{subject}_{session}_task-{task}_{suffix}"
        for port, by_role in SUFFIXES.items() if port != "beh" or task == TASKS[1]
        for role, suffix in by_role.items()
    }


def _verified_paths(project, subject, session, task, split, *, optical_only=False):
    if split not in SESSIONS or session not in SESSIONS[split] or task not in TASKS or subject not in native.PARTICIPANTS:
        raise ValueError("CMx task context does not authorize this subject, session, task or split")
    registered = get_dataset_registration(native.DATASET)
    conf = project / CONTRACT
    cfg = yaml.safe_load(conf.read_text())
    scope = cfg["scope"]
    if (cfg["experiment_id"] != "TK-OPEN-CMX-CONTEXT-SOURCE-v2" or cfg["dataset_id"] != native.DATASET
            or cfg["root"] != registered.default_root or tuple(scope["tasks"]) != TASKS
            or scope["status"] != "healthy_public" or scope["prohibited"] != ["test", "protected", "other_tasks_or_sessions"]
            or cfg["release"]["base_url"] != native.RELEASE_URL or cfg["release"]["license"] != "CC0"):
        raise ValueError("CMx context source contract differs from the public release")
    cohorts = scope["cohorts"]
    n = int(subject[-3:])
    if n not in cohorts[split]["people"]:
        raise ValueError("CMx context subject is outside its registered split")
    if (set(cohorts) != set(SESSIONS) or any(cohorts[arm]["sessions"] != SESSIONS[arm] for arm in SESSIONS)
            or set(cohorts["train"]["people"]) & set(cohorts["validation"]["people"])
            or any(i <= 6 for i in cohorts["validation"]["people"])
            or any(i not in range(1, 31) or i in {8, 10, 11, 12, 13, 14, 17, 19}
                   for pop in cohorts.values() for i in pop["people"])):
        raise ValueError("CMx context has overlapping or inadmissible published identities")
    root = (project / cfg["root"]).resolve()
    manifest = root / MANIFEST
    receipt = json.loads(manifest.read_text())
    analysis = conf.with_name(cfg["analysis_contract"])
    prior = root / "source_manifest.json"
    prior_relative = Path(cfg["root"]) / "source_manifest.json"
    if (
        receipt["status"] != "completed" or receipt["schema"] != SCHEMA or receipt["dataset_id"] != native.DATASET
        or receipt["release"] != cfg["release"] or receipt["scope"] != scope
        or receipt["source_contract_sha256"] != file_sha256(conf)
        or Path(receipt["analysis_contract"]) != analysis.relative_to(project)
        or receipt["analysis_contract_sha256"] != file_sha256(analysis)
        or Path(receipt["previous_manifest"]) != prior_relative
        or receipt["previous_manifest_sha256"] != cfg["earlier_mentalarithmetic_manifest_sha256"]
        or receipt["previous_manifest_sha256"] != file_sha256(prior)
        or not 0 < receipt["additional_bytes"] <= cfg["max_additional_bytes"]
    ):
        raise ValueError("CMx context lacks a completed pinned source receipt")
    analysis_spec = yaml.safe_load(analysis.read_text())
    if (analysis_spec["source_people"] != {arm: pop["people"] for arm, pop in cohorts.items()}
            or tuple(analysis_spec["labels"]) != TASKS):
        raise ValueError("CMx context source roster or task labels differ from the frozen scientific contract")
    records = {(arm, f"sub-{i:03d}", ses) for arm, pop in cohorts.items()
               for i in pop["people"] for ses in pop["sessions"]}
    observed_records = {(r["split"], r["subject"], r["session"]) for r in receipt["records"]}
    if len(receipt["records"]) != len(records) or observed_records != records:
        raise ValueError("CMx context manifest record cohort differs")
    expected = {path: (arm, person, ses, name, port, role)
                for arm, person, ses in records
                for name in TASKS for (port, role), path in _role_paths(person, ses, name).items()}
    lookup = {r["path"]: r for r in receipt["assets"]}
    if len(lookup) != len(receipt["assets"]) or lookup.keys() != expected.keys():
        raise ValueError("CMx context source receipt contains unexpected BIDS assets")
    for path in expected:
        r = lookup[path]
        metadata = ("split", "subject", "session", "task", "modality", "role")
        _, _, ses, task_for_path, _, _ = expected[path]
        origin = "verified_v1_MA" if (ses, task_for_path) == ("ses-01", TASKS[0]) else "publisher_v1.0.0"
        if (
            tuple(r[key] for key in metadata) != expected[path] or r["origin"] != origin
            or r["url"] != native.RELEASE_URL + path or type(r["bytes"]) is not int or r["bytes"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", r["sha256"])
        ):
            raise ValueError("CMx context BIDS identities or source URIs changed")
    if receipt["additional_bytes"] != sum(r["bytes"] for r in lookup.values() if r["origin"] == "publisher_v1.0.0"):
        raise ValueError("CMx context acquired byte counts differ from the receipt")
    paths, assets = {}, []
    for key, item in _role_paths(subject, session, task).items():
        if optical_only and key[0] != "nirs":
            continue
        path, entry = root / item, lookup[item]
        if (not path.is_file() or path.resolve() != path or path.stat().st_size != entry["bytes"]
                or file_sha256(path) != entry["sha256"]):
            raise ValueError(f"CMx context source asset differs from its receipt: {item}")
        paths[key] = path
        assets.append(entry)
    return paths, dict(source_manifest_sha256=file_sha256(manifest), release=cfg["release"], files=assets)


def _events(path, task):
    if task == TASKS[0]:
        return native._events(path)
    events = pd.read_csv(path, sep="\t", usecols=["onset", "duration", "trial_type"])
    if (len(events) != 73 or events.trial_type.iloc[0] != "start"
            or events.trial_type.iloc[1:].value_counts().to_dict() != {"trigger": 54, "target": 18}
            or not np.array_equal(events.onset, np.r_[25., 26. + 2.5 * np.arange(72)])
            or not np.array_equal(events.duration, np.r_[.5, np.full(72, 1.5)])):
        raise ValueError("CMx context NB+MA events differ from the published paired prompt support")
    return events


def _optical(paths, task, events):
    metadata = json.loads(paths["nirs", "metadata"].read_text())
    if (metadata["TaskName"], metadata["NIRSChannelCount"]) != (task, 16):
        raise ValueError("CMx context optical task or channel count changed")
    columns, order = native._nirs_columns(paths["nirs", "channels"])
    time, intensity, unit = native._read_nirs(paths["nirs", "signal"], columns, order)
    rate = native._clock(time, unit, metadata, events)
    hb, mask, measurement = native.optical_to_relative_hb(time, intensity, float(events.onset.iloc[0]))
    measurement.update(sample_rate_hz=rate, native_time_unit_field=unit,
                       sidecar_nominal_sample_rate_hz=metadata["SamplingFrequency"],
                       time_coordinate="seconds_supported_by_native_grid_and_published_BIDS_duration",
                       position_region_basis="publisher_PFC_SMC_device_layout_and_SNIRF_detector_drawing")
    return native.CMxOpticalRecord(
        time, hb, mask, tuple("_".join(pair) for pair in native.PAIR_KEYS), native.PAIR_KEYS,
        tuple("PFC" if detector in ("D1", "D2") else "SMC" for _, detector in native.PAIR_KEYS),
        measurement["output_unit"], measurement,
    )


def _eeg(paths, task, events):
    metadata = json.loads(paths["eeg", "metadata"].read_text())
    columns = pd.read_csv(paths["eeg", "channels"], sep="\t", dtype=str)
    path = paths["eeg", "signal"]
    if (
        (metadata["TaskName"], metadata["EEGChannelCount"], metadata["TriggerChannelCount"]) != (task, 32, 0)
        or len(columns) != 32 or columns.name.duplicated().any() or not columns.type.eq("EEG").all()
        or not columns.units.eq("uV").all()
    ):
        raise ValueError("CMx context EEG sidecar does not describe 32 scalp channels in uV")
    values, rate, names, units = _read_edf(path)
    scalp = [i for i, name in enumerate(names) if name != "Status"]
    if (
        names.count("Status") != 1 or [names[i] for i in scalp] != columns.name.tolist()
        or [units[i] for i in scalp] != columns.units.tolist() or abs(rate - 250) > .2
        or abs(rate - float(metadata["SamplingFrequency"])) > .2
        or abs(len(values) / rate - float(metadata["RecordingDuration"])) > 1.1
        or (events.onset + events.duration).max() > (len(values) - 1) / rate
    ):
        raise ValueError("CMx context EEG native channel, sample rate or BIDS time support changed")
    return NativeEEGRecord(
        values[:, scalp], rate, tuple(columns.name), "uV", path,
        unit_evidence="EDF physical calibration and BIDS channels.tsv", channel_units=tuple(columns.units),
        reference=metadata["EEGReference"], channel_identity=dict(
            native_names=columns.name.tolist(), dropped_auxiliary=["Status"], sampling="native_EDF", timestamp_origin_s=0.),
    )


def _button_intervals(signal, start, rate, before, stop):
    if signal.ndim != 1 or len(signal) <= 1 or not np.isfinite(signal).all():
        return None, "invalid_voltage_trace"
    stop_time = start + (len(signal) - 1) / rate
    if start > before - 5 or stop_time < stop:
        return None, "incomplete_published_task_support"
    time = start + np.arange(len(signal)) / rate
    baseline = signal[(time >= before - 5) & (time < before)]
    offset = np.median(baseline)
    scale = np.quantile(np.abs(baseline - offset), .99)
    dev = np.abs(signal - offset)
    high = np.quantile(dev[(time >= before) & (time <= stop)], .995)
    if high <= max(.05, 10 * scale):
        return None, "button_voltage_plateaus_not_separated"
    present = dev > high / 2
    transitions = np.flatnonzero(np.diff(np.r_[False, present, False]))
    groups = transitions.reshape(-1, 2)
    # A very short excursion can be a blended edge or spike, not a press.
    groups = groups[(groups[:, 1] - groups[:, 0]) / rate >= .01]
    if not 1 <= len(groups) <= 72 or np.any(groups[:, 1] == len(signal)):
        return None, "button_voltage_events_unresolved"
    return start + groups / rate, "published_BIDS_relative_start_time_and_separated_voltage"


def _buttons(paths, events):
    meta = json.loads(paths["beh", "pushbutton_metadata"].read_text())
    if (meta.get("TaskName") != TASKS[1] or meta.get("Columns") != ["pushbutton"]
            or meta.get("pushbutton", {}).get("Units") != "V"
            or not isinstance(meta.get("StartTime"), (int, float))
            or not isinstance(meta.get("SamplingFrequency"), (int, float))
            or not np.isfinite([meta["StartTime"], meta["SamplingFrequency"]]).all()
            or abs(meta["SamplingFrequency"] - 148.13) > 2):
        return None, "unverified_BIDS_behavior_clock_or_unit"
    trace = pd.read_csv(paths["beh", "pushbutton"], sep="\t", header=None).to_numpy()
    if trace.shape[1] != 1 or not np.issubdtype(trace.dtype, np.number):
        return None, "invalid_voltage_trace"
    return _button_intervals(trace[:, 0], meta["StartTime"], meta["SamplingFrequency"],
                             events.onset.iloc[0], (events.onset + events.duration).max())


def _device_headers(paths):
    import h5py

    with paths["eeg", "signal"].open("rb") as f:
        block = f.read(184)
    try:
        eeg = datetime.strptime(block[168:184].decode("ascii"), "%d.%m.%y%H.%M.%S")
    except (ValueError, UnicodeDecodeError):
        eeg = None
    with h5py.File(paths["nirs", "signal"], "r") as f:
        tags = f["nirs/metaDataTags"]
        day, time = [native._decode_text(native._scalar(tags, tag)) for tag in ("MeasurementDate", "MeasurementTime")]
    try:
        nirs = datetime.fromisoformat(day + "T" + time)
    except ValueError:
        nirs = None
    return eeg, nirs


def paired_context_chronology(ma, combined):
    """Summarize within-device visit order without exporting a clock or a date."""
    if (ma.subject, ma.session, ma.split) != (combined.subject, combined.session, combined.split) or (ma.task, combined.task) != TASKS:
        raise ValueError("chronology expects this participant's matched MA and NB+MA contexts")
    elapsed = []
    for a, b in zip(ma._header_starts, combined._header_starts, strict=True):
        if a is None or b is None or a.date() != b.date() or a.tzinfo != b.tzinfo:
            return dict(status="unverified_header_clock", combined_after_ma=None, seconds_between_task_starts=None)
        elapsed.append((b - a).total_seconds())
    # The two source files cover separate 215 s blocks from one roughly
    # 30-minute visit. Exact equal flags or reused placeholder dates give no order.
    if (np.sign(elapsed[0]) != np.sign(elapsed[1])
            or any(not 215 <= abs(gap) <= 2400 for gap in elapsed) or abs(elapsed[0] - elapsed[1]) > 2):
        return dict(status="discordant_or_placeholder_header_time", combined_after_ma=None, seconds_between_task_starts=None)
    return dict(status="agrees_in_both_device_headers", combined_after_ma=elapsed[0] > 0,
                seconds_between_task_starts=float(abs(np.mean(elapsed))))


def load_cmx_context_record(project_root, subject, session, task, *, split):
    """Read matching task labels over the independent public source contract."""
    project = Path(project_root).resolve()
    require_dataset_loader(native.DATASET, "unified_native")
    paths, provenance = _verified_paths(project, subject, session, task, split)
    events = _events(paths["nirs", "events"], task)
    if not events.equals(_events(paths["eeg", "events"], task)):
        raise ValueError("CMx context modality clocks disagree on released BIDS phase")
    fnirs, eeg = _optical(paths, task, events), _eeg(paths, task, events)
    intervals, status = _buttons(paths, events) if task == TASKS[1] else (None, "no_MA_button_protocol")
    provenance.update(
        dataset_id=native.DATASET, schema=SCHEMA, timing="aligned_by_published_BIDS_phase",
        hardware_offset_s=None, hardware_drift_s_per_s=None, button_status=status,
        observation="one continuous task block per released BIDS file", subject=subject, session=session, split=split, task=task,
    )
    return CMxContextRecord(
        subject, session, task, split, events, fnirs, eeg,
        None if intervals is None else intervals.ravel(), intervals, provenance, _device_headers(paths),
    )


def load_cmx_context_optical_record(project_root, subject, session, task, *, split):
    """Read only the optical assets of one eligible v2 task-context record."""
    project = Path(project_root).resolve()
    require_dataset_loader(native.DATASET, "unified_native")
    paths, provenance = _verified_paths(project, subject, session, task, split, optical_only=True)
    events = _events(paths["nirs", "events"], task)
    provenance.update(
        dataset_id=native.DATASET, schema=SCHEMA, timing="published_optical_BIDS_phase",
        subject=subject, session=session, split=split, task=task,
    )
    return _optical(paths, task, events), events, provenance
