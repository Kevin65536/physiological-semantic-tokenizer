"""Verified independent ECG references for the public CMx cardiac studies."""

from dataclasses import asdict, dataclass
from fractions import Fraction
import gzip
import json
from pathlib import Path
import re

import numpy as np
from scipy.signal import resample_poly
import yaml

from src.utils.io import file_sha256
from . import cmx7_mm, cmx7_mm_context, mind_cardiac
from .registry import get_dataset_registration


SUBJECT = "sub-001"
ASSET_PREFIX = "sub-001/ses-01/beh/sub-001_ses-01_task-mentalarithmetic_recording-ECG_physio"
ASSET_PATHS = (f"{ASSET_PREFIX}.json", f"{ASSET_PREFIX}.tsv.gz")
NATIVE_RATE_HZ = 1882.453362622982
DETECTOR_RATE_HZ = 1000
DETECTOR_MAX_BAND_EDGE_HZ = 35.5
PANEL_ID = "TK-OPEN-CMX-RECORD-CARDIAC-v1"
PANEL_CONFIG = cmx7_mm_context.CONTRACT.with_name("open_cmx_record_cardiac_v1.yaml")
PANEL_INPUT = Path("experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v6/cmx_record_cardiac_v1/input")
PANEL_BUDGET_BYTES = 250_000_000


@dataclass(frozen=True)
class CMxECG:
    values_mv: np.ndarray
    sample_rate_hz: float
    start_s: float
    device_description: str


class InvalidECGExportError(ValueError):
    """The verified export cannot be interpreted as the contracted ECG signal."""


def verify_asset(path, asset):
    if (not path.is_file() or path.resolve() != path.absolute()
            or path.stat().st_size != asset["bytes"] or file_sha256(path) != asset["sha256"]):
        raise ValueError(f"CMx ECG asset differs from its pinned length or digest: {asset['path']}")


def load_ecg(root, assets):
    """Verify both pinned bytes before parsing the single released voltage column."""
    if tuple(row["path"] for row in assets) != ASSET_PATHS:
        raise ValueError("CMx ECG requires the two registered files of the same calibration record")
    return _load_ecg(root, assets, "mentalarithmetic", pilot=True)


def _load_ecg(root, assets, task, *, pilot=False):
    paths = [Path(root) / row["path"] for row in assets]
    for path, asset in zip(paths, assets, strict=True):
        verify_asset(path, asset)
    sidecar, body = paths
    try:
        info = json.loads(sidecar.read_text())
        channel = info["ecg"]
        rate, start = float(info["SamplingFrequency"]), float(info["StartTime"])
        if (info["Columns"] != ["ecg"] or channel["Units"] != "mV"
                or not np.isfinite([rate, start]).all() or rate <= 2 * DETECTOR_MAX_BAND_EDGE_HZ
                or (pilot and (rate != NATIVE_RATE_HZ or start != 0))
                or info["Manufacturer"] != "Delsys, USA" or info["TaskName"] != task
                or channel["Description"] != "Continuous recording using Avanti EKG wireless sensor"):
            raise ValueError("CMx ECG sidecar differs from the registered native signal identity")
        with gzip.open(body, "rt", encoding="ascii") as stream:
            values = np.fromiter((_read_sample(row) for row in stream), dtype=float)
        if not len(values):
            raise ValueError("CMx ECG body carries no samples")
    except (ValueError, KeyError, TypeError, OSError, EOFError) as exc:
        raise InvalidECGExportError(str(exc)) from exc
    return CMxECG(values, rate, start, channel["Description"])


def _read_sample(row):
    field = row.rstrip("\r\n")
    if "\t" in field:
        raise ValueError("CMx ECG waveform does not contain exactly one TSV field per sample")
    return np.nan if field.strip().lower() in {"", "n/a", "na"} else float(field)


def native_bounds(index, fs_hz):
    """Nonoverlapping half-open 30-second windows on the released ECG clock."""
    edge_s = mind_cardiac.WINDOW_SECONDS * np.array([index, index + 1])
    start, stop = np.ceil(edge_s * fs_hz - 1e-8).astype(int)
    return slice(int(start), int(stop))


def detector_peaks(ecg, *, mapping_audit=None):
    """Apply the frozen 1 kHz detectors independently to contiguous finite support."""
    values, rate = ecg.values_mv, ecg.sample_rate_hz
    ratio = Fraction(DETECTOR_RATE_HZ / rate).limit_denominator(10_000)
    if abs(float(ratio) * rate / DETECTOR_RATE_HZ - 1) * len(values) / rate > .001:
        raise InvalidECGExportError("conversion to the detector clock exceeds 1 ms over the recording")
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(values), False]))
    a, b = [], []
    for start, stop in edges.reshape(-1, 2):
        if stop - start < round(mind_cardiac.WINDOW_SECONDS * rate):
            continue
        stretch = values[start:stop]
        if not np.ptp(stretch) > 0:
            continue
        uv = resample_poly(stretch * 1000., ratio.numerator, ratio.denominator, padtype="line")
        peaks = mind_cardiac.detect_ecg_peaks(uv, DETECTOR_RATE_HZ)
        for name, column, found in (("mne", a, peaks.mne), ("energy", b, peaks.energy)):
            native = np.rint(found / float(ratio)).astype(int) + start
            native = native[native < stop]
            column.extend(native)
            if mapping_audit is not None:
                report = mapping_audit.setdefault(name, dict(detector_candidates=0, detector_collisions=0,
                                             detector_min_gap_ms=None, native_candidates=0, native_collisions=0))
                spacing = np.diff(found)
                report["detector_candidates"] += len(found)
                report["detector_collisions"] += int(np.count_nonzero(spacing <= 0))
                if len(spacing):
                    gap = float(np.min(spacing) * 1000 / DETECTOR_RATE_HZ)
                    previous = report["detector_min_gap_ms"]
                    report["detector_min_gap_ms"] = gap if previous is None else min(previous, gap)
                report["native_candidates"] += len(native)
                report["native_collisions"] += int(np.count_nonzero(np.diff(native) <= 0))
    return mind_cardiac.ECGPeaks(np.asarray(a, dtype=int), np.asarray(b, dtype=int))


def _window_peaks(peaks, support, rate):
    edge = round(mind_cardiac.ECG_EDGE_SECONDS * rate)
    start, stop = support.start + edge, support.stop - edge
    return tuple(found[(found >= start) & (found < stop)] for found in (peaks.mne, peaks.energy))


def audit_windows(ecg, peaks):
    """Report each complete native ECG window independently of both predictor files."""
    values, rate = ecg.values_mv, ecg.sample_rate_hz
    window_count = int(len(values) / rate / mind_cardiac.WINDOW_SECONDS)
    for index in range(window_count):
        support = native_bounds(index, rate)
        window = values[support]
        missing = int(np.count_nonzero(~np.isfinite(window)))
        if missing or not np.ptp(window) > 0:
            reason = "nonfinite_ecg_samples" if missing else "constant_ecg_samples"
            label = mind_cardiac.ECGLabel(np.nan, np.nan, np.nan, 0, 0, 0, 0, reason)
        else:
            a, b = _window_peaks(peaks, support, rate)
            if any(np.any(np.diff(found) <= 0) for found in (a, b)):
                label = mind_cardiac.ECGLabel(np.nan, np.nan, np.nan, len(a), len(b), 0, 0,
                                               "ecg_peak_sample_collision")
            else:
                label = mind_cardiac.make_ecg_label(peaks, support, rate)
        counts = max(label.mne_count, label.energy_count)
        match_fraction = label.matched_count / counts if counts and label.status != "ecg_peak_sample_collision" else None
        yield dict(window_index=index + 1, start_s=index * mind_cardiac.WINDOW_SECONDS,
                   stop_s=(index + 1) * mind_cardiac.WINDOW_SECONDS,
                   start_sample=support.start, stop_sample_exclusive=support.stop,
                   nonfinite_samples=missing, match_fraction=match_fraction,
                   **asdict(label))


def panel_roster(project):
    """Bind the formal ECG panel to the already verified public context roster."""
    project = Path(project)
    conf, context_conf = (project / path for path in (PANEL_CONFIG, cmx7_mm_context.CONTRACT))
    cfg, context = (yaml.safe_load(path.read_text()) for path in (conf, context_conf))
    release, scope = cfg["release"], context["scope"]
    cohorts = scope["cohorts"]
    root = (project / get_dataset_registration(cmx7_mm.DATASET).default_root).resolve()
    if (cfg["experiment_id"] != PANEL_ID or cfg["context_contract"] != context_conf.name
            or Path(cfg["output"]) != PANEL_INPUT.parent or context["root"] != release["root"]
            or (project / release["root"]).resolve() != root
            or release["version"] != "1.0.0" or release["data_license"] != "CC0"
            or release["catalog"] != cmx7_mm.RELEASE_URL + "manifest.json"
            or tuple(scope["tasks"]) != cmx7_mm_context.TASKS or set(cohorts) != {"train", "validation"}
            or any(cohorts[key]["sessions"] != visits for key, visits in cmx7_mm_context.SESSIONS.items())
            or len(set(cohorts["train"]["people"])) != 9 or len(set(cohorts["validation"]["people"])) != 8
            or set(cohorts["train"]["people"]) & set(cohorts["validation"]["people"])):
        raise ValueError("CMx ECG scope differs from the registered public context panel")
    path = root / cmx7_mm_context.MANIFEST
    receipt = json.loads(path.read_text())
    identity = dict(contract_sha256=file_sha256(conf), context_contract_sha256=file_sha256(context_conf),
                    context_manifest_sha256=file_sha256(path))
    records = [(split, f"sub-{person:03d}", visit) for split, pop in cohorts.items()
               for person in pop["people"] for visit in pop["sessions"]]
    if (receipt["status"] != "completed" or receipt["schema"] != cmx7_mm_context.SCHEMA
            or receipt["scope"] != scope or receipt["source_contract_sha256"] != identity["context_contract_sha256"]
            or len(receipt["records"]) != 26
            or {(r["split"], r["subject"], r["session"]) for r in receipt["records"]} != set(records)
            or len(set(records)) != 26 or len(records) != 26):
        raise ValueError("CMx ECG requires the existing verified context receipt and 26 person-visits")
    roster = [dict(split=split, subject=person, session=visit, task=task)
              for split, person, visit in records for task in scope["tasks"]]
    return root, roster, identity


def panel_asset_paths(record):
    person, visit, task = (record[key] for key in ("subject", "session", "task"))
    stem = f"{person}/{visit}/beh/{person}_{visit}_task-{task}_recording-ECG_physio"
    return stem + ".json", stem + ".tsv.gz"


def valid_publisher_asset(asset, path):
    algorithm = "git_blob_sha1" if path.endswith(".json") else "sha256"
    hex_length = 40 if algorithm == "git_blob_sha1" else 64
    return (asset["path"] == path and asset["url"] == cmx7_mm.RELEASE_URL + path
            and asset["checksum_algorithm"] == algorithm and type(asset["bytes"]) is int
            and 0 < asset["bytes"] <= PANEL_BUDGET_BYTES
            and re.fullmatch(rf"[0-9a-f]{{{hex_length}}}", asset["checksum"]) is not None)


def load_panel_ecg(project_root, subject, session, task, *, split):
    """Return an admitted ECG after checking its formal intake receipt and both files."""
    project = Path(project_root)
    root, roster, identity = panel_roster(project)
    requested = dict(split=split, subject=subject, session=session, task=task)
    if requested not in roster:
        raise ValueError("CMx ECG request is outside the registered person-session-task roster")
    receipt = json.loads((project / PANEL_INPUT / "source_manifest.json").read_text())
    if (receipt["status"] != "completed" or receipt["experiment_id"] != PANEL_ID
            or receipt["identity"] != identity or len(receipt["records"]) != len(roster)
            or [{key: row[key] for key in requested} for row in receipt["records"]] != roster
            or not 0 <= receipt["retained_asset_bytes"] <= PANEL_BUDGET_BYTES):
        raise ValueError("CMx ECG requires a completed intact formal intake receipt")
    row = receipt["records"][roster.index(requested)]
    expected, assets = panel_asset_paths(requested), row["assets"]
    if row["status"] == "missing_ecg_assets":
        if assets or not row["missing_paths"] or not set(row["missing_paths"]) <= set(expected):
            raise ValueError("CMx ECG missingness has unexpected receipts or paths")
        return None
    if (row["status"] != "verified" or row["missing_paths"] or len(assets) != 2 or
            any(not valid_publisher_asset(asset, path) or not re.fullmatch("[0-9a-f]{64}", asset["sha256"])
                for asset, path in zip(assets, expected, strict=True))):
        raise ValueError("CMx ECG intake asset metadata differs from the pinned release")
    return _load_ecg(root, assets, task)


def _accepted_rr(peaks, support, rate):
    """Return the same within-window continuous RR used by the frozen qualification."""
    a, b = _window_peaks(peaks, support, rate)
    pairs = mind_cardiac.match_beat_indices(a, b, round(mind_cardiac.ECG_MATCH_SECONDS * rate))
    continuous = (np.diff(pairs, axis=0) == 1).all(axis=1)
    rr = np.diff(a[pairs[:, 0]] / rate)[continuous]
    return rr[(rr >= 60 / mind_cardiac.MAX_BPM) & (rr <= 60 / mind_cardiac.MIN_BPM)]


def label_panel_ecg(ecg, *, peaks=None):
    """Pool accepted RR within each coverage panel, preserving all ECG window decisions."""
    if ecg is None:
        missing = dict(status="missing_ecg_assets", bpm=None, median_period_s=None,
                       planned_windows=0, qualified_windows=0, clean_interval_count=0)
        return dict(full=missing, central=missing.copy(), windows=[], timing=None)
    rate = ecg.sample_rate_hz
    duration = len(ecg.values_mv) / rate
    if peaks is None:
        peaks = detector_peaks(ecg)
    rows, intervals = list(audit_windows(ecg, peaks)), {}
    for row in rows:
        center = (row["start_s"] + row["stop_s"]) / 2
        row["central"] = .2 * duration <= center <= .8 * duration
        if row["status"] == "supported":
            support = slice(row["start_sample"], row["stop_sample_exclusive"])
            rr = _accepted_rr(peaks, support, rate)
            if len(rr) != row["clean_interval_count"]:
                raise RuntimeError("accepted RR intervals differ from the frozen ECG quality algorithm")
            intervals[row["window_index"]] = rr
        else:
            row.update(bpm=None, mean_period_s=None, median_period_s=None)

    def aggregate(windows, minimum):
        usable = [intervals[row["window_index"]] for row in windows if row["status"] == "supported"]
        count = sum(map(len, usable))
        passed = len(usable) >= minimum
        median = float(np.median(np.concatenate(usable))) if passed else None
        return dict(status="supported" if passed else "insufficient_qualified_windows",
                    bpm=(60 / median) if passed else None, median_period_s=median, planned_windows=len(windows),
                    qualified_windows=len(usable), clean_interval_count=count)

    return dict(full=aggregate(rows, 2), central=aggregate([row for row in rows if row["central"]], 1),
                windows=rows, timing=dict(native_start_time_s=ecg.start_s, native_duration_s=duration,
                sample_rate_hz=rate, samples=len(ecg.values_mv),
                upsampled_for_frozen_detectors=rate < DETECTOR_RATE_HZ, native_nyquist_hz=rate / 2,
                native_sample_period_s=1 / rate,
                nonfinite_samples=int(np.count_nonzero(~np.isfinite(ecg.values_mv)))))
