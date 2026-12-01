"""Independent record-level periodicity evidence from CMx native EEG and optodes."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from src.foundation import cardiac_rate
from src.utils.io import file_sha256
from . import cmx7_mm as native
from . import cmx7_mm_context as context
from .registry import get_dataset_registration, require_dataset_loader
from .unified_physiology import NativeEEGRecord


SUPPORTS = ("full", "central")
MODALITIES = ("eeg", "optical", "eeg_car")
WINDOW_SECONDS = 30
CENTRAL_FRACTION = .6
MINIMUM_WINDOWS = {"full": 2, "central": 1}


@dataclass(frozen=True)
class NativeOpticalIntensity:
    values_v: np.ndarray
    sample_rate_hz: float
    valid: np.ndarray
    path_keys: tuple[tuple[str, str], ...] = native.PAIR_KEYS
    wavelengths_nm: tuple[int, ...] = native.WAVELENGTHS


@dataclass(frozen=True)
class RecordObservations:
    eeg: NativeEEGRecord | None
    optical: NativeOpticalIntensity | None
    source_errors: dict[str, str]
    source_manifest_sha256: str


@dataclass(frozen=True)
class RecordRateEvidence:
    evidence: cardiac_rate.RateEvidence
    physical_bpm: float
    planned_windows: int
    available_windows: int
    status: str


def _read_native_optical(paths, task, events):
    metadata = json.loads(paths["nirs", "metadata"].read_text())
    if (metadata["TaskName"], metadata["NIRSChannelCount"]) != (task, len(native.PAIR_KEYS)):
        raise ValueError("CMx optical task or path count differs from the released source")
    columns, order = native._nirs_columns(paths["nirs", "channels"])
    timestamps, intensity, unit = native._read_nirs(paths["nirs", "signal"], columns, order)
    rate = native._clock(timestamps, unit, metadata, events)
    valid = np.isfinite(intensity) & (intensity > 0)
    return NativeOpticalIntensity(intensity, rate, valid)


def load_cmx_cardiac_observations(project_root, subject, session, task, *, split):
    """Verify source receipts and read only the requested scalp and optical inputs."""
    project = Path(project_root).resolve()
    require_dataset_loader(native.DATASET, "unified_native")
    # The context owner checks the full receipt even in optical-only mode.
    # Check the same receipt's EEG files without accessing the button stream.
    paths, identity = context._verified_paths(project, subject, session, task, split, optical_only=True)
    root = (project / get_dataset_registration(native.DATASET).default_root).resolve()
    receipt_bytes = (root / context.MANIFEST).read_bytes()
    if sha256(receipt_bytes).hexdigest() != identity["source_manifest_sha256"]:
        raise ValueError("CMx context source manifest changed while verifying the cardiac inputs")
    entries = {row["path"]: row for row in json.loads(receipt_bytes)["assets"]}
    for key, relative_path in context._role_paths(subject, session, task).items():
        if key[0] != "eeg":
            continue
        path, entry = root / relative_path, entries[relative_path]
        if (not path.is_file() or path.resolve() != path or path.stat().st_size != entry["bytes"]
                or file_sha256(path) != entry["sha256"]):
            raise ValueError(f"CMx context EEG asset differs from its receipt: {relative_path}")
        paths[key] = path

    signals, errors = {}, {}
    for port, reader in (("eeg", context._eeg), ("nirs", _read_native_optical)):
        try:
            events = context._events(paths[port, "events"], task)
            signals[port] = reader(paths, task, events)
        except (KeyError, OSError, ValueError) as exc:
            errors["optical" if port == "nirs" else port] = str(exc)
    return RecordObservations(signals.get("eeg"), signals.get("nirs"), errors,
                              identity["source_manifest_sha256"])


def record_windows(samples, fs_hz):
    """Return each complete window and its fixed middle-60-percent membership."""
    if not np.isfinite(fs_hz) or fs_hz <= 0 or samples < 0:
        raise ValueError("CMx cardiac windows require a valid native clock")
    duration = samples / fs_hz
    half_central = CENTRAL_FRACTION / 2
    count = int(np.floor((samples + 1e-6) / (WINDOW_SECONDS * fs_hz)))
    for index in range(count):
        start = index * WINDOW_SECONDS
        center = (start + WINDOW_SECONDS / 2) / duration
        yield (slice(round(start * fs_hz), round((start + WINDOW_SECONDS) * fs_hz)),
               .5 - half_central - 1e-12 <= center <= .5 + half_central + 1e-12)


def _log_optical(window, valid):
    # Within-window centering later in the extractor turns this into relative OD.
    absorbance = np.full(window.shape, np.nan)
    np.log(window, out=absorbance, where=valid)
    return -absorbance


def _summarize(windows, support, source_error):
    present = [window for window in windows if window.available]
    available = len(present) >= MINIMUM_WINDOWS[support]
    if present:
        scores = np.median(np.stack([window.scores for window in present]), axis=0)
        quality = np.median(np.stack([window.quality for window in present]), axis=0)
    else:
        scores = np.zeros((len(cardiac_rate.BPM_GRID), len(cardiac_rate.SCORE_NAMES)))
        quality = np.zeros(len(cardiac_rate.QUALITY_NAMES))
    evidence = cardiac_rate.RateEvidence(scores, quality, available)
    physical_bpm = (float(np.median([cardiac_rate.consensus_rate(window, None) for window in present]))
                    if available else np.nan)
    status = "supported" if available else "insufficient_available_windows"
    if source_error:
        status = "invalid_native_source"
    elif not windows:
        status = "no_complete_windows"
    return RecordRateEvidence(evidence, physical_bpm, len(windows), len(present), status)


def summarize_observations(record):
    """Aggregate native waveform evidence on the two declaratively fixed supports."""
    estimates = {modality: [] for modality in MODALITIES}
    if record.eeg is not None:
        eeg = record.eeg.values
        rate = record.eeg.sample_rate_hz
        for window, central in record_windows(len(eeg), rate):
            for modality, remove_common in (("eeg", False), ("eeg_car", True)):
                evidence = cardiac_rate.cmx_eeg_rate_evidence(eeg[window], rate, remove_common=remove_common)
                estimates[modality].append((evidence, central))
    if record.optical is not None:
        optical = record.optical
        rate = optical.sample_rate_hz
        for window, central in record_windows(len(optical.values_v), rate):
            valid = optical.valid[window]
            absorbance = _log_optical(optical.values_v[window], valid)
            evidence = cardiac_rate.cmx_optical_rate_evidence(absorbance, rate, valid=valid)
            estimates["optical"].append((evidence, central))
    return {
        (support, modality): _summarize(
            [evidence for evidence, central in estimates[modality] if support == "full" or central],
            support, record.source_errors.get("eeg" if modality == "eeg_car" else modality),
        )
        for support in SUPPORTS for modality in MODALITIES
    }
