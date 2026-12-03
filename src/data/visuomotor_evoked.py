"""Display-locked trial coordinates and bounded local sources for OSF cfdsz."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .mind_aux import read_curry_events
from .visuomotor import eeg_timing, read_probe
from .visuomotor_panel import BLOCKS, TRIALS, read_layout, scalp_prefix, source_bytes
from ..utils.io import file_sha256


DISPLAY_FAMILIES = ((1, 43), (101, 143), (201, 243))
POSTERIOR = (("P3", "P4"), ("P7", "P8"), ("O1", "O2"))
FRONTAL = (("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"))
CENTRAL = (("FC3", "FC4"), ("C3", "C4"), ("CP3", "CP4"))
BASELINE = (-.150, -.020)
RESPONSE = ((.080, .110), (.110, .140), (.140, .170))
PRE_BASELINE = (-.680, -.550)
PRE_RESPONSE = ((-.450, -.420), (-.420, -.390), (-.390, -.360))
MOVEMENT_CODE = (250, 251)
REGIONS = {"posterior": POSTERIOR, "frontal": FRONTAL, "central": CENTRAL, "pre": POSTERIOR}


@dataclass(frozen=True)
class RetainedPanel:
    source_root: Path
    receipt: dict
    records: tuple[dict, ...]
    people: tuple[int, ...]
    reference_scalp: tuple[str, ...]
    trials: pd.DataFrame
    behavior: pd.DataFrame

    @property
    def records_by_subject(self):
        return {entry["subject"]: entry for entry in self.records}


def open_retained_panel(project_root, *, prepared_sha, audit_sha):
    """Open only the versioned manifests and derived ledgers of the completed v8 panel."""
    study = Path(project_root) / "experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v8"
    prepared = study / "visuomotor_latency_v1_1"
    receipt = prepared / "prepared_receipt.json"
    original = study / "visuomotor_latency_v1"
    audit = study / "visuomotor_stimulus_timing_audit_v1/summary_public.json"
    if file_sha256(receipt) != prepared_sha or file_sha256(audit) != audit_sha:
        raise ValueError("v9 requires the frozen v8 source and display audit identities")
    retained = json.loads(receipt.read_text())
    display = json.loads(audit.read_text())
    headers = original / "source_headers.json"
    if (retained["status"] != "completed" or display["status"] != "completed"
            or display["prior_prepared_sha256"] != prepared_sha
            or file_sha256(headers) != retained["source_headers_sha256"]
            or retained["source_inventory_sha256"] != json.loads(headers.read_text())["source_inventory_sha256"]):
        raise ValueError("incompatible v8 source receipts for v9")
    for name in ("source_manifest_local.json", "trials_local.csv", "targets_local.csv"):
        if file_sha256(prepared / name) != retained["files"][name]:
            raise ValueError(f"changed retained v8 file {name}")
    records = tuple(json.loads((prepared / "source_manifest_local.json").read_text())["records"])
    roster = tuple(int(row["subject"][3:]) for row in records if "behavior" in row["files"])
    if roster != tuple(n for n in range(1, 25) if n not in (2, 8)):
        raise ValueError("v9 scope is the fixed 22 behavior-source participants only")
    scalp = tuple(json.loads(headers.read_text())["records"][0]["scalp"])
    trials = pd.read_csv(prepared / "trials_local.csv")
    behavior = pd.read_csv(prepared / "targets_local.csv")
    fields = ["trial_row", "subject", "split", "block", "trial"]
    if (not trials[fields].equals(behavior[fields]) or len(trials) != 24 * len(BLOCKS) * TRIALS
            or not np.array_equal(trials.trial_row, np.arange(len(trials)))):
        raise ValueError("retained roster and behavioral rows disagree")
    data = Path(project_root) / "data/OSF_cfdsz_visuomotor_v1/visuomotor_latency_v1"
    return RetainedPanel(data, retained, records, roster, scalp, trials, behavior)


def verified_sidecars(root, record):
    folder = Path(root) / record["subject"]
    paths = {}
    for role in ("dpa", "ceo"):
        source = record["files"][role]
        path = folder / source["role"]
        if file_sha256(path) != source["sha256"]:
            raise ValueError("native Curry header or marker sidecar changed")
        paths[role] = path
    return paths


def block_bounds(events, block, sample_count):
    first, last = (events[events[:, 1] == mark, 0] for mark in (252, 253))
    if len(first) == 6:
        start = first[block - 1]
        limit = first[block] if block < 6 else sample_count + 1
        stop = last[(last > start) & (last < limit)].item()
    elif len(last) == 6:
        stop = last[block - 1]
        floor = last[block - 2] if block > 1 else -1
        start = first[(first > floor) & (first < stop)].item()
    else:
        raise ValueError("no native task block boundary lattice")
    return start, stop


def pair_events(events, flags, sample_count, block):
    """Identify the first display and later position mark without choosing a nearest hit."""
    start, stop = block_bounds(events, block, sample_count)
    native = events[(events[:, 0] > start) & (events[:, 0] < stop)]
    samples, code = native.T
    target = native[(code >= 81) & (code <= 86)]
    if len(target) != TRIALS or not np.array_equal(target[:, 1] - 80, flags):
        raise ValueError("retained trial order no longer matches original Curry position identities")
    before = np.r_[start, target[:-1, 0]]
    after = np.r_[target[1:, 0], stop]
    is_display = np.logical_or.reduce([(code >= lo) & (code <= hi) for lo, hi in DISPLAY_FAMILIES])
    rows = []
    for i, (previous, (position, mark), next_position) in enumerate(zip(before, target, after, strict=True)):
        tag = int(mark - 80)
        base = 0 if i < 43 else 100 if tag <= 3 else 200
        plausible = (samples > previous) & (samples < position) & is_display
        found = native[plausible]
        outcome = native[(samples > position) & (samples < next_position) & np.isin(code, (249, *MOVEMENT_CODE))]
        paired = len(found) == 1 and base + 1 <= found[0, 1] <= base + 43
        fields = dict(display_sample=int(found[0, 0]) if paired else None, position_sample=int(position),
                      response_sample=int(outcome[0, 0]) if len(outcome) == 1 else None,
                      response_code=int(outcome[0, 1]) if len(outcome) == 1 else None,
                      event_status="paired" if paired else "ambiguous_or_missing_display_code")
        rows.append(fields)
    return rows


def participant_events(panel, subject):
    """Return immutable event design and separate position labels for the planned hard trials."""
    record = panel.records_by_subject[f"sub{subject}"]
    src = verified_sidecars(panel.source_root, record)
    timing = eeg_timing(src["dpa"])
    native = read_curry_events(src["ceo"], timing)
    ids = ["trial_row", "subject", "split", "block", "trial"]
    raw = panel.trials[panel.trials.subject.eq(record["subject"])]
    targets = panel.behavior[panel.behavior.subject.eq(record["subject"])]
    if len(raw) != len(BLOCKS) * TRIALS:
        raise ValueError("incomplete retained planned ledger for the declared scope")
    state = {row["block"]: row for row in record["blocks"]}
    events, labels, history = [], [], []
    for block, segment in raw.groupby("block", sort=True):
        st = state[block]
        clock = st["native_clock"] or {}
        complete = st["trial_identity_status"] == "ok"
        paired = pair_events(native, segment.target_tag, timing.samples, block) if complete else None
        bounds = block_bounds(native, block, timing.samples) if complete else (None, None)
        prior = targets[targets.block.eq(block)].set_index("trial_row")
        for index, row in enumerate(segment.itertuples()):
            event = {key: getattr(row, key) for key in ids}
            event.update(difficulty=row.difficulty, phase=row.phase, soa_s=row.soa_s, event_status=st["trial_identity_status"],
                         inherited_eeg_available=bool(row.eeg_available),
                         inherited_optical_available=bool(row.optical_available),
                         optical_clock_status=st["optical_view_status"],
                         optical_clock_slope=clock.get("slope"), optical_clock_offset_s=clock.get("offset_s"),
                         optical_clock_p95_abs_s=clock.get("p95_abs_s"),
                         block_start_eeg_s=bounds[0] / timing.fs if complete else None,
                         block_end_eeg_s=bounds[1] / timing.fs if complete else None,
                         display_sample=None, position_sample=None, response_sample=None, response_code=None,
                         display_eeg_s=None, joystick_start_nominal_eeg_s=None, button_eeg_s=None)
            direction = {key: event[key] for key in ids}
            if complete:
                item = paired[index]
                event.update(item)
                rt1 = prior.loc[row.trial_row, "rt1_s"]
                display = item["display_sample"]
                event["display_eeg_s"] = display / timing.fs if display is not None else None
                event["joystick_start_nominal_eeg_s"] = display / timing.fs + rt1 if display is not None and np.isfinite(rt1) else None
                response = item["response_sample"]
                event["button_eeg_s"] = response / timing.fs if response is not None and item["response_code"] in MOVEMENT_CODE else None
                tag = int(row.target_tag)
                direction.update(target_tag=tag, left=tag >= 4, mirror_height=min(tag, 7 - tag))
            else:
                direction.update(target_tag=None, left=None, mirror_height=None)
            if index < 43:
                history.append(event)
            else:
                events.append(event)
                labels.append(direction)
    return pd.DataFrame(events), pd.DataFrame(labels), pd.DataFrame(history), src


def retained_range(panel, record, block, header):
    """Verify already retained v8 containers. No network or range extension is available."""
    extent = record["eeg_ranges"].get(str(block))
    if extent is None:
        return None
    folder = Path(panel.source_root) / record["subject"]
    path = folder / f"block{block}.cdt-range"
    layout = read_layout(header, missing_m1_reference=panel.reference_scalp)
    a, b = extent["samples"]
    lo, hi = source_bytes(layout, a, b)
    if (extent["status"] != 206 or extent["osf_revision"] != 1 or not extent["etag"]
            or extent["range"] != [lo, hi] or extent["total_bytes"] != layout.frame_bytes * layout.samples
            or extent["bytes"] != hi - lo + 1 or path.stat().st_size != extent["bytes"]
            or file_sha256(path) != extent["sha256"]):
        raise ValueError("retained native byte extent differs from its v8 source receipt")
    return np.memmap(path, dtype=np.uint8, mode="r"), layout, a, b


def _window_ticks(onset, fs, window):
    return tuple(onset + int(round(edge * fs)) for edge in window)


def _observe(container, onset, pairs, baseline_window, response_bins, *, trace=False):
    bytes_, layout, start, stop = container
    base = _window_ticks(onset, layout.fs, baseline_window)
    bins = [_window_ticks(onset, layout.fs, window) for window in response_bins]
    empty = np.full(len(pairs) * len(bins), np.nan)
    empty_trace = np.full((len(pairs), 45), np.nan, dtype=np.float32) if trace else None
    if base[0] < start or bins[-1][1] > stop:
        return empty, empty_trace, "outside_retained_v8_byte_range"
    slots = [layout.scalp.index(electrode) for pair in pairs for electrode in pair]
    if base[1] - base[0] != 65 or any(b - a != 15 for a, b in bins):
        raise ValueError("ERP baseline and bins do not match the declared native sample counts")
    baseline = scalp_prefix(bytes_, layout, base[0] - start, base[1] - base[0])[:, slots]
    start_bin, stop_bin = bins[0][0], bins[-1][1]
    wave = scalp_prefix(bytes_, layout, start_bin - start, stop_bin - start_bin)[:, slots]
    finite = np.isfinite(baseline).all(axis=0) & np.isfinite(wave).all(axis=0)
    changing = (np.ptp(baseline, axis=0) > 0) | (np.ptp(wave, axis=0) > 0)
    mean = baseline.mean(axis=0, dtype=np.float64)
    values = np.where(finite & changing, wave - mean, np.nan)
    shaped = values.reshape(len(values), len(pairs), 2)
    left_minus_right = shaped[..., 0] - shaped[..., 1]
    features = left_minus_right.reshape(len(bins), 15, len(pairs)).mean(axis=1).T.flatten()
    status = ("supported" if np.isfinite(features).all() else
              "nonfinite_named_lead" if not finite.all() else "flat_named_lead")
    return features, left_minus_right.T.astype(np.float32) if trace else None, status


def erp_trial(retained, onset):
    """Read four frozen spatial and temporal arms at 500 Hz, never from neighboring time."""
    if retained is None or onset is None or not np.isfinite(onset):
        empty = {arm: np.full(len(pairs) * len(RESPONSE), np.nan) for arm, pairs in REGIONS.items()}
        return empty, np.full((len(POSTERIOR), 45), np.nan, dtype=np.float32), {
            arm: "no_verified_container_or_display_code" for arm in empty}
    outcomes = {}
    for arm, pairs in REGIONS.items():
        base, windows = (PRE_BASELINE, PRE_RESPONSE) if arm == "pre" else (BASELINE, RESPONSE)
        outcomes[arm] = _observe(retained, int(onset), pairs, base, windows, trace=(arm == "posterior"))
    return ({name: item[0] for name, item in outcomes.items()}, outcomes["posterior"][1],
            {name: item[2] for name, item in outcomes.items()})


def load_native_optical(panel, record):
    """Open CRC-admitted probes already present from v8, with their actual time, path and wavelength axes."""
    probes = []
    for role in ("optical_1", "optical_2"):
        source = record["files"].get(role)
        if source is None:
            return None
        path = Path(panel.source_root) / record["subject"] / source["member"]
        if file_sha256(path) != source["sha256"]:
            raise ValueError("retained native Hitachi probe changed")
        probes.append(read_probe(path))
    # The v8 protocol checked source-native markers and estimated a clock by block.
    # Preserve the common sample grid and return the two actual wavelength slots.
    count = min(len(p[0]) for p in probes)
    values = np.concatenate([p[1][:count] for p in probes], axis=1)
    wavelengths_nm = np.concatenate([p[2] for p in probes], axis=0)
    return np.arange(1, count + 1) / 10., values, wavelengths_nm
