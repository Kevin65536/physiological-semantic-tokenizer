"""Native Curry auxiliary decoding for the approved MIND MI2D counterpart."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .mind_mi2d import DIRECTIONS
from .unified_physiology import NativeEEGRecord


AUX_CHANNELS = ("HEO", "VEO", "EKG", "EMG")
TRIGGER = "Trigger"
TRIGGER_REST_WORD = 0xFF00
WINDOWS = {"pre_cue": (-5, -2), "cue": (-2, 0), "early": (2, 5)}
BANDS = (
    ((0.5, 4), (4, 12), (12, 30)),
    ((0.5, 4), (4, 12), (12, 30)),
    ((0.5, 5), (5, 20), (20, 40)),
    ((20, 45), (55, 90), (110, 150)),
)


@dataclass(frozen=True)
class CurrySpec:
    samples: int
    sample_rate: float
    dtype: str
    channels: tuple[str, ...]
    units: tuple[str, ...]

    def slot(self, names):
        source = {name.casefold(): i for i, name in enumerate(self.channels)}
        try:
            return [source[name.casefold()] for name in names]
        except KeyError as exc:
            raise ValueError("required Curry label is absent from saved channels") from exc

    def open_data(self, dat_path):
        path = Path(dat_path)
        expected = self.samples * len(self.channels) * np.dtype(self.dtype).itemsize
        if path.suffix != ".dat" or path.stat().st_size != expected:
            raise ValueError("Curry continuous float payload does not match declared sample/frame count")
        return np.memmap(path, dtype=self.dtype, mode="r", shape=(self.samples, len(self.channels)))


def _read(path):
    # Some published legacy headers use Windows encodings. Device dates and
    # subject metadata are neither surfaced nor copied to derived artifacts.
    payload = Path(path).read_bytes()
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        return payload.decode("cp1252")


def _sections(text, prefix, *, list_section=False):
    suffix = "_LIST" if list_section else ""
    regex = (rf"^[ \t]*({prefix}[A-Za-z0-9_]*?)[ \t]+START{suffix}[ \t]*(?:#[^\r\n]*)?\r?\n"
             rf"(.*?)^[ \t]*\1[ \t]+END{suffix}[ \t]*(?:#[^\r\n]*)?\r?$")
    return re.findall(regex, text, flags=re.MULTILINE | re.DOTALL)


def _fields(text):
    fields = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            if key in fields:
                raise ValueError("duplicate required Curry parameter")
            fields[key] = value
    return fields


def _same_stem(first, second, suffix):
    if Path(first).with_suffix(suffix).resolve() != Path(second).resolve():
        raise ValueError("Curry signal and metadata must be same-record paths")


def read_curry_spec(dap, rs3):
    """Read the MIND release's continuous multiplexed legacy float contract."""
    _same_stem(dap, rs3, ".rs3")
    text = _read(dap)
    data = _sections(text, "DATA_PARAMETERS")
    if len(data) != 1:
        raise ValueError("expected exactly one Curry continuous data parameter section")
    info = _fields(data[0][1])
    try:
        samples = int(info["NumSamples"])
        channels = int(info["NumChannels"])
        trials = int(info["NumTrials"])
        rate = float(info["SampleFreqHz"])
        period = float(info["SampleTimeUsec"])
        payload = info["DataFormat"].upper()
        sampling = info["DataSampOrder"].upper()
        byte_order = info["DataByteOrder"].upper()
    except (KeyError, ValueError) as exc:
        raise ValueError("missing or malformed native Curry continuous layout") from exc
    # Restrict to the INTEL/FLOAT/SAMP profile actually declared by MIND.
    if (samples <= 0 or channels != 69 or trials != 1 or rate != 1000. or period != 1000.
            or payload != "FLOAT" or sampling != "SAMP" or byte_order != "INTEL"):
        raise ValueError("unsupported Curry layout for the registered MIND release")
    label_groups = _sections(_read(rs3), "LABELS", list_section=True)
    declared = {key.removeprefix("DEVICE_PARAMETERS"): _fields(value)
                for key, value in _sections(text, "DEVICE_PARAMETERS")}
    positions = {key.removeprefix("CHAN_IN_FILE"): [int(k) for k in value.split()]
                 for key, value in _sections(text, "CHAN_IN_FILE", list_section=True)}
    label_names, units, slots = [], [], []
    groups = {key.removeprefix("LABELS") for key, _ in label_groups}
    if len(label_groups) != len(groups) or groups != declared.keys() or groups != positions.keys():
        raise ValueError("Curry labels and amplifier unit groups differ")
    for key, names in label_groups:
        group = key.removeprefix("LABELS")
        labels = tuple(names.split())
        fields = declared[group]
        if (fields.get("NumChanThisGroup") != str(len(labels))
                or len(positions[group]) != len(labels)
                or float(fields.get("CommonScale", "nan")) != 1
                or float(fields.get("CommonOffset", "nan")) != 0):
            raise ValueError("Curry numeric channel group and labels disagree")
        label_names.extend(labels)
        units.extend([fields.get("DataUnit", "unknown")] * len(labels))
        slots.extend(positions[group])
    if sorted(k for k in slots if k > 0) != list(range(1, channels + 1)) or min(slots) < 0:
        raise ValueError("Curry saved-channel table is not a complete index map")
    take = sorted((i for i, k in enumerate(slots) if k), key=slots.__getitem__)
    label_names = [label_names[k] for k in take]
    units = [units[k] for k in take]
    if len(label_names) != channels or len({x.casefold() for x in label_names}) != channels:
        raise ValueError("Curry 69-channel label count or duplication")
    spec = CurrySpec(samples, rate, "<f4", tuple(label_names), tuple(units))
    spec.slot((*AUX_CHANNELS, TRIGGER))
    return spec


def read_curry_events(ceo, spec):
    rows = _sections(_read(ceo), "NUMBER_LIST", list_section=True)
    if len(rows) != 1:
        raise ValueError("expected native .ceo event number list")
    events = []
    for line in rows[0][1].splitlines():
        if not line.strip():
            continue
        tokens = line.split()
        if len(tokens) != 11:
            raise ValueError("missing native Curry event fields")
        events.append((int(tokens[0]), int(tokens[2])))
    events = np.asarray(events, dtype=np.int64).reshape(-1, 2)
    if (not len(events) or (events[:, 0] < 0).any() or (events[:, 0] > spec.samples).any()
            or (np.diff(events[:, 0]) < 0).any()):
        raise ValueError("Curry event samples are outside native continuous support")
    return events


def align_direction_markers(curry_events, brainvision_events):
    """Match direction identities, preserving the observed integer offset."""
    native = np.asarray(curry_events, dtype=np.int64)
    standard = np.asarray(brainvision_events, dtype=np.int64)
    a = native[np.isin(native[:, 1], DIRECTIONS)]
    b = standard[np.isin(standard[:, 1], DIRECTIONS)]
    if (not len(a) or a.shape != b.shape or not np.array_equal(a[:, 1], b[:, 1])
            or (np.diff(a[:, 0]) <= 0).any() or (np.diff(b[:, 0]) <= 0).any()):
        raise ValueError("Curry and BrainVision differ in direction-marker sequences")
    delta = a[:, 0] - b[:, 0]
    offset = int(np.median(delta))
    if np.max(np.abs(delta - offset)) > 1:
        raise ValueError("Curry and BrainVision direction times do not have constant one-sample alignment")
    return a, b, dict(curry_minus_bids_samples=offset, max_residual_samples=int(np.max(np.abs(delta - offset))))


def assess_trigger(trigger, samples, codes, radius=2):
    """Check raw hardware values and sample transitions at independent markers."""
    values = np.asarray(trigger)
    rows = []
    for sample, code in zip(samples, codes, strict=True):
        window = values[max(0, sample - radius):min(len(values), sample + radius + 1)]
        if len(window) < 2:
            rows.append((False, False))
        else:
            rows.append((bool(np.any(window == code)), bool(np.any(np.diff(window) != 0))))
    return np.asarray(rows, dtype=bool)


def verify_curry_hardware_trigger(trigger, native_events):
    """Check the publisher's Curry marker samples against the physical register edges."""
    values = np.asarray(trigger)
    events = np.asarray(native_events, dtype=np.int64)
    if values.ndim != 1 or events.ndim != 2 or events.shape[1] != 2:
        raise ValueError("native Trigger requires a vector and sample/code event rows")
    relevant = events[np.isin(events[:, 1], (3, *DIRECTIONS))]
    samples, codes = relevant.T
    if (np.count_nonzero(codes == 3) != 2 or any(np.count_nonzero(codes == n) != 10 for n in DIRECTIONS)
            or np.any(samples < 1) or np.any(samples >= len(values))):
        raise ValueError("Curry Trigger does not have full directional and session-anchor support")
    if (not np.array_equal(values[samples - 1], np.full(len(samples), TRIGGER_REST_WORD))
            or not np.array_equal(values[samples], TRIGGER_REST_WORD + codes)):
        raise ValueError("Curry hardware Trigger word does not match a recorded marker sample")
    return dict(hardware_trigger_idle_word=TRIGGER_REST_WORD, direction_edges_verified=len(codes) - 2,
                session_anchor_edges_verified=2, max_hardware_trigger_residual_samples=0)


def load_curry_scalp(paths, expected_names, brainvision_markers, channel_status):
    """Read receipt-validated MIND scalp and nuisance channels on the Curry clock."""
    dap, rs3, ceo, dat = (paths["eeg", f"curry_{ext}"] for ext in ("dap", "rs3", "ceo", "dat"))
    _same_stem(dap, ceo, ".ceo")
    _same_stem(dap, dat, ".dat")
    spec = read_curry_spec(dap, rs3)
    names = tuple(expected_names)
    status = np.asarray(channel_status)
    if (len(names) != 64 or status.shape != (64,) or not np.isin(status, ["good", "bad", "n/a"]).all()
            or {n.casefold() for n in names} != {
                n.casefold() for n in spec.channels if n not in (*AUX_CHANNELS, TRIGGER)
            }):
        raise ValueError("native Curry scalp and BIDS montage names or quality flags disagree")
    scalp_slots = spec.slot(names)
    if any(spec.units[j] not in ("uV", "µV", "μV") for j in scalp_slots):
        raise ValueError("native Curry scalp groups require declared microvolts")
    native_events = read_curry_events(ceo, spec)
    standard_events = brainvision_markers[["sample", "value"]].to_numpy(dtype=np.int64)
    _, _, timing = align_direction_markers(native_events, standard_events)
    anchor = native_events[native_events[:, 1] == 3, 0]
    standard_anchor = standard_events[standard_events[:, 1] == 3, 0]
    if (len(anchor) != 2 or len(standard_anchor) != 2
            or np.max(np.abs(anchor - standard_anchor - timing["curry_minus_bids_samples"])) > 1):
        raise ValueError("native Curry and BIDS session markers disagree")
    raw = spec.open_data(dat)
    timing.update(verify_curry_hardware_trigger(raw[:, spec.slot([TRIGGER])[0]], native_events))
    values = raw[:, scalp_slots]
    aux_slots = spec.slot(AUX_CHANNELS)
    aux_values = raw[:, aux_slots]
    auxiliary = dict(names=AUX_CHANNELS, values=aux_values, units=tuple(spec.units[j] for j in aux_slots),
                     sample_rate_hz=spec.sample_rate)
    eeg = NativeEEGRecord(
        values, spec.sample_rate, names, "uV", dat, auxiliary_values=aux_values,
        auxiliary_channel_names=AUX_CHANNELS, channel_units=("uV",) * len(names),
        unit_evidence="Curry amplifier group µV, CommonScale=1, CommonOffset=0", reference="publisher_parietal",
        channel_identity=dict(raw_format="Curry", time_unit="s", time_origin_s=0.),
    )
    valid = np.isfinite(values) & (status != "bad")
    return eeg, valid, pd.DataFrame(native_events, columns=["sample", "value"]), timing, auxiliary


def channel_quality(values):
    """Aggregate engineering flags. Endpoint plateaus are an empirical diagnostic."""
    x = np.asarray(values, dtype=float)
    finite = np.isfinite(x)
    selected = x[finite]
    same = (x[1:] == x[:-1]) & finite[1:] & finite[:-1]
    if not len(selected):
        return dict(finite_fraction=0., flat=True, adjacent_equal_fraction=0., endpoint_plateau_fraction=0.)
    minimum, maximum = selected.min(), selected.max()
    rails = ((x[1:] == minimum) | (x[1:] == maximum)) & same
    return dict(finite_fraction=float(finite.mean()), flat=bool(minimum == maximum),
                adjacent_equal_fraction=float(same.sum() / max(len(x) - 1, 1)),
                endpoint_plateau_fraction=float(rails.sum() / max(len(x) - 1, 1)))


def scalp_calibration(paired_chunks):
    """Compare aligned rows in microvolts with bounded-memory sums."""
    total, count = 0., 0
    for native, standard in paired_chunks:
        raw = np.asarray(native, dtype=np.float64)
        bids = np.asarray(standard, dtype=np.float64)
        if (raw.shape != bids.shape or raw.ndim != 2 or not len(raw)
                or not np.isfinite(raw).all() or not np.isfinite(bids).all()):
            raise ValueError("expected finite same-channel same-sample calibration arrays")
        partial = np.stack((raw.sum(0), bids.sum(0), np.square(raw).sum(0), np.square(bids).sum(0),
                            (raw * bids).sum(0), np.square(raw - bids).sum(0)))
        total = total + partial
        count += len(raw)
    if count < 2:
        raise ValueError("too little shared scalp calibration support")
    first_raw, first_bids, second_raw, second_bids, cross, error = total
    raw_mean, bids_mean = first_raw / count, first_bids / count
    ra = second_raw - first_raw * raw_mean
    rb = second_bids - first_bids * bids_mean
    if np.any(ra <= 0) or np.any(rb <= 0):
        raise ValueError("flat scalp calibration channel")
    covariance = cross - raw_mean * first_bids
    gain = covariance / ra
    return dict(r=covariance / np.sqrt(ra * rb), bids_per_raw_gain=gain,
                offset_uv=bids_mean - gain * raw_mean, sample_rmse_uv=np.sqrt(error / count))


def native_window(samples, center, limits, rate):
    start, stop = center + np.asarray(limits) * rate
    if start != round(start) or stop != round(stop) or not 0 <= start < stop <= samples:
        raise ValueError("auxiliary interval lies outside native half-open support")
    return slice(int(start), int(stop))


def auxiliary_descriptors(values, rate):
    """Window-local nuisance features in the declared or unknown device units."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(AUX_CHANNELS) or len(x) < rate or not np.isfinite(x).all():
        raise ValueError("auxiliary descriptors require a finite complete native window")
    centered = x - np.median(x, axis=0)
    edges = np.quantile(centered, [.05, .95], axis=0)
    high = np.sqrt(np.square(np.diff(centered, axis=0)).mean(0))
    rms = np.sqrt(np.square(centered).mean(0))
    taper = np.hanning(len(x))
    spectrum = np.square(np.abs(np.fft.rfft(centered * taper[:, None], axis=0))) / np.square(taper).sum()
    hz = np.fft.rfftfreq(len(x), 1 / rate)
    bands = np.asarray([[spectrum[(hz >= low) & (hz < up), j].sum() for low, up in windows]
                        for j, windows in enumerate(BANDS)])
    return np.log(np.maximum(np.column_stack((rms, edges[1] - edges[0], high, bands)), 1e-30))
