"""Pair native EyeLink messages with the original display markers and score gaze availability."""

from array import array
from pathlib import Path
import numpy as np
import pandas as pd

from .visuomotor import eeg_timing, read_behavior, read_curry_events
from .visuomotor_evoked import DISPLAY_FAMILIES
from ..utils.io import file_sha256


WINDOW_MS = {"baseline": (-150, -20), "early": (80, 170), "late": (200, 300)}
SCORED_BLOCKS = (2, 5)


def parse_eye_asc(path):
    chunks = []
    current = None
    with Path(path).open(encoding="latin1") as stream:
        for line in stream:
            columns = line.split()
            if not columns:
                continue
            kind = columns[0]
            if kind == "START":
                current = dict(
                    messages=[],
                    time=array("q"),
                    x=array("d"),
                    y=array("d"),
                    saccades=[],
                    blinks=[],
                    hz=None,
                    eye=None,
                )
                chunks.append(current)
                continue
            if current is None:
                continue
            if kind == "END":
                current = None
            elif kind == "SAMPLES":
                if "GAZE" not in columns or "RATE" not in columns:
                    raise ValueError("eye samples must have a gaze coordinate and rate")
                current["hz"] = float(columns[columns.index("RATE") + 1])
                current["eye"] = tuple(c for c in columns if c in ("LEFT", "RIGHT"))
            elif kind == "MSG" and len(columns) == 3 and columns[1].isdigit() and columns[2].isdigit():
                code = int(columns[2])
                if 0 <= code <= 255:
                    current["messages"].append((int(columns[1]), code))
            elif len(chunks) in SCORED_BLOCKS:
                if kind in ("ESACC", "EBLINK") and len(columns) >= 4 and columns[1] == "L":
                    current["saccades" if kind == "ESACC" else "blinks"].append(
                        (int(columns[2]), int(columns[3]))
                    )
                elif kind.isdigit() and len(columns) >= 4:
                    current["time"].append(int(kind))
                    current["x"].append(np.nan if columns[1] == "." else float(columns[1]))
                    current["y"].append(np.nan if columns[2] == "." else float(columns[2]))
    if len(chunks) != 6 or any(c["hz"] != 1000.0 or c["eye"] != ("LEFT",) for c in chunks):
        raise ValueError("pilot requires six native 1000 Hz left-eye gaze recording intervals")
    return chunks


def display_stamps(messages, expected_tags):
    values = np.asarray(messages, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 2 or np.any(np.diff(values[:, 0]) < 0):
        raise ValueError("messages need a monotone native clock")
    codes = values[:, 1]
    pos = np.flatnonzero((codes >= 81) & (codes <= 86))
    if not np.array_equal(codes[pos] - 80, expected_tags):
        raise ValueError("eye/EEG position markers disagree with the independent original behavioral tags")
    display = np.full(len(pos), np.nan)
    mixed = np.logical_or.reduce([(codes >= lo) & (codes <= hi) for lo, hi in DISPLAY_FAMILIES])
    start = -1
    why = []
    for i, stop in enumerate(pos):
        active = np.flatnonzero(mixed[start + 1 : stop]) + start + 1
        family = 0 if i < 43 else (100 if expected_tags[i] <= 3 else 200)
        if len(active) == 1 and family + 1 <= codes[active[0]] <= family + 43:
            display[i] = values[active[0], 0]
            why.append(int(codes[active[0]]))
        else:
            why.append(-1)
        start = stop
    return display, np.asarray(why)


def overlap_any(events, lo, hi):
    # The tracker's reported ends are inclusive; the analysis window is half-open.
    return bool(len(events) and ((events[:, 0] < hi) & (events[:, 1] >= lo)).any())


def window_features(chunk, stamps, block):
    t = np.asarray(chunk["time"])
    x = np.asarray(chunk["x"])
    y = np.asarray(chunk["y"])
    if len(t) < 1000 or np.any(np.diff(t) <= 0) or np.median(np.diff(t)) != 1:
        raise ValueError("scored EyeLink samples must have strictly increasing one-millisecond timing")
    sacc = np.asarray(chunk["saccades"], dtype=int).reshape(-1, 2)
    blink = np.asarray(chunk["blinks"], dtype=int).reshape(-1, 2)
    rows = []
    for i, at in enumerate(stamps):
        if i < 43 or not np.isfinite(at):
            continue
        for name, (a, b) in WINDOW_MS.items():
            lo, hi = at + a, at + b
            first, last = np.searchsorted(t, [lo, hi])
            xx, yy = x[first:last], y[first:last]
            good = np.isfinite(xx) & np.isfinite(yy)
            count = int(good.sum())
            if count > b - a:
                raise ValueError("unexpected gaze sample count in hard-trial support")
            rows.append(
                dict(
                    block=block,
                    trial=i + 1,
                    window=name,
                    valid=count,
                    planned=b - a,
                    fraction=count / (b - a),
                    eligible=count / (b - a) >= 0.90,
                    x_px=float(np.median(xx[good])) if count else np.nan,
                    y_px=float(np.median(yy[good])) if count else np.nan,
                    saccade_overlap=overlap_any(sacc, lo, hi),
                    blink_overlap=overlap_any(blink, lo, hi),
                )
            )
    return rows


def qualify_raw_gaze(asc, project, cfg, source):
    root = project / "data/OSF_cfdsz_visuomotor_v1/sub1"
    spec = eeg_timing(root / "sub1.cdt.dpa")
    eeg = read_curry_events(root / "sub1.cdt.ceo", spec)
    tags = read_behavior(root / "sub1.mat")["Tag"]
    beginnings = eeg[eeg[:, 1] == 252, 0]
    endings = eeg[eeg[:, 1] == 253, 0]
    chunks = parse_eye_asc(asc)
    if len(beginnings) != 6 or len(endings) != 6:
        raise ValueError("source EEG block identities changed")
    times_eeg = []
    times_eye = []
    supports = []
    samples = []
    for b, chunk in enumerate(chunks):
        native = eeg[(eeg[:, 0] > beginnings[b]) & (eeg[:, 0] < endings[b])]
        eye, ecode = display_stamps(chunk["messages"], tags[b])
        scalp, scode = display_stamps(native, tags[b])
        good = np.isfinite(eye) & np.isfinite(scalp) & (ecode == scode)
        if not good.any():
            raise ValueError("no matching eye and EEG first-display identities in a block")
        eye[~good] = np.nan
        scalp[~good] = np.nan
        times_eeg.append(scalp / spec.fs)
        times_eye.append(eye / 1000.0)
        supports.append(
            dict(
                block=b + 1,
                position_ids=len(tags[b]),
                matching_first_display=int(good.sum()),
                unmatched_first_display=int((~good).sum()),
            )
        )
        if b + 1 in SCORED_BLOCKS:
            samples.extend(window_features(chunk, eye, b + 1))
    e, o = np.stack(times_eeg), np.stack(times_eye)
    clocks = []
    for block in SCORED_BLOCKS:
        b = block - 1
        good = np.isfinite(e[:b]) & np.isfinite(o[:b])
        test = np.isfinite(e[b]) & np.isfinite(o[b])
        slope, offset = np.polyfit(e[:b][good], o[:b][good], 1)
        residual = ((o[b, test] - offset) / slope - e[b, test]) * 1000.0
        clocks.append(
            dict(
                block=block,
                prior_anchors=int(good.sum()),
                tested=int(test.sum()),
                slope=float(slope),
                p95_abs_ms=float(np.quantile(abs(residual), 0.95)),
                median_signed_ms=float(np.median(residual)),
                max_abs_ms=float(abs(residual).max()),
                prior_clock_within_20ms=bool(np.quantile(abs(residual), 0.95) <= 20),
            )
        )
    out = project / cfg["output"]
    f = pd.DataFrame(samples)
    f.to_csv(out / "gaze_sample_windows_local.csv", index=False)
    windows = {
        k: dict(
            trial_windows=len(v),
            valid_xy_samples=int(v.valid.sum()),
            planned_samples=int(v.planned.sum()),
            qualified_windows=int(v.eligible.sum()),
            saccade_overlaps=int(v.saccade_overlap.sum()),
            blink_overlaps=int(v.blink_overlap.sum()),
        )
        for k, v in f.groupby("window")
    }
    return dict(
        status="completed",
        experiment_id=cfg["experiment_id"],
        technical_only=True,
        planned_source_people=1,
        source_people=1,
        physical_sample_rate_hz=1000,
        landmark="native eye mixed display messages matching EEG",
        position_identity=1032,
        block_coverage=supports,
        prior_block_clock=clocks,
        hard_trial_windows=windows,
        qualifying_clocks=sum(q["prior_clock_within_20ms"] for q in clocks),
        edf_sha256=source["edf_sha256"],
        converter_hash=cfg["decoder"]["binary_sha256"],
        source_contract_sha256=source["contract_sha256"],
        data_code_sha256=file_sha256(__file__),
        scope="technical clock and raw-gaze availability in original participant 1",
    )
