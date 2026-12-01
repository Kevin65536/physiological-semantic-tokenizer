"""Reconcile retained cfdsz optical/EEG prefixes with original target-display codes."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import requests

from fetch_open_cmx import atomic_json
from prepare_open_visuomotor_latency import CONTRACT_SHA, LAYOUT_CONTRACT_SHA, load_contract
from src.data.mind_aux import read_curry_events
from src.data.visuomotor import eeg_timing
from src.utils.io import file_sha256


AUTHOR_COMMIT = "dd564e39cbd9be7a5a707d7bee317309f3c69318"
AUTHOR_REPO = "https://github.com/Chenguang918/visuomotor"
RAW = f"https://raw.githubusercontent.com/Chenguang918/visuomotor/{AUTHOR_COMMIT}/"
PROGRAM = "STIM/SlowStim6Samp5_fly1_MAIN.m"
JOYSTICK = "STIM/joystick2beh.m"
SYNC = "ALL/step0_all2blk.m"
MARKERS = "INF/MK_EEG.mat"
TABLES = {
    PROGRAM: "e233f348a696f4295faafb69b8077f414d6f066069a7aee6b5d14b2ebbfadf63",
    JOYSTICK: "86af7ae9309a4d4d064b6007cb8eb3432c4dd7394a48669c1bb64a2c26152e2a",
    SYNC: "72bb194497595a7e7053b44dc197f956aaa3299d30f2ffd2629ed1e4f342408b",
    MARKERS: "b93c024677604defe5129dff88edb14ac0fba8e11bb2522c930bcd2dc33f4191",
}
JPEG_SHA = (
    "e8b19e4e9b982d5bfda6b69bf36e649d89c59da76626af9e67984d15f80aace5",
    "75ef158464ba3783ccee0f4576b9cd870495ce601e03704bec80d2bc3dbb1265",
    "a80d7e915d4b009d1af8e0cb94fb8773078896e28e8add1861bc524c74a50342",
    "63f61cd57836abd3feb44313854579a88a629cb65c817dbca5f3f4378f44c6cd",
    "ebc63a40d92429a677de59ba41cd20fc218fba0c76c3a17f13a94b923302da3f",
    "1ed0f77dcdc940af9d405cb8323f1d9b636fc6325f5d84753adea6230fd5f82c",
)


def author_material():
    names = [f"STIM/target{i}-s.jpg" for i in range(1, 7)]
    files = {**TABLES, **dict(zip(names, JPEG_SHA, strict=True))}

    def pinned(item):
        role, digest = item
        response = requests.get(RAW + role, timeout=(8, 16))
        response.raise_for_status()
        if sha256(response.content).hexdigest() != digest:
            raise ValueError(f"author code or stimulus image changed at {role}")
        return role, response.content

    with ThreadPoolExecutor(max_workers=4) as pool:
        body = dict(pool.map(pinned, files.items()))
    program = body[PROGRAM].decode("gb18030")
    first = program.index("tTargetOnset=Screen('Flip'")
    cue = program.index("outp(address, MarkerTarget);", first)
    later = program.index("tRespOnset=Screen('Flip'", cue)
    position = program.index("MarkerTargetPo=80+mt", later)
    polling = program.index("= joystick2beh(", position)
    assert first < cue < later < position < polling
    assert "stimtime = 0.2" in program
    with h5py.File(io.BytesIO(body[MARKERS])) as fields:
        data = fields["MK_EEG"]
        keys = ("SOA_C1", "SOA_C43", "SOA_L1", "SOA_L43", "SOA_R1", "SOA_R43", "Target1", "Target6",
                "Blk_Begin", "Blk_End")
        code = {k: int(np.asarray(data[k]).item()) for k in keys}
    geometry = []
    for tag, name in enumerate(names, 1):
        pixels = np.asarray(Image.open(io.BytesIO(body[name])).convert("RGB"), dtype=float)
        r, g, b = np.moveaxis(pixels, -1, 0)
        y, x = np.nonzero((r > 190) & (g > 140) & (b < 80) & (r > 1.025 * g))
        relative = [float(np.mean(x) - pixels.shape[1] / 2), float(np.mean(y) - pixels.shape[0] / 2)]
        side = "right" if relative[0] > 0 else "left"
        assert side == ("right" if tag <= 3 else "left")
        geometry.append(dict(tag=tag, side=side, yellow_centroid_relative_to_image_center_px=relative,
                             onset_code_base=100 if tag <= 3 else 200, nominal_angle_deg=30 + 60 * (tag - 1)))
    identities = {name: dict(sha256=digest, url=f"{AUTHOR_REPO}/blob/{AUTHOR_COMMIT}/{name}")
                  for name, digest in files.items()}
    return code, geometry, identities


def percentiles(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return dict(count=0)
    labels = ("minimum", "p05", "median", "p95", "p99", "maximum")
    values = [round(float(x), 6) for x in np.quantile(a, [0., .05, .5, .95, .99, 1.])]
    return dict(count=len(a), **dict(zip(labels, values, strict=True)))


def inspect_record(origin, roster, source, code):
    files = source["files"]
    if not files:
        return []
    folder = origin / source["subject"]
    head, trace = (folder / files[k]["role"] for k in ("dpa", "ceo"))
    for role, path in (("dpa", head), ("ceo", trace)):
        assert file_sha256(path) == files[role]["sha256"]
    timing = eeg_timing(head)
    event = read_curry_events(trace, timing)
    n, marks = event.T
    start = n[marks == code["Blk_Begin"]]
    end = n[marks == code["Blk_End"]]
    prepared = {b["block"]: b for b in source["blocks"]}
    rows = []
    for block, candidates in roster.groupby("block"):
        if prepared[block]["trial_identity_status"] != "ok":
            assert not candidates.eeg_available.any() and not candidates.optical_available.any()
            continue
        # Before using a trial, check the authoritative orientation marker against
        # independent block boundaries and the exact prepared target order.
        if len(start) == 6:
            left = start[block - 1]
            top = start[block] if block < 6 else timing.samples + 1
            right = end[(end > left) & (end < top)].item()
        else:
            right = end[block - 1]
            low = end[block - 2] if block > 1 else -1
            left = start[(start > low) & (start < right)].item()
        orientation = event[(n > left) & (n < right) & (marks >= code["Target1"]) & (marks <= code["Target6"])]
        assert len(orientation) == len(candidates) == 172
        np.testing.assert_array_equal(orientation[:, 1] - 80, candidates.target_tag)
        preceded = np.r_[left, orientation[:-1, 0]]
        clock = prepared[block]["native_clock"] or {}
        for pre, (offset_mark, target_mark), trial in zip(preceded, orientation, candidates.itertuples(), strict=True):
            if not (trial.eeg_available or trial.optical_available):
                continue
            tag = target_mark - 80
            base = 0 if trial.difficulty == "easy" else 100 if tag <= 3 else 200
            within = (n > pre) & (n < offset_mark)
            plausible = within & (marks >= base + 1) & (marks <= base + 43)
            all_onsets = within & (
                ((marks >= 1) & (marks <= 43)) |
                ((marks >= 101) & (marks <= 143)) |
                ((marks >= 201) & (marks <= 243)))
            row = dict(split=trial.split, block=block, difficulty=trial.difficulty,
                       eeg_available=bool(trial.eeg_available), optical_available=bool(trial.optical_available),
                       joint=bool(trial.eeg_available and trial.optical_available and trial.response_valid),
                       pairing_status="paired", delay_ms=np.nan, eeg_end_margin_ms=np.nan,
                       optical_last_margin_ms=np.nan, optical_margin_after_max_anchor_error_ms=np.nan)
            if plausible.sum() != 1 or all_onsets.sum() != 1:
                row["pairing_status"] = "missing_onset_code" if not plausible.any() else "ambiguous_onset_code"
            else:
                code_tick = n[plausible].item()
                delay = (offset_mark - code_tick) / timing.fs
                row["delay_ms"] = delay * 1000.
                if trial.eeg_available:
                    assert round((trial.eeg_end_s + .5) * timing.fs) == offset_mark
                    row["eeg_end_margin_ms"] = (code_tick / timing.fs - trial.eeg_end_s) * 1000.
                if trial.optical_available:
                    margin = -delay - trial.optical_last_relative_s
                    row["optical_last_margin_ms"] = margin * 1000.
                    row["optical_margin_after_max_anchor_error_ms"] = (margin - clock["maximum_abs_s"]) * 1000.
            rows.append(row)
    return rows


def summarize(frame):
    valid = frame.pairing_status.eq("paired")
    result = dict(retained_trials=len(frame), pairing=frame.pairing_status.value_counts().to_dict(),
                  position_marker_minus_display_code_ms=percentiles(frame.loc[valid, "delay_ms"]))
    for port, label in (("eeg", "eeg_end_margin_ms"), ("optical", "optical_last_margin_ms")):
        active = frame[f"{port}_available"]
        result[port] = dict(eligible=int(active.sum()), paired=int((active & valid).sum()),
                            provably_before_display_code=int((active & valid & (frame[label] > 0)).sum()),
                            at_or_after_display_code=int((active & valid & (frame[label] <= 0)).sum()),
                            margin_ms=percentiles(frame.loc[active & valid, label]))
    result["optical_margin_after_max_block_anchor_error_ms"] = percentiles(
        frame.loc[frame.optical_available & valid, "optical_margin_after_max_anchor_error_ms"])
    return result


def main():
    _, _, original, data_root = load_contract()
    parent = original.with_name("visuomotor_latency_v1_1")
    out = original.with_name("visuomotor_stimulus_timing_audit_v1")
    receipt = parent / "prepared_receipt.json"
    identity = json.loads(receipt.read_text())
    assert identity["status"] == "completed" and identity["contract_sha256"] == LAYOUT_CONTRACT_SHA
    assert identity["inherited_contract_sha256"] == CONTRACT_SHA
    for f in ("trials_local.csv", "targets_local.csv", "source_manifest_local.json"):
        if file_sha256(parent / f) != identity["files"][f]:
            raise ValueError("retained predictor, target or source receipt changed")
    markers, geometry, authors = author_material()
    rows = pd.read_csv(parent / "trials_local.csv")
    labels = pd.read_csv(parent / "targets_local.csv", usecols=["trial_row", "response_valid"])
    rows = rows.merge(labels, on="trial_row", validate="one_to_one")
    records = json.loads((parent / "source_manifest_local.json").read_text())["records"]
    native = data_root / "visuomotor_latency_v1"
    details = [r for source in records for r in inspect_record(
        native, rows[rows.subject.eq(source["subject"])], source, markers)]
    audit = pd.DataFrame(details)
    assert len(audit) == int((rows.eeg_available | rows.optical_available).sum())
    report = dict(status="completed", prior_prepared_sha256=file_sha256(receipt),
                  original_contract_sha256=CONTRACT_SHA, inherited_layout_contract_sha256=LAYOUT_CONTRACT_SHA,
                  local_audit_code_sha256=file_sha256(Path(__file__)),
                  source_manifest_sha256=identity["files"]["source_manifest_local.json"],
                  records_with_original_events=sum("ceo" in row["files"] for row in records),
                  audit_scope="retained block 2/5 rows that had an EEG or optical predictor window; no voltage, optical intensity, or new participant contents",
                  source_metadata=dict(author_commit=AUTHOR_COMMIT, items=authors, marker_lookup=markers,
                                       hard_position_geometry=geometry,
                                       hardware_reference="Software-emitted Curry display code after the first Psychtoolbox flip; photodiode and panel scanout unavailable.",
                                       nominal_stimulus_duration_s=.2,
                                       program_display_order="display target then mixed SOA/side TTL; return to fixation then 81–86 TTL, then joystick polling",
                                       source_rt1_origin="program starts a host timer after target flip and adds elapsed display/polling buffer to joystick movement onset"),
                  all_predictor_windows=summarize(audit),
                  joint_scored_windows=summarize(audit[audit.joint]),
                  by_block={str(b): summarize(frame) for b, frame in audit.groupby("block")},
                  by_difficulty={d: summarize(frame) for d, frame in audit.groupby("difficulty")})
    result = out / "summary_public.json"
    if result.exists() and json.loads(result.read_text()) != report:
        raise ValueError("independent display-code timing audit changed")
    if not result.exists():
        atomic_json(result, report)
    print(json.dumps({name: report[name] for name in ("records_with_original_events", "all_predictor_windows",
                                                      "joint_scored_windows", "by_difficulty")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
