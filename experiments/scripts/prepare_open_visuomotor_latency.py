"""Inventory, verify and prepare registered OSF cfdsz prestimulus observations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import crc32

import numpy as np
import pandas as pd
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data.registry import get_dataset_registration
from src.data import visuomotor_panel as panel
from src.data.visuomotor import eeg_timing, read_behavior, read_probe
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / "experiments/configs/physiology_semantic_tokenizer"
CONTRACT = CONFIG_ROOT / "open_visuomotor_latency_v1.yaml"
CONTRACT_SHA = "49ba0f5a40ef3a411f29c4e5535925addc770cf736dd3a9e83902c31e1cf410d"
LAYOUT_CONTRACT = CONFIG_ROOT / "open_visuomotor_latency_v1_1.yaml"
LAYOUT_CONTRACT_SHA = "20727f0b01c58d001df5913af98ecf1aab4327253e9b4088dbe404b9700bd504"
TRANSPORT = CONFIG_ROOT / "open_visuomotor_eeg_transport_v1.yaml"
TRANSPORT_SHA = "4b54034efe21d77620e591f7664a710ca10482704af72c827d5b4ecd7b3c11b1"
PILOT = CONFIG_ROOT / "open_visuomotor_timing_pilot_v1.yaml"
PILOT_SHA = "feccf4f8614ddd5a9411a982a602c90aba762889a073d4a752ac4c3d9509611f"


def load_contract():
    if (file_sha256(CONTRACT) != CONTRACT_SHA or file_sha256(PILOT) != PILOT_SHA
            or file_sha256(TRANSPORT) != TRANSPORT_SHA):
        raise ValueError("source authorization or pilot contract identity changed")
    cfg = yaml.safe_load(CONTRACT.read_text())
    pilot = yaml.safe_load(PILOT.read_text())
    pilot_out = ROOT / pilot["output"]
    if file_sha256(pilot_out / "summary_public.json") != cfg["pilot_summary_sha256"]:
        raise ValueError("prior timing evidence identity changed")
    spec = cfg["observations"]
    if (tuple(spec["eeg_window_s"]) != panel.EEG_WINDOW or tuple(spec["optical_window_s"]) != panel.OPTICAL_WINDOW
            or cfg["experiment_id"] != "TK-OPEN-VISUOMOTOR-LATENCY-v1"):
        raise ValueError("mixed visuomotor protocol")
    root = ROOT / get_dataset_registration(panel.DATASET).default_root
    return cfg, pilot, ROOT / cfg["output"], root



def load_layout_contract(parent):
    if file_sha256(LAYOUT_CONTRACT) != LAYOUT_CONTRACT_SHA:
        raise ValueError("versioned 33-channel source layout contract changed")
    cfg = yaml.safe_load(LAYOUT_CONTRACT.read_text())
    if (cfg["inherits"] != CONTRACT.name or cfg["inherits_sha256"] != CONTRACT_SHA
            or cfg["transfer_scope"] != TRANSPORT.name):
        raise ValueError("versioned layout is not linked to the frozen scientific parent")
    return {**parent, **cfg}


def close_v1_source_admission(out, manifest):
    inventory_sha = file_sha256(out / "source_inventory.json")
    headers_path = out / "source_headers.json"
    headers = json.loads(headers_path.read_text())
    if headers["source_inventory_sha256"] != inventory_sha:
        raise ValueError("source-admission and binary header inventories differ")
    counts = {}
    for split in ("train", "assessment"):
        observed = [r for r in headers["records"] if r["split"] == split]
        declared = [r for r in manifest["records"] if r["split"] == split]
        compatible = [r for r in observed if r["status"] == "admitted_34_columns"]
        counts[split] = dict(planned_people=len(observed), planned_trials=len(observed) * 2 * panel.TRIALS,
                             with_native_behavior=sum(r["behavior_available"] for r in observed),
                             byte_extent_compatible_with_34_columns=sum(
                                 r["files"]["cdt"] is not None and r["files"]["cdt"]["size"] % (34 * 4) == 0
                                 for r in declared),
                             with_verified_34_column_header=len(compatible),
                             with_verified_33_column_header=sum(r.get("original_channels") == 33 for r in observed),
                             with_both_registered_behavior_and_34_column_header=sum(
                                 r["behavior_available"] for r in compatible))
    if counts["assessment"]["with_both_registered_behavior_and_34_column_header"]:
        raise ValueError("external source eligibility needs a different registered outcome")
    receipt = dict(status="source_ineligible_no_external_joint_support",
                   experiment_id="TK-OPEN-VISUOMOTOR-LATENCY-v1", contract_sha256=CONTRACT_SHA,
                   transfer_contract_sha256=TRANSPORT_SHA, source_inventory_sha256=inventory_sha,
                   source_headers_sha256=file_sha256(headers_path), by_split=counts,
                   missing_scored_people_not_replaced=True, formal_estimators_evaluated=0)
    path = out / "source_admission_public.json"
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError("original source admission evidence changed")
    else:
        atomic_json(path, receipt)
    print(f"Closed 34-column v1: {receipt['status']}", flush=True)

def freeze_inventory(path, pilot):
    archive_sources = {}
    for name, spec in pilot["archives"].items():
        source = {key: spec[key] for key in ("url", "size", "etag", "sha256")}
        source["url"] = source["url"].replace("?version=1", "?revision=1")
        archive_sources[name] = dict(source, revision=1)
    expected = panel.list_inventory(archive_sources)
    expected["contract_sha256"] = CONTRACT_SHA
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError("frozen OSF inventory changed")
    else:
        atomic_json(path, expected)
    print(f"Frozen {len(expected['records'])} planned participants in {path}", flush=True)
    for row in expected["records"]:
        if row["missing_roles"]:
            print(f"sub{row['subject']} metadata absence: {', '.join(row['missing_roles'])}", flush=True)
    return expected


def load_inventory(path):
    manifest = json.loads(path.read_text())
    rows = manifest["records"]
    if (manifest["schema"] != "osf_cfdsz_visuomotor_inventory_v1"
            or manifest["contract_sha256"] != CONTRACT_SHA
            or [row["subject"] for row in rows] != list(panel.IDS)
            or any(row["split"] != ("train" if row["subject"] % 2 else "assessment") for row in rows)):
        raise ValueError("source inventory does not bind the fixed formal scope")
    return manifest


def save_bytes(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(payload)
    temporary.replace(path)


def keep_standalone(path, source, prior_path=None):
    # Participant one was initially admitted for timing only; reverify its retained bytes.
    if not path.exists() and prior_path is not None and prior_path.exists():
        save_bytes(path, prior_path.read_bytes())
    if not path.exists():
        payload, transport = panel.fetch(source["url"], source["size"], object_sha256=source["sha256"])
        if transport["sha256"] != source["sha256"]:
            raise ValueError("download does not match original standalone SHA256")
        save_bytes(path, payload)
    if path.stat().st_size != source["size"] or file_sha256(path) != source["sha256"]:
        raise ValueError("cached standalone identity mismatch")
    return dict(role=source["name"], bytes=source["size"], sha256=source["sha256"],
                source_path=source["path"], osf_revision=source["revision"])


def keep_member(path, source, archives, prior_path=None):
    if not path.exists() and prior_path is not None and prior_path.exists():
        save_bytes(path, prior_path.read_bytes())
    source_archive, archive, bounded = archives[source["archive"]]
    if not path.exists():
        payload, transport = archive.member(source["name"], source["compressed"], source["size"], fetch=bounded)
        if transport["crc32"] != source["crc32"] or transport["raw_bytes"] != source["size"]:
            raise ValueError("selected ZIP member changed since inventory")
        save_bytes(path, payload)
    else:
        payload = path.read_bytes()
        transport = None
    if len(payload) != source["size"] or f"{crc32(payload):08x}" != source["crc32"]:
        raise ValueError("cached original ZIP member identity mismatch")
    return dict(member=source["name"], bytes=source["size"], sha256=sha256(payload).hexdigest(),
                crc32=source["crc32"], archive_object_sha256=source_archive["sha256"],
                osf_revision=source_archive["revision"], transport=transport)



def freeze_headers(cfg, out, root, manifest, workers):
    pilot_scalp, _ = panel.read_label_groups(root / "sub1" / "sub1.cdt.dpa")
    feature_names = {name for group in cfg["observations"]["eeg_groups"].values() for name in group}

    def row(data):
        subject = data["subject"]
        source = data["files"]["dpa"]
        identity = dict(subject=f"sub{subject}", split=data["split"], behavior_available=data["files"]["behavior"] is not None)
        if source is None:
            return dict(identity, status="missing_original_curry_header")
        path = root / "visuomotor_latency_v1" / f"sub{subject}" / source["name"]
        prior = root / "sub1" / path.name if subject == 1 else None
        verified = keep_standalone(path, source, prior)
        timing = eeg_timing(path)
        scalp, auxiliary = panel.read_label_groups(path)
        try:
            panel.read_layout(path)
            status = "admitted_34_columns"
        except ValueError:
            status = "unadmitted_waveform_layout"
        return dict(identity, source=verified, status=status, original_channels=timing.channels,
                    samples=timing.samples, scalp=list(scalp), auxiliary=list(auxiliary),
                    missing_vs_first=sorted(set(pilot_scalp) - set(scalp)),
                    added_vs_first=sorted(set(scalp) - set(pilot_scalp)),
                    missing_feature_channels=sorted(feature_names - set(scalp)))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(row, manifest["records"]))
    path = out / "source_headers.json"
    result = dict(status="completed", source_inventory_sha256=file_sha256(out / "source_inventory.json"), records=rows)
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("frozen Curry header audit differs")
    atomic_json(path, result)
    count = pd.DataFrame(rows).groupby(["split", "status", "behavior_available"]).size()
    print(count.to_string(), flush=True)

def open_archives(source_manifest):
    result = {}
    for name, source in source_manifest["archives"].items():
        archive, bounded = panel.archive_index(source)
        if archive.metadata != source["central"]:
            raise ValueError("native archive metadata changed across access stages")
        result[name] = (source, archive, bounded)
    return result


def keep_range(folder, name, starts, stops, source, layout, accepted_etag):
    lo, hi = panel.source_bytes(layout, starts, stops)
    if layout.samples * layout.frame_bytes != source["size"]:
        raise ValueError("whole-file extent differs from the original Curry header")
    path = folder / f"{name}.cdt-range"
    received = folder / f"{name}.json"
    if received.exists():
        receipt = json.loads(received.read_text())
        if (receipt["range"] != [lo, hi] or receipt["samples"] != [starts, stops]
                or receipt["object_sha256"] != source["sha256"] or receipt["osf_revision"] != source["revision"]
                or receipt["status"] != 206 or not receipt["etag"]
                or (accepted_etag is not None and receipt["etag"] != accepted_etag)
                or path.stat().st_size != hi - lo + 1 or file_sha256(path) != receipt["sha256"]):
            raise ValueError("saved Curry range identity differs from the approved window")
    else:
        payload, receipt = panel.fetch(source["url"], source["size"], start=lo, stop=hi,
                                       expected_etag=accepted_etag, object_sha256=source["sha256"])
        receipt.update(samples=[starts, stops], total_bytes=source["size"], osf_revision=source["revision"],
                       source_path=source["path"])
        save_bytes(path, payload)
        atomic_json(received, receipt)
    signal = np.memmap(path, dtype=np.uint8, mode="r")
    return signal, receipt


def pilot_layout(folder, owner, manifest):
    source = manifest["records"][0]["files"]
    head = folder / source["dpa"]["name"]
    event = folder / source["ceo"]["name"]
    for candidate, role in ((head, "dpa"), (event, "ceo")):
        if file_sha256(candidate) != source[role]["sha256"]:
            raise ValueError("timing pilot source changed before layout verification")
    from src.data.mind_aux import read_curry_events
    layout = panel.read_layout(head)
    events = read_curry_events(event, layout)
    start = events[events[:, 1] == 252, 0][1]
    onset = int(events[(events[:, 0] > start) & (events[:, 1] >= 81) & (events[:, 1] <= 86), 0][0])
    lo, hi = panel.eeg_prefix(onset, layout)
    raw, receipt = keep_range(owner, "layout_pilot_block2_trial1", lo, hi, source["cdt"], layout, None)
    scalp = panel.scalp_prefix(raw, layout, 0, hi - lo)
    centered = scalp - np.nanmedian(scalp, axis=0)
    if (scalp.shape != (1000, 32) or np.isfinite(scalp).mean() < .99 or
            (np.isfinite(scalp).all(axis=0) & (np.ptp(scalp, axis=0) > 0)).sum() < 24
            or not (.01 <= np.nanmedian(np.abs(centered)) < 2000.)):
        raise ValueError("native little-endian float32 pilot fails scalp scale or support")
    report = dict(status="qualified", inventory_sha256=file_sha256(owner.parent / "source_inventory.json"),
                  header_sha256=source["dpa"]["sha256"], event_sha256=source["ceo"]["sha256"],
                  fs_hz=layout.fs, scalp_channels=len(layout.scalp), waveform_range=receipt,
                  finite_fraction=float(np.isfinite(scalp).mean()),
                  median_abs_centered_scalp_uv=float(np.nanmedian(np.abs(centered))),
                  median_abs_sample_difference_uv=float(np.nanmedian(np.abs(np.diff(scalp, axis=0)))),
                  median_abs_raw_scalp_uv=float(np.nanmedian(np.abs(scalp))),
                  eeg_window_s=list(panel.EEG_WINDOW))
    atomic_json(owner / "layout_pilot_summary.json", report)
    print(f"Pilot qualified 32 scalp channels, 1000 samples, median centered |µV|={report['median_abs_centered_scalp_uv']:.3g}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "headers", "pilot", "admit", "prepare"))
    parser.add_argument("--version", choices=("1", "1.1"), default="1")
    parser.add_argument("--workers", type=int, default=3, choices=(2, 3, 4))
    args = parser.parse_args()
    parent, previous, original, root = load_contract()
    extended = args.version == "1.1"
    if extended and args.stage != "prepare":
        parser.error("v1.1 reuses the original source inventory, headers and layout pilot")
    cfg = load_layout_contract(parent) if extended else parent
    out = ROOT / cfg["output"]
    out.mkdir(exist_ok=True, parents=True)
    with owner_lock(out):
        path = original / "source_inventory.json"
        if args.stage == "inventory":
            freeze_inventory(path, previous)
        elif args.stage == "headers":
            freeze_headers(cfg, out, root, load_inventory(path), args.workers)
        elif args.stage == "pilot":
            pilot_layout(root / "sub1", out / "layout_pilot", load_inventory(path))
        elif args.stage == "admit":
            close_v1_source_admission(out, load_inventory(path))
        elif extended:
            prepare_panel(cfg, root, out, original, load_inventory(path), args.workers)
        else:
            raise SystemExit("The original 34-column panel ended at source admission; use the retained terminal receipt.")




BASELINE_NAMES = ("difficulty_hard", *(f"target_{index}" for index in range(1, 7)),
                  "soa_s", "original_block_5", "block_progress",
                  "previous_rt_s", "median_last_three_rt_s", "past_responses_in_history")
RANGE_COLUMNS = ("start_s", "end_s", "native_samples", "first_relative_s", "last_relative_s", "status")


def shape_spec(cfg):
    from src.foundation import visuomotor_latency as numeric
    spec = cfg["observations"]
    optical = {name: np.asarray(indices) - 1 for name, indices in spec["optical_groups"].items()}
    eeg_empty = numeric.eeg_pre_stimulus(np.empty((0, 32)), np.empty(0), 0.,
                                          {name: [index] for index, name in enumerate(spec["eeg_groups"])})
    optical_empty = numeric.optical_pre_stimulus(np.empty((0, 44, 2)), np.empty(0), 0., optical)
    return optical, eeg_empty.names, optical_empty.names


def target_history(behavior, markers, layout, block):
    from src.foundation.visuomotor_latency import prior_rt_history
    stim = markers["onset"] / layout.fs
    rt = behavior["Rt1"][block - 1]
    rt3 = behavior["Rt3"][block - 1]
    code = markers["response_code"]
    target_status = np.full(panel.TRIALS, "qualified", dtype=object)
    target_status[~(np.isfinite(rt) & (rt > 0.) & (rt <= 2.2))] = "rt1_outside_supported_range"
    target_status[code == 249] = "native_no_response_249"
    target_status[code == 0] = "unpaired_native_response"
    valid = target_status == "qualified"
    # Require the protocol-defined previous result to be finished on both time coordinates.
    observed = np.where(np.isfinite(rt3) & (rt3 >= rt), np.maximum(markers["response_s"], stim + rt3), np.nan)
    history = prior_rt_history(rt, observed, stim - 1., np.full(panel.TRIALS, block), valid=valid)
    return stim, np.where(valid, rt, np.nan), valid, target_status, history


def empty_block(row, block, reason, eeg_names, optical_names):
    seq = np.arange(panel.TRIALS)
    subject = row["subject"]
    identifiers = pd.DataFrame({
        "trial_row": (subject - 1) * len(panel.BLOCKS) * panel.TRIALS
                     + panel.BLOCKS.index(block) * panel.TRIALS + seq,
        "subject": f"sub{subject}", "split": row["split"], "block": block, "trial": seq + 1,
    })
    target = identifiers.assign(rt1_s=np.nan, response_valid=False, target_status=reason,
                                original_response_code=np.nan)
    trials = identifiers.assign(difficulty=np.where(seq < 43, "easy", "hard"), target_tag=np.nan,
                                phase=seq / (panel.TRIALS - 1), soa_s=np.nan)
    for port in ("eeg", "optical"):
        trials[f"{port}_available"] = False
        for name in RANGE_COLUMNS:
            trials[f"{port}_{name}"] = reason if name == "status" else np.nan
    baseline = np.full((panel.TRIALS, len(BASELINE_NAMES)), np.nan)
    eeg = np.full((panel.TRIALS, len(eeg_names)), np.nan)
    optical = np.full((panel.TRIALS, len(optical_names)), np.nan)
    return trials, target, baseline, eeg, optical


def assign_measurement(trials, index, port, evidence, start, stop):
    trials.at[index, f"{port}_available"] = evidence.available
    for field, value in zip(RANGE_COLUMNS, (start, stop, evidence.native_samples, evidence.first_time_s,
                                           evidence.last_time_s, evidence.status), strict=True):
        trials.at[index, f"{port}_{field}"] = value
    for name, value in evidence.qualified_by_cell.items():
        trials.at[index, f"{port}_qualified_{name}"] = value


def prepare_subject(cfg, row, folder, archives, previous, pilot_etag, roles, scalp_reference):
    from src.foundation import visuomotor_latency as numeric
    optical_groups, eeg_names, optical_names = roles
    file_receipts = {}
    faults = {}
    native_ranges = {}
    clock = {}

    def source(role):
        declared = row["files"][role]
        if declared is None:
            faults[role] = "source_absent_in_frozen_publisher_inventory"
            return None
        path = folder / declared["name"]
        prior = previous / path.name if previous else None
        if role in ("dpa", "ceo"):
            file_receipts[role] = keep_standalone(path, declared, prior)
        else:
            file_receipts[role] = keep_member(path, declared, archives, prior)
        return path

    def read(role, reader):
        path = source(role)
        if path is None:
            return None
        try:
            return reader(path)
        except (KeyError, OSError, ValueError) as exc:
            faults[role] = f"invalid_native_format: {exc}"
            return None

    beh = read("behavior", read_behavior)
    head = source("dpa") if beh is not None else None
    layout, timing = None, None
    if head is not None:
        try:
            timing = eeg_timing(head)
        except ValueError as exc:
            faults["dpa_timing"] = f"invalid_native_timing: {exc}"
        try:
            layout = panel.read_layout(head, missing_m1_reference=scalp_reference)
        except ValueError as exc:
            faults["dpa_waveform"] = f"unqualified_original_waveform_layout: {exc}"
    native = read("ceo", lambda path: panel.response_blocks(path, timing, beh["Tag"])) if timing else None
    group_slots = None
    if layout is not None:
        try:
            group_slots = layout.groups(cfg["observations"]["eeg_groups"])
        except ValueError:
            faults["cdt"] = "missing_registered_scalp_label"
    wav_nm = None
    native_grid = None
    raw_optical = None
    if native is not None and any(native[b]["status"] == "ok" for b in panel.BLOCKS):
        probes = [read(role, read_probe) for role in ("optical_1", "optical_2")]
        if all(probe is not None for probe in probes):
            markers = []
            for port, (marker, _, _) in enumerate(probes, 1):
                try:
                    markers.append(panel.optical_anchors(marker, beh["Tag"]))
                except ValueError as exc:
                    faults[f"optical_{port}"] = str(exc)
            if len(markers) == 2:
                aligned = {b: a for b, a in markers[0].items()
                           if b in markers[1] and np.array_equal(a, markers[1][b])}
                clock = panel.clock_fits(native, aligned)
                count = min(len(probe[0]) for probe in probes)
                if any(value["status"] == "ok" for value in clock.values()):
                    raw_optical = np.concatenate([probe[1][:count] for probe in probes], axis=1)
                    native_grid = np.arange(1, count + 1) / 10.
                wav_nm = [probe[2].tolist() for probe in probes]

    blocks = []
    etag = pilot_etag
    for block in panel.BLOCKS:
        reason = native[block]["status"] if native else "unavailable_original_trial_identity"
        trial, target, baseline, eeg, optical = empty_block(row, block, reason, eeg_names, optical_names)
        evidence = dict(block=block, trial_identity_status=reason, native_clock=clock.get(block),
                        eeg_view_status=reason, optical_view_status=reason)
        if reason != "ok":
            blocks.append((trial, target, baseline, eeg, optical, evidence))
            continue

        marker = native[block]
        stim, rt, valid, target_status, history = target_history(beh, marker, timing, block)
        tag = beh["Tag"][block - 1].astype(int)
        soa = beh["Soa"][block - 1]
        soa = np.where(np.isfinite(soa) & (soa > 0), soa, np.nan)
        baseline[:] = np.column_stack((trial.difficulty.eq("hard"), tag[:, None] == np.arange(1, 7),
                                       soa, np.full(panel.TRIALS, block == 5), trial.phase, history))
        trial["target_tag"] = tag
        trial["soa_s"] = soa
        target["rt1_s"] = rt
        target["response_valid"] = valid
        target["target_status"] = target_status
        target["original_response_code"] = marker["response_code"]
        starts, stops = np.asarray([panel.eeg_prefix(sample, timing) for sample in marker["onset"]]).T
        inside = (starts >= 0) & (stops <= timing.samples)
        eeg_start = int(starts[inside].min()) if inside.any() else 0
        eeg_stop = int(stops[inside].max()) if inside.any() else 0
        eeg_source = row["files"]["cdt"]
        high_quality = clock.get(block, {}).get("status") == "ok"
        wave = None
        eeg_status = "eeg_range_available"
        if eeg_source is None:
            eeg_status = "missing_original_eeg_object"
        elif layout is None:
            eeg_status = "ineligible_versioned_curry_layout"
        elif group_slots is None:
            eeg_status = "missing_registered_scalp_label"
        elif not inside.any():
            eeg_status = "no_supported_eeg_prefix"
        else:
            try:
                wave, receipt = keep_range(folder, f"block{block}", eeg_start, eeg_stop, eeg_source, layout, etag)
                native_ranges[str(block)] = receipt
                etag = receipt["etag"]
            except ValueError as exc:
                eeg_status = "failed_EEG_source_identity"
                faults[f"cdt_block_{block}"] = str(exc)
        evidence["eeg_view_status"] = eeg_status
        evidence["optical_view_status"] = clock.get(block, {}).get("status", "missing_native_optical_clock")
        trial["eeg_status"] = eeg_status
        trial["optical_status"] = evidence["optical_view_status"]
        local_eeg = (np.arange(1000) - 1250) / timing.fs
        for i in range(panel.TRIALS):
            if wave is not None and inside[i]:
                a, z = int(starts[i]), int(stops[i])
                values = panel.scalp_prefix(wave, layout, a - eeg_start, z - a)
                e = numeric.eeg_pre_stimulus(values, local_eeg, 0., group_slots)
                assign_measurement(trial, i, "eeg", e, a / layout.fs, z / layout.fs)
                eeg[i] = e.values
            if raw_optical is not None and high_quality:
                use, local = panel.optical_prefix(native_grid, stim[i], clock[block])
                o = numeric.optical_pre_stimulus(raw_optical[use], local, 0., optical_groups)
                a, z = use.start, use.stop
                start = native_grid[a] if a < z else np.nan
                stop = native_grid[z - 1] + .1 if a < z else np.nan
                assign_measurement(trial, i, "optical", o, start, stop)
                optical[i] = o.values
        blocks.append((trial, target, baseline, eeg, optical, evidence))
    source_audit = dict(subject=f"sub{row['subject']}", split=row["split"], planned_blocks=list(panel.BLOCKS),
                        inventory_absences=row["missing_roles"], source_faults=faults, files=file_receipts,
                        eeg_ranges=native_ranges, wavelengths_nm=wav_nm,
                        native_eeg=dict(samples=timing.samples, sample_rate_hz=timing.fs,
                                        scalp=layout.scalp if layout else None,
                                        original_channels=timing.channels) if timing else None,
                        blocks=[values[-1] for values in blocks])
    trials, targets = (pd.concat([values[i] for values in blocks], ignore_index=True) for i in range(2))
    arrays = {name: np.concatenate([values[i] for values in blocks])
              for i, name in enumerate(("baseline", "eeg", "optical"), 2)}
    return trials, targets, arrays, source_audit


def save_csv(path, frame):
    tmp = path.with_suffix(".pending")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def save_arrays(path, data):
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **data)
    tmp.replace(path)


def prepare_panel(cfg, root, out, original, source_manifest, workers):
    inventory = original / "source_inventory.json"
    pilot_path = original / "layout_pilot/layout_pilot_summary.json"
    pilot = json.loads(pilot_path.read_text())
    if (pilot["status"] != "qualified" or pilot["inventory_sha256"] != file_sha256(inventory)
            or pilot["eeg_window_s"] != list(panel.EEG_WINDOW)):
        raise ValueError("first participant source-layout pilot did not qualify")
    from src.foundation import visuomotor_latency as numeric
    prepared = out / "prepared_receipt.json"
    headers_path = original / "source_headers.json"
    headers = json.loads(headers_path.read_text())
    if headers["source_inventory_sha256"] != file_sha256(inventory):
        raise ValueError("header ledger belongs to a different source inventory")
    admission = original / "source_admission_public.json"
    if json.loads(admission.read_text())["status"] != "source_ineligible_no_external_joint_support":
        raise ValueError("original source-admission result must be retained")
    scalp_reference = tuple(headers["records"][0]["scalp"])
    identity = dict(experiment_id=cfg["experiment_id"], contract_sha256=LAYOUT_CONTRACT_SHA,
                    inherited_contract_sha256=CONTRACT_SHA, source_inventory_sha256=file_sha256(inventory),
                    transport_contract_sha256=TRANSPORT_SHA, source_headers_sha256=file_sha256(headers_path),
                    original_source_admission_sha256=file_sha256(admission), pilot_layout_sha256=file_sha256(pilot_path),
                    source_adapter_sha256=file_sha256(Path(panel.__file__)),
                    prepare_sha256=file_sha256(Path(__file__)), foundation_sha256=file_sha256(Path(numeric.__file__)))
    if prepared.exists():
        old = json.loads(prepared.read_text())
        if (any(old[k] != expected for k, expected in identity.items())
                or any(file_sha256(out / f) != digest for f, digest in old["files"].items())):
            raise ValueError("completed preparation identity does not match current contract")
        print("Verified and reused completed visuomotor preparation", flush=True)
        return
    archives = open_archives(source_manifest)
    roles = shape_spec(cfg)
    work = out / "preparation"

    def job(row):
        sid = row["subject"]
        part = work / f"sub{sid}"
        part.mkdir(parents=True, exist_ok=True)
        cache = part / "receipt.json"
        files = ("trials.csv", "targets.csv", "features.npz", "source.json")
        if cache.exists():
            previous = json.loads(cache.read_text())
            if (previous["identity"] != identity
                    or any(file_sha256(part / f) != previous["files"][f] for f in files)):
                raise ValueError("partial preparation checkpoint identity differs")
            print(f"sub{sid}: verified previous preparations", flush=True)
            return part
        trial, target, arrays, source = prepare_subject(
            cfg, row, root / "visuomotor_latency_v1" / f"sub{sid}", archives, root / "sub1" if sid == 1 else None,
            pilot["waveform_range"]["etag"] if sid == 1 else None, roles, scalp_reference)
        save_csv(part / "trials.csv", trial)
        save_csv(part / "targets.csv", target)
        save_arrays(part / "features.npz", arrays)
        atomic_json(part / "source.json", source)
        atomic_json(cache, dict(identity=identity, files={f: file_sha256(part / f) for f in files}))
        print(f"sub{sid}: EEG {trial.eeg_available.sum()}/344, optical {trial.optical_available.sum()}/344, "
              f"target {target.response_valid.sum()}/344, issues {source['inventory_absences'] or list(source['source_faults'])}",
              flush=True)
        return part

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pieces = list(pool.map(job, source_manifest["records"]))

    trial = pd.concat([pd.read_csv(part / "trials.csv") for part in pieces], ignore_index=True)
    target = pd.concat([pd.read_csv(part / "targets.csv") for part in pieces], ignore_index=True)
    sources = [json.loads((part / "source.json").read_text()) for part in pieces]
    planned = len(panel.IDS) * len(panel.BLOCKS) * panel.TRIALS
    id_names = ["trial_row", "subject", "split", "block", "trial"]
    if (not np.array_equal(trial.trial_row, np.arange(planned))
            or not trial[id_names].equals(target[id_names])):
        raise ValueError("prepared predictor and target ledgers are not congruent")
    pieces_data = []
    for part in pieces:
        with np.load(part / "features.npz", allow_pickle=False) as data:
            pieces_data.append(dict(data))
    packed = {name: np.concatenate([data[name] for data in pieces_data])
              for name in ("baseline", "eeg", "optical")}
    packed.update(trial_row=trial.trial_row.to_numpy(), baseline_names=np.asarray(BASELINE_NAMES),
                  eeg_names=np.asarray(roles[1]), optical_names=np.asarray(roles[2]),
                  eeg_available=trial.eeg_available.to_numpy(), optical_available=trial.optical_available.to_numpy())
    clean = {name: [] for name in ("eeg", "optical", "outcome", "common")}
    for name, mask in (("eeg", trial.eeg_available), ("optical", trial.optical_available),
                       ("outcome", target.response_valid),
                       ("common", trial.eeg_available & trial.optical_available & target.response_valid)):
        clean[name] = np.asarray(mask, dtype=bool)
    score = trial[["subject", "split", "block"]].assign(**clean)
    block_counts = score.groupby(["subject", "split", "block"], sort=False).sum().reset_index()
    statuses = {(row["subject"], block["block"]): {
                k: block[k] for k in ("trial_identity_status", "eeg_view_status", "optical_view_status")}
                for row in sources for block in row["blocks"]}
    for column in ("trial_identity_status", "eeg_view_status", "optical_view_status"):
        block_counts[column] = [statuses[(subject, block)][column] for subject, block in
                                 zip(block_counts.subject, block_counts.block, strict=True)]
    block_counts["planned_trials"] = panel.TRIALS
    save_csv(out / "trials_local.csv", trial)
    save_csv(out / "targets_local.csv", target)
    save_csv(out / "records_local.csv", block_counts)
    save_arrays(out / "prepared.npz", packed)
    atomic_json(out / "source_manifest_local.json", dict(identity, records=sources))
    names = ("prepared.npz", "trials_local.csv", "targets_local.csv", "records_local.csv", "source_manifest_local.json")
    atomic_json(prepared, dict(identity, status="completed", planned_trials=planned,
                               files={name: file_sha256(out / name) for name in names},
                               columns=dict(baseline=list(BASELINE_NAMES), eeg=list(roles[1]), optical=list(roles[2])),
                               coverage={name: int(mask.sum()) for name, mask in clean.items()},
                               by_split={name: {column: int(group[column].sum()) for column in clean}
                                         for name, group in score.groupby("split")},
                               network_workers=workers, history_cutoff_s=-1.0,
                               context="difficulty and target/SOA are conditional task covariates at the stimulus"))
    print(f"Prepared {planned} planned trials; exact counts: {dict((k, int(v.sum())) for k, v in clean.items())}",
          flush=True)


if __name__ == "__main__":
    main()
