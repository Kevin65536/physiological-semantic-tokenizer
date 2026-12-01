"""Acquire only the registered automatic-marker entries of the public MIND V4 ZIP."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from http.client import IncompleteRead
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time

import numpy as np
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256
from src.utils.remote_zip import PublicZip

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_mind_source_v5.yaml"
SUPPLEMENTS = CONFIG.with_name("open_mind_source_supplements_v5.yaml")
DATA = ROOT / "data/MIND_sciencedb34326_v4"
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind/input"
SOURCE = PublicZip("https://china.scidb.cn/getZipFile?dataSetId=d0f67f38c5bc4416bdcce619f33e57da&version=V4",
                   74_409_645_600, '"6a9a3f08-1153291620"')
SCHEMA = "mind_mi2d_sciencedb_v4_automatic_v1"
PREFIX = "MIND_BIDS"
PEOPLE = {"train": [1, 10, 11, 16, 17, 19, 20, 21, 23, 25, 26, 27, 28],
          "validation": [2, 3, 12, 18, 22, 24]}
RUNS = {"train": ["run-01", "run-02"], "validation": ["run-03"]}
FIELD = {
    "eeg": {"signal": "eeg.eeg", "header": "eeg.vhdr", "marker": "eeg.vmrk", "metadata": "eeg.json",
            "events": "events.tsv", "event_schema": "events.json", "channels": "channels.tsv"},
    "nirs": {"signal": "nirs.snirf", "metadata": "nirs.json", "events": "events.tsv",
             "event_schema": "events.json", "channels": "channels.tsv"},
}
GEOMETRY = {"eeg": {"electrodes": "electrodes.tsv", "coordsystem": "coordsystem.json"},
            "nirs": {"optodes": "optodes.tsv", "coordsystem": "coordsystem.json"}}
AUTO = sorted(PEOPLE["train"] + PEOPLE["validation"])
MANUAL = sorted(set(range(1, 31)) - set(AUTO))


def settings():
    cfg = yaml.safe_load(CONFIG.read_text())
    source = cfg["release"]
    spec = cfg["scope"]
    if (
        cfg["experiment_id"] != "TK-OPEN-MIND-SOURCE-v5"
        or cfg["dataset_id"] != "mind_mi2d" or ROOT / cfg["root"] != DATA or ROOT / cfg["output"] != OUT
        or (source["archive"], source["archive_bytes"], source["archive_etag"]) != (SOURCE.url, SOURCE.size, SOURCE.etag)
        or (source["version"], source["license"], source["use"]) != ("V4", "CC-BY-NC-4.0", "academic_noncommercial")
        or spec["status"] != "healthy_public_automatic_markers" or spec["task"] != "mi2d"
        or spec["automatic_people"] != AUTO or spec["manually_corrected_people"] != MANUAL
        or spec["source_people"] != PEOPLE or spec["source_runs"] != RUNS or spec["split_seed"] != 1205
        or spec["prohibited"] != ["manual_marker_records", "other_unspecified_runs", "test", "protected", "full_archive"]
        or cfg["pilot"] != dict(subject="sub-01", run="run-01", include="same_record_curry_metadata_ceo_dap_rs3",
                               max_compressed_bytes=360_000_000)
        or cfg["budget"] != dict(max_compressed_bytes=11_000_000_000, max_extracted_bytes=12_400_000_000)
    ):
        raise ValueError("request outside the approved MIND V4 automatic-marker scope")
    expected = sorted(np.random.default_rng(spec["split_seed"]).choice(AUTO, size=6, replace=False).tolist())
    if expected != PEOPLE["validation"]:
        raise ValueError("frozen automatic-person split changed")
    analysis = CONFIG.with_name(cfg["analysis_contract"])
    design = yaml.safe_load(analysis.read_text())
    if design["source_people"] != PEOPLE or design["source_runs"] != RUNS:
        raise ValueError("source and analysis participant/run scope differs")
    return cfg, analysis


def asset(index, split, subject, run, modality, role, path):
    member = index[path]
    return dict(split=split, subject=subject, run=run, modality=modality, role=role, path=path,
                bytes=member.file_size, compressed_bytes=member.compress_size, archive_crc32=f"{member.CRC:08x}")


def assets_for(index, split, subject, runs):
    for modality, roles in GEOMETRY.items():
        for role, suffix in roles.items():
            name = f"{PREFIX}/{subject}/{modality}/{subject}_{suffix}"
            yield asset(index, split, subject, None, modality, role, name)
    for run in runs:
        for modality, roles in FIELD.items():
            prefix = f"{PREFIX}/{subject}/{modality}/{subject}_task-mi2d_{run}_"
            for role, suffix in roles.items():
                yield asset(index, split, subject, run, modality, role, prefix + suffix)


def plan(cfg, analysis, index):
    manual_flags = {int(m[1]) for path in index if (
        m := re.match(r"^MIND_BIDS/sourcedata/sub-(\d{2})/nirs/.*manualevents", path, re.I)
    )}
    if manual_flags != set(MANUAL):
        raise ValueError("release manual-marker namespace differs from the authoritative roster")
    assets, records = [], []
    for split, people in PEOPLE.items():
        runs = RUNS[split]
        for number in people:
            subject = f"sub-{number:02d}"
            records.extend(dict(split=split, subject=subject, run=run) for run in runs)
            assets.extend(assets_for(index, split, subject, runs))
    if len({row["path"] for row in assets}) != len(assets):
        raise ValueError("duplicate BIDS role match")
    sums = {k: sum(row[k] for row in assets) for k in ("bytes", "compressed_bytes")}
    if (sums["bytes"] > cfg["budget"]["max_extracted_bytes"]
            or sums["compressed_bytes"] > cfg["budget"]["max_compressed_bytes"]):
        raise ValueError("selected MIND records exceed the approved scope in bytes")
    return dict(schema=SCHEMA, dataset_id=cfg["dataset_id"], release=cfg["release"], scope=cfg["scope"],
                records=records, assets=assets, extracted_bytes=sums["bytes"], compressed_bytes=sums["compressed_bytes"],
                analysis_contract_sha256=file_sha256(analysis), source_contract_sha256=file_sha256(CONFIG))


def curry_metadata(index, subject, run):
    """The release gives exact matching stems to the pilot BIDS and Curry assets."""
    stem = f"{PREFIX}/sourcedata/{subject}/eeg/{subject}_task-mi2d_{run}"
    members = [f"{stem}.{suffix}" for suffix in ("ceo", "dap", "rs3")]
    if any(name not in index for name in members):
        raise ValueError("pilot original EEG metadata could not be joined to its BIDS run")
    return [asset(index, "train", subject, run, "eeg", f"curry_{suffix}", name)
            for suffix, name in zip(("ceo", "dap", "rs3"), members, strict=True)]


def supplement_settings(cfg):
    spec = yaml.safe_load(SUPPLEMENTS.read_text())
    record = {"split": "train", "subject": cfg["pilot"]["subject"], "run": cfg["pilot"]["run"]}
    stem = f"{PREFIX}/sourcedata/{record['subject']}"
    leaf = f"{record['subject']}_task-mi2d_{record['run']}"
    expected = {
        "vendor_optical": (("vendor_optical_txt", f"{stem}/nirs/{leaf}.TXT"),
                           ("vendor_optical_csv", f"{stem}/nirs/{leaf}.csv")),
        "curry": (("curry_dat", f"{stem}/eeg/{leaf}.dat"),),
    }
    if (spec["experiment_id"], spec["primary_contract"], spec["record"]) != (
            "TK-OPEN-MIND-SOURCE-SUPPLEMENTS-v5", CONFIG.name, record):
        raise ValueError("MIND supplements must use the exact primary training pilot record")
    for kind, members in expected.items():
        section = spec[kind]
        if (section["schema"] != f"mind_mi2d_sciencedb_v4_{kind}_pilot_v1"
                or section["manifest"] != f"source_{kind}_pilot.json"
                or tuple((row["role"], row["path"]) for row in section["assets"]) != members):
            raise ValueError("unexpected MIND supplementary role or asset path")
    if spec["curry"]["retain_primary_roles"] != ["curry_ceo", "curry_dap", "curry_rs3"]:
        raise ValueError("original EEG supplement must reuse exactly the receipted Curry sidecars")
    return spec


def supplement_assets(catalog, specification, primary):
    record = specification["record"]
    if primary["records"] != [record] or primary["acquisition"] != "pilot" or primary["status"] != "completed":
        raise ValueError("missing completed MIND primary source pilot")
    selected = {}
    for kind, modality in (("vendor_optical", "nirs"), ("curry", "eeg")):
        section = specification[kind]
        rows = []
        for expected in section["assets"]:
            row = asset(catalog, record["split"], record["subject"], record["run"],
                        modality, expected["role"], expected["path"])
            if any(row[key] != value for key, value in expected.items()):
                raise ValueError("MIND supplementary file differs from the pinned source version")
            rows.append(row)
        selected[kind] = rows
    verified = {row["role"]: row for row in primary["assets"] if row["role"].startswith("curry_")}
    sidecars = curry_metadata(catalog, record["subject"], record["run"])
    if set(verified) != {row["role"] for row in sidecars} or any(
            any(verified[row["role"]].get(key) != value for key, value in row.items()) for row in sidecars):
        raise ValueError("MIND Curry sidecars do not match their primary receipt")
    selected["curry"].extend(sidecars)
    return selected


def acquire_supplements(cfg, analysis, workers):
    started = time.monotonic()
    with owner_lock(OUT):
        specification = supplement_settings(cfg)
        primary_path, pilot_summary = DATA / "source_pilot.json", OUT / "pilot.json"
        primary = json.loads(primary_path.read_text())
        primary_sha = file_sha256(primary_path)
        if (primary["schema"] != SCHEMA or primary["release"] != cfg["release"]
                or primary["source_contract_sha256"] != file_sha256(CONFIG)
                or primary["analysis_contract_sha256"] != file_sha256(analysis)
                or json.loads(pilot_summary.read_text())["canonical_manifest_sha256"] != primary_sha):
            raise ValueError("primary MIND pilot identity changed")
        index = SOURCE.index()
        selected = supplement_assets(index, specification, primary)
        shared = dict(dataset_id=cfg["dataset_id"], release=cfg["release"], record=specification["record"],
                      primary_pilot_manifest_sha256=primary_sha, source_contract_sha256=file_sha256(SUPPLEMENTS))
        frozen_plan = dict(shared, status="planned", assets=selected)
        plan_path = OUT / "supplement-plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != frozen_plan:
            raise ValueError("MIND supplementary source plan changed")
        if not plan_path.exists():
            atomic_json(plan_path, frozen_plan)
        with ThreadPoolExecutor(workers) as executor:
            futures = {kind: [executor.submit(retrieve, index, row) for row in rows]
                       for kind, rows in selected.items()}
            for kind, transfers in futures.items():
                receipts = [transfer.result() for transfer in transfers]
                section = specification[kind]
                manifest = DATA / section["manifest"]
                completed = dict(shared, schema=section["schema"], status="completed", assets=receipts,
                                 implementation_sha256=file_sha256(__file__))
                if manifest.exists() and json.loads(manifest.read_text()) != completed:
                    raise ValueError("retained MIND supplementary receipt differs from verified bytes")
                if not manifest.exists():
                    atomic_json(manifest, completed)
                compressed_bytes = sum(row["compressed_bytes"] for row in receipts)
                atomic_json(OUT / f"supplement-{kind}.json", dict(
                    status="completed", schema=section["schema"], files=len(receipts),
                    receipts_compressed_bytes=compressed_bytes, canonical_manifest_sha256=file_sha256(manifest),
                    elapsed_seconds=time.monotonic() - started))
                print(f"{kind}: {len(receipts)} members verified ({compressed_bytes} compressed bytes)", flush=True)


def retrieve(index, row):
    name = row["path"]
    destination = DATA / name
    if not destination.resolve().is_relative_to(DATA.resolve()):
        raise ValueError("archive output path outside MIND root")
    check = OUT / "receipts" / (name.replace("/", "__") + ".json")
    prior = json.loads(check.read_text()) if check.is_file() else None
    if prior and any(prior.get(k) != v for k, v in row.items()):
        raise ValueError("stored MIND asset identity differs from the pinned plan")
    if destination.is_file():
        if prior and destination.stat().st_size == row["bytes"] and file_sha256(destination) == prior["sha256"]:
            return prior
        raise ValueError("untracked or corrupted local MIND entry")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with NamedTemporaryFile("wb", dir=destination.parent, prefix=".mind-", delete=False) as output:
                temp = Path(output.name)
                try:
                    SOURCE.write_member(index[name], output)
                    output.flush()
                    os.fsync(output.fileno())
                    n = file_sha256(temp)
                    if prior and prior["sha256"] != n:
                        raise ValueError("verified MIND asset changed")
                    receipt = dict(row, sha256=n)
                    atomic_json(check, receipt)
                    os.replace(temp, destination)
                    return receipt
                finally:
                    temp.unlink(missing_ok=True)
        except (OSError, IncompleteRead) as error:
            if getattr(error, "code", None) in (401, 403, 404, 412) or attempt == 3:
                raise
            time.sleep(attempt + 1)


def acquire(cfg, analysis, action, workers):
    started = time.monotonic()
    with owner_lock(OUT):
        index = SOURCE.index()
        planned = plan(cfg, analysis, index)
        scope = OUT / "plan.json"
        if scope.exists() and json.loads(scope.read_text()) != planned:
            raise ValueError("MIND roster, source, or pinned analysis contract changed")
        if not scope.exists():
            atomic_json(scope, planned)
        print(f"Planned {len(planned['records'])} paired acquisitions, {len(planned['assets'])} assets, "
              f"{planned['compressed_bytes']} transfer bytes, {planned['extracted_bytes']} on-disk bytes", flush=True)
        if action == "plan":
            return
        selected = planned["assets"]
        if action == "pilot":
            subject, run = cfg["pilot"]["subject"], cfg["pilot"]["run"]
            selected = [row for row in selected if row["subject"] == subject and row["run"] in (None, run)]
            selected += curry_metadata(index, subject, run)
            if sum(x["compressed_bytes"] for x in selected) > cfg["pilot"]["max_compressed_bytes"]:
                raise ValueError("pilot exceeds its registered byte limit")
        elif not (OUT / "pilot.json").is_file():
            raise ValueError("complete the same-record source pilot before the full bounded intake")
        folder = "pilot" if action == "pilot" else "summary"
        manifest = DATA / ("source_pilot.json" if action == "pilot" else "source_manifest.json")
        if manifest.exists():
            retained = json.loads(manifest.read_text())
            if retained["status"] != "completed" or len(retained["assets"]) != len(selected):
                raise ValueError("unexpected retained MIND source receipt")
        with ThreadPoolExecutor(workers) as executor:
            receipts = []
            for row in executor.map(lambda entry: retrieve(index, entry), selected):
                receipts.append(row)
                if len(receipts) % 15 == 0 or len(receipts) == len(selected):
                    print(f"{action}: {len(receipts)}/{len(selected)} members verified", flush=True)
        completed = dict(planned, status="completed", assets=receipts, acquisition=action,
                         implementation_sha256=file_sha256(__file__), transport_sha256=file_sha256(
                             ROOT / "src/utils/remote_zip.py"))
        if action == "pilot":
            completed["records"] = [{"split": "train", "subject": subject, "run": run}]
        if manifest.exists():
            if retained != completed:
                raise ValueError("retained MIND source manifest differs from verified bytes")
        else:
            atomic_json(manifest, completed)
        atomic_json(OUT / f"{folder}.json", dict(status="completed", step=action, schema=SCHEMA,
                    records=len(completed["records"]), files=len(receipts), archive_bytes=SOURCE.size,
                    compressed_bytes=sum(x["compressed_bytes"] for x in selected),
                    extracted_bytes=sum(x["bytes"] for x in selected),
                    canonical_manifest_sha256=file_sha256(manifest), elapsed_seconds=time.monotonic()-started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "plan", "pilot", "fetch", "check-supplements", "supplements"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("use 1–8 registered archive range workers")
    cfg, analysis = settings()
    if args.action == "check-supplements":
        supplement_settings(cfg)
    elif args.action == "supplements":
        acquire_supplements(cfg, analysis, args.workers)
    elif args.action != "check":
        acquire(cfg, analysis, args.action, args.workers)


if __name__ == "__main__":
    main()
