"""Acquire the pinned public CMx two-task context cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import yaml

import fetch_open_cmx as ma_source
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256

ROOT = ma_source.ROOT
DATA = ma_source.DATA
CONFIG = ma_source.CONFIG.with_name("open_cmx_context_source_v2.yaml")
OUT = ma_source.OUT.parent.with_name("cmx_context") / "input"
SCHEMA = "cmx7_mm_public_matched_context_v2"
MANIFEST = DATA / "source_manifest_task_context_v2.json"
EARLIER = DATA / "source_manifest.json"
EARLIER_HASH = "be27a5628aec12d5a1eead8e4fd3f3d0dca5f4ec3b70d72261047a6ce6b4d707"
TASKS = ("mentalarithmetic", "nbackarithmetic")
SESSIONS = {"train": ["ses-01", "ses-02"], "validation": ["ses-03"]}
ASSET_SUFFIXES = {
    "eeg": {"signal": "eeg.edf", "metadata": "eeg.json", "channels": "channels.tsv", "events": "events.tsv"},
    "nirs": {"signal": "nirs.snirf", "metadata": "nirs.json", "channels": "channels.tsv", "events": "events.tsv"},
    "beh": {"pushbutton": "recording-pushbutton_physio.tsv.gz",
            "pushbutton_metadata": "recording-pushbutton_physio.json"},
}
MA_PUBLIC = ma_source.config()["scope"]
EEG_PUBLISHER_EXCLUSIONS = set(MA_PUBLIC["excluded_both"] + MA_PUBLIC["unusable_eeg"] +
                               MA_PUBLIC["excluded_eeg_technical_validation"])


def check_scope(cohorts):
    if set(cohorts) != set(SESSIONS):
        raise ValueError("only the prespecified training and ordinary validation cohorts are eligible")
    people = {key: value["people"] for key, value in cohorts.items()}
    if (
        any(value["sessions"] != SESSIONS[key] for key, value in cohorts.items())
        or any(list(ids) != sorted(set(ids)) or min(ids) < 1 or max(ids) > 30
               or EEG_PUBLISHER_EXCLUSIONS.intersection(ids) for ids in people.values())
        or set(people["train"]) & set(people["validation"])
        or any(person <= 6 for person in people["validation"])
    ):
        raise ValueError("unregistered person, session, or prior calibration overlap")


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-CMX-CONTEXT-SOURCE-v2" or cfg["dataset_id"] != "cmx7_mm"
            or ROOT / cfg["root"] != DATA or ROOT / cfg["output"] != OUT
            or cfg["release"] != ma_source.config()["release"]
            or cfg["earlier_mentalarithmetic_manifest_sha256"] != EARLIER_HASH
            or tuple(cfg["scope"]["tasks"]) != TASKS
            or cfg["scope"]["status"] != "healthy_public"
            or cfg["scope"]["prohibited"] != ["test", "protected", "other_tasks_or_sessions"]
            or not 1 <= cfg["max_additional_bytes"] <= 479_000_000):
        raise ValueError("request outside the pinned CMx task-context acquisition")
    check_scope(cfg["scope"]["cohorts"])
    analysis_path = CONFIG.with_name(cfg["analysis_contract"])
    analysis = yaml.safe_load(analysis_path.read_text())
    if {which: picked["people"] for which, picked in cfg["scope"]["cohorts"].items()} != analysis["source_people"]:
        raise ValueError("source and frozen analysis rosters differ")
    return cfg, str(analysis_path.relative_to(ROOT)), file_sha256(analysis_path)


def record(split, number, session):
    subject = f"sub-{number:03d}"
    return {"split": split, "subject": subject, "session": session}


def list_assets(row):
    subject, session = row["subject"], row["session"]
    assets = []
    for modality, endings in ASSET_SUFFIXES.items():
        directory = f"{subject}/{session}/{modality}/"
        available = ma_source.listing(directory)
        tasks = TASKS if modality != "beh" else ("nbackarithmetic",)
        for task in tasks:
            prefix = f"{subject}_{session}_task-{task}"
            for role, suffix in endings.items():
                name = f"{prefix}_{suffix}"
                if available.get(name, 0) <= 0:
                    raise ValueError(f"prespecified context roster lacks publisher asset {directory + name}")
                path = directory + name
                assets.append(dict(row, task=task, modality=modality, role=role, path=path, bytes=available[name],
                                   url=ma_source.URL + path))
    return assets


def prior_assets():
    if file_sha256(EARLIER) != EARLIER_HASH:
        raise ValueError("retained MA source manifest differs")
    manifest = json.loads(EARLIER.read_text())
    if manifest["status"] != "completed":
        raise ValueError("retained MA source is incomplete")
    return {row["path"]: row for row in manifest["assets"]}


def plan(cfg, earlier, analysis_path, analysis_hash, workers):
    records = [record(split, participant, session)
               for split, cohort in cfg["scope"]["cohorts"].items()
               for participant in cohort["people"] for session in cohort["sessions"]]
    with ThreadPoolExecutor(workers) as executor:
        assets = [asset for subject_assets in executor.map(list_assets, records) for asset in subject_assets]
    if len({row["path"] for row in assets}) != len(assets):
        raise ValueError("duplicate context source asset")
    for asset in assets:
        path = asset["path"]
        reused = asset["task"] == "mentalarithmetic" and asset["session"] == "ses-01"
        if reused and (path not in earlier or any(asset[key] != earlier[path][key]
                                                 for key in ("url", "bytes", "subject", "modality", "role"))):
            raise ValueError(f"prior MA source identity differs at {path}")
        asset["origin"] = "verified_v1_MA" if reused else "publisher_v1.0.0"
    new_bytes = sum(row["bytes"] for row in assets if row["origin"] != "verified_v1_MA")
    if new_bytes > cfg["max_additional_bytes"]:
        raise ValueError("scope exceeds the declared maximum additional source size")
    return dict(schema=SCHEMA, dataset_id=cfg["dataset_id"], release=cfg["release"], scope=cfg["scope"],
                records=records, assets=assets, additional_bytes=new_bytes,
                previous_manifest=str(EARLIER.relative_to(ROOT)), previous_manifest_sha256=EARLIER_HASH,
                source_contract_sha256=file_sha256(CONFIG), analysis_contract=analysis_path,
                analysis_contract_sha256=analysis_hash)


def receive(asset, receipt_path, previous, destination):
    def save(response):
        with NamedTemporaryFile("wb", dir=destination.parent, prefix=".transfer-context-", delete=False) as handle:
            temporary = Path(handle.name)
            digest = hashlib.sha256()
            total = 0
            try:
                for block in iter(lambda: response.read(128 * 1024), b""):
                    total += len(block)
                    if total > asset["bytes"]:
                        raise ValueError(f"mirror returned oversized bytes for {asset['path']}")
                    handle.write(block)
                    digest.update(block)
                if total != asset["bytes"]:
                    raise OSError(f"mirror returned incomplete bytes for {asset['path']}")
                checksum = digest.hexdigest()
                if response.geturl() != asset["url"] and ma_source.vendor_object(response.geturl()) != (total, checksum):
                    raise ValueError(f"{asset['path']} differs from mirror object")
                if previous and previous["sha256"] != checksum:
                    raise ValueError(f"retained source bytes changed at {asset['path']}")
                handle.flush()
                os.fsync(handle.fileno())
                receipt = dict(asset, sha256=checksum, mirror_etag=response.headers.get("ETag"))
                ma_source.atomic_json(receipt_path, receipt)
                os.replace(temporary, destination)
                return receipt
            finally:
                temporary.unlink(missing_ok=True)
    return ma_source.request(asset["path"], save)


def retrieve(asset, earlier):
    path = asset["path"]
    destination = DATA / path
    if not destination.resolve().is_relative_to(DATA.resolve()):
        raise ValueError(f"asset path escapes the canonical CMx root: {path}")
    if asset["origin"] == "verified_v1_MA":
        prior = earlier[path]
        if not destination.is_file() or destination.stat().st_size != asset["bytes"] or file_sha256(destination) != prior["sha256"]:
            raise ValueError(f"previously verified and read-only MA source changed at {path}")
        return dict(asset, sha256=prior["sha256"], mirror_etag=prior.get("mirror_etag"))
    receipt_path = OUT / "receipts" / (path.replace("/", "__") + ".json")
    prior = json.loads(receipt_path.read_text()) if receipt_path.is_file() else None
    if prior and any(prior.get(key) != value for key, value in asset.items()):
        raise ValueError(f"context asset receipt differs from the source contract at {path}")
    if destination.exists():
        if prior and destination.is_file() and destination.stat().st_size == asset["bytes"] and file_sha256(destination) == prior["sha256"]:
            return prior
        raise ValueError(f"context asset exists without matching acquisition receipt at {path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return receive(asset, receipt_path, prior, destination)


def fetch(cfg, analysis_path, analysis_hash, workers):
    started = time.monotonic()
    with owner_lock(OUT):
        earlier = prior_assets()
        plan_path = OUT / "plan.json"
        if plan_path.exists():
            planned = json.loads(plan_path.read_text())
            if (planned["source_contract_sha256"], planned["analysis_contract_sha256"]) != (file_sha256(CONFIG), analysis_hash):
                raise ValueError("context source contracts changed since acquisition planning")
        else:
            planned = plan(cfg, earlier, analysis_path, analysis_hash, workers)
            ma_source.atomic_json(plan_path, planned)
        if MANIFEST.exists():
            retained = json.loads(MANIFEST.read_text())
            previous = retained.pop("assets")
            if retained["status"] != "completed" or any(retained[key] != value for key, value in planned.items() if key != "assets"):
                raise ValueError("completed context source differs from recorded plan")
            for asset, receipt in zip(planned["assets"], previous, strict=True):
                if any(receipt.get(key) != value for key, value in asset.items()) or retrieve(asset, earlier)["sha256"] != receipt["sha256"]:
                    raise ValueError("completed context source differs from checked local bytes")
            return
        assets = planned["assets"]
        print(f"{len(planned['records'])} person-sessions, {len(assets)} assets, {planned['additional_bytes']} new bytes", flush=True)
        with ThreadPoolExecutor(workers) as executor:
            receipts = []
            for receipt in executor.map(lambda row: retrieve(row, earlier), assets):
                receipts.append(receipt)
                if len(receipts) % 32 == 0 or len(receipts) == len(assets):
                    print(f"{len(receipts)}/{len(assets)} assets verified", flush=True)
        receipt = dict(planned, status="completed", assets=receipts, fetch_implementation_sha256=file_sha256(__file__))
        ma_source.atomic_json(MANIFEST, receipt)
        ma_source.atomic_json(OUT / "summary.json", dict(status="completed", schema=SCHEMA, scopes=cfg["scope"],
            assets=len(assets), additional_bytes=planned["additional_bytes"],
            reused_assets=sum(row["origin"]=="verified_v1_MA" for row in assets),
            canonical_manifest_sha256=file_sha256(MANIFEST), elapsed_seconds=time.monotonic()-started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "fetch"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        raise ValueError("use 1–12 context source workers")
    cfg, analysis_path, analysis_hash = config()
    if args.action == "fetch":
        fetch(cfg, analysis_path, analysis_hash, args.workers)


if __name__ == "__main__":
    main()
