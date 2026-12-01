"""Materialize the pinned anonymous CMx7-MM mental arithmetic source subset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import yaml

from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_cmx_source_v1.yaml"
DATA = ROOT / "data/CMx7-MM_ds007554_v1.0.0"
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v4/cmx_transfer/input"
URL = "https://data.nemar.org/on007554/v1.0.0/"
DATASET = "on007554"
VERSION = "v1.0.0"
SCHEMA = "cmx7_mm_public_mentalarithmetic_v1"
ROLES = {"edf": "signal", "snirf": "signal", "json": "metadata", "channels.tsv": "channels", "events.tsv": "events"}
GEOMETRY = {"eeg": ("electrodes.tsv", "coordsystem.json"), "nirs": ("optodes.tsv", "coordsystem.json")}


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (
        cfg["experiment_id"] != "TK-OPEN-CMX-SOURCE-v1" or cfg["dataset_id"] != "cmx7_mm"
        or ROOT / cfg["root"] != DATA or ROOT / cfg["output"] != OUT
        or cfg["release"]["base_url"] != URL or cfg["release"]["license"] != "CC0"
        or cfg["scope"] != dict(session="ses-01", task="mentalarithmetic", participants=[1, 30],
                                inclusion="healthy_public", excluded_both=[8], unusable_eeg=[10, 11, 12, 13, 14],
                                excluded_eeg_technical_validation=[17, 19])
        or cfg["assets"] != dict(eeg=["eeg.edf", "eeg.json", "channels.tsv", "events.tsv"],
                                 nirs=["nirs.snirf", "nirs.json", "channels.tsv", "events.tsv"])
    ):
        raise ValueError("request outside the pinned public CMx7-MM MA session")
    return cfg


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def vendor_object(url):
    parsed = urlsplit(url)
    match = re.fullmatch(r"/on007554/objects/SHA256E-s([0-9]+)--([0-9a-f]{64})(?:\.[A-Za-z0-9_.-]+)?", parsed.path)
    if parsed.scheme != "https" or parsed.netloc != "nemar.s3.us-east-2.amazonaws.com" or match is None:
        raise ValueError("mirror redirected to an unrecognized object identity")
    return int(match[1]), match[2]


def request(relative, action, *, missing=False):
    url = URL + relative
    for attempt in range(5):
        try:
            req = Request(url, headers={"User-Agent": "PST-research-public-metadata/1.0"})
            with urlopen(req, timeout=16) as response:
                if response.status != 200:
                    raise ValueError(f"unexpected mirror response for {relative}")
                if response.geturl() != url:
                    vendor_object(response.geturl())
                return action(response)
        except HTTPError as exc:
            if exc.code == 404 and missing:
                return None
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            failure = exc
        except (OSError, IncompleteRead) as exc:
            failure = exc
        time.sleep(.5 * (attempt + 1))
    raise RuntimeError(f"mirror request failed: {relative}") from failure


def listing(relative):
    result = request(relative, json.load, missing=True)
    if result is None:
        return {}
    if (result["dataset_id"], result["version"], result["path"], result["kind"]) != (
            DATASET, VERSION, relative.rstrip("/"), "directory"):
        raise ValueError(f"unexpected directory identity: {relative}")
    files = {}
    for item in result["children"]:
        if item["kind"] == "file":
            name = item["name"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in files or not isinstance(item.get("size"), int):
                raise ValueError(f"unexpected asset filename/size: {relative}/{name}")
            files[name] = item["size"]
    return files


def record_assets(cfg, number):
    subject = f"sub-{number:03d}"
    session, task = cfg["scope"]["session"], cfg["scope"]["task"]
    participant_path = f"{subject}/{session}"
    prefix = f"{subject}_{session}_task-{task}"
    admission = dict(subject=subject, available=[], eligible=[], reasons={})
    assets = []
    for modality, expected in cfg["assets"].items():
        directory = f"{participant_path}/{modality}/"
        files = listing(directory)
        required = [f"{prefix}_{suffix}" for suffix in expected]
        complete = all(files.get(name, 0) > 0 for name in required)
        if complete:
            admission["available"].append(modality)
        scope = cfg["scope"]
        reason = None
        if number in scope["excluded_both"]:
            reason = "publisher_incomplete_session"
        elif modality == "eeg" and number in scope["unusable_eeg"]:
            reason = "publisher_EEG_device_issue"
        elif modality == "eeg" and number in scope["excluded_eeg_technical_validation"]:
            reason = "publisher_EEG_QC_exclusion"
        elif not complete:
            reason = "incomplete_published_asset_set"
        if reason:
            admission["reasons"][modality] = reason
            continue
        admission["eligible"].append(modality)
        geometry = {f"{subject}_{session}_{suffix}" for suffix in GEOMETRY[modality]}
        geometry |= {f"{prefix}_{suffix}" for suffix in GEOMETRY[modality]}
        candidates = zip(required, expected, strict=True)
        named_assets = [(name, ROLES.get(suffix, ROLES.get(suffix.rpartition(".")[2])))
                        for name, suffix in candidates]
        named_assets.extend((name, "geometry") for name in sorted(geometry & files.keys()) if files[name] > 0)
        for name, role in named_assets:
            assets.append(dict(path=directory + name, subject=subject, modality=modality, role=role,
                               bytes=files[name], url=URL + directory + name))
    return admission, assets


def plan(cfg, workers):
    with ThreadPoolExecutor(workers) as executor:
        ledger = list(executor.map(lambda number: record_assets(cfg, number), range(1, 31)))
    subjects, lists = zip(*ledger, strict=True)
    assets = [row for group in lists for row in group]
    if len({row["path"] for row in assets}) != len(assets):
        raise ValueError("duplicate publisher assets in the bounded subset")
    nirs = [item["subject"] for item in subjects if "nirs" in item["eligible"]]
    both = [item["subject"] for item in subjects if set(item["eligible"]) == {"eeg", "nirs"}]
    if len(nirs) < 20 or len(both) != 22 or not set(both) <= set(nirs):
        raise ValueError(f"publisher cohort changed: optical {len(nirs)}, both {len(both)}")
    selected = [row for row in assets if row["modality"] == "nirs" or row["subject"] in both]
    size = sum(row["bytes"] for row in selected)
    if size > 155_000_000:
        raise ValueError(f"publisher sources exceed the approved 155 MB for one session/task: {size}")
    return dict(schema=SCHEMA, dataset_id=cfg["dataset_id"], release=cfg["release"], session="ses-01",
                task="mentalarithmetic", scope=cfg["scope"], subjects=subjects, optical_people=nirs,
                bimodal_people=both, assets=selected, bytes=size, source_contract_sha256=file_sha256(CONFIG))


def install(row, prior):
    relative = row["path"]
    destination = DATA / relative
    if not destination.resolve().is_relative_to(DATA.resolve()):
        raise ValueError(f"unexpected source destination: {relative}")
    if prior and any(prior.get(key) != value for key, value in row.items()):
        raise ValueError(f"source receipt differs from pinned asset: {relative}")
    if destination.exists():
        if prior and destination.stat().st_size == row["bytes"] and file_sha256(destination) == prior["sha256"]:
            return prior
        raise ValueError(f"existing raw file lacks a verified matching source receipt: {relative}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    def save(response):
        with NamedTemporaryFile("wb", dir=destination.parent, prefix=".transfer-", delete=False) as stream:
            pending = Path(stream.name)
            try:
                digest = hashlib.sha256()
                total = 0
                for content in iter(lambda: response.read(128 * 1024), b""):
                    total += len(content)
                    if total > row["bytes"]:
                        raise ValueError(f"mirror returned oversized bytes: {relative}")
                    digest.update(content)
                    stream.write(content)
                if total != row["bytes"]:
                    raise OSError(f"mirror returned incomplete bytes: {relative}")
                stream.flush()
                os.fsync(stream.fileno())
                checksum = digest.hexdigest()
                if response.geturl() != row["url"] and vendor_object(response.geturl()) != (total, checksum):
                    raise ValueError(f"actual bytes differ from the publisher object key: {relative}")
                if prior and prior["sha256"] != checksum:
                    raise ValueError(f"pinned source bytes changed: {relative}")
                info = dict(row, sha256=checksum, mirror_etag=response.headers.get("ETag"))
                # Receipt first makes interrupted installs recoverable without accepting arbitrary files.
                atomic_json(OUT / "receipts" / (relative.replace("/", "__") + ".json"), info)
                os.replace(pending, destination)
                return info
            finally:
                pending.unlink(missing_ok=True)

    return request(relative, save)


def materialize(cfg, workers):
    started = time.monotonic()
    with owner_lock(OUT):
        plan_path = OUT / "plan.json"
        if plan_path.exists():
            planned = json.loads(plan_path.read_text())
            if planned["source_contract_sha256"] != file_sha256(CONFIG):
                raise ValueError("attempted to change a retained download contract")
        else:
            planned = plan(cfg, workers)
            atomic_json(plan_path, planned)
        print(f"CMx7-MM {len(planned['optical_people'])} optical people, {len(planned['bimodal_people'])} bimodal, "
              f"{planned['bytes']} published bytes", flush=True)
        manifest_path = DATA / "source_manifest.json"
        if manifest_path.exists():
            print("Existing completed source manifest", flush=True)
            manifest = json.loads(manifest_path.read_text())
            if (manifest["status"] != "completed" or manifest["source_contract_sha256"] != planned["source_contract_sha256"]
                    or [dict((k, v) for k, v in row.items() if k not in {"sha256", "mirror_etag"})
                        for row in manifest["assets"]] != planned["assets"]):
                raise ValueError("completed source manifest differs from pinned plan")
            for row in manifest["assets"]:
                install(row, row)
            return
        receipts = OUT / "receipts"
        receipts.mkdir(exist_ok=True)

        def transfer(row):
            p = receipts / (row["path"].replace("/", "__") + ".json")
            prior = json.loads(p.read_text()) if p.exists() else None
            return install(row, prior)

        with ThreadPoolExecutor(workers) as executor:
            assets = []
            for receipt in executor.map(transfer, planned["assets"]):
                assets.append(receipt)
                if len(assets) % 16 == 0 or len(assets) == len(planned["assets"]):
                    print(f"{len(assets)}/{len(planned['assets'])} assets verified", flush=True)
        manifest = dict(planned, status="completed", assets=assets, fetch_implementation_sha256=file_sha256(__file__))
        atomic_json(manifest_path, manifest)
        atomic_json(OUT / "summary.json", dict(status="completed", schema=SCHEMA,
                    asset_count=len(assets), bytes=manifest["bytes"], optical_people=manifest["optical_people"],
                    bimodal_people=manifest["bimodal_people"], source_manifest_sha256=file_sha256(manifest_path),
                    confirmed_geometry=[row["path"] for row in assets if row["role"] == "geometry"],
                    elapsed_seconds=time.monotonic() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "fetch"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg = config()
    if not 1 <= args.workers <= 12:
        raise ValueError("use 1–12 public file transfer workers")
    if args.action == "fetch":
        materialize(cfg, args.workers)


if __name__ == "__main__":
    main()
