"""Resume targeted native Curry and vendor optical acquisition from ScienceDB V4."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import IncompleteRead
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED
import zlib

from fetch_open_cmx import atomic_json
import fetch_open_mind as previous
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256
import yaml

ROOT, DATA, SOURCE = previous.ROOT, previous.DATA, previous.SOURCE
CONFIG = previous.CONFIG.with_name("open_mind_source_v5_1.yaml")
OUT = previous.OUT.with_name("input_vendor_v5_1")
SCHEMA = "mind_mi2d_sciencedb_v4_native_vendor_v2"
MANIFEST = "source_manifest_v5_1.json"
OPTICAL_MANIFEST = "source_optical_v5_1.json"
BIDS_ROLES = {
    modality: {role: suffix for role, suffix in names.items() if role != "signal"}
    for modality, names in previous.FIELD.items()
}
NATIVE_ROLES = {
    "eeg": {"curry_ceo": "ceo", "curry_dap": "dap", "curry_rs3": "rs3", "curry_dat": "dat"},
    "nirs": {"vendor_optical_txt": "TXT", "vendor_optical_csv": "csv"},
}
WORK_BYTES = 16 * 1024**2


def settings():
    old, _ = previous.settings()
    cfg = yaml.safe_load(CONFIG.read_text())
    analysis_path = CONFIG.with_name(cfg["analysis_contract"])
    expected_roles = dict(
        eeg_bids=list(BIDS_ROLES["eeg"]), eeg_original=list(NATIVE_ROLES["eeg"]),
        optical_bids=list(BIDS_ROLES["nirs"]), optical_original=list(NATIVE_ROLES["nirs"]),
        geometry=["eeg_electrodes", "eeg_coordsystem", "nirs_optodes", "nirs_coordsystem"],
        excluded_waveforms=["BIDS EEG", "BIDS SNIRF"],
    )
    if (
        cfg["experiment_id"] != "TK-OPEN-MIND-SOURCE-v5.1"
        or cfg["predecessor"] != previous.CONFIG.name or cfg["schema"] != SCHEMA
        or ROOT / cfg["root"] != DATA or ROOT / cfg["output"] != OUT
        or cfg["source_members"] != expected_roles
        or cfg["source_stages"] != dict(optical_and_metadata=OPTICAL_MANIFEST, complete_native=MANIFEST)
        or cfg["budget"] != dict(max_compressed_bytes=13_200_000_000,
                                 max_extracted_bytes=20_700_000_000,
                                 transport_chunk_bytes=WORK_BYTES, max_workers=8)
        or analysis_path.name != "open_mind_direction_v5_1.yaml"
    ):
        raise ValueError("request outside the registered MIND native-source coordinate")
    return cfg, old, analysis_path


def pilot_proofs():
    optical_path = OUT.parent / "optical_audit_v5_1/summary.json"
    eeg_path = OUT.parent / "aux_pilot/summary.json"
    optical, eeg = (json.loads(path.read_text()) for path in (optical_path, eeg_path))
    if (
        optical["status"] != "completed" or eeg["status"] != "completed"
        or optical["alignment"]["exactly_equal_after_serial_float_cast"]
        or optical["alignment"]["max_abs_clock_difference_s"] != 0
        or eeg["scalp_verified"] is not True or eeg["min_scalp_r"] < 0.999999
        or eeg["max_scalp_sample_rmse_uv"] > 0.015
        or eeg["trigger_transition_matches"] != eeg["matched_direction_trials"]
        or eeg["matched_direction_trials"] != 40
        or eeg["record"] != dict(subject="sub-01", run="run-01", split="train")
    ):
        raise ValueError("native-source substitution lacks the registered pilot measurements")
    return dict(vendor_optics=file_sha256(optical_path), curry_scalp=file_sha256(eeg_path))


def plan(cfg, old, analysis_path, catalog, proofs):
    previous_plan = json.loads((previous.OUT / "plan.json").read_text())
    previous_analysis = previous.CONFIG.with_name(old["analysis_contract"])
    design = yaml.safe_load(analysis_path.read_text())
    if (
        previous_plan != previous.plan(old, previous_analysis, catalog)
        or design["predecessor"] != previous_analysis.name
        or design["predecessor_sha256"] != file_sha256(previous_analysis)
        or design["source_contract"] != CONFIG.name or design["source_schema"] != SCHEMA
        or ROOT / design["source_manifest"] != DATA / MANIFEST
        or design["optical_audit"]["sha256"] != proofs["vendor_optics"]
    ):
        raise ValueError("MIND native scope differs from the frozen automatic-marker design")

    rows = []
    for row in previous_plan["assets"]:
        if row["role"] != "signal":
            measured = previous.asset(catalog, row["split"], row["subject"], row["run"],
                                      row["modality"], row["role"], row["path"])
            if measured != row:
                raise ValueError("BIDS metadata member differs from the original archive plan")
            rows.append(measured)
    for record in previous_plan["records"]:
        split, subject, run = (record[key] for key in ("split", "subject", "run"))
        if int(subject.removeprefix("sub-")) not in previous.PEOPLE[split] or run not in previous.RUNS[split]:
            raise ValueError("unregistered source subject/run")
        for modality, roles in NATIVE_ROLES.items():
            stem = f"{previous.PREFIX}/sourcedata/{subject}/{modality}/{subject}_task-mi2d_{run}"
            for role, suffix in roles.items():
                rows.append(previous.asset(catalog, split, subject, run, modality, role, f"{stem}.{suffix}"))
    if len(previous_plan["records"]) != 32 or len({row["path"] for row in rows}) != len(rows):
        raise ValueError("MIND manifest does not contain the exact distinct native acquisition set")

    wire = sum(row["compressed_bytes"] for row in rows)
    expanded = sum(row["bytes"] for row in rows)
    if wire > cfg["budget"]["max_compressed_bytes"] or expanded > cfg["budget"]["max_extracted_bytes"]:
        raise ValueError("selected original members exceed the versioned transport budget")
    return dict(schema=SCHEMA, dataset_id=old["dataset_id"], release=old["release"], scope=old["scope"],
                acquisition="native_vendor", records=previous_plan["records"], assets=rows,
                compressed_bytes=wire, extracted_bytes=expanded, pilot_evidence_sha256=proofs,
                analysis_contract_sha256=file_sha256(analysis_path), source_contract_sha256=file_sha256(CONFIG),
                predecessor_plan_sha256=file_sha256(previous.OUT / "plan.json"))


def download_from_checkpoint(source, member, part, chunk_bytes=WORK_BYTES):
    """Append verified HTTP ranges and keep complete chunks for subsequent process runs."""
    total = member.compress_size
    if total <= 0:
        raise ValueError("selected ZIP member has no positive compressed extent")
    offset = part.stat().st_size if part.exists() else 0
    if offset > total:
        raise ValueError("local checkpoint exceeds the source member size")
    if offset < total:
        offset = offset // chunk_bytes * chunk_bytes
    start = source.member_start(member)
    with part.open("ab") as handle:
        handle.truncate(offset)
        handle.seek(offset)
        while offset < total:
            width = min(chunk_bytes, total - offset)
            for attempt in range(4):
                try:
                    values = source.read(start + offset, width)
                    break
                except (OSError, IncompleteRead) as failure:
                    if getattr(failure, "code", None) in (401, 403, 404, 412) or attempt == 3:
                        raise
                    time.sleep(attempt + 1)
            if len(values) != width:
                raise ValueError("archive transport returned the wrong checkpoint length")
            handle.write(values)
            handle.flush()
            offset += width


def verify_expanded(member, compressed, target):
    """Materialize a full verified ZIP member, leaving the checkpoint intact on any failure."""
    if member.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
        raise ValueError("unsupported public ZIP compression")
    decoder = zlib.decompressobj(-zlib.MAX_WBITS) if member.compress_type == ZIP_DEFLATED else None
    received = written = crc = 0
    with compressed.open("rb") as handle:
        for chunk in iter(lambda: handle.read(256 * 1024), b""):
            received += len(chunk)
            values = decoder.decompress(chunk) if decoder else chunk
            written += len(values)
            if written > member.file_size:
                raise ValueError("original measurement member exceeds its pinned extent")
            crc = zlib.crc32(values, crc)
            target.write(values)
    if (received, written, crc) != (member.compress_size, member.file_size, member.CRC) or (
        decoder is not None and (not decoder.eof or decoder.unused_data)
    ):
        raise ValueError("original measurement member failed pinned length or ZIP CRC")


def retrieve(catalog, row):
    path = row["path"]
    dest = DATA / path
    if not dest.resolve().is_relative_to(DATA.resolve()):
        raise ValueError("archive destination leaves the MIND source root")
    name = path.replace("/", "__")
    receipt_path = OUT / "receipts" / f"{name}.json"
    legacy_path = previous.OUT / "receipts" / f"{name}.json"
    existing = next((p for p in (receipt_path, legacy_path) if p.exists()), None)
    receipt = json.loads(existing.read_text()) if existing is not None else None
    if receipt is not None and any(receipt.get(key) != value for key, value in row.items()):
        raise ValueError("local receipt no longer agrees with the pinned native member")
    if dest.exists():
        if not receipt or dest.stat().st_size != row["bytes"] or file_sha256(dest) != receipt["sha256"]:
            raise ValueError("unreceipted or altered existing MIND source member")
        return receipt, True

    member = catalog[path]
    parts = OUT / "range_checkpoints"
    parts.mkdir(parents=True, exist_ok=True)
    part = parts / f"{name}-{row['archive_crc32']}.part"
    download_from_checkpoint(SOURCE, member, part)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("wb", dir=dest.parent, prefix=".mind-v5_1-", delete=False) as temporary:
        temp = Path(temporary.name)
        try:
            verify_expanded(member, part, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
            digest = file_sha256(temp)
            if receipt is not None and receipt["sha256"] != digest:
                raise ValueError("resumed source member disagrees with its retained receipt")
            receipt = dict(row, sha256=digest)
            atomic_json(receipt_path, receipt)
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    part.unlink()
    return receipt, False


def preserve_exact(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"frozen acquisition artifact changed: {path.name}")
    else:
        atomic_json(path, value)


def run_stage(catalog, planned, rows, manifest_name, phase, workers, started):
    receipts, reused = {}, 0
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(retrieve, catalog, row) for row in rows]
        for job in as_completed(jobs):
            row, cached = job.result()
            receipts[row["path"]] = row
            reused += row["compressed_bytes"] if cached else 0
            if len(receipts) % 16 == 0 or len(receipts) == len(rows) or row["role"] in ("vendor_optical_txt", "curry_dat"):
                completed = sum(entry["compressed_bytes"] for entry in receipts.values())
                print(f"{phase}: {len(receipts)}/{len(rows)} members, {completed:,} compressed bytes verified",
                      flush=True)
    retained = [receipts[row["path"]] for row in rows]
    manifest = DATA / manifest_name
    result = dict(planned, assets=retained, status="completed", phase=phase,
                  implementation_sha256=file_sha256(__file__))
    preserve_exact(manifest, result)
    aggregate = dict(status="completed", phase=phase, schema=SCHEMA, records=len(planned["records"]),
                     files=len(retained), compressed_bytes=sum(row["compressed_bytes"] for row in retained),
                     extracted_bytes=sum(row["bytes"] for row in retained), reused_compressed_bytes=reused,
                     canonical_manifest_sha256=file_sha256(manifest),
                     elapsed_seconds=time.monotonic()-started, workers=workers)
    summary_name = "optical.json" if phase == "optical_and_metadata" else "summary.json"
    if not (OUT / summary_name).exists():
        atomic_json(OUT / summary_name, aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "plan", "optical", "fetch"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cfg, old, analysis = settings()
    if not 1 <= args.workers <= cfg["budget"]["max_workers"]:
        raise ValueError("range worker count is outside the frozen source budget")
    if args.action == "check":
        return
    with owner_lock(OUT):
        started = time.monotonic()
        catalog = SOURCE.index()
        planned = plan(cfg, old, analysis, catalog, pilot_proofs())
        preserve_exact(OUT / "plan.json", planned)
        print(f"Scoped {len(planned['records'])} acquisitions, {len(planned['assets'])} members, "
              f"{planned['compressed_bytes']:,} compressed bytes", flush=True)
        if args.action == "plan":
            return
        optical_and_metadata = [row for row in planned["assets"] if row["role"] != "curry_dat"]
        if not (OUT / "optical.json").is_file() or args.action == "optical":
            run_stage(catalog, planned, optical_and_metadata, OPTICAL_MANIFEST, "optical_and_metadata",
                      args.workers, started)
        if args.action == "fetch":
            run_stage(catalog, planned, planned["assets"], MANIFEST, "complete_native",
                      args.workers, started)


if __name__ == "__main__":
    main()
