"""Receive the one registered raw Zenodo archive and audit its first anonymous record."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zipfile

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data import zenodo_autonomic as source
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]


def retry_wait(header):
    if header is None:
        return None
    if header.strip().isdigit():
        return max(0., float(header))
    try:
        return max(0., (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


def receive(archive):
    """One official connection at a time with bounded retries and validated resumption."""
    if archive.path.is_file():
        archive.verify()
        return
    archive.path.parent.mkdir(parents=True, exist_ok=True)
    pending = archive.path.with_suffix(".zip.partial")
    if pending.resolve() != pending.absolute():
        raise ValueError("partial Zenodo archive path redirects outside its registered location")
    for attempt in range(3):
        offset = pending.stat().st_size if pending.exists() else 0
        if offset > archive.size:
            raise ValueError("partial Zenodo archive exceeds the authorized extent")
        if offset == archive.size:
            break
        headers = {"Accept-Encoding": "identity", "User-Agent": "PST-public-data-audit/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        url = source.ASSET["official_url"]
        try:
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                target = urlparse(response.geturl())
                extent = f"bytes {offset}-{archive.size - 1}/{archive.size}"
                if (target.scheme != "https" or target.hostname != "zenodo.org"
                        or (offset and (response.status != 206 or response.headers.get("Content-Range") != extent))
                        or (not offset and response.status != 200)):
                    raise ValueError("official Zenodo response did not match the pinned request extent")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != archive.size - offset:
                    raise ValueError("official Zenodo response length disagrees with its published metadata")
                with pending.open("ab" if offset else "xb") as stream:
                    total, last_report = offset, offset
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        total += len(chunk)
                        if total > archive.size:
                            raise ValueError("official transfer exceeds registered raw archive size")
                        stream.write(chunk)
                        if total - last_report >= 32 * 1024 * 1024:
                            print(f"Zenodo raw archive {total}/{archive.size} bytes received", flush=True)
                            last_report = total
                    stream.flush()
                    os.fsync(stream.fileno())
                if total != archive.size:
                    raise OSError(f"official transfer ended early at {total}/{archive.size} bytes")
                break
        except HTTPError as exc:
            delay = retry_wait(exc.headers.get("Retry-After"))
            print(f"Official Zenodo HTTP {exc.code}, Retry-After seconds {delay}", flush=True)
            if (attempt == 2 or exc.code not in {429, 500, 502, 503, 504} or (delay is not None and delay > 120)
                    or (exc.code == 429 and delay is None)):
                raise
            time.sleep(max(float(attempt + 2), delay or 0.))
        except (OSError, URLError) as exc:
            print(f"Official Zenodo transfer error {type(exc).__name__}: {exc}", flush=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 2)
    source.RawArchive(pending, archive.size, archive.md5).verify()
    archive.path.hardlink_to(pending)
    pending.unlink()


def run(stage):
    cfg, archive, out = source.plan(ROOT)
    with owner_lock(out):
        if stage == "index":
            status = out / "source_status.json"
            try:
                receive(archive)
                entries = source.central_directory(archive)
                atomic_json(out / "archive_index_local.json", dict(
                    experiment_id=cfg["experiment_id"], archive=source.ASSET,
                    contract_sha256=file_sha256(ROOT / source.CONFIG), members=entries))
                atomic_json(status, dict(status="verified_zip_and_index", members=len(entries)))
                print(f"Publisher MD5 verified; ZIP lists {len(entries)} files", flush=True)
            except (ValueError, OSError, zipfile.BadZipFile) as exc:
                atomic_json(status, dict(status="source_failed", reason=type(exc).__name__, detail=str(exc)))
                raise
        elif stage == "select":
            index = json.loads((out / "archive_index_local.json").read_text())
            if (index["experiment_id"] != cfg["experiment_id"] or index["archive"] != source.ASSET
                    or index["contract_sha256"] != file_sha256(ROOT / source.CONFIG)):
                raise ValueError("registered Zenodo central directory identity changed")
            selected = source.select_first_record(index["members"])
            ledger = out / "selection_local.json"
            identity = dict(archive_md5=archive.md5, selection=asdict(selected))
            if ledger.exists() and json.loads(ledger.read_text()) != identity:
                raise ValueError("attempted to change the predeclared Zenodo selection")
            if not ledger.exists():
                atomic_json(ledger, identity)
            print(f"Pre-waveform choice {selected.status}", flush=True)
        else:
            audit_record(ROOT, out)


def audit_record(project, out):
    try:
        report = source.load_zenodo_autonomic_pilot(project)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
        atomic_json(out / "audit_failure_local.json", dict(status="record_audit_failed", reason=type(exc).__name__,
                                                          detail=str(exc)))
        raise
    atomic_json(out / "summary_public.json", dict(asdict(report), archive_md5=source.ASSET["md5"],
                experiment_id=source.EXPERIMENT_ID, contract_sha256=file_sha256(project / source.CONFIG),
                selection_receipt_sha256=file_sha256(out / "selection_local.json")))
    print(f"Zenodo pilot outcome {report.status}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("index", "select", "audit"), required=True)
    run(parser.parse_args().stage)
