"""Receive and qualify the independent ECG files in the registered CMx task panel."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from fetch_open_cmx import atomic_json, request
from run_dual_component_tokenizer import owner_lock
from src.data import cmx7_mm, cmx_cardiac, mind_cardiac
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / cmx_cardiac.PANEL_INPUT
REFERENCE_OUTPUT = OUT / "reference_export_v2"
MAINS_NYQUIST_RATE_HZ = 100


def plan_assets(roster, catalog):
    wanted = {path for record in roster for path in cmx_cardiac.panel_asset_paths(record)}
    assets = {}
    for item in catalog:
        path = item["path"]
        if path not in wanted:
            continue
        algorithm = {"git": "git_blob_sha1", "sha256": "sha256"}.get(item["checksum_algorithm"])
        asset = dict(path=path, bytes=item["size"], url=item["bytes_url"],
                     checksum_algorithm=algorithm, checksum=item["checksum"])
        if path in assets or not cmx_cardiac.valid_publisher_asset(asset, path):
            raise ValueError(f"unexpected CMx ECG publisher asset identity: {path}")
        assets[path] = asset

    planned = []
    for record in roster:
        paths = cmx_cardiac.panel_asset_paths(record)
        missing = [path for path in paths if path not in assets]
        planned.append(dict(record, status="missing_ecg_assets" if missing else "planned", missing_paths=missing,
                            assets=[] if missing else [assets[path] for path in paths]))
    total = sum(asset["bytes"] for row in planned for asset in row["assets"])
    if total > cmx_cardiac.PANEL_BUDGET_BYTES:
        raise ValueError("selected ECG pairs exceed the registered compressed-byte budget")
    return planned, total


def verify_publisher_bytes(content, asset):
    size = len(content)
    sha256 = hashlib.sha256(content).hexdigest()
    if asset["checksum_algorithm"] == "git_blob_sha1":
        verification = hashlib.sha1(f"blob {size}\0".encode() + content).hexdigest()
    else:
        verification = sha256
    if size != asset["bytes"] or verification != asset["checksum"]:
        raise ValueError(f"ECG bytes mismatch the pinned publisher checksum or length: {asset['path']}")
    return sha256


def acquire(root, asset):
    destination = root / asset["path"]
    if destination.resolve() != destination:
        raise ValueError(f"ECG path redirects from its registered location: {asset['path']}")
    reused = destination.is_file()
    if reused:
        with destination.open("rb") as stream:
            digest = verify_publisher_bytes(stream.read(asset["bytes"] + 1), asset)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)

        def save(response):
            content = response.read(asset["bytes"] + 1)
            checksum = verify_publisher_bytes(content, asset)
            with NamedTemporaryFile(dir=destination.parent, prefix=".cmx-ecg-panel-") as pending:
                pending.write(content)
                pending.flush()
                destination.hardlink_to(pending.name)
            return checksum

        digest = request(asset["path"], save)
    return dict(asset, sha256=digest, reused_existing=reused)


def receive(root, plan, workers):
    futures = [asset for record in plan["records"] for asset in record["assets"]]
    received = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(acquire, root, asset): asset["path"] for asset in futures}
        for index, job in enumerate(as_completed(jobs), start=1):
            received[jobs[job]] = job.result()
            if index % 16 == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)} ECG assets publisher-verified", flush=True)
    records = [dict(record, status="verified", assets=[received[x["path"]] for x in record["assets"]])
               if record["status"] == "planned" else record for record in plan["records"]]
    return dict(plan, status="completed", records=records, acquisition_sha256=file_sha256(__file__))


def plot_low_rate_views(record, ecg, peaks, windows):
    """Draw the fixed ECG-only views directly from the low-rate native samples."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not windows:
        return
    selected = np.linspace(0, len(windows) - 1, num=min(6, len(windows)), dtype=int)
    fig, axes = plt.subplots(len(selected), 1, figsize=(8, len(selected) * 1.55), sharex=True, squeeze=False)
    hz = ecg.sample_rate_hz
    for ix, (ax,) in zip(selected, axes, strict=True):
        start = int(np.ceil((windows[ix]["start_s"] + 10) * hz))
        stop = start + round(4 * hz)
        ax.plot(np.arange(stop - start) / hz, ecg.values_mv[start:stop], lw=.8, color="#315d89")
        for found, color, name in ((peaks.mne, "#a0372b", "Amplitude"), (peaks.energy, "#287c63", "Energy")):
            samples = found[(found >= start) & (found < stop)]
            for mark, sample in enumerate(samples):
                ax.axvline((sample - start) / hz, color=color, alpha=.5, lw=.8, label=name if mark == 0 else None)
        ax.set_ylabel(f"W{ix + 1}\nmV")
    axes[0, 0].set_title(f"Released ECG at {hz:.2f} Hz and detector marks")
    if axes[0, 0].get_legend_handles_labels()[1]:
        axes[0, 0].legend(loc="upper right")
    axes[-1, 0].set_xlabel("Time in fixed four-second view (s)")
    name = "_".join(record[key] for key in ("subject", "session", "task"))
    folder = REFERENCE_OUTPUT / "low_rate_views_local"
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=180)
    plt.close(fig)


def label_record(record):
    try:
        ecg = cmx_cardiac.load_panel_ecg(ROOT, record["subject"], record["session"], record["task"], split=record["split"])
        low_rate = ecg is not None and ecg.sample_rate_hz <= MAINS_NYQUIST_RATE_HZ
        mapping = {}
        peaks = cmx_cardiac.detector_peaks(ecg, mapping_audit=mapping) if ecg is not None else None
        reference = cmx_cardiac.label_panel_ecg(ecg, peaks=peaks)
        if low_rate:
            plot_low_rate_views(record, ecg, peaks, reference["windows"])
        return dict(record, **reference, peak_mapping=mapping)
    except cmx_cardiac.InvalidECGExportError as exc:
        failure = cmx_cardiac.label_panel_ecg(None)
        for support in ("full", "central"):
            failure[support]["status"] = "invalid_ecg_export"
        return dict(record, **failure, failure_reason=str(exc))


def run(download_workers, label_workers):
    data, roster, identity = cmx_cardiac.panel_roster(ROOT)
    with owner_lock(OUT):
        plan_path = OUT / "plan.json"
        manifest_path = OUT / "source_manifest.json"
        label_path = REFERENCE_OUTPUT / "ecg_reference_local.json"
        if plan_path.is_file():
            plan = json.loads(plan_path.read_text())
            if (plan["identity"] != identity or len(plan["records"]) != len(roster)
                    or [{key: row[key] for key in roster[0]} for row in plan["records"]] != roster):
                raise ValueError("existing CMx ECG source plan belongs to a different frozen panel")
        else:
            raw = request("manifest.json", lambda response: response.read(16_000_001))
            if len(raw) > 16_000_000:
                raise ValueError("pinned CMx source listing exceeds the metadata budget")
            catalog = json.loads(raw)
            records, total = plan_assets(roster, catalog if isinstance(catalog, list) else catalog["files"])
            plan = dict(experiment_id=cmx_cardiac.PANEL_ID, identity=identity, status="planned", records=records,
                        catalog_url=cmx7_mm.RELEASE_URL + "manifest.json", catalog_sha256=hashlib.sha256(raw).hexdigest(),
                        retained_asset_bytes=total, max_retained_asset_bytes=cmx_cardiac.PANEL_BUDGET_BYTES)
            atomic_json(plan_path, plan)
        for row in plan["records"]:
            expected = cmx_cardiac.panel_asset_paths(row)
            assets, missing = row["assets"], row["missing_paths"]
            complete = row["status"] == "planned" and not missing and len(assets) == 2 and all(
                cmx_cardiac.valid_publisher_asset(asset, path) for asset, path in zip(assets, expected, strict=True))
            incomplete = row["status"] == "missing_ecg_assets" and not assets and missing and set(missing) <= set(expected)
            if not (complete or incomplete):
                raise ValueError("saved ECG asset plan differs from its registered record")
        planned_bytes = sum(asset["bytes"] for row in plan["records"] for asset in row["assets"])
        if planned_bytes != plan["retained_asset_bytes"] or planned_bytes > cmx_cardiac.PANEL_BUDGET_BYTES:
            raise ValueError("saved CMx ECG plan violates its compressed-source budget")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            if (manifest["identity"] != identity or manifest["status"] != "completed"
                    or manifest["catalog_sha256"] != plan["catalog_sha256"]):
                raise ValueError("retained formal ECG manifest differs from the frozen plan")
        else:
            print(f"Pinned ECG plan: {len(roster)} records and {planned_bytes} compressed bytes", flush=True)
            atomic_json(manifest_path, receive(data, plan, download_workers))
        label_identity = dict(experiment_id=cmx_cardiac.PANEL_ID, status="completed", reference_export_version=2,
                              source_manifest_sha256=file_sha256(manifest_path), ecg_reader_sha256=file_sha256(cmx_cardiac.__file__),
                              ecg_gate_sha256=file_sha256(mind_cardiac.__file__))
        if label_path.is_file():
            existing = json.loads(label_path.read_text())
            if any(existing.get(key) != value for key, value in label_identity.items()):
                raise ValueError("completed ECG reference differs from the frozen execution identity")
            labels = existing["records"]
        else:
            with ProcessPoolExecutor(max_workers=label_workers) as pool:
                labels = []
                for index, row in enumerate(pool.map(label_record, roster), start=1):
                    labels.append(row)
                    if index % 8 == 0 or index == len(roster):
                        print(f"{index}/{len(roster)} ECG references assessed", flush=True)
            atomic_json(label_path, dict(label_identity, records=labels))
        counts = {support: {split: dict(Counter(x[support]["status"] for x in labels if x["split"] == split))
                            for split in ("train", "validation")} for support in ("full", "central")}
        coverage = {}
        for name, low_rate in (("native_le_100hz", True), ("native_gt_100hz", False)):
            coverage[name] = {}
            for split in ("train", "validation"):
                selected = [row for row in labels if row["split"] == split and row["timing"] is not None
                            and (row["timing"]["sample_rate_hz"] <= MAINS_NYQUIST_RATE_HZ) == low_rate]
                coverage[name][split] = dict(records=len(selected), people=len({x["subject"] for x in selected}),
                                             full_qualified=sum(x["full"]["status"] == "supported" for x in selected),
                                             central_qualified=sum(x["central"]["status"] == "supported" for x in selected))
        atomic_json(REFERENCE_OUTPUT / "reference_summary_public.json", dict(label_identity, counts=counts,
                    native_rate_coverage=coverage, planned_records=len(roster),
                    reference_revision="Use the fixed detector band to verify sampling support. In low-rate ECG exports, a line alias may remain after upsampling and 50 Hz notch."))
        print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--label-workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.download_workers, args.label_workers) < 1:
        parser.error("worker counts must be positive")
    run(args.download_workers, args.label_workers)
