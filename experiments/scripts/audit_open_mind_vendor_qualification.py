"""Audit optical support for the receipted MIND v5.1 cohort before EEG transport."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import yaml

from run_dual_component_tokenizer import owner_lock
from src.data.mind_mi2d import DATASET, VENDOR_SOURCE_CONTRACT, qualify_mind_vendor_optical, read_mind_vendor_design
from src.data.registry import get_dataset_registration
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind/vendor_source_qualification_v5_1"


def write(path, payload):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def qualify(workers):
    contract = ROOT / VENDOR_SOURCE_CONTRACT
    source = yaml.safe_load(contract.read_text())
    analysis = contract.with_name(source["analysis_contract"])
    support = read_mind_vendor_design(analysis)["support"]
    data_root = ROOT / get_dataset_registration(DATASET).default_root
    manifest_path = data_root / source["source_stages"]["optical_and_metadata"]
    manifest = json.loads(manifest_path.read_text())
    records = manifest["records"]
    if (manifest["status"] != "completed" or len(records) != 32
            or manifest["analysis_contract_sha256"] != file_sha256(analysis)
            or manifest["source_contract_sha256"] != file_sha256(contract)):
        raise ValueError("optical qualification requires the registered complete bounded source phase")
    identity = dict(manifest_sha256=file_sha256(manifest_path), analysis_sha256=file_sha256(analysis),
                    source_sha256=file_sha256(contract), runner_sha256=file_sha256(__file__),
                    adapter_sha256={name: file_sha256(ROOT / "src/data" / name) for name in
                                    ("mind_mi2d.py", "mind_vendor_optical.py", "mind_optical_audit.py")})

    def check(record):
        subject, run = record["subject"], record["run"]
        output = OUT / f"{subject}_{run}.json"
        if output.is_file():
            saved = json.loads(output.read_text())
            if saved["identity"] != identity or saved["record"] != record:
                raise ValueError("existing MIND optical support result belongs to another source version")
            return {key: value for key, value in saved.items() if key != "identity"}
        try:
            observed = qualify_mind_vendor_optical(ROOT, subject, run, split=record["split"],
                                                    timing_bound_s=support["max_relative_pulse_residual_s"],
                                                    max_distance_m=support["maximum_midpoint_distance_m"])
            eligible = (min(observed["geometry_eligible_c3_c4_counts"]) >= support["optical_sites_per_side"]
                        and observed["directions"] == 40 and observed["directions_within_timing_bound"] > 0)
            row = dict(record=record, status="qualified" if eligible else "unqualified_geometry_or_task", observed=observed)
        except ValueError as error:
            row = dict(record=record, status="unsupported_source_record", reason=str(error))
        write(output, dict(identity=identity, **row))
        return row

    with owner_lock(OUT, "optical_cohort"):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = []
            for row in pool.map(check, records):
                rows.append(row)
                print(f"Optical source checked {len(rows)}/{len(records)}", flush=True)
        summary = {}
        for split in ("train", "validation"):
            split_rows = [r for r in rows if r["record"]["split"] == split]
            observed = [r for r in split_rows if r["status"] == "qualified"]
            summary[split] = dict(
                planned_records=len(split_rows), qualified_records=len(observed),
                planned_people=len({r["record"]["subject"] for r in split_rows}),
                qualified_people=len({r["record"]["subject"] for r in observed}),
                planned_directions=40 * len(split_rows),
                qualified_directions=sum(r["observed"]["directions_within_timing_bound"] for r in observed),
            )
        write(OUT / "summary.json", dict(status="completed", identity=identity, summary=summary, records=rows,
                                         uses_eeg_waveforms=False, uses_classifier_or_forecast_targets=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    qualify(parser.parse_args().workers)


if __name__ == "__main__":
    main()
