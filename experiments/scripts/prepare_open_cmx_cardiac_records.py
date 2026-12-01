"""Prepare one CMx cardiac-rate instance per registered person, visit, and task."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data import cmx7_mm, cmx7_mm_context, cmx_cardiac, cmx_cardiac_observations as observations, mind_cardiac
from src.foundation import cardiac_rate
from src.utils.io import file_sha256, save_npz_atomic


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / cmx_cardiac.PANEL_INPUT.parent
PILOT_CONFIG = (ROOT / cmx_cardiac.PANEL_CONFIG).with_name("open_cmx_cardiac_pilot_v1.yaml")
PILOT_OUT = OUT.with_name("cmx_cardiac_pilot") / "observation_record_v1"
PILOT_RECORD = dict(subject="sub-001", session="ses-01", task="mentalarithmetic", split="train")
RECORD_KEYS = ("subject", "session", "task", "split")
OUTPUT_FILES = ("records_local.csv", "prepared.npz")
REFERENCE_EXPORT_VERSION = 2


def _record_key(record):
    return tuple(record[key] for key in RECORD_KEYS)


def prepare_predictors(project, record):
    """This worker reads only EEG and optical files, with no label arguments."""
    with threadpool_limits(limits=1):
        source = observations.load_cmx_cardiac_observations(project, **record)
        evidence = observations.summarize_observations(source)
    row = dict(record)
    for modality in ("eeg", "optical"):
        signal = getattr(source, modality)
        row[f"{modality}_native_sample_rate_hz"] = signal.sample_rate_hz if signal is not None else None
        row[f"{modality}_native_source_status"] = "verified" if signal is not None else "invalid_native_source"
        row[f"{modality}_native_source_error"] = source.source_errors.get(modality, "")
    return row, evidence, source.source_manifest_sha256


def read_label_audit(path, receipt, roster):
    """Bind the independent completed reference table to the exact planned records."""
    contents = path.read_bytes()
    labels = json.loads(contents)
    identity = dict(
        ecg_intake_manifest_sha256=file_sha256(receipt),
        ecg_reader_sha256=file_sha256(cmx_cardiac.__file__),
        ecg_gate_sha256=file_sha256(mind_cardiac.__file__),
        ecg_label_audit_sha256=sha256(contents).hexdigest(),
    )
    if (labels["experiment_id"] != cmx_cardiac.PANEL_ID or labels["status"] != "completed"
            or labels.get("reference_export_version") != REFERENCE_EXPORT_VERSION
            or labels["source_manifest_sha256"] != identity["ecg_intake_manifest_sha256"]
            or any(labels[key] != identity[key] for key in ("ecg_reader_sha256", "ecg_gate_sha256"))
            or [_record_key(row) for row in labels["records"]] != [_record_key(record) for record in roster]):
        raise ValueError("CMx independent ECG labels differ from the completed intake, detector, or roster")
    return labels["records"], identity


def _reference_columns(row, reference, support):
    label = reference[support]
    planned = label["planned_windows"]
    qualified = label["qualified_windows"]
    intervals = label["clean_interval_count"]
    bpm = label["bpm"]
    valid = label["status"] == "supported"
    windows = [window for window in reference["windows"] if support == "full" or window["central"]]
    if (not (type(planned) is type(qualified) is type(intervals) is int and 0 <= qualified <= planned)
            or intervals < 0 or len(windows) != planned
            or qualified != sum(window["status"] == "supported" for window in windows)
            or valid != (qualified >= observations.MINIMUM_WINDOWS[support])
            or valid != (bpm is not None and np.isfinite(bpm) and bpm > 0)):
        raise ValueError(f"CMx {support} independent ECG label and window audit disagree for {_record_key(row)}")
    failures = Counter(window["status"] for window in windows if window["status"] != "supported")
    row.update({
        f"{support}_ecg_status": label["status"], f"{support}_ecg_valid": valid,
        f"{support}_target_bpm": bpm, f"{support}_ecg_planned_windows": planned,
        f"{support}_ecg_qualified_windows": qualified, f"{support}_ecg_clean_interval_count": intervals,
        f"{support}_ecg_window_failure_counts": json.dumps(failures, sort_keys=True),
    })


def assemble(predictors, labels, context_manifest_sha256):
    """Attach the ECG ledger after feature extraction and preserve every planned row."""
    arrays = {"bpm_grid": cardiac_rate.BPM_GRID}
    records = []
    for index, ((metadata, evidence, source_sha), reference) in enumerate(zip(predictors, labels, strict=True)):
        if source_sha != context_manifest_sha256 or _record_key(metadata) != _record_key(reference):
            raise ValueError("CMx waveform features do not match the planned source and ECG record order")
        row = dict(metadata, record_row=index)
        for support in observations.SUPPORTS:
            _reference_columns(row, reference, support)
            for modality in observations.MODALITIES:
                part = evidence[support, modality]
                prefix = f"{support}_{modality}"
                for field in ("scores", "quality", "available"):
                    arrays.setdefault(f"{prefix}_{field}", []).append(getattr(part.evidence, field))
                arrays.setdefault(f"{prefix}_physical_bpm", []).append(part.physical_bpm)
                row.update({f"{prefix}_planned_windows": part.planned_windows,
                            f"{prefix}_available_windows": part.available_windows,
                            f"{prefix}_status": part.status})
        records.append(row)
    for name in arrays.keys() - {"bpm_grid"}:
        arrays[name] = np.asarray(arrays[name], dtype=bool if name.endswith("_available") else np.float32)
    return pd.DataFrame(records), arrays


def _save(out, records, arrays, identity, *, technical_only):
    pending = out / "records_local.pending"
    records.to_csv(pending, index=False)
    pending.replace(out / "records_local.csv")
    save_npz_atomic(out / "prepared.npz", **arrays)
    files = {name: file_sha256(out / name) for name in OUTPUT_FILES}
    atomic_json(out / "prepared_receipt.json", dict(
        experiment_id=cmx_cardiac.PANEL_ID, status="completed", identity=identity,
        files=files, records=len(records), technical_only=technical_only,
        supports=list(observations.SUPPORTS), modalities=list(observations.MODALITIES),
        score_names=list(cardiac_rate.SCORE_NAMES), quality_names=list(cardiac_rate.QUALITY_NAMES),
        wavelengths_nm=list(cmx7_mm.WAVELENGTHS), optical_path_count=len(cmx7_mm.PAIR_KEYS),
        optical_transform="negative natural log of positive native CW volts, inside each independent window",
        full_target_qualified_records=int(records.full_ecg_valid.sum()),
        central_target_qualified_records=int(records.central_ecg_valid.sum()),
    ))


def _existing_output(out, identity):
    path = out / "prepared_receipt.json"
    if not path.exists():
        return False
    prior = json.loads(path.read_text())
    if (prior["status"] != "completed" or prior["identity"] != identity
            or prior["files"].keys() != set(OUTPUT_FILES)
            or any(file_sha256(out / filename) != digest for filename, digest in prior["files"].items())):
        raise ValueError("an existing CMx cardiac preparation has a different identity")
    return True


def run(command, workers):
    root, roster, identity = cmx_cardiac.panel_roster(ROOT)
    identity.update(
        preparation_sha256=file_sha256(__file__),
        observations_reader_sha256=file_sha256(observations.__file__),
        context_loader_sha256=file_sha256(cmx7_mm_context.__file__),
        native_loader_sha256=file_sha256(cmx7_mm.__file__),
        waveform_feature_sha256=file_sha256(cardiac_rate.__file__),
    )
    if command == "check":
        print(f"verified public CMx cardiac roster with {len(roster)} person-visit-task records")
        return

    pilot = command == "pilot"
    out = PILOT_OUT if pilot else OUT
    if pilot:
        cfg = yaml.safe_load(PILOT_CONFIG.read_text())
        if (cfg["experiment_id"] != "TK-OPEN-CMX-CARDIAC-PILOT-v1" or cfg["output"] != str(out.parent.relative_to(ROOT))
                or (ROOT / cfg["root"]).resolve() != root or PILOT_RECORD not in roster):
            raise ValueError("CMx cardiac preparation pilot is outside the already verified technical recording")
        roster = [PILOT_RECORD]
        labels = [{**PILOT_RECORD, **cmx_cardiac.label_panel_ecg(cmx_cardiac.load_ecg(root, cfg["assets"]))}]
        identity.update(pilot_contract_sha256=file_sha256(PILOT_CONFIG),
                        ecg_reader_sha256=file_sha256(cmx_cardiac.__file__),
                        ecg_gate_sha256=file_sha256(mind_cardiac.__file__))
    else:
        label_root = ROOT / cmx_cardiac.PANEL_INPUT
        labels, label_identity = read_label_audit(
            label_root / f"reference_export_v{REFERENCE_EXPORT_VERSION}" / "ecg_reference_local.json",
            label_root / "source_manifest.json", roster,
        )
        identity.update(label_identity)

    with owner_lock(out, name="preparation"):
        if _existing_output(out, identity):
            return
        work = partial(prepare_predictors, ROOT)
        if workers == 1 or pilot:
            records, arrays = assemble(map(work, roster), labels, identity["context_manifest_sha256"])
        else:
            with ProcessPoolExecutor(min(workers, len(roster))) as executor:
                records, arrays = assemble(executor.map(work, roster, chunksize=1), labels,
                                          identity["context_manifest_sha256"])
        _save(out, records, arrays, identity, technical_only=pilot)
        print(f"saved {len(records)} registered records to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "pilot", "prepare"))
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=1, metavar="1–16")
    args = parser.parse_args()
    run(args.command, args.workers)


if __name__ == "__main__":
    main()
