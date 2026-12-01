"""Prepare versioned CMx transient EEG and harmonic optical rate evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data import cmx7_mm, cmx7_mm_context as context, cmx_cardiac_observations as observations
from src.data.registry import get_dataset_registration
from src.foundation import cardiac_rate, cardiac_transient
from src.utils.io import file_sha256, save_npz_atomic


ROOT = Path(__file__).resolve().parents[2]
CONFIG = context.CONTRACT.with_name("open_cmx_cardiac_transient_v1.yaml")
RUNS = Path("experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v6")
PARENT = RUNS / "cmx_record_cardiac_v1"
OUT = RUNS / "cmx_cardiac_transient_v1"
PILOT = ("sub-001", "ses-01", "mentalarithmetic", "train")
RECORD_KEYS = ("subject", "session", "task", "split")
MODALITIES = ("eeg", "eeg_car", "eeg_channel", "eeg_shifted", "optical")
FIELDS = ("scores", "quality", "available", "physical_bpm")
EEG_SHIFT_SEED = 7901
OUTPUT = "prepared_transient.npz"


def read_parent_plan(project):
    """Check frozen artifacts and parse only the five record identity columns."""
    cfg_path = project / CONFIG
    cfg = yaml.safe_load(cfg_path.read_text())
    paths = {"parent_result_sha256": "summary.json", "parent_preparation_sha256": "prepared_receipt.json",
             "parent_records_sha256": "records_local.csv", "parent_arrays_sha256": "prepared.npz"}
    parent = project / PARENT
    identity = {key: file_sha256(parent / name) for key, name in paths.items()}
    if (cfg["experiment_id"] != "TK-OPEN-CMX-CARDIAC-TRANSIENT-v1" or Path(cfg["output"]) != OUT
            or cfg["parent"] != "open_cmx_record_cardiac_v1.yaml"
            or any(cfg[key] != digest for key, digest in identity.items())):
        raise ValueError("CMx cardiac transient contract or historical preparation identity changed")
    receipt = json.loads((parent / "prepared_receipt.json").read_bytes())
    if (receipt["experiment_id"] != "TK-OPEN-CMX-RECORD-CARDIAC-v1" or receipt["status"] != "completed"
            or receipt["records"] != 52 or receipt["technical_only"] is not False
            or receipt["files"]["records_local.csv"] != identity["parent_records_sha256"]
            or receipt["files"]["prepared.npz"] != identity["parent_arrays_sha256"]):
        raise ValueError("CMx cardiac transient preparation requires the completed 52-record parent receipt")

    # Read the same bytes that were pinned, then select identity columns only.
    contents = (parent / "records_local.csv").read_bytes()
    if sha256(contents).hexdigest() != identity["parent_records_sha256"]:
        raise ValueError("CMx parent records changed while reading their row identities")
    ids = pd.read_csv(BytesIO(contents), usecols=["record_row", *RECORD_KEYS])
    plan = ids[["record_row", *RECORD_KEYS]].to_records(index=False).tolist()
    source = yaml.safe_load((project / context.CONTRACT).read_text())["scope"]
    expected = {(f"sub-{person:03d}", session, task, split) for split, cohort in source["cohorts"].items()
                for person in cohort["people"] for session in cohort["sessions"] for task in source["tasks"]}
    if (len(plan) != 52 or [row[0] for row in plan] != list(range(52))
            or {row[1:] for row in plan} != expected or len(expected) != 52):
        raise ValueError("CMx cardiac transient rows differ from the historical preparation and source roster")
    root = project / get_dataset_registration(cmx7_mm.DATASET).default_root
    source_identity = dict(context_manifest_sha256=file_sha256(root / context.MANIFEST),
                           observations_reader_sha256=file_sha256(observations.__file__),
                           context_loader_sha256=file_sha256(context.__file__),
                           native_loader_sha256=file_sha256(cmx7_mm.__file__),
                           waveform_feature_sha256=file_sha256(cardiac_rate.__file__))
    if any(receipt["identity"][key] != digest for key, digest in source_identity.items()):
        raise ValueError("CMx transient native source and baseline identities differ from the historical preparation")
    identity.update(
        **source_identity, contract_sha256=file_sha256(cfg_path), preparation_sha256=file_sha256(__file__),
        transient_feature_sha256=file_sha256(cardiac_transient.__file__),
    )
    return plan, identity


def shifted_leads(values, valid):
    """Apply deterministic channel-specific circular shifts to waveform and validity."""
    samples, channels = values.shape
    rng = np.random.default_rng(EEG_SHIFT_SEED)
    lag = rng.choice(np.arange(1, samples), channels, replace=False)
    indices = (np.arange(samples)[:, None] - lag) % samples
    return np.take_along_axis(values, indices, axis=0), np.take_along_axis(valid, indices, axis=0)


def native_window_evidence(record):
    """Produce five arms on the instruments' separately defined window grids."""
    windows = {arm: [] for arm in MODALITIES}
    if record.eeg is not None:
        rate = record.eeg.sample_rate_hz
        for window, central in observations.record_windows(len(record.eeg.values), rate):
            scalp = record.eeg.values[window]
            valid = np.isfinite(scalp)
            shifted, shifted_valid = shifted_leads(scalp, valid)
            for arm, values, usable, kwargs in (
                ("eeg", scalp, valid, {}),
                ("eeg_car", scalp, valid, {"remove_common": True}),
                ("eeg_channel", scalp, valid, {"spatial": False}),
                ("eeg_shifted", shifted, shifted_valid, {}),
            ):
                evidence = cardiac_transient.eeg_transient_rate_evidence(values, rate, valid=usable, **kwargs)
                windows[arm].append((evidence, central))
    if record.optical is not None:
        raw = record.optical
        rate = raw.sample_rate_hz
        for window, central in observations.record_windows(len(raw.values_v), rate):
            valid = raw.valid[window]
            absorbance = observations._log_optical(raw.values_v[window], valid)
            original = cardiac_rate.cmx_optical_rate_evidence(absorbance, rate, valid=valid)
            harmonic = cardiac_transient.optical_harmonic_rate_evidence(
                original, rate, absorbance=absorbance, valid=valid,
            )
            windows["optical"].append((harmonic, central))
    return {
        (support, arm): observations._summarize(
            [item for item, central in windows[arm] if support == "full" or central], support,
            record.source_errors.get("optical" if arm == "optical" else "eeg"),
        )
        for support in observations.SUPPORTS for arm in MODALITIES
    }


def prepare_record(project, row):
    number, subject, session, task, split = row
    with threadpool_limits(limits=1):
        source = observations.load_cmx_cardiac_observations(project, subject, session, task, split=split)
        evidence = native_window_evidence(source)
    return number, source.source_manifest_sha256, evidence, source.source_errors


def assemble(results, plan, source_sha):
    arrays = {"bpm_grid": cardiac_rate.BPM_GRID}
    parts = {(support, arm): [] for support in observations.SUPPORTS for arm in MODALITIES}
    source_errors = {}
    for (number, observed_sha, values, errors), row in zip(results, plan, strict=True):
        if number != row[0] or observed_sha != source_sha or values.keys() != parts.keys():
            raise ValueError("CMx transient feature records do not match the commissioned parent row sequence")
        if errors:
            source_errors[str(number)] = errors
        for key, value in values.items():
            parts[key].append(value)

    counts = {}
    for (support, arm), rows in parts.items():
        prefix = f"{support}_{arm}"
        for field in FIELDS:
            values = [getattr(row.evidence, field) if field != "physical_bpm" else row.physical_bpm for row in rows]
            arrays[f"{prefix}_{field}"] = np.asarray(values, dtype=bool if field == "available" else np.float32)
        counts[prefix] = {field: [getattr(row, field) for row in rows]
                          for field in ("planned_windows", "available_windows", "status")}
    return arrays, counts, source_errors


def run(project, workers, pilot):
    plan, identity = read_parent_plan(project)
    out = project / OUT
    if pilot:
        plan = [row for row in plan if row[1:] == PILOT]
        if len(plan) != 1:
            raise ValueError("CMx transient pilot requires the single approved parent technical record")
        out = out / "pilot"
    rows = [row[0] for row in plan]
    with owner_lock(out, name="preparation"):
        receipt_path = out / "prepared_receipt.json"
        output_path = out / OUTPUT
        if receipt_path.exists():
            prior = json.loads(receipt_path.read_text())
            if (prior["status"] != "completed" or prior["identity"] != identity or prior["record_rows"] != rows
                    or prior["files"] != {OUTPUT: file_sha256(output_path)}):
                raise ValueError("retained CMx transient preparation and current identity differ")
            return
        work = partial(prepare_record, project)
        source_sha = identity["context_manifest_sha256"]
        if workers == 1 or pilot:
            arrays, counts, errors = assemble(map(work, plan), plan, source_sha)
        else:
            with ProcessPoolExecutor(min(workers, len(plan))) as executor:
                arrays, counts, errors = assemble(executor.map(work, plan, chunksize=1), plan, source_sha)
        save_npz_atomic(output_path, **arrays)
        atomic_json(receipt_path, dict(
            experiment_id="TK-OPEN-CMX-CARDIAC-TRANSIENT-v1", status="completed", identity=identity,
            files={OUTPUT: file_sha256(output_path)}, records=len(plan), record_rows=rows, technical_only=pilot,
            supports=list(observations.SUPPORTS), modalities=list(MODALITIES), eeg_shift_seed=EEG_SHIFT_SEED,
            score_names=list(cardiac_rate.SCORE_NAMES), quality_names=list(cardiac_rate.QUALITY_NAMES),
            window_support=counts, source_load_errors=errors,
        ))
        print(f"saved {len(plan)} CMx transient feature rows to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare",))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--pilot", action="store_true", help="use only the approved sub-001 technical record")
    args = parser.parse_args()
    run(ROOT, args.workers, args.pilot)


if __name__ == "__main__":
    main()
