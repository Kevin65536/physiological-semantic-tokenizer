"""Compare one receipted vendor LABNIRS training record to native MIND BIDS."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from run_dual_component_tokenizer import owner_lock
from src.data import mind_mi2d as fit_source
from src.data.mind_optical_audit import (
    LABNIRS_REFERENCE_DOI, VendorOptical, color_agreement, read_labnirs_export, read_published_hb,
    vendor_clock_agreement,
)
from src.data.registry import get_dataset_registration
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_mind_optical_audit_v5_1.yaml"
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind/optical_audit_v5_1"
RECEIPT = "mind_mi2d_sciencedb_v4_vendor_optical_pilot_v1"
BASE = "MIND_BIDS/sourcedata/sub-01/nirs/sub-01_task-mi2d_run-01"


def verified_scope():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (
        cfg["experiment_id"] != "TK-OPEN-MIND-OPTICAL-AUDIT-v5.1" or ROOT / cfg["output"] != OUT
        or cfg["scope"] != dict(split="train", subject="sub-01", run="run-01", use="academic_noncommercial")
        or cfg["source_contract"] != "open_mind_source_supplements_v5.yaml"
        or cfg["paired_primary"] != "source_pilot.json" or cfg["optical_receipt"] != "source_vendor_optical_pilot.json"
        or tuple(cfg["wavelengths_nm"]) != fit_source.WAVELENGTHS
    ):
        raise ValueError("MIND optical wiring check is versioned on one training record")
    root = (ROOT / get_dataset_registration(fit_source.DATASET).default_root).resolve()
    primary = root / cfg["paired_primary"]
    pilot = json.loads(primary.read_text())
    verification = root / cfg["optical_receipt"]
    proof = json.loads(verification.read_text())
    if (
        proof["status"] != "completed" or proof["schema"] != RECEIPT or proof["dataset_id"] != fit_source.DATASET
        or proof["release"] != pilot["release"] or proof["primary_pilot_manifest_sha256"] != file_sha256(primary)
        or proof["record"] != {k: v for k, v in cfg["scope"].items() if k != "use"}
        or proof["source_contract_sha256"] != file_sha256(CONFIG.with_name(cfg["source_contract"]))
    ):
        raise ValueError("MIND vendor measurement receipt source or trained identity changed")
    paths = {"vendor_optical_txt": BASE + ".TXT", "vendor_optical_csv": BASE + ".csv"}
    signed = {a["role"]: a for a in proof["assets"]}
    if len(proof["assets"]) != len(paths) or signed.keys() != paths.keys():
        raise ValueError("MIND vendor source contains a different set of authorized members")
    for role, relative in paths.items():
        asset = signed[role]
        if asset["path"] != relative or asset["modality"] != "nirs" or any(asset[k] != v for k, v in proof["record"].items()):
            raise ValueError("MIND vendor exact member identity changed")
        path = root / relative
        if path.resolve() != path or not path.is_file() or path.stat().st_size != asset["bytes"] or file_sha256(path) != asset["sha256"]:
            raise ValueError("MIND vendor exact member changed from the verified source receipt")
        paths[role] = path
    return paths, dict(source_receipt_sha256=file_sha256(verification), primary_receipt_sha256=file_sha256(primary),
                       config_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(__file__),
                       release=proof["release"], labnirs_reference_doi=LABNIRS_REFERENCE_DOI)


def main():
    with owner_lock(OUT):
        paths, identity = verified_scope()
        if (OUT / "summary.json").exists():
            retained = json.loads((OUT / "summary.json").read_text())
            if retained["identity"] != identity:
                raise ValueError("use a new output version to audit differing source bytes")
            return
        primary, assets, _ = fit_source._verified_paths(ROOT, "sub-01", "run-01", "train", pilot=True)
        published_signal = primary["nirs", "signal"]
        if file_sha256(published_signal) != assets["nirs", "signal"]["sha256"]:
            raise ValueError("MIND published NIRS bytes differ from the exact primary receipt")
        plan = fit_source._nirs_plan(primary["nirs", "channels"])
        _, pairs, _, _, declarations = plan
        published = read_published_hb(published_signal, pairs, declarations["sampling_rate_hz"])
        source = read_labnirs_export(paths["vendor_optical_txt"])
        column_ids = declarations["channel_numbers"]
        order = np.asarray(column_ids) - 1
        vendor = VendorOptical(source.timestamps_s, source.absorbance[:, order],
                               source.hemoglobin[:, order], source.total_hemoglobin[:, order],
                               tuple(source.hardware_pair_ids[i] for i in order))
        alignment, direct = vendor_clock_agreement(vendor, published)
        contrasts = pd.DataFrame([*direct, *color_agreement(vendor.absorbance, vendor.hemoglobin)])
        statistics = contrasts.groupby(["transform", "color"], as_index=False).agg(
            pairs=("pair", "size"), minimum_r=("correlation", "min"), median_r=("correlation", "median"),
            mean_native_nmse=("centered_nmse_native_numbers", "mean"), vendor_slope_median=("vendor_slope_per_index", "median"),
            index_over_vendor_SD_median=("index_over_vendor_SD", "median"),
        )
        total_residual = vendor.hemoglobin.sum(axis=-1) - vendor.total_hemoglobin
        result = dict(status="completed", identity=identity, alignment=alignment,
                      support=dict(pairs=vendor.absorbance.shape[1], vendor_samples=len(vendor.absorbance),
                                   published_processed_columns=published.values.shape[1] * published.values.shape[2],
                                   declared_hdf5_wavelength_tags_nm=published.declared_wavelength_tags_nm,
                                   optical_colors_have_explicit_hdf5_unit=any(v is not None for v in published.data_unit_fields),
                                   sidecar_wavelength_claim_distinct_from_hdf5_colors=True),
                      centered_vendor_comparison=statistics.to_dict("records"),
                      vendor_sum_max_abs_delta=float(np.nanmax(np.abs(total_residual))),
                      units=dict(absorbance="vendor signed absorbance", vendor_numbers="unverified absolute scale",
                                 projected_output=fit_source.HB_UNIT))
        statistics.to_csv(OUT / "aggregate.csv", index=False)
        temporary = OUT / "summary.pending"
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(OUT / "summary.json")
        print(statistics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
