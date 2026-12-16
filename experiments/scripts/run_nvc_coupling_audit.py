"""Wu 2026 NVC audit Stage 0: synthetic verification or metadata-only discovery."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import nvc_coupling as nvc
from src.data.clean_physiology_cache import (
    DEFAULT_CLEAN_CACHE_ROOT, join_key, require_current_cache_manifest,
)
from src.data.downstream_input_cache import DEFAULT_DOWNSTREAM_CACHE_ROOT, SCHEMA_V2
from src.data.registry import list_raw_datasets
from src.data.window_exclusions import VERSION as QC_VERSION

CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/nvc_coupling_audit_v1.yaml"
RUNS = Path("experiments/runs/physiology_semantic_tokenizer")
DATASETS = ("eeg_fnirs_single_trial", "simultaneous_eeg_nirs", "visual_cognitive_motivation", "refed")
SOURCES = dict(measurement=DEFAULT_CLEAN_CACHE_ROOT, downstream=DEFAULT_DOWNSTREAM_CACHE_ROOT,
               exclusions=f"src/data/assets/{QC_VERSION}.csv")


def load_contract(path: Path) -> dict:
    """Validate the versioned Stage 0 scope and required scientific design before discovery."""
    cfg = yaml.safe_load(path.read_text())
    try:
        data, wu, model, bench = (cfg[k] for k in ("data", "wu_2026", "stage_2", "synthetic"))
        lags = wu["temporal_lag_handling"]
        items = model["checkpoints"]
        paths = [Path(item["path"]) for item in items]
        families = Counter(item["kind"] for item in items)
        expected = Counter(masked_span=3, all_channel_span=2, aligned_eeg=1, aligned_hb=1)
        checks = {
            "version": cfg["experiment_id"] == "nvc_coupling_audit_v1" and cfg["schema_version"] == 1,
            "output": Path(cfg["output_namespace"]) == RUNS / "nvc_coupling_audit/v1",
            "scope": cfg["protected_data_access"] is False and data["partitions"] == ["train", "validation"]
                     and data["group_by"] == "subject",
            "data": all(data[k] == v for k, v in SOURCES.items()) and sorted(data["datasets"]) == sorted(DATASETS)
                    and all(data["strata"][k] for k in ("event_locked", "DSR", "REFED")),
            "Wu frameworks": len(set(wu["frameworks"])) == 5,
            "signal": wu["signal_domain"]["fs_hz"] == 10 and wu["signal_domain"]["hb"] == ["HbO", "HbR", "opposite", "common"]
                      and wu["signal_domain"]["hb_bandpass_hz"] == [0.01, 0.2] and wu["signal_domain"]["hb_processing"] == "v5/none",
            "features": wu["feature_extraction"]["bands_hz"] == dict(delta=[1, 4], theta=[4, 8], alpha=[8, 13],
                                                                      beta=[13, 30], gamma=[30, 45])
                        and bool(wu["feature_extraction"]["event_locked"]),
            "metrics/lags": len(wu["coupling_metric"]) >= 4 and lags["range_s"] == [-8, 12] and lags["step_s"] in (.5, .1),
            "confounds": wu["confounds"]["short_separation_available"] is False and
                         set(wu["confounds"]["mandatory"]) == {"common_mode", "same_subject_same_condition_donor_trial_swap"},
            "measured designs": all(cfg["stage_1"][name][field] for name, fields in {
                "M1_lagged_xcorr": ("design", "scores"),
                "M2_eeg_informed_hrf_fir": ("models", "fir_lag_range_s", "evaluation"),
                "M3_tcca": ("design", "evaluation"),
                "M4_network_correspondence": ("design", "evaluation"),
                "heterogeneity": ("strata", "multiplicity"),
            }.items() for field in fields) and cfg["stage_1"]["heterogeneity"]["inference_unit"] == "subject",
            "continuous duration": cfg["stage_1"]["M5_continuous_extensions"]["PAC_TE_min_s"] >= 300
                            and cfg["stage_1"]["M5_continuous_extensions"]["wavelet_phase_min_s"] >= 1200
                            and cfg["stage_1"]["M5_continuous_extensions"]["contiguous_only"] is True,
            "model designs": all(model[k] for k in ("modality_isolation", "P1_decoded_preservation",
                                   "P2_token_latent_coupling", "P3_masked_context_increment"))
                              and set(model["P4_novel_pattern_falsification"]["gates"]) == {
                                  "univariate_raw_increment", "donor_AR_common_EOG_controls",
                                  "held_subject_replication", "physiological_attribution"},
            "checkpoints": families == expected and len(set(paths)) == 7
                           and all(p.is_relative_to(RUNS) and ".." not in p.parts for p in paths)
                           and all(model["checkpoint_schemas"][k] for k in families),
            "endpoints": all(cfg["endpoints"][k] for k in ("primary", "secondary", "diagnostic"))
                         and bool(cfg["resources"]) and bool(cfg["stopping_rules"]),
            "synthetic design": type(bench["seed"]) is int and all(type(bench[k]) is int and bench[k] >= 2
                                 for k in ("n_subjects", "n_trials", "n_perms"))
                                 and bench["fs_hz"] == 10 and bench["duration_s"] > 12
                                 and 0 < bench["true_lag_s"] < 12 and bench["coupling_sign"] in (-1, 1)
                                 and bench["systemic_common_mode_amp"] > 0 and 0 < bench["alpha"] <= 0.05
                                 and 1/(1+bench["n_perms"]) <= bench["alpha"]
                                 and 0 < bench["lag_tolerance_s"] <= 1 and len(bench["fir_lags_s"]) > 0
                                 and len(bench["ar_lags_samples"]) > 0,
        }
        failed = [key for key, passed in checks.items() if not passed]
        if failed:
            raise ValueError("invalid contract fields: " + ", ".join(failed))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed Stage 0 contract: {exc}") from exc
    return cfg


def _readable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.R_OK) and path.stat().st_size > 0


def readiness_inventory(cfg: dict, root: Path = ROOT) -> dict:
    """Compare manifest identities with the full v2 migration population, metadata only."""
    data = cfg["data"]
    registered = {r.dataset_id for r in list_raw_datasets()}
    issues = []
    inventory = {d: dict(registered=d in registered) for d in data["datasets"]}
    for dataset, info in inventory.items():
        if not info["registered"]:
            issues.append(f"missing registry entry: {dataset}")

    def read_keys(source: str) -> set[str]:
        path = root / data[source] / "cache_manifest.json"
        try:
            manifest = json.loads(path.read_text())
            require_current_cache_manifest(manifest)
            version = (("measurement_cache_version", "physiology_semantic_clean_v6")
                       if source == "measurement" else ("downstream_input_schema", SCHEMA_V2))
            if (manifest.get(version[0]) != version[1] or manifest.get("execution") != "completed"
                    or manifest.get("processing_schema") != "physiology_measurement_alignment_v5"
                    or manifest.get("motion_method") != "none"):
                raise ValueError("incompatible or incomplete cache")
            rows = manifest["records"]
            keys = {join_key(r["dataset_id"], r["subject"], r["record_id"]) for r in rows}
            if len(keys) != len(rows) or len(rows) != manifest["record_count"]:
                raise ValueError("duplicate identities or inconsistent record count")
            return keys
        except (OSError, KeyError, TypeError, ValueError) as exc:
            issues.append(f"{path}: {exc}")
            return set()

    caches = {source: read_keys(source) for source in ("measurement", "downstream")}
    plan_path = root / data["downstream"] / "migration_plan.json"
    try:
        plan = json.loads(plan_path.read_text())
        planned = set(plan["source_record_keys"])
        parts = plan["subject_partitions"]
        if (plan["schema"] != SCHEMA_V2 or len(planned) != len(plan["source_record_keys"])
                or any(len(k.split("|")) != 3 or not all(k.split("|")) for k in planned)
                or {k.split("|")[0] for k in planned} != set(inventory) or set(parts) != set(inventory)):
            raise ValueError("invalid v2 record or subject denominator")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        issues.append(f"{plan_path}: {exc}")
        planned, parts = set(), {}

    def counts(keys: set[str], dataset: str, restrict: set[str] | None = None) -> dict:
        subjects = [s for d, s, _ in (k.split("|", 2) for k in keys)
                    if d == dataset and (restrict is None or s in restrict)]
        return dict(subjects=len(set(subjects)), records=len(subjects))

    for d, row in inventory.items():
        row["planned"] = counts(planned, d) if parts else None
        for source, keys in caches.items():
            row[source] = counts(keys, d)
        row["public_partitions"] = {}
        if d in parts:
            ds_parts = parts[d]
            if (set(ds_parts) != {"train", "validation", "test"}
                    or len(set().union(*ds_parts.values())) != sum(map(len, ds_parts.values()))
                    or set().union(*ds_parts.values()) != {k.split("|")[1] for k in planned if k.startswith(d+"|")}):
                issues.append(f"subject partition mismatch: {d}")
            for split in data["partitions"]:
                members = set(ds_parts.get(split, []))
                row["public_partitions"][split] = dict(planned=counts(planned, d, members),
                    **{s: counts(keys, d, members) for s, keys in caches.items()})
    differences = {}
    for source, keys in caches.items():
        if parts and keys != planned:
            differences[source] = dict(missing=sorted(planned - keys), unexpected=sorted(keys - planned))
            issues.append(f"{source}: {len(planned - keys)} missing / {len(keys - planned)} unexpected record keys")
    exclusions_ok = _readable(root / data["exclusions"])
    if not exclusions_ok:
        issues.append(data["exclusions"])
    checkpoints = []
    for spec in cfg["stage_2"]["checkpoints"]:
        ok = _readable(root / spec["path"])
        checkpoints.append(dict(**spec, readable=ok, expected_schema=cfg["stage_2"]["checkpoint_schemas"][spec["kind"]]))
        if not ok:
            issues.append(spec["path"])
    return dict(experiment_id=cfg["experiment_id"], mode="dry-run", metadata_ready=not issues,
                denominator_source=str(plan_path.relative_to(root)), datasets=inventory,
                caches={s: data[s] for s in caches}, exclusions_readable=exclusions_ok,
                checkpoints=checkpoints, checkpoint_payloads_inspected=False, record_differences=differences,
                missing_or_invalid=issues)


def synthetic_verification(cfg: dict) -> dict:
    """Evaluate all Stage 0 estimators on the resolved positive and negative controls."""
    b = cfg["synthetic"]
    keys = ("seed", "n_subjects", "n_trials", "fs_hz", "duration_s", "true_lag_s",
            "coupling_sign", "systemic_common_mode_amp")
    panel = nvc.generate_synthetic_nvc_panel(**{k: b[k] for k in keys})
    fs, perms, seed = b["fs_hz"], b["n_perms"], b["seed"]
    groups = panel["groups"]
    lags = cfg["wu_2026"]["temporal_lag_handling"]

    def profile(x, y):
        return nvc.compute_lagged_xcorr(x, y, fs, *lags["range_s"], lags["step_s"])

    def fir(x, y):
        return nvc.evaluate_eeg_informed_fir_ridge(x, y, fs, b["fir_lags_s"], b["ar_lags_samples"],
                                                  groups, seed, perms)

    def score_arm(x, hb):
        opp, common = nvc.decompose_hb_color_axes(hb[..., 0], hb[..., 1])
        # The declared univariate benchmark uses the first matched site.
        xx, yy = x[..., 0], opp[..., 0]
        p = profile(xx, yy)
        eeg_conn = np.corrcoef(x.reshape(-1, x.shape[-1]).T)
        hb_conn = np.corrcoef(opp.reshape(-1, opp.shape[-1]).T)
        cc = nvc.evaluate_tcca(x[:, :, :3], opp[:, :, :3], np.rint(np.array(b["fir_lags_s"]) * fs).astype(int),
                               groups=groups, rng=seed, n_perms=perms)
        subject_peaks = {s: profile(xx[groups == s], yy[groups == s])["peak_signed_r"] for s in np.unique(groups)}
        return dict(opposite_profile=p, common_profile=profile(xx, common[..., 0]),
                    fir=fir(xx, yy), tcca=cc,
                    network=nvc.compute_network_correspondence(eeg_conn, hb_conn, seed, n_perms=perms),
                    subject_summary=nvc.summarize_within_vs_between_subject(groups, xx.std(1), yy.std(1), subject_peaks))

    x, hb = panel["coupled_eeg"], panel["coupled_hb"]
    coupled = score_arm(x, hb)
    null = score_arm(*panel["uncoupled_null"])
    raw = coupled["opposite_profile"]
    opp, com = nvc.decompose_hb_color_axes(hb[..., 0], hb[..., 1])
    dx, dh = panel["degraded_decoded"]
    d_opp, d_com = nvc.decompose_hb_color_axes(dh[..., 0], dh[..., 1])
    intact = nvc.compute_nvc_preservation_metrics(raw, profile(x[..., 0], opp[..., 0]))
    degraded = nvc.compute_nvc_preservation_metrics(raw, profile(dx[..., 0], d_opp[..., 0]))
    degraded_common = nvc.compute_nvc_preservation_metrics(coupled["common_profile"], profile(dx[..., 0], d_com[..., 0]))
    # A phase-locked nuisance predictor is identical across donor trials. Even a
    # perfect timing match should have no paired advantage over matched donors.
    sys = panel["systemic"][..., 0]
    _, null_hb = panel["uncoupled_null"]
    null_opp, null_com = nvc.decompose_hb_color_axes(null_hb[..., 0], null_hb[..., 1])
    systemic = dict(common_r=profile(sys, null_com[..., 0])["zero_lag_r"],
                    opposite_peak_abs_r=profile(sys, null_opp[..., 0])["peak_abs_r"],
                    donor_control=fir(sys, null_com[..., 0]))
    # Fixed sign bins have independent modality vocabularies and require no fit.
    tokens = nvc.compute_lagged_discrete_mi((x[:, ::5, 0] > 0).astype(int), (opp[:, ::5, 0] > 0).astype(int),
                                            list(range(0, 25, 2)), seed, perms, groups=groups)
    evidence = dict(ar_gain=coupled["fir"]["delta_r2_vs_ar"], donor_gain=coupled["fir"]["delta_r2_vs_donor"])
    gates = nvc.evaluate_novel_pattern_gates(evidence, {k: 0. for k in evidence})
    alpha = b["alpha"]
    checks = dict(lag=abs(raw["peak_lag_s"] - b["true_lag_s"]) <= b["lag_tolerance_s"],
                  sign=np.sign(raw["peak_signed_r"]) == b["coupling_sign"],
                  paired_increment=min(evidence.values()) > 0 and coupled["fir"]["permutation_p"] <= alpha,
                  null_fir=null["fir"]["permutation_p"] > alpha,
                  tcca=coupled["tcca"]["permutation_p"] <= alpha and null["tcca"]["permutation_p"] > alpha,
                  network=coupled["network"]["permutation_p"] <= alpha and null["network"]["permutation_p"] > alpha,
                  systemic=systemic["common_r"] > .9 and systemic["opposite_peak_abs_r"] < .2
                           and abs(systemic["donor_control"]["delta_r2_vs_donor"]) < 1e-10
                           and systemic["donor_control"]["permutation_p"] > alpha,
                  degradation=degraded["amplitude_attenuation_ratio"] < .8 * intact["amplitude_attenuation_ratio"]
                              and degraded["profile_pearson"] < intact["profile_pearson"],
                  discrete_mi=tokens["permutation_p"] <= alpha, incomplete_gates_fail=not gates["passed"])
    return dict(experiment_id=cfg["experiment_id"], mode="synthetic", design=b, checks=checks,
                passed=all(checks.values()), coupled=coupled, uncoupled_null=null, systemic=systemic,
                preservation=dict(intact=intact, degraded=degraded, degraded_common=degraded_common),
                token_mi=tokens, novel_pattern=gates)


def _json_value(obj):
    """Keep undefined scientific statistics visible as JSON null."""
    if isinstance(obj, dict):
        return {key: _json_value(value) for key, value in obj.items()}
    if isinstance(obj, (np.ndarray, np.generic)):
        return _json_value(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_json_value(value) for value in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Measured modes require a later Evidence Ladder stage.")
    parser.add_argument("--mode", required=True, choices=("synthetic", "dry-run"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    cfg = load_contract(args.config)
    if args.mode == "synthetic":
        with threadpool_limits(limits=1, user_api="blas"):
            result = synthetic_verification(cfg)
        filename, success = "synthetic_verification.json", result["passed"]
    else:
        result = readiness_inventory(cfg)
        filename, success = "readiness_inventory.json", result["metadata_ready"]
    out = args.output_dir or ROOT / cfg["output_namespace"]
    out.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(_json_value(result), indent=2, allow_nan=False)
    with NamedTemporaryFile(mode="w", dir=out, delete=False) as tmp:
        tmp.write(payload + "\n")
    os.replace(tmp.name, out / filename)
    print(payload if args.mode == "dry-run" else json.dumps(_json_value(result["checks"])))
    print(out / filename)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
