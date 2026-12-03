"""Prepare declared hard-trial ERP features from previously retained v8 source ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data import visuomotor_evoked as native
from src.utils.io import file_sha256, save_npz_atomic


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_visuomotor_evoked_v1.yaml"
CONFIG_SHA = "af17c967b520111533880be92a937922b041362b17a486831fe252a068b9a65c"
PLANNED = 22 * 2 * 129


def load_contract():
    if file_sha256(CONFIG) != CONFIG_SHA:
        raise ValueError("v9 frozen ERP definition changed")
    cfg = yaml.safe_load(CONFIG.read_text())
    fields = [("posterior_pairs", native.POSTERIOR), ("frontal_pairs", native.FRONTAL),
              ("central_pairs", native.CENTRAL), ("primary_response_bins_s", native.RESPONSE),
              ("precontrol_bins_s", native.PRE_RESPONSE)]
    for name, expected in fields:
        if tuple(map(tuple, cfg["eeg"][name])) != expected:
            raise ValueError(f"v9 geometry or window mismatch at {name}")
    for name, expected in (("primary_baseline_s", native.BASELINE), ("precontrol_baseline_s", native.PRE_BASELINE)):
        if tuple(cfg["eeg"][name]) != expected:
            raise ValueError(f"v9 baseline timing differs at {name}")
    return cfg


def write_csv(path, table):
    temp = path.with_suffix(".pending")
    table.to_csv(temp, index=False)
    temp.replace(path)


def one_subject(panel, subject):
    events, labels, context, paths = native.participant_events(panel, subject)
    record = panel.records_by_subject[f"sub{subject}"]
    results, traces = [], []
    for block, rows in events.groupby("block", sort=True):
        container = native.retained_range(panel, record, block, paths["dpa"])
        for event in rows.itertuples():
            arms, trace, status = native.erp_trial(container, event.display_sample)
            if event.event_status != "paired":
                status = dict.fromkeys(status, event.event_status)
            results.append((arms, status))
            traces.append(trace)
    features = {name: np.stack([item[0][name] for item in results]) for name in native.REGIONS}
    for name in features:
        events[f"{name}_status"] = [item[1][name] for item in results]
        events[f"{name}_available"] = events[f"{name}_status"].eq("supported")
        if not np.array_equal(events[f"{name}_available"], np.isfinite(features[name]).all(axis=1)):
            raise ValueError("ERP numeric support differs from the source support ledger")
    print(f"v9 native {len(events)} planned / {events.posterior_available.sum()} ERP and "
          f"{events.pre_available.sum()} pre-control windows", flush=True)
    return events, labels, context, features, np.stack(traces)


def design_names(arm):
    bins = native.PRE_RESPONSE if arm == "pre" else native.RESPONSE
    return tuple(f"{left}_minus_{right}_{int(round(a * 1000))}_{int(round(b * 1000))}_ms_uv"
                 for left, right in native.REGIONS[arm] for a, b in bins)


def prepare(cfg, out, workers):
    past = cfg["predecessors"]
    identity = dict(config_sha256=CONFIG_SHA, inherited_prepared_sha256=past["preparation_sha256"],
                    inherited_display_audit_sha256=past["stimulus_timing_summary_sha256"],
                    prepare_sha256=file_sha256(Path(__file__)), native_adapter_sha256=file_sha256(Path(native.__file__)))
    receipt_path = out / "prepared_receipt.json"
    if receipt_path.is_file():
        old = json.loads(receipt_path.read_text())
        if (any(old[k] != v for k, v in identity.items())
                or any(file_sha256(out / f) != digest for f, digest in old["files"].items())):
            raise ValueError("previous complete ERP preparation differs from its receipt")
        print("Verified existing completed ERP preparation", flush=True)
        return
    panel = native.open_retained_panel(ROOT, prepared_sha=past["preparation_sha256"],
                                       audit_sha=past["stimulus_timing_summary_sha256"])
    with ThreadPoolExecutor(workers) as pool:
        values = list(pool.map(lambda person: one_subject(panel, person), panel.people))
    events, labels, context = (pd.concat([row[i] for row in values], ignore_index=True) for i in range(3))
    keys = ["trial_row", "subject", "split", "block", "trial"]
    if (len(events) != PLANNED or len(context) != 22 * 2 * 43 or not events[keys].equals(labels[keys])
            or events.trial_row.duplicated().any() or not events.trial_row.is_monotonic_increasing
            or not events.trial.between(44, 172).all() or not context.trial.between(1, 43).all()):
        raise ValueError("ERP design or direction reference changed the planned ledger")
    arrays = {name: np.concatenate([result[3][name] for result in values]) for name in native.REGIONS}
    for port in list(arrays):
        arrays[f"{port}_names"] = np.asarray(design_names(port))
        arrays[f"{port}_available"] = events[f"{port}_available"].to_numpy()
    arrays["trial_row"] = events.trial_row.to_numpy()
    save_npz_atomic(out / "erp_features_local.npz", **arrays)
    trace = np.concatenate([result[4] for result in values])
    save_npz_atomic(out / "posterior_traces_local.npz", trial_row=events.trial_row.to_numpy(), trace_uv=trace,
                    ms=np.arange(80, 170, 2), physical_pairs=np.asarray(native.POSTERIOR))
    write_csv(out / "events_local.csv", events)
    write_csv(out / "labels_local.csv", labels)
    write_csv(out / "event_context_local.csv", context)
    names = ("events_local.csv", "labels_local.csv", "event_context_local.csv",
             "erp_features_local.npz", "posterior_traces_local.npz")
    common = np.logical_and.reduce([events[f"{arm}_available"].to_numpy() for arm in native.REGIONS])
    report = dict(identity, status="completed", experiment_id=cfg["experiment_id"],
                  files={name: file_sha256(out / name) for name in names},
                  people=len(panel.people), planned_trials=len(events), easy_context_marker_rows=len(context),
                  common_trials=int(common.sum()), columns={arm: list(design_names(arm)) for arm in native.REGIONS},
                  plan_by_split=events.split.value_counts().to_dict(),
                  event_status=events.event_status.value_counts().to_dict(),
                  arm_status={arm: events[f"{arm}_status"].value_counts().to_dict() for arm in native.REGIONS},
                  common_by_split=events.assign(common=common).groupby("split").common.sum().astype(int).to_dict())
    atomic_json(receipt_path, report)
    print(f"Verified {len(events)} planned hard trials, shared complete arms {sum(common)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, choices=(2, 3, 4, 6, 8), default=4)
    args = parser.parse_args()
    cfg = load_contract()
    if args.dry_run:
        values, trace, status = native.erp_trial(None, None)
        assert trace.shape == (3, 45) and all(a.shape == (9,) for a in values.values())
        assert all(np.isnan(a).all() for a in values.values()) and all(s != "supported" for s in status.values())
        print(f"{cfg['experiment_id']}: four x 9 features, empty source support fails closed; no source opened")
        return
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    with owner_lock(out, name="erp_prepare"):
        prepare(cfg, out, args.workers)


if __name__ == "__main__":
    main()
