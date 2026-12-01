"""Fit and replay frozen prestimulus EEG/optical latency models on prepared trials."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.foundation import visuomotor_latency as model
from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_visuomotor_latency_v1.yaml"
CONTRACT_SHA = "49ba0f5a40ef3a411f29c4e5535925addc770cf736dd3a9e83902c31e1cf410d"
LAYOUT_V11_CONTRACT = CONTRACT.with_name("open_visuomotor_latency_v1_1.yaml")
LAYOUT_V11_SHA = "20727f0b01c58d001df5913af98ecf1aab4327253e9b4088dbe404b9700bd504"
EXPECTED_GRID = [(f"sub{i}", "train" if i % 2 else "assessment", b, j)
                 for i in range(1, 25) for b in (2, 5) for j in range(1, 173)]
SEED = 2602
PHASE_TOLERANCE = .15
SUBSTITUTE = ("eeg", "optical", "both")


def read_prepared(out, contract_sha):
    if contract_sha not in (CONTRACT_SHA, LAYOUT_V11_SHA):
        raise ValueError("Trial preparation must match a frozen visuomotor layout contract")
    path = out / "prepared_receipt.json"
    receipt = json.loads(path.read_text())
    scope = out
    if contract_sha == LAYOUT_V11_SHA:
        scope = out.with_name("visuomotor_latency_v1")
        inherited = dict(inherited_contract_sha256=CONTRACT_SHA,
                         experiment_id="TK-OPEN-VISUOMOTOR-LATENCY-v1.1",
                         original_source_admission_sha256=file_sha256(scope / "source_admission_public.json"),
                         source_headers_sha256=file_sha256(scope / "source_headers.json"),
                         pilot_layout_sha256=file_sha256(scope / "layout_pilot/layout_pilot_summary.json"),
                         transport_contract_sha256=file_sha256(CONTRACT.with_name("open_visuomotor_eeg_transport_v1.yaml")))
        if any(receipt[key] != identity for key, identity in inherited.items()):
            raise ValueError("Visuomotor preparation does not retain the original source lineage")
    names = ("prepared.npz", "trials_local.csv", "targets_local.csv", "records_local.csv", "source_manifest_local.json")
    if (receipt["status"] != "completed" or receipt["contract_sha256"] != contract_sha
            or receipt["foundation_sha256"] != file_sha256(model.__file__)
            or receipt["source_inventory_sha256"] != file_sha256(scope / "source_inventory.json")
            or any(file_sha256(out / name) != receipt["files"][name] for name in names)):
        raise ValueError("Fitting inputs differ from the completed trial preparation receipt")
    meta = pd.read_csv(out / "trials_local.csv")
    if (not np.array_equal(meta.trial_row, np.arange(len(EXPECTED_GRID)))
            or list(meta[["subject", "split", "block", "trial"]].itertuples(index=False, name=None)) != EXPECTED_GRID):
        raise ValueError("Trial observations differ from the exact previously registered opportunity grid")
    with np.load(out / "prepared.npz", allow_pickle=False) as pack:
        fields = tuple(pack[name] for name in ("baseline", "eeg", "optical"))
        available = tuple(pack[name] for name in ("eeg_available", "optical_available"))
        definitions = {name: pack[name].tolist() for name in ("baseline_names", "eeg_names", "optical_names")}
        if not np.array_equal(pack["trial_row"], meta.trial_row):
            raise ValueError("Features differ from the verified trial ordering")
    if (any(x.ndim != 2 or len(x) != len(meta) for x in fields)
            or any(n.shape != (len(meta),) or n.dtype.kind != "b" for n in available)
            or tuple(x.shape[1] for x in fields) != tuple(len(x) for x in definitions.values())
            or fields[1].shape[1] != 12 or fields[2].shape[1] != 8
            or any(not np.isfinite(x[use]).all() for x, use in zip(fields[1:], available, strict=True))):
        raise ValueError("Available trials require their complete declared native features")
    return meta, fields, available, definitions, file_sha256(path)


def calculate_donors(meta, offered):
    """Rank physical donor opportunities using only visible membership and clocks."""
    same = np.full(len(meta), -1, dtype=int)
    other = same.copy()
    ids = meta.subject.to_numpy()
    order = meta.trial.to_numpy()
    phase = meta.phase.to_numpy(dtype=float)
    soa = meta.soa_s.to_numpy(dtype=float)
    clocks = meta[["eeg_start_s", "eeg_end_s", "optical_start_s", "optical_end_s"]].to_numpy(dtype=float)
    offered = np.asarray(offered, dtype=bool)
    if (offered.shape != (len(meta),) or not np.isfinite(clocks[offered]).all()
            or np.any(clocks[offered][:, (1, 3)] <= clocks[offered][:, (0, 2)])):
        raise ValueError("The donor plan needs both declared physical intervals for every offered trial")
    condition = meta.loc[offered].groupby(["split", "block", "difficulty", "target_tag"], sort=True)
    for _, group in condition:
        candidates = group.index.to_numpy(dtype=int)
        for i in candidates:
            distance = np.abs(phase[candidates] - phase[i])
            close = np.isfinite(distance) & (distance <= PHASE_TOLERANCE)
            elapsed = np.abs(soa[candidates] - soa[i])
            ranking = np.lexsort((candidates, np.nan_to_num(elapsed, nan=np.inf), distance))
            for j in candidates[ranking][close[ranking]]:
                if j == i:
                    continue
                if ids[j] != ids[i]:
                    if other[i] < 0:
                        other[i] = j
                elif same[i] < 0 and abs(order[i] - order[j]) >= 2:
                    separated = [(clocks[j, k + 1] < clocks[i, k]) or (clocks[i, k + 1] < clocks[j, k])
                                 for k in (0, 2)]
                    if all(separated):
                        same[i] = j
                if same[i] >= 0 and other[i] >= 0:
                    break
    return {"within_person": same, "other_person": other}


def read_targets(path, meta, split):
    """Expose only the requested partition's latency values."""
    selected = set(meta.index[meta.split.eq(split)])
    seen = set()
    target = np.full(len(meta), np.nan)
    available = np.zeros(len(meta), dtype=bool)
    status = np.full(len(meta), "other_partition", dtype=object)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            j = int(row["trial_row"])
            if j not in selected:
                continue
            identifying = row["subject"], row["split"], int(row["block"]), int(row["trial"])
            if j in seen or identifying != EXPECTED_GRID[j]:
                raise ValueError("Latency reference order, identity or partition changed")
            seen.add(j)
            reason = row["target_status"]
            raw = float(row["rt1_s"]) if row["rt1_s"] else np.nan
            flag = row["response_valid"].lower()
            if flag not in {"1", "0", "true", "false"}:
                raise ValueError("Outcome needs an explicit original response-valid flag")
            accepted = flag in {"1", "true"} and np.isfinite(raw) and 0 < raw <= model.RT_UPPER_BOUND_S
            target[j] = raw if accepted else np.nan
            available[j] = accepted
            status[j] = reason if reason else ("supported" if accepted else "invalid_rt1")
    if seen != selected:
        raise ValueError("The reference receipt does not retain every planned trial of this partition")
    return target, available, status


def write_identity(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Retained fit or replay identity differs at {path.name}")
    else:
        atomic_json(path, value)


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): serial(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(item) for item in value]
    return value


def restore(saved):
    def scale(value):
        return None if value is None else model.FoldScale(*(np.asarray(value[key]) for key in ("fill", "mean", "scale")))
    parts = dict(saved)
    for key in ("task_scale", "eeg_scale", "optical_scale", "extra_scale"):
        parts[key] = scale(parts[key])
    for key in ("eeg_axes", "optical_axes", "coefficients"):
        if parts[key] is not None:
            parts[key] = np.asarray(parts[key])
    return model.LatencyReadout(**parts)


def source_fit(out, meta, fields, offered, identity, feature_names):
    target, valid, labels = read_targets(out / "targets_local.csv", meta, "train")
    train = meta.split.eq("train").to_numpy() & offered & valid
    people, blocks = meta.subject.to_numpy()[train], meta.block.to_numpy()[train]
    frozen = dict(prepared_receipt_sha256=identity,
                  donor_plan_sha256=file_sha256(out / "donors_before_outcomes_local.json"),
                  features=feature_names, source_trials=int(train.sum()), source_people=len(set(people)),
                  source_trial_rows=np.flatnonzero(train).tolist(), source_admitted_outcomes=int(valid.sum()),
                  source_outcomes={str(k): int(v) for k, v in pd.Series(labels[meta.split.eq("train")]).value_counts().items()},
                  source_model_code_sha256=file_sha256(model.__file__))
    if frozen["source_people"] < 3:
        return dict(frozen, status="insufficient_source_people_for_three_folds")
    models = {}
    for arm in model.MODELS:
        result = model.fit_latency_readout(*(x[train] for x in fields), target[train], people, arm=arm, blocks=blocks, seed=SEED)
        models[arm] = serial(asdict(result))
        print(f"Frozen candidate {arm}, CV MAE {1e3 * min(result.cv_mae_s.values()):.2f} ms", flush=True)
    cv_scores = {name: min(x["cv_mae_s"].values()) for name, x in models.items()}
    selected_dual = min(("additive", "interaction"), key=lambda k: cv_scores[k])
    selected_single = min(("eeg", "optical"), key=lambda k: cv_scores[k])
    return dict(frozen, status="source_models_frozen", models=models,
                selected_dual=selected_dual, selected_single=selected_single)


def held_estimates(meta, fields, offered, donors, checkpoint):
    assess = np.flatnonzero(offered & meta.split.eq("assessment").to_numpy())
    estimates = pd.DataFrame(dict(trial_row=assess)).set_index("trial_row")
    mappings = {name: restore(fit["readout"]) for name, fit in checkpoint["models"].items()}
    for arm, curve in mappings.items():
        estimates[arm] = curve.predict(*(x[assess] for x in fields))
    primary = mappings[checkpoint["selected_dual"]]
    for source, donor in donors.items():
        use = assess[donor[assess] >= 0]
        substitute = donor[use]
        for arm in SUBSTITUTE:
            eeg = substitute if arm in ("eeg", "both") else use
            opt = substitute if arm in ("optical", "both") else use
            estimates.loc[use, f"{source}_{arm}"] = primary.predict(fields[0][use], fields[1][eeg], fields[2][opt])
        estimates.loc[use, f"{source}_donor_trial_row"] = substitute
    return estimates


def summarize_errors(errors, meta):
    values = pd.Series(errors, index=meta.index, dtype=float).dropna()
    if values.empty:
        return dict(trials=0, people=0, mean_ms=None, ci95_ms=None)
    keyed = meta.loc[values.index, ["subject", "block"]].assign(error=values)
    effects = keyed.groupby(["subject", "block"]).error.mean().groupby("subject").mean().to_numpy()
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(len(effects), size=(4000, len(effects)))
    interval = np.quantile(effects[sampled].mean(axis=1), [.025, .975])
    return dict(trials=len(values), people=len(effects), mean_ms=float(effects.mean()), ci95_ms=interval.tolist())


def measured_statistics(estimates, target, meta, selected_single, selected_dual):
    forecasts = estimates.reindex(meta.index)
    outcome = pd.Series(target, index=meta.index)
    scored = forecasts[selected_dual].notna() & outcome.notna()
    for arm in model.MODELS:
        scored &= forecasts[arm].notna()
    all_errors = forecasts.sub(outcome, axis=0).abs() * 1e3
    summary = {}
    panels = (("all", scored), ("block_2", scored & meta.block.eq(2)), ("block_5", scored & meta.block.eq(5)),
              ("difficulty_easy", scored & meta.difficulty.eq("easy")),
              ("difficulty_hard", scored & meta.difficulty.eq("hard")))
    for name, include in panels:
        observed = meta.loc[include]
        errors = all_errors.loc[include]
        response = outcome.loc[include] * 1e3
        within_cells = observed.assign(rt_ms=response).groupby(["subject", "block", "difficulty", "target_tag"]).rt_ms.std()
        summary[name] = dict(
            model_mae_ms={arm: summarize_errors(errors[arm], observed) for arm in model.MODELS},
            improvement_of_dual={arm: summarize_errors(errors[arm] - errors[selected_dual], observed)
                                 for arm in model.MODELS if arm != selected_dual},
            improvement_of_best_single=summarize_errors(errors["task_history"] - errors[selected_single], observed),
            rt_within_condition_sd_median_ms=float(within_cells.median()) if within_cells.notna().any() else None,
            substitutions={})
        for source in ("within_person", "other_person"):
            replays = {}
            for arm in SUBSTITUTE:
                key = f"{source}_{arm}"
                displaced = errors[key] if key in errors else pd.Series(np.nan, index=errors.index)
                match = displaced.notna()
                replays[arm] = dict(wrong=summarize_errors(displaced[match], observed.loc[match]),
                                    true=summarize_errors(errors.loc[match, selected_dual], observed.loc[match]),
                                    wrong_minus_true=summarize_errors(displaced[match] - errors.loc[match, selected_dual],
                                                                      observed.loc[match]))
            summary[name]["substitutions"][source] = replays
    return summary, scored, all_errors


def render_aggregate(out, stats, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    for key, row in stats["model_mae_ms"].items():
        if row["mean_ms"] is not None:
            limits = np.asarray(row["ci95_ms"])
            ax[0].barh(key.replace("_", " "), row["mean_ms"], xerr=np.abs(limits - row["mean_ms"])[:, None],
                       color="#246e60" if key == selected else "#3d6084")
    for population, controls in stats["substitutions"].items():
        for port, effect in controls.items():
            row = effect["wrong_minus_true"]
            if row["mean_ms"] is not None:
                limits = np.asarray(row["ci95_ms"])
                ax[1].errorbar(row["mean_ms"], f"{population.replace('_', ' ')} · {port}",
                               xerr=np.abs(limits - row["mean_ms"])[:, None], fmt="o")
    ax[0].set_xlabel("Person-averaged absolute error (ms)")
    ax[1].set_xlabel("Donor error minus original error (ms)")
    ax[1].axvline(0, color="0.45", linewidth=.8)
    ax[0].invert_yaxis()
    fig.savefig(out / "latency_aggregate_public.png", dpi=240)
    plt.close(fig)


def coverage(meta, available, label_valid, scores, donor_plan):
    eeg, optical = available
    result = {}
    for split in ("train", "assessment"):
        result[split] = {}
        for condition in ("all", "easy", "hard"):
            use = meta.split.eq(split).to_numpy()
            if condition != "all":
                use &= meta.difficulty.eq(condition).to_numpy()
            result[split][condition] = dict(
                planned=int(use.sum()), people=int(meta.loc[use, "subject"].nunique()),
                scored_outcome=int(np.count_nonzero(use & label_valid)),
                eeg_available=int(np.count_nonzero(use & eeg)), optical_available=int(np.count_nonzero(use & optical)),
                joint_common=int(np.count_nonzero(use & eeg & optical & label_valid)),
                joint_people=int(meta.loc[use & eeg & optical & label_valid, "subject"].nunique()),
                within_person_donor=int(np.count_nonzero(use & (donor_plan["within_person"] >= 0))),
                other_person_donor=int(np.count_nonzero(use & (donor_plan["other_person"] >= 0))),
                outcome_status={str(x): int(n) for x, n in pd.Series(scores[use]).value_counts().items()})
    return result


def donor_characteristics(meta, assessed, donors):
    phase = meta.phase.to_numpy(dtype=float)
    report = {}
    for source, index in donors.items():
        use = np.flatnonzero(assessed & (index >= 0))
        distance = np.abs(phase[index[use]] - phase[use])
        report[source] = dict(recipients=len(use), unique_donor_trials=len(set(index[use])),
                              phase_distance_median=float(np.median(distance)) if len(use) else None,
                              phase_distance_p95=float(np.quantile(distance, .95)) if len(use) else None)
    return report


def native_timing_summary(out):
    data = json.loads((out / "source_manifest_local.json").read_text())
    report = {}
    for split in ("train", "assessment"):
        blocks = [block for record in data["records"] if record["split"] == split for block in record["blocks"]]
        clock_records = [x.get("native_clock") or {} for x in blocks]
        qualified = [row for row in clock_records if row.get("status") == "ok"]
        report[split] = dict(planned_scoring_blocks=len(blocks), qualified_prior_clock_blocks=len(qualified),
                             prior_clock_status={str(value): int(count) for value, count in pd.Series(
                                 [x.get("status", "missing_clock") for x in clock_records], dtype=str).value_counts().items()},
                             max_block_p95_residual_s=max((row["p95_abs_s"] for row in qualified), default=None),
                             max_residual_s=max((row["maximum_abs_s"] for row in qualified), default=None))
    return report


def layout_contract(version):
    if version == "1":
        return CONTRACT, CONTRACT_SHA
    if version == "1.1":
        return LAYOUT_V11_CONTRACT, LAYOUT_V11_SHA
    raise ValueError("No reviewed contract is registered for the requested raw layout")


def run(layout_version="1"):
    contract, digest = layout_contract(layout_version)
    if file_sha256(contract) != digest:
        raise ValueError("Frozen visuomotor study contract differs from the fitted protocol")
    config = yaml.safe_load(contract.read_text())
    if layout_version == "1.1" and (config["inherits"] != CONTRACT.name or config["inherits_sha256"] != CONTRACT_SHA
            or file_sha256(CONTRACT) != CONTRACT_SHA):
        raise ValueError("The layout override must inherit the original modeling and scoring contract")
    out = ROOT / config["output"]
    with owner_lock(out):
        result = out / "summary_public.json"
        if result.exists():
            raise FileExistsError("Completed visuomotor evaluation already recorded")
        meta, fields, available, definitions, prepared = read_prepared(out, digest)
        offered = available[0] & available[1]
        donors = calculate_donors(meta, offered)
        donor_ledger = dict(status="timing_and_condition_only", maximum_normalized_phase_difference=PHASE_TOLERANCE,
                            prepared_receipt_sha256=prepared, donors={key: value.tolist() for key, value in donors.items()})
        write_identity(out / "donors_before_outcomes_local.json", donor_ledger)
        print(f"Purely visible support and source replacements recorded for {int(offered.sum())} complete sensor pairs", flush=True)
        authority = out / "source_model_checkpoint_local.json"
        if authority.exists():
            checkpoint = json.loads(authority.read_text())
            if (checkpoint["status"] not in {"source_models_frozen", "insufficient_source_people_for_three_folds"}
                    or checkpoint["prepared_receipt_sha256"] != prepared
                    or checkpoint["source_model_code_sha256"] != file_sha256(model.__file__)
                    or checkpoint["donor_plan_sha256"] != file_sha256(out / "donors_before_outcomes_local.json")):
                raise ValueError("Retained source checkpoint differs from the frozen feature or donor identity")
        else:
            checkpoint = source_fit(out, meta, fields, offered, prepared, definitions)
            atomic_json(authority, checkpoint)
        if checkpoint["status"] != "source_models_frozen":
            _, fit_valid, fit_status = read_targets(out / "targets_local.csv", meta, "train")
            atomic_json(result, dict(status=checkpoint["status"], experiment_id=config["experiment_id"],
                                     layout_version=layout_version, contract_sha256=digest, prepared_receipt_sha256=prepared,
                                     source_checkpoint_sha256=file_sha256(authority), assessment_outcomes_opened=False,
                                     fitting_people=checkpoint["source_people"], fitting_trials=checkpoint["source_trials"],
                                     coverage=coverage(meta, available, fit_valid, fit_status, donors)))
            print(f"Source support for three grouped folds is incomplete, {checkpoint['source_people']} people", flush=True)
            return
        print(f"Source models frozen before assessment outcomes, people {checkpoint['source_people']}, trials {checkpoint['source_trials']}",
              flush=True)
        estimates = held_estimates(meta, fields, offered, donors, checkpoint)
        estimate_path = out / "assessment_before_outcomes_local.csv"
        encoded = estimates.to_csv()
        if estimate_path.exists() and estimate_path.read_text() != encoded:
            raise ValueError("Prepared assessment predictions differ from their retained outcome-free artifact")
        estimate_path.write_text(encoded)
        print("Assessment prediction and frozen source replacements exported before evaluation outcomes", flush=True)

        target, valid, status = read_targets(out / "targets_local.csv", meta, "assessment")
        _, train_ok, train_status = read_targets(out / "targets_local.csv", meta, "train")
        selected_single, selected_dual = checkpoint["selected_single"], checkpoint["selected_dual"]
        stats, common, errors = measured_statistics(estimates, target, meta, selected_single, selected_dual)
        observed = estimates.assign(rt1_s=target[estimates.index], evaluation_support=common.loc[estimates.index],
                                    target_status=status[estimates.index])
        observed.to_csv(out / "assessment_predictions_local.csv")
        rows = np.flatnonzero(common.to_numpy())
        examples = {} if not len(rows) else dict(fixed=int(rows[0]), seeded=int(np.random.default_rng(SEED).choice(rows)),
                                                 difficult=int(errors.loc[rows, selected_dual].idxmax()))
        atomic_json(out / "example_trials_local.json", examples)
        render_aggregate(out, stats["all"], selected_dual)
        task = stats["all"]["improvement_of_dual"]["task_history"]["ci95_ms"]
        single = stats["all"]["improvement_of_dual"][selected_single]["ci95_ms"]
        improvement = task is not None and single is not None and task[0] > 0 and single[0] > 0
        all_status = np.where(meta.split.eq("train"), train_status, status)
        atomic_json(result, dict(status="completed", experiment_id=config["experiment_id"],
                                 layout_version=layout_version, contract_sha256=digest, prepared_receipt_sha256=prepared,
                                 source_checkpoint_sha256=file_sha256(authority), donor_plan_sha256=checkpoint["donor_plan_sha256"],
                                 prediction_before_target_sha256=file_sha256(estimate_path),
                                 selected_single=selected_single, selected_dual=selected_dual,
                                 fitting_people=checkpoint["source_people"], fitting_trials=checkpoint["source_trials"],
                                 source_cv={name: dict(ridge=item["ridge"], mae_ms=min(item["cv_mae_s"].values()) * 1e3)
                                            for name, item in checkpoint["models"].items()},
                                 coverage=coverage(meta, available, valid | train_ok, all_status, donors),
                                 native_timing=native_timing_summary(out),
                                 donor_characteristics=donor_characteristics(meta, common.to_numpy(), donors),
                                 assessment=stats, dual_utility_gate=improvement))
        print(f"Completed external latency comparison, {int(common.sum())} common assessment trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-version", default="1.1", choices=("1", "1.1"))
    args = parser.parse_args()
    run(args.layout_version)
