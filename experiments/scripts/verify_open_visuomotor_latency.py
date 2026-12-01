"""Replay frozen visuomotor estimates and score direct chronological-history baselines."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_open_cmx import atomic_json
from fit_open_visuomotor_latency import LAYOUT_V11_CONTRACT, LAYOUT_V11_SHA, ROOT, read_prepared, read_targets
from src.utils.io import file_sha256


def block_equal_subject_errors(prediction, reference, meta):
    residual_ms = 1000 * np.abs(np.asarray(prediction, dtype=float) - np.asarray(reference, dtype=float))
    return meta.assign(residual_ms=residual_ms).groupby(["subject", "block"]).residual_ms.mean().groupby("subject").mean()


def aggregate(by_person):
    values = by_person.to_numpy()
    if not len(values):
        return dict(people=0, mean_ms=None, ci95_ms=None)
    draws = np.random.default_rng(2602).integers(len(values), size=(4000, len(values)))
    return dict(people=len(values), mean_ms=float(values.mean()),
                ci95_ms=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


def source_difficulty_median(y, trial):
    """Each fitting person and available block has equal mass within this condition."""
    sizes = trial.groupby(["subject", "block"]).trial_row.transform("size").to_numpy()
    blocks = trial.groupby("subject").block.transform("nunique").to_numpy()
    weight = 1 / (sizes * blocks)
    order = np.argsort(y, kind="stable")
    center = np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)
    return float(y[order[center]])


def verify(out):
    terminal = out / "summary_public.json"
    retained = json.loads(terminal.read_text())
    checkpoint_file = out / "source_model_checkpoint_local.json"
    if (retained["status"] != "completed" or retained["layout_version"] != "1.1"
            or retained["source_checkpoint_sha256"] != file_sha256(checkpoint_file)
            or retained["prediction_before_target_sha256"] != file_sha256(out / "assessment_before_outcomes_local.csv")):
        raise ValueError("The verification must use completed frozen assessment estimates")
    trials, fields, _, columns, prepared_digest = read_prepared(out, LAYOUT_V11_SHA)
    if prepared_digest != retained["prepared_receipt_sha256"]:
        raise ValueError("Prepared observations changed from the scored panel")
    checkpoint = json.loads(checkpoint_file.read_text())
    train_idx = np.asarray(checkpoint["source_trial_rows"], dtype=int)
    train_rt, train_valid, _ = read_targets(out / "targets_local.csv", trials, "train")
    if not train_valid[train_idx].all() or not trials.split.iloc[train_idx].eq("train").all():
        raise ValueError("Only the frozen training support may supply a fallback latency")
    fallback = {}
    for label in ("easy", "hard"):
        rows = train_idx[trials.difficulty.iloc[train_idx].eq(label).to_numpy()]
        if not len(rows):
            raise ValueError("No fitting reference is available to fill a missing chronological baseline")
        fallback[label] = source_difficulty_median(train_rt[rows], trials.iloc[rows])

    all_predictions = pd.read_csv(out / "assessment_predictions_local.csv").set_index("trial_row")
    index = np.asarray(all_predictions.index[all_predictions.evaluation_support], dtype=int)
    meta = trials.iloc[index].copy()
    y = all_predictions.loc[index, "rt1_s"].to_numpy(dtype=float)
    if not np.isfinite(y).all() or not meta.split.eq("assessment").all():
        raise ValueError("The completed assessment table does not match its reference support")
    assessment = all_predictions.loc[index].copy()
    missing = {}
    for name in ("previous_rt_s", "median_last_three_rt_s"):
        observed = fields[0][index, columns["baseline_names"].index(name)]
        need_fallback = ~np.isfinite(observed)
        assessment[name] = np.where(need_fallback, meta.difficulty.map(fallback), observed)
        missing[name] = need_fallback
    names = ("task_history", "eeg", "optical", retained["selected_dual"], "previous_rt_s", "median_last_three_rt_s")
    summaries = {}
    subsets = (("all", np.ones(len(meta), dtype=bool)), ("difficulty_easy", meta.difficulty.eq("easy").to_numpy()),
               ("difficulty_hard", meta.difficulty.eq("hard").to_numpy()))
    for key, include in subsets:
        person = {name: block_equal_subject_errors(assessment[name].to_numpy()[include], y[include], meta.loc[include])
                  for name in names}
        fallback_counts = {column: int(mask[include].sum()) for column, mask in missing.items()}
        summaries[key] = dict(scored_trials=int(include.sum()), fallbacks_used=fallback_counts,
                              mae={name: aggregate(value) for name, value in person.items()},
                              improvement_of_learned_task={name: aggregate(person[name] - person["task_history"])
                                                           for name in missing},
                              improvement_of_dual={name: aggregate(value - person[retained["selected_dual"]])
                                                   for name, value in person.items() if name != retained["selected_dual"]})
        prior = retained["assessment"][key]["model_mae_ms"]
        for name in names[:4]:
            new, old = summaries[key]["mae"][name]["mean_ms"], prior[name]["mean_ms"]
            if new != old and (new is None or old is None or not np.isclose(new, old, atol=1.e-8)):
                raise ValueError("Independent participant/block weighting disagrees with retained estimates")
    result = dict(status="verified", fit_summary_sha256=file_sha256(terminal),
                  selected_dual=retained["selected_dual"], same_fitting_people_condition_fallback_s=fallback,
                  assessment=summaries)
    atomic_json(out / "latency_verification_public.json", result)
    return result


if __name__ == "__main__":
    import yaml

    configuration = yaml.safe_load(LAYOUT_V11_CONTRACT.read_text())
    outcome = verify(ROOT / Path(configuration["output"]))
    print(json.dumps(outcome["assessment"]["all"], indent=2))
