"""Adjudicate paired residual correction against the intact strong own-ridge anchor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import train_open_joint_representation as parent
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, write_json


DEFAULT = parent.DEFAULT.with_name("open_joint_residual_v1.yaml")
OUTPUT = parent.OUTPUT.with_name("joint_residual")
SOURCES = ("paired", "local", "donor")


def contract(path):
    cfg = yaml.safe_load(path.read_text())
    upstream, _ = parent.contract(parent.DEFAULT)
    settings = cfg["settings"]
    if (cfg["experiment_id"] != "TK-OPEN-JOINT-RESIDUAL-v1" or cfg["parent"] != parent.DEFAULT.name
            or cfg["scope"] != upstream["scope"] or (parent.base.fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or settings["gains"] != sorted(set(settings["gains"])) or settings["gains"][0] != 0
            or not 0 < settings["gains"][-1] <= 1 or min(settings["correction_alphas"]) <= 0
            or list(settings[k] for k in ("anchor_tuning_subfolds", "anchor_crossfit_folds", "outer_folds")) != [2, 3, 3]
            or min(settings["practical_nmse_reduction"], settings["source_specificity_gap"]) <= 0
            or not .5 <= settings["positive_person_fraction"] <= 1):
        raise ValueError("invalid public frozen-anchor correction design")
    return cfg, upstream


def ridge(features, fit, held, target, alpha):
    return parent.base.ridge.ridge_predictions(features[fit], features[held], target, alpha)


def participants(meta, fit):
    return set(meta.subject.iloc[fit])


def check_fit(meta, fit, held):
    if not meta.split.iloc[fit].eq("train").all() or participants(meta, fit) & participants(meta, held):
        raise ValueError("correction leaked held-person data")


def mask_support(values, meta, case, mod, upstream):
    pattern = np.full(len(meta), case)
    mask = parent.visibility(pattern, upstream["masks"])
    same = values[:, mod][mask[:, mod]].reshape(len(values), -1).numpy()
    other = values[:, 1 - mod][mask[:, 1 - mod]].reshape(len(values), -1).numpy()
    hidden = parent.hidden(values, mask)[:, mod].numpy()
    anchor = parent.hidden(parent.architecture.interpolate_visible(values, mask), mask)[:, mod].numpy()
    donor = meta.donor_index.to_numpy()
    donor_features = other[donor.clip(0)]
    return dict(local=same, paired=other, donor=donor_features, truth=hidden, interpolation=anchor, matched=donor >= 0)


def scale(values, fit, mod):
    return parent.normalize(values, fit)[2][0, mod, 0].numpy()


def anchor_estimates(values, meta, data, fit, held, mod, alpha):
    """Return strong normalized-ridge estimates in the original descriptor coordinate."""
    check_fit(meta, fit, held)
    den = scale(values, fit, mod)
    difference = ((data["truth"][fit] - data["interpolation"][fit]) / den).reshape(len(fit), -1)
    fitted = ridge(data["local"], fit, held, difference, alpha)
    return fitted.reshape(len(alpha), len(held), parent.HIDDEN_WIDTH, -1) * den + data["interpolation"][held], den


def compare_penalties(values, meta, data, fit, mod, cfg, upstream):
    penalties = upstream["training"]["own_ridge"]
    errors = np.zeros(len(penalties))
    for source, observed in parent.base.ridge.folds_for(meta, cfg["settings"]["anchor_tuning_subfolds"], tr=fit):
        estimates, den = anchor_estimates(values, meta, data, source, observed, mod, penalties)
        mse = np.square((estimates - data["truth"][observed]) / den).mean(axis=(2, 3))
        errors += pd.DataFrame(mse.T).groupby(meta.subject.iloc[observed].to_numpy()).mean().sum().to_numpy()
    return penalties[int(errors.argmin())]


def crossfit_anchor(values, meta, data, fit, mod, cfg, upstream):
    result = np.full_like(data["truth"], np.nan, dtype=np.float64)
    for inner, target in parent.base.ridge.folds_for(meta, cfg["settings"]["anchor_crossfit_folds"], tr=fit):
        coefficient = compare_penalties(values, meta, data, inner, mod, cfg, upstream)
        result[target], _ = anchor_estimates(values, meta, data, inner, target, mod, [coefficient])
    if not np.isfinite(result[fit]).all():
        raise ValueError("incomplete grouped out-of-fold anchor")
    return result


def correction_estimates(values, meta, data, fit, held, mod, cfg, upstream, fixed_anchor=None):
    check_fit(meta, fit, held)
    oof = crossfit_anchor(values, meta, data, fit, mod, cfg, upstream)
    matched_fit = fit[data["matched"][fit]]
    matched_held = held[data["matched"][held]]
    if len(participants(meta, matched_fit)) != len(participants(meta, fit)) or not len(matched_held):
        raise ValueError("incomplete matched participant support")
    if fixed_anchor is None:
        coefficient = compare_penalties(values, meta, data, fit, mod, cfg, upstream)
        estimate, den = anchor_estimates(values, meta, data, fit, matched_held, mod, [coefficient])
        forecast = estimate[0]
    else:
        source = pd.Series(np.arange(len(held)), index=held)
        forecast = fixed_anchor[source.loc[matched_held].to_numpy()]
        den = scale(values, fit, mod)
    residual = ((data["truth"][matched_fit] - oof[matched_fit]) / den).reshape(len(matched_fit), -1)
    correction_alpha = cfg["settings"]["correction_alphas"]
    corrections = {name: ridge(data[name], matched_fit, matched_held, residual, correction_alpha)
                   .reshape(len(correction_alpha), len(matched_held), parent.HIDDEN_WIDTH, -1) for name in SOURCES}
    return forecast, data["truth"][matched_held], den, corrections, matched_held


def scores(task, text, pattern, meta, observed, outputs, cfg, settings=None):
    baseline, truth, den, correction, kept = outputs
    error = (baseline - truth) / den
    reference = np.square(error).mean((1, 2))
    people = meta.subject.iloc[kept].to_numpy()
    results = []
    for source in SOURCES:
        choices = ((a, gain) for a in cfg["settings"]["correction_alphas"] for gain in cfg["settings"]["gains"])
        if settings is not None:
            detail = settings[source]
            choices = [(detail["alpha"], detail["gain"])]
        for alpha, gain in choices:
            position = cfg["settings"]["correction_alphas"].index(alpha)
            candidate = reference if gain == 0 else np.square(error + gain * correction[source][position]).mean((1, 2))
            reduction = reference - candidate
            participants = (pd.DataFrame(dict(person=people, reduction=reduction, baseline=reference,
                                              candidate=candidate))
                            .groupby("person").agg(reduction=("reduction", "mean"), baseline=("baseline", "mean"),
                                                   candidate=("candidate", "mean"), events=("candidate", "size")))
            results.extend(participants.assign(task=task, modality=text, pattern=pattern, source=source,
                                               fold=observed, alpha=alpha, gain=gain).reset_index().to_dict("records"))
    return results


def choose(rows, config):
    by_cohort = rows.groupby(["source", "alpha", "gain", "person"]).reduction.mean()
    candidates = by_cohort.groupby(level=[0, 1, 2]).agg(
        mean="mean", fraction=lambda v: (v > 0).mean()).reset_index()
    # A zero trajectory wins an exact tie even if many penalties reproduce it.
    choices = candidates.sort_values(["source", "mean", "gain", "alpha"],
                                     ascending=[True, False, True, True]).groupby("source").head(1)
    selected = {line.source: dict(alpha=line.alpha, gain=line.gain, mean=line.mean, fraction=line.fraction)
                for line in choices.itertuples()}
    counterpart = max(selected[x]["mean"] for x in ("local", "donor"))
    paired = selected["paired"]
    criteria = config["settings"]
    practical = bool(paired["gain"] > 0 and paired["mean"] >= criteria["practical_nmse_reduction"]
                     and paired["fraction"] >= criteria["positive_person_fraction"]
                     and paired["mean"] - counterpart >= criteria["source_specificity_gap"])
    retained = {"alpha": paired["alpha"], "gain": paired["gain"] if practical else 0}
    return selected, practical, retained


def analyze_task(task, ledger, raw, cfg, upstream):
    torch.set_num_threads(1)
    values = parent.data_view(raw)
    all_train = np.flatnonzero(ledger.split.eq("train"))
    held = np.flatnonzero(ledger.split.eq("validation"))
    task_rows, decisions, evaluated = [], [], []
    for index, name in enumerate(parent.DIRECTION):
        rows = []
        for i in range(len(upstream["masks"]["starts"])):
            data = mask_support(values, ledger, i, index, upstream)
            for fold, (train, check) in enumerate(parent.base.ridge.folds_for(ledger, cfg["settings"]["outer_folds"])):
                estimates = correction_estimates(values, ledger, data, train, check, index, cfg, upstream)
                rows.extend(scores(task, name, i, ledger, fold, estimates, cfg))
        train_only = pd.DataFrame(rows)
        picked, eligible, retained = choose(train_only, cfg)
        decisions.append(dict(task=task, modality=name, train_held=picked, meets_evidence_margin=eligible,
                              final=retained, training_people=len(participants(ledger, all_train))))
        task_rows.append(train_only)
        if eligible:
            with np.load(parent.OUTPUT / task / "masked_predictions.npz", allow_pickle=False) as original:
                for pattern in range(len(upstream["masks"]["starts"])):
                    data = mask_support(values, ledger, pattern, index, upstream)
                    den = original["scale"][0, index, 0]
                    shift = original["mean"][0, index, 0]
                    take = original["pattern"] == pattern
                    strong_raw = original["own_ridge__-1"][take, index] * den + shift
                    np.testing.assert_allclose(original["truth"][take, index] * den + shift, data["truth"][held],
                                               atol=3e-7, rtol=1e-6)
                    estimate = correction_estimates(values, ledger, data, all_train, held, index, cfg, upstream,
                                                    fixed_anchor=strong_raw)
                    evaluated.extend(scores(task, name, pattern, ledger, "development", estimate, cfg, picked))
        print(f"{task}/{name} anchor contrast complete, selected gain={retained['gain']}", flush=True)
    return pd.concat(task_rows, ignore_index=True), decisions, evaluated


def plot(rows, choices, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, plots = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, layout="constrained")
    summary = rows.groupby(["task", "modality", "source", "alpha", "gain"]).reduction.mean()
    for ax, record in zip(plots.ravel(), choices, strict=True):
        section = summary.loc[record["task"], record["modality"]]
        for source in SOURCES:
            values = section.loc[source, record["train_held"][source]["alpha"]]
            ax.plot(values.index, values, label=source, marker="o")
        ax.axhline(0, color=".5", lw=1)
        ax.axhline(config["settings"]["practical_nmse_reduction"], color=".5", ls=":", lw=1)
        ax.set(title=f"{record['task']} / {record['modality']}",
               ylabel="Reduction in normalized MSE", xlabel="Coefficient on the residual correction")
        ax.legend(fontsize=8)
    fig.savefig(OUTPUT / "training_person_residual_curves.png", dpi=220)
    plt.close(fig)


def summarize_development(rows, settings):
    if not rows:
        return []
    values = pd.DataFrame(rows)
    data = values.groupby(["task", "modality", "source", "person"]).reduction.mean()
    rng = np.random.default_rng(7921)
    summary = []
    count = settings["evaluation"]["bootstrap_draws"]
    for (task, modality, source), group in data.groupby(level=[0, 1, 2]):
        vector = group.to_numpy()
        draws = rng.integers(len(vector), size=(count, len(vector)))
        lower, upper = np.quantile(vector[draws].mean(1), [.025, .975])
        summary.append(dict(task=task, modality=modality, source=source, people=len(vector),
                            mean=float(vector.mean()), lower=float(lower), upper=float(upper)))
    return summary


def run(config):
    began = time.monotonic()
    cfg, upstream = contract(config)
    unlabelled, scoring = parent.base.read_config(parent.base.DEFAULT), parent.base
    with owner_lock(OUTPUT):
        parent_status = json.loads((parent.OUTPUT / "summary.json").read_text())
        origin = json.loads((parent.base.OUTPUT / "summary.json").read_text())
        if (parent_status["experiment_id"] != upstream["experiment_id"] or parent_status["status"] != "completed"
                or origin["experiment_id"] != unlabelled["experiment_id"] or origin["status"] != "completed"
                or file_sha256(parent.DEFAULT) != parent_status["identity"]["config"]
                or file_sha256(parent.__file__) != parent_status["identity"]["script"]
                or file_sha256(parent.architecture.__file__) != parent_status["identity"]["model"]
                or file_sha256(parent.base.OUTPUT / "features.npz") != parent_status["identity"]["source_descriptors"]):
            raise ValueError("frozen public strong own-ridge source identity")
        lineage = dict(config=file_sha256(config), implementation=file_sha256(__file__),
                       anchor_summary=file_sha256(parent.OUTPUT / "summary.json"),
                       descriptor_sha256=parent_status["identity"]["source_descriptors"],
                       retained_estimates={task: file_sha256(parent.OUTPUT / task / "masked_predictions.npz")
                                           for task in scoring.TASKS})
        write_json(OUTPUT / "resolved.json", dict(config=cfg, identity=lineage,
                                                  affinity=sorted(os.sched_getaffinity(0))))
        meta, raw = scoring.load_features(scoring.OUTPUT / "features.npz", origin["identity"])
        tasks = []
        for task in scoring.TASKS:
            rows = np.flatnonzero(meta.task.eq(task))
            local = meta.iloc[rows].copy().reset_index(drop=True)
            inverse = pd.Series(np.arange(len(rows)), index=rows)
            local["donor_index"] = local.donor_index.map(inverse).fillna(-1).astype(int)
            tasks.append((task, local, raw[rows]))
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork")) as executor:
            jobs = [executor.submit(analyze_task, *part, cfg, upstream) for part in tasks]
            output = [job.result() for job in jobs]
        rows, choices, dev = zip(*output, strict=True)
        rows = pd.concat(rows, ignore_index=True)
        choices = [decision for study in choices for decision in study]
        development = [record for study in dev for record in study]
        rows.to_csv(OUTPUT / "training_person_grid.csv.gz", index=False)
        if development:
            pd.DataFrame(development).to_csv(OUTPUT / "development_people.csv", index=False)
        plot(rows, choices, cfg)
        summary = dict(status="completed", experiment_id=cfg["experiment_id"], identity=lineage,
                       selected_routes=choices, development=summarize_development(development, unlabelled),
                       seconds=time.monotonic() - began)
        write_json(OUTPUT / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT, type=Path)
    args = parser.parse_args()
    summary = run(args.config)
    print(json.dumps(dict(status=summary["status"], seconds=summary["seconds"])))
