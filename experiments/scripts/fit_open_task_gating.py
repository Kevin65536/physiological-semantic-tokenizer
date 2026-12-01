"""Train reliability-aware late fusion over grouped out-of-fold ordered scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
import yaml

import train_open_task_reader as base
from train_four_stream_ordered_tasks import event_probabilities
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, write_json


DEFAULT = base.DEFAULT.with_name("open_task_gating_v1.yaml")
OUTPUT = base.OUTPUT.with_name("task_gating")
ARMS = ("dedicated_raw", "dedicated_calibrated", "equal", "constant", "reliability")
MODS = {"full": (0, 1), "eeg": (0,), "hb": (1,)}
EXPERTS = {"full": ("joint", "eeg", "hb"), "eeg": ("eeg", "joint"), "hb": ("hb", "joint")}


def configuration(path):
    cfg = yaml.safe_load(path.read_text())
    upstream = base.read_config(base.DEFAULT)
    s = cfg["settings"]
    if (cfg["experiment_id"] != "TK-OPEN-TASK-GATING-v1" or cfg["parent"] != base.DEFAULT.name
            or cfg["scope"] != upstream["scope"] or cfg["views"] != list(MODS) or tuple(cfg["arms"]) != ARMS
            or (base.fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or (s["outer_folds"], s["crossfit_folds"], s["ridge_penalty_folds"]) != (3, 3, 2)
            or min(s["gate_penalty"]) <= 0 or s["cal_penalty"] <= 0 or s["atypicality_clip_squared"] <= 0):
        raise ValueError("ordered score gate requires the declared public scope")
    return cfg, upstream


def selected_ridge(meta, values, truth, fit, knobs, folds):
    penalties = knobs["training"]["ridge"]
    errors = np.zeros((3, len(penalties)))
    targets = np.eye(2)[truth]
    people = meta.subject.to_numpy()
    for train, valid in base.ridge.folds_for(meta, folds, tr=fit):
        for index, m in enumerate(MODS.values()):
            scores = base.ridge.ridge_predictions(values[train][:, m], values[valid][:, m], targets[train], penalties)
            errors[index] += base.ridge.person_errors(scores, targets[valid], people[valid])
    return {view: penalties[index] for view, index in zip(MODS, errors.argmin(1), strict=True)}


def score_experts(meta, values, truth, train, held, knobs, cfg, *, final=False):
    if (set(meta.subject.iloc[train]) & set(meta.subject.iloc[held])
            or not meta.split.iloc[train].eq("train").all()):
        raise ValueError("expert score model crossed a held participant or did not fit training people")
    s = cfg["settings"]
    folds = s["outer_folds"] if final else s["ridge_penalty_folds"]
    penalties = selected_ridge(meta, values, truth, train, knobs, folds)
    design, evaluation = values[train], values[held]
    fit_mean = design.mean(0, dtype=np.float64)
    fit_spread = design.std(0, dtype=np.float64)
    z = (evaluation - fit_mean) / np.where(fit_spread > 1e-7, fit_spread, 1)
    novelty = np.log1p(np.minimum(np.square(z), s["atypicality_clip_squared"]).mean((2, 3, 4)))
    neutral = [evaluation.astype(np.float64, copy=True) for _ in (0, 1)]
    neutral[0][:, 1] = fit_mean[1]
    neutral[1][:, 0] = fit_mean[0]
    targets = np.eye(2)[truth[train]]
    joint = base.ridge.ridge_predictions(design, np.concatenate([evaluation, *neutral]), targets,
                                         [penalties["full"]])[0]
    joint = dict(zip(MODS, np.split(joint[:, 1] - joint[:, 0], 3), strict=True))
    solo = {}
    for view, m in (("eeg", 0), ("hb", 1)):
        raw = base.ridge.ridge_predictions(design[:, m], evaluation[:, m], targets, [penalties[view]])[0]
        solo[view] = raw[:, 1] - raw[:, 0]
    margins = {"full": np.column_stack((joint["full"], solo["eeg"], solo["hb"])),
               "eeg": np.column_stack((solo["eeg"], joint["eeg"])),
               "hb": np.column_stack((solo["hb"], joint["hb"]))}
    unusual = {"full": np.column_stack((novelty.mean(1), novelty)),
               "eeg": np.repeat(novelty[:, :1], 2, axis=1),
               "hb": np.repeat(novelty[:, 1:], 2, axis=1)}
    return margins, unusual, penalties


def crossfit(meta, values, truth, indices, knobs, cfg):
    where = pd.Series(np.arange(len(indices)), index=indices)
    masks = {k: np.full((len(indices), len(names)), np.nan) for k, names in EXPERTS.items()}
    typicality = {k: data.copy() for k, data in masks.items()}
    audit = []
    for fit, held in base.ridge.folds_for(meta, cfg["settings"]["crossfit_folds"], tr=indices):
        scores, novelty, alpha = score_experts(meta, values, truth, fit, held, knobs, cfg)
        at = where.loc[held].to_numpy()
        for view in masks:
            masks[view][at] = scores[view]
            typicality[view][at] = novelty[view]
        audit.append(dict(fit_people=sorted(meta.subject.iloc[fit].unique().tolist()),
                          out_of_fold_people=sorted(meta.subject.iloc[held].unique().tolist()), ridge_penalty=alpha))
    if any(not np.isfinite(a).all() for a in masks.values()):
        raise ValueError("incomplete training-person expert score support")
    return masks, typicality, audit


def log_loss(prob, truth):
    p = np.clip(prob, 1e-7, 1 - 1e-7)
    return -(truth * np.log(p) + (1 - truth) * np.log1p(-p))


def solve(fun, start, bounds=None):
    result = minimize(fun, start, bounds=bounds, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-10})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"calibration or late gating fit failed: {result.message}")
    return result.x


def gate_weight(beta, confidence, novelty):
    expert_count = confidence.shape[1]
    bias = np.r_[beta[:expert_count - 1], 0]
    if len(beta) == expert_count - 1:
        return np.broadcast_to(softmax(bias), confidence.shape)
    # Gate slopes are expert specific. With one instrument, both experts
    # see the same observation, so a shared novelty slope would cancel.
    tail = beta[expert_count - 1:].reshape(2, expert_count)
    return softmax(bias + tail[0] * confidence + tail[1] * novelty, axis=1)


def fit_gate(scores, novelty, truth, weights, penalty, cal_penalty):
    spread = scores.std(0).clip(1e-6)
    score_coord = scores / spread
    n_shift = novelty.mean(0)
    n_scale = novelty.std(0).clip(1e-6)
    n_coord = (novelty - n_shift) / n_scale
    calibrators = np.stack([
        solve(lambda b: np.dot(log_loss(expit(b[0] * z + b[1]), truth), weights)
              + cal_penalty * (b[0] ** 2 + b[1] ** 2), [1., 0.],
              bounds=[(0, 10), (-5, 5)]) for z in score_coord.T
    ])
    calibrated = expit(score_coord * calibrators[:, 0] + calibrators[:, 1])
    expert_count = scores.shape[1]

    def mix_fit(size):
        def objective(beta):
            mixture = (calibrated * gate_weight(beta, np.abs(score_coord), n_coord)).sum(1)
            return np.dot(log_loss(mixture, truth), weights) + penalty * np.dot(beta, beta)

        return solve(objective, np.zeros(size))

    return dict(spread=spread, novel_mean=n_shift, novel_sd=n_scale, calibrators=calibrators,
                constant=mix_fit(expert_count - 1), reliability=mix_fit(3 * expert_count - 1))


def apply_gate(fit, raw, unusual):
    values = raw / fit["spread"]
    novelty = (unusual - fit["novel_mean"]) / fit["novel_sd"]
    calibrated = expit(values * fit["calibrators"][:, 0] + fit["calibrators"][:, 1])
    result = {"dedicated_raw": expit(raw[:, 0]), "dedicated_calibrated": calibrated[:, 0],
              "equal": calibrated.mean(1)}
    weights = {}
    for arm in ("constant", "reliability"):
        weights[arm] = gate_weight(fit[arm], np.abs(values), novelty)
        result[arm] = (calibrated * weights[arm]).sum(1)
    return result, weights


def fold_experts(meta, values, truth, fit, held, knobs, cfg, *, final=False):
    if set(meta.subject.iloc[fit]) & set(meta.subject.iloc[held]):
        raise ValueError("gating fold contains a held person")
    train_scores, train_novelty, train_log = crossfit(meta, values, truth, fit, knobs, cfg)
    eval_scores, eval_novelty, ridge_id = score_experts(meta, values, truth, fit, held, knobs, cfg, final=final)
    lineage = dict(evaluation_people=sorted(meta.subject.iloc[held].unique().tolist()),
                   crossfit=train_log, expert_refit_ridge=ridge_id)
    return train_scores, train_novelty, eval_scores, eval_novelty, lineage


def calibrate_fold(meta, truth, fit, experts, cfg, parameters):
    train_scores, train_novelty, eval_scores, eval_novelty, lineage = experts
    cohort_weights = event_probabilities(meta.iloc[fit])
    outputs, models, gates = {}, {}, {}
    for view in MODS:
        model = fit_gate(train_scores[view], train_novelty[view], truth[fit], cohort_weights, parameters,
                         cfg["settings"]["cal_penalty"])
        outputs[view], gates[view] = apply_gate(model, eval_scores[view], eval_novelty[view])
        models[view] = {name: x.tolist() for name, x in model.items()}
    return outputs, dict(lineage, calibration=models), gates


def row_scores(meta, indices, label, views, arm):
    scores = views[arm]
    result = meta.iloc[indices][base.EVENT_COLUMNS].copy()
    result["prediction"] = np.asarray(label)[(scores > .5).astype(int)]
    result["p_active"] = scores
    result["nll"] = np.nan
    if arm != "dedicated_raw":
        result["nll"] = log_loss(scores, result.condition.eq(label[1]).to_numpy())
    return result


def run_task(task, task_rows, values, knobs, cfg):
    meta = task_rows.reset_index(drop=True)
    label = knobs["tasks"][task]["labels"]
    truth = meta.condition.eq(label[1]).to_numpy().astype(int)
    train = np.flatnonzero(meta.split.eq("train"))
    validation = np.flatnonzero(meta.split.eq("validation"))
    all_people, audit = [], []
    for number, (fit, held) in enumerate(base.ridge.folds_for(meta, cfg["settings"]["outer_folds"])):
        experts = fold_experts(meta, values, truth, fit, held, knobs, cfg)
        for alpha in cfg["settings"]["gate_penalty"]:
            views, record, _ = calibrate_fold(meta, truth, fit, experts, cfg, alpha)
            for view, table in views.items():
                for arm in ARMS[1:]:
                    rows = row_scores(meta, held, label, table, arm)
                    individuals = base.within_person(rows, rows.prediction.eq(rows.condition), rows.nll)
                    all_people.extend(individuals.assign(task=task, fold=number, alpha=alpha, view=view, arm=arm)
                                      .reset_index().to_dict("records"))
            audit.append(dict(fold=number, alpha=alpha, **record))
        print(task, "completed grouped gating selection fold", number, flush=True)
    curve = pd.DataFrame(all_people)
    mixture = dict(zip(MODS, knobs["training"]["view_probability"], strict=True))
    chosen = {}
    for arm in ("constant", "reliability"):
        loss = curve[curve.arm.eq(arm)].groupby(["alpha", "view"]).nll.mean().unstack()
        weighted = loss @ pd.Series(mixture)
        chosen[arm] = float(weighted.idxmin())
    reports = []
    frame = []
    experts = fold_experts(meta, values, truth, train, validation, knobs, cfg, final=True)
    for alpha in sorted(set(chosen.values())):
        predicted, report, gate = calibrate_fold(meta, truth, train, experts, cfg, alpha)
        reports.append(dict(alpha=alpha, **report))
        for view, table in predicted.items():
            for arm in ("constant", "reliability"):
                if chosen[arm] != alpha:
                    continue
                rows = row_scores(meta, validation, label, table, arm)
                for i, expert in enumerate(EXPERTS[view]):
                    rows["weight_" + expert] = gate[view][arm][:, i]
                frame.append(rows.assign(arm=arm, view=view, seed=-1))
            if alpha == min(chosen.values()):
                for arm in ARMS[:3]:
                    frame.append(row_scores(meta, validation, label, table, arm).assign(arm=arm, view=view, seed=-1))
    return curve, pd.concat(frame, ignore_index=True), dict(task=task, selection=chosen,
                                                          selection_audit=audit, final=reports)


def score_comparisons(people, cfg):
    rng = np.random.default_rng(cfg["evaluation"]["seed"])
    scores = []
    for (task, view), table in people.groupby(["task", "view"]):
        for arm, ref in (("reliability", a) for a in ARMS if a != "reliability"):
            candidate = table[table.arm.eq(arm)].set_index(base.PERSON)[["ba", "f1", "nll"]]
            reference = table[table.arm.eq(ref)].set_index(base.PERSON)[["ba", "f1", "nll"]]
            if not candidate.index.equals(reference.index):
                raise ValueError("gating and benchmark people differ")
            scores.extend(base.delta(arm, ref, task, view, candidate - reference, cfg, rng))
    return pd.DataFrame(scores)


def figures(curve, scores, predictions, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    pairs = scores.loc[scores.metric.eq("ba") & scores.reference.isin(("dedicated_raw", "equal", "constant"))]
    label = {"mental_arithmetic": "Mental arithmetic", "wg": "Word generation"}
    view_order = ("full", "eeg", "hb")
    for i, task in enumerate(label):
        held = curve.loc[curve.task.eq(task) & curve.arm.isin(("constant", "reliability"))]
        for arm, rows in held.groupby("arm"):
            view_loss = rows.groupby(["alpha", "view"]).nll.mean().unstack().reindex(columns=view_order)
            axes[i, 0].plot(view_loss.index, view_loss @ [.6, .2, .2], label=arm, marker=".")
        axes[i, 0].set(title=label[task] + ", held training people",
                       xscale="log", ylabel="View-weighted NLL (nats)", xlabel="Gate penalty")
        selected = pairs.loc[pairs.task.eq(task)]
        for k, ref in enumerate(("dedicated_raw", "equal", "constant")):
            rows = selected[selected.reference.eq(ref)].set_index("view").loc[list(view_order)]
            y = np.arange(len(view_order)) + (k - 1) * .17
            interval = 100 * np.stack((rows.mean_delta - rows.ci_low, rows.ci_high - rows.mean_delta))
            axes[i, 1].errorbar(100 * rows.mean_delta, y, xerr=np.maximum(0, interval), fmt="o", label=ref)
        axes[i, 1].axvline(0, color=".5", lw=1)
        axes[i, 1].set(yticks=np.arange(len(view_order)), yticklabels=view_order,
                       xlabel="Reliability minus comparison (BA percentage points)",
                       title=label[task] + ", reused development")
        axes[i, 0].legend(fontsize=8)
        axes[i, 1].legend(fontsize=8)
    fig.savefig(folder / "gate_selection_and_outages.png", dpi=220)
    plt.close(fig)

    events = predictions.loc[predictions.arm.eq("reliability") & predictions.view.eq("full")].copy()
    events["nll_hard"] = events.nll
    event_groups = []
    for task, frame in events.groupby("task"):
        for name, row in (("first", frame.iloc[0]), ("random", frame.sample(1, random_state=1837).iloc[0]),
                          ("hard", frame.loc[frame.nll_hard.idxmax()])):
            event_groups.append(dict(row, case=name))
    cases = pd.DataFrame(event_groups)
    cases.to_csv(folder / "cases.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True, layout="constrained")
    for ax, row in zip(axes.ravel(), cases.itertuples(), strict=True):
        colors = ("#48697e", "#8a6535", "#56836a")
        ax.bar(EXPERTS["full"], (row.weight_joint, row.weight_eeg, row.weight_hb), color=colors)
        ax.set(ylim=(0, 1), title=f"{label[row.task]} / {row.case}\n{row.subject} / trial {row.event}"
                                  f"\n{row.condition}, p(active)={row.p_active:.2f}")
    axes[0, 0].set_ylabel("Mixture weight")
    axes[1, 0].set_ylabel("Mixture weight")
    fig.savefig(folder / "gate_weights_in_fixed_random_hard_cases.png", dpi=220)
    plt.close(fig)


def fit_task(task, meta, values, train_knobs, cfg, identity):
    folder = OUTPUT / task
    with owner_lock(folder):
        receipt = folder / "fit.json"
        if receipt.exists():
            retained = json.loads(receipt.read_text())
            if retained["identity"] != identity:
                raise ValueError("interrupted gating run changed identity")
            curve = pd.read_csv(folder / "selection_people.csv.gz")
            predictions = pd.read_csv(folder / "predictions.csv.gz", dtype={"subject": str})
            return curve, predictions, retained["report"]
        curve, predictions, report = run_task(task, meta, values, train_knobs, cfg)
        curve.to_csv(folder / "selection_people.csv.gz", index=False)
        predictions.to_csv(folder / "predictions.csv.gz", index=False)
        write_json(receipt, dict(identity=identity, report=report))
    return curve, predictions, report


def run(config):
    started = time.monotonic()
    cfg, upstream = configuration(config)
    with owner_lock(OUTPUT):
        source = json.loads((base.OUTPUT / "summary.json").read_text())
        if source["status"] != "completed" or source["experiment_id"] != upstream["experiment_id"]:
            raise ValueError("gating requires the completed public descriptor experiment")
        past = source["identity"]
        current = base.signatures(base.DEFAULT)
        if {k: v for k, v in current.items() if k != "head"} != {k: v for k, v in past.items() if k != "head"}:
            raise ValueError("gating did not recover the same admitted task panel and descriptors")
        identity = dict(experiment=cfg["experiment_id"], source_summary=file_sha256(base.OUTPUT / "summary.json"),
                        source_features=file_sha256(base.OUTPUT / "features.npz"),
                        source=file_sha256(__file__), config=file_sha256(config))
        meta, values = base.load_features(base.OUTPUT / "features.npz", past)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.fixed.ROOT, text=True).strip()
        write_json(OUTPUT / "resolved.json", dict(config=cfg, identity=identity, head=head,
                                                  affinity=sorted(os.sched_getaffinity(0))))
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork")) as pool:
            jobs = [pool.submit(fit_task, task, meta[meta.task.eq(task)], values[meta.task.eq(task)],
                                upstream, cfg, identity) for task in base.TASKS]
            results = [job.result() for job in jobs]
        curves, predictions, models = zip(*results, strict=True)
        curves = pd.concat(curves, ignore_index=True)
        predictions = pd.concat(predictions, ignore_index=True)
        people = base.people_scores(predictions)
        edges = score_comparisons(people, upstream)
        results = people.groupby(["task", "view", "arm"])[["ba", "f1", "nll"]].mean().reset_index()
        results = results.astype(object).where(results.notna(), None)
        curves.to_csv(OUTPUT / "selection_people.csv.gz", index=False)
        predictions.to_csv(OUTPUT / "predictions.csv.gz", index=False)
        people.to_csv(OUTPUT / "people.csv", index=False)
        edges.to_csv(OUTPUT / "contrasts.csv", index=False)
        figures(curves, edges, predictions, OUTPUT)
        summary = dict(status="completed", experiment_id=cfg["experiment_id"], identity=identity,
                       population=source["population"], summary=results.to_dict("records"),
                       selection={m["task"]: m["selection"] for m in models}, seconds=time.monotonic() - started)
        write_json(OUTPUT / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = run(args.config)
    print(json.dumps(dict(status=result["status"], seconds=result["seconds"])))
