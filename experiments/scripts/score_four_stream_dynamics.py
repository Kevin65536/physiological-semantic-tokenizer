"""Score three-fold MA/WG decisions and replay a frozen development evaluation."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
import yaml

import score_four_stream_decision as prior
import score_four_stream_downstream as downstream
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


RUN = prior.RUN.with_name("20261202_v5")
FOLDS = (0, 1, 2)
BASELINES = ("baseline8", "baseline32")
HISTORICAL_BASELINES = ("historical_baseline8", "historical_baseline32")
LOCAL_CONTROLS = {
    "local_so8": "local_independent8",
    "temporal8": "slot_mlp8",
}
TASKS = tuple(downstream.TASK_LABELS)
PERSON = ["task", *downstream.PERSON_COLUMNS]
METRICS = prior.METRICS
LOGITS = ["logit_0", "logit_1"]
DTYPES = {"subject": str, "record": str, "id": str}
SELECTION_MARGIN = 0.005
TEMPERATURE_RANGE = (0.25, 8.0)


def named_artifact(run, directory, name):
    if re.fullmatch(r"[a-zA-Z0-9_-]+", name) is None:
        raise ValueError("artifact names must use letters, numbers, underscores, and hyphens")
    return run / directory / f"{name}.json"


def fit_label(arm, tag):
    for name in (arm, tag):
        if name and re.fullmatch(r"[a-zA-Z0-9_-]+", name) is None:
            raise ValueError(f"invalid fit identifier {name}")
    return f"{arm}-{tag}" if tag else arm


def fit_folder(run, parent, arm, seed, fold, tag=""):
    scope = "complete" if fold is None else f"fold_{fold}"
    return run / "reader" / parent / fit_label(arm, tag) / f"seed_{seed}" / scope


def read_fit(run, parent, arm, seed, fold, tag=""):
    folder = fit_folder(run, parent, arm, seed, fold, tag)
    receipt_path = folder / "fit.json"
    fit = prior.read_json(receipt_path)
    identity = fit["identity"]
    if fit["status"] != "completed" or any(
        identity[key] != value for key, value in dict(parent=parent, arm=arm, seed=seed, fold=fold, tag=tag).items()
    ):
        raise ValueError(f"fit identity differs from its registered role at {folder}")
    scope = "development" if fold is None else "held_training_person"
    if identity["scope"] != scope:
        raise ValueError(f"fit scope differs from {scope} at {folder}")
    files = fit["files"]
    predictions_path = prior.checked_file(folder, "predictions.csv", files["predictions.csv"])
    draws_path = prior.checked_file(folder, "draws.csv", files["draws.csv"])
    predictions = pd.read_csv(predictions_path, dtype=DTYPES)
    checkpoint_epochs = set(fit["checkpoint_epochs"])
    prediction_epochs = {fit["epochs"]} if fold is None else checkpoint_epochs
    if (prediction_epochs != set(predictions.epoch) or fit["epochs"] != max(checkpoint_epochs)
            or identity["terminal_epoch"] != fit["epochs"]):
        raise ValueError(f"invalid prediction landmarks at {folder}")
    checkpoints = {}
    for epoch in sorted(checkpoint_epochs):
        name = f"model_epoch_{epoch}.pt"
        prior.checked_file(folder, name, files[name])
        checkpoints[epoch] = files[name]
    draws = pd.read_csv(draws_path, dtype={"exact_draw_ids_sha256": str})
    if (set(zip(draws.task, draws.epoch)) != {(task, epoch) for task in TASKS
                                             for epoch in range(1, fit["epochs"] + 1)}
            or draws.duplicated(["task", "epoch"]).any() or not draws.draws.gt(0).all()):
        raise ValueError(f"invalid exposure ledger at {folder}")
    draw_columns = ["task", "epoch", "draws", "exact_draw_ids_sha256"]
    receipt = dict(parent=parent, arm=arm, seed=seed, fold=fold, scope=scope, epoch=fit["epochs"],
                   label=fit_label(arm, tag),
                   receipt=str(receipt_path.relative_to(run)), fit_sha256=file_sha256(receipt_path),
                   predictions_sha256=files["predictions.csv"], checkpoint_sha256=checkpoints[fit["epochs"]],
                   checkpoint_sha256_by_epoch=checkpoints, draws_sha256=files["draws.csv"],
                   draws=draws[draw_columns].to_dict("records"),
                   identity=identity)
    return predictions, receipt


def probability_rows(frame, expected_split, task, *, fused_only=False):
    outputs = ("fused",) if fused_only else prior.OUTPUTS
    if not frame.split.eq(expected_split).all() or set(frame.output) != set(outputs):
        raise ValueError(f"expected {', '.join(outputs)} outputs on split {expected_split}")
    values = frame[LOGITS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or frame.duplicated(["id", "output"]).any():
        raise ValueError(f"nonfinite or repeated logits for {task}")
    if not fused_only:
        logits = {out: frame.loc[frame.output.eq(out)].set_index("id")[LOGITS].sort_index() for out in outputs}
        if (any(not logits[out].index.equals(logits["fused"].index) for out in ("eeg", "hb"))
                or not np.allclose((logits["eeg"] + logits["hb"]) / 2, logits["fused"], rtol=1e-5, atol=2e-6)):
            raise ValueError(f"fused logits differ from the two-head mean for {task}")
    labels = np.asarray(downstream.TASK_LABELS[task])
    probabilities = softmax(values, axis=1)
    if (not frame.condition.isin(labels).all()
            or not np.allclose(frame[["prob_0", "prob_1"]], probabilities, rtol=1e-5, atol=2e-7)
            or not np.array_equal(labels[values.argmax(axis=1)], frame.prediction)):
        raise ValueError(f"saved event probabilities or labels disagree for {task}")
    truth = frame.condition.eq(labels[1]).to_numpy(dtype=np.int64)
    return frame.assign(prob_active=probabilities[:, 1], truth=truth,
                        log_prob_true=log_softmax(values, axis=1)[np.arange(len(frame)), truth])


def score_snapshot(predictions, support, split):
    if set(predictions.task) != set(TASKS):
        raise ValueError("incomplete prediction task set")
    people, evaluated = [], []
    for task in TASKS:
        trusted = probability_rows(predictions.loc[predictions.task.eq(task)], split, task)
        expected = support.loc[support.task.eq(task), downstream.EVENT_COLUMNS]
        for out in prior.OUTPUTS:
            frame = trusted.loc[trusted.output.eq(out)]
            metrics, _ = prior.score_variant(frame, expected, task)
            people.append(metrics.assign(task=task, output=out))
        evaluated.append(trusted)
    return pd.concat(people, ignore_index=True), pd.concat(evaluated, ignore_index=True)


def supports():
    # Train OOF and full development use the same validated public ledger as the reader.
    from train_fixed_span_reader import PARENT, ledger
    from train_four_stream_full_reader import person_folds

    all_events = ledger()
    by_fold = {}
    for fold in FOLDS:
        parts = [person_folds(all_events.loc[all_events.split.eq("train") & all_events.task.eq(task)],
                             len(FOLDS))[fold][1] for task in TASKS]
        by_fold[fold] = pd.concat(parts)
    return by_fold, all_events, file_sha256(PARENT / "events.csv")


def statistics_margins():
    return yaml.safe_load(downstream.CONFIG.read_text())["downstream"]["engineering_threshold"]


def verify_matching_draws(receipts, limit):
    schedules = {}
    for receipt in receipts:
        identity = receipt["parent"], receipt["seed"], receipt["fold"]
        for row in receipt["draws"]:
            if row["epoch"] > limit:
                continue
            key = (*identity, row["task"], row["epoch"])
            draw = row["draws"], row["exact_draw_ids_sha256"]
            if schedules.setdefault(key, draw) != draw:
                raise ValueError(f"paired target draws differ for {key}")


def parse_spec(spec):
    arm, _, tag = spec.partition(":")
    if not arm:
        raise ValueError("expected trainer arm or arm:tag")
    fit_label(arm, tag)
    return arm, tag


def held_runs(run, support, parent, specs, seeds, epochs, arm_epochs=None):
    receipts, people, predictions = [], [], []
    arm_epochs = arm_epochs or {}
    last_scored_epoch = max([*epochs, *arm_epochs.values()])
    for arm, tag in specs:
        for seed in seeds:
            for fold in FOLDS:
                replay, receipt = read_fit(run, parent, arm, seed, fold, tag)
                tags = dict(parent=parent, arm=fit_label(arm, tag), seed=seed, fold=fold)
                override = arm_epochs.get(tags["arm"])
                landmarks = {override} if override is not None else set(epochs)
                if not landmarks <= set(replay.epoch):
                    raise ValueError(f"missing landmarks {landmarks - set(replay.epoch)} in {tags}")
                receipts.append(receipt)
                for epoch in sorted(landmarks):
                    frame = replay.loc[replay.epoch.eq(epoch)]
                    scored, trusted = score_snapshot(frame, support[fold], "train")
                    people.append(scored.assign(**tags, epoch=epoch))
                    predictions.append(trusted.assign(**tags, epoch=epoch))
    by_person = pd.concat(people, ignore_index=True)
    keys = ["arm", "seed", "epoch", "output", *PERSON]
    if by_person.duplicated(keys).any():
        raise ValueError("the held persons are not disjoint across folds")
    verify_matching_draws(receipts, last_scored_epoch)
    return by_person, pd.concat(predictions, ignore_index=True), receipts


def common_epoch(people, landmarks, margin=SELECTION_MARGIN):
    fused = people.loc[people.output.eq("fused") & people.arm.isin(BASELINES) & people.epoch.isin(landmarks)]
    counts = fused.groupby(["arm", "seed", "epoch", "task"], sort=True).size().unstack("epoch")
    if (fused.empty or set(fused.arm) != set(BASELINES) or set(fused.epoch) != set(landmarks)
            or counts.isna().any().any() or counts.nunique(axis=1).ne(1).any()):
        raise ValueError("the matched baseline curves must cover identical people and landmarks")
    means = fused.groupby(["epoch", "arm", "task", "seed"])[["ba", "nll"]].mean()
    by_epoch = means.groupby("epoch").mean().reset_index()
    best = by_epoch.ba.max()
    eligible = by_epoch.loc[by_epoch.ba.ge(best - margin - 1e-12)]
    chosen = eligible.sort_values(["nll", "epoch"]).iloc[0]
    return int(chosen.epoch), by_epoch.to_dict("records")


def person_means(people):
    keys = ["parent", "arm", "seed", "epoch", "task", "output"]
    return people.groupby(keys, as_index=False).agg(people=("subject", "size"), events=("events", "sum"),
                                                      **{name: (name, "mean") for name in METRICS})


def compare(people, reference_people, margins, tags):
    by_identity = downstream.PERSON_COLUMNS
    columns = [*by_identity, "events", *METRICS]
    left = people[columns].sort_values(by_identity)
    right = reference_people[columns].sort_values(by_identity)
    paired, summary = prior.pair(left, right, margins)
    return paired.assign(**tags), dict(**tags, **summary)


def repeat_contrasts(paired, group_keys, margins, fold_key=()):
    """Average reader repeats within a person before counting people or bootstrapping."""
    frames, rows = [], []
    base_fields = [*downstream.PERSON_COLUMNS, "events", *fold_key]
    fields = [f"{metric}_{role}" for role in ("candidate", "reference") for metric in METRICS]
    for keys, group in paired.groupby(group_keys):
        repeat_count = group.seed.nunique()
        if repeat_count < 2:
            continue
        if group.groupby(base_fields).seed.nunique().ne(repeat_count).any():
            raise ValueError(f"confirmation repeat support differs for {keys}")
        averages = group.groupby(base_fields, as_index=False)[fields].mean()
        by_role = {role: averages[base_fields].assign(**{metric: averages[f"{metric}_{role}"] for metric in METRICS})
                   for role in ("candidate", "reference")}
        tags = dict(zip(group_keys, keys, strict=True), seed="within_person_mean", repeats=repeat_count)
        person_average, summary = compare(by_role["candidate"], by_role["reference"], margins, tags)
        if fold_key:
            person_average = person_average.merge(averages[base_fields], on=downstream.PERSON_COLUMNS + ["events"],
                                                 validate="one_to_one")
        frames.append(person_average)
        rows.append(summary)
    return frames, rows


def at_arm_epochs(people, common, overrides):
    return people.loc[people.epoch.eq(people.arm.map(overrides).fillna(common))]


def held_contrasts(people, chosen_epoch, arms, margins, extra_references=(), arm_epochs=None):
    frames, summaries = [], []
    arm_epochs = arm_epochs or {}
    fused = at_arm_epochs(people.loc[people.output.eq("fused")], chosen_epoch, arm_epochs)
    for (parent, arm, seed, task), frame in fused.groupby(["parent", "arm", "seed", "task"]):
        references = set(BASELINES)
        if arm in LOCAL_CONTROLS:
            references.add(LOCAL_CONTROLS[arm])
        references.update(reference for candidate, reference in extra_references if candidate == arm)
        for name in sorted((references & set(arms)) - {arm}):
            reference = fused.loc[fused.arm.eq(name) & fused.seed.eq(seed) & fused.task.eq(task)]
            tags = dict(parent=parent, arm=arm, seed=seed, task=task, reference=name,
                        epoch=arm_epochs.get(arm, chosen_epoch))
            if arm_epochs:
                tags.update(candidate_epoch=tags["epoch"], reference_epoch=arm_epochs.get(name, chosen_epoch))
            paired, summary = compare(frame, reference, margins, tags)
            fold = frame[[*downstream.PERSON_COLUMNS, "fold"]]
            frames.append(paired.merge(fold, on=downstream.PERSON_COLUMNS, validate="one_to_one"))
            summaries.append(summary)
    if not summaries:
        raise ValueError("at least two matched arms are needed for selection contrasts")
    keys = ["parent", "arm", "task", "reference", "epoch"]
    if arm_epochs:
        keys.extend(("candidate_epoch", "reference_epoch"))
    repeats, repeat_summaries = repeat_contrasts(pd.concat(frames, ignore_index=True), keys, margins, ("fold",))
    frames.extend(repeats)
    summaries.extend(repeat_summaries)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(summaries)


def save_png(path, people):
    fig, axes = prior.plt.subplots(len(TASKS), 3, figsize=(12, 6), constrained_layout=True)
    fused = people.loc[people.output.eq("fused")]
    for row, task in enumerate(TASKS):
        for column, metric in enumerate(("ba", "macro_f1", "nll")):
            ax = axes[row, column]
            for (arm, seed), part in fused.loc[fused.task.eq(task)].groupby(["arm", "seed"]):
                line = part.groupby("epoch")[metric].mean()
                label = arm if fused.seed.nunique() == 1 else f"{arm} ({seed})"
                ax.plot(line.index, line.to_numpy(), marker="o", label=label)
            ax.set(title=task, xlabel="Epoch", ylabel=metric.upper(), xticks=sorted(fused.epoch.unique()))
            if row == column == 0:
                ax.legend(fontsize=7, frameon=False)
    temp = path.with_suffix(".partial")
    fig.savefig(temp, format="png", dpi=220)
    prior.plt.close(fig)
    temp.replace(path)


def selection(run, name, parent, specs, seeds, landmarks, epoch_from=None, extra_references=(), arm_epochs=None):
    arms = [fit_label(*spec) for spec in specs]
    arm_epochs = arm_epochs or {}
    if arm_epochs and (epoch_from is None or set(arm_epochs) - set(arms)
                       or set(arm_epochs) & set(BASELINES) or min(arm_epochs.values()) < 1):
        raise ValueError("cross-budget comparisons need known nonincumbent arms and a previously frozen common epoch")
    if len(set(arms)) != len(arms) or not set(BASELINES) <= set(arms):
        raise ValueError("a selection needs unique arms including both width baselines")
    if any(candidate == reference or {candidate, reference} - set(arms)
           for candidate, reference in extra_references):
        raise ValueError("paired references must be distinct and present in the selection")
    support, _, ledger_sha256 = supports()
    inherited = named_artifact(run, "selections", epoch_from) if epoch_from else None
    if inherited:
        chosen_epoch = prior.read_json(inherited)["epoch"]
        required = sorted({chosen_epoch, *(epoch for epoch in landmarks if epoch < chosen_epoch)})
    else:
        required = landmarks
    people, _, receipts = held_runs(run, support, parent, specs, seeds, required, arm_epochs)
    if inherited is None:
        chosen_epoch, epoch_table = common_epoch(people, landmarks)
    else:
        epoch_table = []
    selected = at_arm_epochs(people, chosen_epoch, arm_epochs)
    summary = person_means(selected).loc[lambda frame: frame.output.eq("fused")]
    paired, effects = held_contrasts(people, chosen_epoch, arms, statistics_margins(), extra_references, arm_epochs)
    fold_keys = ["arm", "seed", "task", "reference", "fold"]
    if arm_epochs:
        fold_keys.extend(("candidate_epoch", "reference_epoch"))
    fold_summary = (paired.groupby(fold_keys, as_index=False)
                    [["delta_ba", "delta_macro_f1", "delta_nll"]].mean())
    path = named_artifact(run, "selections", name)
    with owner_lock(path.parent, name):
        if path.exists():
            raise FileExistsError(f"frozen selection already exists: {path}")
        outputs = {f"{name}_people.csv": people, f"{name}_paired_people.csv": paired,
                   f"{name}_contrasts.csv": effects, f"{name}_fold_contrasts.csv": fold_summary}
        for filename, data in outputs.items():
            prior.save_csv(path.parent / filename, data)
        curve = f"{name}_learning_curves.png"
        save_png(path.parent / curve, people)
        payload = dict(status="completed", name=name, scope="held_training_person", parent=parent,
                       seeds=list(seeds), arms=list(arms), folds=list(FOLDS), epoch=chosen_epoch,
                       extra_references=list(extra_references),
                       epoch_from=str(inherited.relative_to(run)) if inherited else None,
                       epoch_source_sha256=file_sha256(inherited) if inherited else None,
                       baseline_landmarks=epoch_table, landmark_ba_margin=SELECTION_MARGIN,
                       ledger_sha256=ledger_sha256, scoring_implementation_sha256=file_sha256(__file__),
                       per_task=summary.to_dict("records"), receipts=receipts,
                       output_hashes={file: file_sha256(path.parent / file) for file in (*outputs, curve)})
        if arm_epochs:
            payload["arm_epochs"] = arm_epochs
        prior.save_json(path, payload)
    print(f"{name}: common epoch {chosen_epoch}")
    print(summary[["arm", "seed", "task", "people", "events", "ba", "macro_f1", "nll"]].to_string(index=False))
    print(effects[["arm", "reference", "seed", "task", "delta_ba", "delta_nll", "positive_people"]]
          .to_string(index=False))
    return payload


def nested_reference_scores(run, support, task):
    folder = run / "strong_references" / task
    receipt_path = folder / "summary.json"
    receipt = prior.read_json(receipt_path)
    if receipt["status"] != "completed" or receipt["task"] != task or receipt["scope"]["splits"] != ["train"]:
        raise ValueError(f"expected a completed training-only nested reference for {task}")
    predictions_path = prior.checked_file(folder, "predictions.csv.gz", receipt["outputs"]["predictions.csv.gz"])
    predictions = pd.read_csv(predictions_path, dtype=DTYPES)
    scores = {}
    for method in ("raw_ordered", "hard_ordered"):
        method_rows = predictions.loc[predictions.method.eq(method)]
        if set(method_rows.outer_fold) != set(FOLDS):
            raise ValueError(f"nested reference uses a different fold roster: {task}/{method}")
        rows = []
        for fold in FOLDS:
            expected = support[fold].loc[support[fold].task.eq(task)]
            frame = method_rows.loc[method_rows.outer_fold.eq(fold)]
            rows.append(downstream.event_scores(frame, expected, task).reset_index().assign(fold=fold))
        scores[method] = pd.concat(rows, ignore_index=True).assign(nll=np.nan, brier=np.nan, confidence=np.nan)
    provenance = dict(receipt_sha256=file_sha256(receipt_path), predictions_sha256=file_sha256(predictions_path))
    return scores, receipt, provenance


def exact_assignment_comparator(run, parent, cells):
    selector = cells[0]["identity"].get("assignment_arm")
    if selector is None:
        return None, None
    source = Path(cells[0]["identity"]["local_tokenizer"])
    family = "r12" if source.parent.name.startswith("theta_constrained_assignment") else "r10"
    release_root, _ = assignment_reference_source(run, parent, family)
    root = release_root / "strong_references"
    summary_path = root / ("summary_v2.json" if family == "r12" else "summary.json")
    summary = prior.read_json(summary_path)
    if (summary["parent"] != parent or summary["scope"] != "held_training_person"
            or summary["status"] != "completed"):
        raise ValueError("the exact-assignment reference does not cover held training people")
    for fold, fit in zip(FOLDS, cells, strict=True):
        path = root / f"fold_{fold}" / "summary.json"
        if summary["fold_receipts"][str(fold)] != file_sha256(path) or selector != fit["identity"].get("assignment_arm"):
            raise ValueError("exact-assignment reference fold or grid selector differs")
        shared = prior.read_json(path)["grids"][selector]
        identity = fit["identity"]["panel"]
        fields = ("tokenizer_sha256", "task_hard_ids", "dictionaries", "assignment_receipt_sha256")
        if any(shared[name] != identity[name] for name in fields):
            raise ValueError(f"the reader received a different hard-code grid in fold {fold}")
    source = prior.checked_file(root, "people.csv", summary["files"]["people.csv"])
    people = pd.read_csv(source, dtype=DTYPES)
    return people.loc[people.arm.eq(selector)], file_sha256(summary_path)


def strong_held_comparison(run, source, specs):
    """Compare a frozen held-person selection to the nested ordered raw and hard-ID readouts."""
    selection_path = named_artifact(run, "selections", source)
    selected = prior.read_json(selection_path)
    support, _, ledger_sha256 = supports()
    if (selected["scope"] != "held_training_person" or selected["ledger_sha256"] != ledger_sha256
            or selected["status"] != "completed"):
        raise ValueError("the source selection must use the checked held-training-person ledger")
    arms = {fit_label(*spec) for spec in specs}
    if not arms <= set(selected["arms"]):
        raise ValueError("the requested strong comparison includes an arm outside the frozen selection")
    people_path = f"{source}_people.csv"
    scored = pd.read_csv(prior.checked_file(selection_path.parent, people_path,
                                             selected["output_hashes"][people_path]), dtype=DTYPES)
    epochs = selected.get("arm_epochs", {})
    scored = at_arm_epochs(scored, selected["epoch"], epochs)
    scored = scored.loc[scored.output.eq("fused") & scored.arm.isin(arms)]
    fits = {(row["label"], row["seed"], row["fold"]): row for row in selected["receipts"]}
    margins = statistics_margins()
    receipts, pairs, summaries = {}, [], []
    extras = {}
    for arm, seed in scored[["arm", "seed"]].drop_duplicates().itertuples(index=False, name=None):
        cells = [fits[(arm, seed, fold)] for fold in FOLDS]
        reference, reference_sha256 = exact_assignment_comparator(run, selected["parent"], cells)
        if reference is not None:
            extras[(arm, seed)] = reference
            receipts["exact_assignment_sha256"] = reference_sha256
    for task in TASKS:
        controls, receipt, receipts[task] = nested_reference_scores(run, support, task)
        for method, control in controls.items():
            ref_support = control.set_index(downstream.PERSON_COLUMNS)[["events", "fold"]].sort_index()
            for (arm, seed), candidate in scored.loc[scored.task.eq(task)].groupby(["arm", "seed"]):
                candidate_support = candidate.set_index(downstream.PERSON_COLUMNS)[["events", "fold"]].sort_index()
                if not candidate_support.equals(ref_support):
                    raise ValueError(f"nested reference changed person folds: {task}/{method}/{arm}/{seed}")
                comparison = method
                if method == "hard_ordered":
                    expected = receipt["tokenizer"]
                    for fold in FOLDS:
                        actual = fits[(arm, seed, fold)]["identity"]["panel"]
                        if (actual["task_hard_ids"][task]["sha256"] != expected["task_hard_ids"][task]["sha256"]
                                or actual["dictionaries"] != expected["dictionaries"]):
                            comparison = ("prior_hard_ordered" if selected["parent"] == "original"
                                          else "prior_original_hard_ordered")
                tags = dict(parent=selected["parent"], arm=arm, seed=seed, task=task, reference=comparison,
                            epoch=epochs.get(arm, selected["epoch"]))
                paired, summary = compare(candidate, control, margins, tags)
                pairs.append(paired.merge(control[[*downstream.PERSON_COLUMNS, "fold"]],
                                          on=downstream.PERSON_COLUMNS, validate="one_to_one"))
                summaries.append(summary)
        for (arm, seed), exact in extras.items():
            candidate = scored.loc[scored.task.eq(task) & scored.arm.eq(arm) & scored.seed.eq(seed)]
            control = exact.loc[exact.task.eq(task)]
            tags = dict(parent=selected["parent"], arm=arm, seed=seed, task=task,
                        reference="exact_assignment_hard_ordered", epoch=epochs.get(arm, selected["epoch"]))
            paired, summary = compare(candidate, control, margins, tags)
            pairs.append(paired.merge(control[[*downstream.PERSON_COLUMNS, "fold"]],
                                      on=downstream.PERSON_COLUMNS, validate="one_to_one"))
            summaries.append(summary)
    paired = pd.concat(pairs, ignore_index=True)
    repeats, mean_summaries = repeat_contrasts(paired, ["parent", "arm", "task", "reference", "epoch"], margins,
                                              ("fold",))
    comparisons = pd.DataFrame([*summaries, *mean_summaries])
    output = run / "strong_references" / "comparisons"
    with owner_lock(output, source):
        summary_path = output / f"{source}.json"
        if summary_path.exists():
            raise FileExistsError(f"strong held-person comparison already exists: {summary_path}")
        artifacts = {f"{source}_paired_people.csv": pd.concat([paired, *repeats], ignore_index=True),
                     f"{source}_contrasts.csv": comparisons}
        for name, frame in artifacts.items():
            prior.save_csv(output / name, frame)
        payload = dict(status="completed", scope="held_training_person", source=source, epoch=selected["epoch"],
                       arm_epochs={arm: epochs.get(arm, selected["epoch"]) for arm in sorted(arms)},
                       arms=sorted(arms), source_selection_sha256=file_sha256(selection_path), references=receipts,
                       outputs={name: file_sha256(output / name) for name in artifacts})
        prior.save_json(summary_path, payload)
    print(comparisons[["arm", "seed", "task", "reference", "delta_ba", "delta_macro_f1", "positive_people"]]
          .to_string(index=False))
    return payload


def log_temperature_fit(events):
    if not events.split.eq("train").all() or not events.output.eq("fused").all():
        raise ValueError("temperature fitting requires fused out-of-fold training predictions")
    class_size = events.groupby([*PERSON, "truth"]).truth.transform("size")
    class_count = events.groupby(PERSON).truth.transform("nunique")
    if not class_count.eq(2).all() or not np.isfinite(events[LOGITS]).all().all():
        raise ValueError("temperature fitting requires both classes and finite logits for every person")
    weights = 1.0 / (class_size * class_count).to_numpy()
    values = events[LOGITS].to_numpy()
    indices = np.arange(len(events))
    truth = events.truth.to_numpy()

    def objective(log_temperature):
        true_log_prob = log_softmax(values / np.exp(log_temperature), axis=1)[indices, truth]
        return float(-np.average(true_log_prob, weights=weights))

    lower, upper = np.log(TEMPERATURE_RANGE)
    result = minimize_scalar(objective, bounds=(lower, upper), method="bounded", options={"xatol": 1e-9})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("scalar temperature fit failed")
    chosen = min((lower, result.x, upper, 0.0), key=objective)
    return dict(temperature=float(np.exp(chosen)), nll_before=objective(0.0), nll_fitted=objective(chosen),
                bounded=chosen in (lower, upper))


def temperature_rows(frame, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    values = frame[LOGITS].to_numpy(dtype=float) / temperature
    log_probabilities = log_softmax(values, axis=1)
    calibrated = frame.assign(prob_active=np.exp(log_probabilities[:, 1]),
                              log_prob_true=log_probabilities[np.arange(len(frame)), frame.truth])
    return calibrated


def ridge_margin_rows(frame, support, task, split):
    """A positive scalar on the ordered ridge margin preserves its original argmax."""
    downstream.event_scores(frame, support, task)
    labels = np.asarray(downstream.TASK_LABELS[task])
    values = frame[[f"score_{label}" for label in labels]].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or not np.array_equal(labels[values.argmax(axis=1)], frame.prediction)
            or not np.allclose(values.sum(axis=1), 1.0, rtol=1e-10, atol=1e-10)):
        raise ValueError("ordered ridge coordinates must be finite, sum to one, and retain the signed predictions")
    return frame.assign(logit_0=0.0, logit_1=values[:, 1] - values[:, 0],
                        truth=frame.condition.eq(labels[1]).astype(int), split=split, output="fused")


def ridge_scale(frame):
    fitted = log_temperature_fit(frame)
    return dict(**fitted, inverse_temperature=1.0 / fitted["temperature"], events=len(frame),
                people=frame[downstream.PERSON_COLUMNS].drop_duplicates().shape[0])


def calibration(run, name, parent, spec, seed, epoch):
    arm, tag = spec
    support, _, ledger_sha256 = supports()
    _, predictions, receipts = held_runs(run, support, parent, [spec], [seed], [epoch])
    frozen, held = [], []
    for task in TASKS:
        events = predictions.loc[predictions.task.eq(task) & predictions.output.eq("fused")]
        for fold in FOLDS:
            fit = log_temperature_fit(events.loc[events.fold.ne(fold)])
            replay = events.loc[events.fold.eq(fold)]
            expected = support[fold].loc[lambda frame: frame.task.eq(task)]
            before, _ = prior.score_variant(replay, expected, task)
            after, _ = prior.score_variant(temperature_rows(replay, fit["temperature"]), expected, task)
            by_person = before.merge(after, on=[*downstream.PERSON_COLUMNS, "events"], suffixes=("_before", "_after"),
                                     validate="one_to_one")
            if not (by_person.ba_before.equals(by_person.ba_after)
                    and by_person.macro_f1_before.equals(by_person.macro_f1_after)):
                raise ValueError("temperature unexpectedly changed an argmax decision")
            held.append(by_person.assign(task=task, fold=fold, temperature=fit["temperature"],
                                         delta_nll=by_person.nll_after - by_person.nll_before))
        all_oof = log_temperature_fit(events)
        frozen.append(dict(task=task, people=len(events[PERSON].drop_duplicates()), events=len(events), **all_oof))
    held = pd.concat(held, ignore_index=True)
    train_diagnostic = held.groupby("task", as_index=False)[["nll_before", "nll_after", "delta_nll"]].mean()
    path = named_artifact(run, "calibration", name)
    with owner_lock(path.parent, name):
        if path.exists():
            raise FileExistsError(f"frozen calibration already exists: {path}")
        people_path = path.parent / f"{name}_held_fold_people.csv"
        prior.save_csv(people_path, held)
        payload = dict(status="completed", name=name, scope="held_training_person", parent=parent, arm=arm, tag=tag,
                       seed=seed, epoch=epoch, folds=list(FOLDS), bounds=[0.25, 8], ledger_sha256=ledger_sha256,
                       method="Positive scalar temperature on the mean of the two logits, fit separately per task",
                       weighting="Equal people within task and equal classes within person",
                       cross_fold_diagnostic=train_diagnostic.to_dict("records"),
                       fit_on_all_training_oof=frozen, fit_receipts=receipts,
                       held_people_sha256=file_sha256(people_path))
        prior.save_json(path, payload)
    print(train_diagnostic.to_string(index=False))
    return payload


def reference_data(parent, support):
    controls, _, _ = prior.retained_controls(parent, support)
    names = ["raw_ordered", "hard_id_fusion__full"]
    controls = controls.loc[controls.role.eq("candidate") & controls.reference.isin(names)].copy()
    paths = [prior.RETAINED / "verification.json",
             prior.RETAINED / parent / "predictions.csv.gz",
             prior.RETAINED / parent / "tokenizer_inputs.json"]
    expected_ids = prior.read_json(paths[-1])["candidate"]["task_hard_ids"]
    prior_summary = prior.RUN / "summary.json"
    checkpoint_shas = prior.read_json(prior_summary)["complete_shared_reader_checkpoint_sha256"]
    paths.append(prior_summary)
    preserved = [controls]
    for old_arm, width in (("baseline", 8), ("wide", 32)):
        for seed in prior.SEEDS:
            folder = prior.fit_path(parent, "candidate", old_arm, seed, "complete")
            registered = checkpoint_shas.get(str(folder.relative_to(prior.RUN)))
            if registered is None:
                continue
            fit = prior.fit_receipt(folder, parent, "candidate", old_arm, seed, "complete")
            score_path = folder / "scores.json"
            replay = prior.read_json(score_path)
            if (fit["checkpoint_sha256"] != registered or replay["checkpoint_sha256"] != registered
                    or replay["identity"] != fit["identity"] or replay["status"] != "completed"):
                raise ValueError(f"the v4 reference checkpoint receipt differs: {folder}")
            predictions_path = prior.checked_file(folder, "predictions.csv.gz", replay["predictions_sha256"])
            predictions = pd.read_csv(predictions_path, dtype=DTYPES)
            people, _ = score_snapshot(predictions, support, "validation")
            preserved.append(people.loc[people.output.eq("fused")].assign(
                parent=parent, role="candidate", reference=f"v4_{width}d", retained_method=old_arm,
                reference_seed=seed, reference_lineage="v4_complete"))
            paths.extend((folder / "fit.json", score_path, predictions_path))
    return (pd.concat(preserved, ignore_index=True), expected_ids,
            {str(path.relative_to(downstream.ROOT)): file_sha256(path) for path in paths})


def c5_reference():
    reference_dirs = [
        prior.RETAINED.parent / "neighbor_hb_spatial" / "validation",
        prior.RETAINED.parent / "neighbor_spatial_independent" / "validation",
    ]
    results = []
    for directory in reference_dirs:
        evidence = directory / "contrasts.csv"
        receipt = directory / "verification.json"
        if prior.read_json(receipt)["status"] != "passed":
            raise ValueError(f"C5 archive lacks a passing scientific replay: {directory}")
        contrasts = pd.read_csv(evidence)
        mask = contrasts.control.eq("far_pair")
        if "representation" in contrasts:
            mask &= (contrasts.claim.eq("regional") & contrasts.candidate.eq("near_pair")
                     & contrasts.representation.eq("hard_17"))
        primary = contrasts.loc[mask]
        if len(primary) != 1:
            raise ValueError("retained C5 hard_17 near/far comparison is missing")
        results.append(dict(contrast=primary.iloc[0].to_dict(),
                            paths={str(path.relative_to(downstream.ROOT)): file_sha256(path)
                                   for path in (evidence, receipt)}))
    return results


def ordered_grid_reference(panel, support, fold=None):
    """Run the existing nested ordered ridge on one verified hard-code panel."""
    import evaluate_four_stream_readout_capacity as readout

    ledger, ids, _, codebooks, identity = panel
    path = downstream.ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_readout_capacity_v2.yaml"
    settings = yaml.safe_load(path.read_text())["readout"]
    books = [book.detach().cpu().numpy() for modality in codebooks for book in modality]
    people, predictions, tuning = [], [], []
    reference = "local_hard_id_fusion__full"
    for task in TASKS:
        expected = support.loc[support.task.eq(task)]
        mask = ledger.task.eq(task)
        if fold is not None:
            mask &= ledger.split.eq("train")
        selected = np.flatnonzero(mask)
        meta = ledger.iloc[selected].reset_index(drop=True)
        vectors = np.stack([book[ids[selected, stream]] for stream, book in enumerate(books)], axis=1)
        fit_options = {}
        if fold is not None:
            held = meta.id.isin(expected.id)
            fit_options.update(scope="held_training_person", train=np.flatnonzero(~held), eval_=np.flatnonzero(held))
        outputs, candidates = readout.fit_family(meta, vectors, "local_hard_id_fusion", settings, **fit_options)
        (rows,) = outputs
        metrics = downstream.event_scores(rows, expected, task).reset_index()
        people.append(metrics.assign(task=task, nll=np.nan, brier=np.nan, confidence=np.nan, reference=reference,
                                     reference_lineage="verified_same_hard_ids"))
        predictions.append(rows)
        tuning.extend(candidates)
    artifacts = pd.concat(people, ignore_index=True), pd.concat(predictions, ignore_index=True), pd.DataFrame(tuning)
    provenance = dict(tokenizer_sha256=identity["tokenizer_sha256"], task_hard_ids=identity["task_hard_ids"],
                      fold=fold, dictionaries=identity["dictionaries"],
                      controls_implementation_sha256=file_sha256(readout.__file__), readout_config_sha256=file_sha256(path))
    if fold is None and "exact_assignment_grid" in identity:
        provenance["assignment_grid"] = identity["exact_assignment_grid"]
        if "training_input" in identity:
            provenance["training_grid"] = {name: identity["training_input"][name]
                                           for name in ("assignment_receipt_sha256", "task_hard_ids")}
    return artifacts, provenance


def exact_local_reference(job, receipt, support):
    """Apply the historical full-code ordered ridge to the reader's signed integer assignments."""
    from four_stream_dynamics_panel import load_panel
    from train_four_stream_local_dynamics import load_local_panel

    parent = job["parent"]
    original = load_panel(parent, "candidate")
    panel = load_local_panel(parent, "candidate", original, job["local_tokenizer"],
                             expected_fold="all", assignment_arm=job.get("assignment_arm"))
    if receipt["identity"]["panel"] != panel[-1]:
        raise ValueError("exact local hard-ID reference does not match the reader's assignments")
    return ordered_grid_reference(panel, support)


def assignment_reference_root(run, parent):
    return run / ("theta_assignment" if parent == "original" else "theta_assignment_independent")


def assignment_reference_source(run, parent, family):
    from score_four_stream_theta_assignment import ARMS

    if family == "r10":
        return assignment_reference_root(run, parent), ARMS
    if family == "r12":
        folder = "theta_constrained_assignment" if parent == "original" else "theta_constrained_assignment_independent"
        return run / folder, ("nearest", "theta", "constrained", "rotated_constrained")
    raise ValueError("unknown exact assignment reference family for this parent")


def raw_ridge_oof(run, retained_repo, held, task, config, readout_sha, config_sha):
    from score_four_stream_strong_oof import capacity

    folder = run / "strong_references" / task
    summary = folder / "summary.json"
    oof = prior.read_json(summary)
    history = retained_repo / config["output"] / task / "summary.json"
    historical = prior.read_json(history)
    raw = oof["raw"]
    replay = capacity.previous.OUT.relative_to(downstream.ROOT) / "repeat" / "predictions.csv.gz"
    sources = historical["identity"]["retained_sources"]
    if (oof["status"] != "completed" or oof["scope"] != TRAIN_ONLY or oof["task"] != task
            or oof["readout_code_sha256"] != readout_sha or oof["historical_readout_sha256"] != config_sha
            or historical["status"] != "completed" or historical["identity"]["task"] != task
            or historical["identity"]["config_sha256"] != config_sha
            or file_sha256(history) != raw["historical_receipt_sha256"]
            or sources[raw["source"]] != raw["source_sha256"]
            or historical["replay_scores_max_abs_diff"]["raw_ordered"] > config["readout"]["score_atol"]):
        raise ValueError(f"raw ordered OOF does not match the signed full readout for {task}")
    path = prior.checked_file(folder, "predictions.csv.gz", oof["outputs"]["predictions.csv.gz"])
    rows = pd.read_csv(path, dtype=DTYPES).query("method == 'raw_ordered'")
    parts = checked_held_ridge(rows, held, task, "outer_fold")
    return dict(**ridge_scale(parts), fits=dict(oof_receipt_sha256=file_sha256(summary),
               oof_predictions_sha256=file_sha256(path), historical_raw_receipt_sha256=file_sha256(history),
               historical_prediction_path=str(replay), historical_predictions_sha256=sources[str(replay)], raw=raw))


def checked_held_ridge(rows, held, task, fold_column):
    if set(rows[fold_column]) != set(FOLDS) or not rows.scope.eq("held_training_person").all():
        raise ValueError("ridge calibration must see exactly the registered held training folds")
    return pd.concat([ridge_margin_rows(rows.loc[rows[fold_column].eq(fold)],
                                        held[fold].loc[held[fold].task.eq(task)], task, "train") for fold in FOLDS],
                     ignore_index=True)


TRAIN_ONLY = dict(splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")


def assignment_ridge_policy(run, root, parent, arms, family):
    full = root / "complete_train"
    source = full / ("release.json" if family == "r10" else "summary.json")
    release = prior.read_json(source)
    if (release["status"] != "completed" or release["scope"] != TRAIN_ONLY or release["parent"] != parent
            or set(arms) - set(release["task_hard_ids"])):
        raise ValueError(f"full train assignment release is not signed for {parent}")
    if family == "r10":
        manifest = prior.checked_file(full, "summary.json", release["fit"]["fit_receipt_sha256"])
        fit = prior.read_json(manifest)
        if (fit["status"] != "completed" or fit["scope"] != TRAIN_ONLY or fit["parent"] != parent
                or fit["ancestor"] != release["tokenizer"] or set(release["hard_id_sha256"]) != set(arms)
                or fit["operator_sha256"] != release["fit"]["operator_sha256"]):
            raise ValueError(f"full train assignment release is not signed for {parent}")
        policy = dict(config_sha256=fit["config_sha256"], operator_sha256=fit["operator_sha256"],
                      physical_encoder=release["fit"]["encoder_sha256"])
    else:
        from score_four_stream_theta_constrained_assignment import config_hash, contract, select_site_mix

        cfg, _ = contract(parent)
        r10_root = assignment_reference_root(run, parent)
        previous = prior.read_json(r10_root / "complete_train/release.json")
        if (release["r12_config_sha256"] != config_hash(parent) or release["routing"] != cfg["task_routing"]
                or release["operator_sha256"] != file_sha256(select_site_mix.__code__.co_filename)
                or release["tokenizer"] != previous["tokenizer"] or release["R10_fit"] != previous["fit"]
                or release["task_hard_ids"]["theta"] != previous["task_hard_ids"]["theta"]
                or any(task_ids["mental_arithmetic"] != previous["task_hard_ids"]["theta"]["mental_arithmetic"]
                       for task_ids in release["task_hard_ids"].values())):
            raise ValueError(f"full train constrained release differs from the common MA or R12 policy for {parent}")
        prior.checked_file(full, "encoder.pt", release["files"]["encoder.pt"])
        prior.checked_file(full, "assignments.npz", release["files"]["assignments.npz"])
        policy = dict(config_sha256=release["r12_config_sha256"], operator_sha256=release["operator_sha256"],
                      physical_encoder=release["files"]["encoder.pt"], task_routing=release["routing"],
                      identical_r10_theta_ma=True)
    return release["tokenizer"], dict(**policy, dictionaries=release["tokenizer"]["dictionaries"],
               frozen_tokenizer=release["tokenizer"]["tokenizer_sha256"],
               full_train_release_sha256=file_sha256(source), full_train_grids=release["task_hard_ids"])


def assignment_ridge_oof(run, parent, held, ledger_sha, readout_sha, config_sha, family):
    root, arms = assignment_reference_source(run, parent, family)
    tokenizer, policy = assignment_ridge_policy(run, root, parent, arms, family)
    parts, origins = [], {}
    for fold in FOLDS:
        folder = root / "strong_references" / f"fold_{fold}"
        receipt_path = folder / "summary.json"
        receipt = prior.read_json(receipt_path)
        encoder_path = root / f"fold_{fold}" / "summary.json"
        encoder = prior.read_json(encoder_path)
        if (receipt["status"] != "completed" or receipt["scope"] != "held_training_person" or receipt["pilot"]
                or receipt["parent"] != parent or receipt["fold"] != fold or receipt["ledger_sha256"] != ledger_sha
                or set(receipt["grids"]) != set(arms) or encoder["scope"] != TRAIN_ONLY or encoder["fold"] != fold
                or encoder["config_sha256"] != policy["config_sha256"] or encoder["operator_sha256"] != policy["operator_sha256"]
                or encoder["tokenizer"] != tokenizer or receipt.get("family", "r10") != family
                or any(grid["readout_config_sha256"] != config_sha or grid["controls_implementation_sha256"] != readout_sha
                       or grid["dictionaries"] != encoder["tokenizer"]["dictionaries"]
                       or grid["assignment_receipt_sha256"] != file_sha256(encoder_path)
                       for grid in receipt["grids"].values())):
            raise ValueError(f"ordered ridge grid differs from its frozen policy for {parent}/{fold}")
        if family == "r12":
            base = assignment_reference_root(run, parent)
            base_grid = base / f"fold_{fold}" / "summary.json"
            base_reference = prior.read_json(base / "strong_references" / f"fold_{fold}" / "summary.json")["grids"]["theta"]
            actual = receipt["grids"]
            if (encoder["routing"] != policy["task_routing"] or encoder["prior_grid_sha256"] != file_sha256(base_grid)
                    or base_reference["assignment_receipt_sha256"] != encoder["prior_grid_sha256"]
                    or actual["theta"]["task_hard_ids"] != base_reference["task_hard_ids"]
                    or any(grid["task_hard_ids"]["mental_arithmetic"] != base_reference["task_hard_ids"]["mental_arithmetic"]
                           for grid in actual.values())):
                raise ValueError(f"R12 held ridge differs from its exact R10 theta MA routing for {parent}/{fold}")
        predictions = prior.checked_file(folder, "predictions.csv.gz", receipt["files"]["predictions.csv.gz"])
        parts.append(pd.read_csv(predictions, dtype=DTYPES))
        origins[fold] = dict(receipt_sha256=file_sha256(receipt_path), predictions_sha256=file_sha256(predictions),
                             grid_receipt_sha256=file_sha256(encoder_path), grids=receipt["grids"])
    pooled = pd.concat(parts, ignore_index=True)
    if set(pooled.arm) != set(arms) or set(pooled.task) != set(TASKS):
        raise ValueError("calibration is missing a registered arm or task")
    fits = {}
    for arm in arms:
        fits[arm] = {task: ridge_scale(checked_held_ridge(pooled.loc[pooled.arm.eq(arm) & pooled.task.eq(task)],
                                                        held, task, "fold")) for task in TASKS}
    return dict(fits=fits, policy=policy, source_folds=origins)


def fit_ordered_calibration(run, retained_repo, family="r10"):
    from score_four_stream_strong_oof import capacity, contract

    out = run / "strong_references"
    target = out / ("calibration.json" if family == "r10" else "calibration_r12.json")
    with owner_lock(out, target.stem):
        if target.exists():
            raise FileExistsError("the training-only ordered calibration is retained")
        _, config_path, config = contract()
        readout_sha, config_sha = file_sha256(capacity.__file__), file_sha256(config_path)
        held, _, ledger_sha = supports()
        shared = ({"raw": {task: raw_ridge_oof(run, retained_repo, held, task, config, readout_sha, config_sha)
                           for task in TASKS}} if family == "r10" else
                  {"shared_raw_calibration_sha256": file_sha256(out / "calibration.json")})
        exact = {parent: assignment_ridge_oof(run, parent, held, ledger_sha, readout_sha, config_sha, family)
                 for parent in ("original", "independent")}
        prior.save_json(target, dict(status="completed", scope=TRAIN_ONLY, ledger_sha256=ledger_sha,
                        scorer_sha256=file_sha256(__file__), controls_implementation_sha256=readout_sha,
                        readout_config_sha256=config_sha, temperature_range=TEMPERATURE_RANGE,
                        inverse_temperature_range=(1 / TEMPERATURE_RANGE[1], 1 / TEMPERATURE_RANGE[0]),
                        objective="class and participant balanced NLL, zero intercept on signed ordered ridge margin",
                        **shared, **{f"exact_{family}": exact}))
    return target


def calibrated_ridge_people(rows, support, task, fit, reference):
    values = ridge_margin_rows(rows, support, task, "validation")
    scale = fit["inverse_temperature"]
    lo, hi = (1 / TEMPERATURE_RANGE[1], 1 / TEMPERATURE_RANGE[0])
    if not lo <= scale <= hi or not np.isclose(scale * fit["temperature"], 1, atol=1e-12, rtol=0):
        raise ValueError("invalid frozen scalar on the ordered ridge margin")
    probabilities = temperature_rows(values, fit["temperature"])
    people, _ = prior.score_variant(probabilities, support, task)
    return people.assign(task=task, reference=reference, reference_lineage="train_person_oof_margin_scale")


def calibrated_ridge_references(run, plan, parent, grid, support, exact_rows, exact_provenance):
    """Score only signed historical and exact-grid coordinates at their frozen scales."""
    from score_four_stream_strong_oof import capacity, contract

    _, config_path, config = contract()
    from train_fixed_span_reader import PARENT

    common = dict(status="completed", scope=TRAIN_ONLY, ledger_sha256=file_sha256(PARENT / "events.csv"),
                  controls_implementation_sha256=file_sha256(capacity.__file__),
                  readout_config_sha256=file_sha256(config_path))

    def frozen_calibration(key, location):
        spec = plan[key]
        if spec["path"] != location:
            raise ValueError("unexpected frozen ordered calibration path")
        record = prior.read_json(prior.checked_file(run, location, spec["sha256"]))
        if any(record[field] != value for field, value in common.items()):
            raise ValueError("ordered calibration differs from the active training ledger or ridge family")
        return record, spec["sha256"]

    fit, raw_sha = frozen_calibration("ordered_calibration", "strong_references/calibration.json")
    stamp = (exact_provenance or {}).get("assignment_grid", {})
    family = "r12" if "task_routing" in stamp else "r10"
    if family == "r12":
        exact_scale, exact_sha = frozen_calibration("ordered_calibration_r12", "strong_references/calibration_r12.json")
        if exact_scale["shared_raw_calibration_sha256"] != raw_sha:
            raise ValueError("the R12 plan needs the same raw reference calibration as R10")
    else:
        exact_scale, exact_sha = fit, raw_sha
    verification = prior.read_json(prior.RETAINED / "verification.json")
    if verification["status"] != "completed":
        raise ValueError("the legacy raw source lacks its retained verification")
    raw_legacy = prior.checked_file(prior.RETAINED / parent, "predictions.csv.gz",
                                   verification["by_parent"][parent]["files"]["predictions.csv.gz"])
    legacy = pd.read_csv(raw_legacy, dtype=DTYPES).query("scope == 'people' and method == 'raw_ordered' and reader_seed == 0")
    exact = exact_scale[f"exact_{family}"].get(parent)
    training = (exact_provenance or {}).get("training_grid", {})
    expected_keys = ("operator_sha256", "frozen_tokenizer", "physical_encoder")
    if family == "r12":
        expected_keys += ("task_routing",)
    exact_matches = (exact is not None and exact_rows is not None and grid in exact["fits"] and stamp.get("arm") == grid
                     and all(stamp.get(field) == exact["policy"][field] for field in expected_keys)
                     and training.get("assignment_receipt_sha256") == exact["policy"]["full_train_release_sha256"]
                     and training.get("task_hard_ids") == exact["policy"]["full_train_grids"][grid]
                     and exact_provenance["dictionaries"] == exact["policy"]["dictionaries"]
                     and exact_provenance["readout_config_sha256"] == fit["readout_config_sha256"]
                     and exact_provenance["controls_implementation_sha256"] == fit["controls_implementation_sha256"])
    parts, status = [], {}
    raw_files = {}
    for task in TASKS:
        expected = support.loc[support.task.eq(task)]
        if expected.empty:
            continue
        raw = fit["raw"][task]
        source = raw["fits"]
        filename = source["historical_prediction_path"]
        if filename not in raw_files:
            archived = prior.checked_file(downstream.ROOT, filename, source["historical_predictions_sha256"])
            ids = pd.read_csv(archived, dtype=DTYPES)
            raw_files[filename] = ids.loc[ids.scope.eq("people") & ids.method.eq("raw_ordered")]
        rows = raw_files[filename].loc[raw_files[filename].task.eq(task)]
        current = legacy.loc[legacy.task.eq(task)]
        columns = [f"score_{label}" for label in downstream.TASK_LABELS[task]]
        archived_scores = rows.set_index("id").sort_index()
        legacy_scores = current.set_index("id").sort_index()
        same = (archived_scores.index.equals(legacy_scores.index)
                and archived_scores.prediction.equals(legacy_scores.prediction)
                and np.allclose(archived_scores[columns], legacy_scores[columns], rtol=0,
                                atol=config["readout"]["score_atol"]))
        status[task] = dict(raw_ordered_calibrated="compatible" if same else "archived raw ridge margins differ",
                            local_hard_id_fusion__full_calibrated="compatible" if exact_matches else
                            "full exact grid has no verified matching OOF scale")
        if same:
            parts.append(calibrated_ridge_people(rows, expected, task, raw, "raw_ordered_calibrated"))
        if exact_matches:
            parts.append(calibrated_ridge_people(exact_rows.loc[exact_rows.task.eq(task)], expected, task,
                                                 exact["fits"][grid][task], "local_hard_id_fusion__full_calibrated"))
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["task", "reference"]),
            dict(ordered_calibration_sha256=raw_sha, exact_grid_calibration_sha256=exact_sha,
                 exact_grid_family=family, legacy_prediction_sha256=file_sha256(raw_legacy), status=status))


def fit_assignment_reference(run, parent, fold, pilot=False, family="r10"):
    """Fit the same ordered readout separately on each signed assignment grid."""
    from four_stream_dynamics_panel import load_panel
    from train_four_stream_local_dynamics import load_local_panel

    if fold not in FOLDS or (pilot and fold != 0):
        raise ValueError("the assignment reference requires an outer training fold")
    support, _, ledger_sha256 = supports()
    root, arms = assignment_reference_source(run, parent, family)
    release = root / f"fold_{fold}"
    folder = root / "strong_references"
    if pilot:
        folder /= "pilot"
    destination = folder / f"fold_{fold}"
    with owner_lock(destination):
        summary_path = destination / "summary.json"
        if summary_path.exists():
            raise FileExistsError(f"the ordered assignment reference is already retained: {destination}")
        started = time.monotonic()
        original = load_panel(parent, "candidate")
        outputs, grids = [], {}
        for arm in ("nearest",) if pilot else arms:
            panel = load_local_panel(parent, "candidate", original, release, expected_fold=fold, assignment_arm=arm)
            tables, identity = ordered_grid_reference(panel, support[fold], fold)
            outputs.append([frame.assign(arm=arm, fold=fold) for frame in tables])
            identity["assignment_receipt_sha256"] = panel[-1]["assignment_receipt_sha256"]
            grids[arm] = identity
            print(f"{parent} fold {fold} {arm} ordered-ridge replay elapsed {time.monotonic() - started:.1f}s", flush=True)
        names = ("people.csv", "predictions.csv.gz", "tuning.csv")
        for name, frames in zip(names, zip(*outputs, strict=True), strict=True):
            prior.save_csv(destination / name, pd.concat(frames, ignore_index=True))
        receipt = dict(status="completed", parent=parent, fold=fold, pilot=pilot, family=family,
                       scope="held_training_person",
                       ledger_sha256=ledger_sha256, release=str(release.relative_to(run)), grids=grids,
                       invocation=os.environ.get("INVOCATION_ID"), elapsed_seconds=time.monotonic() - started,
                       scorer_sha256=file_sha256(__file__),
                       files={name: file_sha256(destination / name) for name in names})
        prior.save_json(summary_path, receipt)
    return receipt


def summarize_assignment_reference(run, parent, family="r10"):
    """Pair actual assignment readouts on shared events against the static nested controls."""
    support, _, ledger_sha256 = supports()
    source, arms = assignment_reference_source(run, parent, family)
    root = source / "strong_references"
    frames, folds = [], {}
    for fold in FOLDS:
        folder = root / f"fold_{fold}"
        summary_path = folder / "summary.json"
        receipt = prior.read_json(summary_path)
        if (receipt["status"] != "completed" or receipt["scope"] != "held_training_person"
                or receipt["ledger_sha256"] != ledger_sha256 or receipt["parent"] != parent
                or receipt["fold"] != fold or receipt["pilot"] or set(receipt["grids"]) != set(arms)
                or receipt.get("family", "r10") != family):
            raise ValueError(f"invalid signed assignment reference from {folder}")
        release = run / receipt["release"] / "summary.json"
        if any(file_sha256(release) != grid["assignment_receipt_sha256"] for grid in receipt["grids"].values()):
            raise ValueError(f"the assignment release changed for fold {fold}")
        predictions = pd.read_csv(prior.checked_file(folder, "predictions.csv.gz", receipt["files"]["predictions.csv.gz"]),
                                  dtype=DTYPES)
        for (task, arm), part in predictions.groupby(["task", "arm"]):
            expected = support[fold].loc[support[fold].task.eq(task)]
            stats = downstream.event_scores(part, expected, task).reset_index()
            frames.append(stats.assign(task=task, arm=arm, fold=fold, nll=np.nan, brier=np.nan, confidence=np.nan))
        folds[fold] = file_sha256(summary_path)
    people = pd.concat(frames, ignore_index=True)
    expected = {(task, arm, fold) for task in TASKS for arm in arms for fold in FOLDS}
    if set(people[["task", "arm", "fold"]].drop_duplicates().itertuples(index=False, name=None)) != expected:
        raise ValueError("incomplete assignment readout roster")
    pairs, summaries, retained = [], [], {}
    margins = statistics_margins()
    for task in TASKS:
        static, _, retained[task] = nested_reference_scores(run, support, task)
        results = {arm: data for arm, data in people.loc[people.task.eq(task)].groupby("arm")}
        prior_id = "prior_D1_hard_ordered" if parent == "original" else "prior_original_D1_hard_ordered"
        for arm, candidate in results.items():
            comparisons = {"raw_ordered": static["raw_ordered"], prior_id: static["hard_ordered"]}
            if arm == ("theta" if family == "r10" else "constrained"):
                comparisons.update({name: data for name, data in results.items() if name != arm})
            for name, frame in comparisons.items():
                tags = dict(parent=parent, task=task, arm=arm, reference=name)
                paired, summary = compare(candidate, frame, margins, tags)
                pairs.append(paired.merge(candidate[[*downstream.PERSON_COLUMNS, "fold"]],
                                          on=downstream.PERSON_COLUMNS, validate="one_to_one"))
                summaries.append(summary)
    contrasts = pd.DataFrame(summaries)
    with owner_lock(root, "aggregate"):
        version = "_v2" if family == "r12" else ""
        summary_path = root / f"summary{version}.json"
        if summary_path.exists():
            raise FileExistsError(f"the assignment contrasts are already retained: {summary_path}")
        files = {f"paired_people{version}.csv": pd.concat(pairs, ignore_index=True), f"contrasts{version}.csv": contrasts}
        old = root / "summary.json"
        if version and old.exists():
            archived = prior.checked_file(root, "people.csv", prior.read_json(old)["files"]["people.csv"])
            pd.testing.assert_frame_equal(people.reset_index(drop=True), pd.read_csv(archived, dtype=DTYPES),
                                          check_exact=False, atol=1e-12)
        else:
            files["people.csv"] = people
        for name, table in files.items():
            prior.save_csv(root / name, table)
        result = dict(status="completed", scope="held_training_person", parent=parent, family=family,
                      ledger_sha256=ledger_sha256, fold_receipts=folds, retained_controls=retained,
                      files={name: file_sha256(root / name) for name in {*files, "people.csv"}})
        if version and old.exists():
            result["supersedes"] = {old.name: file_sha256(old)}
        prior.save_json(summary_path, result)
    print(contrasts[["arm", "reference", "task", "delta_ba", "positive_people"]].to_string(index=False))
    return result


def assignment_orientation_comparison(run):
    """Compare R10 offset heads with the frozen deployable R9 orientation on the same WG events."""
    task = "wg"
    epoch = 8
    seeds = (1201, 1217)
    scope = {"splits": ["train"], "validation": "forbidden", "test": "forbidden", "protected": "forbidden"}
    baseline = run / "centered_eeg_offset" / "orientation_bridge"
    assignment = run / "theta_assignment" / "downstream"
    base_receipt = prior.read_json(baseline / "summary.json")
    if (base_receipt["status"] != "completed" or base_receipt["scope"] != scope
            or base_receipt["epoch"] != epoch or base_receipt["task"] != task):
        raise ValueError("the R9 orientation reference must use the frozen eight-epoch WG train folds")
    name = "predictions.csv.gz"
    replay = pd.read_csv(prior.checked_file(baseline, name, base_receipt["files"][name]), dtype=DTYPES)
    roster = {"measured_hard": "r9_measured_weights_hard_theta",
              "hard_hard": "r9_hard_weights_hard_theta", "nominal8": "r9_calibrated_no_residual"}
    candidates = ("theta_teacher", "theta_estimated", "theta_ordinary")
    supports_by_fold, _, ledger_sha256 = supports()
    margins = statistics_margins()
    pairs, summaries, receipts = [], [], {}
    for seed in seeds:
        frames = {}
        for fold in FOLDS:
            folder = assignment / "fit" / f"seed_{seed}" / f"fold_{fold}"
            path = folder / "summary.json"
            receipt = prior.read_json(path)
            if (receipt["status"] != "completed" or receipt["scope"] != scope
                    or (receipt["epoch"], receipt["seed"], receipt["fold"]) != (epoch, seed, fold)):
                raise ValueError(f"the R10 replay does not bind the eight-epoch held cell {seed}/{fold}")
            emitted = pd.read_csv(prior.checked_file(folder, name, receipt["files"][name]), dtype=DTYPES)
            receipts[f"{seed}/{fold}"] = file_sha256(path)
            expected = supports_by_fold[fold].loc[lambda frame: frame.task.eq(task)]
            base = replay.loc[replay.task.eq(task) & replay.seed.eq(seed) & replay.fold.eq(fold)
                              & replay["mode"].eq("calibrated") & replay.method.isin(roster)].copy()
            base["method"] = base.method.map(roster)
            methods = pd.concat((base, emitted.loc[emitted.task.eq(task) & emitted.method.isin(candidates)]),
                                ignore_index=True)
            if set(methods.method) != {*candidates, *roster.values()}:
                raise ValueError(f"the frozen cross-source comparator roster is incomplete in {seed}/{fold}")
            for method, events in methods.groupby("method"):
                trusted = probability_rows(events, "train", task, fused_only=True)
                people, _ = prior.score_variant(trusted, expected, task)
                frames.setdefault(method, []).append(people.assign(fold=fold))
        joined = {method: pd.concat(parts, ignore_index=True) for method, parts in frames.items()}
        for method in candidates:
            for reference in roster.values():
                tags = dict(task=task, arm=method, reference=reference, seed=seed, epoch=epoch)
                paired, summary = compare(joined[method], joined[reference], margins, tags)
                pairs.append(paired.merge(joined[method][[*downstream.PERSON_COLUMNS, "fold"]],
                                          on=downstream.PERSON_COLUMNS, validate="one_to_one"))
                summaries.append(summary)
    paired = pd.concat(pairs, ignore_index=True)
    repeats, compared = repeat_contrasts(paired, ["task", "arm", "reference", "epoch"], margins, ("fold",))
    contrasts = pd.DataFrame([*summaries, *compared])
    output = assignment / "r9_orientation_comparison"
    with owner_lock(output):
        summary_path = output / "summary.json"
        if summary_path.exists():
            raise FileExistsError("the R10 versus R9 cross-source comparison is already retained")
        outputs = {"paired_people.csv": pd.concat([paired, *repeats], ignore_index=True), "contrasts.csv": contrasts}
        for filename, frame in outputs.items():
            prior.save_csv(output / filename, frame)
        result = dict(status="completed", scope=scope, task=task, epoch=epoch, ledger_sha256=ledger_sha256,
                      r9_receipt_sha256=file_sha256(baseline / "summary.json"), r10_fit_receipts=receipts,
                      files={filename: file_sha256(output / filename) for filename in outputs})
        prior.save_json(summary_path, result)
    print(contrasts[["arm", "reference", "seed", "delta_ba", "delta_nll", "positive_people"]].to_string(index=False))
    return result


def calibration_temperatures(run, job, ledger_sha256, fit_receipt):
    path = named_artifact(run, "calibration", job["calibration"])
    receipt = prior.read_json(path)
    fields = ["parent", "arm", "seed", "epoch"]
    if (receipt["status"] != "completed" or receipt["scope"] != "held_training_person"
            or any(receipt[field] != job[field] for field in fields)
            or receipt["tag"] != job.get("tag", "") or receipt["ledger_sha256"] != ledger_sha256
            or file_sha256(path) != job["calibration_sha256"]
            or not calibration_panel_matches(receipt["fit_receipts"], fit_receipt)):
        raise ValueError(f"calibrator differs from the frozen fit identity: {path}")
    temperatures = {row["task"]: row["temperature"] for row in receipt["fit_on_all_training_oof"]}
    if set(temperatures) != set(TASKS):
        raise ValueError("calibrator does not cover both registered tasks")
    selected = job.get("calibrate_tasks", [])
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(TASKS):
        raise ValueError("calibrated tasks must be frozen explicitly")
    return {task: temperatures[task] for task in selected}, file_sha256(path)


def fit_hard_ids(receipt):
    panel = receipt["identity"].get("panel", {})
    ids = panel.get("task_hard_ids", {})
    return {task: row["sha256"] for task, row in ids.items()}


def calibration_panel_matches(held, full):
    parent = full["identity"]["panel"]
    for receipt in held:
        panel = receipt["identity"]["panel"]
        if "local_tokenizer" in parent:
            local = panel.get("local_tokenizer", {})
            if (str(receipt["fold"]) != local.get("fold") or parent["origin"] != panel.get("origin")
                    or parent["intervention"] != panel.get("intervention")):
                return False
        elif (parent["tokenizer_sha256"] != panel["tokenizer_sha256"]
              or parent["dictionaries"] != panel["dictionaries"]
              or fit_hard_ids(full) != fit_hard_ids(receipt)):
            return False
    return True


def development_comparisons(people, controls, receipts, candidates, planned_references, local_references, margins,
                            matched_baselines=BASELINES):
    frames, rows = [], []
    fused = people.loc[people.output.eq("fused")]
    for (parent, arm, seed, task, variant), frame in fused.groupby(["parent", "arm", "seed", "task", "variant"]):
        if arm not in candidates:
            continue
        references, expected_ids, _ = controls[parent]
        retained = references.loc[references.task.eq(task) & references.reference_seed.isin((0, seed))]
        references = {name: groups for name, groups in retained.groupby("reference")}
        actual_ids = fit_hard_ids(receipts[(parent, arm, seed)])
        matches = actual_ids.get(task) == expected_ids[task]["sha256"]
        if not matches:
            name = "hard_id_fusion__full"
            references["prior_" + name] = references.pop(name)
        local = local_references.get((parent, arm, seed))
        if local is not None:
            references["local_hard_id_fusion__full"] = local.loc[local.task.eq(task)]
        required = planned_references[(parent, arm, seed)]
        for name in {*BASELINES, *matched_baselines, *required, LOCAL_CONTROLS.get(arm)}:
            if name is None or name == arm:
                continue
            comparable = fused.loc[fused.parent.eq(parent) & fused.arm.eq(name) & fused.task.eq(task)
                                   & fused.seed.eq(seed)]
            ref_variant = variant if variant in set(comparable.variant) else "unadjusted"
            reference = comparable.loc[comparable.variant.eq(ref_variant)]
            if len(reference):
                references[name] = reference
            elif name in required:
                raise ValueError(f"the final freeze's comparison {name} is absent for {parent}/{arm}/{seed}")
        if variant == "temperature":
            references["same_reader_unadjusted"] = fused.loc[
                fused.parent.eq(parent) & fused.arm.eq(arm) & fused.task.eq(task) & fused.seed.eq(seed)
                & fused.variant.eq("unadjusted")]
        for name, reference in sorted(references.items()):
            lineage = reference.reference_lineage.iloc[0] if "reference_lineage" in reference else "v5"
            if name.startswith("prior_hard_id"):
                lineage = "verified_prior_hard_ids"
            tags = dict(parent=parent, arm=arm, seed=seed, task=task, variant=variant, reference=name,
                        reference_lineage=lineage,
                        reference_variant=reference.variant.iloc[0] if "variant" in reference else "historical")
            paired, summary = compare(frame, reference, margins, tags)
            frames.append(paired)
            rows.append(summary)
    if not rows:
        raise ValueError("none of the frozen candidates were scored")
    paired = pd.concat(frames, ignore_index=True)
    group_keys = ["parent", "arm", "task", "variant", "reference", "reference_lineage", "reference_variant"]
    repeats, repeat_summaries = repeat_contrasts(paired, group_keys, margins)
    return pd.concat([paired, *repeats], ignore_index=True), pd.DataFrame([*rows, *repeat_summaries])


def frozen_jobs(plan):
    jobs = plan["jobs"]
    candidates = set(plan["candidates"])
    matched_baselines = tuple(plan.get("matched_baselines", BASELINES))
    if matched_baselines not in (BASELINES, HISTORICAL_BASELINES):
        raise ValueError("matched baselines must be the registered 8D and 32D reader pair at one exposure")
    keys = [(job["parent"], fit_label(job["arm"], job.get("tag", "")), job["seed"]) for job in jobs]
    if (not jobs or not candidates or len(keys) != len(set(keys)) or any(
        job["parent"] not in ("original", "independent") or not isinstance(job["epoch"], int) or job["epoch"] <= 0
        for job in jobs
    )):
        raise ValueError("final freeze needs unique parent, arm, seed and valid epoch for each job")
    if candidates - {arm for _, arm, _ in keys}:
        raise ValueError("a frozen candidate is missing its job")
    epochs = {key: job["epoch"] for key, job in zip(keys, jobs, strict=True)}
    for (parent, label, seed), epoch in epochs.items():
        if label in candidates and any(epochs.get((parent, arm, seed)) != epoch for arm in matched_baselines):
            raise ValueError("the final freeze requires both registered widths at the candidate's exposure")
    return jobs, candidates, matched_baselines


def check_development_fit(plan, plan_sha256, job, receipt):
    identity = receipt["identity"]
    planned = dict(
        development_plan_sha256=plan_sha256,
        config_sha256=plan["base_config_sha256"],
        phase_config=job.get("phase_config"),
        phase_config_sha256=job.get("phase_config_sha256"),
        phase_arm_owner=job.get("phase_arm_owner"),
        sources=job["reader_sources"],
        local_tokenizer=job.get("local_tokenizer"),
        assignment_arm=job.get("assignment_arm"),
    )
    trainer = "experiments/scripts/train_four_stream_dynamics.py"
    if (receipt["epoch"] != job["epoch"] or identity.get("sources", {}).get(trainer) != plan["trainer_sha256"]
            or identity.get("panel", {}).get("tokenizer_sha256") != job["tokenizer_sha256"]
            or any(identity.get(key) != value for key, value in planned.items())):
        raise ValueError("the complete reader fit differs from the freeze's exposure, code or data provenance")
    historical = identity.get("reused_v4", {})
    if (historical.get("folder") != job.get("v4_fit")
            or historical.get("checkpoint_sha256") != job.get("v4_checkpoint_sha256")):
        raise ValueError("the complete reader fit uses a different historical checkpoint than the freeze")


def development(run):
    freeze = run / "final_freeze.json"
    plan = prior.read_json(freeze)
    freeze_sha256 = file_sha256(freeze)
    jobs, candidates, matched_baselines = frozen_jobs(plan)
    _, ledger, ledger_sha256 = supports()
    support = downstream.validation_support(ledger)
    references = {parent: reference_data(parent, support) for parent in sorted({job["parent"] for job in jobs})}
    people, errors, confusion, failure_cases, receipts = [], [], [], [], {}
    planned_references, local_references, fitted_local = {}, {}, {}
    for job in jobs:
        tag = job.get("tag", "")
        label = fit_label(job["arm"], tag)
        tags = dict(parent=job["parent"], arm=label, seed=job["seed"], epoch=job["epoch"])
        replay, receipt = read_fit(run, job["parent"], job["arm"], job["seed"], None, tag)
        check_development_fit(plan, freeze_sha256, job, receipt)
        raw = replay.loc[replay.epoch.eq(job["epoch"])]
        scored, trusted = score_snapshot(raw, support, "validation")
        people.append(scored.assign(**tags, variant="unadjusted"))
        for (task, out), frame in trusted.groupby(["task", "output"]):
            expected = support.loc[support.task.eq(task)]
            _, counts = prior.score_variant(frame, expected, task)
            confusion.append(counts.assign(**tags, task=task, output=out, variant="unadjusted"))
        for task, frame in trusted.groupby("task"):
            errors.append(prior.decision_errors(frame, task).assign(**tags))
        variants = [("unadjusted", trusted)]
        if "calibration" in job:
            temperatures, sha256 = calibration_temperatures(run, job, ledger_sha256, receipt)
            receipt["calibration_sha256"] = sha256
            for task, temperature in temperatures.items():
                frame = trusted.loc[trusted.task.eq(task) & trusted.output.eq("fused")]
                adjusted = temperature_rows(frame, temperature)
                expected = support.loc[support.task.eq(task)]
                scores, counts = prior.score_variant(adjusted, expected, task)
                people.append(scores.assign(**tags, task=task, output="fused", variant="temperature"))
                confusion.append(counts.assign(**tags, task=task, output="fused", variant="temperature"))
                variants.append(("temperature", adjusted))
        for variant, frame in variants:
            fails = frame.loc[frame.prediction.ne(frame.condition)].copy()
            fails["prob_predicted"] = np.where(fails.prediction.eq("BL"), 1 - fails.prob_active, fails.prob_active)
            failure_cases.append(fails[[*downstream.EVENT_COLUMNS, "output", "prediction", "prob_predicted"]]
                                 .assign(**tags, variant=variant))
        key = job["parent"], label, job["seed"]
        receipts[key] = receipt
        planned_references[key] = job.get("references", [])
        if label in candidates and job.get("local_tokenizer"):
            local_key = job["parent"], job["local_tokenizer"], job.get("assignment_arm")
            if local_key not in fitted_local:
                fitted_local[local_key] = exact_local_reference(job, receipt, support)
            local_references[key] = fitted_local[local_key][0][0]
    verify_matching_draws(receipts.values(), max(job["epoch"] for job in jobs))
    by_person = pd.concat(people, ignore_index=True)
    paired, comparisons = development_comparisons(by_person, references, receipts, candidates, planned_references,
                                                 local_references, statistics_margins(), matched_baselines)
    summary = (by_person.groupby(["parent", "arm", "seed", "epoch", "task", "output", "variant"], as_index=False)
               .agg(people=("subject", "size"), events=("events", "sum"), **{m: (m, "mean") for m in METRICS}))
    output = run / "evaluation"
    c5_controls = c5_reference()
    with owner_lock(output, "confirm"):
        summary_path = output / "summary.json"
        if summary_path.exists():
            raise FileExistsError(f"development scoring is already frozen: {summary_path}")
        artifacts = {
            "people.csv": by_person,
            "scores.csv": summary,
            "paired_people.csv": paired,
            "contrasts.csv": comparisons,
            "declined_people.csv": paired.loc[paired.declined_ba],
            "misclassifications.csv": pd.concat(failure_cases, ignore_index=True),
            "confusion.csv": pd.concat(confusion, ignore_index=True),
            "head_errors.csv": pd.concat(errors, ignore_index=True),
            "retained_controls.csv": pd.concat([values[0] for values in references.values()], ignore_index=True),
        }
        if fitted_local:
            for index, kind in enumerate(("people", "predictions", "tuning")):
                artifacts[f"local_hard_id_reference_{kind}.csv"] = pd.concat([
                    frames[index].assign(parent=parent, local_tokenizer=tokenizer, assignment_arm=assignment_arm)
                    for (parent, tokenizer, assignment_arm), (frames, _) in fitted_local.items()
                ], ignore_index=True)
        for name, frame in artifacts.items():
            prior.save_csv(output / name, frame)
        payload = dict(status="completed", scope="reused public development, complete-window offline association",
                       independent_people_from_reader_or_parent_repeats=0, ledger_sha256=ledger_sha256,
                       matched_baselines=list(matched_baselines),
                       final_freeze_sha256=freeze_sha256, scoring_implementation_sha256=file_sha256(__file__),
                       receipts=list(receipts.values()), c5_positive_controls=c5_controls,
                       local_hard_id_references=[
                           dict(parent=parent, local_tokenizer=tokenizer, assignment_arm=assignment_arm, **source)
                           for (parent, tokenizer, assignment_arm), (_, source) in fitted_local.items()],
                       retained_reference_sha256={parent: values[2] for parent, values in references.items()},
                       outputs={name: file_sha256(output / name) for name in artifacts})
        prior.save_json(summary_path, payload)
    return payload



def source_revision(repo):
    """Resolve the recorded source tree or recover a commit with its exact tracked blobs."""
    cfg_path = Path("experiments/configs/physiology_semantic_tokenizer/four_stream_dynamics_v1.yaml")
    predecessor = yaml.safe_load((repo / cfg_path).read_text())["base_commit"]
    reachable = subprocess.check_output(
        ["git", "rev-list", "--reverse", f"{predecessor}..HEAD"], cwd=repo, text=True,
    ).splitlines()

    @lru_cache(maxsize=None)
    def blob_hash(commit, path):
        result = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo, capture_output=True)
        return None if result.returncode else sha256(result.stdout).hexdigest()

    @lru_cache(maxsize=None)
    def resolve(proofs, recorded):
        order = [recorded] + reachable if recorded else reachable
        for commit in order:
            if all(blob_hash(commit, path) == digest for path, digest in proofs):
                return commit, "recorded" if commit == recorded else "recovered"
        return "", "unresolved"

    def revision(identity):
        # Test the fitter first, avoiding unnecessary blob reads on irrelevant commits.
        fitter = "experiments/scripts/train_four_stream_dynamics.py"
        sources = dict(identity["sources"])
        proofs = [(fitter, sources.pop(fitter)), (str(cfg_path), identity["config_sha256"]), *sorted(sources.items())]
        if "phase_config" in identity:
            proofs.append((identity["phase_config"], identity["phase_config_sha256"]))
        if "phase_arm_owner" in identity:
            owner = identity["phase_arm_owner"]
            proofs.append((owner["path"], owner["sha256"]))
        if "complete_training_config" in identity:
            proofs.append((identity["complete_training_config"], identity["complete_training_config_sha256"]))
        return resolve(tuple(proofs), identity.get("source_head"))

    return revision


def register(run):
    """Publish the bounded reader fit index; each receipt remains the owner of its fit."""
    revision = source_revision(prior.ROOT)
    found = sorted({
        path
        for parent in ("original", "independent")
        for scope in ("fold_*", "complete", "complete_train")
        for path in (run / "reader" / parent).glob(f"*/seed_*/{scope}/fit.json")
    })
    if not found:
        raise ValueError("no completed formal reader fits found")
    rows = []
    for path in found:
        receipt = prior.read_json(path)
        identity = receipt["identity"]
        parent, arm, tag, seed, fold = (identity[name] for name in ("parent", "arm", "tag", "seed", "fold"))
        train_only = identity["scope"] == "complete_training_person"
        expected_folder = fit_folder(run, parent, arm, seed, fold, tag)
        if train_only:
            expected_folder = expected_folder.with_name("complete_train")
        if receipt["status"] != "completed" or path.parent != expected_folder or (train_only and fold is not None):
            raise ValueError(f"misplaced or incomplete reader fit: {path}")
        epoch, files = receipt["epochs"], receipt["files"]
        for name in ("curves.csv", "draws.csv"):
            prior.checked_file(path.parent, name, files[name])
        if fold is None:
            prior.checked_file(path.parent, f"model_epoch_{epoch}.pt", files[f"model_epoch_{epoch}.pt"])
            if not train_only:
                prior.checked_file(path.parent, "predictions.csv", files["predictions.csv"])
        split = "complete_train" if train_only else "complete" if fold is None else str(fold)
        if train_only:
            command = [".venv/bin/python", "experiments/scripts/fit_four_stream_assignment_full_reader.py",
                       "--parent", parent, "--arm", arm, "--seed", str(seed)]
            options = (("--assignment-arm", "assignment_arm"), ("--grid-family", "grid_family"))
        else:
            command = [".venv/bin/python", "experiments/scripts/train_four_stream_dynamics.py", "fit",
                       "--parent", parent, "--arm", arm, "--seed", str(seed), "--epochs", str(epoch), "--fold", split]
            options = (("--tag", "tag"), ("--local-tokenizer", "local_tokenizer"),
                       ("--phase-config", "phase_config"), ("--assignment-arm", "assignment_arm"))
        for option, key in options:
            if identity.get(key):
                command.extend((option, identity[key]))
        legacy = identity.get("reused_v4", {})
        if legacy:
            command.extend(("--v4-fit", legacy["folder"]))
        panel = identity["panel"]
        source_commit, source_resolution = revision(identity)
        row = dict(
            status=receipt["status"], parent=parent, arm=arm, tag=tag, fold=split, seed=seed, epoch=epoch,
            scope=identity["scope"], assignment_arm=identity.get("assignment_arm"),
            assignment_receipt_sha256=panel.get("assignment_receipt_sha256"), decision_config_sha256=identity["config_sha256"],
            phase_config=identity.get("phase_config"), phase_config_sha256=identity.get("phase_config_sha256"),
            complete_training_config_sha256=identity.get("complete_training_config_sha256"),
            development_plan_sha256=identity.get("development_plan_sha256"), tokenizer_sha256=panel["tokenizer_sha256"],
            dictionaries=json.dumps(panel["dictionaries"], sort_keys=True),
            auxiliary_targets_sha256=identity.get("auxiliary_targets_sha256"),
            physical_targets_sha256=identity.get("physical_fit", {}).get("target_receipt_sha256"),
            reader_checkpoint_sha256=files[f"model_epoch_{epoch}.pt"], draws_sha256=files["draws.csv"],
            curves_sha256=files["curves.csv"], predictions_sha256=files.get("predictions.csv"),
            fit_receipt=str(path.relative_to(run)), fit_receipt_sha256=file_sha256(path),
            active_parameters=receipt["active_parameters"], elapsed_seconds=receipt["elapsed_seconds"],
            gpu=receipt["gpu"], supervisor_invocation=receipt["invocation"],
            source_commit=source_commit, source_resolution=source_resolution, source_head=identity.get("source_head"),
            reused_checkpoint_sha256=legacy.get("checkpoint_sha256"), reused_fit_sha256=legacy.get("fit_sha256"),
            reused_fit_invocation=legacy.get("fit_invocation"), reused_fit_elapsed_seconds=legacy.get("fit_elapsed_seconds"),
            reproduce="PYTHONPATH=. " + shlex.join(command),
        )
        for task, support in receipt["support"].items():
            row.update({f"{task}_{name}": value for name, value in support.items()})
            row[f"{task}_hard_ids_sha256"] = panel["task_hard_ids"][task]["sha256"]
        rows.append(row)
    for path in sorted((run / "operations").glob("*.log")):
        log = path.read_text(errors="replace")
        entrypoints = ("train_four_stream_dynamics.py", "fit_four_stream_assignment_full_reader.py")
        failure = "Traceback (most recent call last):" in log or any(f"{name}: error:" in log for name in entrypoints)
        if failure and any(name in log for name in entrypoints):
            rows.append(dict(status="supervisor_log_failure", failure_log=str(path.relative_to(run)),
                             failure_log_sha256=file_sha256(path)))
    output = run / "experiment_register.csv"
    with owner_lock(run, "experiment_register"):
        prior.save_csv(output, pd.DataFrame(rows).convert_dtypes())
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "strong", "assignment-strong", "assignment-pair", "assignment-orientation",
                                          "ordered-calibration", "calibrate", "confirm", "register"])
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--retained-repo", type=Path, default=downstream.ROOT)
    parser.add_argument("--name")
    parser.add_argument("--parent", choices=["original", "independent"], default="original")
    parser.add_argument("--arm", action="append", type=parse_spec, help="trainer arm or arm:tag")
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--landmark", action="append", type=int)
    parser.add_argument("--epoch-from")
    parser.add_argument("--arm-epoch", action="append", default=[], metavar="ARM=EPOCH")
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--assignment-family", choices=["r10", "r12"], default="r10")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--compare", action="append", default=[], metavar="ARM=REFERENCE")
    args = parser.parse_args()
    if args.stage == "register":
        print(register(args.run))
        return
    if args.stage == "confirm":
        result = development(args.run)
        print(f"scored {len(result['receipts'])} frozen development fits in {args.run / 'evaluation'}")
        return
    if args.stage == "assignment-strong":
        fit_assignment_reference(args.run, args.parent, args.fold, args.pilot, args.assignment_family)
        return
    if args.stage == "assignment-pair":
        summarize_assignment_reference(args.run, args.parent, args.assignment_family)
        return
    if args.stage == "ordered-calibration":
        print(fit_ordered_calibration(args.run, args.retained_repo, args.assignment_family))
        return
    if args.stage == "assignment-orientation":
        if args.parent != "original":
            parser.error("the retained orientation bridge covers the original parent")
        assignment_orientation_comparison(args.run)
        return
    if args.name is None or not args.arm:
        parser.error("this stage needs --name and --arm")
    if args.stage == "strong":
        strong_held_comparison(args.run, args.name, args.arm)
        return
    seeds = args.seed or [1201]
    if len(seeds) != len(set(seeds)):
        parser.error("reader seeds must be unique")
    if args.stage == "select":
        extra = [comparison.split("=", maxsplit=1) for comparison in args.compare]
        if any(len(pair) != 2 for pair in extra):
            parser.error("paired comparisons take the form ARM=REFERENCE")
        try:
            overrides = dict((arm, int(epoch)) for arm, epoch in (
                item.split("=", maxsplit=1) for item in args.arm_epoch))
        except ValueError:
            parser.error("different-budget arms take the form ARM=EPOCH")
        if len(overrides) != len(args.arm_epoch):
            parser.error("each different-budget arm needs one epoch")
        selection(args.run, args.name, args.parent, args.arm, seeds, args.landmark or [1, 2, 4], args.epoch_from,
                  extra, overrides)
    else:
        if len(args.arm) != 1 or len(seeds) != 1 or args.epoch is None:
            parser.error("calibration needs one arm, one seed and a frozen epoch")
        calibration(args.run, args.name, args.parent, args.arm[0], seeds[0], args.epoch)


if __name__ == "__main__":
    main()
