"""From-scratch, phase-aware task readers on the existing public MA/WG panel."""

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
from sklearn.metrics import f1_score
import torch
from torch.nn import functional as F
import yaml

import evaluate_four_stream_readout_capacity as ridge
from evaluate_four_stream_tasks import raw_features
from run_dual_component_tokenizer import owner_lock
import train_fixed_span_reader as fixed
from train_four_stream_ordered_tasks import EVENT_COLUMNS, event_probabilities, ordered_draws
from src.foundation import open_task_reader as implementation
from src.foundation.typed_span import observed_view
from src.utils.io import file_sha256, save_npz_atomic, write_json


DEFAULT = fixed.CONFIG.with_name("open_task_v1.yaml")
OUTPUT = fixed.ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v4/task"
TASKS = {"mental_arithmetic": {"dataset": "eeg_fnirs_single_trial", "labels": ["BL", "MA"]},
         "wg": {"dataset": "simultaneous_eeg_nirs", "labels": ["BL", "WG"]}}
ARMS = ("late_full", "cross_full", "late_dropout", "cross_dropout", "eeg_only", "hb_only")
VIEWS = {"full": (True, True), "eeg": (True, False), "hb": (False, True)}
PERSON = ["dataset", "subject"]
DONORS = ("donor_eeg", "donor_hb")
MOD = {"eeg_only": (0,), "hb_only": (1,)}


def read_config(path):
    cfg = yaml.safe_load(path.read_text())
    training = cfg["training"]
    if (cfg["experiment_id"] != "TK-OPEN-TASK-v1" or cfg["source"] != "fixed_expanded_four_site_v1"
            or (fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["scope"] != fixed.CFG["scope"] or cfg["tasks"] != TASKS or tuple(cfg["arms"]) != ARMS
            or cfg["tensor"] != dict(modalities=["eeg", "hb"], sites=4, slots=15, attributes=8)
            or cfg["evaluation"]["outage_views"] != list(VIEWS)
            or len(set(training["seeds"])) != 2 or training["folds"] != 3
            or sorted(set(training["epochs"])) != training["epochs"]
            or not 1 <= min(training["epochs"]) < max(training["epochs"]) <= 64
            or min(training["batch"], training["width"], training["learn_rate"],
                   training["clip"], training["nll_tolerance"], min(training["ridge"])) <= 0
            or training["weight_decay"] < 0 or sum(training["view_probability"]) != 1
            or len(training["view_probability"]) != 3 or min(training["view_probability"]) <= 0
            or cfg["evaluation"]["bootstrap_draws"] < 1000):
        raise ValueError("task reader requires the declared public population, arms and budget")
    fixed.validate()
    return cfg


def admitted(ledger):
    if (set(ledger.split) != {"train", "validation"} or not ledger.status.eq("complete").all()
            or ledger["id"].duplicated().any() or ledger.groupby(PERSON).split.nunique().max() != 1):
        raise ValueError("public task event ledger")
    result = ledger.loc[ledger.task.isin(TASKS)]
    for task, spec in TASKS.items():
        rows = result.loc[result.task.eq(task)]
        if (set(rows.dataset) != {spec["dataset"]} or set(rows.split) != {"train", "validation"}
                or not rows.groupby(PERSON).condition.agg(set).map(set(spec["labels"]).__eq__).all()):
            raise ValueError(f"inconsistent people, datasets or class support for {task}")
    return result


def signatures(path):
    panel = fixed.panel_identity()
    if panel["schema"] != "fixed_expanded_four_site_v1":
        raise ValueError("incorrect fixed panel generation")
    dependencies = [__file__, implementation.__file__, fixed.__file__, ridge.__file__,
                    raw_features.__code__.co_filename, observed_view.__code__.co_filename]
    sources = {str(Path(p).resolve().relative_to(fixed.ROOT)): file_sha256(p) for p in dependencies}
    waves = {split: file_sha256(fixed.PANEL_DIR / f"{split}.npz") for split in fixed.SPLITS}
    return dict(config_sha256=file_sha256(path), panel=panel, waveform_sha256=waves, sources=sources,
                head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=fixed.ROOT, text=True).strip())


@torch.inference_mode()
def load_features(path, identity):
    ledger = fixed.ledger()
    rows = admitted(ledger)
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            if (json.loads(previous["identity"].item()) != identity
                    or not np.array_equal(previous["ids"], rows.id)):
                raise ValueError("prepared task descriptor identity changed")
            result = previous["features"]
    else:
        panel = fixed.load_panel()
        np.testing.assert_array_equal(panel["m"].id, ledger.id)
        chunks = []
        for batch in np.array_split(rows.index.to_numpy(), 1 + len(rows) // 64):
            visible = torch.zeros((len(batch), 4, 15), dtype=torch.bool)
            native = [observed_view(x[batch], visible, m, panel["gain"])
                      * panel["scale"][batch, m, :, None, None] for m, x in enumerate(panel["raw"])]
            chunks.append(torch.stack(raw_features(*native), dim=1).numpy())
        result = np.concatenate(chunks)
        if not np.isfinite(result).all() or result.shape != (len(rows), 2, 4, 15, 8):
            raise ValueError("measured descriptor tensor")
        save_npz_atomic(path, identity=np.array(json.dumps(identity, sort_keys=True)),
                        ids=rows.id.to_numpy(dtype=str), features=result)
    # Convert the registered global donor ID to the task-panel position only
    # after enforcing the same condition, record, person and nonoverlap.
    inverse = pd.Series(np.arange(len(rows)), index=rows.index)
    rows = rows.assign(donor_index=rows.donor.map(inverse).fillna(-1).astype(int)).reset_index(drop=True)
    return rows, result


def model_for(arm, width, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return implementation.OpenTaskReader(width, interaction=arm.startswith("cross"),
                                             modalities=MOD.get(arm, (0, 1)))


def normalize(values, fit):
    fit_values = values[fit].astype(np.float64)
    mean = fit_values.mean(0).astype(np.float32)
    spread = fit_values.std(0).astype(np.float32)
    spread[spread < 1e-7] = 1
    return torch.from_numpy((values - mean) / spread), torch.from_numpy(mean), torch.from_numpy(spread)


def ordinary_view(view, count):
    return torch.tensor(VIEWS[view]).expand(count, 2)


def train_view(arm, count, probability, seed, epoch):
    if arm in MOD:
        return ordinary_view(arm.split("_")[0], count)
    if arm.endswith("_full"):
        return ordinary_view("full", count)
    generator = np.random.default_rng(np.random.SeedSequence([seed, epoch, 9307]))
    chosen = generator.choice(len(VIEWS), size=count, p=probability)
    return torch.from_numpy(np.array(list(VIEWS.values()))[chosen])


def views_for(arm):
    return (arm.split("_")[0],) if arm in MOD else tuple(VIEWS)


@torch.inference_mode()
def inference(model, values, view, batch=128):
    model.eval()
    parts = [model(x, ordinary_view(view, len(x))) for x in values.split(batch)]
    result = torch.cat(parts)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite task score")
    return result.numpy()


def within_person(meta, correct, loss):
    classes = meta[PERSON + ["condition"]].assign(correct=correct, nll=loss)
    return classes.groupby(PERSON + ["condition"])[["correct", "nll"]].mean().groupby(PERSON).mean()


def losses(scores, target):
    return -torch.from_numpy(scores).log_softmax(1)[np.arange(len(target)), target].numpy()


def curve(model, values, meta, target, indices, epoch, portion, arm):
    rows = []
    for view in views_for(arm):
        scores = inference(model, values[indices], view)
        observed = target[indices]
        result = within_person(meta.iloc[indices], scores.argmax(1) == observed, losses(scores, observed))
        rows.extend(result.assign(epoch=epoch, portion=portion, view=view).reset_index().to_dict("records"))
    return rows


def write_state(path, state):
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    temp.replace(path)


def fit_job(task, arm, seed, cfg, identity, meta, values, target, fit, held, landmarks, key):
    folder = OUTPUT / "models" / task / arm / f"seed_{seed}" / key
    with owner_lock(folder):
        signature = dict(identity, task=task, arm=arm, seed=seed, fit=meta.id.iloc[fit].tolist(),
                         held=meta.id.iloc[held].tolist(), landmarks=landmarks)
        t = cfg["training"]
        normalized, mean, scale = normalize(values, fit)
        model = model_for(arm, t["width"], seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=t["learn_rate"], weight_decay=t["weight_decay"])
        status = folder / "checkpoint.pt"
        rows, history, first = [], [], 1
        if status.is_file():
            saved = torch.load(status, map_location="cpu", weights_only=True)
            if saved["signature"] != signature:
                raise ValueError("resumed reader, event support or contract changed")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            rows, history, first = saved["curve"], saved["train_history"], saved["epoch"] + 1
        train = meta.iloc[fit]
        probs = event_probabilities(train)
        started = time.monotonic()
        for epoch in range(first, landmarks[-1] + 1):
            model.train()
            draws = ordered_draws(train, probs, seed, epoch)
            view = train_view(arm, len(draws), t["view_probability"], seed, epoch)
            objective, mask_counts = 0.0, []
            for start in range(0, len(draws), t["batch"]):
                at = draws[start:start + t["batch"]]
                shown = view[start:start + t["batch"]]
                scores = model(normalized[at], shown)
                loss = F.cross_entropy(scores, target[at])
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite reader objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"], error_if_nonfinite=True)
                optimizer.step()
                objective += float(loss.detach()) * len(at)
                mask_counts.append(shown.sum(0))
            history.append(dict(epoch=epoch, mean_objective=objective / len(draws), examples=len(draws),
                                shown_per_modality=torch.stack(mask_counts).sum(0).tolist()))
            if epoch in landmarks and len(held):
                rows.extend(curve(model, normalized, meta, target.numpy(), fit, epoch, "fit", arm))
                rows.extend(curve(model, normalized, meta, target.numpy(), held, epoch, "held", arm))
            write_state(status, dict(signature=signature, epoch=epoch, model=model.state_dict(),
                                     optimizer=optimizer.state_dict(), curve=rows, train_history=history,
                                     mean=mean, scale=scale))
            if epoch == 1 or epoch == landmarks[-1]:
                print(f"{task} {arm} seed={seed} {key} epoch={epoch} draws={len(draws)} "
                      f"seconds={time.monotonic() - started:.2f}", flush=True)
        completed = dict(signature=signature, epoch=landmarks[-1], status="completed",
                         trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                         parameters={k: list(p.shape) for k, p in model.named_parameters() if p.requires_grad},
                         checkpoint_sha256=file_sha256(status), train_history=history,
                         seconds=time.monotonic() - started)
        write_json(folder / "done.json", completed)
    return rows


def details(arm, seed, cfg, identity, task, meta, values):
    torch.set_num_threads(1)
    observed = meta.condition.map(TASKS[task]["labels"].index).to_numpy()
    target = torch.from_numpy(observed)
    training = cfg["training"]
    rows = []
    for fold, (fit, held) in enumerate(ridge.folds_for(meta, training["folds"])):
        data = fit_job(task, arm, seed, cfg, identity, meta, values, target, fit, held,
                       training["epochs"], f"fold_{fold}")
        rows.extend([dict(x, task=task, arm=arm, seed=seed, fold=fold) for x in data])
    return rows


def selected_epochs(curves, cfg):
    held = curves.loc[curves.portion.eq("held")]
    weighting = dict(zip(VIEWS, cfg["training"]["view_probability"], strict=True))
    table = []
    for (task, arm), rows in held.groupby(["task", "arm"]):
        by_epoch = rows.groupby(["epoch", "view"]).nll.mean().unstack()
        if set(by_epoch.index) != set(cfg["training"]["epochs"]) or by_epoch.isna().any().any():
            raise ValueError("incomplete task selection folds")
        view_prob = [weighting[v] if arm not in MOD else 1 for v in by_epoch.columns]
        nll = by_epoch @ view_prob
        select = nll[nll.le(nll.min() + cfg["training"]["nll_tolerance"])].index.min()
        table.append(dict(task=task, arm=arm, selected_epoch=int(select), minimum_nll=float(nll.min()),
                          selected_nll=float(nll.loc[select]), reached_max=bool(nll.idxmin() == nll.index[-1])))
    return pd.DataFrame(table)


def classify(task, arm, seed, cfg, identity, meta, values, epoch):
    torch.set_num_threads(1)
    labels = TASKS[task]["labels"]
    target = torch.from_numpy(meta.condition.map(labels.index).to_numpy())
    fit = np.flatnonzero(meta.split.eq("train"))
    dev = np.flatnonzero(meta.split.eq("validation"))
    fit_job(task, arm, seed, cfg, identity, meta, values, target, fit, np.array([], dtype=int), [epoch], "final")
    path = OUTPUT / "models" / task / arm / f"seed_{seed}" / "final" / "checkpoint.pt"
    trained = torch.load(path, map_location="cpu", weights_only=True)
    model = model_for(arm, cfg["training"]["width"], seed)
    model.load_state_dict(trained["model"])
    parameters = int(sum(p.numel() for p in model.parameters()))
    mean, scale = trained["mean"], trained["scale"]
    normalized = (torch.from_numpy(values) - mean) / scale
    rows = []
    for view in views_for(arm):
        scores = inference(model, normalized[dev], view)
        rows.append(emit(meta, dev, target.numpy(), scores, arm, seed, view, labels, parameters))
    if arm not in MOD:
        matched = dev[meta.donor_index.to_numpy()[dev] >= 0]
        donor = meta.donor_index.to_numpy()[matched]
        for m, view in enumerate(DONORS):
            swapped = normalized[matched].clone()
            swapped[:, m] = normalized[donor, m]
            if len(matched):
                scores = inference(model, swapped, "full")
                rows.append(emit(meta, matched, target.numpy(), scores, arm, seed, view, labels, parameters))
    return pd.concat(rows, ignore_index=True)


def emit(meta, indices, truth, scores, arm, seed, view, labels, parameters, trained=True):
    return meta.iloc[indices][EVENT_COLUMNS].assign(
        arm=arm, seed=seed, view=view, prediction=np.asarray(labels)[scores.argmax(1)],
        score_inactive=scores[:, 0], score_active=scores[:, 1],
        nll=losses(scores, truth[indices]) if trained else np.nan, parameters=parameters,
    )


def ordered_ridge(task, meta, values, cfg):
    labels = TASKS[task]["labels"]
    target = meta.condition.map(labels.index).to_numpy()
    one_hot = np.eye(len(labels))[target]
    fit = np.flatnonzero(meta.split.eq("train"))
    dev = np.flatnonzero(meta.split.eq("validation"))
    mods = ((0, 1), (0,), (1,))
    penalty = cfg["training"]["ridge"]
    predictions, curve = [], []
    for (view, _), m in zip(VIEWS.items(), mods, strict=True):
        design = values[:, m]
        errors = np.zeros(len(penalty))
        for train, held in ridge.folds_for(meta, cfg["training"]["folds"]):
            score = ridge.ridge_predictions(design[train], design[held], one_hot[train], penalty)
            errors += ridge.person_errors(score, one_hot[held], meta.subject.to_numpy()[held])
        selected = int(errors.argmin())
        result = ridge.ridge_predictions(design[fit], design[dev], one_hot[fit], [penalty[selected]])[0]
        predictions.append(emit(meta, dev, target, result, "ordered_ridge", -1, view, labels, np.nan, trained=False))
        curve.extend(dict(task=task, view=view, penalty=p, selected=(i == selected),
                          held_ba=1 - errors[i] / meta.iloc[fit].subject.nunique())
                     for i, p in enumerate(penalty))
    return pd.concat(predictions, ignore_index=True), curve


def people_scores(predictions):
    rows = []
    for key, data in predictions.groupby(["task", "dataset", "subject", "arm", "seed", "view"]):
        labels = TASKS[key[0]]["labels"]
        if set(data.condition) != set(labels) or data.id.duplicated().any():
            raise ValueError(f"missing class or duplicate predicted event: {key}")
        cls = data.assign(correct=data.prediction.eq(data.condition)).groupby("condition")[["correct", "nll"]].mean()
        rows.append(dict(zip(("task", "dataset", "subject", "arm", "seed", "view"), key), events=len(data),
                         ba=float(cls.correct.mean()), nll=float(cls.nll.mean()),
                         f1=f1_score(data.condition, data.prediction, labels=labels, average="macro", zero_division=0)))
    return pd.DataFrame(rows)


def paired(person, prediction, cfg):
    generator = np.random.default_rng(cfg["evaluation"]["seed"])
    contrasts = []
    for task, data in person.groupby("task"):
        entries = [(arm, ref, view) for arm, ref in (("late_dropout", "late_full"), ("cross_dropout", "cross_full"),
                                                   ("cross_full", "late_full"), ("cross_dropout", "late_dropout"))
                   for view in VIEWS]
        entries += [(arm, "ordered_ridge", view) for arm in ARMS for view in views_for(arm)]
        entries += [(arm, ref, view) for arm in ARMS[:4] for ref, view in
                    (("eeg_only", "eeg"), ("hb_only", "hb"), ("eeg_only", "full"), ("hb_only", "full"))]
        for a, b, view in entries:
            left = data.loc[data.arm.eq(a) & data.view.eq(view)].groupby(PERSON)[["ba", "f1", "nll"]].mean()
            ref_view = b.split("_")[0] if b in MOD else view
            right = data.loc[data.arm.eq(b) & data.view.eq(ref_view)].groupby(PERSON)[["ba", "f1", "nll"]].mean()
            if not left.index.equals(right.index):
                raise ValueError("development participant support changed across arms")
            contrasts.extend(delta(a, b, task, view, left - right, cfg, generator))
        for arm in ARMS[:4]:
            arm_events = prediction.loc[prediction.task.eq(task) & prediction.arm.eq(arm)]
            for donor in DONORS:
                wrong = arm_events.loc[arm_events.view.eq(donor)]
                if wrong.empty:
                    continue
                same = arm_events.loc[arm_events.view.eq("full") & arm_events.id.isin(wrong.id)]
                # A donor subset can omit an entire class in a participant. That
                # person has no defined two-class BA and stays in the support table.
                complete = wrong.groupby(PERSON).condition.agg(set).map(set(TASKS[task]["labels"]).__eq__)
                eligibility = complete[complete].index
                if len(eligibility):
                    select = lambda x: x.set_index(PERSON).loc[eligibility].reset_index()
                    left = people_scores(select(same)).groupby(PERSON)[["ba", "f1", "nll"]].mean()
                    right = people_scores(select(wrong)).groupby(PERSON)[["ba", "f1", "nll"]].mean()
                    contrasts.extend(delta(arm, donor, task, "pairable", left - right, cfg, generator))
    return pd.DataFrame(contrasts)


def delta(arm, ref, task, view, data, cfg, rng):
    rows = []
    for method in ("ba", "f1", "nll"):
        observed = data[method].to_numpy()
        if np.isfinite(observed).all():
            ids = rng.integers(len(observed), size=(cfg["evaluation"]["bootstrap_draws"], len(observed)))
            lo, hi = np.quantile(observed[ids].mean(1), [.025, .975])
            rows.append(dict(task=task, arm=arm, reference=ref, view=view, metric=method,
                             people=len(observed), mean_delta=observed.mean(), ci_low=lo, ci_high=hi,
                             people_better=int(np.sum(observed < 0 if method == "nll" else observed > 0))))
    return rows


def plot_results(curves, predictions, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for task, data in predictions.groupby("task"):
        folder = OUTPUT / "figures" / task
        folder.mkdir(parents=True, exist_ok=True)
        learn = curves.loc[curves.task.eq(task) & curves.portion.eq("held") & curves.view.eq("full")]
        full = data.loc[data.view.eq("full")]
        matched = data.loc[data.view.isin(DONORS)]
        mean = full.groupby("arm").nll.mean()
        subject_cases, case_seed = [], 12781
        focus = full.loc[full.arm.eq("cross_dropout")]
        focus_cases = focus.groupby("id").nll.mean()
        fixed_case = focus.iloc[0].id
        random_case = focus_cases.sample(1, random_state=case_seed).index[0]
        hard_case = focus_cases.idxmax()
        representative = {"first in ledger": fixed_case, "seeded random": random_case, "highest NLL": hard_case}
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        for arm, group in learn.groupby("arm"):
            profile = group.groupby("epoch").nll.mean()
            axes[0].plot(profile.index, profile, marker="o", ms=4, label=arm)
        axes[0].set(title="Training-person folds, both instruments", xlabel="Epoch",
                    ylabel="Held-person class-balanced NLL (nats)", xscale="log", xticks=[1, 2, 4, 8, 12, 20, 32])
        axes[0].set_xticklabels(["1", "2", "4", "8", "12", "20", "32"])
        axes[0].legend(fontsize=8)
        contrasts = pairs.loc[pairs.task.eq(task) & pairs.metric.eq("ba")
                              & pairs.arm.eq("cross_dropout") & pairs.reference.eq("cross_full")]
        for i, item in enumerate(contrasts.itertuples()):
            lo, hi = 100 * (item.mean_delta - item.ci_low), 100 * (item.ci_high - item.mean_delta)
            axes[1].errorbar(100 * item.mean_delta, i, xerr=[[max(0, lo)], [max(0, hi)]], fmt="o")
        axes[1].axvline(0, color=".5", lw=1)
        axes[1].set(yticks=np.arange(len(contrasts)), yticklabels=contrasts.view.tolist(),
                    xlabel="Dropout minus full-view training (BA percentage points)",
                    title="Paired reused development people")
        fig.savefig(folder / "learning_and_outage.png", dpi=220)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True, layout="constrained")
        for ax, (pick, event) in zip(axes, representative.items(), strict=True):
            rows = pd.concat([focus, matched.loc[matched.arm.eq("cross_dropout")],
                              data.loc[data.arm.eq("cross_dropout") & data.view.isin(("eeg", "hb"))]])
            rows = rows.loc[rows.id.eq(event)].copy()
            rows["margin"] = rows.score_active - rows.score_inactive
            averages = rows.groupby("view").margin.mean().reindex([*VIEWS, *DONORS]).dropna()
            origin = rows.iloc[0]
            ax.bar(averages.index, averages, color=["#48697e" if a in VIEWS else "#a66b35" for a in averages.index])
            ax.axhline(0, color=".5", lw=1)
            ax.set(title=f"{pick}\n{origin.subject} / {origin.record} / event {origin.event}\nObserved: {origin.condition}")
            ax.tick_params(axis="x", rotation=25)
            subject_cases.append(dict(task=task, rule=pick, event=event, subject=origin.subject,
                                      record=origin.record, label=origin.condition,
                                      random_seed=case_seed, source="cross_dropout"))
        axes[0].set_ylabel("Mean active minus baseline logit (two seeds)")
        fig.savefig(folder / "fixed_random_hard.png", dpi=220)
        plt.close(fig)
        pd.DataFrame(subject_cases).to_csv(folder / "cases.csv", index=False)


def run(config, jobs):
    began = time.monotonic()
    cfg = read_config(config)
    torch.set_num_threads(1)
    with owner_lock(OUTPUT):
        identity = signatures(config)
        manifest = OUTPUT / "resolved.json"
        if manifest.exists():
            old = json.loads(manifest.read_text())
            if {k: v for k, v in old["identity"].items() if k != "head"} != {
                k: v for k, v in identity.items() if k != "head"
            }:
                raise ValueError("data, configuration or sources changed since the retained attempt")
            identity = old["identity"]
        else:
            write_json(manifest, dict(config=cfg, identity=identity, pid=os.getpid(), jobs=jobs,
                                      cpu_affinity=sorted(os.sched_getaffinity(0)),
                                      omp_threads=os.environ.get("OMP_NUM_THREADS"),
                                      cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "unset")))
        meta, values = load_features(OUTPUT / "features.npz", identity)
        by_task = {}
        for task in TASKS:
            index = np.flatnonzero(meta.task.eq(task))
            task_meta = meta.iloc[index].copy().reset_index(drop=True)
            inverse = pd.Series(np.arange(len(index)), index=index)
            task_meta["donor_index"] = task_meta.donor_index.map(inverse).fillna(-1).astype(int)
            by_task[task] = task_meta, values[index]
        write_json(OUTPUT / "progress.json", dict(status="running", stage="grouped_training_folds"))
        params = [(task, arm, seed) for task in TASKS for arm in ARMS for seed in cfg["training"]["seeds"]]
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("fork")) as pool:
            work = [pool.submit(details, arm, seed, cfg, identity, task, *by_task[task]) for task, arm, seed in params]
            curves = pd.DataFrame(row for future in work for row in future.result())
            selection = selected_epochs(curves, cfg)
            curves.to_csv(OUTPUT / "learning_curves.csv.gz", index=False)
            selection.to_csv(OUTPUT / "selection.csv", index=False)
            epoch = selection.set_index(["task", "arm"]).selected_epoch
            write_json(OUTPUT / "progress.json", dict(status="running", stage="full_training_and_development"))
            work = [pool.submit(classify, task, arm, seed, cfg, identity, *by_task[task], int(epoch[task, arm]))
                    for task, arm, seed in params]
            results = [future.result() for future in work]
        ridge_curves = []
        for task in TASKS:
            prediction, trials = ordered_ridge(task, *by_task[task], cfg)
            results.append(prediction)
            ridge_curves.extend(trials)
        pd.DataFrame(ridge_curves).to_csv(OUTPUT / "ridge_selection.csv", index=False)
        predictions = pd.concat(results, ignore_index=True)
        predictions.to_csv(OUTPUT / "predictions.csv.gz", index=False)
        scored = predictions.loc[predictions.view.isin(VIEWS)]
        person = people_scores(scored)
        person.to_csv(OUTPUT / "people.csv", index=False)
        pairs = paired(person, predictions, cfg)
        pairs.to_csv(OUTPUT / "contrasts.csv", index=False)
        planning = meta.loc[meta.split.eq("validation")].copy().assign(
            matched=meta.loc[meta.split.eq("validation"), "donor_index"].ge(0).to_numpy())
        support = planning[EVENT_COLUMNS + ["matched", "eeg_start", "hb_start", "donor_index"]]
        support.to_csv(OUTPUT / "development_support.csv", index=False)
        plot_results(curves, predictions, pairs)
        scores = person.groupby(["task", "arm", "view"])[["ba", "f1", "nll"]].mean().reset_index()
        scores = scores.astype(object).where(scores.notna(), None)
        populations = (meta.groupby(["task", "split"]).agg(events=("id", "size"), people=("subject", "nunique"))
                       .reset_index())
        summary = dict(status="completed", experiment_id=cfg["experiment_id"], identity=identity,
                       public_development="exploratory repeated population",
                       scoring="equal-person class-balanced accuracy and natural person-level macro F1",
                       nll="class-balanced natural log loss for neural readers",
                       no_instrument="abstain in evaluation; zero neutral internal logits",
                       parameters={a: int(person) for a, person in scored.loc[scored.parameters.notna()]
                                   .groupby("arm").parameters.first().items()},
                       population=populations.to_dict("records"), scores=scores.to_dict("records"),
                       development_matched=planning.groupby("task").matched.agg(["sum", "count"]).to_dict("index"),
                       selected_training=selection.to_dict("records"),
                       seconds=time.monotonic() - began)
        write_json(OUTPUT / "summary.json", summary)
        write_json(OUTPUT / "progress.json", dict(status="completed", stage="development_scored"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 6 or args.jobs > len(os.sched_getaffinity(0)):
        parser.error("invalid worker or CPU affinity budget")
    summary = run(args.config, args.jobs)
    print(json.dumps({"status": summary["status"], "seconds": round(summary["seconds"], 2)}))


if __name__ == "__main__":
    main()
