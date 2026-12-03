"""Train the full fixed-ID task reader on public MA and WG participants."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
import torch
from torch.nn import functional as F
import yaml

import score_four_stream_downstream as downstream
import train_four_stream_ordered_tasks as ordered
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, write_json


ROOT = ordered.ROOT
DEFAULT = ordered.DEFAULT_CONFIG.with_name("four_stream_full_reader_v1.yaml")
ARMS = ordered.ARMS
TASKS = tuple(ordered.TASKS)
HEAD = ("project", "ordered")
BACKBONE = ("project", "stream", "time", "position", "context", "norm")
EVENT_COLUMNS = ordered.EVENT_COLUMNS
PERSON = ["dataset", "subject"]
OLD_RUN = ROOT / "experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v2"
REFERENCE_PATHS = dict(capacity=OLD_RUN / "readout/predictions.csv.gz",
                       weighted=OLD_RUN / "block_readout/predictions.csv.gz",
                       local_adaptation=OLD_RUN / "ordered_training/predictions.csv.gz")
FACTORIAL = {
    "pretraining_with_cross": {"pretrained_cross": 1, "fresh_cross": -1},
    "pretraining_without_cross": {"pretrained_no_cross": 1, "fresh_no_cross": -1},
    "cross_with_pretraining": {"pretrained_cross": 1, "pretrained_no_cross": -1},
    "cross_without_pretraining": {"fresh_cross": 1, "fresh_no_cross": -1},
    "initialization_by_cross": dict(zip(ARMS, (1, -1, -1, 1), strict=True)),
}


def read_config(path):
    cfg = yaml.safe_load(path.read_text())
    old_path = DEFAULT.with_name(cfg["panel_contract"])
    output = (ROOT / cfg["output"]).resolve()
    if (old_path != ordered.DEFAULT_CONFIG or output != OLD_RUN.with_name("20261201_v3") / "full_reader"
            or cfg["tasks"] != list(TASKS) or cfg["reader_initializations"] != [1201, 1217]
            or cfg["scope"] != dict(splits=["train", "validation"], test="forbidden", protected="forbidden")
            or set(cfg["references"]) != set(REFERENCE_PATHS)):
        raise ValueError("full-reader run requires the registered public panel and a versioned output")
    old = ordered.read_config(old_path)
    if cfg["scope"] != old["scope"] or cfg["reader_initializations"] != list(old["seeds"]):
        raise ValueError("historical panel scope or initialization identities differ")
    tr = cfg["training"]
    landmarks = tr["landmarks"] + tr["extension_landmarks"]
    if (tr["person_folds"] != 3 or len(tr["extension_landmarks"]) < 1 or len(tr["landmarks"]) < 3
            or landmarks != sorted(set(landmarks)) or landmarks[0] < 1 or landmarks[-1] > 64
            or tr["landmarks"][-1] < 24 or tr["batch"] < 4
            or min(tr[k] for k in ("backbone_lr", "head_lr", "gradient_clip", "held_loss_tolerance_nats")) <= 0
            or tr["weight_decay"] < 0 or cfg["paired_bootstrap"]["replicates"] < 1000):
        raise ValueError("invalid or out-of-scope training and scoring budget")
    return cfg, old


def model_for(old, task, arm, seed, reader=None):
    model = ordered.make_model(old, task, arm, seed, reader)
    backbone = [getattr(model.reader, name) for name in BACKBONE]
    if model.cross:
        backbone.append(model.reader.paths)
    for module in backbone:
        module.requires_grad_(True)
    groups = {
        **{f"reader.{name}": getattr(model.reader, name) for name in BACKBONE},
        **({"reader.paths": model.reader.paths} if model.cross else {}),
        **{name: getattr(model, name) for name in HEAD},
    }
    trainable_parameters = {id(p) for p in model.parameters() if p.requires_grad}
    grouped_parameters = {id(p) for module in groups.values() for p in module.parameters()}
    if trainable_parameters != grouped_parameters:
        raise ValueError("task graph parameters differ from the full-reader trainable contract")
    return model, groups


def person_folds(train, count):
    people = train[PERSON].astype(str).agg("/".join, axis=1)
    folds = []
    for fit, held in GroupKFold(count).split(train, groups=people):
        fit, held = train.iloc[fit], train.iloc[held]
        if set(fit[PERSON].itertuples(index=False, name=None)) & set(held[PERSON].itertuples(index=False, name=None)):
            raise ValueError("training-person fold overlap")
        folds.append((fit, held))
    if not pd.Index(np.concatenate([held.index for _, held in folds])).sort_values().equals(train.index.sort_values()):
        raise ValueError("training-person folds do not cover each training event exactly once")
    return folds


def trainable_state(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def restore_trainable(model, values):
    state = trainable_state(model)
    if state.keys() != values.keys():
        raise ValueError("checkpoint and model have different task parameters")
    with torch.no_grad():
        for name, field in state.items():
            field.copy_(values[name])


def batch_scores(model, panel, rows):
    _, ids, xy, books, _ = panel
    return model(ordered.vectors(books, ids[rows]), xy[rows])


@lru_cache(maxsize=1)
def training_panel():
    fixed = ordered.fixed
    fixed.validate()
    old = ordered.read_config(ordered.DEFAULT_CONFIG)
    identity = fixed.panel_identity()
    record = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    if record["status"] != "completed" or record["identity"] != identity:
        raise ValueError("retained fixed panel changed")
    ledger = fixed.ledger()
    ix = np.flatnonzero(ledger.split.eq("train"))
    # Exact IDs own a combined public replay artifact. Only fit rows enter this loader's return value.
    ids = fixed.reference_ids(json.dumps(identity, sort_keys=True), {"m": ledger})[ix]
    m = ledger.iloc[ix].reset_index(drop=True)
    with np.load(fixed.PANEL_DIR / "train.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["events"], m.id)
        xy = torch.from_numpy(data["xy"])
    if ids.shape != (len(m), 4, 4, 15) or ids.dtype != np.uint16 or not torch.isfinite(xy).all():
        raise ValueError("training panel does not match the retained integer and geometry interface")
    for task, labels in old["labels"].items():
        observed = m[m.task.eq(task)].groupby(PERSON).condition.agg(set)
        if len(observed) < 3 or not observed.map(set(labels).__eq__).all():
            raise ValueError(f"incomplete public train class support in {task}")
    books = fixed.load_books(fixed.load_parent(old["parent_seed"]).nets)
    if any(int(ids[:, b].max()) >= len(book) for b, book in enumerate(books[0] + books[1])):
        raise ValueError("retained training ID outside its branch vocabulary")
    return m, ids, xy, books, identity


def task_loss(scores, y):
    return (F.cross_entropy(scores[:, 0], y) + F.cross_entropy(scores[:, 1], y)) / 2


@torch.inference_mode()
def predict(model, panel, events, batch):
    model.eval()
    indices = events.index.to_numpy()
    scores = torch.cat([batch_scores(model, panel, indices[i:i + batch]) for i in range(0, len(indices), batch)])
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite task scores")
    return scores


def curve_person_rows(scores, events, labels):
    label_idx = pd.Categorical(events.condition, categories=labels).codes.astype(np.int64)
    log_p = scores.log_softmax(-1)
    frame = events[PERSON + ["condition"]].copy()
    frame["loss"] = -log_p[torch.arange(len(scores)), label_idx].numpy()
    frame["prediction"] = np.asarray(labels)[scores.argmax(-1).numpy()]
    frame["correct"] = frame.condition.eq(frame.prediction)
    rows = []
    for person, trials in frame.groupby(PERSON):
        classes = trials.groupby("condition")[["loss", "correct"]].mean()
        if set(classes.index) != set(labels):
            raise ValueError(f"incomplete label support at learning-curve point for {person}")
        rows.append(dict(zip(PERSON, person), events=len(trials), nll=float(classes.loss.mean()),
                         ba=float(classes.correct.mean()),
                         macro_f1=f1_score(trials.condition, trials.prediction, labels=labels,
                                           average="macro", zero_division=0)))
    return rows


def choose_budget(curves, initial, extension, tolerance):
    scores = curves[curves.scope.eq("held_training_person")].groupby("epoch").nll.mean()
    if list(scores.index) not in (initial, initial + extension) or not np.isfinite(scores).all():
        raise ValueError("training-person learning curve has incomplete or nonfinite landmarks")
    best = float(scores.min())
    selected = int(scores[scores.le(best + tolerance + 1e-12)].index.min())
    still_improving = float(scores.iloc[:-1].min() - scores.iloc[-1]) > tolerance
    return dict(selected_epoch=selected, best_nll=best, last_nll=float(scores.iloc[-1]),
                previous_best_nll=float(scores.iloc[:-1].min()), last_epoch=int(scores.index[-1]),
                still_improving=still_improving, extension_needed=still_improving and len(scores) == len(initial),
                reached_cap=still_improving and len(scores) == len(initial) + len(extension))


def signatures(path, old_path, cfg, panel, arm, task, seed, fold, initialization):
    identity = ordered.collect_identity(old_path, task, arm, seed, panel[-1], initialization)
    identity.update(experiment_id=cfg["experiment_id"], full_contract_sha256=file_sha256(path), fold=fold)
    identity["head"] = os.environ["A_FULL_READER_HEAD"]
    identity["sources"][str(Path(__file__).resolve().relative_to(ROOT))] = file_sha256(__file__)
    if initialization:
        identity["initialization"] = dict(initialization, checkpoint_sha256=file_sha256(ROOT / initialization["checkpoint"]))
    return identity


def csv_atomic(frame, path):
    temp = path.with_suffix(path.suffix + ".partial")
    frame.to_csv(temp, index=False, compression="gzip" if path.suffix == ".gz" else None)
    temp.replace(path)


def json_atomic(path, payload):
    temp = path.with_suffix(".partial")
    write_json(temp, payload)
    temp.replace(path)


def load_local_fit(path):
    # The first run wrote these two scalar dtypes in its training-curve metadata.
    scalar_types = [np._core.multiarray.scalar, np.dtype, type(np.dtype("float32")), type(np.dtype("float64"))]
    with torch.serialization.safe_globals(scalar_types):
        return torch.load(path, map_location="cpu", weights_only=True)


def check_fit_prefix(model, optimizer, reference, epoch):
    path = Path(reference["checkpoint"])
    if file_sha256(path) != reference["sha256"]:
        raise ValueError("retained comparison checkpoint identity changed")
    old = load_local_fit(path)
    if old["epoch"] != epoch:
        raise ValueError("comparison prefix has a different exposure")
    torch.testing.assert_close(trainable_state(model), old["model"], atol=0, rtol=0)
    actual, expected = optimizer.state_dict(), old["optimizer"]
    if actual["param_groups"] != expected["param_groups"]:
        raise ValueError("AdamW groups drifted from the retained fit")
    torch.testing.assert_close(actual["state"], expected["state"], atol=0, rtol=0)
    return dict(epoch=epoch, checkpoint_sha256=reference["sha256"], exact_model=True, exact_adamw=True)


def predictions(scores, events, task, arm, seed):
    labels = np.asarray(ordered.TASKS[task])
    modes = {arm: scores.mean(1), f"{arm}_eeg_head": scores[:, 0], f"{arm}_hb_head": scores[:, 1]}
    frames = []
    for method, logits in modes.items():
        frame = events[EVENT_COLUMNS].copy()
        frame["reader_seed"], frame["scope"], frame["method"] = seed, "people", method
        frame["prediction"] = labels[logits.argmax(-1).numpy()]
        frame["score_origin"] = "full_supervised_logits"
        for label, values in zip(labels, logits.T, strict=True):
            frame[f"score_{label}"] = values.numpy()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def fit_job(path, task, arm, seed, fold, max_epoch, *, intervention=None, panel_source=None):
    cfg, old = read_config(path)
    tr = cfg["training"]
    old_path = DEFAULT.with_name(cfg["panel_contract"])
    if panel_source is not None and intervention is None:
        raise ValueError("alternate trained tokenizer input requires a versioned intervention")
    panel = training_panel() if panel_source is None else panel_source()
    m = panel[0]
    train = m[m.task.eq(task) & m.split.eq("train")]
    fit, held = person_folds(train, tr["person_folds"])[fold] if fold >= 0 else (train, None)
    sub = f"fold_{fold}" if fold >= 0 else "all_training"
    target_path, teacher, reference = None, None, None
    if intervention is None:
        output = ROOT / cfg["output"] / task / arm / f"seed_{seed}" / sub
        checkpoints = tr["landmarks"] + tr["extension_landmarks"] if fold >= 0 else [max_epoch]
    else:
        trial = Path(intervention["output"])
        output = trial / task / intervention["method"] / f"seed_{seed}" / sub
        checkpoints = intervention["landmarks"] if fold >= 0 else [max_epoch]
        reference = intervention.get("prefix_reference")
        if reference and not 1 <= reference["epoch"] <= max_epoch:
            raise ValueError("matched budget cannot replay its retained training prefix")
        if intervention["method"] == "hard_ce_teacher":
            teacher_root = Path(intervention.get("teacher_root", trial / "teacher"))
            target_path = teacher_root / task / sub / "oof_training.csv"
            expected = intervention.get("oof_sha256")
            if expected and file_sha256(target_path) != expected:
                raise ValueError("event teacher targets changed relative to the retained fit")
            targets = pd.read_csv(target_path, usecols=["id", "p_active"]).set_index("id")
            if targets.index.has_duplicates or set(targets.index) != set(fit.id) or not targets.p_active.between(0, 1).all():
                raise ValueError("event teacher target does not match the fit-only participant fold")
            teacher = torch.zeros((len(m), 2))
            active = torch.as_tensor(targets.p_active.reindex(fit.id).to_numpy(), dtype=teacher.dtype)
            teacher[fit.index.to_numpy()] = torch.stack((1 - active, active), dim=1)
    with owner_lock(output):
        start_cpu, start_wall = time.process_time(), time.monotonic()
        reader, initialization = ordered.init_reader(old, arm, seed, panel[-1].get("reader_initialization_panel", panel[-1]))
        model, groups = model_for(old, task, arm, seed, reader)
        ident = signatures(path, old_path, cfg, panel, arm, task, seed, fold, initialization)
        if intervention is not None:
            ident.update(intervention=intervention, oof_sha256=file_sha256(target_path) if target_path else None)
        checkpoint = output / "checkpoint.pt"
        state = None
        if checkpoint.exists():
            state = load_local_fit(checkpoint)
            if state["identity"] != ident or state["epoch"] > max_epoch:
                raise ValueError("incompatible checkpoint identity or target budget")
        done_path = output / "done.json"
        if done_path.exists():
            done = json.loads(done_path.read_text())
            if done["identity"] != ident or state is None or done["epoch"] > state["epoch"]:
                raise ValueError("incompatible completion record")
            if done["epoch"] == max_epoch:
                return str(output)
        parameter_count = {name: sum(p.numel() for p in module.parameters()) for name, module in groups.items()}
        optimizer = torch.optim.AdamW([
            {"params": module.parameters(), "lr": tr["head_lr" if name in HEAD else "backbone_lr"]}
            for name, module in groups.items()
        ], weight_decay=tr["weight_decay"])
        initial = {name: value.detach().clone() for name, value in trainable_state(model).items()}
        start_epoch, curve, people, first_grad, prefix_check = 0, [], [], {}, None
        prior_cpu = prior_wall = 0.0
        if state is not None:
            restore_trainable(model, state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch, curve, people = state["epoch"], state["curve"], state["people"]
            first_grad, prior_cpu, prior_wall = state["first_grad"], state["cpu_s"], state["wall_s"]
            prefix_check = state.get("prefix_check")
        labels = ordered.TASKS[task]
        targets = torch.from_numpy(pd.Categorical(m.condition, categories=labels).codes.astype(np.int64))
        probabilities = ordered.event_probabilities(fit)
        if not np.isclose(probabilities.sum(), 1):
            raise ValueError("training sampler probabilities do not sum to one")
        batch = tr["batch"]
        parameters = list(trainable_state(model).values())
        for epoch in range(start_epoch + 1, max_epoch + 1):
            epoch_start = time.monotonic()
            order = ordered.ordered_draws(fit, probabilities, seed, epoch)
            loss_sum, grad_sum, kl_sum = 0.0, 0.0, 0.0
            model.train()
            for i in range(0, len(order), batch):
                rows = order[i:i + batch]
                optimizer.zero_grad(set_to_none=True)
                scores = batch_scores(model, panel, rows)
                original_loss = task_loss(scores, targets[rows])
                loss = original_loss
                if teacher is not None:
                    kl = F.kl_div(scores.mean(1).log_softmax(-1), teacher[rows], reduction="batchmean")
                    loss = original_loss + intervention["kl_weight"] * kl
                    kl_sum += kl.item() * len(rows)
                loss.backward()
                if epoch == 1 and i == 0:
                    for name, module in groups.items():
                        grads = [p.grad for p in module.parameters()]
                        if any(g is None for g in grads):
                            raise ValueError(f"missing supervised gradient in {name}")
                        first_grad[name] = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item()
                    if min(first_grad.values()) <= 0 or not np.isfinite(list(first_grad.values())).all():
                        raise ValueError("zero or nonfinite active-group task gradient")
                grad = torch.nn.utils.clip_grad_norm_(parameters, tr["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                loss_sum += original_loss.item() * len(rows)
                grad_sum += grad.item() * len(rows)
            if reference and epoch == reference["epoch"]:
                prefix_check = check_fit_prefix(model, optimizer, reference, epoch)
            seconds = time.monotonic() - epoch_start
            curve.append(dict(epoch=epoch, draws=len(order), task_nll=loss_sum / len(order),
                              gradient_norm=grad_sum / len(order), seconds=seconds))
            if intervention is not None:
                curve[-1]["teacher_kl"] = kl_sum / len(order)
            if epoch in checkpoints:
                for scope, events in (("fit_training_person", fit), ("held_training_person", held)):
                    if events is not None:
                        score = predict(model, panel, events, batch).mean(1)
                        points = curve_person_rows(score, events, labels)
                        people.extend(dict(epoch=epoch, scope=scope, **point) for point in points)
                fixed_checkpoint = dict(identity=ident, epoch=epoch, curve=curve, people=people, first_grad=first_grad,
                                        prefix_check=prefix_check,
                                        model=trainable_state(model), optimizer=optimizer.state_dict(),
                                        cpu_s=prior_cpu + time.process_time() - start_cpu,
                                        wall_s=prior_wall + time.monotonic() - start_wall)
                ordered.fixed.checkpoint(checkpoint, fixed_checkpoint)
                print(f"{task} {arm} seed={seed} {sub}: epoch {epoch}/{max_epoch}, "
                      f"train NLL {curve[-1]['task_nll']:.4f}, {len(order) / seconds:.1f} draws/s", flush=True)
        if reference and prefix_check is None:
            raise ValueError("missing exact matched-budget training prefix verification")
        if not people:
            raise ValueError("training lacks person-based learning evidence")
        delta = {}
        for name in parameter_count:
            parts = [value.detach() - initial[key] for key, value in trainable_state(model).items()
                     if key.startswith(name + ".")]
            delta[name] = torch.linalg.vector_norm(torch.stack([part.norm() for part in parts])).item()
        if min(delta.values()) <= 0 or not np.isfinite(list(delta.values())).all():
            raise ValueError("an active reader group failed to update")
        csv_atomic(pd.DataFrame(curve), output / "training.csv")
        csv_atomic(pd.DataFrame(people), output / "learning_people.csv")
        evidence = dict(status="completed", identity=ident, epoch=max_epoch, fit_people=len(fit[PERSON].drop_duplicates()),
                        fit_events=len(fit), fit_draws=sum(row["draws"] for row in curve), parameters=parameter_count,
                        first_gradient_l2=first_grad, update_l2=delta, threads=torch.get_num_threads(),
                        cpu_s=prior_cpu + time.process_time() - start_cpu,
                        wall_s=prior_wall + time.monotonic() - start_wall)
        if prefix_check:
            evidence["prefix_check"] = prefix_check
        json_atomic(done_path, evidence)
    return str(output)


def task_jobs(cfg, tasks=TASKS):
    return list(product(tasks, ARMS, cfg["reader_initializations"]))


def workers_init():
    ordered.set_threads(1)
    torch.set_flush_denormal(True)


def fit_many(pool, config, output, jobs, stage):
    completed, failures = {}, []
    futures = {pool.submit(fit_job, config, *job): job for job in jobs}
    for future in as_completed(futures):
        job = futures[future]
        try:
            completed[job] = Path(future.result())
        except Exception as error:
            failures.append(dict(task=job[0], arm=job[1], seed=job[2], fold=job[3], epoch=job[4], error=repr(error)))
            print(f"failed {job}: {error!r}", flush=True)
    if failures:
        json_atomic(output / f"failed_{stage}_{time.time_ns()}.json", dict(status="incomplete", failures=failures))
        raise RuntimeError(f"{len(failures)} failed full-reader fits in {stage}")
    return {job: completed[job] for job in jobs}


def combined_csv(folders, filename):
    parts = []
    for (task, arm, seed, fold, _), path in folders.items():
        frame = pd.read_csv(path / filename)
        parts.append(frame.assign(task=task, arm=arm, reader_seed=seed, fold=fold))
    return pd.concat(parts, ignore_index=True)


def freeze_budget(cfg, config, output, folds):
    tr = cfg["training"]
    learn = combined_csv(folds, "learning_people.csv")
    inner = learn[learn.scope.eq("held_training_person")]
    keys = ["task", "arm", "reader_seed", "epoch", *PERSON]
    if inner.duplicated(keys).any():
        raise ValueError("duplicate held-training-person budget evidence")
    for task, data in inner.groupby("task"):
        expected_roster = training_panel()[0].query("task == @task")[PERSON].drop_duplicates()
        expected_count = len(expected_roster)
        if (data.groupby(["arm", "reader_seed", "epoch"]).size().ne(expected_count).any()
                or set(data[PERSON].itertuples(index=False, name=None)) != set(expected_roster.itertuples(index=False, name=None))):
            raise ValueError("incomplete held-training-person budget evidence")
    decisions = {}
    for task, part in learn.groupby("task"):
        choice = choose_budget(part, tr["landmarks"], tr["extension_landmarks"], tr["held_loss_tolerance_nats"])
        choice["arm_endpoints"] = {arm: {"last_nll": float(values.iloc[-1]),
                                         "previous_best_nll": float(values.iloc[:-1].min())}
                                   for arm, data in inner[inner.task.eq(task)].groupby("arm")
                                   if len(values := data.groupby("epoch").nll.mean()) > 1}
        decisions[task] = choice
    budget = dict(status="frozen_training_only", source_identity=training_panel()[-1],
                  config_sha256=file_sha256(config), tasks=decisions)
    budget_path = output / "budget.json"
    if budget_path.exists() and json.loads(budget_path.read_text()) != budget:
        raise ValueError("resumed training-person budget changed")
    csv_atomic(learn, output / "inner_learning_people.csv")
    json_atomic(budget_path, budget)
    return decisions


def references(cfg, support):
    all_rows = []
    columns = {*EVENT_COLUMNS, "scope", "method", "reader_seed", "prediction", "score_BL", "score_MA", "score_WG"}
    for origin, path in REFERENCE_PATHS.items():
        frame = pd.read_csv(path, usecols=columns.__contains__)
        frame = frame[frame.scope.eq("people") & frame.task.isin(TASKS) & frame.method.isin(cfg["references"][origin])].copy()
        if set(frame.method) != set(cfg["references"][origin]):
            raise ValueError(f"missing designated reference in {origin}")
        if "reader_seed" not in frame:
            frame["reader_seed"] = 0
        for (_, task, _), group in frame.groupby(["method", "task", "reader_seed"]):
            downstream.event_scores(group, support[support.task.eq(task)], task)
        frame["score_origin"] = origin
        if origin == "local_adaptation":
            frame["method"] = "old_local_" + frame.method
        all_rows.append(frame)
    return pd.concat(all_rows, ignore_index=True)


def resample_summary(person, seed, replicates):
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(person), size=(replicates, len(person)))
    draws = person[["delta_ba", "delta_macro_f1"]].to_numpy()[indices].mean(axis=1)
    intervals = np.quantile(draws, (0.025, 0.975), axis=0)
    return dict(people=len(person), events=int(person.events.sum()), positive_people=int(person.delta_ba.gt(1e-12).sum()),
                delta_ba=person.delta_ba.mean(), delta_macro_f1=person.delta_macro_f1.mean(),
                ba_bootstrap_low=intervals[0, 0], ba_bootstrap_high=intervals[1, 0],
                macro_f1_bootstrap_low=intervals[0, 1], macro_f1_bootstrap_high=intervals[1, 1])


def contrasts(people, cfg):
    outputs = []
    metrics = ["ba", "macro_f1"]
    for task, task_rows in people.groupby("task"):
        by_seed = {int(seed): {name: arm.set_index(PERSON) for name, arm in cohort.groupby("method")}
                   for seed, cohort in task_rows.groupby("reader_seed")}
        common = by_seed[0]
        for seed in cfg["reader_initializations"]:
            active = by_seed[seed]
            comparison = {**common, **{name: data for name, data in active.items() if name.startswith("old_local_")}}
            for name, weights in FACTORIAL.items():
                base = active[next(iter(weights))]
                delta = sum(active[arm][metrics] * weight for arm, weight in weights.items())
                outputs.append(base[["events"]].join(delta.add_prefix("delta_")).reset_index().assign(
                    task=task, reader_seed=seed, comparison=name, candidate="factorial", reference=name,
                    ba_candidate=np.nan, ba_reference=np.nan, macro_f1_candidate=np.nan, macro_f1_reference=np.nan))
            for arm, baseline in product(ARMS, comparison):
                base, ref = active[arm], comparison[baseline]
                if not base.index.equals(ref.index) or not base.events.equals(ref.events):
                    raise ValueError("unequal person or event denominators in task contrast")
                pair = base[["events"]].join((base[metrics] - ref[metrics]).add_prefix("delta_"))
                pair = pair.join(base[metrics].add_suffix("_candidate")).join(ref[metrics].add_suffix("_reference"))
                outputs.append(pair.reset_index().assign(task=task, reader_seed=seed, comparison="reference",
                                                         candidate=arm, reference=baseline))
    paired = pd.concat(outputs, ignore_index=True)
    pooling = ["task", "comparison", "candidate", "reference", *PERSON]
    numeric = ["delta_ba", "delta_macro_f1", "ba_candidate", "ba_reference", "macro_f1_candidate", "macro_f1_reference"]
    by_person = paired.groupby(pooling, as_index=False).agg(
        **{name: (name, "mean") for name in numeric}, events=("events", "first"), initialization_count=("reader_seed", "size"))
    by_person = by_person[by_person.initialization_count.eq(len(cfg["reader_initializations"]))].assign(reader_seed="pooled_within_person")
    paired = pd.concat([paired, by_person], ignore_index=True).fillna({"initialization_count": 1})
    paired["reader_seed"] = paired.reader_seed.astype(str)
    groups = ["task", "reader_seed", "comparison", "candidate", "reference"]
    summary = pd.DataFrame([dict(zip(groups, key), **resample_summary(part, **cfg["paired_bootstrap"]))
                            for key, part in paired.groupby(groups)])
    return paired, summary


def finish(cfg, output, final, decisions):
    old_path = DEFAULT.with_name(cfg["panel_contract"])
    _, old = read_config(output / "resolved.yaml")
    # Budget exists before this first scored access to development geometry and features.
    budget_path = output / "budget.json"
    budget = json.loads(budget_path.read_text())
    if budget["status"] != "frozen_training_only" or budget["tasks"] != decisions:
        raise ValueError("development scoring requires the frozen training-person budget")
    panel = ordered.load_panel(str(old_path))
    support = downstream.validation_support(panel[0])
    frames = []
    for (task, arm, seed, fold, epoch), folder in final.items():
        state = load_local_fit(folder / "checkpoint.pt")
        done = json.loads((folder / "done.json").read_text())
        if (done["status"] != "completed" or done["identity"] != state["identity"]
                or state["epoch"] != epoch or fold != -1 or budget["source_identity"] != panel[-1]
                or state["identity"]["full_contract_sha256"] != budget["config_sha256"]):
            raise ValueError("terminal checkpoint lacks a matching completion record")
        target = panel[0].query("task == @task and split == 'validation'")
        model, _ = model_for(old, task, arm, seed)
        restore_trainable(model, state["model"])
        logits = predict(model, panel, target, cfg["training"]["batch"])
        frame = predictions(logits, target, task, arm, seed)
        frames.append(frame)
        csv_atomic(frame, folder / "predictions.csv.gz")
    merged = pd.concat([*frames, references(cfg, support)], ignore_index=True)
    scores = []
    groups = ["task", "reader_seed", "score_origin", "method"]
    for (task, seed, origin, method), part in merged.groupby(groups):
        subgroup = downstream.event_scores(part, support[support.task.eq(task)], task).reset_index()
        scores.append(subgroup.assign(task=task, reader_seed=seed, method=method, score_origin=origin))
    people = pd.concat(scores, ignore_index=True)
    means = people.groupby(groups, as_index=False).agg(
        ba=("ba", "mean"), macro_f1=("macro_f1", "mean"), people=("subject", "size"), events=("events", "sum"))
    paired, effects = contrasts(people, cfg)
    for name, frame in dict(predictions=merged, people=people, scores=means, paired_people=paired, paired_scores=effects).items():
        csv_atomic(frame, output / f"{name}.{'csv.gz' if name == 'predictions' else 'csv'}")
    csv_atomic(combined_csv(final, "training.csv"), output / "full_training.csv")
    plot_curves(output, decisions)
    plot_cases(merged, cfg, output)
    return means, effects


def plot_curves(output, decisions, *, arms=ARMS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    inner = pd.read_csv(output / "inner_learning_people.csv")
    curves = inner.groupby(["task", "arm", "scope", "epoch"], as_index=False).agg(nll=("nll", "mean"), ba=("ba", "mean"))
    fig, axes = plt.subplots(len(TASKS), 2, figsize=(11, 7), layout="constrained")
    for i, task in enumerate(TASKS):
        for ax, score, ylabel in zip(axes[i], ("nll", "ba"), ("Person-balanced NLL (nats)", "Balanced accuracy"), strict=True):
            for arm, color in zip(arms, ("#20639b", "#008577", "#ad4727", "#6f55a2")[:len(arms)], strict=True):
                for scope, style in (("fit_training_person", ":"), ("held_training_person", "-")):
                    wave = curves.query("task == @task and arm == @arm and scope == @scope")
                    ax.plot(wave.epoch, wave[score], color=color, ls=style, marker="o", markersize=3,
                            label=arm.replace("_", " ") if style == "-" else None)
            ax.axvline(decisions[task]["selected_epoch"], color="0.35", linestyle="--")
            ax.set(title=task.replace("_", " "), xlabel="Epoch", ylabel=ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(arms), frameon=False)
    fig.suptitle("Reader learning curves | solid: held training people · dotted: fit people · dashed: selected epoch")
    fig.savefig(output / "learning_curves.png", dpi=230)
    plt.close(fig)


def plot_cases(merged, cfg, output, *, arms=ARMS, primary_arm="pretrained_cross",
               references=(("raw_ordered", "Raw"), ("id__full", "ID"))):
    import matplotlib.pyplot as plt
    from scipy.special import expit

    cols = EVENT_COLUMNS + ["example", "method", "p_active", "sample_truth_probability", "prediction"]
    cases = []
    fig, axes = plt.subplots(len(TASKS), 3, figsize=(12.2, 5.5), layout="constrained")
    for i, (task, labels) in enumerate(ordered.TASKS.items()):
        task_scores = merged.query("task == @task and score_origin == 'full_supervised_logits' and method in @arms").copy()
        task_scores["p_active"] = expit(task_scores[f"score_{labels[1]}"] - task_scores.score_BL)
        together = task_scores.groupby([*EVENT_COLUMNS, "method"], as_index=False).p_active.mean()
        together["sample_truth_probability"] = np.where(together.condition.eq(labels[0]), 1 - together.p_active, together.p_active)
        together["prediction"] = np.where(together.p_active > 0.5, labels[1], labels[0])
        primary = together[together.method.eq(primary_arm)].sort_values("id")
        fixed = primary.iloc[0].id
        random = np.random.default_rng(cfg["cases_seed"]).choice(primary.loc[primary.id.ne(fixed), "id"])
        possible = primary[~primary.id.isin([fixed, random])]
        difficult = possible.sort_values(["sample_truth_probability", "id"]).iloc[0].id
        for j, (label, event_id) in enumerate(zip(("Fixed", "Random", "Difficult"), (fixed, random, difficult), strict=True)):
            example = together[together.id.eq(event_id)].set_index("method").reindex(arms).reset_index()
            identity = example.iloc[0]
            refs = merged[merged.id.eq(event_id) & merged.method.isin([ref for ref, _ in references])].set_index("method")
            summary = " · ".join(f"{label} {refs.loc[ref, 'prediction']}" for ref, label in references)
            axes[i, j].scatter(example.p_active, np.arange(len(arms)),
                              color=("#20639b", "#008577", "#ad4727", "#6f55a2")[:len(arms)])
            axes[i, j].axvline(0.5, color="0.65", linestyle="--")
            axes[i, j].set(yticks=np.arange(len(arms)), yticklabels=[a.replace("_", " ") for a in arms] if j == 0 else [],
                           xlim=(-0.03, 1.03), xlabel=f"P({labels[1]}) from supervised logits",
                           title=f"{label} · {identity.subject} · {identity.condition}\n{summary}")
            axes[i, j].invert_yaxis()
            cases.append(example.assign(example=label)[cols])
    fig.suptitle("Development case predictions | two initialization probabilities averaged per event")
    fig.savefig(output / "fixed_random_difficult_cases.png", dpi=230)
    plt.close(fig)
    csv_atomic(pd.concat(cases, ignore_index=True), output / "case_predictions.csv")


def resource_trial(config, task, arm, seed, repeats):
    import resource

    cfg, old = read_config(config)
    panel = training_panel()
    reader, init = ordered.init_reader(old, arm, seed, panel[-1])
    model, groups = model_for(old, task, arm, seed, reader)
    labels = ordered.TASKS[task]
    m = panel[0]
    fit = m[m.task.eq(task)]
    rows = ordered.ordered_draws(fit, ordered.event_probabilities(fit), seed, 1)
    y = torch.from_numpy(pd.Categorical(m.condition, categories=labels).codes.astype(np.int64))
    batch = cfg["training"]["batch"]
    optimizer = torch.optim.AdamW(trainable_state(model).values(), lr=cfg["training"]["backbone_lr"])
    samples, seconds, cpu = 0, 0.0, 0.0
    for j in range(repeats + 1):
        ix = rows[(np.arange(batch) + j * batch) % len(rows)]
        start, cpu_start = time.monotonic(), time.process_time()
        optimizer.zero_grad(set_to_none=True)
        loss = task_loss(batch_scores(model, panel, ix), y[ix])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(trainable_state(model).values()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if j > 0:
            samples += len(ix)
            seconds += time.monotonic() - start
            cpu += time.process_time() - cpu_start
    result = dict(task=task, arm=arm, seed=seed, batch=batch, repeat_batches=repeats, draws=samples, seconds=seconds,
                  cpu_s=cpu, draws_per_s=samples / seconds, max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  torch_threads=torch.get_num_threads(), groups=list(groups), initialization=init)
    print(json.dumps(result), flush=True)
    return result


def measure(config, workers, repeats):
    cfg, _ = read_config(config)
    output = ROOT / cfg["output"]
    tasks = task_jobs(cfg)
    start = time.monotonic()
    with owner_lock(output):
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=workers_init) as pool:
            futures = [pool.submit(resource_trial, config, *job, repeats) for job in tasks]
            rows = [future.result() for future in futures]
        payload = dict(status="complete", experiment_id=cfg["experiment_id"], workers=workers, workers_threads=1,
                       elapsed_s=time.monotonic() - start, pid=os.getpid(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                       launch_unit=os.environ.get("A_FULL_READER_UNIT"), git_head=subprocess.check_output(
                           ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), config_sha256=file_sha256(config),
                       trials=rows)
        json_atomic(output / f"resource_trial_{workers}_{time.time_ns()}.json", payload)


def complete_evidence(cfg, config, output, complete, final, decisions, launch, recovery=None):
    begin = time.monotonic()
    means, effects = finish(cfg, output, final, decisions)
    folders = (*complete.values(), *final.values())
    receipts = [json.loads((folder / "done.json").read_text()) for folder in folders]
    resource = dict(launch, status="completed", score_and_plot_seconds=time.monotonic() - begin,
                    first_launch_to_last_fit_seconds=(max((folder / "done.json").stat().st_mtime_ns for folder in folders)
                                                      - launch["started_time_ns"]) / 1e9,
                    fit_cpu_seconds=float(sum(r["cpu_s"] for r in receipts)),
                    total_draws=sum(r["fit_draws"] for r in receipts), gpu_count=0, recovery=recovery,
                    verifiable_fit_folders=[str(path.relative_to(output)) for path in folders])
    json_atomic(output / "resource.json", resource)
    json_atomic(output / "summary.json", dict(
        status="completed", experiment_id=cfg["experiment_id"], development="reused_exploratory",
        folds=len(complete), final_fits=len(final), budget=decisions, scores=means.to_dict("records"),
        factorial=effects[effects.comparison.ne("reference")].to_dict("records"),
        config_sha256=file_sha256(config),
        reference_sources={key: dict(path=str(path.relative_to(ROOT)), sha256=file_sha256(path))
                           for key, path in REFERENCE_PATHS.items()},
        artifacts={name: file_sha256(output / name) for name in (
            "budget.json", "predictions.csv.gz", "people.csv", "paired_people.csv", "paired_scores.csv",
            "full_training.csv", "inner_learning_people.csv", "learning_curves.png", "fixed_random_difficult_cases.png",
            "case_predictions.csv", "resource.json")},
    ))
    print("Full-reader exploratory development scoring completed", flush=True)


def recover_scoring(config):
    cfg, _ = read_config(config)
    output = ROOT / cfg["output"]
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise ValueError("the full-reader run is already terminal")
        launch_path = sorted(output.glob("launch_*.json"))[0]
        launch = json.loads(launch_path.read_text())
        launch.setdefault("started_time_ns", int(launch_path.stem.rsplit("_", 1)[-1]))
        frozen = json.loads((output / "budget.json").read_text())
        if (frozen["status"] != "frozen_training_only" or frozen["config_sha256"] != file_sha256(config)
                or frozen["source_identity"] != launch["source_identity"]):
            raise ValueError("score recovery requires the exact originally frozen budget and panel")
        decisions = frozen["tasks"]
        trained = []
        for task, arm, seed in task_jobs(cfg):
            for fold in (*range(cfg["training"]["person_folds"]), -1):
                epoch_key = "last_epoch" if fold >= 0 else "selected_epoch"
                epoch = decisions[task][epoch_key]
                sub = f"fold_{fold}" if fold >= 0 else "all_training"
                folder = output / task / arm / f"seed_{seed}" / sub
                done = json.loads((folder / "done.json").read_text())
                identity = done["identity"]
                expected_fields = dict(task=task, arm=arm, seed=seed, fold=fold, panel=frozen["source_identity"],
                                       full_contract_sha256=frozen["config_sha256"], head=launch["source_head"])
                if (done["status"] != "completed" or done["epoch"] != epoch
                        or any(identity[key] != value for key, value in expected_fields.items())
                        or identity["sources"][str(Path(__file__).resolve().relative_to(ROOT))] != launch["source_sha256"]
                        or not (folder / "checkpoint.pt").is_file()):
                    raise ValueError(f"cannot recover missing or mismatched completed fit {folder}")
                trained.append(((task, arm, seed, fold, epoch), folder))
        original_log = output / "run.log"
        recovery = dict(unit=os.environ.get("A_FULL_READER_UNIT"), scorer_sha256=file_sha256(__file__),
                        original_log=str(original_log.relative_to(output)), original_log_sha256=file_sha256(original_log),
                        training_reused=len(trained), training_executed=0)
        complete = {job: folder for job, folder in trained if job[3] >= 0}
        final = {job: folder for job, folder in trained if job[3] == -1}
        complete_evidence(cfg, config, output, complete, final, decisions, launch, recovery)


def run(config, workers):
    cfg, _ = read_config(config)
    tr = cfg["training"]
    output = ROOT / cfg["output"]
    with owner_lock(output):
        resolved = output / "resolved.yaml"
        if resolved.exists() and resolved.read_bytes() != config.read_bytes():
            raise ValueError("resolved full-reader contract differs from requested run")
        if (output / "summary.json").exists():
            raise ValueError("existing full-reader run is terminal")
        resolved.write_bytes(config.read_bytes())
        begin = time.time_ns()
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        launches = sorted(output.glob("launch_*.json"))
        if launches:
            head = json.loads(launches[0].read_text())["source_head"]
        os.environ["A_FULL_READER_HEAD"] = head
        receipt = dict(status="running", unit=os.environ.get("A_FULL_READER_UNIT"), cwd=str(Path.cwd()),
                       started_time_ns=begin,
                       cmdline=Path("/proc/self/cmdline").read_bytes().decode().strip("\x00").split("\x00"),
                       cpu_affinity=sorted(os.sched_getaffinity(0)), workers=workers, threads_per_worker=1,
                       source_identity=training_panel()[-1], source_head=head,
                       source_sha256=file_sha256(__file__), flush_denormals=True,
                       environment={name: os.environ.get(name) for name in (
                           "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                           "CUDA_VISIBLE_DEVICES", "PYTHONPATH")})
        json_atomic(output / f"launch_{begin}.json", receipt)
        folds = tuple(range(tr["person_folds"]))
        pool_args = dict(max_workers=workers, mp_context=get_context("spawn"), initializer=workers_init)
        with ProcessPoolExecutor(**pool_args) as pool:
            initial = [(*job, fold, tr["landmarks"][-1]) for fold in folds for job in task_jobs(cfg)]
            previous_budget = output / "budget.json"
            if previous_budget.exists():
                decisions = json.loads(previous_budget.read_text())["tasks"]
                initial = [(*job[:4], decisions[job[0]]["last_epoch"]) for job in initial]
            else:
                # If resuming an interrupted extension, its pending tasks already own the wider endpoint.
                extension_plan = output / "extension.json"
                if extension_plan.exists():
                    extend = json.loads(extension_plan.read_text())["tasks"]
                    initial = [(*job[:4], tr["extension_landmarks"][-1] if job[0] in extend else job[4]) for job in initial]
            complete = fit_many(pool, config, output, initial, "initial_folds")
            prelim = combined_csv(complete, "learning_people.csv")
            extend = [task for task, part in prelim.groupby("task") if choose_budget(
                part, tr["landmarks"], tr["extension_landmarks"], tr["held_loss_tolerance_nats"])["extension_needed"]]
            if extend:
                json_atomic(output / "extension.json", dict(tasks=extend))
                longer = [(*job[:4], tr["extension_landmarks"][-1]) for job in initial if job[0] in extend]
                running = fit_many(pool, config, output, longer, "extended_folds")
                complete = {**{job: folder for job, folder in complete.items() if job[0] not in extend}, **running}
            decisions = freeze_budget(cfg, config, output, complete)
            print(f"Frozen training-only budget {json.dumps(decisions, sort_keys=True)}", flush=True)
            final_jobs = [(*job, -1, decisions[job[0]]["selected_epoch"]) for job in task_jobs(cfg)]
            final = fit_many(pool, config, output, final_jobs, "full_refit")
        complete_evidence(cfg, config, output, complete, final, decisions, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "measure", "run", "recover-scoring"))
    parser.add_argument("--config", default=DEFAULT, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--repeat-batches", default=12, type=int)
    args = parser.parse_args()
    cfg, _ = read_config(args.config)
    if not 1 <= args.workers <= 24 or not 4 <= args.repeat_batches <= 32:
        parser.error("expected 1 to 24 CPU workers and 4 to 32 measured batches")
    if args.stage == "check":
        print(f"{cfg['experiment_id']}: {len(task_jobs(cfg))} final supervised fits, three inner folds each")
        return
    workers_init()
    if args.stage == "measure":
        measure(args.config, args.workers, args.repeat_batches)
    elif args.stage == "recover-scoring":
        recover_scoring(args.config)
    else:
        run(args.config, args.workers)


if __name__ == "__main__":
    main()
