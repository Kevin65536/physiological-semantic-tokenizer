"""Fit one shared four-stream reader checkpoint for MA and WG."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml

import train_four_stream_changed_tokenizer_reader as a5
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


full = a5.full
ROOT, RUN = a5.ROOT, a5.RUN
TASKS, ROLES = a5.TASKS, a5.LABELS
OUT = RUN / "shared_task_reader"
CONFIG = full.DEFAULT.with_name("four_stream_shared_task_reader_v1.yaml")
PANELS = {}


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    base, old = full.read_config(full.DEFAULT)
    tr = cfg["training"]
    if (ROOT / cfg["output"] != OUT or tuple(cfg["tasks"]) != TASKS or cfg["scope"] != base["scope"]
            or cfg["reader_seeds"] != base["reader_initializations"] or cfg["tokenizers"] != ["alpha", "waveform"]
            or tuple(cfg["reader_arms"]["original"]) != full.ARMS
            or cfg["reader_arms"]["independent"] != ["fresh_cross", "fresh_no_cross"]
            or tr != dict(epochs=8, landmarks=[1, 2, 4, 8], monitor_arm="fresh_no_cross", monitor_seed=1201, monitor_fold=0)):
        raise ValueError("unexpected shared-reader scope or exposure")
    if any(v["ba_epoch"] != tr["epochs"] for v in a5.read(RUN/"full_reader_ba_budget/budget.json")["groups"]["a1"]["tasks"].values()):
        raise ValueError("A3 common budget identity changed")
    return cfg, base, old


class SharedTasks(nn.Module):
    def __init__(self, old, arm, seed, first_reader=None):
        super().__init__()
        first, _ = full.model_for(old, TASKS[0], arm, seed, first_reader)
        second, _ = full.model_for(old, TASKS[1], arm, seed)
        second.reader = first.reader
        second.project = first.project
        self.tasks = nn.ModuleDict(dict(zip(TASKS, (first, second), strict=True)))
        self.check_sharing()

    def check_sharing(self):
        first, second = [self.tasks[task] for task in TASKS]
        if any(getattr(first, n) is not getattr(second, n) for n in ("reader", "project")):
            raise ValueError("task paths do not reference the same backbone and projections")
        for name in ("reader", "project"):
            a, b = [getattr(m, name).parameters() for m in (first, second)]
            if not all(x.data_ptr() == y.data_ptr() for x, y in zip(a, b, strict=True)):
                raise ValueError("shared task tensors have different storage")
        if {p.data_ptr() for p in first.ordered.parameters()} & {p.data_ptr() for p in second.ordered.parameters()}:
            raise ValueError("task heads share storage")

    def forward(self, task, panel, rows):
        return full.batch_scores(self.tasks[task], panel, rows)


def parameter_groups(model):
    m = model.tasks[TASKS[0]]
    shared = {f"reader.{n}": getattr(m.reader, n) for n in full.BACKBONE}
    if m.cross:
        shared["reader.paths"] = m.reader.paths
    shared["project"] = m.project
    heads = {task: model.tasks[task].ordered for task in TASKS}
    ids = [id(p) for module in [*shared.values(), *heads.values()] for p in module.parameters()]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("task optimization must cover each active shared parameter exactly once")
    return shared, heads


def gradient_check(loss, modules):
    values = []
    for name, module in modules.items():
        gradients = torch.autograd.grad(loss, list(module.parameters()), retain_graph=True)
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients])).item()
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError(f"task has no gradient to shared parameter group {name}")
        values.append((name, norm))
    return dict(values)


def training_split(ledger, monitor, cfg):
    fit, held = {}, {}
    for task in TASKS:
        points = ledger.loc[ledger.task.eq(task) & ledger.split.eq("train")]
        fit[task], held[task] = (full.person_folds(points, 3)[cfg["training"]["monitor_fold"]]
                                 if monitor else (points, points.iloc[:0]))
    return fit, held


def draw_counts(fit, seed, epoch):
    count = min(len(fit[task]) for task in TASKS)
    return {task: np.random.default_rng(np.random.SeedSequence([seed, epoch, i, 61])).choice(
            points.index.to_numpy(), size=count, replace=True, p=full.ordered.event_probabilities(points))
            for i, (task, points) in enumerate(fit.items())}


def prepare(parent):
    if parent == "original":
        cfg, _ = a5.contract()
        selected = a5.selection(cfg)
        if selected["selected"] != "D1":
            raise ValueError("A6 must keep the prescribed original D1 alpha/waveform pair")
        a5.prepare(selected)
        panels = {role: a5.PANELS[role][1] for role in ROLES}
    else:
        from four_stream_shared_independent_panel import load_independent

        panels = load_independent()
    if panels["candidate"][-1]["Hb_model_state_sha256"] != panels["control"][-1]["Hb_model_state_sha256"]:
        raise ValueError("the shared-reader tokenizer pair must retain its complete Hb decoder identity")
    for role in ROLES:
        PANELS[role] = panels[role]
    full.json_atomic(OUT/parent/"tokenizer_inputs.json", {role: panels[role][-1] for role in ROLES})


def fit(parent, role, arm, seed, monitor, pilot):
    cfg, base, old = contract()
    panel = PANELS[role]
    ledger = panel[0]
    fit_rows, held = training_split(ledger, monitor, cfg)
    folder = OUT/parent/("pilot" if pilot else "fits")/role/arm/f"seed_{seed}"/("monitor" if monitor else "complete")
    start, cpu = time.monotonic(), time.process_time()
    tr = base["training"]
    epochs = 1 if pilot else cfg["training"]["epochs"]
    with owner_lock(folder):
        first, initialization = full.ordered.init_reader(old, arm, seed, panel[-1]["reader_initialization_panel"])
        identity = dict(parent=parent, role=role, arm=arm, seed=seed, monitor=monitor, pilot=pilot,
                        config_sha256=file_sha256(CONFIG), fitter_sha256=file_sha256(__file__), panel=panel[-1],
                        initialization=initialization, full_model_implementation=file_sha256(full.__file__))
        if initialization:
            identity["initialization"] = dict(initialization, checkpoint_sha256=file_sha256(ROOT/initialization["checkpoint"]))
        receipt = folder/"done.json"
        checkpoint = folder/"model.pt"
        if receipt.exists():
            before = a5.read(receipt)
            if before["identity"] != identity or before["checkpoint_sha256"] != file_sha256(checkpoint):
                raise ValueError("completed shared-reader identity changed")
            return str(folder)
        model = SharedTasks(old, arm, seed, first)
        shared, heads = parameter_groups(model)
        selected = {**shared, **{f"head.{task}": head for task, head in heads.items()}}
        key = lambda name: tr["head_lr" if name == "project" or name.startswith("head.") else "backbone_lr"]
        optimizer = torch.optim.AdamW([{"params": m.parameters(), "lr": key(n)} for n, m in selected.items()], weight_decay=tr["weight_decay"])
        initial = {name: [p.detach().clone() for p in m.parameters()] for name, m in selected.items()}
        targets = {task: torch.from_numpy(pd.Categorical(ledger.condition, categories=full.ordered.TASKS[task]).codes.astype(np.int64))
                   for task in TASKS}
        first_grad, exposure, learning, begin, previous_cpu = {}, [], [], 0, 0.
        if checkpoint.exists():
            previous = full.load_local_fit(checkpoint)
            if previous["identity"] != identity or previous["epoch"] > epochs:
                raise ValueError("interrupted shared-reader state changed")
            full.restore_trainable(model, previous["model"])
            optimizer.load_state_dict(previous["optimizer"])
            begin, exposure, learning, first_grad, previous_cpu = [previous[k] for k in ("epoch", "exposure", "learning", "first_grad", "cpu_s")]
        for epoch in range(begin+1, epochs+1):
            model.train()
            draws = draw_counts(fit_rows, seed, epoch)
            for task in TASKS:
                exposure.append(dict(task=task, epoch=epoch, draws=len(draws[task]), exact_draw_ids_sha256=a5.digest(ledger.id.to_numpy(dtype=str)[draws[task]])))
            for i in range(0, len(draws[TASKS[0]]), tr["batch"]):
                optimizer.zero_grad(set_to_none=True)
                for task in TASKS:
                    rows = draws[task][i:i+tr["batch"]]
                    loss = full.task_loss(model(task, panel, rows), targets[task][rows])
                    if epoch == 1 and i == 0:
                        first_grad[task] = gradient_check(loss, shared | {f"head.{task}": heads[task]})
                    (loss/2).backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], tr["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
            if epoch in cfg["training"]["landmarks"]:
                for task in TASKS:
                    for scope, events in (("fit_training_person", fit_rows[task]), ("held_training_person", held[task])):
                        if len(events):
                            scores = full.predict(model.tasks[task], panel, events, tr["batch"]).mean(1)
                            learning.extend(dict(task=task, epoch=epoch, scope=scope, **p) for p in
                                full.curve_person_rows(scores, events, full.ordered.TASKS[task]))
                full.ordered.fixed.checkpoint(checkpoint, dict(identity=identity, epoch=epoch, model=full.trainable_state(model),
                    optimizer=optimizer.state_dict(), exposure=exposure, learning=learning, first_grad=first_grad,
                    cpu_s=previous_cpu+time.process_time()-cpu))
                print(f"{parent} {role} {arm} {seed} monitor={monitor} epoch={epoch}/{epochs}", flush=True)
        updates = {name: torch.linalg.vector_norm(torch.stack([(p.detach()-v).norm() for p,v in zip(m.parameters(),initial[name],strict=True)])).item()
                   for name, m in selected.items()}
        if min(updates.values()) <= 0 or set(first_grad) != set(TASKS):
            raise ValueError("joint task optimization left a named group inactive")
        model.check_sharing()
        full.csv_atomic(pd.DataFrame(exposure), folder/"draws.csv")
        full.csv_atomic(pd.DataFrame(learning), folder/"curves.csv")
        full.json_atomic(receipt, dict(status="completed", identity=identity, checkpoint_sha256=file_sha256(checkpoint), epochs=epochs,
            tensor_storage_verified=True, task_gradients_l2=first_grad, updates_l2=updates,
            active_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            cpu_s=previous_cpu+time.process_time()-cpu, wall_s=time.monotonic()-start))
    return str(folder)


def run(parent, workers, pilot):
    cfg, _, _ = contract()
    if not 1 <= workers <= min(24, len(os.sched_getaffinity(0))):
        raise ValueError("workers exceed the allocated CPU bound")
    prepare(parent)
    work = list(product(ROLES, cfg["reader_arms"][parent], cfg["reader_seeds"], (False,)))
    if not pilot:
        work.extend((role, cfg["training"]["monitor_arm"], cfg["training"]["monitor_seed"], True) for role in ROLES)
    stage = OUT/parent/("pilot" if pilot else "fits")
    started = time.monotonic()
    with owner_lock(stage):
        full.json_atomic(stage/"launch.json", dict(config_sha256=file_sha256(CONFIG), implementation=file_sha256(__file__),
            workers=workers, invocation=os.environ.get("INVOCATION_ID"), cpus=sorted(os.sched_getaffinity(0)), threads=1, parent=parent))
        finished, errors = [], []
        with ProcessPoolExecutor(workers, mp_context=get_context("fork"), initializer=full.workers_init) as pool:
            pending = {pool.submit(fit, parent, *job, pilot): job for job in work}
            for future in as_completed(pending):
                try:
                    finished.append(dict(job=pending[future], receipt=future.result()))
                except Exception as error:
                    errors.append(dict(job=pending[future], error=repr(error)))
                full.json_atomic(stage/"progress.json", dict(completed=len(finished), failed=errors, planned=len(work), seconds=time.monotonic()-started))
        if errors:
            raise RuntimeError(f"{len(errors)} joint task fits failed")
        data = [a5.read(Path(item["receipt"])/"done.json") for item in finished]
        full.json_atomic(stage/"completion.json", dict(status="completed", fits=sorted(finished, key=lambda p:p["job"]),
            cpu_s=sum(d["cpu_s"] for d in data), seconds=time.monotonic()-started))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("pilot", "fit"))
    cli.add_argument("--parent", default="original", choices=("original", "independent"))
    cli.add_argument("--workers", type=int, default=4)
    opts = cli.parse_args()
    run(opts.parent, opts.workers, opts.stage == "pilot")
