"""Refit the original full task readers against one frozen pair of changed tokenizers."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import train_four_stream_full_reader as full
import train_four_stream_joint_alpha as joint
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


ROOT = full.ROOT
CONFIG = full.DEFAULT.with_name("four_stream_changed_tokenizer_reader_v1.yaml")
RUN = full.OLD_RUN.with_name("20261201_v3")
OUT = RUN / "changed_tokenizer_reader"
LABELS = ("candidate", "control")
TASKS = full.TASKS
STREAMS = ("EEG-S", "EEG-O", "Hb-S", "Hb-O")
PANELS = {}


def read(path):
    return json.loads(path.read_text())


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    freeze = read(OUT / "pre_result_freeze.json")
    old, _ = full.read_config(full.DEFAULT)
    if (freeze["config_sha256"] != file_sha256(CONFIG) or ROOT / cfg["output"] != OUT
            or cfg["scope"] != old["scope"] or tuple(cfg["tasks"]) != TASKS
            or cfg["reader_seeds"] != old["reader_initializations"] or tuple(cfg["reader_arms"]) != full.ARMS
            or cfg["training"]["epochs"] != 8 or cfg["training"]["landmarks"] != [1, 2, 4, 8]
            or cfg["training"]["person_folds"] != old["training"]["person_folds"]):
        raise ValueError("the pre-result scope, factorial or A3 exposure changed")
    budget = read(RUN / "full_reader_ba_budget/budget.json")
    if any(budget["groups"]["a1"]["tasks"][task]["ba_epoch"] != cfg["training"]["epochs"] for task in TASKS):
        raise ValueError("the fixed A3 exposure is not supported by the receipt")
    return cfg, freeze


def selection(cfg):
    d4_root = RUN / cfg["selection"]["D4"]["root"]
    d4_path = d4_root / "summary.json"
    d4 = read(d4_path)
    if d4["status"] != "completed" or not d4["verified_artifacts"]:
        raise ValueError("the original D4 waveform and code guard receipt is incomplete")
    d4_candidate = cfg["selection"]["D4"]["candidate"]
    checks = {task: d4["outcomes"][task]["guards"][d4_candidate]["passed"] for task in TASKS}
    if all(checks.values()) != d4["waveform_guards_passed"]:
        raise ValueError("D4 task and aggregate guard decisions differ")
    name = "D4" if all(checks.values()) else "D1"
    choice = cfg["selection"][name]
    owners = {}
    for task in TASKS:
        folder = RUN / choice["root"] / "evaluation" / task
        report = read(folder / "summary.json")
        if report["status"] != "completed":
            raise ValueError(f"selected tokenizer {task} did not complete scoring")
        if name == "D1" and (not report["waveform_and_code_guards"][choice["candidate"]]["passed"]
                              or task == TASKS[0] and not report["alpha_repair_passed"]):
            raise ValueError("D1 fallback does not meet the frozen guard and alpha eligibility")
        owners[task] = {k: file_sha256(folder / k) for k in ("summary.json", "predictions.npz", "task_predictions.csv.gz")}
    result = dict(status="frozen_before_new_reader_training", selected=name, **choice,
                  config_sha256=file_sha256(CONFIG), d4_guard_sha256=file_sha256(d4_path), d4_guards=checks, owners=owners)
    path = OUT / "selection.json"
    if path.exists() and read(path) != result:
        raise ValueError("the original changed-tokenizer selection changed")
    if not path.exists():
        full.json_atomic(path, result)
    return result


def digest(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def checked_ids(archive, events, positions, expected):
    ids = archive
    if ids.shape != (len(events), 4, 4, 15) or ids.dtype != np.uint16:
        raise ValueError("invalid selected checkpoint ID grid")
    np.testing.assert_array_equal(ids[:, 2:], expected[positions, 2:])
    return ids


def prepare(choice):
    fixed = full.ordered.fixed
    m, old_ids, xy, original, base = full.ordered.load_panel(str(full.ordered.DEFAULT_CONFIG))
    root = RUN / choice["root"]
    receipt = {}
    for role in LABELS:
        arm = choice[role]
        weight = root / arm / "weights.pt"
        done = read(weight.with_name("done.json"))
        if (done["status"] != "completed" or done["weights_sha256"] != file_sha256(weight)
                or done["identity"]["parent"] != base):
            raise ValueError("selected tokenizer checkpoint does not match the retained model")
        model = fixed.load_parent()
        before = {key: digest(v.detach().numpy()) for key, v in model.nets[1].state_dict().items()}
        state = torch.load(weight, map_location="cpu", weights_only=True)
        if set(state) != {"eeg", "local_o"}:
            raise ValueError("expected the compact EEG-only changed checkpoint")
        joint.apply_state(model, state)
        after = {key: digest(v.detach().numpy()) for key, v in model.nets[1].state_dict().items()}
        if before != after:
            raise ValueError("the Hb encoder or decoder changed")
        books = fixed.load_books(model.nets)
        if any(not torch.equal(x, y) for x, y in zip(books[1], original[1], strict=True)):
            raise ValueError("Hb dictionary changed")
        known_ids = old_ids.copy()
        offsets = {}
        for task in TASKS:
            positions = np.flatnonzero(m.task.eq(task))
            folder = root / "evaluation" / task
            path = folder / "predictions.npz"
            if file_sha256(path) != choice["owners"][task]["predictions.npz"]:
                raise ValueError("the selected task hard-ID receipt changed")
            outcome = read(folder / "summary.json")["identity"]
            score_sha = outcome["new"][arm] if choice["selected"] == "D4" else outcome["fits"][arm]["weights_sha256"]
            if score_sha != done["weights_sha256"]:
                raise ValueError("different tokenizer authored the IDs and lookup")
            with np.load(path, allow_pickle=False) as artifact:
                np.testing.assert_array_equal(artifact["all_events"], m.id.iloc[positions])
                np.testing.assert_array_equal(artifact["evaluated_events"], m.id.iloc[positions][m.split.iloc[positions].eq("validation")])
                ids = checked_ids(artifact[f"{arm}_ids"], artifact["all_events"], positions, old_ids)
                if any(int(ids[:, j].max()) >= book.shape[0] for j, book in enumerate(books[0]+books[1])):
                    raise ValueError("selected task ID exceeds its dictionary")
                known_ids[positions] = ids
                offsets[task] = dict(events=len(positions), sha256=digest(ids), Hb_lookup_mismatches=0)
        identity = dict(reader_initialization_panel=base, tokenizer_sha256=done["weights_sha256"],
                        selection_sha256=file_sha256(OUT/"selection.json"), intervention=arm, task_hard_ids=offsets,
                        dictionaries={key: digest(v.numpy()) for key, v in zip(STREAMS, books[0]+books[1], strict=True)},
                        Hb_model_state_sha256=sha256(json.dumps(after, sort_keys=True).encode()).hexdigest())
        keep = np.flatnonzero(m.task.isin(TASKS) & m.split.eq("train"))
        PANELS[role] = ((m.iloc[keep].reset_index(drop=True), known_ids[keep], xy[keep], books, identity),
                        (m, known_ids, xy, books, identity))
        receipt[role] = identity
    if receipt["candidate"]["Hb_model_state_sha256"] != receipt["control"]["Hb_model_state_sha256"]:
        raise ValueError("selected pair has incompatible Hb identities")
    c4 = read(RUN / "joint_adjudication_c4_v2/summary.json")
    if c4["parent"] != base or not c4["c4"]["validation"]["17"]["preservation_inside_margin"]:
        raise ValueError("the C4 retained baseline no longer matches the shared Hb decoder lineage")
    for split in ("train", "validation"):
        with np.load(RUN / "neighbor_hard_retention" / split / "predictions_17.npz", allow_pickle=False) as source:
            event = pd.Index(m.id).get_indexer(source["ids"])
            if (event < 0).any() or not m.split.iloc[event].eq(split).all():
                raise ValueError("unmatched C4 source coordinates")
            for role in LABELS:
                np.testing.assert_array_equal(PANELS[role][1][1][event, 2:, 0], source["hard_ids"])
    full.json_atomic(OUT / "tokenizer_inputs.json", receipt)


def fitting_panel(role):
    return PANELS[role][0]


def jobs(cfg, pilot):
    if pilot:
        return list(product(LABELS, TASKS, full.ARMS, cfg["reader_seeds"][:1], (0,)))
    return list(product(LABELS, TASKS, full.ARMS, cfg["reader_seeds"], (-1, *range(cfg["training"]["person_folds"])) ))


def run_fits(cfg, choice, workers, pilot):
    if workers <= 0 or workers > 20 or workers > len(os.sched_getaffinity(0)):
        raise ValueError("worker count exceeds the bounded allocated CPU pool")
    prepare(choice)
    pool_name = f"pilot_{workers}" if pilot else "fits"
    output = OUT / pool_name
    work = jobs(cfg, pilot)
    epoch = 1 if pilot else cfg["training"]["epochs"]
    os.environ["A_FULL_READER_HEAD"] = read(OUT / "pre_result_freeze.json")["git_head"]
    start = time.monotonic()
    launch = output / "launch.json"
    with owner_lock(output):
        identity = dict(config_sha256=file_sha256(CONFIG), selection_sha256=file_sha256(OUT/"selection.json"),
                        code_sha256=file_sha256(__file__), fitter_sha256=file_sha256(full.__file__),
                        workers=workers, epoch=epoch, full_jobs=len(work), unit=os.environ.get("INVOCATION_ID"),
                        affinity=sorted(os.sched_getaffinity(0)), torch_threads_per_worker=1)
        full.json_atomic(launch, identity)
        done, failed = [], []
        with ProcessPoolExecutor(workers, mp_context=get_context("fork"), initializer=full.workers_init) as pool:
            futures = {}
            for role, task, arm, seed, fold in work:
                intervention = dict(output=str(output / role), method=arm, landmarks=[1] if pilot else cfg["training"]["landmarks"],
                                    pair=choice["selected"], role=role, protocol_sha256=file_sha256(CONFIG))
                future = pool.submit(full.fit_job, full.DEFAULT, task, arm, seed, fold, epoch,
                                     intervention=intervention, panel_source=partial(fitting_panel, role))
                futures[future] = role, task, arm, seed, fold
            for future in as_completed(futures):
                job = futures[future]
                try:
                    done.append(dict(job=job, path=future.result()))
                except Exception as error:
                    failed.append(dict(job=job, error=repr(error)))
                full.json_atomic(output/"progress.json", dict(completed=len(done), failed=failed, planned=len(work), elapsed_seconds=time.monotonic()-start))
        if failed:
            raise RuntimeError(f"{len(failed)} reader fits failed")
        receipts = [read(Path(item["path"])/"done.json") for item in done]
        full.json_atomic(output/"completion.json", dict(status="completed", fits=sorted(done, key=lambda x:x["job"]),
            elapsed_seconds=time.monotonic()-start, cpu_seconds=sum(x["cpu_s"] for x in receipts),
            draws=sum(x["fit_draws"] for x in receipts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "pilot", "fit"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg, _ = contract()
    choice = selection(cfg)
    if args.stage == "validate":
        prepare(choice)
        print(choice["selected"], len(jobs(cfg, False)), "prespecified full-reader fits", flush=True)
    else:
        run_fits(cfg, choice, args.workers, args.stage == "pilot")
