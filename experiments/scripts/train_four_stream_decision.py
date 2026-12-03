"""Train and replay the fixed four-stream shared decision reader on CUDA."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml

import train_four_stream_shared_task_reader as shared
from run_dual_component_tokenizer import owner_lock
from src.foundation import four_stream_decision as relations
from src.utils.io import file_sha256


full, a5 = shared.full, shared.a5
ordered = full.ordered
ROOT = full.ROOT
RUN = a5.RUN.with_name("20261202_v4")
OUT = RUN / "decision_reader"
CONFIG = full.DEFAULT.with_name("four_stream_decision_v1.yaml")
HEADS = ("eeg", "hb", "fused")
SETTINGS = {
    "loss": ("split", "fused", "fused_aux"),
    "width": (8, 32),
    "init": ("fresh", "transfer", "current", "current_mismatch"),
    "architecture": ("fixed", "conditional", "generic"),
    "pairing": ("matched", "paired_only", "mismatched"),
}


def task_loss(scores, targets, objective):
    if scores.ndim != 3 or scores.shape[1] != 2:
        raise ValueError("expected two modality logits per event")
    if objective == "split":
        return full.task_loss(scores, targets)
    fused = F.cross_entropy(scores.mean(dim=1), targets)
    if objective == "fused":
        return fused
    if objective == "fused_aux":
        return 0.9 * fused + 0.1 * full.task_loss(scores, targets)
    raise ValueError(f"unknown decision objective {objective}")


def resolve_arm(arms, arm, selection=None):
    design = dict(arms[arm])
    if design.pop("base", None) == "selected":
        if selection not in arms or "base" in arms[selection]:
            raise ValueError("B1 needs an explicit A-stage baseline selected on training people")
        design = {**arms[selection], **design}
    if design.keys() != SETTINGS.keys() or any(design[k] not in v for k, v in SETTINGS.items()):
        raise ValueError(f"invalid decision arm {arm}: {design}")
    return design


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    initial, base, old = shared.contract()
    if (
        ROOT / cfg["output"] not in (RUN, OUT)
        or cfg["scope"] != initial["scope"]
        or cfg["tasks"] != initial["tasks"]
        or cfg["reader_seeds"] != initial["reader_seeds"]
        or cfg["training"]["epochs"] != initial["training"]["epochs"]
        or cfg["training"]["landmarks"] != initial["training"]["landmarks"]
        or cfg["training"].get("monitor_fold", 0) != initial["training"]["monitor_fold"]
        or cfg["training"]["auxiliary_fraction"] != 0.1
        or cfg["training"]["device"] != "cuda"
    ):
        raise ValueError("decision campaign changed the public scope or paired exposure")
    for arm, spec in cfg["arms"].items():
        if "base" not in spec:
            resolve_arm(cfg["arms"], arm)
        elif spec["base"] != "selected" or spec.keys() - SETTINGS.keys() - {"base"}:
            raise ValueError(f"invalid selected-base override in {arm}")
    return cfg, base, old


@lru_cache(maxsize=1)
def original_panels():
    fixed = ordered.fixed
    ledger, old_ids, xy, _, original = ordered.load_panel(str(ordered.DEFAULT_CONFIG))
    receipt = a5.read(shared.OUT / "original" / "tokenizer_inputs.json")
    selection_path = a5.OUT / "selection.json"
    selected = a5.read(selection_path)
    if (
        selected["selected"] != "D1"
        or selected["config_sha256"] != file_sha256(a5.CONFIG)
        or selected["status"] != "frozen_before_new_reader_training"
    ):
        raise ValueError("expected the audited original D1 tokenizer pair")
    output = {}
    for role in shared.ROLES:
        identity = receipt[role]
        arm = selected[role]
        root = a5.RUN / selected["root"]
        weight = root / arm / "weights.pt"
        done = a5.read(weight.with_name("done.json"))
        if (
            identity["reader_initialization_panel"] != original
            or identity["selection_sha256"] != file_sha256(selection_path)
            or identity["intervention"] != arm
            or identity["tokenizer_sha256"] != file_sha256(weight)
            or done["status"] != "completed"
            or done["weights_sha256"] != identity["tokenizer_sha256"]
            or done["identity"]["parent"] != original
        ):
            raise ValueError("D1 tokenizer and registered A6 input identity differ")
        model = fixed.load_parent()
        a5.joint.apply_state(model, torch.load(weight, map_location="cpu", weights_only=True))
        books = fixed.load_books(model.nets)
        dictionaries = {key: a5.digest(v.numpy()) for key, v in zip(a5.STREAMS, books[0] + books[1], strict=True)}
        from four_stream_shared_independent_panel import hb_state_hash

        if dictionaries != identity["dictionaries"] or hb_state_hash(model) != identity["Hb_model_state_sha256"]:
            raise ValueError("the retained four dictionaries or Hb model changed")
        ids = old_ids.copy()
        for task in shared.TASKS:
            positions = np.flatnonzero(ledger.task.eq(task))
            folder = root / "evaluation" / task
            path = folder / "predictions.npz"
            result = a5.read(folder / "summary.json")
            if (
                file_sha256(path) != selected["owners"][task]["predictions.npz"]
                or file_sha256(folder / "summary.json") != selected["owners"][task]["summary.json"]
                or result["status"] != "completed"
                or result["identity"]["fits"][arm]["weights_sha256"] != identity["tokenizer_sha256"]
            ):
                raise ValueError(f"{task} hard IDs came from a different tokenizer")
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["all_events"], ledger.id.iloc[positions])
                np.testing.assert_array_equal(data["evaluated_events"], ledger.id.iloc[positions][
                    ledger.split.iloc[positions].eq("validation")])
                words = a5.checked_ids(data[f"{arm}_ids"], data["all_events"], positions, old_ids)
            if a5.digest(words) != identity["task_hard_ids"][task]["sha256"]:
                raise ValueError(f"{task} hard IDs differ from the A6 view")
            ids[positions] = words
        output[role] = ledger, ids, xy, books, identity
    if output["candidate"][-1]["Hb_model_state_sha256"] != output["control"][-1]["Hb_model_state_sha256"]:
        raise ValueError("the tokenizer pair lost its common Hb pathway")
    return output


@lru_cache(maxsize=1)
def independent_panels():
    from four_stream_shared_independent_panel import d1, load_independent

    # The legacy panel verifies events and IDs, but its EEG books share model storage across restores.
    panels = load_independent()
    historical_path = shared.OUT / "independent" / "tokenizer_inputs.json"
    expected = a5.read(historical_path)
    if {role: panel[-1] for role, panel in panels.items()} != expected:
        raise ValueError("the independent A6 tokenizer identities changed")
    _, root = d1.joint.contract(d1.joint.INDEPENDENT_CONFIG)
    result = {}
    for role, (ledger, ids, xy, books, identity) in panels.items():
        path = root / identity["intervention"] / "weights.pt"
        if file_sha256(path) != identity["tokenizer_sha256"]:
            raise ValueError("independent dictionary and the scored IDs have different parentage")
        state = torch.load(path, map_location="cpu", weights_only=True)
        corrected = [eeg_books(state), books[1]]
        dictionaries = {key: a5.digest(v.numpy()) for key, v in
                        zip(a5.STREAMS, corrected[0] + corrected[1], strict=True)}
        result[role] = ledger, ids, xy, corrected, dict(
            identity, dictionaries=dictionaries,
            legacy_dictionary_receipt={"sha256": file_sha256(historical_path), "dictionaries": identity["dictionaries"]},
        )
    if (result["candidate"][-1]["dictionaries"] == result["control"][-1]["dictionaries"]
            or result["control"][-1]["dictionaries"] != expected["control"]["dictionaries"]):
        raise ValueError("independent D1 replay must separate alpha and waveform dictionaries")
    return result


def eeg_books(state):
    return [state["eeg"][f"branches.{branch}.quantizer.codebook"].detach().clone() for branch in "SO"]


def load_panel(parent, role):
    if parent not in ("original", "independent") or role not in shared.ROLES:
        raise ValueError("unknown tokenizer parent or role")
    panel = (original_panels() if parent == "original" else independent_panels())[role]
    ledger, ids, xy, books, _ = panel
    if (
        set(ledger.split) != {"train", "validation"}
        or ledger.groupby(full.PERSON).split.nunique().max() != 1
        or ids.shape != (len(ledger), 4, 4, 15)
        or ids.dtype != np.uint16
        or xy.shape != (len(ledger), 2, 4, 2)
        or any(int(ids[:, i].max()) >= len(book) for i, book in enumerate(books[0] + books[1]))
    ):
        raise ValueError("expected public four-stream IDs with disjoint training and development people")
    return panel


class DevicePanel:
    def __init__(self, panel, device):
        self.device = torch.device(device)
        self.ids = torch.as_tensor(panel[1].astype(np.int64), device=self.device)
        self.xy = panel[2].to(self.device)
        self.books = [[book.to(self.device) for book in modality] for modality in panel[3]]

    def scores(self, model, task, rows, source_rows=None):
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        codes = ordered.vectors(self.books, self.ids[rows])
        if source_rows is None:
            return model.tasks[task](codes, self.xy[rows])
        source_rows = torch.as_tensor(source_rows, dtype=torch.long, device=self.device)
        source_codes = ordered.vectors(self.books, self.ids[source_rows])
        return model.tasks[task](codes, self.xy[rows], source_codes=source_codes, source_xy=self.xy[source_rows])


def make_model(old, design, seed, reader=None):
    old = dict(old, shape=dict(old["shape"], coordinates_per_branch=design["width"]))
    model = shared.SharedTasks(old, "fresh_cross", seed, reader)
    relations.adapt_paths(model.tasks[shared.TASKS[0]].reader, design["architecture"], seed=seed)
    return model


def initialize(old, design, panel, parent, role, seed, monitor):
    init = design["init"]
    reader = None
    initialization = {"kind": init}
    if init == "transfer":
        if parent != "original":
            raise ValueError("A6 older-reader transfer is registered only for the original D1 tokenizer")
        reader, receipt = ordered.init_reader(old, "pretrained_cross", seed, panel[-1]["reader_initialization_panel"])
        initialization.update(receipt, checkpoint_sha256=file_sha256(ROOT / receipt["checkpoint"]))
    elif init in ("current", "current_mismatch"):
        if parent != "original":
            raise ValueError("matched current-codebook pretraining is registered on the original D1 pair")
        from pretrain_four_stream_decision import load_pretrained

        pairing = "mismatched" if init == "current_mismatch" else "matched"
        reader, receipt = load_pretrained(role, seed, panel[-1], monitor=monitor, pairing=pairing)
        initialization["pretraining"] = receipt
    return make_model(old, design, seed, reader), initialization


def fit_directory(parent, role, arm, seed, monitor, *, pilot=False):
    scope = ("pilot_monitor" if monitor else "pilot") if pilot else ("monitor" if monitor else "complete")
    return OUT / parent / role / arm / f"seed_{seed}" / scope


def fit_setup(parent, role, arm, seed, monitor, device, *, pilot=False):
    cfg, base, old = contract()
    if seed not in cfg["reader_seeds"]:
        raise ValueError("reader seed is outside the paired design")
    selected = None
    selection_hash = None
    if "base" in cfg["arms"][arm]:
        path = OUT / "selection.json"
        raw = path.read_bytes()
        selected = json.loads(raw)["selected"]
        selection_hash = sha256(raw).hexdigest()
    design = resolve_arm(cfg["arms"], arm, selected)
    panel = load_panel(parent, role)
    model, initialization = initialize(old, design, panel, parent, role, seed, monitor)
    folder = fit_directory(parent, role, arm, seed, monitor, pilot=pilot)
    sources = [__file__, shared.__file__, full.__file__, ordered.__file__,
               ROOT / "src/foundation/typed_span.py", ROOT / "src/foundation/ordered_four_stream.py"]
    if design["architecture"] != "fixed" or design["pairing"] != "matched":
        sources.append(relations.__file__)
    if parent == "independent":
        sources.append(ROOT / "experiments/scripts/four_stream_shared_independent_panel.py")
    identity = dict(
        parent=parent, role=role, arm=arm, seed=seed, scope=folder.name, design=design,
        config_sha256=file_sha256(CONFIG), panel=panel[-1], selection_sha256=selection_hash,
        initialization=initialization,
        sources={str(Path(path).relative_to(ROOT)): file_sha256(path) for path in sources},
    )
    return model.to(device), panel, folder, identity, cfg, base


def fit_support(ledger, training, pairing):
    if pairing == "matched":
        return training, None
    donor = np.full(len(ledger), -1, dtype=np.int64)
    eligible = {}
    for task, events in training.items():
        candidates, _ = relations.donor_indices(ledger, events.index.to_numpy())
        donor[events.index] = candidates
        eligible[task] = events.loc[candidates >= 0]
        support = eligible[task].groupby(full.PERSON).condition.nunique()
        if eligible[task].empty or (support != len(ordered.TASKS[task])).any():
            raise ValueError(f"donor-restricted training loses class support within a retained {task} person")
    return eligible, donor if pairing == "mismatched" else None


@torch.inference_mode()
def predict(model, panel, task, rows, batch, donors=None):
    model.eval()
    parts = []
    for start in range(0, len(rows), batch):
        current = rows[start:start + batch]
        parts.append(panel.scores(model, task, current, None if donors is None else donors[current]).cpu())
    if not parts:
        raise ValueError("empty task scoring cohort")
    scores = torch.cat(parts)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite task scores")
    return scores


def each_head(scores):
    return zip(HEADS, (scores[:, 0], scores[:, 1], scores.mean(1)), strict=True)


def curve_rows(scores, points, task, epoch, scope):
    for name, logits in each_head(scores):
        confidence = points[full.PERSON].copy()
        confidence["confidence"] = logits.softmax(-1).amax(-1).numpy()
        confidence = confidence.groupby(full.PERSON).confidence.mean()
        for row in full.curve_person_rows(logits, points, ordered.TASKS[task]):
            participant = tuple(row[field] for field in full.PERSON)
            yield dict(task=task, epoch=epoch, scope=scope, output=name, **row,
                       confidence=float(confidence.loc[participant]))


def _checked_fit(folder, identity, epochs):
    path = folder / "fit.json"
    receipt = a5.read(path)
    files = {"checkpoint": "model.pt", "curves": "curves.csv", "draws": "draws.csv"}
    if (
        receipt["status"] != "completed" or receipt["identity"] != identity or receipt["epochs"] != epochs
        or any(receipt[f"{name}_sha256"] != file_sha256(folder / filename) for name, filename in files.items())
    ):
        raise ValueError("the completed fit identity or an evidence file changed")
    return receipt


def make_optimizer(groups, training):
    return torch.optim.AdamW([
        {"params": module.parameters(), "lr": training[
            "head_lr" if name == "project" or name.startswith("head.") else "backbone_lr"]}
        for name, module in groups.items()
    ], weight_decay=training["weight_decay"])


def train_epoch(model, device_panel, optimizer, trainable, targets, draws, donors, training,
                objective, first_groups=None):
    model.train()
    count = len(next(iter(draws.values())))
    if any(len(rows) != count for rows in draws.values()):
        raise ValueError("task draws must have equal exposure")
    loss_sum = {task: torch.zeros((), device=device_panel.device) for task in draws}
    first_grad = {}
    for start in range(0, count, training["batch"]):
        optimizer.zero_grad(set_to_none=True)
        for task, draw in draws.items():
            rows = draw[start:start + training["batch"]]
            scores = device_panel.scores(model, task, rows, None if donors is None else donors[rows])
            y = targets[task][torch.as_tensor(rows, device=device_panel.device)]
            loss = task_loss(scores, y, objective)
            if first_groups is not None and start == 0:
                first_grad[task] = shared.gradient_check(loss, first_groups[task])
            (loss / len(draws)).backward()
            loss_sum[task] += loss.detach() * len(rows)
        torch.nn.utils.clip_grad_norm_(trainable, training["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
    return first_grad, {task: loss.item() / count for task, loss in loss_sum.items()}


def fit(parent, role, arm, seed, monitor, *, pilot, device):
    started = time.monotonic()
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("decision reader fitting requires CUDA")
    model, panel, folder, identity, cfg, base = fit_setup(parent, role, arm, seed, monitor, device, pilot=pilot)
    design = identity["design"]
    ledger = panel[0]
    device_panel = DevicePanel(panel, device)
    torch.cuda.reset_peak_memory_stats(device)
    epochs = 1 if pilot else cfg["training"]["epochs"]
    training = base["training"]
    train_rows, held = shared.training_split(ledger, monitor, {"training": {"monitor_fold": 0}})
    train, donors = fit_support(ledger, train_rows, design["pairing"])
    support = {
        task: {"available": len(train_rows[task]), "fit": len(train[task]),
               "fit_people": train[task].groupby(full.PERSON).ngroups, "held": len(held[task]),
               "fit_event_ids_sha256": a5.digest(train[task].id.to_numpy(dtype=str))}
        for task in shared.TASKS
    }
    shared_groups, heads = shared.parameter_groups(model)
    groups = {**shared_groups, **{f"head.{task}": head for task, head in heads.items()}}
    first_groups = {task: shared_groups | {f"head.{task}": heads[task]} for task in shared.TASKS}
    optimizer = make_optimizer(groups, training)
    trainable = [p for p in model.parameters() if p.requires_grad]
    targets = {
        task: torch.as_tensor(
            pd.Categorical(ledger.condition, categories=ordered.TASKS[task]).codes.astype(np.int64), device=device)
        for task in shared.TASKS
    }
    checkpoints = folder / "model.pt"
    with owner_lock(folder):
        if (folder / "fit.json").exists():
            return _checked_fit(folder, identity, epochs)
        first_grad, exposure, curves, begin, elapsed = {}, [], [], 0, 0.0
        if checkpoints.exists():
            previous = full.load_local_fit(checkpoints)
            if previous["identity"] != identity or not 1 <= previous["epoch"] <= epochs:
                raise ValueError("the interrupted fit differs from its registered configuration")
            full.restore_trainable(model, previous["model"])
            optimizer.load_state_dict(previous["optimizer"])
            begin, exposure, curves, first_grad, elapsed = (
                previous[k] for k in ("epoch", "exposure", "curves", "first_grad", "elapsed_seconds"))
        for epoch in range(begin + 1, epochs + 1):
            torch.manual_seed(seed + epoch)
            draws = shared.draw_counts(train, seed, epoch)
            for task, rows in draws.items():
                exposure.append(dict(task=task, epoch=epoch, draws=len(rows),
                                     exact_draw_ids_sha256=a5.digest(ledger.id.iloc[rows].to_numpy(dtype=str)),
                                     donor_draw_ids_sha256=None if donors is None else
                                     a5.digest(ledger.id.iloc[donors[rows]].to_numpy(dtype=str))))
            grad, losses = train_epoch(model, device_panel, optimizer, trainable, targets, draws, donors,
                                       training, design["loss"], first_groups if epoch == 1 else None)
            if epoch == 1:
                first_grad = grad
            if epoch in cfg["training"]["landmarks"]:
                for task in shared.TASKS:
                    for scope, points in (("fit_training_person", train[task]), ("held_training_person", held[task])):
                        if not points.empty:
                            active_donors = donors if scope == "fit_training_person" else None
                            scores = predict(model, device_panel, task, points.index.to_numpy(), training["batch"],
                                             active_donors)
                            curves.extend(curve_rows(scores, points, task, epoch, scope))
            ordered.fixed.checkpoint(checkpoints, dict(
                identity=identity, epoch=epoch, model=full.trainable_state(model), optimizer=optimizer.state_dict(),
                exposure=exposure, curves=curves, first_grad=first_grad, elapsed_seconds=elapsed + time.monotonic() - started,
            ))
            metrics = " ".join(f"{task} loss={loss:.4f}" for task, loss in losses.items())
            print(f"{parent}/{role}/{arm}/{seed}/{folder.name} epoch={epoch}/{epochs} {metrics}", flush=True)
        model.check_sharing()
        full.csv_atomic(pd.DataFrame(curves), folder / "curves.csv")
        full.csv_atomic(pd.DataFrame(exposure), folder / "draws.csv")
        properties = torch.cuda.get_device_properties(device)
        receipt = dict(
            status="completed", identity=identity, epochs=epochs, support=support, task_gradients_l2=first_grad,
            active_parameters=sum(p.numel() for p in trainable), checkpoint_sha256=file_sha256(checkpoints),
            curves_sha256=file_sha256(folder / "curves.csv"), draws_sha256=file_sha256(folder / "draws.csv"),
            gpu=properties.name, torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
            elapsed_seconds=elapsed + time.monotonic() - started, invocation=os.environ.get("INVOCATION_ID"),
        )
        full.json_atomic(folder / "fit.json", receipt)
        return receipt


def load_fit(parent, role, arm, seed, monitor=False, device="cuda"):
    model, panel, folder, identity, cfg, _ = fit_setup(parent, role, arm, seed, monitor, device)
    fit_receipt = _checked_fit(folder, identity, cfg["training"]["epochs"])
    state = full.load_local_fit(folder / "model.pt")
    if state["epoch"] != fit_receipt["epochs"] or state["identity"] != identity:
        raise ValueError("checkpoint disagrees with the completed fit")
    full.restore_trainable(model, state["model"])
    return model.eval(), panel, state, fit_receipt


def prediction_rows(scores, events, task):
    labels = np.asarray(ordered.TASKS[task])
    for name, logits in each_head(scores):
        result = events[ordered.EVENT_COLUMNS + ["split"]].copy()
        result["output"] = name
        result["prediction"] = labels[logits.argmax(-1).numpy()]
        for i, (logit, prob) in enumerate(zip(logits.T.numpy(), logits.softmax(-1).T.numpy(), strict=True)):
            result[f"logit_{i}"] = logit
            result[f"prob_{i}"] = prob
        yield result


def score(parent, role, arm, seed, monitor, device, *, verify=False):
    folder = fit_directory(parent, role, arm, seed, monitor)
    model, panel, state, receipt = load_fit(parent, role, arm, seed, monitor, device)
    device_panel = DevicePanel(panel, device)
    ledger = panel[0]
    base, _ = full.read_config(full.DEFAULT)
    if monitor:
        _, points = shared.training_split(ledger, True, {"training": {"monitor_fold": 0}})
    else:
        points = {task: ledger.loc[ledger.split.eq("validation") & ledger.task.eq(task)] for task in shared.TASKS}
    frames = []
    for task, events in points.items():
        logits = predict(model, device_panel, task, events.index.to_numpy(), base["training"]["batch"])
        frames.extend(prediction_rows(logits, events, task))
    replay = pd.concat(frames, ignore_index=True)
    path, scored = folder / "predictions.csv.gz", folder / "scores.json"
    with owner_lock(folder, "score"):
        if scored.exists() or verify:
            record = a5.read(scored)
            if (
                record["status"] != "completed" or record["identity"] != state["identity"]
                or record["checkpoint_sha256"] != receipt["checkpoint_sha256"]
                or record["predictions_sha256"] != file_sha256(path)
            ):
                raise ValueError("terminal scores do not match the frozen fit")
            saved = pd.read_csv(path, dtype={"subject": str, "record": str, "id": str})
            for field in ("subject", "record", "id"):
                replay[field] = replay[field].astype(str)
            pd.testing.assert_frame_equal(saved, replay, check_dtype=False, rtol=2e-5, atol=2e-6)
            return record
        full.csv_atomic(replay, path)
        result = dict(status="completed", identity=state["identity"], checkpoint_sha256=receipt["checkpoint_sha256"],
                      predictions_sha256=file_sha256(path), rows=len(replay), events=replay.id.nunique())
        full.json_atomic(scored, result)
        return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validate", "pilot", "fit", "score", "verify"))
    cli.add_argument("--arm", action="append")
    cli.add_argument("--parent", choices=("original", "independent"), default="original")
    cli.add_argument("--role", choices=shared.ROLES, default="candidate")
    cli.add_argument("--seed", type=int, default=1201)
    cli.add_argument("--monitor", action="store_true")
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.stage == "validate":
        contract()
        ledger = load_panel(args.parent, args.role)[0]
        print(ledger.groupby(["split", "task"]).size().to_string(), flush=True)
        return
    if args.arm is None:
        cli.error("--arm is required")
    for arm in args.arm:
        if args.stage in ("fit", "pilot"):
            fit(args.parent, args.role, arm, args.seed, args.monitor, pilot=args.stage == "pilot", device=args.device)
        else:
            score(args.parent, args.role, arm, args.seed, args.monitor, args.device, verify=args.stage == "verify")


if __name__ == "__main__":
    main()
