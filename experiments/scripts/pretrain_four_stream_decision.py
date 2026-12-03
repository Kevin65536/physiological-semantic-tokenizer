"""Fit the masked reader on the frozen D1 IDs for the shared decision study."""

import argparse
from hashlib import sha256
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml

import train_four_stream_changed_tokenizer_reader as a5
from run_dual_component_tokenizer import owner_lock
from src.foundation.typed_span import observed_view, view_codes
from src.utils.io import file_sha256


full = a5.full
fixed = full.ordered.fixed
ROOT = a5.ROOT
OUT = a5.RUN.with_name("20261202_v4") / "pretraining"
CONFIG = a5.CONFIG.with_name("four_stream_decision_pretrain_v1.yaml")
PANEL_RECEIPT = a5.RUN / "shared_task_reader/original/tokenizer_inputs.json"
PAIRINGS = ("matched", "mismatched", "no_cross")
ROLES = {"candidate": "alpha", "control": "waveform"}
SEEDS = (1201, 1217)


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    earlier = yaml.safe_load(fixed.BASE_CONFIG.with_name("fixed_span_reader_continuation_v1.yaml").read_text())
    tr = cfg["training"]
    old = earlier["training"]
    if (
        ROOT / cfg["output"] != OUT or cfg["tokenizer_parent"] != "original_D1"
        or cfg["scope"] != dict(splits=["train"], test="forbidden", protected="forbidden")
        or tuple(cfg["tasks"]) != a5.TASKS or cfg["roles"] != ROLES or tuple(cfg["reader_seeds"]) != SEEDS
        or tuple(cfg["pairings"]) != PAIRINGS or cfg["mask"] != earlier["mask"]
        or (tr["schedule_seed"], tr["steps"], tr["batch"], tr["learning_rate"],
            tr["gradient_clip"], tr["checkpoint_interval"], tr["weight_decay"], tr["monitor_fold"])
        != (old["seed"], old["steps"], old["batch"], old["learning_rate"],
            old["clip"], old["checkpoint_interval"], .01, 0)
    ):
        raise ValueError("the train-only masked pretraining contract changed")
    return cfg


def training_events(ledger, monitor, fold):
    fit = []
    for task in a5.TASKS:
        events = ledger.loc[ledger.split.eq("train") & ledger.task.eq(task)]
        if monitor:
            events = full.person_folds(events, 3)[fold][0]
        fit.append(events)
    eligible = pd.concat(fit).sort_index()
    admitted = eligible.loc[eligible.donor.ge(0)]
    donors = admitted.index.get_indexer(admitted.donor)
    key = ["dataset", "subject", "record", "task", "condition", "split"]
    start = ["eeg_start", "hb_start"]
    if (
        admitted.empty or (donors < 0).any()
        or not admitted[key].reset_index(drop=True).equals(admitted.iloc[donors][key].reset_index(drop=True))
        or (np.abs(admitted[start].to_numpy() - admitted.iloc[donors][start].to_numpy()) < 30).any()
    ):
        raise ValueError("a training donor is unavailable, mismatched or overlaps the target")
    coverage = {
        task: {
            "eligible": len(eligible.loc[eligible.task.eq(task)]),
            "admitted": len(admitted.loc[admitted.task.eq(task)]),
            "people": admitted.loc[admitted.task.eq(task), full.PERSON].drop_duplicates().shape[0],
        }
        for task in a5.TASKS
    }
    return admitted, donors, coverage


def load_training_data(role, monitor, cfg):
    fixed.validate()
    base = fixed.panel_identity()
    panel = a5.read(fixed.PANEL_DIR / "panel.json")
    selection_path = a5.OUT / "selection.json"
    selection = a5.read(selection_path)
    identity = a5.read(PANEL_RECEIPT)[role]
    if (
        panel["status"] != "completed" or panel["identity"] != base
        or selection["status"] != "frozen_before_new_reader_training"
        or (selection["selected"], selection["root"], selection[role]) != ("D1", "joint_alpha", ROLES[role])
        or selection["config_sha256"] != file_sha256(a5.CONFIG)
        or identity["reader_initialization_panel"] != base
        or identity["selection_sha256"] != file_sha256(selection_path) or identity["intervention"] != ROLES[role]
    ):
        raise ValueError("retained parent or D1 selection changed")
    ledger = fixed.ledger()
    train = ledger.loc[ledger.split.eq("train")]
    events, donors, coverage = training_events(ledger, monitor, cfg["training"]["monitor_fold"])
    data = {"events": events, "donors": donors, "coverage": coverage}
    input_path = fixed.PANEL_DIR / "train.npz"
    with np.load(input_path, allow_pickle=False) as fields:
        np.testing.assert_array_equal(fields["events"], train.id)
        ix = train.index.get_indexer(events.index)
        for name in ("eeg", "hb", "xy", "xyz"):
            array = fields[name][ix]
            if not np.isfinite(array).all():
                raise ValueError(f"nonfinite cached input {name}")
            data[name] = torch.from_numpy(array)
    if (
        data["eeg"].shape != (len(events), 4, 15, 400) or data["hb"].shape != (len(events), 4, 15, 40)
        or data["xy"].shape != (len(events), 2, 4, 2) or data["xyz"].shape != (len(events), 2, 4, 3)
    ):
        raise ValueError("cached four-site windows or geometry changed shape")

    arm = ROLES[role]
    owner = a5.RUN / selection["root"]
    weight = owner / arm / "weights.pt"
    completed = a5.read(weight.with_name("done.json"))
    if (completed["status"], completed["identity"]["parent"], completed["weights_sha256"]) != (
        "completed", base, identity["tokenizer_sha256"]
    ) or file_sha256(weight) != identity["tokenizer_sha256"]:
        raise ValueError("the D1 tokenizer checkpoint changed")
    model = fixed.load_parent()
    state = torch.load(weight, map_location="cpu", weights_only=True)
    if set(state) != {"eeg", "local_o"}:
        raise ValueError("D1 must contain only the EEG intervention")
    a5.joint.apply_state(model, state)
    books = fixed.load_books(model.nets)
    if {key: a5.digest(v.numpy()) for key, v in zip(a5.STREAMS, books[0] + books[1], strict=True)} != identity["dictionaries"]:
        raise ValueError("the reader inputs and tokenizer lookup differ")

    ids = np.empty((len(events), 4, 4, 15), dtype=np.uint16)
    for task in a5.TASKS:
        folder = owner / "evaluation" / task
        path = folder / "predictions.npz"
        report_path = folder / "summary.json"
        if (
            file_sha256(path) != selection["owners"][task]["predictions.npz"]
            or file_sha256(report_path) != selection["owners"][task]["summary.json"]
        ):
            raise ValueError("the retained D1 IDs changed")
        report = a5.read(report_path)
        if report["status"] != "completed" or report["identity"]["fits"][arm]["weights_sha256"] != identity["tokenizer_sha256"]:
            raise ValueError("the retained ID archive belongs to a different tokenizer")
        task_events = ledger.loc[ledger.task.eq(task)]
        use = events.task.eq(task)
        task_rows = task_events.index.get_indexer(events.index[use])
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["all_events"], task_events.id)
            current = archive[f"{arm}_ids"]
            if (
                current.shape != (len(task_events), 4, 4, 15) or current.dtype != np.uint16
                or a5.digest(current) != identity["task_hard_ids"][task]["sha256"]
                or (task_rows < 0).any() or not task_events.split.iloc[task_rows].eq("train").all()
            ):
                raise ValueError("the D1 target IDs are outside the retained training grid")
            ids[use] = current[task_rows]
    if any(int(ids[:, b].max()) >= len(book) for b, book in enumerate(books[0] + books[1])):
        raise ValueError("D1 target outside its frozen codebook")
    data["ids"] = ids
    data["train_cache_sha256"] = file_sha256(input_path)
    return data, model, identity


def exposure_order(events, tr, steps):
    rng = np.random.default_rng(tr["schedule_seed"])
    count = steps * tr["batch"]
    complete = count // len(events) + 1
    return np.concatenate([rng.permutation(len(events)) for _ in range(complete)])[:count].reshape(steps, tr["batch"])


def raw_mask(data, indices, step, modality, family, seed):
    generator = torch.Generator().manual_seed(seed + step)
    return fixed.mask_for(data, indices, modality, family, generator)


@torch.no_grad()
def masked_ids(net, raw, hidden, modality):
    gain = torch.ones(raw.shape[1], dtype=raw.dtype, device=raw.device)
    _, ids = view_codes(net, observed_view(raw, hidden, modality, gain))
    return torch.stack(ids, dim=1)


def vectors(books, ids):
    return [book[ids[:, b]] for b, book in enumerate(books)]


def masked_objective(reader, source, target, xy, hidden, modality, labels, *, paired, source_xy):
    context = reader.encode_target(
        source, target, xy, hidden, modality, (0, 1) if paired else (), "joint", source_xy=source_xy,
    )
    loss, accuracy = [], []
    for branch, vector in enumerate(context):
        logits = reader.output[2 * modality + branch](vector[hidden])
        actual = labels[:, branch][hidden]
        loss.append(F.cross_entropy(logits, actual))
        with torch.no_grad():
            accuracy.append((logits.argmax(-1) == actual).float().mean())
    return torch.stack(loss), torch.stack(accuracy)


@torch.no_grad()
def replay_unmasked(data, nets, device, batch):
    # Use the first two batches of each task to check the stored target coordinate.
    agreements = []
    sample = np.concatenate([
        np.flatnonzero(data["events"].task.eq(task))[:2 * batch] for task in a5.TASKS
    ])
    for indices in np.array_split(sample, math.ceil(len(sample) / batch)):
        hidden = torch.zeros(len(indices), 4, 15, dtype=torch.bool, device=device)
        actual = [
            masked_ids(nets[m], data[name][indices].to(device), hidden, m).cpu().numpy()
            for m, name in enumerate(fixed.MODS)
        ]
        agreements.append(np.concatenate(actual, axis=1) == data["ids"][indices])
    result = np.concatenate(agreements).mean(axis=(0, 2, 3))
    if (result < .99).any():
        raise ValueError(f"full-window CUDA IDs drifted from the D1 target coordinate: {result}")
    return dict(events=len(sample), agreement=dict(zip(a5.STREAMS, result.tolist(), strict=True)))


def outcome_directory(role, pairing, seed, monitor, pilot=False):
    if role not in ROLES or pairing not in PAIRINGS or seed not in SEEDS or (monitor and pilot):
        raise ValueError("expected a registered role, pairing, seed and fit type")
    return OUT / role / pairing / f"seed_{seed}" / ("pilot" if pilot else "monitor" if monitor else "complete")


def fit(role, pairing, seed, *, monitor=False, pilot=False):
    cfg = contract()
    if not torch.cuda.is_available():
        raise RuntimeError("masked reader training requires a CUDA device")
    device = torch.device("cuda")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    tr = cfg["training"]
    steps = 12 if pilot else tr["steps"]
    folder = outcome_directory(role, pairing, seed, monitor, pilot)
    checkpoint, done = folder / "checkpoint.pt", folder / "done.json"
    with owner_lock(folder):
        wall_start = time.monotonic()
        data, model, panel_identity = load_training_data(role, monitor, cfg)
        order = exposure_order(data["events"], tr, steps)
        identity = dict(
            role=role, pairing=pairing, seed=seed, monitor=monitor, pilot=pilot, steps=steps,
            panel=panel_identity, config_sha256=file_sha256(CONFIG), fitter_sha256=file_sha256(__file__),
            mask_sha256=file_sha256(fixed.__file__),
            train_cache_sha256=data["train_cache_sha256"], exposure_sha256=a5.digest(order),
            training_events_sha256=a5.digest(data["events"].id.to_numpy(dtype=str)),
        )
        if done.is_file():
            result = a5.read(done)
            if result["identity"] != identity or result["checkpoint_sha256"] != file_sha256(checkpoint):
                raise ValueError("completed masked pretraining identity changed")
            return result
        nets = model.nets.to(device).eval().requires_grad_(False)
        books = fixed.load_books(nets)
        replay = replay_unmasked(data, nets, device, tr["batch"])
        reader = fixed.make_reader("typed", seed=seed).to(device)
        optimizer = torch.optim.AdamW(reader.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
        first_step, history, exposure, visibility, prior_seconds = 0, [], [], [], 0.
        if checkpoint.is_file():
            old = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (
                old["identity"] != identity or not 0 < old["step"] <= steps
                or len(old["history"]) != old["step"] or len(old["exposure"]) != old["step"]
            ):
                raise ValueError("interrupted masked pretraining identity changed")
            first_step, history, exposure, visibility, prior_seconds = (
                old[k] for k in ("step", "history", "exposure", "visibility", "training_seconds")
            )
            reader.load_state_dict(old["reader"])
            optimizer.load_state_dict(old["optimizer"])

        launch = dict(
            supervisor=os.environ.get("INVOCATION_ID"), pid=os.getpid(),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), device=torch.cuda.get_device_name(),
            cpu_affinity=sorted(os.sched_getaffinity(0)), threads=torch.get_num_threads(), resumed_step=first_step,
            identity=identity,
        )
        full.json_atomic(folder / "launch.json", launch)
        torch.cuda.reset_peak_memory_stats()
        training_start = time.monotonic()
        reader.train()
        for i in range(first_step, steps):
            indices = order[i]
            modality, family = i % 2, fixed.FAMILIES[i // 2 % len(fixed.FAMILIES)]
            opposite = 1 - modality
            source_rows = data["donors"][indices] if pairing == "mismatched" else indices
            hidden_cpu = raw_mask(data, indices, i, modality, family, tr["schedule_seed"])
            hidden = hidden_cpu.to(device)
            raw = data[fixed.MODS[modality]][indices].to(device)
            ids = masked_ids(nets[modality], raw, hidden, modality)
            if i < 2 * len(fixed.FAMILIES):
                substitute = torch.where(hidden[..., None], raw + 1000, raw)
                if not torch.equal(ids, masked_ids(nets[modality], substitute, hidden, modality)):
                    raise ValueError("raw hidden samples affect visible-token computation")
                visibility.append(f"{fixed.MODS[modality]}:{family}")
            labels = torch.as_tensor(data["ids"][indices, 2*modality:2*modality+2].astype(np.int64), device=device)
            source_ids = torch.as_tensor(data["ids"][source_rows, 2*opposite:2*opposite+2].astype(np.int64), device=device)
            source = vectors(books[opposite], source_ids)
            target = vectors(books[modality], ids)
            xy = data["xy"][indices].to(device)
            source_xy = data["xy"][source_rows, opposite].to(device) if pairing == "mismatched" else None
            optimizer.zero_grad(set_to_none=True)
            loss, accuracy = masked_objective(
                reader, source, target, xy, hidden, modality, labels, paired=pairing != "no_cross", source_xy=source_xy,
            )
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), tr["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            step = i + 1
            history.append([step, fixed.MODS[modality], family, *loss.detach().div(math.log(2)).tolist(), *accuracy.tolist()])
            exposure.append([step, a5.digest(hidden_cpu.numpy()), int(hidden_cpu.sum()), source_rows.tolist()])
            if step % tr["checkpoint_interval"] == 0 or step == steps:
                state = dict(identity=identity, step=step, reader=reader.state_dict(), optimizer=optimizer.state_dict(),
                             history=history, exposure=exposure, visibility=visibility,
                             training_seconds=prior_seconds + time.monotonic() - training_start)
                fixed.checkpoint(checkpoint, state)
                print(f"{role}/{pairing}/{seed} step {step}/{steps}, training seconds {state['training_seconds']:.1f}", flush=True)
        if len(visibility) != 2 * len(fixed.FAMILIES):
            raise ValueError("raw-mask perturbation audit did not cover all modality and family cells")
        train = pd.DataFrame(history, columns=["step", "modality", "mask", "S_bits", "O_bits", "S_acc", "O_acc"])
        full.csv_atomic(train, folder / "training.csv")
        masks = pd.DataFrame([row[:3] for row in exposure], columns=["step", "mask_sha256", "ids_per_branch"])
        full.csv_atomic(masks, folder / "masks.csv")
        points = data["events"].id.to_numpy()
        draws = pd.DataFrame({
            "step": np.repeat(np.arange(1, steps + 1), tr["batch"]),
            "target_event": points[order.ravel()],
            "source_event": points[np.asarray([row[3] for row in exposure]).ravel()] if pairing != "no_cross" else None,
        })
        full.csv_atomic(draws, folder / "draws.csv")
        result = dict(
            status="completed", identity=identity, checkpoint_sha256=file_sha256(checkpoint),
            exposure=steps * tr["batch"], distinct_events=len(np.unique(order)), coverage=data["coverage"],
            scored_ids_per_branch={key: int(masks.loc[train.modality.eq(key), "ids_per_branch"].sum())
                                   for key in fixed.MODS},
            unmasked_id_replay=replay, hidden_raw_perturbation_equal=visibility,
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            training_seconds=prior_seconds + time.monotonic() - training_start,
            wall_seconds=time.monotonic() - wall_start,
        )
        full.json_atomic(done, result)
        return result


def load_pretrained(role, seed, panel_identity, *, monitor=False, pairing="matched"):
    cfg = contract()
    folder = outcome_directory(role, pairing, seed, monitor)
    receipt = a5.read(folder / "done.json")
    path = folder / "checkpoint.pt"
    expected = dict(
        role=role, pairing=pairing, seed=seed, monitor=monitor, pilot=False,
        steps=cfg["training"]["steps"], panel=panel_identity, config_sha256=file_sha256(CONFIG),
    )
    if (
        receipt["status"] != "completed"
        or any(receipt["identity"].get(k) != v for k, v in expected.items())
        or receipt["checkpoint_sha256"] != file_sha256(path)
    ):
        raise ValueError("missing or incompatible terminal current-codebook initialization")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["identity"] != receipt["identity"] or saved["step"] != expected["steps"]:
        raise ValueError("current-codebook checkpoint and terminal receipt disagree")
    reader = fixed.make_reader("typed", seed=seed)
    reader.load_state_dict(saved["reader"])
    return reader, dict(
        checkpoint=str(path.relative_to(ROOT)), checkpoint_sha256=receipt["checkpoint_sha256"],
        receipt=str((folder / "done.json").relative_to(ROOT)), initialization="current_codebook_masked",
        pairing=pairing, step=saved["step"], **{"pretraining_seconds": receipt["training_seconds"]},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit",))
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--pairing", choices=PAIRINGS, default="matched")
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    fit_type = parser.add_mutually_exclusive_group()
    fit_type.add_argument("--monitor", action="store_true")
    fit_type.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    fit(args.role, args.pairing, args.seed, monitor=args.monitor, pilot=args.pilot)


if __name__ == "__main__":
    main()
