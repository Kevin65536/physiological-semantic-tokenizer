"""Fit and audit a small ordered task reader on the retained public four-stream panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
import torch
from torch import nn
from torch.nn import functional as F
import yaml

import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import owner_lock
from src.foundation.ordered_four_stream import OrderedFourStreamTasks
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = fixed.ROOT
DEFAULT_CONFIG = fixed.CONFIG.with_name("four_stream_ordered_training_v2.yaml")
ARMS = ("pretrained_cross", "pretrained_no_cross", "fresh_cross", "fresh_no_cross")
SOURCES = ("paired", "no_message", "rotate_time", "rotate_site", "mismatch")
TASKS = {"mental_arithmetic": ["BL", "MA"], "wg": ["BL", "WG"]}
EVENT_COLUMNS = ["task", "dataset", "subject", "record", "event", "id", "condition"]


def read_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if (
        cfg["scope"] != dict(splits=list(fixed.SPLITS), test="forbidden", protected="forbidden")
        or ROOT / cfg["panel"] != fixed.PANEL_DIR
        or ROOT / cfg["parent"] != fixed.PARENT
        or cfg["parent_seed"] != fixed.CFG["parent_seed"]
        or cfg["shape"] != dict(sites=4, slots=15, seconds_per_slot=2, coordinates_per_branch=8)
        or cfg["labels"] != TASKS
        or set(cfg["seeds"]) != {1201, 1217}
        or tuple(cfg["arms"]) != ARMS
        or cfg["arms"] != {
            arm: dict(pretrained=arm.startswith("pretrained"), cross=not arm.endswith("no_cross")) for arm in ARMS
        }
    ):
        raise ValueError("ordered reader public panel, shape, or arm contract changed")
    tr = cfg["training"]
    if any(tr[key] <= 0 for key in ("epochs", "batch", "head_lr", "reader_lr", "clip")) or tr["weight_decay"] < 0:
        raise ValueError("invalid training budget")
    controls = cfg["source_controls"]
    if not 0 < controls["rotate_slots"] < 15 or not 0 < controls["rotate_sites"] < 4:
        raise ValueError("source rotation must change the source grid")
    return cfg


def artifact(out, task, arm, seed):
    return out / task / arm / f"seed_{seed}"


@lru_cache(maxsize=1)
def load_panel(config):
    cfg = read_config(config)
    fixed.validate()
    identity = fixed.panel_identity()
    record = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    if record["status"] != "completed" or record["identity"] != identity:
        raise ValueError("retained fixed panel changed")
    m = fixed.ledger()
    ids = fixed.reference_ids(json.dumps(identity, sort_keys=True), {"m": m})
    if ids.shape != (len(m), 4, 4, 15) or ids.dtype != np.uint16:
        raise ValueError("expected retained IDs on the four-stream position grid")
    xy = torch.empty(len(m), 2, 4, 2)
    for split in fixed.SPLITS:
        ix = np.flatnonzero(m.split.eq(split))
        with np.load(fixed.PANEL_DIR / f"{split}.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["events"], m.id.iloc[ix])
            xy[ix] = torch.from_numpy(saved["xy"])
    if not torch.isfinite(xy).all():
        raise ValueError("nonfinite geometry on an admitted site")
    for task, labels in cfg["labels"].items():
        observed = m[m.task.eq(task)].groupby(["split", "subject"]).condition.agg(set)
        if set(observed.index.get_level_values("split")) != set(fixed.SPLITS) or not observed.map(set(labels).__eq__).all():
            raise ValueError(f"unexpected per-person class support in {task}")
    parent = fixed.load_parent(cfg["parent_seed"])
    books = fixed.load_books(parent.nets)
    if any(int(ids[:, b].max()) >= len(book) for b, book in enumerate(books[0] + books[1])):
        raise ValueError("retained ID outside its branch vocabulary")
    return m, ids, xy, books, identity


def init_reader(cfg, arm, seed, data_identity):
    design = cfg["arms"][arm]
    old_arm = "typed" if design["cross"] else "no_cross"
    reader = fixed.make_reader(old_arm, seed=seed)
    if not design["pretrained"]:
        return reader, None
    config = fixed.CONFIG.with_name(cfg["seeds"][seed])
    old = yaml.safe_load(config.read_text())
    recorded_seed = old["repeat"]["reader_seed"] if "repeat" in old else old["training"]["seed"]
    steps = old["repeat"]["steps"][old_arm] if "repeat" in old else old["training"]["steps"]
    if (
        recorded_seed != seed or old["scope"] != cfg["scope"] or old["parent"] != cfg["parent"]
        or old["parent_seed"] != cfg["parent_seed"] or steps != 1152
    ):
        raise ValueError("pretrained reader is outside its registered identity")
    folder = ROOT / old["output"] / old_arm
    path = folder / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    done = fixed.base.read(folder / "done.json")
    expected = dict(parent=json.dumps(data_identity, sort_keys=True), contract=file_sha256(config),
                    arm=old_arm, phase="training")
    # The continuation predates the explicit top-level reader seed in the repeat record.
    completed_seed = done["reader_seed"] if "repeat" in old else done["configuration"]["training"]["seed"]
    if (
        checkpoint["signature"] != expected or checkpoint["step"] != steps or done["status"] != "completed"
        or done["steps"] != steps or completed_seed != seed or done["checkpoint_signature"] != expected
    ):
        raise ValueError("pretrained reader checkpoint identity changed")
    reader.load_state_dict(checkpoint["reader"])
    return reader, dict(checkpoint=str(path.relative_to(ROOT)), step=steps, **expected)


def make_model(cfg, task, arm, seed, reader=None):
    design = cfg["arms"][arm]
    if reader is None:
        reader = fixed.make_reader("typed" if design["cross"] else "no_cross", seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return OrderedFourStreamTasks(reader, len(cfg["labels"][task]), cfg["shape"]["coordinates_per_branch"],
                                      cross=design["cross"])


def load_task_checkpoint(path, cfg=DEFAULT_CONFIG):
    config = read_config(cfg)
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    signature = state["signature"]
    done = fixed.base.read(path.parent / "done.json")
    if (
        signature["config_sha256"] != file_sha256(cfg) or signature["panel"] != fixed.panel_identity()
        or done["status"] != "completed" or done["identity"] != signature
        or state["epoch"] != config["training"]["epochs"]
    ):
        raise ValueError("ordered task checkpoint has no matching terminal record")
    model = make_model(config, signature["task"], signature["arm"], signature["seed"])
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


def event_probabilities(train):
    class_count = train.groupby("subject").condition.transform("nunique").to_numpy()
    event_count = train.groupby(["subject", "condition"]).condition.transform("size").to_numpy()
    return 1.0 / (train.subject.nunique() * class_count * event_count)


def ordered_draws(train, probabilities, seed, epoch):
    generator = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    return generator.choice(train.index.to_numpy(), size=len(train), replace=True, p=probabilities)


def vectors(books, ids):
    return [fixed.code_vectors(book, ids[:, 2 * mod:2 * mod + 2]) for mod, book in enumerate(books)]


def source_batch(panel, ix, source, settings):
    m, ids, xy, _, _ = panel
    donor = ix
    geometry = xy[ix]
    if source == "mismatch":
        donor = m.donor.iloc[ix].to_numpy()
        if (donor < 0).any():
            raise ValueError("real donor tried to read unsupported event")
        geometry = xy[donor]
    source_ids = ids[donor]
    if source == "rotate_time":
        source_ids = np.roll(source_ids, settings["rotate_slots"], axis=3)
    if source == "rotate_site":
        shift = settings["rotate_sites"]
        source_ids = np.roll(source_ids, shift, axis=2)
        geometry = geometry.roll(shift, dims=2)
    return source_ids, geometry, donor


@torch.inference_mode()
def evaluate(model, panel, task, arm, seed, cfg, out, *, batch):
    m, ids, xy, books, _ = panel
    labels = np.asarray(cfg["labels"][task])
    indices = np.flatnonzero(m.task.eq(task) & m.split.eq("validation"))
    frames = []
    source_specs = cfg["source_controls"]
    for source in SOURCES if model.cross else ("paired",):
        supported = indices if source != "mismatch" else indices[m.donor.iloc[indices].ge(0).to_numpy()]
        parts = []
        for start in range(0, len(supported), batch):
            ix = supported[start:start + batch]
            source_ids, geometry, _ = source_batch(panel, ix, source, source_specs)
            target = vectors(books, ids[ix])
            other = target if source in ("paired", "no_message") else vectors(books, source_ids)
            parts.append(model(target, xy[ix], source_codes=other, source_xy=geometry,
                               use_cross=source != "no_message"))
        if not parts:
            continue
        modality = torch.cat(parts)
        # Fixed mean of modality logits. This is a true late-fusion control for no-cross arms.
        methods = [(arm, modality.mean(1))]
        if source == "paired":
            methods.extend((f"{arm}_{name}", modality[:, i]) for i, name in enumerate(("eeg", "hb")))
        for method, logits in methods:
            if not torch.isfinite(logits).all():
                raise ValueError(f"nonfinite terminal scores in {task}/{arm}/seed {seed}")
            frame = m.iloc[supported][EVENT_COLUMNS].copy()
            frame["reader_seed"] = seed
            frame["scope"] = "people" if source == "paired" else f"source_{source}"
            frame["method"] = method
            frame["prediction"] = labels[logits.argmax(-1).numpy()]
            for label, column in zip(labels, logits.T.numpy(), strict=True):
                frame["score_" + label] = column
            frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)
    if model.cross:
        trace(model, panel, predictions, indices, task, arm, seed, source_specs, out)
    return predictions


def trace(model, panel, predictions, ix, task, arm, seed, source_specs, out):
    m, ids, xy, books, _ = panel
    full = predictions[predictions.scope.eq("people") & predictions.method.eq(arm)]
    fixed_ix = m.iloc[ix].groupby("subject", sort=True).head(1).index.to_numpy()
    random_ix = np.random.default_rng(seed).choice(ix, size=2, replace=False)
    correct = full.prediction.eq(full.condition)
    margin = (full["score_BL"] - full[f"score_{TASKS[task][1]}"]).abs()
    difficult = ix[np.lexsort((-margin.to_numpy(), correct.to_numpy()))[:2]]
    selection = {"fixed_first_event_per_person": fixed_ix, "random_two": random_ix, "difficult_two": difficult}
    rows = []
    arrays = {}
    for source in SOURCES:
        ix = np.unique(np.concatenate(list(selection.values())))
        if source == "mismatch":
            ix = ix[m.donor.iloc[ix].ge(0).to_numpy()]
        if not len(ix):
            continue
        source_ids, geometry, donor = source_batch(panel, ix, source, source_specs)
        logits, traces = model(vectors(books, ids[ix]), xy[ix], source_codes=vectors(books, source_ids),
                               source_xy=geometry, use_cross=source != "no_message", inspect=True)
        fields = {"event": m.id.iloc[ix].to_numpy(dtype=str), "source_event": m.id.iloc[donor].to_numpy(dtype=str),
                  "target_ids": ids[ix], "source_ids": source_ids, "logits": logits.numpy()}
        for target, paths in enumerate(traces):
            for path, (weight, message) in paths.items():
                fields[f"target{target}_path{path}_weight"] = weight.numpy().astype(np.float16)
                fields[f"target{target}_path{path}_message"] = message.numpy().astype(np.float16)
        arrays.update({f"{source}__{key}": values for key, values in fields.items()})
        event_ids = m.id.iloc[ix].to_numpy()
        for category, selected in selection.items():
            rows.extend(dict(source=source, category=category, id=event_ids[i], donor=fields["source_event"][i])
                        for i in np.flatnonzero(np.isin(ix, selected)))
    save_npz_atomic(out / "path_trace.npz", **arrays)
    pd.DataFrame(rows).to_csv(out / "path_trace_events.csv", index=False)


def collect_identity(config, task, arm, seed, panel, initialization):
    return dict(
        task=task, arm=arm, seed=seed, panel=panel, initialization=initialization,
        config_sha256=file_sha256(config),
        sources={str(path.relative_to(ROOT)): file_sha256(path) for path in (
            Path(__file__).resolve(), ROOT / "src/foundation/ordered_four_stream.py",
            ROOT / "src/foundation/typed_span.py", Path(fixed.__file__).resolve(),
        )},
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        torch=str(torch.__version__), numpy=np.__version__,
    )


def fit(config, task, arm, seed):
    cfg = read_config(config)
    design = cfg["training"]
    out = artifact(ROOT / cfg["output"], task, arm, seed)
    with owner_lock(out):
        start = time.monotonic()
        panel = load_panel(str(config))
        m, ids, xy, books, data_identity = panel
        reader, initialization = init_reader(cfg, arm, seed, data_identity)
        signature = collect_identity(config, task, arm, seed, data_identity, initialization)
        terminal = out / "done.json"
        if terminal.exists():
            done = fixed.base.read(terminal)
            if done["identity"] != signature or done["status"] != "completed" or not (out / "predictions.csv.gz").is_file():
                raise ValueError("existing task run has a different identity or missing evidence")
            return str(out)
        model = make_model(cfg, task, arm, seed, reader)
        trainable_paths = [p for p in model.reader.paths.parameters() if p.requires_grad]
        modality_parameters = [
            list(model.ordered[mod].parameters()) + list(model.project[2 * mod:2 * mod + 2].parameters())
            for mod in range(2)
        ]
        parameters = modality_parameters[0] + modality_parameters[1]
        optimizer = torch.optim.AdamW([
            dict(params=parameters, lr=design["head_lr"]),
            dict(params=trainable_paths, lr=design["reader_lr"]),
        ], weight_decay=design["weight_decay"])
        train = m[m.task.eq(task) & m.split.eq("train")]
        labels = cfg["labels"][task]
        target = {i: labels.index(v) for i, v in train.condition.items()}
        probabilities = event_probabilities(train)
        epoch, curve = 0, []
        checkpoint = out / "checkpoint.pt"
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["signature"] != signature or not 0 <= state["epoch"] <= design["epochs"]:
                raise ValueError("existing training checkpoint is incompatible")
            epoch, curve = state["epoch"], state["curve"]
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
        initial = epoch
        batch = design["batch"]
        for epoch in range(epoch + 1, design["epochs"] + 1):
            begin = time.monotonic()
            order = ordered_draws(train, probabilities, seed, epoch)
            loss_sum, gradient_sum = 0.0, 0.0
            model.train()
            for start_index in range(0, len(order), batch):
                ix = order[start_index:start_index + batch]
                y = torch.tensor([target[i] for i in ix])
                optimizer.zero_grad(set_to_none=True)
                scores = model(vectors(books, ids[ix]), xy[ix])
                loss = (F.cross_entropy(scores[:, 0], y) + F.cross_entropy(scores[:, 1], y)) / 2
                loss.backward()
                gradients = [nn.utils.clip_grad_norm_(p, design["clip"], error_if_nonfinite=True)
                             for p in (*modality_parameters, trainable_paths) if p]
                optimizer.step()
                loss_sum += loss.item() * len(ix)
                gradient_sum += torch.linalg.vector_norm(torch.stack(gradients)).item() * len(ix)
            seconds = time.monotonic() - begin
            curve.append(dict(epoch=epoch, task_loss=loss_sum / len(order), gradient_norm=gradient_sum / len(order),
                              epoch_seconds=seconds, draws=len(order)))
            fixed.checkpoint(checkpoint, dict(signature=signature, epoch=epoch, curve=curve,
                                              model=model.state_dict(), optimizer=optimizer.state_dict()))
            print(f"{task} {arm} seed={seed} epoch={epoch}/{design['epochs']} loss={loss_sum/len(order):.4f} "
                  f"draws_per_s={len(order)/seconds:.1f}", flush=True)
        pd.DataFrame(curve).to_csv(out / "training.csv", index=False)
        exposure = pd.DataFrame({"index": train.index, "id": train.id, "probability_per_draw": probabilities})
        drawn = [ordered_draws(train, probabilities, seed, i) for i in range(1, design["epochs"] + 1)]
        exposure["draws"] = exposure["index"].map(pd.Series(np.concatenate(drawn)).value_counts()).fillna(0).astype(int)
        exposure.to_csv(out / "exposure.csv", index=False)
        model.eval()
        predictions = evaluate(model, panel, task, arm, seed, cfg, out, batch=batch)
        predictions.to_csv(out / "predictions.csv.gz", index=False)
        write_json(terminal, dict(status="completed", identity=signature, epochs=design["epochs"],
                                  epochs_this_launch=design["epochs"] - initial, draws=len(train) * design["epochs"],
                                  training_people=int(train.subject.nunique()), threads=torch.get_num_threads(),
                                  wall_seconds=time.monotonic() - start, predictions=len(predictions)))
    return str(out)


def old_predictions(cfg, m):
    legacy = cfg["old_predictions"]
    expected = m[m.task.isin(TASKS) & m.split.eq("validation")][EVENT_COLUMNS].sort_values("id")
    fields = EVENT_COLUMNS + ["scope", "method", "prediction", "score_BL", "score_MA", "score_WG"]
    old = pd.read_csv(ROOT / legacy["file"], usecols=fields)
    old = old[old.task.isin(TASKS) & old.scope.eq("people") & old.method.isin(legacy["methods"])].copy()
    if set(old.method) != set(legacy["methods"]):
        raise ValueError("required retained reference lacks predictions")
    for _, rows in old.groupby("method"):
        pd.testing.assert_frame_equal(rows[EVENT_COLUMNS].sort_values("id").reset_index(drop=True),
                                      expected.reset_index(drop=True))
    old["reader_seed"] = 0
    return old


def person_scores(predictions):
    rows = []
    columns = ["task", "dataset", "subject", "reader_seed", "scope", "method"]
    for key, group in predictions.groupby(columns):
        labels = TASKS[key[0]]
        rows.append(dict(zip(columns, key), events=len(group),
                         ba=balanced_accuracy_score(group.condition, group.prediction),
                         macro_f1=f1_score(group.condition, group.prediction, labels=labels, average="macro")))
    return pd.DataFrame(rows)


def summarize(cfg, out, folders, start):
    new = [pd.read_csv(Path(folder) / "predictions.csv.gz") for folder in folders]
    predictions = pd.concat([*new, old_predictions(cfg, fixed.ledger())], ignore_index=True)
    if predictions.duplicated(["id", "reader_seed", "scope", "method"]).any():
        raise ValueError("duplicate terminal predictions")
    people = person_scores(predictions)
    group = ["task", "reader_seed", "scope", "method"]
    means = people.groupby(group, as_index=False).agg(
        ba=("ba", "mean"), macro_f1=("macro_f1", "mean"), people=("subject", "size"), events=("events", "sum")
    )
    predictions.to_csv(out / "predictions.csv.gz", index=False)
    people.to_csv(out / "people.csv", index=False)
    means.to_csv(out / "scores.csv", index=False)
    write_json(out / "summary.json", dict(
        status="completed", experiment_id=cfg["experiment_id"], main_fits=len(folders),
        elapsed_this_launch_s=time.monotonic() - start, public_development_only=True, tokenizer_parent=cfg["parent_seed"],
        scores=means.to_dict("records"), fit_folders=[str(Path(folder).relative_to(ROOT)) for folder in folders],
    ))


def set_threads(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def run_all(config, threads, workers, *, recover=False):
    cfg = read_config(config)
    out = ROOT / cfg["output"]
    with owner_lock(out):
        start = time.monotonic()
        resolved = out / "resolved.yaml"
        if resolved.exists() and resolved.read_bytes() != config.read_bytes():
            raise ValueError("existing ordered training contract differs")
        resolved.write_bytes(config.read_bytes())
        jobs = [(task, arm, seed) for task in cfg["labels"] for arm in cfg["arms"] for seed in cfg["seeds"]]
        pending = set(jobs)
        complete = {}
        failure_path = out / "failed.json"
        if recover:
            previous = fixed.base.read(failure_path)
            pending = {(row["task"], row["arm"], row["seed"]) for row in previous["failed"]}
            if previous["status"] != "incomplete" or not pending or pending.difference(jobs):
                raise ValueError("invalid ordered training failure record")
            panel_identity = fixed.panel_identity()
            for task, arm, seed in set(jobs) - pending:
                folder = artifact(out, task, arm, seed)
                receipt = fixed.base.read(folder / "done.json")
                signature = receipt["identity"]
                if (
                    receipt["status"] != "completed" or receipt["epochs"] != cfg["training"]["epochs"]
                    or (signature["task"], signature["arm"], signature["seed"]) != (task, arm, seed)
                    or signature["panel"] != panel_identity or signature["config_sha256"] != file_sha256(config)
                    or not all((folder / name).is_file() for name in ("checkpoint.pt", "predictions.csv.gz"))
                ):
                    raise ValueError(f"completed fit cannot be reused: {folder}")
                complete[(task, arm, seed)] = str(folder)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=set_threads, initargs=(threads,)) as pool:
            futures = {pool.submit(fit, config, *job): job for job in jobs if job in pending}
            failed = []
            for future in as_completed(futures):
                job = futures[future]
                try:
                    complete[job] = future.result()
                except Exception as error:
                    print(f"failed {job}: {error!r}", flush=True)
                    failed.append(dict(task=job[0], arm=job[1], seed=job[2], error=repr(error)))
            if failed:
                if recover:
                    failure_path = out / "recovery_failed.json"
                write_json(failure_path, dict(status="incomplete", failed=failed))
                raise RuntimeError(f"{len(failed)} ordered task fits failed; inspect {failure_path.name}")
        summarize(cfg, out, [complete[job] for job in jobs], start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "fit", "run", "recover"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = read_config(args.config)
    if min(args.threads, args.workers) < 1:
        parser.error("threads and workers must be positive")
    if args.stage == "check":
        print(f"{cfg['experiment_id']}: {len(cfg['labels']) * len(cfg['seeds']) * len(cfg['arms'])} fits")
    elif args.stage == "fit":
        if not args.task or not args.arm or args.seed not in cfg["seeds"]:
            parser.error("fit requires a registered task, arm, and seed")
        set_threads(args.threads)
        fit(args.config, args.task, args.arm, args.seed)
    else:
        run_all(args.config, args.threads, args.workers, recover=args.stage == "recover")


if __name__ == "__main__":
    main()
