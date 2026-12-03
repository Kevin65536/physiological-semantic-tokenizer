"""Grouped nested OOF replay of the raw and original D1 hard readouts."""

import argparse
from hashlib import sha256
from pathlib import Path
import os
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import yaml

import evaluate_four_stream_readout_capacity as capacity
import score_four_stream_dynamics_targets as targets
from four_stream_shared_independent_panel import hb_state_hash
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


decision = targets.decision
ROOT = decision.ROOT
FIXED = decision.ordered.fixed
CONFIG = targets.CONFIG.with_name("four_stream_strong_oof_v1.yaml")
OUT = targets.RUN / "strong_references"
ARMS = ("raw_ordered", "raw_shuffled", "hard_ordered", "hard_shuffled")
COMPARISONS = (("raw_ordered", "raw_shuffled"), ("hard_ordered", "hard_shuffled"),
               ("raw_ordered", "hard_ordered"))
EVENT = decision.full.EVENT_COLUMNS


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    historical_path = ROOT / cfg["historical_readout"]
    historical = yaml.safe_load(historical_path.read_text())
    if (ROOT / cfg["output"] != OUT or cfg["tasks"] != list(targets.TASKS)
            or historical_path != CONFIG.with_name("four_stream_readout_capacity_v2.yaml")
            or cfg["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden",
                                    protected="forbidden")
            or cfg["outer_folds"] != [0, 1, 2] or historical["readout"]["person_folds"] != 3
            or historical["readout"]["ridge"] != [0.01, 0.1, 1, 10]
            or cfg["tokenizer"] != dict(parent="original", role="candidate", treatment="D1_alpha")):
        raise ValueError("strong OOF references require the frozen training-person readout")
    return cfg, historical_path, historical


def train_prefix(meta):
    train = meta.split.eq("train").to_numpy()
    n = np.count_nonzero(train)
    if n == 0 or not np.array_equal(train, np.arange(len(meta)) < n):
        raise ValueError("the registered training rows are not a contiguous prefix of this archive")
    return int(n)


def npz_prefix(path, member, shape, dtype, end):
    """Parse one NPY ZIP member and materialize only the verified training prefix."""
    with ZipFile(path) as archive, archive.open(f"{member}.npy") as stream:
        version = np.lib.format.read_magic(stream)
        if not 0 < end <= shape[0] or version not in ((1, 0), (2, 0)):
            raise ValueError(f"invalid prefix or NPY header for {member}")
        header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        actual_shape, fortran, actual_dtype = header(stream)
        valid_dtype = actual_dtype.kind == "U" if dtype is None else actual_dtype == np.dtype(dtype)
        if actual_shape != shape or fortran or not valid_dtype:
            raise ValueError(f"unexpected shape, dtype or layout of {member} in {path}")
        count = end * int(np.prod(shape[1:]))
        value = stream.read(count * actual_dtype.itemsize)
        if len(value) != count * actual_dtype.itemsize:
            raise ValueError(f"truncated training prefix in {member}")
        return np.frombuffer(value, dtype=actual_dtype).reshape(end, *shape[1:])


def raw_reference(retained_repo, historical, config_path, task, meta, n, tokenizer):
    folder = retained_repo / historical["output"] / task
    record_path = folder / "summary.json"
    record = decision.a5.read(record_path)
    done = decision.a5.read(folder / "representations/done.json")
    identity = record["identity"]
    shape = (len(meta), 2, 4, 15, 8)
    source = capacity.previous.OUT.relative_to(ROOT) / "historical" / f"{task}_features.npz"
    source_path = retained_repo / source
    archived = folder / "representations/full__raw.npy"
    digest = file_sha256(source_path)
    if (record["status"] != "completed" or identity["task"] != task
            or identity["data"] != tokenizer["reader_initialization_panel"]
            or identity["config_sha256"] != file_sha256(config_path)
            or identity["retained_sources"][str(source)] != digest
            or identity["sources"][str(Path(capacity.previous.__file__).relative_to(ROOT))]
            != file_sha256(capacity.previous.__file__)
            or done["status"] != "completed" or done["arrays"]["full__raw"] != list(shape)):
        raise ValueError("the historical raw ordered feature provenance changed")
    retained_meta = pd.read_csv(folder / "events.csv", usecols=[*EVENT, "split"])
    pd.testing.assert_frame_equal(retained_meta[[*EVENT, "split"]], meta[[*EVENT, "split"]])
    np.testing.assert_array_equal(npz_prefix(source_path, "id", (len(meta),), None, n), meta.id.iloc[:n])
    original = np.load(archived, mmap_mode="r", allow_pickle=False)
    if original.shape != shape or original.dtype != np.float32:
        raise ValueError("expected the retained full raw-order feature shape")
    train = np.asarray(original[:n]).copy()
    np.testing.assert_array_equal(train, npz_prefix(source_path, "full__raw", shape, np.float32, n))
    return train, dict(source=str(source), source_sha256=digest, train_sha256=decision.a5.digest(train),
                       historical_receipt_sha256=file_sha256(record_path),
                       historical_owner_sources=identity["sources"])


def d1_assets(ledger):
    selected_path = decision.a5.OUT / "selection.json"
    choice = decision.a5.read(selected_path)
    tokenizer = decision.a5.read(decision.shared.OUT / "original" / "tokenizer_inputs.json")["candidate"]
    target_path = targets.TARGETS / "original/train/summary.json"
    target_record = decision.a5.read(target_path)
    target = target_record["identity"]
    train = ledger.loc[ledger.task.isin(targets.TASKS) & ledger.split.eq("train")]
    fit_root = decision.a5.RUN / choice["root"]
    weights = fit_root / choice["candidate"] / "weights.pt"
    if (choice["status"] != "frozen_before_new_reader_training" or choice["selected"] != "D1"
            or choice["candidate"] != "alpha" or tokenizer["intervention"] != "alpha"
            or tokenizer["selection_sha256"] != file_sha256(selected_path)
            or tokenizer["tokenizer_sha256"] != file_sha256(weights)
            or target_record["status"] != "completed" or not target_record["complete_support"]
            or target["tokenizer"] != tokenizer or target["split"] != "train" or target["pilot"]
            or target["tasks"] != list(targets.TASKS)
            or target["events_sha256"] != decision.a5.digest(train.id.to_numpy(dtype=str))):
        raise ValueError("strong OOF hard references need the exact registered v5 D1 α tokenizer")
    model = FIXED.load_parent()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    decision.a5.joint.apply_state(model, state)
    eeg, hb = FIXED.load_books(model.nets)
    books = eeg + hb
    digests = {key: decision.a5.digest(value.numpy())
               for key, value in zip(decision.a5.STREAMS, books, strict=True)}
    if digests != tokenizer["dictionaries"] or hb_state_hash(model) != tokenizer["Hb_model_state_sha256"]:
        raise ValueError("tokenizer dictionaries differ from v5")

    metadata, words, archive_hashes = [], [], {}
    for task in targets.TASKS:
        rows = ledger.loc[ledger.task.eq(task)]
        n = train_prefix(rows)
        folder = fit_root / "evaluation" / task
        archive, record_path = folder / "predictions.npz", folder / "summary.json"
        owners = choice["owners"][task]
        record = decision.a5.read(record_path)
        archive_digest = file_sha256(archive)
        if (archive_digest != owners["predictions.npz"] or file_sha256(record_path) != owners["summary.json"]
                or record["status"] != "completed"
                or record["identity"]["fits"]["alpha"]["weights_sha256"] != tokenizer["tokenizer_sha256"]):
            raise ValueError(f"D1 archive does not bind to the chosen tokenizer for {task}")
        np.testing.assert_array_equal(npz_prefix(archive, "all_events", (len(rows),), None, n), rows.id.iloc[:n])
        ids = npz_prefix(archive, "alpha_ids", (len(rows), 4, 4, 15), np.uint16, n)
        if any(int(ids[:, j].max()) >= len(book) for j, book in enumerate(books)):
            raise ValueError("D1 training IDs exceed the verified codebooks")
        words.append(ids)
        metadata.append(rows.iloc[:n])
        archive_hashes[task] = dict(archive_sha256=archive_digest, train_ids_sha256=decision.a5.digest(ids))
    row_indices = pd.concat(metadata).index.to_numpy()
    order = np.argsort(row_indices)
    np.testing.assert_array_equal(row_indices[order], train.index)
    if decision.a5.digest(np.concatenate(words)[order]) != target["hard_ids_sha256"]:
        raise ValueError("D1 train hard IDs differ from the exact v5 target panel")
    return tokenizer, books, dict(zip(targets.TASKS, words, strict=True)), archive_hashes, file_sha256(target_path)


def shuffled(values, events, seed):
    """Apply one event-specific slot permutation simultaneously to every modality/site."""
    if values.ndim != 5 or values.shape[3] != 15 or len(values) != len(events) or len(set(events)) != len(events):
        raise ValueError("expected one unique ID per four-site, fifteen-slot sample")
    order = np.stack([
        np.random.default_rng(int.from_bytes(sha256(f"{seed}|{event}".encode()).digest()[:8], "little")).permutation(15)
        for event in events
    ])
    return np.take_along_axis(values, order[:, None, None, :, None], axis=3)


def score_fold(meta, values, arm, fit, held, readout, fold):
    predictions, tuning = capacity.fit_family(meta, values, arm, readout, curve=False,
                                              scope="held_training_person", train=fit.index.to_numpy(),
                                              eval_=held.index.to_numpy())
    prediction = predictions[0].assign(method=arm, outer_fold=fold)
    pd.testing.assert_frame_equal(prediction[EVENT], held[EVENT])
    columns = [f"score_{label}" for label in capacity.previous.TASKS[meta.task.iloc[0]]]
    if not np.isfinite(prediction[columns]).all().all():
        raise ValueError("nested readout has nonfinite scores")
    trials = pd.DataFrame(tuning).assign(outer_fold=fold)
    return prediction, trials


def contrasts(people, repetitions, seed, pairs=COMPARISONS):
    common = people.pivot(index=["outer_fold", "dataset", "subject"], columns="method",
                          values=["ba", "macro_f1", "events"])
    if not np.isfinite(common).all().all() or not common["events"].nunique(axis=1).eq(1).all():
        raise ValueError("all nested comparisons require the same people and event denominators")
    generator = np.random.default_rng(seed)
    draws = generator.integers(len(common), size=(repetitions, len(common)))
    results = []
    paired = []
    for preferred, comparator in pairs:
        frame = (common.xs(preferred, axis=1, level=1) - common.xs(comparator, axis=1, level=1))
        paired.append(frame[["ba", "macro_f1"]].reset_index().assign(preferred=preferred, comparator=comparator))
        for metric in ("ba", "macro_f1"):
            delta = frame[metric].to_numpy()
            low, high = np.quantile(delta[draws].mean(1), [0.025, .975])
            results.append(dict(preferred=preferred, comparator=comparator, metric=metric, delta=delta.mean(),
                                bootstrap_low=low, bootstrap_high=high, people=len(common),
                                improved=int((delta > 1e-12).sum()), worsened=int((delta < -1e-12).sum())))
    return pd.concat(paired, ignore_index=True), pd.DataFrame(results)


def run(task, retained_repo):
    started = time.monotonic()
    cfg, prior_path, historical = contract()
    folder = OUT / task
    with owner_lock(folder):
        if (folder / "summary.json").exists():
            raise FileExistsError("completed nested train-person reference is retained")
        ledger = FIXED.ledger()
        tokenizer, books, words, hard_identity, receipt_hash = d1_assets(ledger)
        all_rows = ledger.loc[ledger.task.eq(task)].reset_index(drop=True)
        n = train_prefix(all_rows)
        meta = all_rows.iloc[:n].copy()
        raw, raw_identity = raw_reference(retained_repo, historical, prior_path, task, all_rows, n, tokenizer)
        ids = words[task]
        hard = torch.stack([book[ids[:, j].astype(np.int64)] for j, book in enumerate(books)], dim=1).numpy()
        splits = list(decision.full.person_folds(meta, 3))
        predictions, tuning = [], []
        for order_index, (representation, values) in enumerate((("raw", raw), ("hard", hard))):
            for permuted in (False, True):
                arms_index = 2 * order_index + int(permuted)
                name = ARMS[arms_index]
                if permuted:
                    values = shuffled(values, meta.id, cfg["shuffle_seed"])
                if not np.isfinite(values).all():
                    raise ValueError(f"{name} features must be finite")
                for fold, (fit, held) in zip(cfg["outer_folds"], splits, strict=True):
                    fit_prediction, fit_tuning = score_fold(meta, values, name, fit, held, historical["readout"], fold)
                    predictions.append(fit_prediction)
                    tuning.append(fit_tuning)
                    print(f"{task} {name} fold={fold}, ridge={fit_prediction.ridge.iloc[0]}", flush=True)
        predictions = pd.concat(predictions, ignore_index=True)
        for _, frame in predictions.groupby("method"):
            pd.testing.assert_frame_equal(frame[EVENT].set_index("id").sort_index(),
                                          meta[EVENT].set_index("id").sort_index())
        for (arm, fold), fits in predictions.groupby(["method", "outer_fold"]):
            if set(fits.id) != set(splits[fold][1].id):
                raise ValueError(f"{arm} prediction is outside the registered outer fold")
        people = []
        for fold, frame in predictions.groupby("outer_fold", sort=True):
            metrics = capacity.previous.metrics(frame).assign(outer_fold=fold)
            merged = metrics.merge(meta[["dataset", "subject"]].drop_duplicates(), on="subject", validate="m:1")
            people.append(merged)
        people = pd.concat(people, ignore_index=True)
        paired, differences = contrasts(people, cfg["bootstrap"]["replicates"], cfg["bootstrap"]["seed"])
        scores = people.groupby("method")[["ba", "macro_f1", "events"]].agg({"ba": "mean", "macro_f1": "mean",
                                                                          "events": "sum"}).reset_index()
        tables = {"people.csv": people, "scores.csv": scores, "paired_people.csv": paired,
                  "contrasts.csv": differences, "tuning.csv": pd.concat(tuning, ignore_index=True),
                  "predictions.csv.gz": predictions}
        for name, table in tables.items():
            decision.full.csv_atomic(table, folder / name)
        decision.full.json_atomic(folder / "summary.json", dict(
            status="completed", task=task, experiment_id=cfg["experiment_id"],
            config_sha256=file_sha256(CONFIG), script_sha256=file_sha256(__file__),
            historical_readout_sha256=file_sha256(prior_path), readout_code_sha256=file_sha256(capacity.__file__),
            tokenizer=tokenizer, raw=raw_identity, hard=hard_identity[task], target_receipt_sha256=receipt_hash,
            events=n, people=meta.subject.nunique(), scope=cfg["scope"],
            folds=[dict(fold=k, fit_events=len(fit), fit_event_sha256=decision.a5.digest(fit.id.to_numpy(dtype=str)),
                        held_events=len(held), held_event_sha256=decision.a5.digest(held.id.to_numpy(dtype=str)),
                        fit_people=sorted(fit.subject.unique()), held_people=sorted(held.subject.unique()))
                   for k, (fit, held) in enumerate(splits)],
            ridge_scores="Uncalibrated readout scores, for argmax classification.",
            elapsed_seconds=time.monotonic() - started, invocation=os.environ.get("INVOCATION_ID"),
            threads=os.environ.get("OPENBLAS_NUM_THREADS"),
            outputs={name: file_sha256(folder / name) for name in tables},
        ))


def compare_to_baselines(task):
    cfg, _, _ = contract()
    folder = OUT / task
    destination = folder / "reader_comparison"
    selection_path = targets.RUN / "selections/incumbent_epoch.json"
    with owner_lock(destination):
        if (destination / "summary.json").exists():
            raise FileExistsError("completed comparison is retained")
        reference = decision.a5.read(folder / "summary.json")
        selection = decision.a5.read(selection_path)
        reference_files = ("predictions.csv.gz", "people.csv")
        if (reference["status"] != "completed" or reference["task"] != task
                or any(reference["outputs"][name] != file_sha256(folder / name) for name in reference_files)
                or selection["status"] != "completed" or selection["scope"] != "held_training_person"
                or selection["parent"] != "original" or selection["seeds"] != [1201]
                or selection["folds"] != cfg["outer_folds"]
                or set(selection["arms"]) != {"baseline8", "baseline32"}):
            raise ValueError("comparison requires both completed training-person references")
        raw = pd.read_csv(folder / "predictions.csv.gz")
        expected = raw.loc[raw.method.eq("raw_ordered"), [*EVENT, "outer_fold"]].set_index("id").sort_index()
        epoch = selection["epoch"]
        reader_rows = []
        for item in selection["receipts"]:
            arm, fold = item["arm"], item["fold"]
            source = targets.RUN / item["receipt"]
            predictions = source.with_name("predictions.csv")
            identity = decision.a5.read(source)["identity"]
            if (identity["panel"] != reference["tokenizer"] or item["scope"] != "held_training_person"
                    or not predictions.is_relative_to(targets.RUN / "reader")
                    or file_sha256(source) != item["fit_sha256"]
                    or file_sha256(predictions) != item["predictions_sha256"]):
                raise ValueError("reader predictions do not match the frozen D1 and exposure receipt")
            frame = pd.read_csv(predictions)
            held = frame.loc[frame.task.eq(task) & frame.epoch.eq(epoch) & frame.output.eq("fused")].copy()
            if set(held.split) != {"train"}:
                raise ValueError("reader comparison requires held training people")
            reader_rows.append(held.assign(outer_fold=fold, method=arm, scope="held_training_person"))
        reader = pd.concat(reader_rows, ignore_index=True)
        for arm in selection["arms"]:
            actual = reader.loc[reader.method.eq(arm), [*EVENT, "outer_fold"]].set_index("id").sort_index()
            pd.testing.assert_frame_equal(actual, expected)
        reader_people = pd.concat([
            capacity.previous.metrics(frame).assign(outer_fold=fold)
            for fold, frame in reader.groupby("outer_fold")
        ], ignore_index=True).merge(raw[["dataset", "subject"]].drop_duplicates(), on="subject", validate="m:1")
        people = pd.concat([pd.read_csv(folder / "people.csv"), reader_people], ignore_index=True)
        pairs = [(reference, arm) for reference in ("raw_ordered", "hard_ordered") for arm in selection["arms"]]
        paired, scores = contrasts(people, cfg["bootstrap"]["replicates"], cfg["bootstrap"]["seed"], pairs)
        tables = {"contrasts.csv": scores, "paired_people.csv": paired}
        for name, table in tables.items():
            decision.full.csv_atomic(table, destination / name)
        decision.full.json_atomic(destination / "summary.json", dict(
            status="completed", task=task, reader_epoch=epoch, reader_seed=1201, oof_events=len(expected),
            reader_selection_sha256=file_sha256(selection_path),
            strong_reference_sha256=file_sha256(folder / "summary.json"),
            script_sha256=file_sha256(__file__), scope="held_training_person",
            files={name: file_sha256(destination / name) for name in tables},
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=targets.TASKS, required=True)
    parser.add_argument("--retained-repo", type=Path, default=ROOT)
    parser.add_argument("--compare-baselines", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.compare_baselines:
        compare_to_baselines(args.task)
    else:
        run(args.task, args.retained_repo.resolve())
