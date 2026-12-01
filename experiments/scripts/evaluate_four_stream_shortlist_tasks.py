"""Reuse the complete ordered task probes after admitted hard EEG-S reassignment."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import yaml

import evaluate_four_stream_block_readout as block
import score_four_stream_downstream as adjudicate
import train_four_stream_ordered_tasks as ordered
from run_dual_component_tokenizer import owner_lock
from src.foundation.fixed_span_reader import four_stream_hidden
from src.utils.io import file_sha256, write_json


ROOT = block.ROOT
CONFIG = block.CONFIG.with_name("four_stream_hard_assignment_readout_v3.yaml")
ARMS = ("zero", "shortlist_seed_1201", "shortlist_seed_1217")
SIZES = (8192, 8192, 1024, 1024)


def checked_contract(path):
    cfg = yaml.safe_load(path.read_text())
    if (cfg["scope"] != block.capacity.previous.CFG["scope"] or tuple(cfg["arrays"]) != ARMS
            or cfg["geometry"] != dict(sites=4, slots=15, seconds_per_slot=2, streams=["EEG-S", "EEG-O", "Hb-S", "Hb-O"])
            or (ROOT / cfg["block_contract"]).resolve() != block.CONFIG):
        raise ValueError("expected the fixed public hard-assignment readout contract")
    directory = (ROOT / cfg["shortlist"]).resolve()
    if directory.parent.parent != block.SUITE or directory.name != "eeg_s_shortlist":
        raise ValueError("expected the versioned public shortlist location")
    historical = yaml.safe_load(block.CONFIG.read_text())
    block.check(historical)
    return cfg, historical, directory


def admitted(gate):
    """Distinguish a completed negative training screen from missing provenance."""
    records = gate["tasks"]
    eligible = [item for item in gate["candidates"] if item["passed"] is True]
    winner = max(eligible, key=lambda item: (item["worst_seed_ma_gain"], -item["weight"]))["weight"] if eligible else None
    if (gate["status"] != "completed" or set(records) != set(adjudicate.TASK_LABELS)
            or any(item["status"] != "completed" or item["role"] != "train"
                   or item["identity"] != gate["identity"] for item in records.values())
            or gate["gate_pass"] is not bool(eligible) or gate["selected_weight"] != winner):
        raise ValueError("expected a completed training-person attribute and reconstruction decision")
    return gate["gate_pass"]


def token_identity(identity, source, task, panel, events, gate, digest):
    checksum = file_sha256(source / "tokens.npz")
    if (identity["status"] != "completed" or identity["task"] != task or identity["events"] != events
            or identity["panel"] != panel or identity["selected_weight"] != gate["selected_weight"]
            or identity["tokens_sha256"] != checksum or identity["training_gate_sha256"] != digest):
        raise ValueError("new token export does not match the admitted gate and panel")
    return checksum


def read_candidate_ids(file, events, original):
    """Fail closed on event/grid/vocabulary drift before computing reader features."""
    with np.load(file, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["events"], events)
        arrays = {arm: saved[arm] for arm in ARMS}
    for arm, ids in arrays.items():
        if ids.shape != original.shape or ids.shape[1:] != (4, 4, 15) or ids.dtype != np.uint16:
            raise ValueError(f"{arm} does not have four integers per site and time slot")
        if any(ids[:, index].max() >= limit for index, limit in enumerate(SIZES)):
            raise ValueError(f"{arm} contains an integer outside the fixed vocabulary")
        np.testing.assert_array_equal(ids[:, 1:], original[:, 1:])
    np.testing.assert_array_equal(arrays["zero"], original)
    return arrays


@torch.inference_mode()
def reader_views(ids, books, xy, readers):
    collected = {key: [] for key in ("id", *readers)}
    for start in range(0, len(ids), 16):
        local = ids[start:start + 16]
        codes = ordered.vectors(books, local)
        collected["id"].append(torch.stack(codes[0] + codes[1], dim=1).numpy())
        hidden = torch.zeros((len(local), 4, 15), dtype=torch.bool)
        for method, (reader, cross) in readers.items():
            values = four_stream_hidden(reader, codes, xy[start:start + 16], [hidden, hidden], cross=cross)
            collected[method].append(values.numpy())
    return {method: np.concatenate(parts) for method, parts in collected.items()}


def new_gate_plan(historical):
    plans = []
    for task, previous, controls in block.gate_plan(historical):
        seed = previous[2]
        matching = historical["tasks"][task]["seeds"][seed]["no_cross"]
        for arm in ARMS[1:]:
            calibrated = [("candidate", f"{arm}/{matching}__{suffix}", 0)
                          for suffix in ("weighted", "eeg", "hb", "late")]
            calibrated.append(("candidate", f"{arm}/id__weighted", 0))
            refs = [*controls, ("block", previous[1], previous[2]), *calibrated]
            plans.append((task, ("candidate", f"{arm}/weighted_reader", seed), refs))
    return plans


def source_predictions(historical):
    paths = {key: ROOT / name for key, name in historical["inputs"].items()}
    sources = {"previous": paths["previous"], "ordered_training": paths["ordered_training"],
               "capacity": paths["representations"] / "predictions.csv.gz",
               "block": ROOT / historical["output"] / "predictions.csv.gz"}
    for source, file in sources.items():
        done = json.loads(file.with_name("summary.json").read_text())
        if done["status"] != "completed":
            raise ValueError(f"reference score is incomplete for {source}")
    return {source: adjudicate.prediction_frame(path) for source, path in sources.items()}, {
        source: file_sha256(path) for source, path in sources.items()
    }


def score_task(task, meta, xy, ids, books, readers, historical):
    seeds = historical["tasks"][task]["seeds"]
    requested = sorted({spec[role] for spec in seeds.values() for role in ("candidate", "no_cross")})
    readers = {name: readers[name] for name in requested}
    no_cross = {roles["no_cross"] for roles in seeds.values()}
    parts, trials = [], []
    for arm in ARMS[1:]:
        started = time.monotonic()
        features = reader_views(ids[arm], books, xy, readers)
        for method, values in features.items():
            pred, trial = block.fit_ordered_blocks(meta, values, f"{arm}/{method}", historical["readout"],
                                                  controls=method == "id" or method in no_cross)
            parts.append(pred.assign(reader_seed=0))
            trials.append(trial)
            for seed, spec in seeds.items():
                if method == spec["candidate"]:
                    weights = pred[pred.method.eq(f"{arm}/{method}__weighted")]
                    parts.append(weights.assign(method=f"{arm}/weighted_reader", reader_seed=seed))
        print(f"{task} {arm}: complete ordered fitting in {time.monotonic() - started:.1f} s", flush=True)
    return parts, trials


def score_people(support, frames):
    people = []
    for (task, method, seed), frame in frames.groupby(["task", "method", "reader_seed"], sort=False):
        if method in {"id__weighted", "weighted_reader"}:
            method = "zero/" + method
        if not method.endswith(("/id__weighted", "/weighted_reader")):
            continue
        scores = adjudicate.event_scores(frame, support[support.task.eq(task)], task)
        people.append(scores.reset_index().assign(task=task, method=method, reader_seed=seed))
    return pd.concat(people, ignore_index=True)


def plot(paired, people, output, margin):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 5), sharex=True, layout="constrained")
    for axis_row, arm in zip(axes, ARMS[1:], strict=True):
        method = arm + "/weighted_reader"
        strongest = adjudicate.strongest_observed(paired[paired.candidate.eq(method)])
        for ax, (task, labels) in zip(axis_row, adjudicate.TASK_LABELS.items(), strict=True):
            samples = strongest[strongest.task.eq(task)].sort_values("reader_seed")
            for y, score in enumerate(samples.itertuples()):
                rows = people[people.task.eq(task) & people.candidate.eq(method) & people.reader_seed.eq(score.reader_seed)
                              & people.reference.eq(score.reference) & people.reference_source.eq(score.reference_source)]
                offset = np.linspace(-.12, .12, len(rows))
                ax.scatter(rows.delta_ba, y + offset, s=28, color="#2e6584")
                ax.scatter(score.delta_ba, y, s=125, color="#303030", marker="|")
            ax.set_yticks(range(len(samples)), samples.reader_seed.astype(str))
            ax.set_ylabel(f"Calibration {arm.rsplit('_', 1)[-1]}\nReader seed")
            ax.set_title("Mental arithmetic" if labels[-1] == "MA" else "Word generation")
            ax.axvline(0, ls=":", color="#4e4e4e")
            ax.axvline(margin, ls="--", color="#3f785d")
            ax.grid(axis="x", alpha=.20)
    fig.supxlabel("Candidate balanced accuracy minus the highest-BA fair reference\n"
                  "Points are held participants. Bars are their means. Dashed line is the practical gain threshold.")
    fig.savefig(output, dpi=200)
    plt.close(fig)


def run(path):
    config, previous, shortlist = checked_contract(path)
    gate_file = shortlist / "training/summary.json"
    gate = json.loads(gate_file.read_text())
    digest = file_sha256(gate_file)
    output = shortlist / "downstream"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("retain the completed task adjudication under its original identity")
        resolved = output / "resolved.yaml"
        if resolved.exists() and resolved.read_bytes() != path.read_bytes():
            raise ValueError("a different task-probe contract already owns this directory")
        resolved.write_bytes(path.read_bytes())
        if not admitted(gate):
            write_json(output / "summary.json", dict(status="not_run", experiment_id=config["experiment_id"],
                       reason="training-person attribute and representation admission failed", training_gate_sha256=digest,
                       contract_sha256=file_sha256(path)))
            return 0
        m, original, xy, books, panel = ordered.load_panel(ordered.DEFAULT_CONFIG)
        if gate["identity"]["panel"] != panel:
            raise ValueError("trained shortlist and downstream panel differ")
        support = adjudicate.validation_support(m)
        sources, files = source_predictions(previous)
        requested = sorted({spec[role] for task in previous["tasks"].values() for spec in task["seeds"].values()
                            for role in ("candidate", "no_cross")})
        template = ordered.fixed.load_parent(ordered.fixed.CFG["parent_seed"])
        readers, owners = block.capacity.load_readers(template, requested)
        predictions, trials, token_files = [], [], {}
        code = {item.name: file_sha256(item) for item in (Path(__file__), Path(block.__file__))}
        for task in adjudicate.TASK_LABELS:
            ix = np.flatnonzero(m.task.eq(task))
            meta = m.iloc[ix].reset_index(drop=True)
            source = shortlist / "inference" / task
            identity = json.loads((source / "done.json").read_text())
            token_files[task] = token_identity(identity, source, task, panel, len(meta), gate, digest)
            arrays = read_candidate_ids(source / "tokens.npz", meta.id.to_numpy(), original[ix])
            contract_id = dict(code=code, readers=owners, panel=panel, source=token_files[task],
                               ridge=file_sha256(block.CONFIG), gate=digest)
            saved = output / task
            latest = saved / "done.json"
            if latest.exists():
                if json.loads(latest.read_text()) != contract_id:
                    raise ValueError(f"completed task-probe checkpoint differs for {task}")
                predictions.append(pd.read_csv(saved / "predictions.csv.gz"))
                trials.append(pd.read_csv(saved / "readout_trials.csv"))
            else:
                forecasts, fitted = score_task(task, meta, xy[ix], arrays, books, readers, previous)
                predictions.append(pd.concat(forecasts, ignore_index=True))
                trials.append(pd.concat(fitted, ignore_index=True))
                saved.mkdir(parents=True, exist_ok=True)
                predictions[-1].to_csv(saved / "predictions.csv.gz", index=False)
                trials[-1].to_csv(saved / "readout_trials.csv", index=False)
                write_json(latest, contract_id)
        forecasts = pd.concat(predictions, ignore_index=True)
        sources["candidate"] = forecasts
        pairs, people = adjudicate.evaluate(support, sources, new_gate_plan(previous), previous["engineering_threshold"])
        passes = adjudicate.passing_tasks(pairs, tuple(adjudicate.TASK_LABELS))
        failures = pairs[pairs.status.ne("scored")]
        metrics = score_people(support, pd.concat([forecasts, sources["block"]], ignore_index=True))
        scores = metrics.groupby(["task", "method", "reader_seed"], as_index=False).agg(
            ba=("ba", "mean"), macro_f1=("macro_f1", "mean"), people=("subject", "size"), events=("events", "sum"))
        forecasts.to_csv(output / "predictions.csv.gz", index=False)
        pd.concat(trials, ignore_index=True).to_csv(output / "readout_trials.csv", index=False)
        pairs.to_csv(output / "paired_scores.csv", index=False)
        people.to_csv(output / "paired_people.csv", index=False)
        failures.to_csv(output / "failures.csv", index=False)
        metrics.to_csv(output / "people.csv", index=False)
        scores.to_csv(output / "scores.csv", index=False)
        if failures.empty:
            plot(pairs, people, output / "paired_accuracy.png",
                 previous["engineering_threshold"]["paired_mean_ba_increase"])
        write_json(output / "summary.json", dict(
            status="completed" if failures.empty else "incomplete", experiment_id=config["experiment_id"],
            passed_downstream_engineering_screen=bool(passes), qualifying_primary_tasks=passes,
            independent_tokenizer_initializations=0, comparisons=len(pairs), failures=len(failures),
            identity=dict(contract=file_sha256(path), rubric=file_sha256(block.CONFIG), sources=files,
                          training_gate=digest, tokenizer=panel, tokens=token_files, readers=owners, code=code),
            scores=scores.to_dict("records"),
        ))
        return 0 if failures.empty else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    if args.check_config:
        _, previous, _ = checked_contract(args.config)
        print(json.dumps(new_gate_plan(previous), indent=2))
        return 0
    with threadpool_limits(limits=4):
        torch.set_num_threads(4)
        return run(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
