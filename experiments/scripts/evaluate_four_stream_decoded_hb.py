"""Screen ordered Hb attributes reconstructed from frozen S/O integer sequences."""

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
import torch
import yaml
from threadpoolctl import threadpool_limits

import evaluate_four_stream_block_readout as block
import evaluate_four_stream_readout_capacity as capacity
import score_four_stream_attribute_bridge as bridge
import score_four_stream_attribute_readout as lookup
import score_four_stream_downstream as judge
from run_dual_component_tokenizer import owner_lock
from src.analysis.four_stream_block_ridge import kernel_block
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = capacity.ROOT
CONFIG = bridge.CONFIG.with_name("four_stream_decoded_hb_v2.yaml")
TASKS = tuple(judge.TASK_LABELS)


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    old_path = ROOT / cfg["inputs"]["block_contract"]
    old = yaml.safe_load(old_path.read_text())
    block.check(old)
    if (
        old_path != block.CONFIG
        or cfg["scope"] != old["scope"]
        or cfg["tensor"] != old["tensor"]
        or cfg["parent_seed"] != capacity.previous.CFG["parent_seed"]
        or cfg["engineering_threshold"] != old["engineering_threshold"]
        or cfg["readout"] != {"person_folds": old["readout"]["person_folds"],
                              "ridge": old["readout"]["ridge"], "hb_eeg_ratio": 1}
        or (ROOT / cfg["output"]).resolve() != (ROOT / old["output"]).resolve().with_name("decoded_hb_readout")
        or (ROOT / cfg["inputs"]["attribute_bridge"]).resolve() !=
        (ROOT / old["output"]).resolve().with_name("attribute_bridge")
    ):
        raise ValueError("decoded Hb comparison requires the frozen MA/WG design")
    return cfg, old


def hard_features(task, meta, cfg, old, *, verify_only=False):
    seed = cfg["parent_seed"]
    nets = bridge.training.load_parent(seed).nets
    ids = bridge.retained_task_tokens(task, meta, seed)
    source = ROOT / old["inputs"]["representations"] / task / "representations"
    scale = np.load(source / "native_scale.npy", allow_pickle=False)
    if scale.shape != (2, 4) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid frozen waveform scales")
    train = np.flatnonzero(meta.split.eq("train"))
    dev = np.flatnonzero(meta.split.eq("validation"))
    bridge_output = ROOT / cfg["inputs"]["attribute_bridge"] / task
    before = block.read_json(bridge_output / "summary.json")
    resolved = bridge_output / "resolved.yaml"
    if (before["status"] != "completed" or before["identity"]["panel"] != bridge.training.panel_identity()
            or before["identity"]["config_sha256"] != file_sha256(resolved)):
        raise ValueError("old decode replay requires the same completed bridge")
    np.testing.assert_array_equal(pd.read_csv(bridge_output / "events.csv").id, meta.id.iloc[dev])
    with np.load(bridge_output / "predictions.npz", allow_pickle=False) as prior:
        retained = prior["decoded_X"][:, 1]
    decoder = yaml.safe_load(resolved.read_text())["resources"]
    if cfg["resources"]["decoder_batch"] != decoder["decoder_batch"]:
        raise ValueError("decoder replay needs the same inference batch shape")
    original_threads = torch.get_num_threads()
    with threadpool_limits(limits=decoder["math_threads"]):
        torch.set_num_threads(decoder["math_threads"])
        try:
            hold = bridge.decode_attribute_rows(nets, ids, dev, scale, decoder["decoder_batch"])[:, 1]
            np.testing.assert_array_equal(hold, retained)
            if not verify_only:
                fit = bridge.decode_attribute_rows(nets, ids, train, scale, decoder["decoder_batch"])[:, 1]
        finally:
            torch.set_num_threads(original_threads)
    identity = dict(
        held_replay_exact=True, rows=len(hold), values=int(hold.size),
        decoder_threads=decoder["math_threads"], decoder_batch=decoder["decoder_batch"],
        scales_sha256=file_sha256(source / "native_scale.npy"),
        bridge_sha256=file_sha256(bridge_output / "summary.json"),
    )
    if verify_only:
        return identity
    features = np.empty((len(meta), 4, 15, 8), dtype=np.float32)
    features[dev] = hold
    features[train] = fit
    if not np.isfinite(features).all():
        raise ValueError("decoded physical attributes are nonfinite")
    return features, ids[:, 2:], [book.numpy() for book in bridge.training.load_books(nets)[1]], identity


def recipes(spec):
    plan = {
        ("id_decoded_hb", 0): ("id", "decoded", "joint"),
        ("id_estimated_hb", 0): ("id", "estimated", "joint"),
        ("id_eeg", 0): ("id", "decoded", "eeg"),
        ("decoded_hb", 0): ("id", "decoded", "hb"),
        ("id_decoded_late", 0): ("id", "decoded", "late"),
    }
    for seed, roles in spec["seeds"].items():
        plan.update({
            ("reader_decoded_hb", seed): (roles["candidate"], "decoded", "joint"),
            ("reader_estimated_hb", seed): (roles["candidate"], "estimated", "joint"),
            ("no_cross_decoded_hb", seed): (roles["no_cross"], "decoded", "joint"),
            ("no_cross_decoded_late", seed): (roles["no_cross"], "decoded", "late"),
            ("no_cross_eeg", seed): (roles["no_cross"], "decoded", "eeg"),
        })
    return plan


def fit_replacements(meta, arrays, decoded, ids, books, spec, readout):
    task = meta.task.iloc[0]
    classes = judge.TASK_LABELS[task]
    y = np.eye(len(classes))[meta.condition.map(classes.index).to_numpy()]
    people = meta.subject.to_numpy()
    plan = recipes(spec)
    train, dev, folds = bridge.split_folds(meta, readout["person_folds"])
    alpha = readout["ridge"]
    ratio = readout["hb_eeg_ratio"]

    def score(a, b, choices):
        eb = {eeg: kernel_block(arrays[eeg][:, :2], a, b) for eeg in sorted({row[0] for row in plan.values()})}
        # The old physical lookup is supervised by measured Hb on fitting subjects only.
        physical = arrays["raw"][:, 1]
        table = lookup.calibrate(ids, books, physical, a)["SO"]
        estimated = lookup.lookup(table, ids)
        hb = {"decoded": kernel_block(decoded, a, b), "estimated": kernel_block(estimated, a, b)}
        return {
            arm: block.fold_fit((eb[eeg], hb[src]), y[a], [(mode, ratio, reg) for reg in choices[arm]])
            for arm, (eeg, src, mode) in plan.items()
        }

    cv = {key: np.zeros(len(alpha)) for key in plan}
    for a, b in folds:
        for arm, prediction in score(a, b, {key: alpha for key in plan}).items():
            cv[arm] += capacity.person_errors(prediction, y[b], people[b])
    choices = {arm: [alpha[int(loss.argmin())]] for arm, loss in cv.items()}
    estimates = score(train, dev, choices)
    forecasts, trials = [], []
    for arm, (eeg, src, mode) in plan.items():
        method, seed = arm
        ridge = choices[arm][0]
        score = estimates[arm][0]
        rows = capacity.emit_rows(meta, dev, score, classes, method, "people", ridge)
        for label, value in zip(classes, softmax(score, axis=-1).T, strict=True):
            rows["uncalibrated_softmax_" + label] = value
        forecasts.append(rows.assign(reader_seed=seed))
        for reg, loss in zip(alpha, cv[arm], strict=True):
            trials.append(dict(task=task, method=method, reader_seed=seed, eeg=eeg, hb=src, mode=mode, ridge=reg,
                               held_training_people_ba=1 - loss / len(set(people[train])), selected=reg == ridge))
    return pd.concat(forecasts, ignore_index=True), pd.DataFrame(trials)


def task_run(task, cfg, old, *, verify_only=False):
    before = time.monotonic()
    meta, arrays, sources = block.task_input(old, task)
    if verify_only:
        print(task, json.dumps(hard_features(task, meta, cfg, old, verify_only=True)), flush=True)
        return
    out = ROOT / cfg["output"] / task
    with owner_lock(out):
        done = out / "summary.json"
        if done.is_file():
            raise FileExistsError("preserve the completed decoded-Hb result")
        (out / "resolved.yaml").write_text(CONFIG.read_text())
        decoded, ids, books, replay = hard_features(task, meta, cfg, old)
        save_npz_atomic(out / "decoded_hb_attributes.npz", attribute=decoded, events=meta.id.to_numpy(dtype=str))
        predictions, trials = fit_replacements(meta, arrays, decoded, ids, books, old["tasks"][task], cfg["readout"])
        predictions.to_csv(out / "predictions.csv.gz", index=False)
        trials.to_csv(out / "readout_trials.csv", index=False)
        write_json(done, dict(
            status="completed", task=task, config=file_sha256(CONFIG), readout_identity=sources,
            source_sha256=file_sha256(Path(__file__)), replay=replay,
            train_events=int(meta.split.eq("train").sum()), dev_events=int(meta.split.eq("validation").sum()),
            seconds=time.monotonic() - before,
        ))
        print(task, "completed", flush=True)


def gate_plan(old):
    result = []
    for task, (_, _, seed), inherited in block.gate_plan(old):
        counterparts = [
            ("decoded", control, seed) for control in
            ("reader_estimated_hb", "no_cross_decoded_hb", "no_cross_decoded_late", "no_cross_eeg")
        ]
        counterparts.extend(("decoded", name, 0) for name in
                            ("decoded_hb", "id_eeg", "id_decoded_late", "id_decoded_hb", "id_estimated_hb"))
        result.append((task, ("decoded", "reader_decoded_hb", seed),
                       [*inherited, ("block", "weighted_reader", seed), *counterparts]))
    return result


def summarize(cfg, old):
    out = ROOT / cfg["output"]
    paths = {key: ROOT / value for key, value in old["inputs"].items()}
    with owner_lock(out):
        if (out / "summary.json").is_file():
            raise FileExistsError("preserve the completed decoded-Hb result")
        tasks = {task: block.read_json(out / task / "summary.json") for task in TASKS}
        if any(report["status"] != "completed" for report in tasks.values()):
            raise ValueError("a decoded-Hb task did not complete")
        decoded = pd.concat([judge.prediction_frame(out / task / "predictions.csv.gz") for task in TASKS], ignore_index=True)
        reference_files = {
            "block": ROOT / old["output"] / "predictions.csv.gz",
            "previous": paths["previous"],
            "ordered_training": paths["ordered_training"],
            "capacity": paths["representations"] / "predictions.csv.gz",
        }
        sources = {key: judge.prediction_frame(path) for key, path in reference_files.items()}
        sources["decoded"] = decoded
        support = judge.validation_support(pd.read_csv(paths["ledger"]))
        pairs, people = judge.evaluate(support, sources, gate_plan(old), cfg["engineering_threshold"])
        passes = judge.passing_tasks(pairs, TASKS)
        failures = pairs[pairs.status.ne("scored")]
        pair_path = out / "paired_scores.csv"
        pairs.to_csv(pair_path, index=False)
        people.to_csv(out / "paired_people.csv", index=False)
        failures.to_csv(out / "failures.csv", index=False)
        strongest = judge.strongest_observed(pairs)
        decoded.to_csv(out / "predictions.csv.gz", index=False)
        if failures.empty:
            figure(out, old, pairs, people, cfg["engineering_threshold"]["paired_mean_ba_increase"])
        write_json(out / "summary.json", dict(
            status="completed" if failures.empty else "incomplete", experiment_id=cfg["experiment_id"],
            qualifying_primary_tasks=passes, passed_downstream_engineering_screen=bool(passes),
            scope="reused public development, exploratory", tasks=tasks, comparisons=len(pairs),
            failures=len(failures), strongest_observed_references=strongest.to_dict("records"),
            comparator_sha256={key: file_sha256(value) for key, value in reference_files.items()},
        ))


def figure(output, old, pairs, people, margin):
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.7), sharex=True, layout="constrained")
    for i, (task, title) in enumerate(zip(TASKS, ("Mental arithmetic", "Word generation"), strict=True)):
        for j, (seed, spec) in enumerate(old["tasks"][task]["seeds"].items()):
            cell = pairs[pairs.task.eq(task) & pairs.reader_seed.eq(seed)]
            [matched] = list(cell[cell.reference_source.eq("block") &
                                  cell.reference.eq(spec["candidate"] + "__equal")].itertuples())
            strongest = cell.loc[cell.ba_reference.idxmax()]
            for ax, ref in zip(axes[i], (matched, strongest), strict=True):
                loc = (people.task.eq(task) & people.reader_seed.eq(seed) &
                       people.reference_source.eq(ref.reference_source) & people.reference.eq(ref.reference))
                individuals = people.loc[loc, "delta_ba"]
                ax.scatter(individuals, j + np.linspace(-0.11, .11, len(individuals)), color="#215b7d", s=26)
                ax.scatter(ref.delta_ba, j, marker="|", s=125, color="#252525")
        axes[i, 0].set_ylabel(title + "\nReader seed")
        for ax in axes[i]:
            ax.set_yticks(range(2), list(map(str, old["tasks"][task]["seeds"])))
            ax.axvline(0, color="#4d4d4d", ls=":")
            ax.axvline(margin, color="#3f785d", ls="--")
            ax.grid(axis="x", alpha=.2)
    axes[0, 0].set_title("Same EEG reader with original Hb block")
    axes[0, 1].set_title("Highest-BA fair reference")
    fig.supxlabel(f"Decoded Hb minus reference balanced accuracy. Dots show people and bars show their means.\n"
                  f"The dashed line marks the +{100 * margin:g}-point engineering target.")
    fig.savefig(output / "paired_accuracy.png", dpi=220)
    plt.close(fig)


def synthetic(cfg, old):
    class FixedDecoder:
        def __init__(self, samples):
            self.samples = samples

        def decode_ids(self, ids):
            time = torch.arange(self.samples, dtype=torch.float32)
            s = ids["S"][..., None] * (time + 1)
            o = ids["O"][..., None] * ((time % 3) + 1)
            return {"S": s, "O": o, "sum": s + o}

    rng = np.random.default_rng(23)
    raw_ids = rng.integers(1, 9, size=(12, 4, 4, 15))
    scale = np.array([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=np.float32)
    nets = [FixedDecoder(400), FixedDecoder(40)]
    target = bridge.decode_attribute_rows(nets, raw_ids, np.arange(len(raw_ids)), scale, 3)
    n = 6
    meta = pd.DataFrame([
        dict(task="mental_arithmetic", dataset="synthetic", subject=f"P{p}", record="r", event=e,
             id=f"{p}_{e}", condition="MA" if e else "BL", split="train" if p < 4 else "validation")
        for p in range(n) for e in range(2)
    ])
    assert target.shape == (12, 2, 4, 15, 8)
    s = nets[1].decode_ids({"S": torch.as_tensor(raw_ids[:, 2]).flatten(0, 1),
                            "O": torch.as_tensor(raw_ids[:, 3]).flatten(0, 1)})
    scale_hb = torch.as_tensor(scale[1][None, :, None, None])
    z = torch.zeros((len(meta), 4, 15, 400))
    expected = capacity.previous.raw_features(z, (s["S"] + s["O"]).reshape(12, 4, 15, 40) * scale_hb)[1]
    np.testing.assert_array_equal(target[:, 1], expected.numpy())
    spec = old["tasks"]["mental_arithmetic"]
    arrays = {"id": rng.normal(size=(len(meta), 4, 4, 15, 8))}
    for key in ("candidate", "no_cross"):
        arrays.update({roles[key]: arrays["id"] for roles in spec["seeds"].values()})
    arrays["raw"] = target.copy()
    books = [rng.normal(size=(9, 8)) for _ in range(2)]
    pred, tune = fit_replacements(meta, arrays, target[:, 1], raw_ids[:, 2:], books, spec, cfg["readout"])
    changed = arrays["raw"].copy()
    changed[meta.split.eq("validation"), 1] += 1000
    same, _ = fit_replacements(meta, {**arrays, "raw": changed}, target[:, 1], raw_ids[:, 2:], books,
                               spec, cfg["readout"])
    pd.testing.assert_frame_equal(pred, same)
    assert pred.shape[0] == len(recipes(spec)) * 4
    assert tune.selected.sum() == len(recipes(spec))
    print(json.dumps(dict(status="synthetic_passed", predictions=len(pred),
                          exact_native_hb=True, validation_raw_perturbation_invariant=True)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "verify", "task", "summarize"))
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    cfg, old = contract()
    threads = cfg["resources"]["threads_per_task"]
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        if args.stage == "synthetic":
            synthetic(cfg, old)
        elif args.stage == "summarize":
            summarize(cfg, old)
        elif args.task:
            task_run(args.task, cfg, old, verify_only=args.stage == "verify")
        else:
            parser.error(f"{args.stage} requires a task")


if __name__ == "__main__":
    main()
