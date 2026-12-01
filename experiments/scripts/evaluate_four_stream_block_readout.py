"""Tune a single relative modality penalty on the full ordered four-stream grid."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
import yaml

import evaluate_four_stream_readout_capacity as capacity
import score_four_stream_downstream as adjudicate
from run_dual_component_tokenizer import owner_lock
from src.analysis.four_stream_block_ridge import kernel_block
from src.utils.io import file_sha256, write_json


ROOT = capacity.ROOT
SUITE = adjudicate.SUITE
CONFIG = capacity.previous.CONFIG.with_name("four_stream_block_readout_v2.yaml")
SEEDS = (1201, 1217)


def check(contract):
    if (contract["scope"] != capacity.previous.CFG["scope"] or contract["tensor"] != capacity.previous.CFG["tensor"]
            or set(contract["tasks"]) != set(adjudicate.TASK_LABELS)):
        raise ValueError("block readout requires the fixed public MA/WG support")
    tune = contract["readout"]
    ratios = tune["hb_eeg_ratio"]
    if (tune["ridge"] != capacity.previous.READOUT["ridge"] or tune["person_folds"] != 3
            or ratios[0] != 1 or min(ratios) <= 0 or len(set(ratios)) != len(ratios)
            or ratios != [1, 0.25, 0.5, 2, 4]):
        raise ValueError("block readout requires the prespecified fold and weight budget")
    output = (ROOT / contract["output"]).resolve()
    for source in contract["inputs"].values():
        path = (ROOT / source).resolve()
        if not path.is_relative_to(SUITE) or path == output or path.is_relative_to(output):
            raise ValueError("histories must be in a separate registered suite path")
    if output.parent.parent != SUITE or output.parent.name == "20261201_v1":
        raise ValueError("use a new readout in the continuation suite")
    for spec in contract["tasks"].values():
        if tuple(spec["seeds"]) != SEEDS:
            raise ValueError("expected both frozen reader initializations")
        for arms in spec["seeds"].values():
            if set(arms) != {"candidate", "no_cross", "random", "random_no_cross"}:
                raise ValueError("need candidate and same-architecture controls for each seed")
    reference = yaml.safe_load(adjudicate.CONFIG.read_text())["downstream"]["engineering_threshold"]
    if contract["engineering_threshold"] != reference:
        raise ValueError("the consortium's paired engineering margins are fixed")


def fold_fit(kernels, train_y, plans):
    """Return score arrays for (mode, Hb/EEG ratio, ridge), reusing unimodal solves."""
    (eeg, eval_eeg), (hb, eval_hb) = kernels
    ybar = train_y.mean(0)
    target = train_y - ybar
    eye = np.eye(len(train_y))
    single = {}
    for mode in ("eeg", "hb"):
        k, cross = kernels[0 if mode == "eeg" else 1]
        for alpha in {alpha for method, _, alpha in plans if method in (mode, "late")}:
            single[mode, alpha] = ybar + cross @ solve(k + alpha * eye, target, assume_a="pos")
    result = []
    for mode, ratio, alpha in plans:
        if mode == "joint":
            gram = (eeg + ratio * hb) / (1 + ratio)
            cross = (eval_eeg + ratio * eval_hb) / (1 + ratio)
            score = ybar + cross @ solve(gram + alpha * eye, target, assume_a="pos")
        elif mode == "late":
            score = (single["eeg", alpha] + ratio * single["hb", alpha]) / (1 + ratio)
        else:
            score = single[mode, alpha]
        result.append(score)
    return np.stack(result)


def fit_ordered_blocks(meta, values, method, config, *, controls=False):
    """Train on person folds, fit selected settings to all training people, and predict once."""
    if values.ndim != 5 or values.shape[1] not in (2, 4) or values.shape[2:4] != (4, 15) or values.shape[0] != len(meta):
        raise ValueError("expected full ordered event-by-branch-by-native-site-by-slot coordinates")
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite complete representation for {method}")
    roles = ("joint", "eeg", "hb", "late") if controls else ("joint",)
    ratios, alphas = config["hb_eeg_ratio"], config["ridge"]
    plans = [(role, r, a) for role in roles for r in (ratios if role in ("joint", "late") else [1]) for a in alphas]
    task = meta.task.iloc[0]
    labels = adjudicate.TASK_LABELS[task]
    y = np.eye(len(labels))[meta.condition.map(labels.index).to_numpy()]
    people = meta.subject.to_numpy()
    train = np.flatnonzero(meta.split.eq("train"))
    dev = np.flatnonzero(meta.split.eq("validation"))
    if len(dev) == 0 or set(people[train]) & set(people[dev]):
        raise ValueError("need held people disjoint from all fitted transformations")
    first_hb = values.shape[1] // 2
    mods = (values[:, :first_hb], values[:, first_hb:])

    def kernels(a, b):
        return tuple(kernel_block(mod, a, b) for mod in mods)

    error = np.zeros(len(plans))
    for a, b in capacity.folds_for(meta, config["person_folds"], train):
        pred = fold_fit(kernels(a, b), y[a], plans)
        error += capacity.person_errors(pred, y[b], people[b])
    accuracy = 1 - error / len(set(people[train]))
    groups = {"equal": [i for i, (role, ratio, _) in enumerate(plans) if role == "joint" and ratio == 1],
              "weighted": [i for i, (role, _, _) in enumerate(plans) if role == "joint"]}
    for role in roles[1:]:
        groups[role] = [i for i, (m, _, _) in enumerate(plans) if m == role]
    selected = {variant: max(choices, key=lambda j: accuracy[j]) for variant, choices in groups.items()}
    estimates = fold_fit(kernels(train, dev), y[train], [plans[i] for i in selected.values()])
    predictions = []
    for (variant, i), estimate in zip(selected.items(), estimates, strict=True):
        _, ratio, alpha = plans[i]
        predictions.append(capacity.emit_rows(meta, dev, estimate, labels, method + "__" + variant, "people", alpha)
                           .assign(hb_eeg_ratio=ratio))
    trials = [dict(task=task, method=method, mode=role, hb_eeg_ratio=ratio, ridge=alpha,
                   held_training_people_ba=accuracy[i], selected_as="|".join(key for key, j in selected.items() if j == i))
              for i, (role, ratio, alpha) in enumerate(plans)]
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(trials)


def read_json(path):
    return json.loads(path.read_text())


def variants(spec):
    methods = {"raw": True, "latent": True, "id": True, "historical_reader": False}
    for arms in spec["seeds"].values():
        methods.update({method: role in {"no_cross", "random_no_cross"} for role, method in arms.items()})
    return methods


def task_input(contract, task):
    paths = {key: ROOT / value for key, value in contract["inputs"].items()}
    ledger = pd.read_csv(paths["ledger"])
    adjudicate.validation_support(ledger)
    expected = ledger[ledger.task.eq(task)].reset_index(drop=True)
    source = paths["representations"] / task
    summary = read_json(source / "summary.json")
    if (summary["status"] != "completed" or read_json(source / "identity.json") != summary["identity"]
            or summary["identity"]["task"] != task):
        raise ValueError("incomplete or incompatible full-patch representation source")
    meta = pd.read_csv(source / "events.csv")
    pd.testing.assert_frame_equal(meta, expected)
    arrays = source / "representations"
    info = read_json(arrays / "done.json")
    if info["status"] != "completed" or info["stream_axis"] != list(capacity.STREAMS) or info["rows"] != len(meta):
        raise ValueError("four-stream feature schema or ledger drift")
    identity = {key: file_sha256(source / key) for key in ("events.csv", "identity.json", "summary.json")}
    assets = {}
    for method in variants(contract["tasks"][task]):
        name = "full__" + method
        path = arrays / (name + ".npy")
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.shape != tuple(info["arrays"][name]) or arr.dtype != np.float32:
            raise ValueError(f"invalid representation array {method}")
        assets[method] = arr
        identity[name] = file_sha256(path)
    return meta, assets, identity


def gate_plan(contract):
    fixed = ("raw_ordered", "raw_eeg", "raw_hb", "raw_late_fusion", "historical_reader")
    fresh = ("fresh_cross", "fresh_no_cross", "fresh_no_cross_eeg", "fresh_no_cross_hb",
             "pretrained_cross", "pretrained_no_cross", "pretrained_no_cross_eeg", "pretrained_no_cross_hb")
    references = ("raw__equal", "raw__weighted", "raw__eeg", "raw__hb", "raw__late",
                  "historical_reader__weighted", "latent__weighted", "id__weighted", "id__eeg", "id__hb", "id__late")
    result = []
    for task, details in contract["tasks"].items():
        for seed, methods in details["seeds"].items():
            cross, nc, rand, rand_nc = (methods[k] for k in ("candidate", "no_cross", "random", "random_no_cross"))
            columns = [("block", method, 0) for method in (*references, cross + "__equal", nc + "__weighted",
                         nc + "__eeg", nc + "__hb", nc + "__late", rand + "__weighted", rand_nc + "__weighted")]
            columns.extend(("previous", name, 0) for name in (*fixed, cross, nc, rand, rand_nc))
            columns.extend(("ordered_training", name, seed) for name in fresh)
            columns.append(("capacity", f"capacity_reference_seed_{seed}", 0))
            result.append((task, ("block", "weighted_reader", seed), columns))
    return result


def fit_task(path, contract, task):
    output = ROOT / contract["output"] / task
    with owner_lock(output):
        start = time.monotonic()
        meta, arrays, source = task_input(contract, task)
        capacity_predictions = ROOT / contract["inputs"]["representations"] / task / "predictions.csv.gz"
        code = (Path(__file__), Path(capacity.__file__), Path(adjudicate.__file__),
                ROOT / "src/analysis/four_stream_block_ridge.py")
        identity = dict(contract=file_sha256(path), sources={item.name: file_sha256(item) for item in code},
                        feature_hashes=source, previous_score_sha256=file_sha256(capacity_predictions))
        done = output / "summary.json"
        if done.is_file():
            if read_json(done)["identity"] != identity:
                raise ValueError("preserve the completed readout under its original identity")
            return
        write_json(output / "identity.json", identity)
        (output / "resolved.yaml").write_text(path.read_text())
        retained = pd.read_csv(capacity_predictions)
        forecasts, trials, replay = [], [], {}
        for method, controls in variants(contract["tasks"][task]).items():
            pred, trial = fit_ordered_blocks(meta, arrays[method], method, contract["readout"], controls=controls)
            equal = pred[pred.method.eq(method + "__equal")]
            prior = "raw_ordered" if method == "raw" else method + "__full"
            replay[method] = capacity.check_predictions(equal, retained, contract["readout"], prior)
            forecasts.append(pred.assign(reader_seed=0))
            trials.append(trial)
            print(f"{task}: {method}, {time.monotonic() - start:.1f} s", flush=True)
        joined = pd.concat(forecasts, ignore_index=True)
        for seed, roles in contract["tasks"][task]["seeds"].items():
            candidate = joined[joined.method.eq(roles["candidate"] + "__weighted")]
            forecasts.append(candidate.assign(method="weighted_reader", reader_seed=seed))
        result = pd.concat(forecasts, ignore_index=True)
        if result.duplicated(["task", "reader_seed", "method", "id"]).any():
            raise ValueError("duplicate held-person block predictions")
        result.to_csv(output / "predictions.csv.gz", index=False)
        pd.concat(trials, ignore_index=True).to_csv(output / "readout_trials.csv", index=False)
        write_json(done, dict(status="completed", experiment_id=contract["experiment_id"], identity=identity,
                              data_scope="reused public development", elapsed_s=time.monotonic() - start,
                              train_events=int(meta.split.eq("train").sum()), held_events=int(meta.split.eq("validation").sum()),
                              equal_coordinate_full_replay_max_abs_difference=replay))


def plot(pairs, people, out, minimum_ba_gain):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(10, 5.5), layout="constrained")
    for rank, (task, lab) in enumerate((("mental_arithmetic", "Mental arithmetic"), ("wg", "Word generation"))):
        frame = pairs[pairs.task.eq(task)]
        ax_equal, ax_fair = axes[rank]
        for y, seed in enumerate(SEEDS):
            cell = frame[frame.reader_seed.eq(seed)]
            equal = cell[cell.reference.str.endswith("__equal") & ~cell.reference.eq("raw__equal")].iloc[0]
            fair = cell.loc[cell.ba_reference.idxmax()]
            for ax, reference in ((ax_equal, equal), (ax_fair, fair)):
                samples = people[people.task.eq(task) & people.reader_seed.eq(seed)
                                 & people.reference.eq(reference.reference) & people.reference_source.eq(reference.reference_source)]
                xs = samples.delta_ba.to_numpy()
                ax.scatter(xs, y + np.linspace(-0.12, 0.12, len(xs)), s=25, color="#2c6c90", alpha=0.8)
                ax.scatter(reference.delta_ba, y, marker="|", color="#292929", s=115, zorder=3)
        ax_equal.set_ylabel(f"{lab}\nReader seed")
        for ax in (ax_equal, ax_fair):
            ax.set_yticks(range(len(SEEDS)), [str(s) for s in SEEDS])
            ax.axvline(0, color="#4d4d4d", ls=":")
            ax.axvline(minimum_ba_gain, color="#3f785d", ls="--")
            ax.set_ylim(-0.35, len(SEEDS) - 0.65)
            ax.grid(axis="x", alpha=0.2)
    axes[0, 0].set_title("Versus the same features at equal weight")
    axes[0, 1].set_title("Versus the highest-BA fair reference")
    fig.supxlabel("Weighted minus reference balanced accuracy. Points show held participants. Bars show means.\n"
                  f"Dotted line is zero difference. Dashed line is the +{100 * minimum_ba_gain:g}-point target.")
    fig.savefig(out / "paired_accuracy_v2.png", dpi=210)
    plt.close(fig)


def summarize(path, contract):
    out = ROOT / contract["output"]
    with owner_lock(out):
        if (out / "summary.json").is_file():
            raise FileExistsError("preserve the completed block readout in its original directory")
        tasks = {task: read_json(out / task / "summary.json") for task in contract["tasks"]}
        if {result["status"] for result in tasks.values()} != {"completed"}:
            raise ValueError("a task readout did not complete")
        tasks_preds = pd.concat([pd.read_csv(out / task / "predictions.csv.gz") for task in tasks], ignore_index=True)
        tasks_trials = pd.concat([pd.read_csv(out / task / "readout_trials.csv") for task in tasks], ignore_index=True)
        paths = {key: ROOT / val for key, val in contract["inputs"].items()}
        sources = {"block": tasks_preds, "previous": adjudicate.prediction_frame(paths["previous"]),
                   "ordered_training": adjudicate.prediction_frame(paths["ordered_training"]),
                   "capacity": adjudicate.prediction_frame(paths["representations"] / "predictions.csv.gz")}
        for source in (paths["previous"].parent, paths["ordered_training"].parent, paths["representations"]):
            if read_json(source / "summary.json")["status"] != "completed":
                raise ValueError("historical comparator lacks a completed result")
        support = adjudicate.validation_support(pd.read_csv(paths["ledger"]))
        pairs, people = adjudicate.evaluate(support, sources, gate_plan(contract), contract["engineering_threshold"])
        passes = adjudicate.passing_tasks(pairs, tuple(contract["tasks"]))
        failures = pairs[pairs.status.ne("scored")]
        strongest = adjudicate.strongest_observed(pairs)
        tasks_preds.to_csv(out / "predictions.csv.gz", index=False)
        tasks_trials.to_csv(out / "readout_trials.csv", index=False)
        pairs.to_csv(out / "paired_scores.csv", index=False)
        people.to_csv(out / "paired_people.csv", index=False)
        failures.to_csv(out / "failures.csv", index=False)
        if failures.empty:
            plot(pairs, people, out, contract["engineering_threshold"]["paired_mean_ba_increase"])
        write_json(out / "summary.json", dict(
            status="completed" if failures.empty else "incomplete", experiment_id=contract["experiment_id"],
            passed_downstream_engineering_screen=bool(passes), qualifying_primary_tasks=passes,
            scope="reused public development, exploratory", tasks=tasks, comparisons=len(pairs),
            failures=len(failures), strongest_observed_references=strongest.to_dict("records"),
            identity={"config": file_sha256(path), "ledger": file_sha256(paths["ledger"]),
                      "retained_predictions": file_sha256(paths["previous"]),
                      "ordered_training": file_sha256(paths["ordered_training"]),
                      "capacity": file_sha256(paths["representations"] / "predictions.csv.gz")},
        ))
    return 0 if failures.empty else 2


def synthetic_pilot(contract):
    rng = np.random.default_rng(20261201)
    rows = []
    for person in range(18):
        for number in range(40):
            rows.append(dict(task="mental_arithmetic", dataset="synthetic", subject=f"P{person:02d}",
                             record="one", event=number, id=f"{person}_{number}",
                             condition=("BL", "MA")[number % 2], split="train" if person < 14 else "validation"))
    meta = pd.DataFrame(rows)
    vectors = rng.standard_normal((len(meta), 4, 4, 15, 128), dtype=np.float32)
    start = time.monotonic()
    ps, trials = fit_ordered_blocks(meta, vectors, "synthetic", contract["readout"], controls=True)
    print(json.dumps(dict(events=len(meta), train=560, dim=128, methods=int(ps.method.nunique()), trials=len(trials),
                          fit_seconds=time.monotonic() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "pilot", "task", "summarize", "render"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--task", choices=tuple(adjudicate.TASK_LABELS))
    args = parser.parse_args()
    contract = yaml.safe_load(args.config.read_text())
    check(contract)
    if args.stage == "check":
        print(json.dumps(gate_plan(contract), indent=2))
        return 0
    if args.stage == "render":
        out = ROOT / contract["output"]
        with owner_lock(out, "render"):
            if read_json(out / "summary.json")["status"] != "completed":
                raise ValueError("render requires a completed paired result")
            plot(pd.read_csv(out / "paired_scores.csv"), pd.read_csv(out / "paired_people.csv"), out,
                 contract["engineering_threshold"]["paired_mean_ba_increase"])
        return 0
    with threadpool_limits(limits=contract["resources"]["threads_per_task"]):
        if args.stage == "pilot":
            synthetic_pilot(contract)
        elif args.stage == "summarize":
            return summarize(args.config, contract)
        elif not args.task:
            parser.error("task stage requires --task")
        else:
            fit_task(args.config, contract, args.task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
