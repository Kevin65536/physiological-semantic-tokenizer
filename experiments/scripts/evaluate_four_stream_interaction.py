"""Training-person-only screen of a one-coefficient EEG/Hb score interaction."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
import yaml

import evaluate_four_stream_block_readout as block
import evaluate_four_stream_readout_capacity as capacity
import score_four_stream_downstream as judge
from run_dual_component_tokenizer import owner_lock
from src.analysis.four_stream_block_ridge import kernel_block
from src.utils.io import file_sha256, write_json


ROOT = block.ROOT
CONFIG = block.CONFIG.with_name("four_stream_interaction_v2.yaml")
ADDITIVE = ("ordered_equal", "ordered_joint", "late", "stack_additive", "nonlinear_eeg", "nonlinear_hb", "eeg", "hb")
STACK = ("ordered_joint", "eeg", "hb")


def check(contract):
    prior = yaml.safe_load(block.CONFIG.read_text())
    scopes = dict(split="train", development="forbidden", test="forbidden", protected="forbidden")
    tune = contract["readout"]
    if (contract["scope"] != scopes or contract["tensor"] != prior["tensor"]
            or contract["primary_task"] != "wg" or contract["tasks"] != prior["tasks"]
            or contract["engineering_threshold"] != prior["engineering_threshold"]
            or tune["outer_folds"] != 3 or tune["inner_folds"] != 3 or tune["calibration_tuning_folds"] != 2
            or tune["ridge"] != prior["readout"]["ridge"]
            or tune["hb_eeg_ratio"] != prior["readout"]["hb_eeg_ratio"]
            or tune["meta_ridge"] != 0.1 or tune["decision_threshold"] != 0):
        raise ValueError("expected the fixed training-person development-blind interaction screen")
    source, out = [(ROOT / contract[key]).resolve() for key in ("representations", "output")]
    if (source != (ROOT / prior["inputs"]["representations"]).resolve() or out.parent != source.parent
            or out == source or out.name != "interaction_train_only"):
        raise ValueError("read only from the retained representation owner and write to a new stage")


def training_roster(ledger):
    """Read only training rows' field values. Other rows contribute to header/row indexing."""
    with ledger.open(newline="") as inp:
        rows = csv.reader(inp)
        fields = next(rows)
        split_col = fields.index("split")
        picked = [(index, dict(zip(fields, values, strict=True)))
                  for index, values in enumerate(rows) if values[split_col] == "train"]
    if not picked:
        raise ValueError("empty public training roster")
    idx = np.array([i for i, _ in picked], dtype=int)
    meta = pd.DataFrame(row for _, row in picked)
    meta["event"] = pd.to_numeric(meta.event, errors="raise")
    if meta.empty or not meta.status.eq("complete").all() or meta.id.duplicated().any() or set(meta.split) != {"train"}:
        raise ValueError("train-only frozen ledger does not contain complete unique rows")
    return meta, idx


def models(spec):
    model_types = {"raw": True, "latent": True, "id": True, "historical_reader": False}
    for methods in spec["seeds"].values():
        model_types.update({method: role in {"no_cross", "random_no_cross"} for role, method in methods.items()})
    return model_types


def task_input(contract, task):
    source = ROOT / contract["representations"] / task
    arrays = source / "representations"
    context = block.read_json(source / "identity.json")
    layout = block.read_json(arrays / "done.json")
    if context["task"] != task or layout["status"] != "completed" or layout["stream_axis"] != list(capacity.STREAMS):
        raise ValueError("frozen representation layout or identity is incompatible")
    meta, ix = training_roster(source / "events.csv")
    if set(meta.task) != {task} or ix.max() >= layout["rows"]:
        raise ValueError("mismatched training task or feature row indices")
    paths = {name: arrays / (f"full__{name}.npy") for name in models(contract["tasks"][task])}
    hashes = dict(identity=file_sha256(source / "identity.json"), layout=file_sha256(arrays / "done.json"),
                  train_ledger=sha256(meta.to_csv(index=False).encode()).hexdigest())
    return meta, ix, paths, hashes, layout


def load_train_rows(path, indices, layout):
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    if (mapped.dtype != np.float32 or mapped.shape != tuple(layout["arrays"][path.stem])
            or mapped.ndim != 5 or mapped.shape[1] not in (2, 4) or mapped.shape[2:4] != (4, 15)):
        raise ValueError("expected a frozen ordered representation array")
    values = np.ascontiguousarray(mapped[indices])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite training array")
    return values, sha256(memoryview(values).cast("B")).hexdigest()


def balanced_weights(people, target):
    counts = pd.DataFrame({"person": people, "label": target}).groupby(["person", "label"])["label"].transform("size")
    groups = pd.DataFrame({"person": people, "label": target}).groupby("person")["label"].nunique()
    if len(groups) == 0 or not groups.eq(2).all():
        raise ValueError("each fitting person needs both classes for calibration")
    return 1 / (2 * len(groups) * counts.to_numpy(dtype=float))


def calibrate(fit_scores, score, target, weights, alpha):
    """Fit the additive anchor, then one orthogonalized residual coefficient per arm."""
    mean = weights @ fit_scores
    sd = np.sqrt(weights @ (fit_scores - mean) ** 2)
    sd[sd < 1e-8] = 1
    fit_z = (fit_scores - mean) / sd
    check_z = (score - mean) / sd
    fit_x = np.column_stack((np.ones(len(fit_z)), fit_z))
    check_x = np.column_stack((np.ones(len(check_z)), check_z))
    fit_weighted = fit_x * weights[:, None]
    gram = fit_x.T @ fit_weighted
    penalty = np.diag([0.0, alpha, alpha, alpha])
    intercept_slopes = solve(gram + penalty, fit_weighted.T @ target, assume_a="pos")
    fit_anchor = fit_x @ intercept_slopes
    checked_anchor = check_x @ intercept_slopes
    result = {"stack_additive": checked_anchor}
    coefficients = {"stack_additive": intercept_slopes.tolist()}
    from_terms = {"interaction": lambda z: z[:, 1] * z[:, 2],
                  "nonlinear_eeg": lambda z: z[:, 1] ** 2, "nonlinear_hb": lambda z: z[:, 2] ** 2}
    root_w = np.sqrt(weights)
    for name, term in from_terms.items():
        fit_t, check_t = term(fit_z), term(check_z)
        main_effects = np.linalg.lstsq(fit_x * root_w[:, None], fit_t * root_w, rcond=1e-10)[0]
        fit_u = fit_t - fit_x @ main_effects
        check_u = check_t - check_x @ main_effects
        res_sd = np.sqrt(weights @ fit_u ** 2)
        if res_sd < 1e-8:
            result[name] = checked_anchor.copy()
            coefficients[name] = 0.0
            continue
        fit_u /= res_sd
        check_u /= res_sd
        coefficient = float((weights * fit_u) @ (target - fit_anchor) / ((weights * fit_u) @ fit_u + alpha))
        result[name] = checked_anchor + coefficient * check_u
        coefficients[name] = coefficient
    return result, coefficients


def grid(config, full):
    ratios, alphas = config["hb_eeg_ratio"], config["ridge"]
    return [(kind, ratio, alpha) for kind in (("joint", "eeg", "hb", "late") if full else ("joint",))
            for ratio in (ratios if kind in {"joint", "late"} else [1]) for alpha in alphas]


def select(inner, plans, y, people, full):
    risks = capacity.person_errors(inner, y, people) / len(set(people))
    variants = {"ordered_equal": [i for i, (role, ratio, _) in enumerate(plans) if role == "joint" and ratio == 1],
                "ordered_joint": [i for i, (role, _, _) in enumerate(plans) if role == "joint"]}
    if full:
        variants.update({role: [i for i, (m, _, _) in enumerate(plans) if m == role] for role in ("eeg", "hb", "late")})
    selected = {role: min(indices, key=lambda i: risks[i]) for role, indices in variants.items()}
    return selected, risks


def margin(scores):
    return scores[..., 1] - scores[..., 0]


def fit_outer(meta, values, method, full, config):
    labels = judge.TASK_LABELS[meta.task.iloc[0]]
    people = meta.subject.to_numpy()
    y = np.eye(2)[meta.condition.map(labels.index).to_numpy()]
    signed = y[:, 1] * 2 - 1
    plans = grid(config, full)
    first_hb = values.shape[1] // 2
    modalities = (values[:, :first_hb], values[:, first_hb:])

    def predict(a, b, settings):
        return block.fold_fit(tuple(kernel_block(v, a, b) for v in modalities), y[a], settings)

    forecasts, choices, parameters, fold_rows = [], [], [], []
    indices = np.arange(len(meta))
    for outer, (a, b) in enumerate(capacity.folds_for(meta, config["outer_folds"], indices)):
        scores = np.empty((len(plans), len(a), 2), dtype=float)
        stack_scores = np.empty((len(a), len(STACK)), dtype=float) if full else None
        coverage = np.zeros(len(a), dtype=int)
        for inner, (i, j) in enumerate(capacity.folds_for(meta, config["inner_folds"], a)):
            positions = np.searchsorted(a, j)
            np.testing.assert_array_equal(a[positions], j)
            base_grid = predict(i, j, plans)
            scores[:, positions] = base_grid
            if full:
                sub_grid = np.empty((len(plans), len(i), 2), dtype=float)
                for sub, (g, h) in enumerate(capacity.folds_for(meta, config["calibration_tuning_folds"], i)):
                    sub_grid[:, np.searchsorted(i, h)] = predict(g, h, plans)
                    fold_rows.extend(dict(outer_fold=outer, inner_fold=inner, sub_fold=sub,
                                          subject=p, held_stage="calibration_tune") for p in np.unique(people[h]))
                inner_picked, _ = select(sub_grid, plans, y[i], people[i], full)
                stack_scores[positions] = np.column_stack([margin(base_grid[inner_picked[key]]) for key in STACK])
                for key in STACK:
                    _, ratio, alpha = plans[inner_picked[key]]
                    parameters.append(dict(method=method, outer_fold=outer, inner_fold=inner,
                                           stage="calibration_oof", variant=key, ratio=ratio, ridge=alpha))
            coverage[positions] += 1
            fold_rows.extend(dict(outer_fold=outer, inner_fold=inner, sub_fold=-1,
                                  subject=p, held_stage="inner") for p in np.unique(people[j]))
        if not np.all(coverage == 1):
            raise ValueError("incomplete out-of-inner-fold calibration rows")
        fold_rows.extend(dict(outer_fold=outer, inner_fold=-1, sub_fold=-1,
                              subject=p, held_stage="outer") for p in np.unique(people[b]))
        picked, risks = select(scores, plans, y[a], people[a], full)
        settings = list(dict.fromkeys(picked.values()))
        evaluated = predict(a, b, [plans[i] for i in settings])
        ordered = {role: margin(evaluated[settings.index(i)]) for role, i in picked.items()}
        if full:
            check = np.column_stack([ordered[key] for key in STACK])
            supplementary, coefficients = calibrate(stack_scores, check, signed[a], balanced_weights(people[a], signed[a]),
                                                     config["meta_ridge"])
            ordered.update(supplementary)
            parameters.append(dict(method=method, outer_fold=outer, stage="meta", **coefficients))
        for i, (role, r, alpha) in enumerate(plans):
            choices.append(dict(method=method, outer_fold=outer, role=role, ratio=r, ridge=alpha,
                                inner_person_mean_ba=1 - risks[i],
                                selected_as="|".join(key for key, index in picked.items() if index == i)))
        for role, vals in ordered.items():
            # The negative class wins a score tie at zero, as in the ordered ridge evaluator.
            scores_2class = np.column_stack((-vals, vals))
            frame = capacity.emit_rows(meta, b, scores_2class, labels, method + "__" + role, "training_outer_oof", None)
            forecasts.append(frame.assign(outer_fold=outer, signed_margin=vals))
    predictions = pd.concat(forecasts, ignore_index=True)
    if (predictions.duplicated(["method", "id"]).any()
            or not predictions.groupby("method").size().eq(len(meta)).all()):
        raise ValueError("each fitted variant needs one outer held score per event")
    return predictions, pd.DataFrame(choices), parameters, pd.DataFrame(fold_rows)


def plans_for_gate(contract):
    gates = []
    for task, keys in contract["tasks"].items():
        for seed, methods in keys["seeds"].items():
            pure = methods["no_cross"]
            sources = {pure: ADDITIVE, "raw": (*ADDITIVE, "interaction"),
                       "id": ("ordered_joint", "stack_additive", "interaction"),
                       "latent": ("ordered_joint", "stack_additive", "interaction"),
                       methods["candidate"]: ("ordered_equal", "ordered_joint"),
                       methods["random"]: ("ordered_joint",),
                       methods["random_no_cross"]: ("ordered_joint", "stack_additive", "interaction"),
                       "historical_reader": ("ordered_joint",)}
            references = [("outer_oof", f"{source}__{mode}", 0) for source, modes in sources.items() for mode in modes]
            gates.append((task, ("outer_oof", "interaction_reader", seed), references))
    return gates


def oracle_rows(predictions, meta, model, seed):
    labels = judge.TASK_LABELS[meta.task.iloc[0]]
    by_id = meta.set_index("id", verify_integrity=True)
    views = [predictions[predictions.method.eq(f"{model}__{m}")].set_index("id", verify_integrity=True)
             .reindex(by_id.index) for m in ("eeg", "hb")]
    if any(view.prediction.isna().any() for view in views):
        raise ValueError("oracle needs two complete unimodal predictions")
    truth = by_id.condition.to_numpy()
    eeg, hb = (view.prediction.to_numpy() for view in views)
    er, hr = eeg == truth, hb == truth
    by_id = by_id.assign(eeg_right=er, hb_right=hr, disagreement=eeg != hb, either_right=er | hr)
    rows = []
    for person, group in by_id.groupby("subject", sort=False):
        both = group.eeg_right & group.hb_right
        neither = ~group.eeg_right & ~group.hb_right
        row = dict(task=group.task.iloc[0], subject=person, reader_seed=seed, method=model, events=len(group),
                   both_right=int(both.sum()), both_wrong=int(neither.sum()),
                   eeg_only_right=int((group.eeg_right & ~group.hb_right).sum()),
                   hb_only_right=int((~group.eeg_right & group.hb_right).sum()),
                   disagreement=int(group.disagreement.sum()))
        rates = group.groupby("condition")[["eeg_right", "hb_right", "either_right"]].mean()
        if set(rates.index) != set(labels):
            raise ValueError("oracle class support missing within a person")
        row.update(eeg_ba=rates.eeg_right.mean(), hb_ba=rates.hb_right.mean(), oracle_ba=rates.either_right.mean())
        rows.append(row)
    return rows


def run_task(path, contract, task):
    directory = ROOT / contract["output"] / task
    with owner_lock(directory):
        start = time.monotonic()
        meta, local_rows, paths, source, layout = task_input(contract, task)
        code = [Path(__file__), Path(block.__file__), Path(capacity.__file__), Path(judge.__file__),
                ROOT / "src/analysis/four_stream_block_ridge.py"]
        identity = dict(config=file_sha256(path), data=source, source={p.name: file_sha256(p) for p in code})
        status = directory / "summary.json"
        if status.is_file():
            if block.read_json(status)["identity"] != identity:
                raise ValueError("keep the completed train-only result at its original identity")
            return
        marker = directory / "identity.json"
        if marker.is_file() and block.read_json(marker) != identity:
            raise ValueError("resumed study cannot mix different identities")
        write_json(marker, identity)
        (directory / "resolved.yaml").write_text(path.read_text())
        preds, search, params = [], [], []
        train_hashes = {}
        group_folds = {}
        for method, pure in models(contract["tasks"][task]).items():
            local, train_hashes[method] = load_train_rows(paths[method], local_rows, layout)
            forecast, tuning, fit_state, folds = fit_outer(meta, local, method, pure, contract["readout"])
            group_folds[pure] = folds
            preds.append(forecast.assign(reader_seed=0))
            search.append(tuning)
            params.extend(fit_state)
            print(f"{task}: {method}, {time.monotonic() - start:.1f} s", flush=True)
        combined = pd.concat(preds, ignore_index=True)
        oracle = oracle_rows(combined, meta, "raw", 0)
        for seed, methods in contract["tasks"][task]["seeds"].items():
            name = methods["no_cross"]
            forecasts = combined[combined.method.eq(name + "__interaction")]
            preds.append(forecasts.assign(method="interaction_reader", reader_seed=seed))
            oracle.extend(oracle_rows(combined, meta, name, seed))
        pd.concat(preds, ignore_index=True).to_csv(directory / "person_outer_predictions.csv.gz", index=False)
        pd.concat(search, ignore_index=True).to_csv(directory / "inner_choices.csv", index=False)
        group_folds[True].to_csv(directory / "held_people_folds.csv", index=False)
        meta.to_csv(directory / "training_events.csv", index=False)
        pd.DataFrame(oracle).to_csv(directory / "modality_errors.csv", index=False)
        write_json(directory / "model_state.json", params)
        write_json(status, dict(status="completed", experiment_id=contract["experiment_id"], identity=identity,
                                elapsed_s=time.monotonic() - start, train_events=len(meta), train_people=int(meta.subject.nunique()),
                                only_split="train", never_opened_predictions=True, train_row_sha256=train_hashes))


def plot(pairs, people, threshold, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(11, 6), layout="constrained")
    for row, (task, title) in enumerate((("wg", "Word generation"), ("mental_arithmetic", "Mental arithmetic"))):
        left, right = axes[row]
        for j, seed in enumerate(block.SEEDS):
            local = pairs[pairs.task.eq(task) & pairs.reader_seed.eq(seed)]
            additive = local[local.reference.str.endswith("__stack_additive") & local.reference.str.startswith("no_cross")].iloc[0]
            maximum = local.loc[local.ba_reference.idxmax()]
            for ax, relation in ((left, additive), (right, maximum)):
                vals = people[people.task.eq(task) & people.reader_seed.eq(seed)
                              & people.reference.eq(relation.reference)].delta_ba.to_numpy()
                ax.scatter(vals, j + np.linspace(-0.18, 0.18, len(vals)), color="#2c6a85", s=25, alpha=0.75)
                ax.scatter(relation.delta_ba, j, marker="|", color="#232323", s=140)
        for ax in (left, right):
            ax.set_yticks(range(len(block.SEEDS)), list(map(str, block.SEEDS)))
            ax.set_ylim(-0.42, len(block.SEEDS) - 0.58)
            ax.axvline(0, color="#4d4d4d", ls=":")
            ax.axvline(threshold, color="#467a63", ls="--")
        left.set_ylabel(title + "\nReader seed")
    axes[0, 0].set_title("Same calibrated additive reader")
    axes[0, 1].set_title("Highest-BA fair reference in the training folds")
    fig.supxlabel(f"Interaction minus reference balanced accuracy. Each point shows one outer-held training participant. Bars show means.\n"
                  f"Dotted line is zero difference. Dashed line is the +{100 * threshold:g}-point WG target.")
    fig.savefig(out, dpi=215)
    plt.close(fig)


def summarize(path, contract):
    out = ROOT / contract["output"]
    with owner_lock(out):
        if (out / "summary.json").is_file():
            raise FileExistsError("preserve the completed outer-fold result")
        task_summaries = {task: block.read_json(out / task / "summary.json") for task in contract["tasks"]}
        if {summary["status"] for summary in task_summaries.values()} != {"completed"}:
            raise ValueError("both train-only fits must complete")
        meta = pd.concat([pd.read_csv(out / task / "training_events.csv") for task in contract["tasks"]], ignore_index=True)
        if set(meta.split) != {"train"} or meta.id.duplicated().any():
            raise ValueError("outer comparison must not include development or duplicate events")
        preds = pd.concat([pd.read_csv(out / task / "person_outer_predictions.csv.gz") for task in contract["tasks"]], ignore_index=True)
        pairs, people = judge.evaluate(meta[judge.EVENT_COLUMNS], {"outer_oof": preds}, plans_for_gate(contract),
                                      contract["engineering_threshold"])
        failures = pairs[pairs.status.ne("scored")]
        passed = judge.passing_tasks(pairs, [contract["primary_task"]])
        oracle = pd.concat([pd.read_csv(out / task / "modality_errors.csv") for task in contract["tasks"]], ignore_index=True)
        pairs.to_csv(out / "paired_scores.csv", index=False)
        people.to_csv(out / "paired_people.csv", index=False)
        failures.to_csv(out / "failures.csv", index=False)
        oracle.to_csv(out / "modality_errors.csv", index=False)
        preds.to_csv(out / "person_outer_predictions.csv.gz", index=False)
        if failures.empty:
            plot(pairs, people, contract["engineering_threshold"]["paired_mean_ba_increase"], out / "paired_accuracy.png")
        write_json(out / "summary.json", dict(
            status="completed" if failures.empty else "incomplete", experiment_id=contract["experiment_id"],
            split="train", development_scores_opened=False, task_summaries=task_summaries, configuration=file_sha256(path),
            development_promotion_eligible=bool(passed), qualifying_primary_tasks=passed,
            planned_comparisons=len(pairs), scored_comparisons=len(pairs) - len(failures),
            strongest_observed=judge.strongest_observed(pairs).to_dict("records"),
            oracle_means=(oracle.groupby(["task", "reader_seed", "method"])[["eeg_ba", "hb_ba", "oracle_ba"]]
                          .mean().reset_index().to_dict("records")),
        ))
    return 0 if failures.empty else 2


def synthetic_pilot(contract):
    rng = np.random.default_rng(913)
    rows = []
    for person in range(15):
        for event in range(50):
            rows.append(dict(task="wg", dataset="synthetic", subject=f"P{person:02d}", record="one", event=event,
                             id=f"{person}_{event}", condition=("BL", "WG")[event % 2], split="train"))
    meta = pd.DataFrame(rows)
    vectors = rng.standard_normal((len(meta), 4, 4, 15, 128), dtype=np.float32)
    start = time.monotonic()
    forecasts, trials, _, _ = fit_outer(meta, vectors, "synthetic", True, contract["readout"])
    print(dict(events=len(meta), branches=4, full_dimensions_per_branch=128, methods=forecasts.method.nunique(),
               outer_trial_records=len(trials), elapsed_s=time.monotonic() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "pilot", "task", "summarize"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--task", choices=tuple(judge.TASK_LABELS))
    args = parser.parse_args()
    contract = yaml.safe_load(args.config.read_text())
    check(contract)
    if args.stage == "check":
        print(f"{len(plans_for_gate(contract))} prespecified task and reader-seed cells")
        return 0
    with threadpool_limits(limits=contract["resources"]["threads_per_task"]):
        if args.stage == "pilot":
            synthetic_pilot(contract)
        elif args.stage == "summarize":
            return summarize(args.config, contract)
        elif args.task:
            run_task(args.config, contract, args.task)
        else:
            parser.error("task stage requires --task")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
