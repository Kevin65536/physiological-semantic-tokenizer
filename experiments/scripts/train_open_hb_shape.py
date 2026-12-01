"""Fit and audit matched-rate Hb trajectory codecs on the verified public panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import yaml

import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import owner_lock
from src.foundation import hb_trajectory_codec as codec
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = fixed.BASE_CONFIG.with_name("open_hb_shape_v2.yaml")
OUTPUT = fixed.ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v4/hb_shape_v2"
DATASETS = {"mental_arithmetic": "eeg_fnirs_single_trial", "wg": "simultaneous_eeg_nirs"}
UNITS = {"mental_arithmetic": "relative_Hb_repo_approximation", "wg": "uM"}
DISPLAY_UNITS = {"relative_Hb_repo_approximation": "relative Hb", "uM": "µM"}
SPLITS = ("train", "validation")
SEEDS = (1301, 1327, 1361)
METRICS = ("wave_nmse", "level_nmse", "centered_nmse", "slope_mse", "step_mse", "boundary_step_mse", "native_rmse")
COLORS = ("HbO", "HbR")


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-HB-SHAPE-v2" or cfg["research_version"] != "TK-OPEN-RESEARCH-v4"
            or (fixed.ROOT / cfg["predecessor"]).resolve() != OUTPUT.with_name("hb_shape") / "summary.json"
            or CONFIG.with_name(cfg["panel_contract"]) != fixed.BASE_CONFIG
            or (fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or cfg["scope"] != dict(tasks=DATASETS, splits=list(SPLITS), test="forbidden", protected="forbidden",
                                    intent="exploratory_reused_development")
            or cfg["coordinates"] != dict(window=[-5, 25], rate_hz=10, colors=list(COLORS),
                                          sites="frozen_native_four_per_task",
                                          units=UNITS,
                                          restore_panel_coordinate="multiply_Hb_by_saved_site_scale_divided_by_frozen_task_gain",
                                          fit_standardization="task_and_color_weighted_training_mean_and_SD")
            or cfg["arms"] != {mode: dict(coarse=0 if mode == "local" else 64,
                                         local=16 if mode == "local" else 4, clip_bits=codec.CLIP_BITS)
                               for mode in codec.MODES}
            or tuple(cfg["training"]["seeds"]) != SEEDS
            or cfg["training"]["max_iterations_per_book"] != 100
            or cfg["training"]["extra_coarse_centered_loss_weight"] != 3.0):
        raise ValueError("expected the registered public Hb shape comparison and fixed training budget")
    return cfg


def panel_scope(ledger, population, split):
    if split not in SPLITS:
        raise ValueError("only the registered public training and validation partitions are eligible")
    if not population["split"].isin(SPLITS).all() or population.groupby(["dataset", "subject"]).split.nunique().max() != 1:
        raise ValueError("the source population includes an unrecognized or overlapping split")
    if ledger.id.duplicated().any() or any(set(ledger.loc[ledger.task.eq(task), "dataset"]) != {dataset}
                                         for task, dataset in DATASETS.items()):
        raise ValueError("task/dataset lineage differs from the registered MA/WG panel")


def read_panel(split):
    cfg = config()
    fixed.validate()
    if split not in SPLITS:
        raise ValueError("unknown Hb panel split")
    identity = fixed.panel_identity()
    receipt = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    population = fixed.ledger()
    meta = population.loc[population.split.eq(split)].reset_index(drop=True)
    ledger = meta.loc[meta.task.isin(DATASETS)].reset_index(drop=True)
    panel_scope(ledger, population, split)
    if (receipt["status"] != "completed" or receipt["identity"] != identity
            or receipt["splits"][split]["rows"] != len(meta)
            or set(receipt["gains"]) != set(fixed.TASKS)):
        raise ValueError("unexpected fixed four-site panel identity")
    source = fixed.native.Panel(split, receipt["gains"])
    for task, unit in UNITS.items():
        task_ids = source.meta.index[source.meta.task.eq(task)]
        keys = {source.reader.samples[source.index[i]]["join_key"] for i in task_ids}
        coordinates = {source.reader.records[key].manifest["measurement"]["fnirs_preprocessing_state"]["canonical_unit"]
                       for key in keys}
        if coordinates != {unit}:
            raise ValueError(f"unexpected recorded Hb unit for {task}: {coordinates}")
    rows = np.flatnonzero(meta.task.isin(DATASETS))
    with np.load(fixed.PANEL_DIR / f"{split}.npz", allow_pickle=False) as source:
        np.testing.assert_array_equal(source["events"], meta.id)
        scales = source["scale"][rows, 1]
        waves = source["hb"][rows]
    gains = np.asarray([receipt["gains"][task] for task in ledger.task], dtype=waves.dtype)
    if (waves.shape != (len(rows), 4, 15, 40) or scales.shape != (len(rows), 4)
            or not (np.isfinite(scales) & (scales > 0)).all() or not (np.isfinite(gains) & (gains > 0)).all()
            or not np.isfinite(waves).all()):
        raise ValueError("invalid native four-site Hb waveforms or scalings")
    native = waves * (scales / gains[:, None])[:, :, None, None]
    panels = {}
    for task in DATASETS:
        part = np.flatnonzero(ledger.task.eq(task))
        task_wave = native[part].reshape(-1, codec.SAMPLES, codec.COLORS)
        task_meta = ledger.iloc[part].reset_index(drop=True)
        weights = (1.0 / task_meta.groupby("subject").id.transform("size").to_numpy()).repeat(20)
        signature = sha256(memoryview(np.ascontiguousarray(task_wave)).cast("B")).hexdigest()
        panels[task] = task_meta, task_wave, weights, signature
    return cfg, identity, panels


def checkpoint_path(task, seed):
    return OUTPUT / "fits" / task / str(seed)


def provenance(cfg, panel_identity, wave_signature):
    return dict(experiment=cfg["experiment_id"], panel=panel_identity, wave_sha256=wave_signature,
                config_sha256=file_sha256(CONFIG), codec_sha256=file_sha256(codec.__file__),
                runner_sha256=file_sha256(__file__))


def get_fits(path, expected):
    receipt = json.loads((path / "done.json").read_text())
    if (receipt["identity"] != expected or receipt["status"] != "completed"
            or receipt["checkpoint_sha256"] != file_sha256(path / "models.npz")):
        raise ValueError(f"Hb trajectory checkpoint changed: {path}")
    with np.load(path / "models.npz", allow_pickle=False) as stored:
        return {mode: codec.HBCodec(mode, *[stored[f"{mode}_{field}"] for field in
                                           ("location", "scale", "coarse", "local", "shape_weight")])
                for mode in codec.MODES}


def fit_task(cfg, panel_identity, task, panel, seed):
    meta, values, weights, wave_signature = panel
    identity = provenance(cfg, panel_identity, wave_signature)
    path = checkpoint_path(task, seed)
    with owner_lock(path):
        if (path / "done.json").exists():
            get_fits(path, identity)
            return
        start = time.monotonic()
        arrays, optimization = {}, {}
        for mode in codec.MODES:
            mode_start = time.monotonic()
            model, log = codec.HBCodec.fit(values, weights, mode, seed, cfg["training"]["max_iterations_per_book"],
                                          cfg["training"]["extra_coarse_centered_loss_weight"])
            ids = model.encode(values)
            train_loss = np.average(np.square((model.decode(ids)["full"] - values) / model.scale).mean((1, 2)),
                                    weights=weights)
            optimization[mode] = dict(books=log, shape=dict(coarse=list(model.coarse.shape), local=list(model.local.shape)),
                                      learned_parameters=model.coarse.size + model.local.size,
                                      weighted_train_nmse=float(train_loss), elapsed_s=time.monotonic() - mode_start)
            for field in ("location", "scale", "coarse", "local", "shape_weight"):
                arrays[f"{mode}_{field}"] = getattr(model, field)
            print(f"{task}/{seed}/{mode}: train NMSE={train_loss:.5f} in {optimization[mode]['elapsed_s']:.2f}s", flush=True)
        save_npz_atomic(path / "models.npz", **arrays)
        write_json(path / "done.json", dict(status="completed", identity=identity, task=task, seed=seed,
                                            people=meta.subject.nunique(), events=len(meta), clips=len(values),
                                            elapsed_s=time.monotonic() - start, optimization=optimization,
                                            checkpoint_sha256=file_sha256(path / "models.npz")))


def fit(workers):
    cfg, identity, panels = read_panel("train")
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fit_task, cfg, identity, task, panels[task], seed) for task, seed in product(DATASETS, SEEDS)]
        for job in jobs:
            job.result()


def score_shapes(values, prediction, scale):
    error = (prediction - values) / scale
    difference = np.diff(error, axis=1) * 10
    unstretched = np.arange(codec.SAMPLES) / 10
    centered = unstretched - unstretched.mean()
    slope_error = centered @ error / (centered @ centered)
    offset = error.mean(1, keepdims=True)
    return dict(wave_nmse=np.square(error).mean(1), level_nmse=np.square(offset[:, 0]),
                centered_nmse=np.square(error - offset).mean(1),
                slope_mse=np.square(slope_error), step_mse=np.square(difference).mean(1),
                boundary_step_mse=np.square(difference[:, [19, 39]]).mean(1),
                native_mse=np.square(prediction - values).mean(1))


def person_metrics(meta, scores):
    frame = [meta[["dataset", "task", "subject"]].assign(color=color, **{
        name: value[:, j].reshape(-1, 20).mean(1) for name, value in scores.items()})
        for j, color in enumerate(COLORS)]
    people = pd.concat(frame).groupby(["dataset", "task", "subject", "color"], as_index=False).mean()
    return people.assign(native_rmse=np.sqrt(people.pop("native_mse")))


def transition_measure(train, held, vocabulary, cfg):
    train = train.astype(np.int32, copy=False)
    prior_count = cfg["ordering_backoff_count"]
    rng = np.random.default_rng(cfg["case_seed"])
    phase = np.arange(held.shape[-1] - 1)
    counts = np.stack([np.bincount((vocabulary * train[..., i] + train[..., i + 1]).ravel(),
                                  minlength=vocabulary ** 2).reshape(vocabulary, vocabulary) for i in phase])
    phase_probability = (counts.sum(1) + 0.5) / (counts.sum((1, 2))[:, None] + 0.5 * vocabulary)
    ordered_probability = ((counts + prior_count * phase_probability[:, None]) /
                           (counts.sum(-1, keepdims=True) + prior_count))

    def effect(ids):
        ordered = ordered_probability[phase, ids[..., :-1], ids[..., 1:]]
        independent = phase_probability[phase, ids[..., 1:]]
        return np.log2(ordered / independent).mean((1, 2))

    alternatives = []
    for _ in range(cfg["ordering_permutations"]):
        order = rng.random(held.shape).argsort(-1)
        alternatives.append(effect(np.take_along_axis(held, order, axis=-1)))
    return effect(held), np.mean(alternatives, axis=0)


def family_agreement(reference, candidate, reference_ids, candidate_ids):
    a, b = reference.prototypes() / reference.scale, candidate.prototypes() / reference.scale
    distances = cdist(a.reshape(len(a), -1), b.reshape(len(b), -1), metric="sqeuclidean") / (a.shape[1] * a.shape[2])
    order_a, order_b = linear_sum_assignment(distances)
    b_to_a = np.empty(len(b), dtype=int)
    b_to_a[order_b] = order_a
    return (reference_ids == b_to_a[candidate_ids]).mean((1, 2)), distances[order_a, order_b], b_to_a


def usage(ids, size):
    counts = np.bincount(ids.ravel(), minlength=size)
    probability = counts[counts > 0] / counts.sum()
    return dict(active=int((counts > 0).sum()), vocabulary=size, entropy_bits=float(-np.dot(probability, np.log2(probability))))


def compare_people(people, cfg):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    averaged = people.groupby(["task", "subject", "color", "mode", "part"], as_index=False)[list(METRICS)].mean()
    contrasts = []
    for (task, color), frame in averaged.groupby(["task", "color"]):
        indexed = frame.pivot(index="subject", columns=["mode", "part"], values=list(METRICS))
        num = len(indexed)
        sample = rng.integers(num, size=(cfg["bootstrap_draws"], num))
        pairs = (("local", "full", "affine_residual", "full"), ("local", "full", "whole_residual", "full"),
                 ("local", "full", "shape_residual", "full"), ("whole_residual", "full", "shape_residual", "full"),
                 ("whole_residual", "full", "affine_residual", "full"),
                 ("affine_residual", "coarse", "affine_residual", "full"),
                 ("affine_residual", "residual", "affine_residual", "full"),
                 ("shape_residual", "coarse", "shape_residual", "full"),
                 ("shape_residual", "residual", "shape_residual", "full"))
        for ref, ref_part, target, target_part in pairs:
            for metric in METRICS:
                base = indexed[metric, ref, ref_part].to_numpy()
                candidate = indexed[metric, target, target_part].to_numpy()
                delta = base - candidate
                low, high = np.quantile(delta[sample].mean(1), [0.025, 0.975])
                contrasts.append(dict(task=task, color=color, reference=f"{ref}/{ref_part}",
                                      candidate=f"{target}/{target_part}", metric=metric, people=num,
                                      reference_mean=base.mean(), candidate_mean=candidate.mean(),
                                      mean_improvement=delta.mean(), low=low, high=high, positive=int((delta > 0).sum())))
    return pd.DataFrame(contrasts)


def sample_cases(meta, values, views, cases_seed):
    baseline = np.square(views["local"] - values).mean((1, 2))
    selected = dict(fixed=0, random=int(np.random.default_rng(cases_seed).integers(len(values))),
                    difficult=int(np.argmax(baseline)))
    rows = []
    for name, clip in selected.items():
        e, within = divmod(clip, 20)
        s, token = divmod(within, 5)
        row = dict(case=name, clip=clip, panel_site=s, site=fixed.expanded.CFG["sites"][meta.task.iloc[e]][1][s],
                   segment=token, seconds_from_onset=-5 + 6 * token)
        row.update(meta.loc[e, ["id", "subject", "dataset", "task", "record", "condition", "event"]].to_dict())
        rows.append(row)
    return rows


def render_examples(task, cases, values, views, units):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 2, figsize=(11, 7), layout="constrained", sharex=False)
    time = np.arange(codec.SAMPLES) / 10
    for i, case in enumerate(cases):
        for j, color in enumerate(COLORS):
            ax = axes[i, j]
            ax.set_title(f"{case['case']} · {case['subject']} · {case['site']} · {color}", loc="left")
            clip = case["clip"]
            x = time + case["seconds_from_onset"]
            ax.plot(x, values[clip, :, j], color="#151515", label="Measured", linewidth=2)
            for key, label, c, style in (("local", "Local 2 s", "#D16028", "--"),
                                          ("whole_residual", "Whole 6 s + residual", "#2E5197", "-"),
                                          ("affine_residual", "Affine 6 s + residual", "#18856C", "-"),
                                          ("shape_residual", "Shape-weighted 6 s + residual", "#6346A3", ":")):
                ax.plot(x, views[key][clip, :, j], color=c, linestyle=style, label=label)
            ax.set(xlabel="Seconds from native event onset", ylabel=DISPLAY_UNITS[units])
            ax.axvline(x[20], color=".82", linewidth=0.8)
            ax.axvline(x[40], color=".82", linewidth=0.8)
            ax.grid(alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    figure.suptitle(f"{task.replace('_', ' ').title()} · paired-color Hb trajectories · seed {SEEDS[0]}\n"
                    "Panel-specific scales · vertical lines mark local 2 s boundaries")
    figure.savefig(OUTPUT / f"{task}_waveforms.png", dpi=220)
    plt.close(figure)


def render_families(task, values, held_ids, model, units):
    import matplotlib.pyplot as plt

    prototypes = model.prototypes()
    counts = np.bincount(held_ids, minlength=len(prototypes))
    selected = np.argsort(-counts, kind="stable")[:8]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.5), layout="constrained")
    time = np.arange(codec.SAMPLES) / 10
    for axis, code in zip(axes.ravel(), selected, strict=True):
        mask = held_ids == code
        member = values[mask]
        for j, (color, shade) in enumerate(zip(COLORS, ("#BE552D", "#205F9C"), strict=True)):
            if len(member):
                lo, center, hi = np.quantile(member[:, :, j], [0.25, 0.5, 0.75], axis=0)
                axis.fill_between(time, lo, hi, color=shade, alpha=0.11)
                axis.plot(time, center, color=shade, alpha=0.8, label=f"{color} held median")
            axis.plot(time, prototypes[code, :, j], linestyle="--", color=shade, label=f"{color} fit prototype")
        axis.set(title=f"Code {code} · {len(member)} held clips", xlabel="Seconds in clip", ylabel=DISPLAY_UNITS[units])
        axis.grid(alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    fig.suptitle(f"{task.replace('_', ' ').title()} · shape-weighted codes and held trajectories · seed {SEEDS[0]}\n"
                 "Panel-specific scales · bands show the 25th–75th percentiles across held clips")
    fig.savefig(OUTPUT / f"{task}_families.png", dpi=220)
    plt.close(fig)


def centered_excursion(values):
    return np.sqrt(np.square(values - values.mean(1, keepdims=True)).mean(1))


def report_excursions(meta, errors, high_excursion, cutoff):
    rows = []
    for subject, events in meta.groupby("subject", sort=True):
        ix = np.ravel_multi_index((events.index.to_numpy()[:, None], np.arange(20)[None, :]), (len(meta), 20)).ravel()
        for j, color in enumerate(COLORS):
            score = errors[ix, j]
            tail = high_excursion[ix, j]
            shared = score.sum()
            rows.append(dict(subject=subject, color=color, training_cutoff=float(cutoff[j]), clips=len(ix),
                             above_cutoff=int(tail.sum()), centered_mse_in_tail=float(score[tail].sum()),
                             centered_mse_total=float(shared), tail_error_fraction=float(score[tail].sum() / shared)
                             if shared else 0.0))
    return pd.DataFrame(rows)


def render_people(people):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), layout="constrained")
    reduced = people[people.part.eq("full")].groupby(["task", "subject", "color", "mode"], as_index=False).mean(numeric_only=True)
    for (task, color), ax in zip(product(DATASETS, COLORS), axes.ravel(), strict=True):
        part = reduced[reduced.task.eq(task) & reduced.color.eq(color)]
        table = part.pivot(index="subject", columns="mode", values="centered_nmse")
        marked = table.rename(columns={"local": "Local 2 s", "affine_residual": "Affine 6 s",
                                       "whole_residual": "Whole 6 s", "shape_residual": "Shape-weighted 6 s"})
        marked = marked[["Local 2 s", "Affine 6 s", "Whole 6 s", "Shape-weighted 6 s"]]
        for subject, values in marked.iterrows():
            ax.plot(marked.columns, values.to_numpy(), marker="o", label=subject, linewidth=1.5)
        ax.set(title=f"{task.replace('_', ' ').title()} · {color}", ylabel="Centered MSE / training variance")
        ax.legend(frameon=False, fontsize=8, ncols=2)
        ax.grid(axis="y", alpha=0.17)
    fig.savefig(OUTPUT / "centered_by_person.png", dpi=220)
    plt.close(fig)


def evaluate_task(cfg, identity, development_identity, task, training, development):
    _, train, _, train_signature = training
    meta, values, _, development_signature = development
    if identity != development_identity:
        raise ValueError("public panel switched between training and development")
    known = provenance(cfg, identity, train_signature)
    design = cfg["evaluation"]
    source = {seed: get_fits(checkpoint_path(task, seed), known) for seed in SEEDS}
    cutoff = np.percentile(centered_excursion(train), design["training_shape_excursion_percentile"], axis=0)
    high_excursion = centered_excursion(values) > cutoff
    order, usage_rows, people, family_rows, excursions, arrays, coordinates = [], [], [], [], [], {}, {}
    methods = {}
    carriers = {}
    for seed, mode in product(SEEDS, codec.MODES):
        model = source[seed][mode]
        train_ids = model.encode(train)
        ids = model.encode(values)
        estimates = model.decode(ids)
        arrays[f"{mode}_{seed}"] = ids
        coordinates[f"{mode}_{seed}"] = dict(location=model.location.tolist(), scale=model.scale.tolist())
        for part, predicted in estimates.items():
            part_scores = score_shapes(values, predicted, model.scale)
            people.append(person_metrics(meta, part_scores).assign(seed=seed, mode=mode, part=part))
            if part == "full":
                tail = report_excursions(meta, part_scores["centered_nmse"], high_excursion, cutoff)
                excursions.append(tail.assign(task=task, seed=seed, mode=mode))
        carrier_train, k = model.carrier(train_ids, len(train) // 20, 4)
        carrier, _ = model.carrier(ids, len(meta), 4)
        carriers[seed, mode] = carrier
        natural, permuted = transition_measure(carrier_train, carrier, k, design)
        order.append(meta[["task", "subject"]].assign(natural_bits=natural, permuted_bits=permuted)
                     .groupby(["task", "subject"], as_index=False).mean().assign(seed=seed, mode=mode,
                                                                                slots=carrier.shape[-1]))
        usage_rows.append(dict(task=task, seed=seed, mode=mode, book="carrier", **usage(carrier, k)))
        if mode != "local":
            usage_rows.append(dict(task=task, seed=seed, mode=mode, book="residual", **usage(ids[:, 1:], len(model.local))))
        if seed == SEEDS[0]:
            methods[mode] = estimates["full"]
    for mode in codec.MODES:
        for first, second in combinations(SEEDS, 2):
            left, right = carriers[first, mode], carriers[second, mode]
            agreement, distances, mapping = family_agreement(source[first][mode], source[second][mode], left, right)
            left_mean = np.bincount(left.ravel(), minlength=len(mapping)) / left.size
            right_mean = np.bincount(mapping[right].ravel(), minlength=len(mapping)) / right.size
            chance = left_mean @ right_mean
            family_rows.append(meta[["task", "subject"]].assign(agreement=agreement)
                               .groupby(["task", "subject"], as_index=False).mean()
                               .assign(mode=mode, first_seed=first, second_seed=second, marginal_chance=chance,
                                       matched_prototype_distance=distances.mean()))
            arrays[f"match_into_{mode}_{first}_from_{second}"] = mapping
    units = cfg["coordinates"]["units"][task]
    cases = sample_cases(meta, values, methods, design["case_seed"])
    shape = source[SEEDS[0]]["shape_residual"]
    render_examples(task, cases, values, methods, units)
    render_families(task, values, carriers[SEEDS[0], "shape_residual"].ravel(), shape, units)
    save_npz_atomic(OUTPUT / f"{task}_replay.npz", events=meta.id.to_numpy(dtype=str), **arrays)
    meta.to_csv(OUTPUT / f"{task}_events.csv", index=False)
    pd.DataFrame(cases).to_csv(OUTPUT / f"{task}_cases.csv", index=False)
    details = dict(training_events=len(train) // 20, training_people=training[0].subject.nunique(),
                   development_events=len(meta), development_people=meta.subject.nunique(),
                   development_wave_sha256=development_signature, training_coordinates=coordinates,
                   training_provenance=known)
    return pd.concat(people), pd.concat(order), pd.DataFrame(usage_rows), pd.concat(family_rows), pd.concat(excursions), details


def verify_completed(summary):
    expected = (file_sha256(CONFIG), file_sha256(codec.__file__), file_sha256(__file__))
    if (summary["status"] != "completed" or tuple(summary["identities"]) != expected
            or any(file_sha256(OUTPUT / name) != digest for name, digest in summary["files"].items())):
        raise ValueError("completed Hb trajectory evidence differs from its saved provenance")


def evaluate():
    with owner_lock(OUTPUT, "evaluation"), threadpool_limits(limits=1):
        summary_path = OUTPUT / "summary.json"
        if summary_path.exists():
            verify_completed(json.loads(summary_path.read_text()))
            return
        start = time.monotonic()
        cfg, identity, training = read_panel("train")
        for task, seed in product(DATASETS, SEEDS):
            get_fits(checkpoint_path(task, seed), provenance(cfg, identity, training[task][-1]))
        _, development_identity, development = read_panel("validation")
        result = {task: evaluate_task(cfg, identity, development_identity, task, training[task], development[task])
                  for task in DATASETS}
        people, ordering, coverage, family, excursion = [pd.concat(items, ignore_index=True)
                                                          for items in list(zip(*result.values()))[:5]]
        contrasts = compare_people(people, cfg["evaluation"])
        tables = {"people.csv": people, "ordering.csv": ordering, "coverage.csv": coverage,
                  "families.csv": family, "contrasts.csv": contrasts, "excursions.csv": excursion}
        for file, table in tables.items():
            table.to_csv(OUTPUT / file, index=False)
        sample_files = [f"{task}_{suffix}" for task, suffix in product(
            DATASETS, ("events.csv", "cases.csv", "replay.npz", "waveforms.png", "families.png"))]
        render_people(people)
        files = {file: file_sha256(OUTPUT / file) for file in [*tables, *sample_files, "centered_by_person.png"]}
        receipts = {f"{task}/{seed}": file_sha256(checkpoint_path(task, seed) / "done.json")
                    for task, seed in product(DATASETS, SEEDS)}
        stats = ordering.assign(natural_minus_permuted_bits=ordering.natural_bits - ordering.permuted_bits)
        order_mean = stats.groupby(["task", "mode"], as_index=False)[["natural_bits", "permuted_bits",
                                                                    "natural_minus_permuted_bits"]].mean()
        match = family.groupby(["task", "mode"], as_index=False)[["agreement", "marginal_chance",
                                                               "matched_prototype_distance"]].mean()
        result_summary = dict(status="completed", experiment=cfg["experiment_id"], scope=cfg["scope"],
                              identities=[file_sha256(CONFIG), file_sha256(codec.__file__), file_sha256(__file__)],
                              predecessor_sha256=file_sha256(fixed.ROOT / cfg["predecessor"]),
                              canonical_units=cfg["coordinates"]["units"],
                              fixed_rate_bits_per_second=codec.CLIP_BITS / 6,
                              contrasts=contrasts[contrasts.metric.isin(cfg["evaluation"]["primary"])].to_dict("records"),
                              ordering=order_mean.to_dict("records"), seed_agreement=match.to_dict("records"),
                              coverage={task: task_followup[-1] for task, task_followup in result.items()},
                              files=files, training_receipts=receipts, elapsed_s=time.monotonic() - start)
        temporary = summary_path.with_suffix(".pending")
        write_json(temporary, result_summary)
        temporary.replace(summary_path)
        print(f"completed {cfg['experiment_id']} in {result_summary['elapsed_s']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.stage == "fit":
        fit(args.workers)
    else:
        evaluate()


if __name__ == "__main__":
    main()
