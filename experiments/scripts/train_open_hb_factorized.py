"""Fit independent hard codes for Hb clip level, amplitude and normalized shape."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from itertools import product
import json
import os
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import train_open_hb_shape as upstream
from run_dual_component_tokenizer import owner_lock
from src.foundation import hb_factorized_codec as model
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = upstream.CONFIG.with_name("open_hb_factorized_v1.yaml")
OUTPUT = upstream.OUTPUT.with_name("hb_factorized")
MODES = ("local", "whole_residual", "shape_residual", "factorized_fit_grid", "factorized_wide_grid", "exact_amplitude_diagnostic")
METRICS = ("wave_nmse", "level_nmse", "centered_nmse", "slope_mse", "normalized_shape_nmse", "amplitude_nmse")


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-HB-FACTORIZED-v1"
            or (upstream.fixed.ROOT / cfg["output"]).resolve() != OUTPUT
            or (upstream.fixed.ROOT / cfg["predecessor"]).resolve() != upstream.OUTPUT / "summary.json"
            or cfg["scope"] != "inherit_open_hb_shape_v2_public_MA_WG"
            or tuple(cfg["controls"]) != MODES or tuple(cfg["training"]["seeds"]) != upstream.SEEDS
            or cfg["training"]["max_iterations_per_book"] != 100
            or cfg["shape_components"] != dict(level=dict(vocabulary=16, bits=4, coordinates="paired_color_means"),
                                                shapes=dict(vocabulary=16, bits=4, coordinates="paired_centered_unit_rms_waveform"),
                                                amplitudes=dict(levels_per_color=4, bits_per_clip=4, percentiles=[25, 60, 85, 99.5]),
                                                division_floor_training_percentile=5, widened_top_grid_multiplier=4.0)
            or cfg["evaluation"]["fit_support_percentile"] != 99.5):
        raise ValueError("unrecognized independent Hb level, amplitude and shape contract")
    predecessor = upstream.OUTPUT / "summary.json"
    upstream.verify_completed(json.loads(predecessor.read_text()))
    return cfg, dict(config_sha256=file_sha256(CONFIG), runner_sha256=file_sha256(__file__),
                     model_source_sha256=file_sha256(model.__file__), predecessor_sha256=file_sha256(predecessor))


def fit_path(task, seed):
    return OUTPUT / "fits" / task / str(seed)


def predecessor_fits(cfg, identity, task, training, seed):
    path = upstream.checkpoint_path(task, seed)
    book = upstream.get_fits(path, upstream.provenance(cfg, identity, training[-1]))
    return book, file_sha256(path / "models.npz")


def task_identity(lineage, predecessor_checksum, panel_checksum, task, seed):
    return dict(lineage, predecessor_checkpoint_sha256=predecessor_checksum, train_wave_sha256=panel_checksum,
                task=task, seed=seed)


def read_fit(path, identity):
    receipt = json.loads((path / "done.json").read_text())
    if receipt["identity"] != identity or receipt["checkpoint_sha256"] != file_sha256(path / "arrays.npz"):
        raise ValueError(f"factorized Hb identity mismatch: {path}")
    with np.load(path / "arrays.npz", allow_pickle=False) as data:
        return model.FactorizedHBCodec(**{field.name: data[field.name] for field in fields(model.FactorizedHBCodec)})


def fit_one(cfg, lineage, parent_cfg, parent_identity, training, task, seed):
    start = time.monotonic()
    meta, values, weights, wave_signature = training
    controls, control_sha = predecessor_fits(parent_cfg, parent_identity, task, training, seed)
    identity = task_identity(lineage, control_sha, wave_signature, task, seed)
    path = fit_path(task, seed)
    with owner_lock(path):
        if (path / "done.json").exists():
            read_fit(path, identity)
            return
        structure = cfg["shape_components"]
        fit, training_log = model.FactorizedHBCodec.fit(
            values, weights, controls["shape_residual"].scale, structure["amplitudes"]["percentiles"],
            structure["division_floor_training_percentile"], structure["widened_top_grid_multiplier"], seed,
            cfg["training"]["max_iterations_per_book"])
        save_npz_atomic(path / "arrays.npz", **vars(fit))
        loss = {}
        for expanded in (False, True):
            reconstructed = fit.decode(fit.encode(values, expanded), expanded)
            loss[str(expanded)] = float(np.average(np.square((reconstructed - values) / fit.scale).mean((1, 2)), weights=weights))
        receipt = dict(identity=identity, events=len(meta), people=int(meta.subject.nunique()), clips=len(values),
                       checkpoint_sha256=file_sha256(path / "arrays.npz"), kmeans=training_log,
                       train_weighted_whole_nmse=loss, seconds=time.monotonic() - start)
        temporary = path / "done.pending"
        write_json(temporary, receipt)
        temporary.replace(path / "done.json")
        print(f"{task}/{seed}: train NMSE fit grid={loss['False']:.5f}, expanded grid={loss['True']:.5f}", flush=True)


def prepare_tasks(cfg, lineage, parent_cfg, parent_identity, training, workers):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(fit_one, cfg, lineage, parent_cfg, parent_identity, training[task], task, seed)
                for task, seed in product(upstream.DATASETS, upstream.SEEDS)]
        for job in jobs:
            job.result()
    result = {}
    for task, seed in product(upstream.DATASETS, upstream.SEEDS):
        controls, checksum = predecessor_fits(parent_cfg, parent_identity, task, training[task], seed)
        expected = task_identity(lineage, checksum, training[task][-1], task, seed)
        result[task, seed] = controls, read_fit(fit_path(task, seed), expected)
    return result


def scores(truth, prediction, scale, floor):
    result = upstream.score_shapes(truth, prediction, scale)
    _, amp, norm = model.factors(truth / scale, floor)
    _, restored_amp, restored_norm = model.factors(prediction / scale, floor)
    return {key: result[key] for key in METRICS[:4]} | dict(
        normalized_shape_nmse=np.square(restored_norm - norm).mean(1), amplitude_nmse=np.square(restored_amp - amp))


def person_support_table(meta, raw, cutoff, fields):
    region = upstream.centered_excursion(raw) > cutoff
    keys = ["task", "subject", "color", "support"]
    result = []
    for j, color in enumerate(upstream.COLORS):
        entries = meta.loc[meta.index.repeat(20), ["task", "subject"]].reset_index(drop=True)
        entries = entries.assign(color=color, support=np.where(region[:, j], "above_fit_p99_5", "within_fit_p99_5"),
                                 **{key: fields[key][:, j] for key in METRICS})
        group = entries.groupby(keys, as_index=False)
        result.append(group.size().rename(columns={"size": "clips"}).merge(group[list(METRICS)].mean(), on=keys))
    return pd.concat(result, ignore_index=True)


def reconstruct_all(old, fitted, values):
    result = {mode: old[mode].decode(old[mode].encode(values))["full"] for mode in MODES[:3]}
    ordinary, wide = fitted.encode(values, False), fitted.encode(values, True)
    np.testing.assert_array_equal(ordinary[:, [0, 3]], wide[:, [0, 3]])
    _, amplitudes, _ = model.factors(values / fitted.scale, fitted.floor)
    result |= {"factorized_fit_grid": fitted.decode(ordinary, False), "factorized_wide_grid": fitted.decode(wide, True),
               "exact_amplitude_diagnostic": fitted.reconstruct(ordinary, amplitudes)}
    return result, ordinary, wide


def render(task, meta, values, view, selected):
    import matplotlib.pyplot as plt

    time_axis = np.arange(values.shape[1]) / 10
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6), layout="constrained")
    for (name, clip), row in zip(selected.items(), axes, strict=True):
        event, site = divmod(clip, 20)
        site, segment = divmod(site, 5)
        task_event = meta.iloc[event]
        loc = upstream.fixed.expanded.CFG["sites"][task][1][site]
        for j, ax in enumerate(row):
            axis = time_axis - 5 + 6 * segment
            for waveform, label, style in ((values, "Measured", "k-"), (view["shape_residual"], "Shape-weighted 6 s + residual", "C0-"),
                                            (view["factorized_fit_grid"], "Fit amplitude range", "C1--"),
                                            (view["factorized_wide_grid"], "Expanded amplitude range", "C2-."),
                                            (view["exact_amplitude_diagnostic"], "Exact measured amplitude diagnostic", "C4:")):
                ax.plot(axis, waveform[clip, :, j], style, label=label)
            ax.set(title=f"{name} · {task_event.subject} · {loc} · {upstream.COLORS[j]}",
                   xlabel="Seconds from native event onset", ylabel=upstream.DISPLAY_UNITS[upstream.UNITS[task]])
            ax.grid(alpha=0.16)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="outside lower center", frameon=False, fontsize=9)
    fig.suptitle(f"{task.replace('_', ' ').title()} · independent amplitude codes\nPanel-specific scales")
    fig.savefig(OUTPUT / f"{task}_waveforms.png", dpi=220)
    plt.close(fig)


def assess_task(cfg, task, training, held, models):
    meta, values, _, signature = held
    cutoff = np.percentile(upstream.centered_excursion(training[1]), cfg["evaluation"]["fit_support_percentile"], axis=0)
    people, by_support, series, arrays = [], [], [], {}
    for seed in upstream.SEEDS:
        old, fitted = models[task, seed]
        view, fit_ids, wide_ids = reconstruct_all(old, fitted, values)
        arrays[f"codes_fit_{seed}"], arrays[f"codes_wide_{seed}"] = fit_ids, wide_ids
        for mode, estimate in view.items():
            scored = scores(values, estimate, fitted.scale, fitted.floor)
            native = upstream.score_shapes(values, estimate, fitted.scale)
            main = upstream.person_metrics(meta, native).assign(mode=mode, seed=seed)
            people.append(main)
            by_support.append(person_support_table(meta, values, cutoff, scored).assign(mode=mode, seed=seed))
        carrier = fit_ids[:, 3].reshape(len(meta), 4, 5)
        training_carrier = fitted.encode(training[1], False)[:, 3].reshape(len(training[0]), 4, 5)
        natural, permuted = upstream.transition_measure(training_carrier, carrier, 16, upstream.config()["evaluation"])
        series.append(meta[["task", "subject"]].assign(natural_bits=natural, permuted_bits=permuted)
                      .groupby(["task", "subject"], as_index=False).mean().assign(seed=seed))
        if seed == upstream.SEEDS[0]:
            selected = {"seeded typical": int(np.random.default_rng(673).integers(len(values))),
                        "largest measured HbR excursion": int(np.argmax(upstream.centered_excursion(values)[:, 1]))}
            render(task, meta, values, view, selected)
            sampled = []
            for name, clip in selected.items():
                event, within = divmod(clip, 20)
                site, segment = divmod(within, 5)
                sampled.append(dict(case=name, id=meta.id.iloc[event], subject=meta.subject.iloc[event],
                                    record=meta.record.iloc[event], site=upstream.fixed.expanded.CFG["sites"][task][1][site],
                                    clip=clip, segment=segment))
            pd.DataFrame(sampled).to_csv(OUTPUT / f"{task}_cases.csv", index=False)
    save_npz_atomic(OUTPUT / f"{task}_ids.npz", events=meta.id.to_numpy(dtype=str), **arrays)
    return pd.concat(people), pd.concat(by_support), pd.concat(series), dict(
        events=len(meta), people=int(meta.subject.nunique()), wave_sha256=signature, fit_rms_cutoff=cutoff.tolist())


def paired_support(scores):
    people = scores.groupby(["task", "subject", "color", "support", "mode"], as_index=False)[list(METRICS)].mean()
    pivot = people.pivot(index=["task", "subject", "color", "support"], columns="mode", values=list(METRICS))
    rows = []
    pairs = (("factorized_fit_grid", "factorized_wide_grid"), ("shape_residual", "factorized_wide_grid"),
             ("factorized_wide_grid", "exact_amplitude_diagnostic"))
    for ref, pred in pairs:
        for metric in METRICS:
            column_a, column_b = pivot[metric, ref], pivot[metric, pred]
            part = pd.DataFrame({"reference_mean": column_a, "candidate_mean": column_b,
                                 "improvement": column_a - column_b, "positive": column_a > column_b}).reset_index()
            for (task, color, support), frame in part.groupby(["task", "color", "support"]):
                rows.append(dict(task=task, color=color, support=support, reference=ref, candidate=pred, metric=metric,
                                 people=len(frame), reference_mean=frame.reference_mean.mean(),
                                 candidate_mean=frame.candidate_mean.mean(), mean_improvement=frame.improvement.mean(),
                                 positive_people=int(frame.positive.sum())))
    return pd.DataFrame(rows)


def run(workers):
    os.environ.setdefault("MPLBACKEND", "Agg")
    with owner_lock(OUTPUT, "controller"), threadpool_limits(limits=1):
        start = time.monotonic()
        cfg, lineage = contract()
        destination = OUTPUT / "summary.json"
        if destination.exists():
            saved = json.loads(destination.read_text())
            if saved["identity"] != lineage or any(file_sha256(OUTPUT / p) != dig for p, dig in saved["files"].items()):
                raise ValueError("factorized Hb experiment evidence changed")
            return
        parent_cfg, parent_identity, training = upstream.read_panel("train")
        models = prepare_tasks(cfg, lineage, parent_cfg, parent_identity, training, workers)
        _, panel_identity, development = upstream.read_panel("validation")
        if panel_identity != parent_identity:
            raise ValueError("experiment partitions do not use the same source identity")
        result = {task: assess_task(cfg, task, training[task], development[task], models) for task in upstream.DATASETS}
        people, support, ordering = [pd.concat(parts, ignore_index=True) for parts in list(zip(*result.values()))[:3]]
        contrasts = paired_support(support)
        file_tables = {"people.csv": people, "support.csv": support, "support_contrasts.csv": contrasts, "ordering.csv": ordering}
        for name, table in file_tables.items():
            table.to_csv(OUTPUT / name, index=False)
        extra = [f"{task}_{kind}" for task, kind in product(upstream.DATASETS, ("cases.csv", "ids.npz", "waveforms.png"))]
        receipts = [str((fit_path(task, seed) / "done.json").relative_to(OUTPUT)) for task, seed in product(upstream.DATASETS, upstream.SEEDS)]
        files = {name: file_sha256(OUTPUT / name) for name in [*file_tables, *extra, *receipts]}
        means = people.groupby(["task", "color", "mode"], as_index=False)[list(upstream.METRICS)].mean()
        temporary = destination.with_suffix(".pending")
        write_json(temporary, dict(status="completed", experiment=cfg["experiment_id"], identity=lineage,
                                   scope=parent_cfg["scope"], files=files, fixed_bits_per_clip=12,
                                   development_support={task: output[-1] for task, output in result.items()},
                                   training_support={task: dict(events=len(part[0]), people=part[0].subject.nunique())
                                                     for task, part in training.items()},
                                   equal_person_means=means.to_dict("records"),
                                   support_contrasts=contrasts[contrasts.metric.eq("centered_nmse")].to_dict("records"),
                                   seconds=time.monotonic() - start))
        temporary.replace(destination)
        print(f"completed {cfg['experiment_id']} in {time.monotonic() - start:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    run(parser.parse_args().workers)
