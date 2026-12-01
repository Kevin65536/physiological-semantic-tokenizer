"""Replay frozen six-second Hb dictionaries on other verified public tasks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import train_open_hb_shape as shape
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


fixed, codec = shape.fixed, shape.codec
CONFIG = shape.CONFIG.with_name("open_codec_transfer_v1.yaml")
OUT = shape.OUTPUT.with_name("codec_transfer")
SCOPE = dict(splits=list(shape.SPLITS), test="forbidden", protected="forbidden", fits="frozen_source_task_only",
             intent="exploratory_new_task_prior_public_panel")
TARGETS = {
    "motor_imagery": dict(source="mental_arithmetic", dataset="eeg_fnirs_single_trial",
                          sites=["AF3Fp1", "AF4Fp2", "FC3C3", "FC4C4"], units="relative_Hb_repo_approximation"),
    "nback": dict(source="wg", dataset="simultaneous_eeg_nirs", sites=["AFF3h", "AFF4h"], units="uM"),
}
EVENT_FIELDS = ["id", "dataset", "task", "subject", "record", "condition", "event", "eeg_start", "hb_start", "split"]
METRICS = shape.METRICS
PAIRS = (("local", "whole_residual"), ("local", "affine_residual"), ("local", "shape_residual"),
         ("whole_residual", "shape_residual"), ("continuous", "shape_residual"))


def validate(cfg):
    if (cfg["experiment_id"] != "TK-OPEN-CODEC-TRANSFER-v1"
            or cfg["research_version"] != "TK-OPEN-RESEARCH-v4"
            or CONFIG.with_name(cfg["parent"]) != shape.CONFIG or CONFIG.with_name(cfg["panel"]) != fixed.BASE_CONFIG
            or fixed.ROOT / cfg["output"] != OUT or cfg["scope"] != SCOPE or cfg["transfers"] != TARGETS
            or tuple(cfg["seeds"]) != shape.SEEDS or tuple(cfg["arms"]) != (*codec.MODES, "continuous")
            or cfg["coordinates"] != dict(event_window_s=[-5, 25], sample_rate_hz=10, colors=list(shape.COLORS),
                                          clip_seconds=6)):
        raise ValueError("unexpected fixed public codec transfer scope")
    for task, item in TARGETS.items():
        source, target = (fixed.expanded.CFG["sites"][name][1] for name in (item["source"], task))
        if (item["sites"] != [site for site in source if site in target]
                or shape.UNITS[item["source"]] != item["units"]
                or fixed.expanded.task_dataset(task) != item["dataset"]):
            raise ValueError("transfer would compare different native sites or units")


def overlap(target, source_fit, source_dev, old_ids):
    scoped = target[EVENT_FIELDS].copy()
    keys = ["dataset", "subject", "record"]
    records = set(target[keys].itertuples(index=False, name=None))
    for role, source in (("source_fit", source_fit), ("source_development", source_dev)):
        signatures = set(source[keys].itertuples(index=False, name=None))
        scoped[f"{role}_person"] = scoped.subject.isin(source.subject)
        scoped[f"{role}_record"] = [identity in signatures for identity in scoped[keys].itertuples(index=False, name=None)]
        if signatures & records or set(target.id) & set(source.id):
            raise ValueError("a transfer target overlaps the source task record or event")
    scoped["prior_target_screen_event"] = scoped.id.isin(old_ids)
    hold = scoped.split.eq("validation")
    if scoped.loc[hold, "source_fit_person"].any() or not scoped.loc[hold, "prior_target_screen_event"].all():
        raise ValueError("transfer validation lineage changed")
    return scoped


def verify_target_metadata(split, ledger, gains):
    panel = fixed.native.Panel(split, gains)
    pd.testing.assert_series_equal(panel.meta.id, ledger.id)
    record_provenance = {}
    for task, item in TARGETS.items():
        indices = ledger.index[ledger.task.eq(task)]
        if len(indices) == 0 or set(ledger.loc[indices, "dataset"]) != {item["dataset"]}:
            raise ValueError("missing registered transfer task")
        keys = {panel.reader.samples[panel.index[i]]["join_key"] for i in indices}
        for key in sorted(keys):
            record = panel.reader.records[key]
            measurement = record.manifest["measurement"]
            names = measurement["fnirs_channel_names"]
            expected = [f"{name}_{color}" for name, color in product(item["sites"], shape.COLORS)]
            unit = measurement["fnirs_preprocessing_state"]["canonical_unit"]
            if unit != item["units"] or any(names.count(name) != 1 for name in expected):
                raise ValueError(f"wrong native Hb unit or channel identity in {key}")
            record_provenance[key] = dict(unit=unit, channels=expected, source_files=record.manifest["source_files"])
    return record_provenance


def restore_panel(wave, scales, gain, event_count, n_sites):
    if (wave.shape != (event_count, n_sites, 15, 40) or scales.shape != (event_count, n_sites)
            or not np.isfinite(wave).all() or not (np.isfinite(scales) & (scales > 0)).all()
            or not np.isfinite(gain) or gain <= 0):
        raise ValueError("unexpected verified Hb measurement shape or restoration scales")
    return (wave * (scales / np.asarray(gain, dtype=wave.dtype))[:, :, None, None]).reshape(
        event_count, n_sites, 5, codec.SAMPLES, codec.COLORS
    )


def read_target(split, ledger, receipt):
    if split not in shape.SPLITS or receipt["splits"][split]["rows"] != len(ledger):
        raise ValueError("target split differs from the verified fixed panel")
    lineage = verify_target_metadata(split, ledger, receipt["gains"])
    path = fixed.PANEL_DIR / f"{split}.npz"
    with np.load(path, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["events"], ledger.id)
        waves, scales = stored["hb"], stored["scale"][:, 1]
    target_data = {}
    for task, item in TARGETS.items():
        rows = np.flatnonzero(ledger.task.eq(task))
        sites = [fixed.expanded.CFG["sites"][task][1].index(site) for site in item["sites"]]
        target_data[task] = restore_panel(waves[rows][:, sites], scales[rows][:, sites], receipt["gains"][task],
                                          len(rows), len(sites))
    return target_data, dict(path=str(path.relative_to(fixed.ROOT)), sha256=file_sha256(path), records=lineage)


def event_metrics(meta, sites, values, predicted, scale, seed, mode):
    dims = (len(meta), len(sites), 5, codec.COLORS)
    scores = shape.score_shapes(values, predicted, scale)
    key = meta.loc[meta.index.repeat(len(sites))].reset_index(drop=True)
    key = key[["id", "task", "split", "subject", "record", "condition"]].assign(site=sites * len(meta))
    return pd.concat([
        key.assign(color=color, seed=seed, mode=mode, **{
            name: score.reshape(dims)[..., index].mean(2).ravel() for name, score in scores.items()
        }) for index, color in enumerate(shape.COLORS)
    ], ignore_index=True)


def grouped_agreement(meta, left, right, mapping):
    """Exact chance if assignments are independent within person/condition/site/phase."""
    right = mapping[right]
    for subject, indices in meta.groupby("subject").indices.items():
        group = meta.iloc[indices]
        observed, chance, cells = 0.0, 0.0, 0
        for local_indices in group.groupby("condition").indices.values():
            a, b = left[indices[local_indices]], right[indices[local_indices]]
            n = len(a)
            if n < 2:
                continue
            count_a = np.eye(len(mapping), dtype=np.uint8)[a].sum(0).astype(float)
            count_b = np.eye(len(mapping), dtype=np.uint8)[b].sum(0).astype(float)
            observed += (a == b).sum()
            chance += (count_a * count_b).sum() / n
            cells += a.size
        yield dict(subject=subject, comparable_assignments=cells,
                   agreement=observed / cells if cells else np.nan,
                   conditional_chance=chance / cells if cells else np.nan)


def family_shapes(source_meta, source_values, source_ids, meta, values, ids, vocab, seed):
    """Prespecify source-supported codes, then compare measured shape by person and color."""
    fields = []

    def centered_slope(v):
        t = np.arange(codec.SAMPLES, dtype=float) / 10
        t -= t.mean()
        return np.dot(t, v) / np.dot(t, t)

    source_people = np.repeat(source_meta.subject.to_numpy(), len(source_values) // len(source_meta))
    target_people = np.repeat(meta.subject.to_numpy(), len(values) // len(meta))
    source_ids, ids = source_ids.ravel(), ids.ravel()
    for word in range(vocab):
        source = source_ids == word
        trained = len(set(source_people[source]))
        if trained < 3 or source.sum() < 8:
            continue
        source_trace = np.mean(source_values[source], axis=0)
        source_slope = centered_slope(source_trace)
        for person in np.unique(target_people[ids == word]):
            held = (ids == word) & (target_people == person)
            held_slope = centered_slope(np.mean(values[held], axis=0))
            for j, color in enumerate(shape.COLORS):
                fields.append(dict(seed=seed, family=word, source_clips=int(source.sum()), source_people=trained,
                                   subject=person, transfer_clips=int(held.sum()), color=color,
                                   source_slope=source_slope[j], transfer_slope=held_slope[j],
                                   slope_same_direction=bool(np.sign(source_slope[j]) == np.sign(held_slope[j]))))
    return pd.DataFrame(fields)


def render(task, item, meta, values, arrays, model, target_ids, source_values, source_ids, case_seed):
    import matplotlib.pyplot as plt

    sites = item["sites"]
    n_clips = len(sites) * 5
    loss = np.mean(np.square(np.stack(arrays["local"]) - values[None]), axis=(0, 2, 3))
    cases = {"Fixed": 0, "Random": int(np.random.default_rng(case_seed).integers(len(values))),
             "Difficult": int(loss.argmax())}
    units = shape.DISPLAY_UNITS[item["units"]]
    colors = {"local": "#CC571A", "whole_residual": "#284EA1", "affine_residual": "#18856C",
              "shape_residual": "#7B3892"}
    labels = {"local": "Local 2 s", "whole_residual": "Whole 6 s", "affine_residual": "Affine 6 s",
              "shape_residual": "Shape-weighted 6 s"}
    samples = []
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.6), layout="constrained")
    for (kind, index), axes_row in zip(cases.items(), axes, strict=True):
        event, within = divmod(index, n_clips)
        site, phase = divmod(within, 5)
        start = -5 + 6 * phase
        samples.append(dict(case=kind, clip_row=index, site=sites[site], phase=phase, seconds_from_onset=start,
                            **meta.iloc[event].to_dict()))
        t = start + np.arange(codec.SAMPLES) / 10
        for j, ax in enumerate(axes_row):
            ax.plot(t, values[index, :, j], color="#141414", label="Measured", linewidth=2.0)
            for mode in codec.MODES:
                ax.plot(t, arrays[mode][0][index, :, j], color=colors[mode], label=labels[mode], linewidth=1.35,
                        linestyle="--" if mode in ("local", "shape_residual") else "-")
            for edge in (20, 40):
                ax.axvline(t[edge], color=".84", linewidth=0.8)
            ax.set(title=f"{kind} · {meta.subject.iloc[event]} · {sites[site]} · {shape.COLORS[j]}",
                   xlabel="Seconds from native event marker", ylabel=units)
            ax.grid(alpha=0.18)
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    fig.suptitle(f"{item['source']} → {task} · measured and reconstructed Hb · seed {shape.SEEDS[0]}\n"
                 "Panel-specific scales · vertical lines delimit 2 s slots")
    wave_plot = f"{task}_waveforms.png"
    fig.savefig(OUT / wave_plot, dpi=210)
    plt.close(fig)

    target_counts = np.bincount(target_ids, minlength=len(model.coarse))
    source_counts = np.bincount(source_ids, minlength=len(model.coarse))
    chosen = np.argsort(-np.minimum(source_counts, target_counts), kind="stable")[:4]
    fig, axes = plt.subplots(4, 2, figsize=(9, 8.8), layout="constrained")
    t = np.arange(codec.SAMPLES) / 10
    for word, axes_row in zip(chosen, axes, strict=True):
        for j, ax in enumerate(axes_row):
            for data, mask, label, color in (
                (source_values, source_ids == word, "Source fitted people", "#186881"),
                (values, target_ids == word, "Target development people", "#BD5C32"),
            ):
                if mask.any():
                    v = data[mask, :, j]
                    q = np.quantile(v - v.mean(1, keepdims=True), [0.25, 0.5, 0.75], axis=0)
                    ax.fill_between(t, q[0], q[2], color=color, alpha=0.12)
                    ax.plot(t, q[1], color=color, label=label)
            p = model.prototypes()[word, :, j]
            ax.plot(t, p - p.mean(), label="Frozen prototype", color=".2", linestyle="--")
            ax.set(title=f"Code {word} · {source_counts[word]} source / {target_counts[word]} target · {shape.COLORS[j]}",
                   xlabel="Seconds in clip", ylabel=f"Centered {units}")
            ax.grid(alpha=0.18)
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(f"{item['source']} → {task} · shape-code family profiles · seed {shape.SEEDS[0]}\n"
                 "Panel-specific scales · measured median and interquartile range · common families by clip count")
    family_plot = f"{task}_families.png"
    fig.savefig(OUT / family_plot, dpi=210)
    plt.close(fig)
    selected = list(cases.values())
    file = f"{task}_case_arrays.npz"
    save_npz_atomic(OUT / file, measured=values[selected], seed=np.asarray(shape.SEEDS),
                    **{mode: np.stack(v)[:, selected] for mode, v in arrays.items()})
    return pd.DataFrame(samples), [wave_plot, family_plot, file]


def score_task(task, lineage, panels, training, models):
    item = TARGETS[task]
    sites = item["sites"]
    source_meta, source_clips = training[:2]
    fitted_site_order = fixed.expanded.CFG["sites"][item["source"]][1]
    common_site_indices = [fitted_site_order.index(site) for site in sites]
    source_values = source_clips.reshape(len(source_meta), 4, 5, codec.SAMPLES, codec.COLORS)
    source_values = source_values[:, common_site_indices].reshape(-1, codec.SAMPLES, codec.COLORS)
    reference = {seed: models[seed]["shape_residual"] for seed in shape.SEEDS}
    source_ids = {seed: model.encode(source_values)[:, 0] for seed, model in reference.items()}
    metrics, agreements, coverage, families = [], [], [], []
    replay = dict(sites=np.asarray(sites), seeds=np.asarray(shape.SEEDS))
    examples = {mode: [] for mode in codec.MODES}
    for split in shape.SPLITS:
        meta = lineage.loc[lineage.split.eq(split)].reset_index(drop=True)
        values = panels[split][task].reshape(-1, codec.SAMPLES, codec.COLORS)
        replay[f"{split}_events"] = meta.id.to_numpy(dtype=str)
        metrics.append(event_metrics(meta, sites, values, values, reference[shape.SEEDS[0]].scale, 0, "continuous"))
        carrier = {}
        for seed, mode in product(shape.SEEDS, codec.MODES):
            model = models[seed][mode]
            ids = model.encode(values)
            predicted = model.decode(ids)["full"]
            metrics.append(event_metrics(meta, sites, values, predicted, model.scale, seed, mode))
            replay[f"{split}_{mode}_{seed}"] = ids
            words, n_words = model.carrier(ids, len(meta), len(sites))
            carrier[seed, mode] = words
            coverage.append(dict(task=task, split=split, seed=seed, mode=mode, book="carrier",
                                 **shape.usage(words, n_words)))
            if mode != "local":
                coverage.append(dict(task=task, split=split, seed=seed, mode=mode, book="residual",
                                     **shape.usage(ids[:, 1:], len(model.local))))
            if mode == "shape_residual":
                families.append(family_shapes(source_meta, source_values, source_ids[seed], meta, values, words,
                                              n_words, seed).assign(task=task, split=split))
            if split == "validation":
                examples[mode].append(predicted)
        for mode in codec.MODES:
            for first, second in combinations(shape.SEEDS, 2):
                left, right = carrier[first, mode], carrier[second, mode]
                _, distance, mapping = shape.family_agreement(models[first][mode], models[second][mode], left, right)
                replay[f"mapping_{mode}_{first}_{second}"] = mapping
                agreements.extend(dict(row, task=task, split=split, mode=mode, first_seed=first, second_seed=second,
                                       prototype_distance=float(distance.mean()), slot_seconds=2 if mode == "local" else 6)
                                  for row in grouped_agreement(meta, left, right, mapping))
    replay_name = f"{task}_replay.npz"
    save_npz_atomic(OUT / replay_name, **replay)
    render_arguments = (task, item, meta, values, examples, reference[shape.SEEDS[0]],
                        carrier[shape.SEEDS[0], "shape_residual"].ravel(), source_values, source_ids[shape.SEEDS[0]])
    return (pd.concat(metrics, ignore_index=True), pd.DataFrame(agreements), pd.DataFrame(coverage),
            pd.concat(families, ignore_index=True), replay_name, render_arguments)


def person_tables(events, design):
    group = ["task", "split", "subject", "color", "seed", "mode"]
    metrics = [*METRICS[:-1], "native_mse"]
    people = events.groupby(group, as_index=False)[metrics].mean()
    people["native_rmse"] = np.sqrt(people.pop("native_mse"))
    averaged = people.groupby([field for field in group if field != "seed"], as_index=False)[list(METRICS)].mean()
    rng = np.random.default_rng(design["bootstrap_seed"])
    rows = []
    for (task, split, color), frame in averaged.groupby(["task", "split", "color"]):
        indexed = frame.pivot(index="subject", columns="mode", values=list(METRICS))
        n = len(indexed)
        samples = rng.integers(n, size=(design["bootstrap_draws"], n))
        for (ref, candidate), metric in product(PAIRS, METRICS):
            base = indexed[metric, ref].to_numpy()
            prediction = indexed[metric, candidate].to_numpy()
            delta = base - prediction
            low, high = np.quantile(delta[samples].mean(1), (0.025, 0.975))
            rows.append(dict(task=task, split=split, color=color, metric=metric, reference=ref, candidate=candidate,
                             people=n, reference_mean=base.mean(), candidate_mean=prediction.mean(),
                             mean_improvement=delta.mean(), low=low, high=high, positive_people=int((delta > 0).sum())))
    return people, pd.DataFrame(rows)


def panel_inputs(cfg):
    parent = json.loads((shape.OUTPUT / "summary.json").read_text())
    shape.verify_completed(parent)
    parent_cfg, identity, training = shape.read_panel("train")
    ledger = fixed.ledger()
    receipt = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    if receipt["status"] != "completed" or receipt["identity"] != identity:
        raise ValueError("retained fixed panel identity changed")
    original = dict(motor_imagery=fixed.expanded.PARENTS[0] / "motor_imagery/predictions.csv.gz",
                    nback=fixed.expanded.PARENTS[1] / "task_predictions.csv")
    if any(fixed.base.read(root / "verification.json")["status"] != "passed" for root in fixed.expanded.PARENTS):
        raise ValueError("historical public target screen evidence is unverified")
    fitted = {}
    integrity = dict(parent_summary_sha256=file_sha256(shape.OUTPUT / "summary.json"), fixed_panel=identity,
                     parent_checkpoints={}, prior_target_screen={})
    provenance = {}
    for task, item in TARGETS.items():
        source_task = item["source"]
        known = shape.provenance(parent_cfg, identity, training[source_task][-1])
        path = shape.OUTPUT / f"{source_task}_events.csv"
        source_dev = pd.read_csv(path)
        source_fit = training[source_task][0]
        for frame, split in ((source_fit, "train"), (source_dev, "validation")):
            if (not frame.id.is_unique or set(frame.split) != {split} or set(frame.task) != {source_task}
                    or set(frame.dataset) != {item["dataset"]}):
                raise ValueError("unexpected source fit or source development ledger")
        if set(source_fit.subject) & set(source_dev.subject):
            raise ValueError("source people cross the public split")
        fitted[task] = {}
        integrity["prior_target_screen"][task] = dict(path=str(original[task].relative_to(fixed.ROOT)),
                                                       sha256=file_sha256(original[task]))
        for seed in cfg["seeds"]:
            path = shape.checkpoint_path(source_task, seed)
            key = f"{source_task}/{seed}"
            checkpoint = file_sha256(path / "done.json")
            if parent["training_receipts"][key] != checkpoint:
                raise ValueError("source receipt differs from the completed shape v2 summary")
            fitted[task][seed] = shape.get_fits(path, known)
            integrity["parent_checkpoints"][key] = dict(receipt_sha256=checkpoint,
                                                         models_sha256=file_sha256(path / "models.npz"))
        historical = set(pd.read_csv(original[task], usecols=["id"]).id)
        provenance[task] = overlap(ledger.loc[ledger.task.eq(task)], source_fit, source_dev, historical)
    return ledger, receipt, training, fitted, provenance, integrity


def overlap_report(provenance):
    outcome = []
    for split, group in provenance.groupby("split"):
        row = dict(split=split, events=len(group), people=sorted(group.subject.unique()),
                   records=len(group[["subject", "record"]].drop_duplicates()))
        for column in ("source_fit_person", "source_fit_record", "source_development_person",
                       "source_development_record", "prior_target_screen_event"):
            row[column] = dict(people=sorted(group.loc[group[column], "subject"].unique()), events=int(group[column].sum()))
        outcome.append(row)
    return outcome


def run(cfg, workers):
    with owner_lock(OUT, "transfer"), threadpool_limits(limits=1):
        start = time.monotonic()
        identity = dict(config=file_sha256(CONFIG), runner=file_sha256(__file__), codec=file_sha256(codec.__file__))
        summary = OUT / "summary.json"
        if summary.is_file():
            retained = json.loads(summary.read_text())
            if (retained["status"] != "completed" or retained["identity"] != identity
                    or not all(file_sha256(OUT / filename) == digest for filename, digest in retained["files"].items())):
                raise ValueError("existing codec transfer evidence has another identity")
            return
        ledger, receipt, training, fitted, provenance, inputs = panel_inputs(cfg)
        prep = time.monotonic()
        panels, records = {}, {}
        for split in shape.SPLITS:
            selection = ledger.loc[ledger.split.eq(split)].reset_index(drop=True)
            panels[split], records[split] = read_target(split, selection, receipt)
        write_json(OUT / "resolved.json", dict(identity=identity, contract=cfg, inputs=inputs, records=records,
                                                workers=workers, threads_per_worker=1))
        print(f"verified frozen checkpoints and restored target measurements in {time.monotonic() - start:.1f}s",
              flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {task: pool.submit(score_task, task, provenance[task], panels, training[item["source"]], fitted[task])
                    for task, item in TARGETS.items()}
            results = {task: job.result() for task, job in jobs.items()}
        elapsed_scoring = time.monotonic() - prep
        events, agreement, coverage, family = [pd.concat([result[i] for result in results.values()], ignore_index=True)
                                               for i in range(4)]
        people, contrasts = person_tables(events, cfg["evaluation"])
        files = ["resolved.json"]
        tables = {"event_scores.csv.gz": events, "people.csv": people, "contrasts.csv": contrasts,
                  "seed_agreement.csv": agreement, "coverage.csv": coverage, "family_slopes.csv": family}
        for task, result in results.items():
            case_table, images = render(*result[-1], cfg["evaluation"]["case_seed"])
            tables[f"{task}_cases.csv"] = case_table
            tables[f"{task}_lineage.csv"] = provenance[task]
            files.extend([result[4], *images])
        for name, table in tables.items():
            table.to_csv(OUT / name, index=False)
        files.extend(tables)
        developed = contrasts.loc[contrasts.split.eq("validation") & contrasts.metric.isin(("wave_nmse", "centered_nmse"))]
        support = {task: overlap_report(frame) for task, frame in provenance.items()}
        agreement = agreement.assign(excess=agreement.agreement - agreement.conditional_chance)
        seed_risk = agreement.groupby(["task", "split", "mode"], as_index=False)[
            ["agreement", "conditional_chance", "excess"]].mean()
        family_rate = family.groupby(["task", "split", "seed", "subject", "color"], as_index=False).slope_same_direction.mean()
        family_rate = family_rate.groupby(["task", "split", "color"], as_index=False).slope_same_direction.mean()
        result = dict(status="completed", experiment=cfg["experiment_id"], scope=SCOPE, identity=identity,
                      support=support, trained_parameters=0, bits_per_codec_per_clip=codec.CLIP_BITS,
                      contrasts=developed.to_dict("records"), seed_agreement=seed_risk.to_dict("records"),
                      source_target_family_slope_agreement=family_rate.to_dict("records"),
                      workers=workers, target_restore_and_score_s=elapsed_scoring, wall_s=time.monotonic() - start,
                      files={name: file_sha256(OUT / name) for name in files})
        path = summary.with_suffix(".pending")
        write_json(path, result)
        path.replace(summary)
        print(f"completed frozen public codec transfer in {result['wall_s']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "evaluate"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    validate(cfg)
    if args.stage == "check":
        print(json.dumps(dict(status="passed", scope=cfg["scope"], transfers=cfg["transfers"]), indent=2))
    else:
        run(cfg, args.workers)


if __name__ == "__main__":
    main()
