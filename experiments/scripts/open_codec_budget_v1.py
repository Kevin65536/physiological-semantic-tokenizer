"""Match learned Hb coefficients and emitted bits on the public six-second panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from itertools import product
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import open_codec_transfer_v1 as transfer
from run_dual_component_tokenizer import owner_lock
from src.foundation import hb_budget_codec as budget
from src.utils.io import file_sha256, save_npz_atomic, write_json


shape, codec, fixed = transfer.shape, transfer.codec, transfer.fixed
CONFIG = shape.CONFIG.with_name("open_codec_budget_v1.yaml")
OUT = shape.OUTPUT.with_name("codec_budget")
NEW_ARMS = ("ordered_budget", "permuted_budget")
SCOPED_TASKS = (*shape.DATASETS, *transfer.TARGETS)
METRICS = (*shape.METRICS, "signed_slope_error")
CONTRASTS = (("local", "ordered_budget"), ("permuted_budget", "ordered_budget"),
             ("whole_residual", "ordered_budget"), ("local", "permuted_budget"))
SCOPE = dict(fit="train", score="validation", test="forbidden", protected="forbidden",
             intent="exploratory_reused_public_development")


def validate(cfg):
    arms = tuple(cfg["arms"])
    if (cfg["experiment_id"] != "TK-OPEN-CODEC-BUDGET-v1" or cfg["research_version"] != "TK-OPEN-RESEARCH-v4"
            or CONFIG.with_name(cfg["parent"]) != shape.CONFIG
            or CONFIG.with_name(cfg["transfer_panel"]) != transfer.CONFIG or fixed.ROOT / cfg["output"] != OUT
            or cfg["scope"] != SCOPE or tuple(cfg["seeds"]) != shape.SEEDS
            or arms != ("local", "whole_residual", *NEW_ARMS) or tuple(cfg["endpoints"]["tasks"]) != SCOPED_TASKS):
        raise ValueError("unexpected public Hb budget contract")
    spec = cfg["matched"]
    if (spec["coarse"] != dict(samples=codec.SAMPLES, rank_per_color=budget.COARSE_RANK, words=budget.COARSE_SIZE)
            or spec["fine"] != dict(samples=codec.LOCAL_SAMPLES, rank_per_color=budget.FINE_RANK, words=budget.FINE_SIZE)
            or spec["basis"] != "orthonormal_dct_ii_inverse_columns" or spec["permutation_seed"] != 2963
            or spec["common_parameters"] != 2 * codec.COLORS):
        raise ValueError("unexpected Hb budget parameterization")
    matched = codec.COLORS * (budget.COARSE_SIZE * budget.COARSE_RANK + budget.FINE_SIZE * budget.FINE_RANK)
    local = 16 * codec.LOCAL_SAMPLES * codec.COLORS
    whole = codec.COLORS * (64 * codec.SAMPLES + 4 * codec.LOCAL_SAMPLES)
    bits = int(np.log2(budget.COARSE_SIZE) + 3 * np.log2(budget.FINE_SIZE))
    for arm, coefficients in zip(arms, (local, whole, matched, matched), strict=True):
        expected = dict(coefficients=coefficients, bits_per_6s=bits,
                        source="fitted_source" if arm in NEW_ARMS else "frozen_v2")
        if local != matched or bits != codec.CLIP_BITS or cfg["arms"][arm] != expected:
            raise ValueError("coefficient and bit budgets do not match the registered arms")


def fit_one(task, seed, arm, fit, reference, cfg, identity):
    folder = OUT / "fits" / task / str(seed) / arm
    with owner_lock(folder):
        start = time.monotonic()
        payload = folder / "model.npz"
        receipt = folder / "done.json"
        expected = dict(identity=identity, task=task, seed=seed, arm=arm, source_wave_sha256=fit[-1])
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["status"] != "completed" or saved["setup"] != expected or saved["sha256"] != file_sha256(payload):
                raise ValueError("existing budget coefficients have another source or configuration")
            with np.load(payload, allow_pickle=False) as arrays:
                return budget.BudgetHBCodec(**{field.name: arrays[field.name] for field in fields(budget.BudgetHBCodec)})
        population, values, weights, _ = fit
        permutation = None
        if arm == "permuted_budget":
            permutation = np.random.default_rng(cfg["matched"]["permutation_seed"]).permutation(codec.SAMPLES)
        limit = shape.config()["training"]["max_iterations_per_book"]
        model, optimization = budget.BudgetHBCodec.fit(values, weights, reference.location, reference.scale,
                                                     seed, limit, permutation)
        coefficients = model.coarse.size + model.fine.size
        if coefficients != cfg["arms"][arm]["coefficients"]:
            raise ValueError("new codec did not match the registered coefficient budget")
        predicted = model.decode(model.encode(values))["full"]
        mse = np.square((predicted - values) / model.scale).mean((1, 2))
        save_npz_atomic(payload, **{field.name: getattr(model, field.name) for field in fields(budget.BudgetHBCodec)})
        data = dict(status="completed", setup=expected, sha256=file_sha256(payload), clips=len(values),
                    people=population.subject.nunique(), coefficients=coefficients,
                    weighted_train_nmse=float(np.average(mse, weights=weights)), lloyd=optimization,
                    wall_s=time.monotonic() - start)
        write_json(receipt, data)
        print(f"{task} {seed} {arm} · {data['weighted_train_nmse']:.4f} train NMSE in {data['wall_s']:.1f}s", flush=True)
        return model


def metrics(meta, sites, observed, prediction, scale, seed, arm):
    result = transfer.event_metrics(meta, sites, observed, prediction, scale, seed, arm)
    times = np.arange(codec.SAMPLES, dtype=float) / 10
    times -= times.mean()
    slope = times @ (prediction - observed) / (times @ times)
    flat = slope.reshape(len(meta), len(sites), 5, codec.COLORS).mean(2).reshape(-1, codec.COLORS)
    return result.assign(signed_slope_error=flat.T.ravel())


def contrasts(events, cfg):
    group = ["task", "subject", "color", "mode", "seed"]
    metrics_used = [name if name != "native_rmse" else "native_mse" for name in METRICS]
    people = events.groupby(group, as_index=False)[metrics_used].mean()
    people["native_rmse"] = np.sqrt(people.pop("native_mse"))
    avg = people.groupby(group[:-1], as_index=False)[list(METRICS)].mean()
    rng = np.random.default_rng(cfg["endpoints"]["bootstrap_seed"])
    rows = []
    for (task, color), panel in avg.groupby(["task", "color"]):
        block = panel.pivot(index="subject", columns="mode", values=list(METRICS))
        n = len(block)
        ids = rng.integers(n, size=(cfg["endpoints"]["bootstrap_draws"], n))
        for (ref, arm), metric in product(CONTRASTS, METRICS):
            base, value = block[metric, ref].to_numpy(), block[metric, arm].to_numpy()
            # Signed bias retains its meaning in the means. The improvement is smaller absolute bias.
            delta = np.abs(base) - np.abs(value) if metric == "signed_slope_error" else base - value
            lo, hi = np.quantile(delta[ids].mean(1), [0.025, 0.975])
            rows.append(dict(task=task, color=color, people=n, metric=metric, reference=ref, candidate=arm,
                             reference_mean=base.mean(), candidate_mean=value.mean(), delta=delta.mean(), low=lo,
                             high=hi, positive_people=int((delta > 0).sum())))
    return people, pd.DataFrame(rows)


def score(task, meta, sites, values, fitted, arms, cfg):
    all_rows, samples, estimates = [], {}, {arm: [] for arm in arms}
    for seed, arm in product(shape.SEEDS, arms):
        model = fitted[seed, arm]
        ids = model.encode(values)
        predicted = model.decode(ids)["full"]
        samples[f"{arm}_{seed}"] = ids
        estimates[arm].append(predicted)
        all_rows.append(metrics(meta, sites, values, predicted, model.scale, seed, arm))
    ledger = f"{task}_events.csv"
    meta.to_csv(OUT / ledger, index=False)
    replay = f"{task}_replay.npz"
    save_npz_atomic(OUT / replay, event_ids=meta.id.to_numpy(dtype=str), sites=np.asarray(sites), **samples)
    return pd.concat(all_rows, ignore_index=True), (ledger, replay), (task, sites, meta, values, estimates, cfg)


def render(task, sites, meta, measured, estimates, cfg):
    import matplotlib.pyplot as plt

    local_loss = np.mean(np.square(np.stack(estimates["local"]) - measured[None]), (0, 2, 3))
    rng = np.random.default_rng(cfg["endpoints"]["case_seed"])
    cases = {"Fixed": 0, "Random": int(rng.integers(len(measured))), "Difficult": int(local_loss.argmax())}
    picks = list(cases.values())
    fig, axes = plt.subplots(3, 2, figsize=(10.8, 7.7), layout="constrained")
    unit = shape.UNITS[task] if task in shape.DATASETS else transfer.TARGETS[task]["units"]
    coords = shape.DISPLAY_UNITS[unit]
    source = task if task in shape.DATASETS else transfer.TARGETS[task]["source"]
    summaries = []
    for (case, clip), row in zip(cases.items(), axes, strict=True):
        event, within = divmod(clip, len(sites) * 5)
        site, phase = divmod(within, 5)
        start = -5 + 6 * phase
        times = start + np.arange(codec.SAMPLES) / 10
        summaries.append(dict(case=case, clip=clip, site=sites[site], phase=phase, **meta.iloc[event].to_dict()))
        for color, ax in enumerate(row):
            ax.plot(times, measured[clip, :, color], color=".08", label="Measured", linewidth=2)
            for (arm, label, ink, style) in (
                ("local", "Local 2 s", "#D05C37", "--"), ("whole_residual", "Unrestricted 6 s", "#20479A", "-"),
                ("ordered_budget", "Matched 6 s", "#267957", "-"),
                ("permuted_budget", "Coarse time permutation", "#7A4295", ":"),
            ):
                ax.plot(times, estimates[arm][0][clip, :, color], label=label, color=ink, linestyle=style)
            for boundary in (20, 40):
                ax.axvline(times[boundary], color=".84", linewidth=.75)
            ax.set(title=f"{case} · {meta.subject.iloc[event]} · {sites[site]} · {shape.COLORS[color]}",
                   xlabel="Seconds from event marker", ylabel=coords)
            ax.grid(alpha=.14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    fig.suptitle(f"{source} → {task} · 12 bits per six seconds · seed {shape.SEEDS[0]}\n"
                 "Panel-specific scales · vertical lines delimit two-second slots")
    image = f"{task}_waveforms.png"
    fig.savefig(OUT / image, dpi=210)
    plt.close(fig)
    case_table = f"{task}_cases.csv"
    pd.DataFrame(summaries).to_csv(OUT / case_table, index=False)
    arrays = f"{task}_case_arrays.npz"
    save_npz_atomic(OUT / arrays, measured=measured[picks], seeds=np.asarray(shape.SEEDS),
                    **{arm: np.stack(value)[:, picks] for arm, value in estimates.items()})
    return image, case_table, arrays


def run(cfg, workers):
    with owner_lock(OUT, "budget"), threadpool_limits(limits=1):
        started = time.monotonic()
        identity = dict(contract=file_sha256(CONFIG), code=file_sha256(__file__), library=file_sha256(budget.__file__),
                        parent_codec=file_sha256(codec.__file__), transfer_reader=file_sha256(transfer.__file__))
        summary_path = OUT / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            if (summary["status"] != "completed" or summary["identity"] != identity
                    or any(file_sha256(OUT / name) != digest for name, digest in summary["files"].items())):
                raise ValueError("existing codec budget evidence has another identity")
            return
        transfer.validate(yaml.safe_load(transfer.CONFIG.read_text()))
        events, receipt, training, parent_by_target, lineages, inputs = transfer.panel_inputs(cfg)
        original = {item["source"]: parent_by_target[task] for task, item in transfer.TARGETS.items()}
        reference = {(task, seed, arm): original[task][seed][arm]
                     for task, seed, arm in product(shape.DATASETS, shape.SEEDS, ("local", "whole_residual"))}
        for task, seed in product(shape.DATASETS, shape.SEEDS):
            a, b = [reference[task, seed, key] for key in ("local", "whole_residual")]
            np.testing.assert_array_equal(a.location, b.location)
            np.testing.assert_array_equal(a.scale, b.scale)
        write_json(OUT / "resolved.json", dict(identity=identity, contract=cfg, inputs=inputs, workers=workers,
                                              threads_per_worker=1))
        print(f"verified source, beginning 12 projected fits at {time.monotonic() - started:.1f}s", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            work = {(task, seed, arm): pool.submit(fit_one, task, seed, arm, training[task],
                                                 reference[task, seed, "local"], cfg, identity)
                    for task, seed, arm in product(shape.DATASETS, shape.SEEDS, NEW_ARMS)}
            models = reference | {key: future.result() for key, future in work.items()}

        _, held_identity, held = shape.read_panel("validation")
        selected = events.loc[events.split.eq("validation")].reset_index(drop=True)
        transfers, records = transfer.read_target("validation", selected, receipt)
        if held_identity != inputs["fixed_panel"]:
            raise ValueError("the fit and scoring panel identities differ")
        write_json(OUT / "record_provenance.json", records)
        results = {}
        supports = {}
        with ThreadPoolExecutor(max_workers=min(workers, len(SCOPED_TASKS))) as pool:
            for task in SCOPED_TASKS:
                if task in held:
                    meta, values = held[task][:2]
                    source = task
                    sites = fixed.expanded.CFG["sites"][task][1]
                else:
                    item = transfer.TARGETS[task]
                    source, sites = item["source"], item["sites"]
                    meta = lineages[task].loc[lineages[task].split.eq("validation")].reset_index(drop=True)
                    values = transfers[task].reshape(-1, codec.SAMPLES, codec.COLORS)
                model_set = {(seed, arm): models[source, seed, arm] for seed, arm in product(shape.SEEDS, cfg["arms"])}
                supports[task] = dict(people=sorted(meta.subject.unique()), events=len(meta), sites=sites,
                                      fit_task=source, prior_public_development=True)
                results[task] = pool.submit(score, task, meta, sites, values, model_set, cfg["arms"], cfg)
            results = {task: job.result() for task, job in results.items()}
        files = ["resolved.json", "record_provenance.json"]
        event_scores = pd.concat([r[0] for r in results.values()], ignore_index=True)
        people, diff = contrasts(event_scores, cfg)
        for table_name, frame in (("event_scores.csv.gz", event_scores), ("people.csv", people), ("contrasts.csv", diff)):
            frame.to_csv(OUT / table_name, index=False)
            files.append(table_name)
        for result in results.values():
            files.extend(result[1])
            files.extend(render(*result[2]))
        for task, seed, arm in product(shape.DATASETS, shape.SEEDS, NEW_ARMS):
            folder = OUT / "fits" / task / str(seed) / arm
            files.extend(str((folder / name).relative_to(OUT)) for name in ("model.npz", "done.json"))
        important = diff.loc[diff.metric.isin(("wave_nmse", "centered_nmse", "slope_mse", "signed_slope_error"))]
        report = dict(status="completed", experiment=cfg["experiment_id"], identity=identity, support=supports,
                      budgets=cfg["arms"], fits=12, contrasts=important.to_dict("records"),
                      wall_s=time.monotonic() - started, files={name: file_sha256(OUT / name) for name in files})
        pending = summary_path.with_suffix(".pending")
        write_json(pending, report)
        pending.replace(summary_path)
        print(f"completed Hb budget comparison in {report['wall_s']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "run"))
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2, 3, 4, 5, 6))
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    validate(cfg)
    if args.stage == "check":
        print(json.dumps(dict(status="passed", arms=cfg["arms"], scope=cfg["scope"]), indent=2))
    else:
        run(cfg, args.workers)


if __name__ == "__main__":
    main()
