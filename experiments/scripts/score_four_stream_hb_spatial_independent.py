"""Replay only the fixed C5 regional Hb contrast with an independent parent."""

import argparse
from hashlib import sha256
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import yaml

import score_four_stream_hb_neighbor_independent as independent
import score_four_stream_hb_spatial_specificity as c5
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


fixed = c5.fixed
CONFIG = c5.CONFIG.with_name("four_stream_hb_spatial_independent_v1.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
MODELS = ("history", "near_pair", "far_pair")
METHODS = (*MODELS, "near_pair_donor", "near_pair_earlier", "near_pair_later")


def validate():
    if (CFG["scope"] != c5.CFG["scope"] or fixed.ROOT / CFG["basis"] != c5.CONFIG
            or fixed.ROOT / CFG["representation"] != independent.PARENT_CONFIG or CFG["threads"] != 2
            or CFG["fixed_support"] != dict(train=dict(events=365, anchors=352, people=14),
                                           validation=dict(events=98, anchors=92, people=4))):
        raise ValueError("independent spatial replay must keep the fixed C5 panel, fits and authorized public splits")


def frozen_panel(split, ledger):
    root = c5.OUT / split
    summary = fixed.base.read(root / "summary.json")
    checked = fixed.base.read(root / "verification.json")
    if (summary["measured_split"] != split or summary["status"] != "completed"
            or not summary["raw_claims"]["regional"] or checked["status"] != "passed"
            or summary["config_sha256"] != file_sha256(c5.CONFIG)
            or summary["script_sha256"] != file_sha256(Path(c5.__file__))):
        raise ValueError("verified fixed C5 regional evidence is required")
    paths = {name: root / f"predictions_{name}.npz" for name in ("raw", "hard_17")}
    if any(file_sha256(path) != checked["recomputed_primary"][name]["sha256"] for name, path in paths.items()):
        raise ValueError("original C5 prediction identity changed")
    meta = c5.c3.previous.paired_records(ledger.loc[ledger.split.eq(split)])
    support_path = root / "common_anchors.csv"
    support = pd.read_csv(support_path)
    np.testing.assert_array_equal(meta.id, support.id)
    np.testing.assert_array_equal(support.anchor, meta.id.map(c5.independent_anchor))
    targets = support.loc[support.scored]
    team = CFG["fixed_support"][split]
    if (len(meta), len(targets), meta.subject.nunique()) != (team["events"], team["anchors"], team["people"]):
        raise ValueError("C5 support or participant denominator changed")
    waves = root / "source_levels.npz"
    with np.load(waves, allow_pickle=False) as data:
        measured = data["measured_levels"]
        donor_rows = data["matched_donor_event_row"]
    if measured.shape != (len(meta), 5, 15, 2):
        raise ValueError("all four sources and independent target must share the measured coordinate")
    valid = np.isfinite(measured).all((1, 2, 3))
    np.testing.assert_array_equal(valid, support.valid)
    plan, donors = c5.select_common(meta, valid)
    pd.testing.assert_frame_equal(plan, support)
    for event in targets.event_row:
        row = donor_rows[event]
        np.testing.assert_array_equal(donors[event], row[row >= 0])
    keep = [c5.METHODS.index(name) for name in METHODS]
    old = {}
    for name, path in paths.items():
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["event_ids"], meta.id)
            np.testing.assert_array_equal(data["event_row"], targets.event_row)
            np.testing.assert_array_equal(data["anchor"], targets.anchor)
            np.testing.assert_array_equal(data["methods"], c5.METHODS)
            old[name] = {**{k: data[k] for k in ("fit_sd", "target")}, "estimate": data["estimate"][:, keep]}
    lineage = dict(reference_config_sha256=summary["config_sha256"], reference_summary_sha256=file_sha256(root / "summary.json"),
                   reference_support_sha256=file_sha256(support_path), measured_levels_sha256=file_sha256(waves),
                   reference_predictions_sha256={name: file_sha256(path) for name, path in paths.items()},
                   geography=summary["geography_distance_degrees"])
    return meta, measured, valid, targets, donor_rows, donors, old, lineage


def native_leaves(model, ledger, split, meta, codes):
    expected = ledger.loc[ledger.split.eq(split)]
    row = pd.Index(expected.id).get_indexer(meta.id)
    all_rows = row if split == "train" else pd.Index(ledger.id).get_indexer(meta.id)
    if (row < 0).any() or (all_rows < 0).any() or not meta.split.eq(split).all():
        raise ValueError("requested hard sources fall outside the retained public split")
    panel = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    with np.load(fixed.PANEL_DIR / f"{split}.npz", allow_pickle=False) as source:
        np.testing.assert_array_equal(source["events"], expected.id)
        scale = source["scale"][row, 1] / panel["gains"][c5.c3.SUPPORT["task"]]
    hard = np.ascontiguousarray(codes[all_rows, 2:].transpose(0, 2, 1, 3))
    if hard.shape != (len(meta), 4, 2, 15) or hard.dtype != np.uint16 or (hard >= 1024).any():
        raise ValueError("four true hard Hb-S/Hb-O site sequences are required")
    native = independent.decode_source(model.nets[1], hard.reshape(-1, 2, 15), scale.reshape(-1))
    leaves = native.mean(3).reshape(len(meta), 4, 2, 15, 2)
    return leaves, hard


def source_pair_levels(levels):
    sites = [c5.retained.slot_shape(levels[:, j], np.arange(13)) for j in range(4)]
    return dict(near_pair=(sites[0] + sites[1]) / 2, far_pair=(sites[2] + sites[3]) / 2)


def predict(context, surfaces, selected, donors, models, scale):
    rows, start = (selected[key].to_numpy() for key in ("event_row", "anchor"))
    known = context[rows, start - c5.STARTS[0]]

    def apply(name, design):
        params = models[name]
        standardized = (design - params["mean"]) / params["sd"]
        return (standardized @ params["coefficient"] + params["intercept"]) * scale

    near, far = surfaces["near_pair"], surfaces["far_pair"]
    mismatched = np.stack([near[donors[i], s].mean(0) for i, s in zip(rows, start, strict=True)])
    return np.stack([
        apply("history", known),
        apply("near_pair", np.column_stack((known, near[rows, start]))),
        apply("far_pair", np.column_stack((known, far[rows, start]))),
        apply("near_pair", np.column_stack((known, mismatched))),
        apply("near_pair", np.column_stack((known, near[rows, start - 3]))),
        apply("near_pair", np.column_stack((known, near[rows, start + 3]))),
    ], axis=1)


def score(split, out, meta, measured, valid, leaves, selected, donors, old):
    context, _, y = c5.c3.coordinates(meta, measured[:, [0, 4]])
    surfaces = source_pair_levels(leaves.sum(2))
    model_file = out / "train" / "models.npz"
    if split == "train":
        usable = np.flatnonzero(valid)
        complete, scale = c5.fit_models(meta, context, surfaces, y, usable)
        save_npz_atomic(model_file, scale=scale, fit_people=np.asarray(sorted(set(meta.subject.iloc[usable])), dtype=str),
                        **{f"{name}__{key}": a for name, fields in complete.items() for key, a in fields.items()})
        folds = [(held, *c5.fit_models(meta, context, surfaces, y, fitting))
                 for fitting, held in c5.c3.folds(usable, meta.subject.to_numpy(), c5.CFG["fit"]["folds"])]
    else:
        with np.load(model_file, allow_pickle=False) as stored:
            if set(stored["fit_people"]) & set(meta.subject):
                raise ValueError("a scoring participant contributed to the independent fitted head")
            full = {name: {k: stored[f"{name}__{k}"] for k in ("mean", "sd", "coefficient", "intercept")}
                    for name in MODELS}
            folds = [(np.flatnonzero(valid), full, stored["scale"])]
    row, anchors = (selected[k].to_numpy() for k in ("event_row", "anchor"))
    outcome = y[row, anchors - c5.STARTS[0]]
    outputs = np.full((len(selected), len(METHODS), 4), np.nan)
    fit = np.full_like(outcome, np.nan)
    for held, model, scale in folds:
        use = selected.event_row.isin(held)
        outputs[use] = predict(context, surfaces, selected.loc[use], donors, model, scale)
        fit[use] = scale
    if not np.isfinite(outputs).all():
        raise ValueError("missing independent hard predictions on fixed C5 support")
    for arrays in old.values():
        np.testing.assert_allclose(outcome, arrays["target"], rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(fit, arrays["fit_sd"], rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(outputs[:, 0], arrays["estimate"][:, 0], rtol=1e-12, atol=1e-13)
    return dict(estimate=outputs, target=outcome, fit_sd=fit, row=row, anchor=anchors)


def people_scores(selected, final, old):
    header = selected[["subject", "record"]].reset_index(drop=True)
    result = []
    for name, a in (("independent_hard", final), *old.items()):
        error = np.square((a["estimate"] - a["target"][:, None]) / a["fit_sd"][:, None])
        data = pd.DataFrame(error.mean(2), columns=METHODS)
        for i, color in enumerate(c5.c3.SUPPORT["colors"]):
            data[[f"{method}_{color}_nmse" for method in METHODS]] = error[:, :, i::2].mean(2)
        result.append(pd.concat([header, data], axis=1).groupby(["subject", "record"]).mean().groupby(
            "subject").mean().reset_index().assign(representation=name))
    return pd.concat(result, ignore_index=True)


def measure(people, n):
    population = people.pivot(index="subject", columns="representation", values=list(METHODS))
    new = population.xs("independent_hard", axis=1, level=1)
    raw = population.xs("raw", axis=1, level=1)
    historical = population.xs("hard_17", axis=1, level=1)
    contrasts = {name: new[name] - new.near_pair for name in METHODS if name != "near_pair"}
    rng = np.random.default_rng(c5.CFG["margins"]["seed"])
    monte = rng.integers(n, size=(c5.CFG["margins"]["bootstrap_draws"], n))
    output = []
    for other, different in [*contrasts.items(), ("same_raw", new.near_pair - raw.near_pair),
                             ("same_historical_hard", new.near_pair - historical.near_pair)]:
        d = different.to_numpy()
        lo, hi = np.quantile(d[monte].mean(1), [.025, .975])
        margin = c5.CFG["margins"]
        k = int((d > 0).sum())
        qualifies = (hi <= margin["comparability_gap"] if other == "same_raw" else
                     d.mean() >= margin["min_nmse_reduction"] and k / n >= margin["min_positive_fraction"])
        output.append(dict(control=other, mean_delta_nmse=float(d.mean()), paired_people=n, people_positive=k,
                           ci_low=float(lo), ci_high=float(hi), passes=bool(qualifies),
                           required=other != "same_historical_hard"))
    result = pd.DataFrame(output)
    return result, bool(result.loc[result.required, "passes"].all())


def draw(folder, selected, result, old):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rng = np.random.default_rng(c5.CFG["margins"]["seed"])
    fixed_case, random_case = 0, int(rng.integers(1, len(selected)))
    i = METHODS.index("near_pair")
    loss = np.square((result["estimate"][:, i] - result["target"]) / result["fit_sd"]).mean(1)
    hard = int(np.argmax(np.where(np.isin(np.arange(len(loss)), [fixed_case, random_case]), -np.inf, loss)))
    pos = [fixed_case, random_case, hard]
    cases = selected.iloc[pos].assign(case=["Fixed", "Random", "Difficult"])
    fig, axes = plt.subplots(3, 2, figsize=(9.2, 8), sharex=True, sharey="col", layout="constrained")
    for j, (k, row) in enumerate(zip(pos, cases.itertuples(index=False), strict=True)):
        for color, ax in enumerate(axes[j]):
            times = [1, 3, 5]
            ax.axhline(0, color=".7", lw=.7)
            ax.plot(times, np.r_[0., result["target"][k, color::2]], "k.-", label="Measured target")
            for a, arm, label, style in (
                (old["raw"], "near_pair", "Near pair measured", "^--"),
                (result, "near_pair", "Near pair independent hard S+O", "d-."),
                (old["hard_17"], "near_pair", "Near pair original hard S+O", "x-"),
                (result, "far_pair", "Far pair independent hard S+O", "s:"),
            ):
                value = a["estimate"][k, METHODS.index(arm), color::2]
                ax.plot(times, np.r_[0., value], style, label=label)
            ax.set_title(f"{row.case} · {row.subject}/{row.record} · slot {row.anchor}")
            ax.set_ylabel(f"{c5.c3.SUPPORT['colors'][color]} change, relative Hb")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds from signal-independent anchor")
    axes[0, 1].legend(fontsize=7)
    fig.suptitle(f"Optode-disjoint FpzAFz, independently initialized Hb · {folder.name}")
    fig.savefig(folder / "cases.png", dpi=220)
    plt.close(fig)
    return cases


def parent_ready():
    cfg, _ = fixed.expanded.replication_contract(independent.PARENT_CONFIG)
    path = fixed.ROOT / cfg["run"] / "fits" / "joint_17" / "representation.json"
    if not path.is_file():
        raise FileNotFoundError(f"the independent parent has not atomically published its representation: {path}")
    return path


def frozen_fit(config):
    folder = OUT / "train"
    path = folder / "frozen_fit.json"
    saved = fixed.base.read(path)
    if (saved["fit_split"] != "train" or saved["config_sha256"] != config
            or saved["implementation_sha256"] != file_sha256(Path(__file__))
            or saved["model_sha256"] != file_sha256(folder / "models.npz")
            or fixed.base.read(folder / "summary.json")["status"] != "completed"):
        raise ValueError("independent training fit was not frozen before opening development data")
    return saved, file_sha256(path)


def run(split):
    validate()
    parent_ready()
    config, script = file_sha256(CONFIG), file_sha256(Path(__file__))
    folder = OUT / split
    with owner_lock(folder), threadpool_limits(limits=CFG["threads"]):
        receipt, receipt_hash = frozen_fit(config) if split == "validation" else (None, None)
        previous = folder / "summary.json"
        if previous.exists():
            record = fixed.base.read(previous)
            if record["config_sha256"] != config or record["implementation_sha256"] != script:
                raise ValueError("a completed spatial repeat has a different frozen identity")
            return
        start = time.monotonic()
        torch.set_num_threads(CFG["threads"])
        model, ids, ledger, identity = independent.parent(split)
        if receipt and receipt["parent"] != identity:
            raise ValueError("coefficient fit and development decoder differ in parent lineage")
        meta, measured, valid, chosen, donor_rows, donors, old, lineage = frozen_panel(split, ledger)
        leaves, words = native_leaves(model, ledger, split, meta, ids)
        lineage["independent_hard_ids_sha256"] = sha256(words.tobytes()).hexdigest()
        prediction = score(split, OUT, meta, measured, valid, leaves, chosen, donors, old)
        people = people_scores(chosen, prediction, old)
        expected = CFG["fixed_support"][split]
        assert len(chosen) == expected["anchors"] and chosen.subject.nunique() == expected["people"]
        contrasts, passes = measure(people, chosen.subject.nunique())
        if split == "train":
            params = file_sha256(folder / "models.npz")
            receipt_path = folder / "frozen_fit.json"
            write_json(receipt_path, dict(fit_split=split, config_sha256=config, parent=identity,
                                         implementation_sha256=script, model_sha256=params))
            receipt_hash = file_sha256(receipt_path)
        selected = chosen.copy()
        selected.to_csv(folder / "anchors.csv", index=False)
        people.to_csv(folder / "people.csv", index=False)
        contrasts.to_csv(folder / "contrasts.csv", index=False)
        draw(folder, selected, prediction, old).to_csv(folder / "cases.csv", index=False)
        (folder / "resolved.yaml").write_text(CONFIG.read_text())
        archive = folder / "predictions.npz"
        save_npz_atomic(archive, event_ids=meta.id.to_numpy(dtype=str),
                        donor_event_rows=donor_rows[selected.event_row], methods=np.asarray(METHODS),
                        raw_reference=old["raw"]["estimate"], original_hard_reference=old["hard_17"]["estimate"],
                        independent_hard_ids=words, native_hard_leaf_slot_levels=leaves, **prediction)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        near_far = people.groupby("representation")[list(METHODS)].mean()
        write_json(previous, dict(
            status="completed", experiment_id=CFG["experiment_id"], scope=CFG["scope"], measured_split=split,
            representation_passes_regional=passes, support=expected, nmse=near_far.to_dict("index"),
            ancestor_identity=identity, reference_lineage=lineage, fit_receipt_sha256=receipt_hash,
            config_sha256=config, implementation_sha256=script, predictions_sha256=file_sha256(archive),
            wall_seconds=time.monotonic() - start, cpu_seconds=usage.ru_utime + usage.ru_stime,
            peak_rss_mib=usage.ru_maxrss / 1024,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "train", "validation", "replay"))
    args = parser.parse_args()
    if args.stage == "check":
        validate()
        print(parent_ready())
    else:
        for split in (("train", "validation") if args.stage == "replay" else (args.stage,)):
            run(split)
