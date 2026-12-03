"""Test which simultaneous optical pairs contribute to held FpzAFz variation."""

import argparse
from hashlib import sha256
from pathlib import Path
import resource
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import yaml

import score_four_stream_hb_neighbor_retention as retained
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


c3, fixed = retained.c3, retained.fixed
CONFIG = retained.CONFIG.with_name("four_stream_hb_spatial_specificity_v1.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
STARTS = c3.STARTS
MODELS = ("history", "near_left", "mirror", "far_left", "far_right", "near_pair", "far_pair", "other_mean",
          "global_near", "global_rival")
METHODS = (*MODELS, "near_pair_donor", "near_pair_earlier", "near_pair_later",
           "global_near_donor", "global_near_earlier", "global_near_later")
CLAIMS = {
    "regional": ("near_pair", ("history", "far_pair", "near_pair_donor", "near_pair_earlier", "near_pair_later")),
    "left_unique": ("near_left", ("far_left", "far_right", "mirror", "other_mean")),
    "conditional": ("global_near", ("global_rival", "global_near_donor", "global_near_earlier", "global_near_later")),
}


def validate():
    prior, _ = retained.validate()
    source = fixed.ROOT / CFG["source"]
    if (source != retained.OUT or CFG["scope"] != retained.CFG["scope"]
            or CFG["development_people"] != retained.CFG["development_people"]
            or list(CFG["sites"].values()) != [*c3.optical.INPUT, c3.optical.MIDDLE]
            or CFG["fit"] != dict(folds=c3.FIT["folds"], ridge_fraction=c3.FIT["ridge_fraction"],
                                   checkpoint_seeds=c3.SUPPORT["seeds"])):
        raise ValueError("the all-site Hb extension must preserve C4's scope and physical endpoint")
    completed = {part: fixed.base.read(source / part / "summary.json") for part in ("train", "validation")}
    for part, result in completed.items():
        if (result["status"] != "completed" or result["scored_split"] != part
                or result["script_sha256"] != file_sha256(Path(retained.__file__))
                or result["config_sha256"] != file_sha256(retained.CONFIG)
                or not all(seed["preservation_inside_margin"] for seed in result["seeds"])):
            raise ValueError("fixed C4 result and its exploratory replay must precede C5")
    return prior, completed


def independent_anchor(event_id):
    options = CFG["selection"]
    digest = sha256(f"{options['key']}|{event_id}".encode()).digest()
    width = options["last_slot"] - options["first_slot"] + 1
    return options["first_slot"] + int.from_bytes(digest[:8], "big") % width


def read_native(meta, split, optodes):
    panel = c3.optical.native.Panel(split, fixed.base.read(fixed.PANEL_DIR / "panel.json")["gains"])
    local = pd.Index(panel.meta.id).get_indexer(meta.id)
    if (local < 0).any():
        raise ValueError("all-site common event availability changed")
    known = None
    values = np.full((len(meta), 5, 15, 2), np.nan)
    available = []
    for i, row in enumerate(meta.itertuples(index=False)):
        sample = panel.reader[panel.index[local[i]]]
        if (sample["id"] != row.id or sample["split"] != split or sample["partial"]
                or sample["sample_rate_hz"]["fnirs"] != 10 or sample["unit"]["fnirs"] != c3.SUPPORT["unit"]
                or sample["alignment"]["fnirs"]["actual_start_s"] != round(row.hb_start * 10) / 10):
            raise ValueError("all-site measurement must preserve the native common optical coordinate")
        indices, hardware = c3.optical.optical_identity(sample, (*c3.optical.INPUT, *c3.optical.EXTRA))
        if any(list(hardware[site]) != pair for site, pair in optodes.items()):
            raise ValueError("an input changed source/detector or touches target hardware")
        indices = indices[[0, 1, 2, 3, -1]]
        rows = [sample["channel_geometry"]["fnirs"][int(j)] for j in indices[:, 0]]
        xyz, _ = c3.optical.native.coordinates(rows)
        angle = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(xyz[:4] - xyz[4], axis=1) / 2, 0., 1.)))
        if not np.isfinite(angle).all() or max(angle[:2]) >= min(angle[2:]):
            raise ValueError("observed spherical distances fail the frozen near/far ordering")
        if known is not None and not np.array_equal(known, angle):
            raise ValueError("the measured montage geometry varies on the matched support")
        known = angle
        raw = sample["fnirs"][indices]
        valid = (raw.shape == (5, 2, 300) and np.isfinite(raw).all()
                 and sample["valid_mask"]["fnirs"][indices].all())
        available.append(dict(id=row.id, subject=row.subject, record=row.record, data_valid=valid))
        if valid:
            values[i] = raw.reshape(5, 2, 15, 20).mean(-1).swapaxes(-1, -2)
    return values, pd.DataFrame(available), dict(zip(c3.optical.INPUT, known.tolist(), strict=True))


def decode_four(ledger, meta, split, expected):
    same = ledger.loc[ledger.split.eq(split)]
    rows = pd.Index(same.id).get_indexer(meta.id)
    panel = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    gain = panel["gains"][c3.SUPPORT["task"]]
    with np.load(fixed.PANEL_DIR / f"{split}.npz", allow_pickle=False) as part:
        np.testing.assert_array_equal(part["events"], same.id)
        scales = part["scale"][rows, 1] / gain
    if (rows < 0).any() or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("hard source support or native scale is invalid")
    results, identity = {}, {}
    for seed in CFG["fit"]["checkpoint_seeds"]:
        root = fixed.parent_dir(seed)
        if file_sha256(root / "weights.pt") != expected[str(seed)]["weights_sha256"]:
            raise ValueError("a fixed hard waveform identity changed")
        file = root / "tokens.npz"
        if split == "train":
            with zipfile.ZipFile(file) as token:
                archive = retained.train_prefix(token, "ids", len(ledger), len(same), (4, 4, 15), "u")
                native_ids = retained.train_prefix(token, "events", len(ledger), len(same), (), "U")
            np.testing.assert_array_equal(native_ids, same.id)
            ids = archive[rows, 2:, :]
        else:
            with np.load(file, allow_pickle=False) as token:
                np.testing.assert_array_equal(token["events"], ledger.id)
                ids = token["ids"][meta.panel_index, 2:, :]
        ids = np.ascontiguousarray(ids.transpose(0, 2, 1, 3))
        if ids.shape != (len(meta), 4, 2, 15) or ids.dtype != np.uint16:
            raise ValueError("four independent two-branch hard coordinates are required")
        leaves = retained.decode_seed(seed, ids.reshape(-1, 2, 15), scales.reshape(-1)).reshape(len(meta), 4, 2, 15, 2)
        if not np.isfinite(leaves).all():
            raise ValueError("nonfinite true hard S+O waveform")
        c4 = retained.OUT / split / f"predictions_{seed}.npz"
        with np.load(c4, allow_pickle=False) as reference:
            np.testing.assert_array_equal(reference["ids"], meta.id)
            np.testing.assert_array_equal(reference["hard_ids"], ids[:, 0])
            np.testing.assert_allclose(reference["native_source_hard_leaves"], leaves[:, 0], rtol=1e-6, atol=2e-8)
        results[seed] = (ids, leaves)
        identity[seed] = dict(weights_sha256=file_sha256(root / "weights.pt"),
                              hard_ids_sha256=sha256(ids.tobytes()).hexdigest())
    return results, identity


def select_common(meta, valid):
    pool = c3.previous.donor_pool(meta)
    donors = {i: pool[i][valid[pool[i]]] for i in range(len(meta))}
    plan = meta[["id", "subject", "record", "condition"]].assign(
        event_row=meta.index, anchor=meta.id.map(independent_anchor), valid=valid, donors=list(map(len, donors.values())),
    )
    plan["eligible"] = plan.valid & plan.donors.ge(CFG["minimum_donors_per_event"])
    plan["scored"] = plan.eligible & plan.groupby("subject").eligible.transform("sum").ge(CFG["minimum_events_per_person"])
    return plan, donors


def terms(values):
    site = {name: retained.slot_shape(values[:, j], np.arange(13))
            for j, name in enumerate(("near_left", "mirror", "far_left", "far_right"))}
    left, mirror, far_left, far_right = (site[k] for k in ("near_left", "mirror", "far_left", "far_right"))
    global_mean = (mirror + far_left + far_right) / 3
    alt = (far_left - far_right) / 2
    return dict(site, near_pair=(left + mirror) / 2, far_pair=(far_left + far_right) / 2, other_mean=global_mean,
                global_near=np.concatenate((global_mean, left), -1), global_rival=np.concatenate((global_mean, alt), -1))


def fit_models(meta, context, surfaces, measured, fitting):
    scale_weight = c3.weights(meta.subject.iloc[fitting].to_numpy().repeat(len(STARTS)))
    h = context[fitting].reshape(-1, context.shape[-1])
    y = measured[fitting].reshape(-1, measured.shape[-1])
    scale = np.sqrt(np.average(np.square(y - np.average(y, axis=0, weights=scale_weight)), axis=0, weights=scale_weight))
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("undefined fitting-only native outcome scale")
    fitted = {"history": retained.fit_one(h, y / scale, scale_weight)}
    for name, surface in surfaces.items():
        source = surface[fitting][:, STARTS].reshape(len(y), -1)
        fitted[name] = retained.fit_one(np.column_stack((h, source)), y / scale, scale_weight)
    return fitted, scale


def predict(context, surfaces, selected, donors, fitted, scale):
    row, start = (selected[k].to_numpy() for k in ("event_row", "anchor"))
    history = context[row, start - STARTS[0]]

    def apply(name, design):
        coeff = fitted[name]
        return ((design - coeff["mean"]) / coeff["sd"] @ coeff["coefficient"] + coeff["intercept"]) * scale

    result = {"history": apply("history", history)}
    for name, block in surfaces.items():
        actual = block[row, start]
        result[name] = apply(name, np.column_stack((history, actual)))
    for model, feature, keep in (
        ("near_pair", "near_pair", np.empty((len(row), 0))),
        ("global_near", "near_left", surfaces["other_mean"][row, start]),
    ):
        block = surfaces[feature]
        matched = np.stack([block[donors[i], t].mean(0) for i, t in zip(row, start, strict=True)])
        for role, src in (("donor", matched), ("earlier", block[row, start - 3]), ("later", block[row, start + 3])):
            result[f"{model}_{role}"] = apply(model, np.column_stack((history, keep, src)))
    return np.stack([result[key] for key in METHODS], axis=1)


def answer(meta, context, measured, surfaces, selected, donors, fits):
    row, anchor = (selected[k].to_numpy() for k in ("event_row", "anchor"))
    y = measured[row, anchor - STARTS[0]]
    pred = np.full((len(row), len(METHODS), 4), np.nan)
    norm = np.full_like(y, np.nan)
    for held, models, scale in fits:
        mask = selected.event_row.isin(held)
        if mask.any():
            pred[mask] = predict(context, surfaces, selected.loc[mask], donors, models, scale)
            norm[mask] = scale
    if not (np.isfinite(pred).all() and np.isfinite(norm).all() and np.isfinite(y).all()):
        raise ValueError("not all frozen common rows received an out-of-person estimate")
    losses = np.square((pred - y[:, None]) / norm[:, None])
    native = np.square(pred - y[:, None])
    cols = pd.DataFrame(losses.mean(2), columns=METHODS)
    for i, color in enumerate(c3.SUPPORT["colors"]):
        cols[[f"{m}_{color}_NMSE" for m in METHODS]] = losses[..., i::2].mean(2)
        cols[[f"{m}_{color}_MSE_native" for m in METHODS]] = native[..., i::2].mean(2)
    table = pd.concat([selected[["subject", "record"]].reset_index(drop=True), cols], axis=1)
    people = table.groupby(["subject", "record"]).mean().groupby("subject").mean()
    people = people.reindex(sorted(meta.subject.unique()))
    people["events"] = selected.groupby("subject").id.count().reindex(people.index, fill_value=0)
    people["status"] = np.where(people.events.gt(0), "scored", "insufficient_matched_events")
    return people.reset_index(), dict(estimate=pred, target=y, fit_sd=norm, event_row=row, anchor=anchor)


def claim_scores(table, people_count, raw=None):
    result, rows = {}, []
    rng = np.random.default_rng(CFG["margins"]["seed"])
    active = table.loc[table.status.eq("scored")].set_index("subject")
    if len(active) == 0:
        return {name: False for name in CLAIMS}, pd.DataFrame()
    sample = rng.integers(len(active), size=(CFG["margins"]["bootstrap_draws"], len(active)))
    for name, (candidate, rivals) in CLAIMS.items():
        cohort = [(other, (active[other] - active[candidate]).to_numpy()) for other in rivals]
        if raw is not None:
            reference = raw.set_index("subject")[candidate].reindex(active.index)
            if not np.isfinite(reference).all():
                raise ValueError("raw and integer contrasts require identical person support")
            cohort.append(("same_raw", (active[candidate] - reference).to_numpy()))
        comparators = {}
        for other, change in cohort:
            lo, hi = np.quantile(change[sample].mean(1), [.025, .975])
            n = int((change > 0).sum())
            threshold = (hi <= CFG["margins"]["comparability_gap"] if other == "same_raw" else
                         change.mean() >= CFG["margins"]["min_nmse_reduction"] and
                         n / people_count >= CFG["margins"]["min_positive_fraction"])
            comparators[other] = bool(threshold)
            rows.append(dict(claim=name, candidate=candidate, control=other, mean_delta_nmse=float(change.mean()),
                             positive_people=n, scored_people=len(active), planned_people=people_count,
                             ci_low=float(lo), ci_high=float(hi), passes=bool(threshold)))
        result[name] = all(comparators.values())
    return result, pd.DataFrame(rows)


def plot(folder, selected, raw, hard):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if len(selected) < 3:
        return pd.DataFrame()
    rng = np.random.default_rng(CFG["margins"]["seed"])
    initial, random = 0, int(rng.integers(1, len(selected)))
    estimates, outcomes, scale = [hard[key] for key in ("estimate", "target", "fit_sd")]
    loss = np.square((estimates[:, METHODS.index("near_pair")] - outcomes) / scale).mean(1)
    worst = int(np.argmax(np.where(np.isin(np.arange(len(selected)), [initial, random]), -np.inf, loss)))
    position = [initial, random, worst]
    cases = selected.iloc[position].assign(case=["Fixed", "Random", "Difficult"])
    fig, axes = plt.subplots(3, 2, figsize=(9.3, 8), sharex=True, sharey="col", layout="constrained")
    for j, (i, row) in enumerate(zip(position, cases.itertuples(index=False), strict=True)):
        for color, ax in enumerate(axes[j]):
            times = [1, 3, 5]
            ax.axhline(0, color=".7", lw=.7)
            ax.plot(times, np.r_[0., outcomes[i, color::2]], "k.-", label="Measured target")
            for name, source, label, style in (
                ("near_pair", raw, "Near pair raw", "^--"),
                ("near_pair", hard, "Near pair hard S+O", "d-."),
                ("far_pair", hard, "Far pair hard S+O", "x:"),
                ("near_pair_donor", hard, "Near pair hard donor", "s:"),
            ):
                forecast = source["estimate"][i, METHODS.index(name), color::2]
                ax.plot(times, np.r_[0., forecast], style, label=label)
            ax.set_title(f"{row.case} · {row.subject}/{row.record} · slot {row.anchor}")
            ax.set_ylabel(f"{c3.SUPPORT['colors'][color]} change, relative Hb")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds from signal-independent anchor")
    axes[0, 1].legend(fontsize=7)
    fig.suptitle(f"Where FpzAFz trajectory information is retained · {folder.name}")
    fig.savefig(folder / "cases.png", dpi=220)
    plt.close(fig)
    return cases


def fitted_bundle(folder, model_name, split, meta, context, measured, surfaces, valid):
    usable = np.flatnonzero(valid)
    path = folder.parent / "train" / f"fitted_{model_name}.npz"
    if split == "train":
        complete, scale = fit_models(meta, context, surfaces, measured, usable)
        rows = []
        for fit, held in c3.folds(usable, meta.subject.to_numpy(), CFG["fit"]["folds"]):
            model, sd = fit_models(meta, context, surfaces, measured, fit)
            rows.append((held, model, sd))
        save_npz_atomic(path, fit_people=np.asarray(sorted(set(meta.subject.iloc[usable])), dtype=str),
                        scale=scale, **{f"{name}__{key}": value for name, fields in complete.items()
                                        for key, value in fields.items()})
        return rows, file_sha256(path)
    with np.load(path, allow_pickle=False) as weights:
        if set(meta.subject) & set(weights["fit_people"]):
            raise ValueError("the four development people cannot be fitting people")
        model = {name: {key: weights[f"{name}__{key}"] for key in ("mean", "sd", "coefficient", "intercept")}
                 for name in MODELS}
        return [(usable, model, weights["scale"])], file_sha256(path)


def frozen_check(config):
    folder = OUT / "train"
    source = folder / "frozen_fit.json"
    identity = fixed.base.read(source)
    summary = fixed.base.read(folder / "summary.json")
    if (identity["scope"] != "train" or identity["config_sha256"] != config
            or identity["script_sha256"] != file_sha256(Path(__file__))
            or not any(summary["raw_claims"].values())):
        raise ValueError("no qualified and frozen training-only raw geographic estimate")
    for name, sha in identity["fits"].items():
        if file_sha256(folder / f"fitted_{name}.npz") != sha:
            raise ValueError("frozen spatial forecast coefficients changed")
    return file_sha256(source)


def run(split):
    c3_result, c4 = validate()
    config = file_sha256(CONFIG)
    receipt = frozen_check(config) if split == "validation" else None
    folder = OUT / split
    with owner_lock(folder), threadpool_limits(limits=CFG["resources"]["threads"]):
        if (folder / "summary.json").exists():
            raise FileExistsError("preserve the spatial specificity result")
        torch.set_num_threads(CFG["resources"]["threads"])
        start = time.monotonic()
        resolved = folder / "resolved.yaml"
        if resolved.exists():
            if resolved.read_text() != CONFIG.read_text():
                raise ValueError("preserve the original spatial specificity contract on retry")
        else:
            resolved.write_text(CONFIG.read_text())
        ledger = fixed.ledger()
        meta = c3.previous.paired_records(ledger.loc[ledger.split.eq(split)])
        if split == "validation" and set(meta.subject) != set(CFG["development_people"]):
            raise ValueError("the frozen public development cohort changed")
        values, support, angle = read_native(meta, split, c3_result["lineage"]["topology"]["optodes"])
        support.to_csv(folder / "event_support.csv", index=False)
        valid = support.data_valid.to_numpy()
        context, _, measured = c3.coordinates(meta, values[:, [0, 4]])
        common, donors = select_common(meta, valid)
        common.to_csv(folder / "common_anchors.csv", index=False)
        anchors = common.loc[common.scored]
        tables, effects, answers, secondary, fitted = {}, [], {}, [], {}
        width = max(map(len, donors.values()))
        donor_grid = np.stack([np.pad(donors[i], (0, width - len(donors[i])), constant_values=-1) for i in meta.index])
        if split == "train":
            assignments = c3.folds(np.flatnonzero(valid), meta.subject.to_numpy(), CFG["fit"]["folds"])
            fit_rows = [dict(fold=fold, role=role, subject=name)
                        for fold, pair in enumerate(assignments)
                        for role, rows in zip(("fit", "score"), pair, strict=True)
                        for name in sorted(meta.subject.iloc[rows].unique())]
            pd.DataFrame(fit_rows).to_csv(folder / "fold_people.csv", index=False)
        hard, identity = decode_four(ledger, meta, split, c4[split]["lineage"])
        signals = {"raw": values[:, :4]}
        signals.update({f"hard_{seed}": leaves.sum(2) for seed, (_, leaves) in hard.items()})
        c4_support = pd.read_csv(retained.OUT / split / "anchor_support.csv")
        decisions = {}
        for model_name, input_values in signals.items():
            surfaces = terms(input_values)
            fitted_for_people, fitted[model_name] = fitted_bundle(
                folder, model_name, split, meta, context, measured, surfaces, valid,
            )
            people, estimates = answer(meta, context, measured, surfaces, anchors, donors, fitted_for_people)
            tables[model_name] = people
            answers[model_name] = estimates
            decision, paired = claim_scores(people, meta.subject.nunique(), raw=tables["raw"] if model_name != "raw" else None)
            if model_name != "raw":
                decision = {key: value and decisions["raw"][key] for key, value in decision.items()}
            decisions[model_name] = decision
            effects.append(paired.assign(representation=model_name))
            seed_choices = tuple(hard) if model_name == "raw" else (int(model_name.split("_")[-1]),)
            for seed in seed_choices:
                frozen = c4_support.loc[c4_support.seed.eq(seed) & c4_support.scored].copy()
                np.testing.assert_array_equal(meta.id.iloc[frozen.event_row], frozen.id)
                allowed = common.eligible.to_numpy()
                inherited = frozen.loc[allowed[frozen.event_row]]
                replay, data = answer(meta, context, measured, surfaces, inherited, donors, fitted_for_people)
                secondary.append(replay.assign(representation=model_name, frozen_C4_seed=seed))
                save_npz_atomic(folder / f"c4_anchor_{model_name}_{seed}.npz", methods=np.asarray(METHODS), **data)
            save_npz_atomic(folder / f"predictions_{model_name}.npz", methods=np.asarray(METHODS),
                            event_ids=meta.id.to_numpy(dtype=str), **estimates)
        pd.concat([table.assign(representation=name) for name, table in tables.items()], ignore_index=True).to_csv(
            folder / "people.csv", index=False,
        )
        pd.concat(effects, ignore_index=True).to_csv(folder / "contrasts.csv", index=False)
        pd.concat(secondary, ignore_index=True).to_csv(folder / "c4_anchor_people.csv", index=False)
        images = plot(folder, anchors, answers["raw"], answers["hard_17"])
        images.to_csv(folder / "cases.csv", index=False)
        save_npz_atomic(folder / "source_levels.npz", measured_levels=values, matched_donor_event_row=donor_grid, **{
            f"{key}_{seed}": value for seed, (ids, leaves) in hard.items()
            for key, value in (("hard_ids", ids), ("hard_branch_levels", leaves))
        })
        if split == "train":
            identity_path = folder / "frozen_fit.json"
            write_json(identity_path, dict(
                scope=split, config_sha256=config, script_sha256=file_sha256(Path(__file__)),
                fit_people=sorted(meta.subject.unique()), fits=fitted,
            ))
            receipt = file_sha256(identity_path)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        write_json(folder / "summary.json", dict(
            status="completed", experiment_id=CFG["experiment_id"], measured_split=split, scope=CFG["scope"],
            available_events=int(valid.sum()), planned_events=len(meta), scored_events=len(anchors),
            planned_people=int(meta.subject.nunique()), scored_people=int(anchors.subject.nunique()),
            geography_distance_degrees=angle, topology=c3_result["lineage"]["topology"]["optodes"],
            raw_claims=decisions["raw"], hard_preserved_claims={k: v for k, v in decisions.items() if k != "raw"},
            nmse={key: people[list(METHODS)].mean().dropna().to_dict() for key, people in tables.items()},
            supports_c4_motif_anchors_as_secondary=True, lineage=identity, frozen_fit_sha256=receipt,
            config_sha256=config, script_sha256=file_sha256(Path(__file__)), wall_seconds=time.monotonic() - start,
            user_cpu_seconds=usage.ru_utime, system_cpu_seconds=usage.ru_stime, peak_rss_mib=usage.ru_maxrss / 1024,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "validation"))
    run(parser.parse_args().split)
