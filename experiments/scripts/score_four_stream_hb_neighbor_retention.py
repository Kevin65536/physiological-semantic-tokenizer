"""Replay native neighboring Hb shape from intact measured and hard S+O sources."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time
import zipfile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch
from threadpoolctl import threadpool_limits
import yaml

import score_four_stream_hb_neighbor_motif as c3
from score_four_stream_hb_response_reliability import train_prefix
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


fixed = c3.fixed
CONFIG = c3.CONFIG.with_name("four_stream_hb_neighbor_retention_v1.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
STARTS = c3.STARTS
METHODS = ("history", "raw", "raw_donor", "raw_earlier", "raw_later", "hard", "hard_donor", "hard_earlier", "hard_later")
HEADS = ("history", "raw", "hard")
CONTRASTS = {
    "raw_over_history": ("history", "raw"),
    "raw_over_donor": ("raw_donor", "raw"),
    "raw_over_earlier": ("raw_earlier", "raw"),
    "raw_over_later": ("raw_later", "raw"),
    "hard_over_history": ("history", "hard"),
    "hard_over_donor": ("hard_donor", "hard"),
    "hard_over_earlier": ("hard_earlier", "hard"),
    "hard_over_later": ("hard_later", "hard"),
    "raw_over_hard": ("hard", "raw"),
}


def validate():
    c3.validate()
    if (fixed.ROOT / CFG["predecessor"] != c3.OUT
            or CFG["scope"] != dict(fit="train", score=["train", "validation"], test="forbidden", protected="forbidden")
            or CFG["development_people"] != ["subject_02", "subject_06", "subject_14", "subject_25"]
            or CFG["checkpoint_seeds"] != c3.SUPPORT["seeds"] or CFG["time_offsets_slots"] != [-3, 3]):
        raise ValueError("the native neighbor retention scope changed")
    summary_path = c3.OUT / "summary.json"
    result = fixed.base.read(summary_path)
    if (result["status"] != "completed" or not result["raw_relation_each_seed"]
            or result["config_sha256"] != file_sha256(c3.CONFIG)
            or result["implementation_sha256"] != file_sha256(Path(c3.__file__))):
        raise ValueError("C3 must preserve its qualified training-only raw result")
    return result, file_sha256(summary_path)


def native_development(meta, lineage):
    panel = c3.optical.native.Panel("validation", fixed.base.read(fixed.PANEL_DIR / "panel.json")["gains"])
    positions = pd.Index(panel.meta.id).get_indexer(meta.id)
    if (positions < 0).any():
        raise ValueError("the registered development native geometry is unavailable")
    levels, support = np.full((len(meta), 2, 15, 2), np.nan), []
    for i, event in enumerate(meta.itertuples(index=False)):
        sample = panel.reader[panel.index[positions[i]]]
        if (sample["id"] != event.id or sample["split"] != "validation" or sample["partial"]
                or sample["sample_rate_hz"]["fnirs"] != 10 or sample["unit"]["fnirs"] != c3.SUPPORT["unit"]
                or sample["alignment"]["fnirs"]["actual_start_s"] != round(event.hb_start * 10) / 10):
            raise ValueError("development sample identity, native rate, units or clock changed")
        indices, optical = c3.optical.optical_identity(sample, (*c3.optical.INPUT, *c3.optical.EXTRA))
        if any(list(optical[site]) != pair for site, pair in lineage["topology"]["optodes"].items()):
            raise ValueError("development optical support differs from C3")
        indices = indices[[0, -1]]
        values = sample["fnirs"][indices]
        valid = (values.shape == (2, 2, 300) and np.isfinite(values).all()
                 and sample["valid_mask"]["fnirs"][indices].all())
        if valid:
            levels[i] = values.reshape(2, 2, 15, 20).mean(-1).swapaxes(-1, -2)
        support.append(dict(id=event.id, subject=event.subject, record=event.record, data_valid=valid))
    return levels, pd.DataFrame(support)


@torch.inference_mode()
def decode_seed(seed, ids, scales):
    net = fixed.load_parent(seed).nets[1]
    outputs = []
    for start in range(0, len(ids), CFG["decoder_batch"]):
        block = ids[start:start + CFG["decoder_batch"]]
        seq = {name: torch.from_numpy(block[:, i].astype(np.int64)) for i, name in enumerate("SO")}
        decoded = net.decode_ids(seq)
        leaves = torch.stack([decoded[name] for name in "SO"], dim=1).numpy()
        native = leaves.astype(np.float64) * scales[start:start + len(block), None, None, None]
        outputs.append(native.reshape(len(block), 2, 15, 20, 2).mean(3))
    return np.concatenate(outputs)


def recorded_source(ledger, meta, split, results):
    expected = ledger.loc[ledger.split.eq(split)]
    chosen = pd.Index(expected.id).get_indexer(meta.id)
    if (chosen < 0).any() or not meta.split.eq(split).all():
        raise ValueError("decode coordinates must entirely match their registered public split")
    panel_file = fixed.PANEL_DIR / f"{split}.npz"
    panel = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    gain = panel["gains"][c3.SUPPORT["task"]]
    with np.load(panel_file, allow_pickle=False) as panel_sample:
        np.testing.assert_array_equal(panel_sample["events"], expected.id)
        native_scale = panel_sample["scale"][chosen, 1, 0] / gain
    if not np.all(np.isfinite(native_scale) & (native_scale > 0)):
        raise ValueError("source physical scale is invalid")

    parent_summary = fixed.base.read(fixed.PARENT / "summary.json")
    align = np.asarray(parent_summary["family_training_alignment"][2]["mapping"])
    output, identity = {}, {}
    for seed in CFG["checkpoint_seeds"]:
        model = fixed.parent_dir(seed)
        parent_meta = results["lineage"]["vocabularies"][str(seed)]
        if file_sha256(model / "families.npz") != parent_meta["families_sha256"]:
            raise ValueError("historical motif family mapping changed")
        if split == "train":
            with zipfile.ZipFile(model / "tokens.npz") as archived:
                rows = train_prefix(archived, "ids", len(ledger), len(expected), (4, 4, 15), "u")
                event_ids = train_prefix(archived, "events", len(ledger), len(expected), (), "U")
            np.testing.assert_array_equal(event_ids, expected.id)
            if sha256(rows.tobytes()).hexdigest() != parent_meta["training_tokens_sha256"]:
                raise ValueError("historical training hard IDs changed")
            ids = rows[chosen, 2:, 0]
        else:
            # The registered retained public archive contains exactly train and validation rows.
            with np.load(model / "tokens.npz", allow_pickle=False) as archived:
                np.testing.assert_array_equal(archived["events"], ledger.id)
                ids = archived["ids"][meta.panel_index, 2:, 0]
        if ids.dtype != np.uint16 or ids.shape != (len(meta), 2, 15):
            raise ValueError("unexpected retained Hb-S/Hb-O input sequence")
        with np.load(model / "families.npz", allow_pickle=False) as mapping:
            family = mapping["stream2"][ids[:, 0]]
        if seed == 43:
            family = align[family]
        leaves = decode_seed(seed, ids, native_scale)
        if not np.isfinite(leaves).all():
            raise ValueError("nonfinite true hard reconstruction")
        output[seed] = dict(family=family, leaves=leaves, ids=ids)
        identity[seed] = dict(weights_sha256=file_sha256(model / "weights.pt"),
                              selected_hard_id_sha256=sha256(ids.tobytes()).hexdigest(),
                              native_scaling_sha256=sha256(native_scale.tobytes()).hexdigest())
    return output, identity


def slot_shape(levels, starts):
    datum = levels - levels[:, :2].mean(1, keepdims=True)
    return datum[:, np.asarray(starts)[:, None] + np.arange(3)].reshape(len(levels), len(starts), 6)


def fit_one(x, y, weights):
    mean = np.average(x, axis=0, weights=weights)
    sd = np.sqrt(np.average(np.square(x - mean), axis=0, weights=weights))
    sd = np.where(sd > 1e-10, sd, 1)
    fit = Ridge(alpha=c3.FIT["ridge_fraction"] * len(x), solver="cholesky")
    fit.fit((x - mean) / sd, y, sample_weight=weights)
    return dict(mean=mean, sd=sd, coefficient=fit.coef_.T, intercept=fit.intercept_)


def fitted_model(meta, context, raw, hard, outcome, train):
    exposed = c3.weights(meta.subject.iloc[train].to_numpy().repeat(len(STARTS)))
    c, r, h, y = [matrix[train].reshape(-1, matrix.shape[-1]) for matrix in (context, raw, hard, outcome)]
    fit_mean = np.average(y, axis=0, weights=exposed)
    scale = np.sqrt(np.average(np.square(y - fit_mean), axis=0, weights=exposed))
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("undefined fitting-person target deviation")
    y = y / scale
    models = {
        name: fit_one(values, y, exposed)
        for name, values in zip(HEADS, (c, np.column_stack((c, r)), np.column_stack((c, h))), strict=True)
    }
    return models, scale


def forecast(context, surfaces, selected, donors, models, scale):
    def apply(name, values):
        coeff = models[name]
        return (((values - coeff["mean"]) / coeff["sd"]) @ coeff["coefficient"] + coeff["intercept"]) * scale

    row = selected.event_row.to_numpy()
    start = selected.anchor.to_numpy()
    known = context[row, start - STARTS[0]]
    forecast = [apply("history", known)]
    for name, src in zip(("raw", "hard"), surfaces, strict=True):
        at = src[row, start]
        mock = np.stack([src[donors[event], t].mean(0) for event, t in zip(row, start, strict=True)])
        for source in (at, mock, src[row, start - 3], src[row, start + 3]):
            forecast.append(apply(name, np.column_stack((known, source))))
    return np.stack(forecast, axis=1)


def cohort(ledger, split, lineage):
    population = ledger.loc[ledger.split.eq(split)]
    meta = c3.previous.paired_records(population)
    if split == "train":
        retained = pd.read_csv(c3.previous.OUT / "eligible_events.csv")
        pd.testing.assert_frame_equal(meta, retained, check_exact=False, atol=1e-8)
        with np.load(c3.OUT / "predictions.npz", allow_pickle=False) as prior:
            np.testing.assert_array_equal(prior["event_id"], meta.id)
            levels = prior["measured_slot_levels"]
        support = pd.read_csv(c3.OUT / "event_support.csv")
        np.testing.assert_array_equal(support.id, meta.id)
        return meta, levels, support.assign(data_valid=support.status.eq("complete"))

    if set(meta.subject) != set(CFG["development_people"]) or set(meta.subject) & set(ledger.loc[
        ledger.split.eq("train") & ledger.dataset.eq(c3.SUPPORT["dataset"]), "subject"
    ]):
        raise ValueError("the four registered public people must be outside the fitting partition")
    levels, support = native_development(meta, lineage)
    return meta, levels, support


def gather(meta, valid, family, split, seed):
    _, opportunities, donors = c3.support_rows(meta, family, valid)
    selected = opportunities.loc[opportunities.scored]
    if split == "train":
        with np.load(c3.OUT / "predictions.npz", allow_pickle=False) as before:
            np.testing.assert_array_equal(before[f"family_{seed}"], family)
            np.testing.assert_array_equal(selected.event_row, before[f"event_row_{seed}"])
            np.testing.assert_array_equal(selected.anchor, before[f"anchor_{seed}"])
    return selected, donors, opportunities


def interpret(people, planned):
    groups = people.loc[people.status.eq("scored")]
    rng = np.random.default_rng(CFG["margins"]["seed"])
    gap = CFG["margins"]["gap_nmse"]
    if len(groups) == 0:
        return pd.DataFrame(), dict(supported_people=0, planned_people=planned, c3_raw_repeats=False,
                                   hard_history_and_donor=False, raw_timing=False, hard_timing=False,
                                   practical_raw_to_hard_gap=False, preservation_inside_margin=False)
    sample = rng.integers(len(groups), size=(CFG["margins"]["bootstrap_draws"], len(groups)))
    contrasts = []
    for name, (control, candidate) in CONTRASTS.items():
        d = (groups[control] - groups[candidate]).to_numpy()
        lo, hi = np.quantile(d[sample].mean(1), [.025, .975])
        contrasts.append(dict(contrast=name, mean_delta_nmse=float(d.mean()), supportive_people=int((d > 0).sum()),
                              scored_people=len(groups), planned_people=planned, ci_low=float(lo), ci_high=float(hi),
                              passes=bool(d.mean() >= CFG["margins"]["min_nmse_reduction"]
                                          and (d > 0).sum() / planned >= CFG["margins"]["min_positive_fraction"])))
    rows = pd.DataFrame(contrasts).set_index("contrast")
    passes = rows.passes
    raw = bool(passes.raw_over_history and passes.raw_over_donor)
    hard = bool(passes.hard_over_history and passes.hard_over_donor)
    time_raw = bool(passes.raw_over_earlier and passes.raw_over_later)
    time_hard = bool(passes.hard_over_earlier and passes.hard_over_later)
    practical_gap = bool(raw and passes.raw_over_hard)
    preserved = bool(hard and time_hard and rows.loc["raw_over_hard", "ci_high"] <= gap)
    decision = dict(supported_people=len(groups), planned_people=planned, c3_raw_repeats=raw,
                    hard_history_and_donor=hard, raw_timing=time_raw, hard_timing=time_hard,
                    practical_raw_to_hard_gap=practical_gap, preservation_inside_margin=preserved)
    return rows.reset_index(), decision


def score_people(meta, selected, target, predicted, scales, raw, hard):
    people = pd.DataFrame({"subject": sorted(meta.subject.unique())}).set_index("subject")
    numeric = pd.DataFrame(columns=METHODS)
    if len(selected):
        normalized = np.square((predicted - target[:, None]) / scales[:, None])
        numeric = pd.DataFrame(normalized.mean(2), columns=METHODS)
        raw_at = raw[selected.event_row, selected.anchor.to_numpy()].reshape(-1, 3, 2)
        hard_at = hard[selected.event_row, selected.anchor.to_numpy()].reshape(-1, 3, 2)
        centered = (hard_at - hard_at[:, :1]) - (raw_at - raw_at[:, :1])
        for i, color in enumerate(c3.SUPPORT["colors"]):
            numeric[[f"{arm}_{color}_NMSE" for arm in METHODS]] = normalized[..., i::2].mean(2)
            numeric[f"source_{color}_bias_native"] = (hard_at[:, :, i] - raw_at[:, :, i]).mean(1)
            numeric[f"source_{color}_centered_MSE_native"] = np.square(centered[:, 1:, i]).mean(1)
            numeric[f"source_{color}_MSE_native"] = np.square(hard_at[:, :, i] - raw_at[:, :, i]).mean(1)
        table = pd.concat([selected[["subject", "record"]].reset_index(drop=True), numeric], axis=1)
        people = people.join(table.groupby(["subject", "record"]).mean().groupby("subject").mean())
    count = selected.groupby("subject").id.count()
    people["scored_anchors"] = count.reindex(people.index, fill_value=0)
    people["status"] = np.where(people.scored_anchors > 0, "scored", "unsupported_anchor_or_donor_count")
    return people.reset_index()


def seed_score(meta, split, levels, valid, bundle, seed, model_file):
    context, _, measured = c3.coordinates(meta, levels)
    selected, donors, opportunities = gather(meta, valid, bundle["family"], split, seed)
    raw = slot_shape(levels[:, 0], np.arange(13))
    hard = slot_shape(bundle["leaves"].sum(1), np.arange(13))
    train = np.flatnonzero(valid)
    if split == "train":
        full_fit, full_scale = fitted_model(meta, context, raw[:, STARTS], hard[:, STARTS], measured, train)
        records = []
        for k, (fit, hold) in enumerate(c3.folds(train, meta.subject.to_numpy(), c3.FIT["folds"])):
            model, scale = fitted_model(meta, context, raw[:, STARTS], hard[:, STARTS], measured, fit)
            records.append((k, hold, model, scale))
        save_npz_atomic(
            model_file, people=np.asarray(sorted(set(meta.subject.iloc[train])), dtype=str), target_scale=full_scale,
            **{f"{head}_{name}": val for head, terms in full_fit.items() for name, val in terms.items()},
        )
    else:
        with np.load(model_file, allow_pickle=False) as stored:
            if set(stored["people"]) & set(meta.subject):
                raise ValueError("a development person contributed to a frozen fitted forecast")
            scale = stored["target_scale"]
            model = {head: {key: stored[f"{head}_{key}"] for key in ("mean", "sd", "coefficient", "intercept")}
                     for head in HEADS}
        records = [(0, train, model, scale)]

    target = measured[selected.event_row, selected.anchor.to_numpy() - STARTS[0]]
    predictions = np.full((len(selected), len(METHODS), 4), np.nan)
    scales = np.full_like(target, np.nan)
    for k, hold, model, scale in records:
        include = selected.event_row.isin(hold)
        if include.any():
            predictions[include] = forecast(context, (raw, hard), selected.loc[include], donors, model, scale)
            scales[include] = scale
            selected.loc[include, "fold"] = k
    if not (np.isfinite(predictions).all() and np.isfinite(scales).all()):
        raise ValueError("incomplete source assay on the frozen matched support")
    if split == "train":
        with np.load(c3.OUT / "predictions.npz", allow_pickle=False) as before:
            np.testing.assert_allclose(scales, before[f"fit_sd_{seed}"], rtol=1e-13, atol=1e-15)
            np.testing.assert_allclose(predictions[:, :3], before[f"predictions_{seed}"][:, :3], rtol=1e-12, atol=1e-13)
    people = score_people(meta, selected, target, predictions, scales, raw, hard)
    planned = selected.subject.nunique() if split == "train" else len(CFG["development_people"])
    contrasts, decision = interpret(people, planned)
    width = max(map(len, donors.values()), default=0)
    if len(selected):
        donor_rows = np.stack([
            np.pad(donors[i], (0, width - len(donors[i])), constant_values=-1) for i in selected.event_row
        ])
    else:
        donor_rows = np.empty((0, width), dtype=int)
    arrays = dict(target=target, predictions=predictions, fit_sd=scales, event_row=selected.event_row.to_numpy(),
                  anchor=selected.anchor.to_numpy(), native_source_raw_levels=levels[:, 0],
                  native_source_hard_leaves=bundle["leaves"], hard_ids=bundle["ids"],
                  donor_event_rows=donor_rows)
    return people, contrasts, decision, selected, opportunities, arrays


def make_cases(folder, seed, selected, arrays):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rng = np.random.default_rng(seed + CFG["margins"]["seed"])
    fixed_case, random_case = 0, int(rng.integers(1, len(selected)))
    target, estimates, scale = [arrays[k] for k in ("target", "predictions", "fit_sd")]
    losses = np.square((estimates[:, METHODS.index("hard")] - target) / scale).mean(1)
    excluded = np.isin(np.arange(len(selected)), [fixed_case, random_case])
    hardest = int(np.argmax(np.where(excluded, -np.inf, losses)))
    positions = [fixed_case, random_case, hardest]
    chosen = selected.iloc[positions].assign(case=["Fixed", "Random", "Difficult"])
    fig, axes = plt.subplots(3, 2, figsize=(9.7, 8.1), sharex=True, sharey="col", layout="constrained")
    time_slots = [1, 3, 5]
    for row, (i, event) in enumerate(zip(positions, chosen.itertuples(index=False), strict=True)):
        for color, ax in enumerate(axes[row]):
            ax.axhline(0, color=".7", lw=.7)
            ax.plot(time_slots, np.r_[0., target[i, color::2]], "k.-", label="Measured FpzAFz")
            for arm, label, style in (
                ("history", "Own-history baseline", "s:"),
                ("raw", "Measured adjacent continuous", "^--"),
                ("hard", "Hard S+O decoded continuous", "d-."),
                ("hard_donor", "Hard S+O matched donor", "x:"),
            ):
                ax.plot(time_slots, np.r_[0., estimates[i, METHODS.index(arm), color::2]], style, label=label)
            ax.set_title(f"{event.case} · {event.subject}/{event.record} · slot {event.anchor}")
            ax.set_ylabel(f"{c3.SUPPORT['colors'][color]} change, relative Hb")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds from anchor start")
    axes[0, 1].legend(fontsize=7)
    fig.suptitle(f"Optode-disjoint Hb · {folder.name} · seed {seed}")
    fig.savefig(folder / f"cases_{seed}.png", dpi=220)
    plt.close(fig)
    return chosen.assign(seed=seed)


def check_development_fit(config_digest, c3_digest):
    folder = OUT / "train"
    receipt = fixed.base.read(folder / "frozen_fit.json")
    done = fixed.base.read(folder / "summary.json")
    if (receipt["fit_split"] != "train" or receipt["config_sha256"] != config_digest
            or receipt["c3_summary_sha256"] != c3_digest or receipt["script_sha256"] != file_sha256(Path(__file__))
            or done["status"] != "completed" or not all(seed["c3_raw_repeats"] for seed in done["seeds"])):
        raise ValueError("the prospective training-fit receipt is absent or differs from the validated experiment")
    for seed in CFG["checkpoint_seeds"]:
        path = folder / f"models_{seed}.npz"
        if file_sha256(path) != receipt["fit_parameters_sha256"][str(seed)]:
            raise ValueError("frozen coefficient and scale file changed")
    return file_sha256(folder / "frozen_fit.json")


def run(split):
    prior, c3_digest = validate()
    config_digest = file_sha256(CONFIG)
    folder = OUT / split
    with owner_lock(folder), threadpool_limits(limits=CFG["threads"]):
        if (folder / "summary.json").exists():
            raise FileExistsError("preserve the existing Hb neighbor retention estimate")
        receipt = check_development_fit(config_digest, c3_digest) if split == "validation" else None
        torch.set_num_threads(CFG["threads"])
        begin = time.monotonic()
        (folder / "resolved.yaml").write_text(CONFIG.read_text())
        ledger = fixed.ledger()
        meta, levels, support = cohort(ledger, split, prior["lineage"])
        support.to_csv(folder / "event_support.csv", index=False)
        valid = support.data_valid.to_numpy()
        code, lineage = recorded_source(ledger, meta, split, prior)
        people, contrasts, planned, examples, decisions = [], [], [], [], []
        for seed, bundle in code.items():
            model_file = OUT / "train" / f"models_{seed}.npz"
            per_person, paired, decision, selected, optical_support, arrays = seed_score(
                meta, split, levels, valid, bundle, seed, model_file,
            )
            save_npz_atomic(folder / f"predictions_{seed}.npz", methods=np.asarray(METHODS),
                            ids=meta.id.to_numpy(dtype=str), **arrays)
            people.append(per_person.assign(seed=seed))
            contrasts.append(paired.assign(seed=seed))
            planned.append(optical_support.assign(seed=seed))
            scores = per_person.loc[per_person.status.eq("scored")].reindex(columns=METHODS)
            decisions.append(dict(decision, seed=seed, scored_anchors=len(selected),
                                  nmse=scores.mean().dropna().to_dict()))
            if len(selected) >= 3:
                examples.append(make_cases(folder, seed, selected, arrays))
        for name, tables in (("people", people), ("contrasts", contrasts), ("anchor_support", planned), ("cases", examples)):
            if tables:
                pd.concat(tables, ignore_index=True).to_csv(folder / f"{name}.csv", index=False)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        if split == "train":
            keys = {seed: file_sha256(folder / f"models_{seed}.npz") for seed in CFG["checkpoint_seeds"]}
            write_json(folder / "frozen_fit.json", dict(
                fit_split=split, fit_people=sorted(set(meta.subject)), fit_events=int(valid.sum()),
                script_sha256=file_sha256(Path(__file__)), config_sha256=config_digest, c3_summary_sha256=c3_digest,
                fit_parameters_sha256=keys, outcome_scale="weighted training-person SD per target level/color",
            ))
            receipt = file_sha256(folder / "frozen_fit.json")
        write_json(folder / "summary.json", dict(
            status="completed", experiment_id=CFG["experiment_id"], scope=CFG["scope"], scored_split=split,
            observed_people=int(meta.subject.nunique()), available_events=int(valid.sum()), planned_events=len(meta),
            seeds=decisions, lineage=lineage, frozen_fit_sha256=receipt, c3_summary_sha256=c3_digest,
            config_sha256=config_digest, script_sha256=file_sha256(Path(__file__)),
            wall_seconds=time.monotonic() - begin, user_cpu_seconds=usage.ru_utime,
            system_cpu_seconds=usage.ru_stime, peak_rss_mib=usage.ru_maxrss / 1024,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "validation"))
    run(parser.parse_args().split)
