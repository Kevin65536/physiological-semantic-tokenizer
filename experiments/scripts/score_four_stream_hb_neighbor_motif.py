"""Screen a fixed Hb motif against a measured target on separate optical hardware."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import yaml

import score_four_stream_motif_condition as previous
import score_four_stream_withheld_hb_region as optical
from score_four_stream_masked_physiology import folds
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


fixed = previous.fixed
CONFIG = previous.CONFIG.with_name("four_stream_hb_neighbor_motif_v1.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
SUPPORT = CFG["support"]
STARTS = np.arange(SUPPORT["anchor"]["first_slot"], SUPPORT["anchor"]["last_slot"] + 1)
MOTIF = tuple(SUPPORT["motif"])
FIT = CFG["fit"]
METHODS = (
    "history", "raw_source", "raw_donor_mean", "motif_actual", "motif_donor_mean",
    "motif_earlier", "motif_later", "motif_exact_null",
)
CONTRASTS = {
    "raw_over_history": ("history", "raw_source"),
    "raw_over_matched_donor": ("raw_donor_mean", "raw_source"),
    "motif_over_raw": ("raw_source", "motif_actual"),
    "motif_over_matched_donor": ("motif_donor_mean", "motif_actual"),
    "motif_over_earlier": ("motif_earlier", "motif_actual"),
    "motif_over_later": ("motif_later", "motif_actual"),
    "motif_over_exact_null": ("motif_exact_null", "motif_actual"),
}


def validate():
    previous.validate()
    optical.validate()
    if (fixed.ROOT / CFG["source"] != previous.OUT or CFG["scope"] != previous.CFG["scope"]
            or SUPPORT["task"] != previous.SUPPORT["task"] or SUPPORT["dataset"] != previous.SUPPORT["dataset"]
            or SUPPORT["source_site"] != previous.SUPPORT["hb_site"] or SUPPORT["target_site"] != optical.MIDDLE
            or SUPPORT["stream"] != "Hb-S" or MOTIF != previous.MOTIF or SUPPORT["seeds"] != previous.SEEDS
            or SUPPORT["unit"] != optical.CFG["target"]["unit"]
            or SUPPORT["colors"] != list(optical.COLORS) or SUPPORT["final_direction"] != [-1, 1]
            or SUPPORT["slot_seconds"] != 2 or STARTS.tolist() != list(range(3, 10))
            or SUPPORT["anchor"] != dict(first_slot=3, last_slot=9, previous_slots=3, duration_slots=3, context_slots=15)
            or FIT["offsets_slots"] != [-3, 3]):
        raise ValueError("neighboring Hb motif measurement contract changed")


def data():
    ledger = fixed.ledger()
    train = ledger.loc[ledger.split.eq("train")]
    if not train.index.equals(pd.RangeIndex(len(train))):
        raise ValueError("expected the verified public training token prefix")
    meta = previous.paired_records(train)
    retained_ledger = previous.OUT / "eligible_events.csv"
    pd.testing.assert_frame_equal(meta, pd.read_csv(retained_ledger), check_exact=False, atol=1e-8)
    recorded = fixed.base.read(previous.OUT / "summary.json")
    if recorded["status"] != "completed" or recorded["ledger_events"] != len(meta):
        raise ValueError("the prior complete anchor assay must be retained")
    panel_path = fixed.PANEL_DIR / "panel.json"
    panel_info = fixed.base.read(panel_path)
    if (panel_info["status"] != "completed"
            or panel_info["identity"]["ledger_sha256"] != file_sha256(fixed.PARENT / "events.csv")):
        raise ValueError("fixed input panel identity changed")
    panel = optical.native.Panel("train", panel_info["gains"])
    event_loc = pd.Index(panel.meta.id).get_indexer(meta.id)
    if (event_loc < 0).any():
        raise ValueError("one or more fixed public training events are unavailable")

    hw, support = None, []
    levels = np.full((len(meta), 2, 15, 2), np.nan)
    for n, event in enumerate(meta.itertuples(index=False)):
        sample = panel.reader[panel.index[event_loc[n]]]
        if (sample["id"] != event.id or sample["split"] != "train" or sample["partial"]
                or sample["unit"]["fnirs"] != SUPPORT["unit"] or sample["sample_rate_hz"]["fnirs"] != 10
                or sample["alignment"]["fnirs"]["actual_start_s"] != round(event.hb_start * 10) / 10):
            raise ValueError("target optical event, timing or unit changed")
        indices, assigned = optical.optical_identity(sample, (*optical.INPUT, *optical.EXTRA))
        selected = indices[[0, -1]]
        seen = [sample["channel_geometry"]["fnirs"][int(i)] for i in selected[:, 0]]
        xyz, _ = optical.native.coordinates(seen)
        chord = float(np.linalg.norm(xyz[0] - xyz[1]))
        if not np.isfinite(chord):
            raise ValueError("unknown source-target head geometry")
        identity = dict(optodes={site: assigned[site] for site in (*optical.INPUT, optical.MIDDLE)},
                        source_target_unit_sphere_chord=chord)
        if hw is not None and identity != hw:
            raise ValueError("optode geometry changed across required records")
        hw = identity
        raw = sample["fnirs"][selected]
        valid = (raw.shape == (2, 2, 300) and np.isfinite(raw).all()
                 and sample["valid_mask"]["fnirs"][selected].all())
        support.append(dict(event_row=n, id=event.id, subject=event.subject, record=event.record,
                            status="complete" if valid else "missing_optical_support"))
        if valid:
            levels[n] = raw.reshape(2, 2, 15, 20).mean(-1).swapaxes(-1, -2)

    family_map = fixed.base.read(fixed.PARENT / "summary.json")["family_training_alignment"][2]["mapping"]
    family, lineage = {}, {}
    for seed in SUPPORT["seeds"]:
        family[seed], lineage[seed] = previous.read_training_family(
            seed, len(train), len(ledger), meta.panel_index.to_numpy(), np.asarray(family_map))
        path = previous.OUT / f"state_anchor_{seed}.npz"
        with np.load(path, allow_pickle=False) as old:
            np.testing.assert_array_equal(old["family"], family[seed])
        lineage[seed]["historical_source_anchor_sha256"] = file_sha256(path)
    return meta, levels, pd.DataFrame(support), family, dict(
        panel=panel_info["identity"], training_ledger_sha256=file_sha256(retained_ledger),
        cache_verification_sha256=file_sha256(optical.native.CACHE / "verification.json"),
        topology=hw, vocabularies=lineage,
    )


def draw_null(args):
    seed, key, sequence, start = args
    sampler = previous.exact_transition_dwell_sampler(previous.run_blocks(sequence))
    rng = np.random.default_rng(np.random.SeedSequence([FIT["seed"], seed, key]))
    return sum(tuple(sampler(rng)[start:start + len(MOTIF)]) == MOTIF for _ in range(FIT["draw_count"]))


def support_rows(meta, family, valid):
    mask = previous.motif_mask(family, MOTIF)
    sources = previous.donor_pool(meta)
    rows, donors = [], {}
    for i, row in enumerate(meta.itertuples(index=False)):
        slots = STARTS[mask[i, STARTS]]
        start = int(slots[0]) if len(slots) else -1
        selected = sources[i][valid[sources[i]]]
        available = start >= 0 and valid[i] and len(selected) >= SUPPORT["minimum_matched_donors"]
        if available:
            donors[i] = selected
        rows.append(dict(
            event_row=i, id=row.id, subject=row.subject, record=row.record, condition=row.condition,
            anchor=start, hits=len(slots), donors=len(selected), data_valid=valid[i], eligible=available,
        ))
    counts = pd.DataFrame(rows)
    width = counts.groupby("subject").eligible.transform("sum")
    counts["scored"] = counts.eligible & width.ge(SUPPORT["minimum_anchors_per_person"])
    return mask, counts, donors


def coordinates(meta, levels):
    condition = meta.condition.map({"BL": 0, "MA": 1})
    if condition.isna().any():
        raise ValueError("unrecognized native condition")
    keyed = 7 * condition.to_numpy()[:, None] + np.arange(len(STARTS))
    phase = np.eye(2 * len(STARTS))[keyed]
    normalized = levels - levels[:, :, :2].mean(2, keepdims=True)
    history = normalized[:, 1][:, STARTS[:, None] + np.arange(-3, 0)].reshape(len(meta), len(STARTS), 6)
    source = normalized[:, 0][:, STARTS[:, None] + np.arange(3)].reshape(len(meta), len(STARTS), 6)
    measured = levels[:, 1][:, STARTS[:, None] + np.arange(3)]
    target = (measured[:, :, 1:] - measured[:, :, :1]).reshape(len(meta), len(STARTS), 4)
    return np.concatenate((phase, history), axis=-1), source, target


def weights(people):
    _, index, count = np.unique(people, return_inverse=True, return_counts=True)
    assigned = 1 / count[index]
    return assigned / assigned.mean()


def ridge(fit, target, query, weight):
    mean = np.average(fit, axis=0, weights=weight)
    sd = np.sqrt(np.average(np.square(fit - mean), axis=0, weights=weight))
    sd = np.where(sd > 1e-10, sd, 1)
    reg = Ridge(alpha=FIT["ridge_fraction"] * len(fit), solver="cholesky")
    reg.fit((fit - mean) / sd, target, sample_weight=weight)
    return reg.predict((query - mean) / sd)


def score(meta, coords, valid, mask, selected, donors, null_rate):
    context, raw, targets = coords
    measured = targets[selected.event_row, selected.anchor.to_numpy() - STARTS[0]]
    predictions = np.empty((len(selected), len(METHODS), 4))
    scales = np.empty_like(measured)
    roles, fold_scores = [], []
    for index, (train, hold) in enumerate(folds(np.flatnonzero(valid), meta.subject.to_numpy(), FIT["folds"])):
        fitting = meta.subject.iloc[train].unique()
        held = meta.subject.iloc[hold].unique()
        roles.extend(dict(subject=name, split=split, fold=index)
                     for split, names in (("fit", fitting), ("score", held)) for name in names)
        rows = np.flatnonzero(selected.subject.isin(held))
        if not len(rows):
            continue
        e = selected.event_row.to_numpy()[rows]
        starts = selected.anchor.to_numpy()[rows]
        slot = starts - STARTS[0]
        c_fit = context[train].reshape(-1, context.shape[-1])
        r_fit = raw[train].reshape(-1, raw.shape[-1])
        m_fit = mask[train][:, STARTS].reshape(-1, 1)
        y_fit = targets[train].reshape(-1, targets.shape[-1])
        exposure = weights(meta.subject.iloc[train].to_numpy().repeat(len(STARTS)))
        y_mean = np.average(y_fit, axis=0, weights=exposure)
        scale = np.sqrt(np.average(np.square(y_fit - y_mean), axis=0, weights=exposure))
        if not np.isfinite(scale).all() or min(scale) <= 0 or m_fit.min() == m_fit.max():
            raise ValueError("held forecast requires identified fitting target scales and both motif statuses")
        scales[rows] = scale
        norm_target = y_fit / scale
        c, r = context[e, slot], raw[e, slot]
        r_donor = np.stack([raw[donors[j], k].mean(0) for j, k in zip(e, slot, strict=True)])
        m_donor = np.array([mask[donors[j], k].mean() for j, k in zip(e, starts, strict=True)])
        motif_inputs = np.column_stack([np.ones(len(e)), m_donor, mask[e, starts - 3],
                                       mask[e, starts + 3], null_rate[rows]])
        h = ridge(c_fit, norm_target, c, exposure)[:, None]
        raw_queries = np.concatenate([np.column_stack((c, query)) for query in (r, r_donor)])
        r_prediction = ridge(np.column_stack((c_fit, r_fit)), norm_target, raw_queries, exposure)
        r_prediction = np.stack(np.split(r_prediction, 2), axis=1)
        m_queries = np.concatenate([np.column_stack((c, r, actual)) for actual in motif_inputs.T])
        motif_prediction = ridge(np.column_stack((c_fit, r_fit, m_fit)), norm_target, m_queries, exposure)
        motif_prediction = np.stack(np.split(motif_prediction, motif_inputs.shape[1]), axis=1)
        predictions[rows] = np.concatenate((h, r_prediction, motif_prediction), axis=1) * scale
        fold_scores.append(dict(fold=index, fit_people=len(fitting), score_people=len(held),
                                fit_events=len(train), scored_anchor_events=len(rows),
                                fitting_anchor_opportunities=len(train) * len(STARTS), fitting_hit_opportunities=int(m_fit.sum())))
    if not (np.isfinite(predictions).all() and np.isfinite(scales).all() and np.isfinite(measured).all()):
        raise ValueError("incomplete held-person prediction coverage")
    return measured, predictions, scales, pd.DataFrame(roles), pd.DataFrame(fold_scores)


def assess(selected, measured, predicted, scale):
    error = np.square((predicted - measured[:, None]) / scale[:, None])
    group = ["subject", "record"]
    loss = pd.DataFrame(error.mean(-1), columns=METHODS)
    for color, label in enumerate(SUPPORT["colors"]):
        loss[[f"{method}_{label}_nmse" for method in METHODS]] = error[..., color::2].mean(-1)
        native_se = np.square(predicted[..., color::2] - measured[:, None, color::2]).mean(-1)
        loss[[f"{method}_{label}_mse_native" for method in METHODS]] = native_se
    colors = measured[:, 2:]
    people = pd.concat(
        [selected[group].reset_index(drop=True), loss,
         pd.DataFrame(colors, columns=["final_HbO", "final_HbR"])], axis=1
    ).groupby(group).mean().groupby("subject").mean()
    people["both_signed"] = people.final_HbO.lt(0) & people.final_HbR.gt(0)
    rng = np.random.default_rng(FIT["seed"])
    gate = CFG["gate"]
    sample = rng.integers(len(people), size=(gate["bootstrap_draws"], len(people)))
    totals = []
    for name, (control, candidate) in CONTRASTS.items():
        differences = (people[control] - people[candidate]).to_numpy()
        people[name] = differences
        lower, upper = np.quantile(differences[sample].mean(1), [.025, .975])
        totals.append(dict(
            contrast=name, mean_delta_nmse=float(differences.mean()), people=len(people),
            positive_people=int((differences > 0).sum()), ci_low=float(lower), ci_high=float(upper),
            passes=bool(differences.mean() >= gate["mean_nmse_reduction"]
                        and np.mean(differences > 0) >= gate["positive_people_fraction"]),
        ))
    return people.reset_index(), pd.DataFrame(totals), error


def synthetic():
    rng = np.random.default_rng(FIT["seed"])
    meta = pd.DataFrame(
        [(person, "session_01", "MA", 61 * e, 61 * e) for person in range(10) for e in range(7)],
        columns=["subject", "record", "condition", "hb_start", "eeg_start"],
    )
    meta["id"] = meta.index.astype(str)
    family = np.zeros((len(meta), 15), dtype=np.uint8)
    for row in range(len(meta)):
        if row % 7 < 4:
            start = int(rng.choice(STARTS))
            family[row, start:start + 3] = MOTIF
    valid = np.ones(len(meta), dtype=bool)
    mask, rows, donors = support_rows(meta, family, valid)
    selected = rows.loc[rows.scored]
    history = rng.normal(0, 1, (len(meta), len(STARTS), 3))
    raw = rng.normal(0, 1, (len(meta), len(STARTS), 3))
    sign = np.array([-1, 1, -2, 2])
    noise = rng.normal(0, .1, (len(meta), len(STARTS), 4))
    planted = raw @ np.ones((3, 4)) + mask[:, STARTS, None] * sign * 3 + noise
    result = {}
    for name, target in (("planted", planted), ("independent", noise)):
        measured, prediction, scale, *_ = score(meta, (history, raw, target), valid, mask, selected, donors,
                                               np.zeros(len(selected)))
        people, contrasts, _ = assess(selected, measured, prediction, scale)
        pass_by_contrast = contrasts.set_index("contrast").passes.to_dict()
        result[name] = dict(contrasts=pass_by_contrast, people=len(people),
                            both_signed=int(people.both_signed.sum()))
    if not (result["planted"]["contrasts"]["raw_over_matched_donor"]
            and result["planted"]["contrasts"]["motif_over_raw"]
            and result["planted"]["contrasts"]["motif_over_exact_null"]
            and result["planted"]["both_signed"] >= 8
            and not result["independent"]["contrasts"]["motif_over_raw"]):
        raise ValueError("controlled software experiment failed the known signal/null")
    return result


def plot_examples(seed, selected, measured, predictions, error):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rng = np.random.default_rng(seed + FIT["seed"])
    fixed_case, random_case = 0, int(rng.integers(1, len(selected)))
    loss = error[:, METHODS.index("motif_actual")].mean(1)
    keep = np.arange(len(selected))
    worst = int(np.argmax(np.where(np.isin(keep, [fixed_case, random_case]), -np.inf, loss)))
    positions = [fixed_case, random_case, worst]
    examples = selected.iloc[positions].assign(selection=["Fixed", "Random", "Difficult"])
    fig, axes = plt.subplots(3, 2, figsize=(9, 8), sharex=True, sharey="col", layout="constrained")
    for row, (position, example) in enumerate(zip(positions, examples.itertuples(index=False), strict=True)):
        relative_start = -5 + 2 * example.anchor
        for color, ax in enumerate(axes[row]):
            time_s = [1, 3, 5]
            ax.axhline(0, color=".7", lw=.8)
            ax.plot(time_s, np.r_[0., measured[position, color::2]], "k.-", label="Measured FpzAFz")
            for arm, label, line in (
                ("history", "Own history + phase", "s--"), ("raw_source", "Measured adjacent source", "^-."),
                ("motif_actual", "Measured source + motif", "d:"),
                ("motif_exact_null", "Measured source + constrained null", "x:"),
            ):
                ax.plot(time_s, np.r_[0., predictions[position, METHODS.index(arm), color::2]], line, label=label)
            ax.set_title(f"{example.selection} · {example.subject}/{example.record} · {relative_start:+d} s")
            ax.set_ylabel(f"Change in {SUPPORT['colors'][color]}, relative Hb")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds from motif start")
    axes[0, 1].legend(fontsize=7)
    fig.suptitle(f"AF3Fp1 Hb-S [1, 3, 3] · separate optical target FpzAFz · seed {seed}")
    fig.savefig(OUT / f"cases_{seed}.png", dpi=220)
    plt.close(fig)
    return examples


def run():
    validate()
    with owner_lock(OUT), threadpool_limits(limits=CFG["resources"]["numerical_threads"]):
        if (OUT / "summary.json").exists():
            raise FileExistsError("completed or stopped neighbor motif evidence retained")
        start = time.monotonic()
        (OUT / "resolved.yaml").write_text(CONFIG.read_text())
        write_json(OUT / "synthetic.json", synthetic())
        meta, levels, sample_support, families, lineage = data()
        sample_support.to_csv(OUT / "event_support.csv", index=False)
        valid = sample_support.status.eq("complete").to_numpy()
        coords = coordinates(meta, levels)
        support_tables, fold_tables, fits, people_tables, contrast_tables, all_cases, choice = [], [], [], [], [], [], []
        target_inputs = {"event_id": meta.id.to_numpy(dtype=str), "measured_slot_levels": levels}
        for seed, family in families.items():
            mask, supports, donors = support_rows(meta, family, valid)
            selected = supports.loc[supports.scored].copy()
            n = selected.subject.nunique()
            outcome = dict(seed=seed, people=n, scored_anchors=len(selected),
                           observable_shape=False, raw_relation=False, hard_motif_increment=False)
            support_tables.append(supports.assign(seed=seed))
            if n < SUPPORT["minimum_supported_people"]:
                choice.append(dict(outcome, status="insufficient_matched_people"))
                continue
            args = [(seed, int(meta.panel_index.iloc[row.event_row]), family[row.event_row], row.anchor)
                    for row in selected.itertuples(index=False)]
            with ProcessPoolExecutor(max_workers=CFG["resources"]["workers"],
                                     mp_context=get_context("forkserver")) as worker:
                null_counts = np.fromiter(worker.map(draw_null, args, chunksize=8), dtype=int)
            null_rate = null_counts / FIT["draw_count"]
            selected["null_match_count"] = null_counts
            selected["null_changed_count"] = FIT["draw_count"] - null_counts
            outcome["informative_null_people"] = selected.loc[selected.null_changed_count.gt(0)].subject.nunique()
            measured, predicted, scale, roles, fold_scores = score(meta, coords, valid, mask, selected, donors, null_rate)
            people, contrasts, errors = assess(selected, measured, predicted, scale)
            raw = contrasts.contrast.str.startswith("raw_")
            outcome.update(
                status="scored", observable_shape=bool(people.both_signed.mean() >= CFG["gate"]["positive_people_fraction"]),
                raw_relation=bool(contrasts.loc[raw, "passes"].all()),
                hard_motif_increment=bool(contrasts.loc[~raw, "passes"].all() and
                                          outcome["informative_null_people"] >= SUPPORT["minimum_informative_null_people"]),
                signed_people=int(people.both_signed.sum()),
                final_HbO_native=float(people.final_HbO.mean()), final_HbR_native=float(people.final_HbR.mean()),
            )
            fold_tables.append(roles.assign(seed=seed))
            fits.append(fold_scores.assign(seed=seed))
            people_tables.append(people.assign(seed=seed))
            contrast_tables.append(contrasts.assign(seed=seed))
            all_cases.append(plot_examples(seed, selected, measured, predicted, errors).assign(seed=seed))
            target_inputs.update({
                f"event_row_{seed}": selected.event_row.to_numpy(),
                f"anchor_{seed}": selected.anchor.to_numpy(),
                f"target_{seed}": measured,
                f"fit_sd_{seed}": scale,
                f"predictions_{seed}": predicted,
                f"null_match_count_{seed}": null_counts,
                f"donor_event_rows_{seed}": np.array([
                    np.pad(donors[e], (0, max(map(len, donors.values())) - len(donors[e])), constant_values=-1)
                    for e in selected.event_row
                ]),
                f"family_{seed}": family,
            })
            choice.append(outcome)
        for name, frames in (("anchor_support", support_tables), ("fold_people", fold_tables), ("fold_support", fits),
                             ("people", people_tables), ("contrasts", contrast_tables), ("cases", all_cases)):
            if frames:
                pd.concat(frames, ignore_index=True).to_csv(OUT / f"{name}.csv", index=False)
        save_npz_atomic(OUT / "predictions.npz", methods=np.asarray(METHODS), **target_inputs)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        complete = all(x["status"] == "scored" for x in choice)
        raw_relation = complete and all(x["raw_relation"] for x in choice)
        shape = complete and all(x["observable_shape"] for x in choice)
        motif = complete and all(x["hard_motif_increment"] for x in choice)
        write_json(OUT / "summary.json", dict(
            status="completed" if complete else "insufficient_support", experiment_id=CFG["experiment_id"],
            scope=CFG["scope"], seeds=choice, raw_relation_each_seed=raw_relation,
            observable_shape_each_seed=shape, hard_increment_each_seed=motif, exploratory_replay=bool(shape and motif),
            planned_events=len(meta), available_events=int(valid.sum()), planned_people=int(meta.subject.nunique()),
            lineage=lineage, config_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(Path(__file__)),
            wall_seconds=time.monotonic() - start, user_cpu_seconds=usage.ru_utime,
            system_cpu_seconds=usage.ru_stime, peak_rss_mib=usage.ru_maxrss / 1024,
            child_cpu_seconds=(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime +
                               resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime),
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Run without reading measured inputs")
    args = parser.parse_args()
    if args.synthetic:
        validate()
        print(json.dumps(synthetic(), indent=2))
    else:
        run()
