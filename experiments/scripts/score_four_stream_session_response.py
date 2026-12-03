"""Screen cross-modal MA–BL task responses on disjoint halves of native training records."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import owner_lock
from score_four_stream_local_outage import reduced_rank_ridge
from score_four_stream_masked_physiology import folds, ridge_predictions, scale_inputs
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = fixed.BASE_CONFIG.with_name("four_stream_session_response_v2.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
SUPPORT = CFG["support"]
MEASURED = CFG["measurements"]
RECORDS = tuple(SUPPORT["records"])
HALVES = ("early", "late")
BASE = slice(*MEASURED["baseline_slots"])
E_SLOTS = slice(*MEASURED["eeg"]["score_slots"])
H_SLOTS = slice(*MEASURED["hb"]["score_slots"])
REFS = tuple(CFG["controls"]["primary_references"])
STABLE_REFS = tuple(CFG["controls"]["secondary_references_for_other_session_source"])
METHODS = ("paired", *REFS, "mirror")
HB = ("HbO", "HbR")
RIDGE = CFG["fit"]["ridge_fraction"]


def validate():
    pairs = [MEASURED["eeg"]["frontal"] + MEASURED["eeg"]["central"], MEASURED["hb"]["frontal"]]
    prior = fixed.expanded.CFG["sites"][SUPPORT["task"]]
    if (CFG["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")
            or fixed.ROOT / CFG["panel"] != fixed.PANEL_DIR or SUPPORT["task"] != "mental_arithmetic"
            or pairs != [prior[0], prior[1][:2]] or SUPPORT["epoch"] != dict(anchor_s=-5, slot_s=2, slots=15)
            or SUPPORT["early_blocks"] != [0, 1, 2, 3] or SUPPORT["late_blocks"] != [5, 6, 7, 8, 9]
            or CFG["fit"] != dict(person_folds=3, ridge_fraction=0.1, residual_rank=1)
            or CFG["controls"]["shift_slots"] != [-3, 3] or "mirror" in REFS or "central" not in REFS
            or E_SLOTS != slice(4, 7) or H_SLOTS != slice(6, 10)):
        raise ValueError("MA–BL session response contract changed")


def pair_records(ledger):
    """Assign native MA/BL randomized pairs and check full-window separation across halves."""
    chosen, checks = {}, []
    task = ledger[ledger.task.eq(SUPPORT["task"])].copy()
    if set(task.split) != {"train"} or set(task.record) != set(RECORDS) or set(task.condition) != {"MA", "BL"}:
        raise ValueError("expected a verified training-only MA native event ledger")
    task["block"] = task.event // 2
    for (person, record), meta in task.groupby(["subject", "record"], sort=True):
        groups = {}
        for b, pair in meta.groupby("block", sort=True):
            if len(pair) == 2:
                if set(pair.condition) != {"MA", "BL"} or set(pair.event) != {2 * b, 2 * b + 1}:
                    raise ValueError("native pair must contain one MA and one BL")
                groups[b] = pair.set_index("condition").loc[["MA", "BL"]]
        halves = [[groups[b] for b in SUPPORT[f"{half}_blocks"] if b in groups] for half in HALVES]
        joins = [pd.concat(h) if h else meta.iloc[:0] for h in halves]
        clocks = ["eeg_start", "hb_start"]
        gap = joins[1][clocks].min() - joins[0][clocks].max()
        valid = (min(map(len, halves)) >= SUPPORT["minimum_complete_blocks_per_half"]
                 and gap.ge(SUPPORT["minimum_cross_half_clock_separation_s"]).all())
        checks.append(dict(subject=person, record=record, early=len(halves[0]), late=len(halves[1]),
                           eeg_distance_s=gap["eeg_start"], hb_distance_s=gap["hb_start"], half_supported=valid))
        if valid:
            chosen[person, record] = halves
    frame = pd.DataFrame(checks)
    frames = frame.groupby("subject").half_supported.transform("sum")
    frame["admitted"] = frame.half_supported & frames.ge(SUPPORT["minimum_records_per_person"])
    selected = {(s, r): chosen[s, r] for s, r in frame.loc[frame.admitted, ["subject", "record"]].itertuples(index=False)}
    if len(selected) == 0:
        raise ValueError("no repeated qualified session support")
    return selected, frame


def baseline_response(values):
    return values - values[..., BASE].mean(-1, keepdims=True)


def summarize_block_responses(responses, pairs):
    # One signed matched contrast per native block before the half average.
    return (responses[pairs[:, 0]] - responses[pairs[:, 1]]).mean(0)


def training_responses():
    fixed.validate()
    meta = fixed.ledger()
    train = meta[meta.split.eq("train")]
    records, coverage = pair_records(train)
    expected_events = [event for halves in records.values() for blocks in halves for pair in blocks for event in pair.id]
    if len(set(expected_events)) != len(expected_events):
        raise ValueError("events reused across source/score halves")
    path = fixed.PANEL_DIR / "train.npz"
    record = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    if (record["status"] != "completed" or record["identity"]["schema"] != "fixed_expanded_four_site_v1"
            or record["identity"]["ledger_sha256"] != file_sha256(fixed.PARENT / "events.csv")):
        raise ValueError("retained training panel identity changed")
    with np.load(path, allow_pickle=False) as values:
        np.testing.assert_array_equal(values["events"], train.id)
        take = pd.Index(train.id).get_indexer(expected_events)
        if (take < 0).any():
            raise ValueError("selected event is absent from training arrays")
        eeg, hb, scale = [torch.from_numpy(values[name][take]) for name in ("eeg", "hb", "scale")]
    eeg = eeg * scale[:, 0, :, None, None]
    hb = hb * (scale[:, 1, :, None, None] / record["gains"][SUPPORT["task"]])
    theta = eeg_residual_band_energy(eeg, [MEASURED["eeg"]["theta_hz"]]).squeeze(-1)
    theta = baseline_response((10 * theta.clamp_min(1e-20).log10()).numpy())
    hb_colors = hb[:, :2].reshape(len(hb), 2, 15, 20, 2).mean(dim=3).permute(0, 1, 3, 2)
    blood = baseline_response(hb_colors.numpy())
    k = 0
    descriptions, e, h, widths, order = [], [], [], [], []
    for i, ((person, rec), halves) in enumerate(records.items()):
        row_e, row_h, row_n, row_o = [], [], [], []
        for half, blocks in enumerate(halves):
            ids = np.arange(k, k + 2 * len(blocks)).reshape(-1, 2)
            row_e.append(summarize_block_responses(theta, ids))
            row_h.append(summarize_block_responses(blood, ids))
            row_n.append(len(blocks))
            row_o.append(np.mean([b.loc["MA", "event"] < b.loc["BL", "event"] for b in blocks]))
            for c, block in enumerate(blocks):
                for condition, event in block.iterrows():
                    descriptions.append(dict(record_index=i, subject=person, record=rec, half=half,
                                             block=int(event.block), within_half_pair=c, condition=condition, id=event.id))
            k += ids.size
        e.append(row_e)
        h.append(row_h)
        widths.append(row_n)
        order.append(row_o)
    rec_meta = pd.DataFrame(records.keys(), columns=["subject", "record"])
    identity = dict(panel=record["identity"], train_array_sha256=file_sha256(path),
                    source_sha256=file_sha256(Path(__file__)), config_sha256=file_sha256(CONFIG))
    return rec_meta, np.array(e), np.array(h), np.array(widths), np.array(order), coverage, pd.DataFrame(descriptions), identity


def pack(meta, eeg, hb, widths, order):
    cohort = meta.iloc[np.repeat(np.arange(len(meta)), 2)].reset_index(drop=True)
    cohort["target_half"] = np.tile([0, 1], len(meta))
    y = hb[..., H_SLOTS].reshape(len(cohort), -1).astype(float)
    target_half = cohort.target_half.to_numpy()
    source_eeg = eeg[:, ::-1].reshape(len(cohort), 4, 15)
    own_hb = hb[:, ::-1, ..., H_SLOTS].reshape(len(cohort), -1).astype(float)
    history = [hb[meta.subject.eq(r.subject) & meta.record.ne(r.record), ..., H_SLOTS].mean(axis=(0, 1))
               for r in meta.itertuples(index=False)]
    other_hb = np.repeat(np.stack(history).reshape(len(meta), -1), 2, axis=0)
    nuisance = np.column_stack([target_half, widths.reshape(-1), widths[:, ::-1].reshape(-1),
                                order.reshape(-1), order[:, ::-1].reshape(-1)])
    return cohort, y, source_eeg, own_hb, other_hb, nuisance


def frontal(values):
    return values[..., E_SLOTS].reshape(len(values), -1).astype(float)


def query_sources(cohort, eeg, held, evaluation_people):
    """Keep one prediction per real replacement and its fixed target row."""
    p = cohort.subject.to_numpy()
    r = cohort.record.to_numpy()
    h = cohort.target_half.to_numpy()
    q = eeg[held]
    query = dict(paired=(held, frontal(q[:, :2])), central=(held, frontal(q[:, 2:])),
                 mirror=(held, frontal(q[:, [1, 0]])))
    for name, shift in zip(("time_minus_3", "time_plus_3"), CFG["controls"]["shift_slots"], strict=True):
        query[name] = held, frontal(np.roll(q[:, :2], shift, axis=-1))
    matching = {
        "wrong_session": [np.flatnonzero((p == p[i]) & (r != r[i]) & (h == h[i])) for i in held],
        "wrong_person_same_ordinal": [np.flatnonzero((p != p[i]) & (r == r[i]) & (h == h[i]) &
                                                    np.isin(p, evaluation_people)) for i in held],
    }
    for name, donors in matching.items():
        counts = list(map(len, donors))
        if min(counts) < 1:
            raise ValueError(f"a fixed held record has no {name} donor")
        query[name] = np.repeat(held, counts), frontal(eeg[np.concatenate(donors), :2])
    return query, matching


def ridge(x, y, fit, rows):
    x = scale_inputs(x[fit], x)
    return ridge_predictions(x[fit], y[fit], x[rows], [RIDGE])[0]


def fit_pair_model(context, theta, y, fit, queries):
    context = scale_inputs(context[fit], context)
    x = scale_inputs(theta[fit], theta[fit])
    query_rows = np.concatenate([rows for rows, _ in queries.values()])
    targets = ridge_predictions(context[fit], y[fit], context[np.r_[fit, query_rows]], [RIDGE])[0]
    template = ridge_predictions(context[fit], x, context[np.r_[fit, query_rows]], [RIDGE])[0]
    query = np.concatenate([scale_inputs(theta[fit], features) for _, features in queries.values()])
    residual = reduced_rank_ridge(x - template[:len(fit)], y[fit] - targets[:len(fit)],
                                  query - template[len(fit):], RIDGE)
    result = targets[len(fit):] + residual
    splits = np.cumsum([len(rows) for rows, _ in queries.values()])
    return dict(zip(queries, np.split(result, splits[:-1]), strict=True))


def fold_prediction(data, training_people, evaluation_people):
    cohort, y, eeg, own_hb, other_hb, nuisance = data
    theta = frontal(eeg[:, :2])
    owned = nuisance, own_hb, other_hb
    context = np.column_stack(owned)
    # Same-width quadratic expansion on measured Hb features.
    columns = np.linspace(nuisance.shape[1], context.shape[1] - 1, theta.shape[1], dtype=int)
    out = []
    trial_donors = []
    for record in RECORDS:
        fit = np.flatnonzero(cohort.subject.isin(training_people) & cohort.record.ne(record))
        held = np.flatnonzero(cohort.subject.isin(evaluation_people) & cohort.record.eq(record))
        if not len(held):
            continue
        sd = y[fit].std(0)
        if not (np.isfinite(sd) & (sd > 0)).all():
            raise ValueError("missing fitted Hb contrast variance")
        normalized = y / sd
        queries, donor_map = query_sources(cohort, eeg, held, evaluation_people)
        estimated = fit_pair_model(context, theta, normalized, fit, queries)
        sampled = scale_inputs(context[fit], context)
        baselines = dict(cohort_template=nuisance, eeg_only=np.column_stack((nuisance, theta)),
                         hb_same_half=np.column_stack((nuisance, own_hb)),
                         hb_other_sessions=np.column_stack((nuisance, other_hb)), hb_both=context,
                         hb_capacity=np.column_stack((sampled, sampled[:, columns] ** 2)))
        estimated.update({name: ridge(values, normalized, fit, held) for name, values in baselines.items()})
        out.append((held, sd, estimated, {name: rows for name, (rows, _) in queries.items()}))
        trial_donors.extend((name, int(i), int(j)) for name, values in donor_map.items()
                            for i, donors in zip(held, values, strict=True) for j in donors)
    return out, trial_donors


def evaluate(meta, eeg, hb, widths, order):
    values = pack(meta, eeg, hb, widths, order)
    cohort, y, *_ = values
    assignments = folds(np.arange(len(meta)), meta.subject.to_numpy(), CFG["fit"]["person_folds"])
    n = len(cohort)
    prediction = np.full((n, len(METHODS), y.shape[1]), np.nan)
    error = np.full_like(prediction, np.nan)
    units = np.full_like(prediction, np.nan)
    scale = np.full((n, y.shape[1]), np.nan)
    donor_rows = []
    with ThreadPoolExecutor(max_workers=CFG["resources"]["workers"]) as executor:
        jobs = [executor.submit(fold_prediction, values, meta.subject.iloc[fit].unique(),
                                meta.subject.iloc[held].unique()) for fit, held in assignments]
        for job in jobs:
            batches, donors = job.result()
            donor_rows.extend(donors)
            for held, sd, estimates, rows in batches:
                scale[held] = sd
                for method, pred in estimates.items():
                    idx = rows.get(method, held)
                    m = METHODS.index(method)
                    residual = pred - y[idx] / sd
                    for k in held:
                        at = idx == k
                        prediction[k, m] = pred[at].mean(0) * sd
                        error[k, m] = (residual[at] ** 2).mean(0)
                        units[k, m] = np.abs(residual[at] * sd).mean(0)
    if not all(np.isfinite(x).all() for x in (prediction, error, units, scale)):
        raise ValueError("incomplete crossed participant and session holdout")
    return cohort, y, dict(prediction=prediction, nmse=error, native_mae=units, sd=scale), donor_rows


def differences(cohort, fields):
    shape = (len(cohort), len(METHODS), 2, 2, H_SLOTS.stop - H_SLOTS.start)
    error, native = (fields[key].reshape(shape) for key in ("nmse", "native_mae"))
    rows = []
    for subject, same in cohort.groupby("subject"):
        for color in ("both", *HB):
            take = slice(None) if color == "both" else slice(HB.index(color), HB.index(color) + 1)
            for i, method in enumerate(METHODS):
                rows.append(dict(subject=subject, records=same.record.nunique(), color=color, method=method,
                                 nmse=float(error[same.index, i, :, take].mean()),
                                 native_mae=float(native[same.index, i, :, take].mean())))
    people = pd.DataFrame(rows)
    contrast = []
    hypotheses = {"H_record": ("paired", (*REFS, "mirror")), "H_person": ("wrong_session", STABLE_REFS)}
    g = CFG["gate"]
    for color, table in people.groupby("color", sort=False):
        by_method = table.pivot(index="subject", columns="method", values="nmse")
        for hypothesis, (candidate, references) in hypotheses.items():
            for control in references:
                d = by_method[control] - by_method[candidate]
                patients = len(d)
                improved = int(d.gt(0).sum())
                contrast.append(dict(hypothesis=hypothesis, color=color, control=control, candidate=candidate,
                                     people=patients, positive_people=improved, mean_delta_nmse=float(d.mean()),
                                     median_delta_nmse=float(d.median()),
                                     passes=bool(d.mean() >= g["minimum_nmse_reduction"] and
                                                 improved / patients >= g["positive_people_fraction"])))
    contrast = pd.DataFrame(contrast)
    record_gate = contrast.query("hypothesis == 'H_record' and color == 'both' and control in @REFS")
    stable_gate = contrast.query("hypothesis == 'H_person' and color == 'both'")
    return people, contrast, dict(
        admitted=bool(len(record_gate) == len(REFS) and record_gate.passes.all()),
        stable_person=bool(len(stable_gate) == len(STABLE_REFS) and stable_gate.passes.all()),
    )


def split_half_reliability(meta, eeg, hb, widths):
    """Measure each modality's own repeatability before making a cross-modal claim."""
    modalities = {"eeg_theta_dB": eeg[:, :, :2, E_SLOTS],
                  "relative_HbO": hb[:, :, :, 0, H_SLOTS], "relative_HbR": hb[:, :, :, 1, H_SLOTS]}
    rows = []
    for record, info in enumerate(meta.itertuples(index=False)):
        other = np.flatnonzero(meta.subject.eq(info.subject) & meta.record.ne(info.record))
        for key, values in modalities.items():
            same = np.square(values[record, 0] - values[record, 1]).mean()
            alt = np.square(values[record] - values[other, ::-1]).reshape(len(other), -1).mean()
            rows.append(dict(subject=info.subject, record=info.record, other_records=len(other),
                             early_pairs=int(widths[record, 0]), late_pairs=int(widths[record, 1]), modality=key,
                             within_record_split_mse=float(same), other_record_opposite_half_mse=float(alt)))
    by_record = pd.DataFrame(rows)
    by_person = by_record.groupby(["subject", "modality"], sort=False).agg(
        records=("record", "size"), within_record_split_mse=("within_record_split_mse", "mean"),
        other_record_opposite_half_mse=("other_record_opposite_half_mse", "mean"),
    ).reset_index()
    for key in ("within_record_split", "other_record_opposite_half"):
        by_person[key + "_rmse"] = np.sqrt(by_person[key + "_mse"])
    return by_record, by_person


def synthetic():
    rng = np.random.default_rng(1201)
    n = 16 * 3
    meta = pd.DataFrame(dict(subject=np.repeat([f"p{i:02d}" for i in range(16)], 3), record=np.tile(RECORDS, 16)))
    person = rng.normal(size=(16, 1)).repeat(3, axis=0)
    record = rng.normal(size=(n, 1))
    signal = record + .3 * person
    private = (1.5 * rng.normal(size=(n, 1)) + person)[:, :, None]
    widths = np.tile([4, 5], (n, 1))
    order = rng.uniform(.2, .8, size=(n, 2))
    eeg = rng.normal(0, .24, (n, 2, 4, 15))
    hb = rng.normal(0, .52, (n, 2, 2, 2, 15))
    eeg_plant = eeg.copy()
    eeg_plant[:, :, 0, E_SLOTS] += signal[:, :, None] * np.array([1.4, 2.3, 1.7])
    # A planted between-half drift reverses the Hb perturbation along the
    # shared direction. EEG preserves the record-level value that resolves it.
    hemodynamic = (signal + rng.normal(0, .9, (n, 1)) * np.array([1, -1]))[:, :, None]
    hb[:, :, 0, 0, H_SLOTS] += hemodynamic * np.array([1.8, 2.9, 2.6, 1.9])
    hb[:, :, 1, 0, H_SLOTS] += hemodynamic * np.array([.9, 1.0, .7, .3])
    hb[:, :, 0, 1, H_SLOTS] -= hemodynamic * np.array([.9, 1.2, .7, .6])
    hb[:, :, 1, 1, H_SLOTS] -= hemodynamic * np.array([.4, .6, .5, .4])
    hb[:, :, 0, 0, H_SLOTS] += private * np.array([.5, 1.1, 1.4, 1.7])
    hb[:, :, 1, 0, H_SLOTS] += private * np.array([.5, .8, 1.4, 1.7])
    hb[:, :, 0, 1, H_SLOTS] += private * np.array([.5, .8, 1.1, 1.5])
    hb[:, :, 1, 1, H_SLOTS] += private * np.array([.05, .1, .9, 1.3])
    checks = {}
    for key, x in (("planted_record_response", eeg_plant), ("independent_response", eeg)):
        cohort, _, fields, _ = evaluate(meta, x, hb, widths, order)
        _, contrasts, verdict = differences(cohort, fields)
        checks[key] = dict(**verdict, contrasts=contrasts.query("color == 'both'").to_dict("records"))
    if not checks["planted_record_response"]["admitted"] or checks["independent_response"]["admitted"]:
        failure = [(row["control"], round(row["mean_delta_nmse"], 3), row["positive_people"])
                   for row in checks["planted_record_response"]["contrasts"]
                   if row["hypothesis"] == "H_record" and row["control"] in REFS and not row["passes"]]
        raise AssertionError(f"MA session response controls failed: planted={failure}, "
                             f"independent={checks['independent_response']['admitted']}")
    return checks


def render(cohort, y, fields, eeg):
    import matplotlib.pyplot as plt

    cases = [0, int(np.random.default_rng(1201).choice(np.arange(1, len(cohort))))]
    difficult = fields["nmse"][:, METHODS.index("hb_both")].mean(1)
    cases.append(next(i for i in np.argsort(-difficult, kind="stable") if i not in cases))
    time_h = 2 * np.arange(H_SLOTS.start, H_SLOTS.stop) - 4
    time_e = 2 * np.arange(15) - 4
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.2), layout="constrained")
    for j, i in enumerate(cases):
        row = cohort.iloc[i]
        header = f"{row.subject} {row.record} · {HALVES[row.target_half]} scored"
        ax, other = axes[j]
        for p, name in enumerate(MEASURED["eeg"]["frontal"]):
            ax.plot(time_e, eeg[i, p], ("o-", "s--")[p], ms=2.5, label=name)
        ax.axvspan(3, 9, alpha=.16, color="#839096")
        ax.set(xlabel="Source half time since event marker (s)", ylabel="MA−BL theta (dB)", title=header)
        ax.legend(fontsize=8)
        colors = ("#087e8b", "#ad523f")
        data = y[i].reshape(2, 2, -1)[0]
        for k, chromophore in enumerate(HB):
            other.plot(time_h, data[k], "o-", color=colors[k], label=f"{chromophore} measured")
            for m, style in (("paired", "s--"), ("hb_both", "^:"), ("wrong_session", "d-.")):
                estimate = fields["prediction"][i, METHODS.index(m)].reshape(2, 2, -1)[0, k]
                other.plot(time_h, estimate, style, ms=3, color=colors[k],
                           label=f"{chromophore} {m.replace('_', ' ')}")
        other.set(xlabel="Other half time since event marker (s)", ylabel="MA−BL relative Hb", title="AF3Fp1, two colors")
    axes[0, 1].legend(fontsize=7, ncol=2)
    fig.suptitle("MA task-response complement by native recording · held training people and session ordinal")
    fig.savefig(OUT / "examples.png", dpi=190)
    plt.close(fig)
    return {tag: dict(subject=cohort.subject.iloc[i], record=cohort.record.iloc[i], target_half=HALVES[
        cohort.target_half.iloc[i]]) for tag, i in zip(("fixed", "random", "difficult"), cases, strict=True)}


def run():
    with owner_lock(OUT):
        if (OUT / "summary.json").exists():
            raise ValueError("preserve the completed dated admission")
        start = time.monotonic()
        meta, eeg, hb, widths, order, coverage, events, identity = training_responses()
        write_json(OUT / "resolved.json", dict(config=CFG, identity=identity))
        cohort, y, fields, donors = evaluate(meta, eeg, hb, widths, order)
        people, contrasts, verdict = differences(cohort, fields)
        repeat_records, repeat_people = split_half_reliability(meta, eeg, hb, widths)
        for name, table in [("support", coverage), ("events", events), ("record_halves", cohort), ("people", people),
                            ("contrasts", contrasts), ("split_half_records", repeat_records),
                            ("split_half_people", repeat_people)]:
            table.to_csv(OUT / f"{name}.csv", index=False)
        pd.DataFrame(donors, columns=["arm", "held_record_half_row", "source_record_half_row"]).to_csv(
            OUT / "donors.csv", index=False,
        )
        eeg_other_half = eeg[:, ::-1].reshape(len(cohort), 4, 15)
        save_npz_atomic(OUT / "predictions.npz", method=np.asarray(METHODS), measured=y, eeg=eeg_other_half,
                        half_source_counts=widths[:, ::-1].reshape(-1), **fields)
        write_json(OUT / "summary.json", dict(status="completed", **verdict, events=len(events), records=len(meta),
                                             people=meta.subject.nunique(), metadata_records=len(coverage),
                                             cases=render(cohort, y, fields, eeg_other_half),
                                             elapsed_wall_s=time.monotonic() - start))
        print(json.dumps(fixed.base.read(OUT / "summary.json")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "train_oof"))
    args = parser.parse_args()
    validate()
    torch.set_num_threads(CFG["resources"]["threads"])
    if args.stage == "synthetic":
        print(json.dumps(synthetic(), indent=2))
    else:
        run()


if __name__ == "__main__":
    main()
