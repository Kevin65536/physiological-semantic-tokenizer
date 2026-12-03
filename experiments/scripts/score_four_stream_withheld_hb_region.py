"""Audit MA response reliability at withheld native optical pairs before fitting EEG."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

import run_all_channel_span as native
import score_four_stream_session_response as original
from run_dual_component_tokenizer import owner_lock
from score_four_stream_masked_physiology import folds, scale_inputs
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = native.ROOT
CONFIG = native.CONFIG.with_name("four_stream_withheld_hb_region_v2.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = ROOT / CFG["output"]
LEFT, RIGHT = tuple(CFG["target"]["left"]), tuple(CFG["target"]["right"])
MIDDLE = CFG["target"]["middle"]
INPUT = tuple(original.fixed.expanded.CFG["sites"]["mental_arithmetic"][1])
EXTRA = (*LEFT, *RIGHT, MIDDLE)
COLORS = ("HbO", "HbR")
ENDPOINTS = ("old_left", "old_right", "region_mean", "left_minus_right", "midline_technical")
CONTROL = ("cohort_template", "hb_same_record", "hb_other_sessions", "hb_both", "hb_capacity")


def validate():
    original.validate()
    if (CFG["scope"] != original.CFG["scope"] or ROOT / CFG["original_response"] != original.CONFIG
            or CFG["support"] != dict(people=11, person_records=32, events=574, window_seconds=30,
                                      slot_seconds=2, hb_rate_hz=10)
            or CFG["reliability"]["gate"] != original.CFG["gate"]
            or CFG["crossmodal"]["development_access"] != "forbidden"
            or len(set((*INPUT, *EXTRA))) != 11 or len(LEFT) != 3 or len(RIGHT) != 3):
        raise ValueError("withheld Hb response contract drift")


def optical_identity(sample, pairs):
    names = sample["channel_names"]["fnirs"]
    indices = np.array([[names.index(f"{name}_{color}") for color in COLORS] for name in pairs])
    geometry = sample["channel_geometry"]["fnirs"]
    info = [(geometry[o], geometry[r]) for o, r in indices]
    source, detector = [], []
    for name, (o, r) in zip(pairs, info, strict=True):
        for key in ("source_index", "detector_index", "x", "y", "z"):
            if o[key] is None or o[key] != r[key] or not np.isfinite(o[key]):
                raise ValueError("inconsistent measured optical pair identity")
        if (o["base_channel_name"], r["base_channel_name"]) != (name, name):
            raise ValueError("geometry channel alias changed")
        source.append(int(o["source_index"]))
        detector.append(int(o["detector_index"]))
    shared = [s in source[:len(INPUT)] or d in detector[:len(INPUT)]
              for s, d in zip(source[len(INPUT):], detector[len(INPUT):], strict=True)]
    if shared != [True] * 6 + [False]:
        raise ValueError("frontal shared optical hardware support changed")
    return indices, dict(zip(pairs, zip(source, detector, strict=True), strict=True))


def contrast_features(wave):
    if wave.shape != (11, 2, 300) or not np.isfinite(wave).all():
        raise ValueError("expected 11 pairs, two measured colors and 300 synchronized Hb samples")
    slots = wave.reshape(11, 2, 15, 20).mean(-1, dtype=np.float64)
    response = original.baseline_response(slots)[..., original.H_SLOTS]
    visible = response[:len(INPUT)]
    outside = response[len(INPUT):]
    endpoints = np.stack([visible[0], visible[1], outside.mean(0),
                         outside[:3].mean(0) - outside[3:6].mean(0), outside[-1]])
    return visible, endpoints


def measured_responses():
    original.fixed.validate()
    trail = original.fixed.ledger().query("split == 'train'")
    rows, _ = original.pair_records(trail)
    previous = original.OUT / "events.csv"
    prior = pd.read_csv(previous, usecols=["id", "subject", "record", "half"])
    gains = original.fixed.base.read(original.fixed.PANEL_DIR / "panel.json")["gains"]
    panel = native.Panel("train", gains)
    positions = pd.Index(panel.meta.id)
    meta = pd.DataFrame(rows.keys(), columns=["subject", "record"])
    visible, target, widths, order, ids = [], [], [], [], []
    topology = None
    for halves in rows.values():
        measured = []
        numbers, proportions = [], []
        for blocks in halves:
            block_pairs = []
            numbers.append(len(blocks))
            proportions.append(np.mean([b.loc["MA", "event"] < b.loc["BL", "event"] for b in blocks]))
            for block in blocks:
                response = []
                for event in block.id:
                    offset = positions.get_loc(event)
                    sample = panel.reader[panel.index[offset]]
                    if (sample["id"] != event or sample["split"] != "train" or sample["partial"]
                            or sample["sample_rate_hz"]["fnirs"] != 10
                            or sample["unit"]["fnirs"] != CFG["target"]["unit"]):
                        raise ValueError(f"measured response identity changed at {event}")
                    index, current = optical_identity(sample, (*INPUT, *EXTRA))
                    if not sample["valid_mask"]["fnirs"][index].all():
                        raise ValueError(f"missing selected pair support at {event}")
                    if topology is not None and topology != current:
                        raise ValueError("inconsistent montage topology across required records")
                    topology = current
                    response.append(contrast_features(sample["fnirs"][index]))
                    ids.append(event)
                block_pairs.append([m - b for m, b in zip(*response, strict=True)])
            measured.append([np.mean(part, axis=0) for part in zip(*block_pairs, strict=True)])
        one, two = zip(*measured, strict=True)
        visible.append(one)
        target.append(two)
        widths.append(numbers)
        order.append(proportions)
    if (len(meta) != 32 or meta.subject.nunique() != 11 or len(ids) != 574 or len(set(ids)) != len(ids)
            or list(prior.id) != ids):
        raise ValueError("withheld response did not retain all original A6 events")
    return meta, np.asarray(visible), np.asarray(target), np.asarray(widths), np.asarray(order), topology, prior


def opposite_pairs(meta):
    person = meta.subject.to_numpy()
    rec = meta.record.to_numpy()
    others = [np.flatnonzero((person == p) & (rec != r)) for p, r in zip(person, rec, strict=True)]
    if min(map(len, others)) < 1:
        raise ValueError("same-person wrong-record donor required")
    row = np.arange(len(meta) * 2)
    opposite = row ^ 1
    donors = [2 * others[i // 2] + opposite[i] % 2 for i in row]
    return opposite, donors


def reliability(meta, visible, target, widths, order):
    n = len(meta) * 2
    rows, donors = opposite_pairs(meta)
    known = visible.reshape(n, -1)
    y = target.reshape(n, -1)
    cohort = meta.iloc[np.repeat(np.arange(len(meta)), 2)].reset_index(drop=True)
    cohort["half"] = np.arange(n) % 2
    history = np.stack([known[q].mean(0) for q in donors])
    nuisance = np.column_stack([cohort.half, widths.ravel(), widths[:, ::-1].ravel(),
                                order.ravel(), order[:, ::-1].ravel()])
    context = np.column_stack([nuisance, known[rows], history])
    scale = np.full_like(y, np.nan, dtype=float)
    predictions = {name: np.full_like(scale, np.nan) for name in CONTROL}
    assignments = folds(np.arange(len(meta)), meta.subject.to_numpy(), original.CFG["fit"]["person_folds"])
    for fitting, evaluation in assignments:
        fit_people, eval_people = meta.subject.iloc[fitting], meta.subject.iloc[evaluation]
        for record in original.RECORDS:
            fit = np.flatnonzero(cohort.subject.isin(fit_people) & cohort.record.ne(record))
            held = np.flatnonzero(cohort.subject.isin(eval_people) & cohort.record.eq(record))
            if not len(held):
                continue
            sd = y[fit].std(0)
            if not (np.isfinite(sd) & (sd > 0)).all():
                raise ValueError("all held outcomes require positive fitting variance")
            scale[held] = sd
            standardized = scale_inputs(context[fit], context)
            columns = np.linspace(nuisance.shape[1], context.shape[1] - 1,
                                  2 * (original.E_SLOTS.stop - original.E_SLOTS.start), dtype=int)
            inputs = (nuisance, np.column_stack([nuisance, known[rows]]), np.column_stack([nuisance, history]),
                      context, np.column_stack([standardized, standardized[:, columns] ** 2]))
            for name, features in zip(CONTROL, inputs, strict=True):
                predictions[name][held] = original.ridge(features, y / sd, fit, held) * sd
    if not all(np.isfinite(x).all() for x in (scale, *predictions.values())):
        raise ValueError("incomplete OOF predictions")

    errors = {}
    for label, outcomes in (("raw", y), ("hb_capacity_residual", y - predictions["hb_capacity"])):
        same = outcomes[rows] - outcomes
        wrong = [(outcomes[other] - outcomes[i]) for i, other in enumerate(donors)]
        errors[label + "_same_record"] = np.square(same / scale)
        errors[label + "_wrong_session"] = np.stack([np.square(e / scale[i]).mean(0) for i, e in enumerate(wrong)])
    for name, pred in predictions.items():
        errors[name] = np.square((pred - y) / scale)
    people = []
    for method, error in errors.items():
        values = error.reshape(n, len(ENDPOINTS), len(COLORS), -1)
        for p, frame in cohort.groupby("subject"):
            m = values[frame.index].mean((0, 3))
            for i, endpoint in enumerate(ENDPOINTS):
                for c, color in enumerate(COLORS):
                    native_rmse = np.sqrt(np.mean((error * scale**2).reshape(values.shape)[frame.index, i, c]))
                    people.append(dict(subject=p, method=method, endpoint=endpoint, color=color,
                                       nmse=float(m[i, c]), native_rmse=float(native_rmse)))
    return pd.DataFrame(people), predictions, scale


def decision(people):
    p = people.groupby(["subject", "endpoint", "method"]).nmse.mean().unstack("method")
    gaps = (p.raw_wrong_session - p.raw_same_record).unstack("endpoint")
    old = (gaps.old_left + gaps.old_right) / 2
    comparisons = dict(region_specificity=gaps.region_mean, region_gain_over_old=gaps.region_mean - old,
                       midline_specificity=gaps.midline_technical, left_minus_right_specificity=gaps.left_minus_right)
    g = CFG["reliability"]["gate"]
    contrasts = []
    for name, d in comparisons.items():
        contrasts.append(dict(contrast=name, people=len(d), mean_nmse_reduction=float(d.mean()),
                              positive_people=int((d > 0).sum()), passes=bool(d.mean() >= g["minimum_nmse_reduction"]
                                  and np.mean(d > 0) >= g["positive_people_fraction"])))
    admit = all(c["passes"] for c in contrasts[:2])
    return dict(admitted=admit, contrasts=contrasts), gaps


def synthetic():
    rng = np.random.default_rng(821)
    meta = pd.DataFrame(dict(subject=np.repeat(np.arange(12), 3), record=np.tile(original.RECORDS, 12)))
    shape = (len(meta), 2, len(ENDPOINTS), 2, 4)
    target = rng.normal(size=shape)
    feature = rng.normal(size=(len(meta), 2, len(INPUT), 2, 4))
    widths = np.tile([4, 5], (len(meta), 1))
    order = rng.uniform(0.2, 0.8, size=widths.shape)
    independent = decision(reliability(meta, feature, target, widths, order)[0])[0]
    target[:, :, 2] = rng.normal(size=(len(meta), 1, 2, 4)) + 0.1 * rng.normal(size=(len(meta), 2, 2, 4))
    planted = decision(reliability(meta, feature, target, widths, order)[0])[0]
    if independent["admitted"] or not planted["admitted"]:
        raise ValueError("independent and planted response software controls failed")
    return dict(independent=independent, planted=planted)


def screen():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with owner_lock(OUT, "controller"):
        summary = OUT / "summary.json"
        if summary.exists():
            return
        start = time.monotonic()
        preflight = synthetic()
        write_json(OUT / "synthetic.json", preflight)
        meta, visible, target, widths, order, topology, events = measured_responses()
        people, predictions, sd = reliability(meta, visible, target, widths, order)
        verdict, gaps = decision(people)
        people.to_csv(OUT / "people.csv", index=False)
        gaps.to_csv(OUT / "gap_by_person.csv")
        events.to_csv(OUT / "events.csv", index=False)
        save_npz_atomic(OUT / "outcomes.npz", target=target, fixed_hb_context=visible, oof_sd=sd, **predictions)
        fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
        positions = np.arange(len(gaps))
        ax.axhline(0, color=".5", lw=1)
        ax.plot(positions, (gaps.old_left + gaps.old_right) / 2, "o-", label="Original two sites")
        ax.plot(positions, gaps.region_mean, "s-", label="Seven-pair frontal mean")
        ax.plot(positions, gaps.midline_technical, "^-", label="FpzAFz")
        ax.set_xticks(positions, gaps.index, rotation=30)
        ax.set_ylabel("Wrong-session minus same-record NMSE")
        ax.legend(loc="best")
        fig.savefig(OUT / "reliability.png", dpi=200)
        plt.close(fig)
        write_json(summary, dict(status="completed", **verdict, events=len(events), people=len(gaps),
                                 records=len(meta), topology=topology, config_sha256=file_sha256(CONFIG),
                                 source_sha256=file_sha256(Path(__file__)), elapsed_wall_s=time.monotonic() - start))
        print(summary, verdict, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "screen"))
    stage = parser.parse_args().stage
    validate()
    if stage == "synthetic":
        print(synthetic())
    else:
        screen()


if __name__ == "__main__":
    main()
