"""Test simultaneous measured F3 theta at fixed Hb-S anchors on training people."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import torch
import yaml

import train_fixed_span_reader as fixed
from evaluate_four_stream_motif import exact_transition_dwell_sampler, motif_mask, run_blocks
from run_dual_component_tokenizer import owner_lock
from score_four_stream_masked_physiology import folds, ridge_predictions, scale_inputs, slope
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = fixed.BASE_CONFIG.with_name("four_stream_motif_condition_v2.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
SUPPORT = CFG["support"]
STARTS = np.arange(SUPPORT["start_slots"][0], 1 + SUPPORT["start_slots"][1])
SEEDS = SUPPORT["seeds"]
MOTIF = tuple(SUPPORT["motif"])
METHODS = CFG["controls"]["methods"]
SHIFT = 3
DRAWS = 499
CONDITIONS = ["BL", "MA"]


def validate():
    plants = fixed.expanded.CFG["sites"][SUPPORT["task"]]
    if (CFG["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")
            or fixed.ROOT / CFG["panel"] != fixed.PANEL_DIR
            or SUPPORT["task"] != "mental_arithmetic" or SUPPORT["dataset"] != "eeg_fnirs_single_trial"
            or plants[1][0] != SUPPORT["hb_site"] or plants[0][:3] != [SUPPORT["eeg_primary"], *SUPPORT["eeg_spatial"]]
            or MOTIF != (1, 3, 3) or not np.array_equal(STARTS, np.arange(3, 11))
            or SUPPORT["target_offset_slots"] != 1 or SUPPORT["duration_s"] != 30
            or SEEDS != [17, 43] or CFG["theta"]["hz"] != [4, 8] or CFG["theta"]["baseline_slots"] != [0, 2]
            or CFG["theta"]["direction"] != "positive" or CFG["fit"]["person_folds"] != 3
            or CFG["gate"] != dict(mean_minimum_db=.5, positive_people_fraction=.75)):
        raise ValueError("Hb state response protocol changed")


def paired_records(train):
    eligible = train[train.task.eq(SUPPORT["task"]) & train.dataset.eq(SUPPORT["dataset"])]
    chosen = []
    for _, group in eligible.sort_values("hb_start").groupby(["subject", "record"], sort=True):
        end_hb, end_eeg = -np.inf, -np.inf
        for event in group.itertuples():
            if event.hb_start < end_hb:
                continue
            if event.eeg_start < end_eeg:
                raise ValueError("historical Hb disjoint selection overlaps on the paired EEG clock")
            chosen.append(event.Index)
            end_hb, end_eeg = event.hb_start + SUPPORT["duration_s"], event.eeg_start + SUPPORT["duration_s"]
    return train.loc[sorted(chosen)].reset_index(names="panel_index")


def read_training_family(seed, train_count, total_count, selected, alignment):
    """Decode only the training rows from the retained integer export."""
    fit = fixed.PARENT / "fits" / f"joint_{seed}"
    status = fixed.base.read(fit / "done.json")
    if (status["status"], status["arm"], status["seed"]) != ("completed", "joint", seed):
        raise ValueError("unknown Hb motif vocabulary checkpoint")
    with zipfile.ZipFile(fit / "tokens.npz") as token, token.open("ids.npy") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("unverified token storage version")
        shape, fort, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != (total_count, 4, 4, 15) or fort or dtype != np.dtype(np.uint16):
            raise ValueError("unverified public training token grid")
        length = train_count * 4 * 4 * 15 * dtype.itemsize
        payload = stream.read(length)
        if len(payload) != length:
            raise ValueError("incomplete training token rows")
        grid = np.frombuffer(payload, dtype=dtype).reshape(train_count, 4, 4, 15)
    with np.load(fit / "families.npz", allow_pickle=False) as maps:
        family = maps["stream2"][grid[selected, 2, 0]]
    return (alignment[family] if seed == 43 else family), dict(training_tokens_sha256=sha256(payload).hexdigest(),
                                                                families_sha256=file_sha256(fit / "families.npz"))


def materialize(eeg, hb):
    band = 10 * eeg_residual_band_energy(eeg, [CFG["theta"]["hz"]]).squeeze(-1).clamp_min(1e-20).log10()
    baseline = slice(*CFG["theta"]["baseline_slots"])
    response = (band - band[..., baseline].mean(-1, keepdim=True)).numpy()
    # [event, slot, sample, color]; all times refer to the native Hb clock.
    colors = hb.reshape(len(hb), 15, 20, 2)
    levels = colors.mean(-2)
    levels = levels - levels[:, baseline].mean(1, keepdim=True)
    slopes = slope(colors, 10)
    features = []
    for s in STARTS:
        x = levels[:, s:s + 3]
        y = slopes[:, s:s + 3]
        features.append(torch.cat((x.flatten(1), y.flatten(1), x[:, -1] - x[:, 0]), dim=1))
    shape = torch.stack(features, dim=1)
    return response, shape.numpy(), colors.numpy()


def data():
    fixed.validate()
    all_meta = fixed.ledger()
    train = all_meta[all_meta.split.eq("train")]
    if not train.index.equals(pd.RangeIndex(len(train))) or not train.status.eq("complete").all():
        raise ValueError("expected training-only contiguous event rows")
    meta = paired_records(train)
    rec = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    path = fixed.PANEL_DIR / "train.npz"
    if (rec["status"] != "completed" or rec["identity"]["schema"] != "fixed_expanded_four_site_v1"
            or rec["identity"]["ledger_sha256"] != file_sha256(fixed.PARENT / "events.csv")):
        raise ValueError("fixed training panel identity changed")
    summary = fixed.base.read(fixed.PARENT / "summary.json")
    alignment = np.asarray(summary["family_training_alignment"][2]["mapping"])
    picked = meta.panel_index.to_numpy()
    with np.load(path, allow_pickle=False) as values:
        np.testing.assert_array_equal(values["events"], train.id)
        e = torch.from_numpy(values["eeg"][picked, :3])
        h = torch.from_numpy(values["hb"][picked, 0])
        scale = torch.from_numpy(values["scale"][picked])
    e *= scale[:, 0, :3, None, None]
    h *= scale[:, 1, 0, None, None] / rec["gains"][SUPPORT["task"]]
    response, trend, colors = materialize(e, h)
    streams, owners = {}, {}
    for seed in SEEDS:
        streams[seed], owners[seed] = read_training_family(seed, len(train), len(all_meta), picked, alignment)
    if not (np.isfinite(response).all() and np.isfinite(trend).all()):
        raise ValueError("nonfinite admitted EEG or Hb")
    return meta, streams, response, trend, colors, dict(
        panel=rec["identity"], training_arrays_sha256=file_sha256(path), codebooks=owners,
        config_sha256=file_sha256(CONFIG), estimator_sha256=file_sha256(Path(__file__)),
    )


def donor_pool(meta):
    result = {}
    for _, same in meta.groupby(["subject", "record", "condition"], sort=False):
        records = same[["hb_start", "eeg_start"]].to_numpy()
        for ix, points in enumerate(records):
            far = (np.abs(points - records) >= SUPPORT["duration_s"]).all(axis=1)
            result[same.index[ix]] = same.index.to_numpy()[far]
    return result


def select_anchors(seed, meta, family, donors):
    rows, pseudo = [], []
    starts = motif_mask(family, MOTIF)
    for i, row in meta.iterrows():
        found = STARTS[starts[i, STARTS]]
        if not len(found):
            continue
        slot = int(found[0])
        if not len(donors[i]):
            rows.append(dict(event_row=i, anchor=slot, donor_count=0, null_with_anchor=0, null_moved=0))
            pseudo.append(np.zeros(15, dtype=np.int64))
            continue
        null = exact_transition_dwell_sampler(run_blocks(family[i]))
        rng = np.random.default_rng(np.random.SeedSequence([200, seed, int(row.panel_index)]))
        counts = np.zeros(15, dtype=np.int64)
        for _ in range(DRAWS):
            alternative = STARTS[motif_mask(null(rng), MOTIF)[STARTS]]
            if len(alternative):
                counts[alternative[0] + SUPPORT["target_offset_slots"]] += 1
        if counts.sum() == 0:
            raise ValueError("actual observed motif has no legal replicate in the exact sampler draw")
        rows.append(dict(event_row=i, anchor=slot, donor_count=len(donors[i]), null_with_anchor=int(counts.sum()),
                         null_moved=int(counts.sum() - counts[slot + SUPPORT["target_offset_slots"]])))
        pseudo.append(counts)
    return pd.DataFrame(rows), np.stack(pseudo)


def phase_template(meta, response, fit):
    """Equal record and person averaging in each condition, holding out whole people."""
    output = []
    for condition in CONDITIONS:
        rows = meta.iloc[fit].loc[meta.iloc[fit].condition.eq(condition)]
        by_person = []
        for _, person in rows.groupby("subject"):
            record_means = [response[record.index].mean(0) for _, record in person.groupby("record")]
            by_person.append(np.mean(record_means, axis=0))
        output.append(np.mean(by_person, axis=0))
    return np.stack(output)


def cross_fit(meta, response, trend):
    groups = meta.subject.to_numpy()
    condition = pd.Categorical(meta.condition, categories=CONDITIONS).codes
    residual = np.full(response.shape, np.nan)
    predicted = np.full((len(response), len(STARTS)), np.nan)
    target_slots = STARTS + SUPPORT["target_offset_slots"]
    for fit, hold in folds(np.arange(len(meta)), groups, CFG["fit"]["person_folds"]):
        template = phase_template(meta, response, fit)
        adjusted = response - template[condition]
        residual[hold] = adjusted[hold]
        fit_hb = trend[fit].reshape(-1, trend.shape[-1]).astype(float)
        query_hb = trend[hold].reshape(-1, trend.shape[-1]).astype(float)
        train_theta = adjusted[fit, 0][:, target_slots].reshape(-1, 1)
        result = ridge_predictions(scale_inputs(fit_hb, fit_hb), train_theta,
                                   scale_inputs(fit_hb, query_hb), [CFG["fit"]["continuous_ridge_fraction"]])[0]
        predicted[hold] = result.reshape(len(hold), -1)
    if not np.isfinite(residual).all() or not np.isfinite(predicted).all():
        raise ValueError("training subject folds did not assign all EEG measurements")
    return residual, predicted


def assess(seed, meta, family, response, residual, predicted):
    donors = donor_pool(meta)
    anchors, pseudo = select_anchors(seed, meta, family, donors)
    if anchors.empty:
        raise ValueError(f"no Hb anchors at seed {seed}")
    result = []
    for i, hit in anchors.iterrows():
        e, s = int(hit.event_row), int(hit.anchor)
        t = s + SUPPORT["target_offset_slots"]
        values = meta.iloc[e]
        row = dict(seed=seed, event_row=e, anchor=s, eeg_slot=t, subject=values.subject,
                   record=values.record, condition=values.condition, id=values.id, eligible=bool(hit.donor_count))
        if not row["eligible"]:
            result.append(row)
            continue
        real = residual[e, :, t]
        alternative = residual[donors[e], :, t].mean(0)
        delta = real - alternative
        false_anchor = float(pseudo[i] @ residual[e, 0] / pseudo[i].sum())
        row.update(measured_f3_db=float(response[e, 0, t]), adjusted_f3_db=float(real[0]),
                   donor_f3_db=float(alternative[0]), matched_full_eeg_donor=float(delta[0]),
                   earlier_6s=float(real[0] - residual[e, 0, t - SHIFT]),
                   later_6s=float(real[0] - residual[e, 0, t + SHIFT]),
                   transition_dwell_anchor=float(real[0] - false_anchor),
                   measured_hb_trend=float(real[0] - predicted[e, s - STARTS[0]]),
                   minus_homologous_f4=float(delta[0] - delta[1]),
                   minus_remote_fcc3h=float(delta[0] - delta[2]))
        result.append(row)
    rows = pd.DataFrame(result).merge(anchors, on=["event_row", "anchor"], validate="one_to_one")
    counts = rows[rows.eligible].groupby("subject").size()
    minimum = SUPPORT["minimum_events_per_person"]
    if not (counts >= minimum).any():
        raise ValueError("no participants with enough fixed-source Hb events")
    rows["meets_person_support"] = rows.eligible & rows.subject.isin(counts.index[counts >= minimum])
    selected = rows[rows.meets_person_support]
    record = selected.groupby(["subject", "record"], sort=True)[METHODS].mean()
    per_person = record.groupby("subject")[METHODS].mean()
    gate = CFG["gate"]
    out = []
    for contrast, delta in per_person.items():
        good = int(delta.gt(0).sum())
        n = len(delta)
        out.append(dict(seed=seed, method=contrast, mean_delta_db=float(delta.mean()), median_delta_db=float(delta.median()),
                        people=n, positive_people=good, passes=bool(delta.mean() >= gate["mean_minimum_db"] and
                                                                   good / n >= gate["positive_people_fraction"])))
    per_person["events"] = counts
    per_person["records"] = selected.groupby("subject").record.nunique()
    per_person["moveable_events"] = selected.assign(movable=selected.null_moved.gt(0)).groupby("subject").movable.sum()
    per_person["seed"] = seed
    return rows, per_person.reset_index(), pd.DataFrame(out), pseudo, donors


def both_seeds(meta, streams, responses, features, *, workers=CFG["resources"]["workers"]):
    residual, predicted = cross_fit(meta, responses, features)
    if workers == 1:
        return {seed: assess(seed, meta, streams[seed], responses, residual, predicted) for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as executor:
        jobs = {seed: executor.submit(assess, seed, meta, streams[seed], responses, residual, predicted)
                for seed in SEEDS}
        return {seed: jobs[seed].result() for seed in SEEDS}


def synthetic():
    rng = np.random.default_rng(61201)
    people, events = 12, 12
    n = people * events
    times = np.tile(65 * np.arange(events), people)
    meta = pd.DataFrame(dict(subject=np.repeat([f"synthetic_{i:02d}" for i in range(people)], events),
                             panel_index=np.arange(n), id=[f"event_{i:03d}" for i in range(n)], record="r01",
                             condition=np.tile(["BL", "MA"], n // 2), hb_start=times + 17, eeg_start=times))
    family = np.tile([0, 0, 0, 1, 3, 3, 0, 1, 3, 0, 0, 0, 0, 0, 0], (n, 1))
    on = ((np.arange(n) % events) // 2) % 3 == 0
    family[~on] = 0
    features = rng.normal(0, 1.0, (n, len(STARTS), 14))
    response = rng.normal(0, .13, (n, 3, 15)) + (np.arange(15) == 4) * 1.8
    base = response.copy()
    response[on, 0, 4] += 7.0
    streams = {seed: family for seed in SEEDS}
    outputs = {}
    for name, test in (("planted_theta", response), ("phase_only_no_pairing", base)):
        scores = both_seeds(meta, streams, test, features, workers=1)
        tables = pd.concat([r[2] for r in scores.values()], ignore_index=True)
        outputs[name] = dict(advanced=bool(tables.passes.all()), contrasts=tables.to_dict("records"))
    if not outputs["planted_theta"]["advanced"] or outputs["phase_only_no_pairing"]["advanced"]:
        fail = [(x["method"], round(x["mean_delta_db"], 3), x["positive_people"])
                for x in outputs["planted_theta"]["contrasts"] if not x["passes"]]
        raise AssertionError(f"Hb state θ synthetic decision is incorrect: {fail}")
    return outputs


def plot_cases(seed, scores, response, colors, donors):
    import matplotlib.pyplot as plt

    keep = scores[scores.meets_person_support].reset_index(drop=True)
    selection = [0, int(np.random.default_rng(seed).choice(np.arange(1, len(keep))))]
    selection.append(next(i for i in np.argsort(keep.matched_full_eeg_donor.to_numpy(), kind="stable")
                          if i not in selection))
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), layout="constrained")
    time_e = 2 * np.arange(15) - 4
    time_h = -5 + np.arange(300) / 10
    examples = []
    for j, (label, index) in enumerate(zip(("Fixed", "Random", "Difficult"), selection, strict=True)):
        row = keep.iloc[index]
        e, t, anchor = int(row.event_row), int(row.eeg_slot), int(row.anchor)
        examples.append(dict(seed=seed, role=label, id=row.id, anchor=anchor))
        primary, hb = axes[j]
        primary.plot(time_e, response[e, 0], "o-", c="#0072B2", ms=3, label="Paired measured EEG")
        primary.plot(time_e, response[donors[e], 0].mean(0), "s--", c="#D55E00", ms=3,
                     label="Same-record/condition donor mean")
        primary.axvspan(-5 + 2 * t, -3 + 2 * t, color="#828f97", alpha=.18)
        primary.set(title=f"{label} · {row.subject}/{row.record}, {row.condition}",
                    xlabel="EEG event-relative time (s)", ylabel="F3 θ minus pre-event (dB)")
        both = colors[e].reshape(300, 2)
        both = both - both[:40].mean(0)
        hb.plot(time_h, both[:, 0], c="#913b78", label="HbO")
        hb.plot(time_h, both[:, 1], c="#2b6516", ls="--", label="HbR")
        lo = -5 + 2 * anchor
        hb.axvspan(lo, lo + 6, color="#828f97", alpha=.18)
        for division in (lo + 2, lo + 4):
            hb.axvline(division, color="#828f97", lw=.7, ls=":")
        hb.set(title="Fixed measured AF3Fp1 (1, 3, 3)", xlabel="Hb event-relative time (s)", ylabel="Relative Hb")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    fig.suptitle(f"Fixed Hb-state anchor, measured EEG and full-window EEG donors · seed {seed}")
    fig.savefig(OUT / f"examples_{seed}.png", dpi=200)
    plt.close(fig)
    return examples


def run():
    with owner_lock(OUT):
        if (OUT / "summary.json").exists():
            raise ValueError("preserve the completed dated admission")
        start = time.monotonic()
        meta, streams, response, features, colors, identity = data()
        write_json(OUT / "resolved.json", dict(config=CFG, identity=identity))
        outputs = both_seeds(meta, streams, response, features)
        frames, people, contrasts, examples, common, decisions = [], [], [], [], [], []
        meta.to_csv(OUT / "eligible_events.csv", index=False)
        for seed, (table, pp, score, pseudo, donors) in outputs.items():
            frames.append(table)
            people.append(pp)
            contrasts.append(score)
            common.append(set(zip(table.loc[table.meets_person_support, "id"],
                                  table.loc[table.meets_person_support, "anchor"], strict=True)))
            working = table[table.meets_person_support]
            decisions.append(dict(seed=seed, passes=bool(score.passes.all()), events=len(working),
                                  people=working.subject.nunique(), movable_events=int(working.null_moved.gt(0).sum()),
                                  movable_people=working[working.null_moved.gt(0)].subject.nunique()))
            examples.extend(plot_cases(seed, table, response, colors, donors))
            save_npz_atomic(OUT / f"state_anchor_{seed}.npz", event_row=table.event_row.to_numpy(),
                            actual_anchor=table.anchor.to_numpy(), null_anchor_counts=pseudo, family=streams[seed])
        pd.concat(frames, ignore_index=True).to_csv(OUT / "anchors.csv", index=False)
        pd.concat(people, ignore_index=True).to_csv(OUT / "people.csv", index=False)
        pd.concat(contrasts, ignore_index=True).to_csv(OUT / "contrasts.csv", index=False)
        pd.DataFrame(examples).to_csv(OUT / "visual_cases.csv", index=False)
        paired = sorted(set.intersection(*common))
        pd.DataFrame(paired, columns=["id", "anchor"]).to_csv(OUT / "same_seed_anchors.csv", index=False)
        overall = dict(status="completed", admitted=all(x["passes"] for x in decisions), seed_results=decisions,
                       common_anchors=len(paired), ledger_events=len(meta),
                       elapsed_wall_s=time.monotonic() - start)
        write_json(OUT / "summary.json", overall)
        print(json.dumps(overall), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "train_oof"))
    args = parser.parse_args()
    validate()
    torch.set_num_threads(CFG["resources"]["numerical_threads"])
    if args.stage == "synthetic":
        print(json.dumps(synthetic(), indent=2))
    else:
        run()


if __name__ == "__main__":
    main()
