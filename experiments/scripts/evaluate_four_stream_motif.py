"""Audit the retained 6 s Hb-S motif using public windows and stronger references."""

import argparse
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import torch
import yaml

from export_span_atlas import DEFAULT, PARENT, expanded, models, native, roster
from span_atlas_sequences import disjoint
from src.analysis.span_atlas import runs, slopes
from src.data.event_alignment import window_within_alignment_support
from src.foundation.all_channel_span import masked_wave
from src.foundation.typed_span import view_codes
from src.utils.io import save_npz_atomic, write_json


CONFIG = Path(__file__).resolve().parents[1] / "configs/physiology_semantic_tokenizer/four_stream_motif_v1.yaml"
SITE = 0
SAMPLES_PER_SLOT = 20
COLORS = ("#a13821", "#155990")


def motif_mask(sequences, motif):
    return np.all(sliding_window_view(sequences, len(motif), axis=-1) == motif, axis=-1)


def run_blocks(sequence):
    return [sequence[start:stop] for _, start, stop in runs(sequence)]


def exact_transition_dwell_sampler(blocks):
    """Assign lengths to directed run trails while conditioning on one-step counts."""
    labels = [int(block[0]) for block in blocks]
    edges = tuple(sorted(Counter(zip(labels[:-1], labels[1:])).items()))
    lengths = {label: [len(block) for block in blocks if block[0] == label] for label in set(labels)}

    def options(start, counts):
        for i, ((source, target), _) in enumerate(edges):
            if source == start and counts[i]:
                yield target, counts[:i] + (counts[i] - 1,) + counts[i + 1 :]

    @lru_cache(maxsize=None)
    def tails(start, counts):
        if not any(counts):
            return 1
        return sum(tails(target, rest) for target, rest in options(start, counts))

    def sample(rng):
        start = labels[0]
        counts = tuple(count for _, count in edges)
        durations = {label: iter(rng.permutation(values)) for label, values in lengths.items()}
        result = [np.repeat(start, next(durations[start]))]
        while any(counts):
            candidates = [(target, rest, tails(target, rest)) for target, rest in options(start, counts)]
            index = int(rng.integers(sum(count for _, _, count in candidates)))
            for target, rest, count in candidates:
                if index < count:
                    start, counts = target, rest
                    result.append(np.repeat(start, next(durations[start])))
                    break
                index -= count
        return np.concatenate(result)

    return sample


def recurrence_nulls(sequence, meta, dev, motif, seed, draws):
    rows = []
    for index in dev:
        rng = np.random.default_rng(np.random.SeedSequence([200, seed, int(index)]))
        blocks = run_blocks(sequence[index])
        exact = exact_transition_dwell_sampler(blocks)
        for draw in range(draws):
            dwell = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
            rows.append((seed, index, meta.at[index, "subject"], draw,
                         motif_mask(dwell, motif).sum(), motif_mask(exact(rng), motif).sum()))
    return pd.DataFrame(rows, columns=["seed", "event_index", "subject", "draw", "dwell", "transition_dwell"])


def signed_continuous_reference(waves, train, token_hits, sigma, quantile):
    smoothed = gaussian_filter1d(waves, sigma=sigma, axis=-2, mode="reflect")
    gradient = slopes(smoothed.reshape(len(waves), 15, 40))
    epsilon = np.quantile(np.abs(gradient[train]), quantile, axis=(0, 1))
    symbols = (gradient > epsilon).astype(np.int8) - (gradient < -epsilon).astype(np.int8) + 1
    symbols = 3 * symbols[..., 0] + symbols[..., 1]
    triples = sliding_window_view(symbols[train], 3, axis=-1)[token_hits[train]]
    motif = min(Counter(map(tuple, triples)).items(), key=lambda pair: (-pair[1], pair[0]))[0]
    return motif_mask(symbols, motif), epsilon, motif


def event_phase(start, stop):
    # Use the published 2 s instruction and 10 s activity relative to the native marker.
    cutoffs = (0, 2, 12)
    if any(start < crossing < stop for crossing in cutoffs):
        return "crosses_phase"
    return ("pre_cue" if stop <= 0 else "cue" if stop <= 2
            else "activity" if stop <= 12 else "post_activity")


def slot_values(waves, slots):
    t = np.arange(3 * SAMPLES_PER_SLOT)
    values = waves[np.arange(len(waves))[:, None], slots[:, None] * SAMPLES_PER_SLOT + t].copy()
    return values - values[:, :SAMPLES_PER_SLOT].mean(axis=1, keepdims=True)


def opportunities(meta, dev, hits, primary, contrast, seed, method):
    index = np.repeat(dev, 13)
    slots = np.tile(np.arange(13), len(dev))
    starts = slots * 2 - 5
    stop = starts + 6
    frame = meta.loc[index, ["id", "subject", "record", "condition", "hb_start"]].reset_index(drop=True)
    frame["event_index"] = index
    frame["slot"] = slots
    frame["first_sample"] = np.rint(10 * frame.hb_start).astype(int) + 20 * slots
    frame["start_relative_s"] = starts
    frame["phase"] = [event_phase(a, b) for a, b in zip(starts, stop)]
    frame["hit"] = hits[dev].ravel()
    frame["seed"] = seed
    frame["method"] = method
    for wave, prefix in ((primary, ""), (contrast, "other_")):
        change = slot_values(wave[index], slots)[:, -20:].mean(1)
        frame[[prefix + "HbO", prefix + "HbR"]] = change
    return frame


def person_summary(frame):
    endpoints = ["HbO", "HbR", "other_HbO", "other_HbR"]
    rows = []
    for grouping in [[], ["condition"], ["phase"], ["condition", "phase"]]:
        for _, group in frame.groupby(["seed", "method", "subject", *grouping], sort=True):
            event = group[group.hit].groupby("event_index")[endpoints].mean()
            row = {field: group.iloc[0][field] for field in ("seed", "method", "subject", *grouping)}
            rows.append(dict(condition="all", phase="all") | row | dict(
                opportunities=len(group), hits=int(group.hit.sum()),
                eligible_events=group.event_index.nunique(), events=len(event),
                positive_events=int((event.HbO.lt(0) & event.HbR.gt(0)).sum()),
            ) | event.mean().to_dict())
    return pd.DataFrame(rows)


def draw_wave_audit(frame, primary, nulls, original, out):
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 8.6), layout="constrained")
    base = frame[frame.hit]
    t = np.arange(60) / 10
    whole = frame.query("method == 'token'")
    events = whole[["seed", "event_index"]].drop_duplicates().groupby("seed").size()
    pooled = nulls.groupby(["seed", "draw"])[["dwell", "transition_dwell"]].sum()
    bins = np.arange(min(pooled.min().min(), original.hits.min()) - 0.5,
                     max(pooled.max().max(), base.groupby(["seed", "method"]).size().max()) + 1.5)
    people = {who: (f"C{i}", ("-", "--", "-.", ":")[i])
              for i, who in enumerate(sorted(frame.subject.unique()))}
    for row, (method, seed, label) in enumerate([
        ("token", 17, "Hb-S (1, 3, 3), seed 17"),
        ("token", 43, "Hb-S (1, 3, 3), seed 43"),
        ("continuous", 17, "Smooth Hb derivative sign reference"),
    ]):
        selected = base[(base.seed == seed) & (base.method == method)]
        for person, group in selected.groupby("subject"):
            wave = slot_values(primary[group.event_index.to_numpy()], group.slot.to_numpy())
            event_first = [wave[group.event_index.to_numpy() == e].mean(0)
                           for e in group.event_index.unique()]
            for color in range(2):
                paint, line = people[person]
                axes[row, color].plot(t, np.mean(event_first, 0)[:, color], color=paint,
                                      ls=line, linewidth=1.25,
                                      label=f"{person.removeprefix('subject_')} • {len(event_first)} events")
        for color in range(2):
            ax = axes[row, color]
            ax.set(title=f"{label} | {('HbO', 'HbR')[color]}", ylabel="Relative Hb", xlabel="Time within motif (s)")
            ax.axhline(0, lw=0.65, color=".7")
            for x in (2, 4):
                ax.axvline(x, lw=0.7, color=".75", ls=":")
            ax.legend(fontsize=7, loc="best")
        ax = axes[row, 2]
        if method == "token":
            values = pooled.loc[seed]
            ax.hist(original.loc[seed].hits, bins, histtype="step", lw=1.0, color=".4", label="Atlas run shuffle")
            ax.hist(values.transition_dwell, bins, histtype="step", lw=1.3,
                    color="#166f56", label="Exact transition + dwell")
            ax.axvline(len(selected), color="#a13821", lw=1.3, label="Observed")
            ax.set(title=f"Seed {seed} | {events[seed]} disjoint windows",
                   xlabel="Motif hits per draw", ylabel="Draw count")
            ax.legend(fontsize=7)
        else:
            counts = frame.groupby(["method", "seed", "condition"]).hit.mean().unstack()
            counts.index = ["Continuous", "Token 17", "Token 43"]
            counts.plot.bar(ax=ax, rot=10, color=["#688e9a", "#cb864d"])
            ax.set(title="Rate by trial condition", ylabel="Hits per opportunity", xlabel="")
            ax.legend(title="Condition", fontsize=8)
    for color in range(2):
        limits = [ax.get_ylim() for ax in axes[:, color]]
        for ax in axes[:, color]:
            ax.set_ylim(min(pair[0] for pair in limits), max(pair[1] for pair in limits))
    fig.savefig(out / "motif_audit.png", dpi=235)
    plt.close(fig)


@torch.inference_mode()
def recode_shifted_context(cfg, meta, dev, ids, maps, alignment, waves, held):
    """Re-encode original and shifted native Hb with the same frozen model."""
    model_data = [models(seed, "cpu") for seed in cfg["tensor"]["seeds"]]
    panel = native.Panel("validation", model_data[0][2])
    event_lookup = {identity: index for index, identity in enumerate(panel.meta.id)}
    margin = cfg["context"]["margin_seconds"] // 2
    motif = cfg["tensor"]["motif"]
    rows = []
    for index in dev:
        record = meta.loc[index]
        panel_index = event_lookup[record.id]
        sample_index = panel.index[panel_index]
        sample = panel.reader.samples[sample_index]
        location = panel.layouts[sample["join_key"]]["names"][1].index(cfg["panel"]["site"])
        raw, valid, *_ = panel[panel_index]
        raw0 = raw[1][location].reshape(300, 2)
        raw0 = raw0 - raw0[:50].mean(0)
        np.testing.assert_allclose(raw0 * held[index], waves[index], rtol=2e-6, atol=2e-8)
        initial, references = [], []
        for nets, _, gains in model_data:
            factor = gains[record.task] / panel.gains[record.task]
            values = torch.from_numpy(raw[1][location][None, None] * factor)
            keep = torch.from_numpy(valid[1][location][None, None])
            references.append(values.reshape(300, 2)[:50].mean(0))
            initial.append(np.stack([v.numpy().ravel() for v in
                                     view_codes(nets[1], masked_wave(values, keep, 1))[1]]))
        for shift in cfg["context"]["shift_seconds"]:
            offset = -5 + shift
            full = window_within_alignment_support(sample["event"], offset, 30)
            delta = shift // 2
            begin, end = max(margin, margin + delta), min(15 - margin, 15 - margin + delta)
            alt_codes, alt_held = [], []
            if full:
                changed = dict(sample, eeg_start_s=sample["eeg_start_s"] + shift,
                               hb_start_s=sample["hb_start_s"] + shift, event_relative_start_s=offset)
                panel.reader.samples[sample_index] = changed
                try:
                    alternate, support, *_ = panel[panel_index]
                finally:
                    panel.reader.samples[sample_index] = sample
                full = bool(support[1][location].all() and valid[1][location].all())
                if full:
                    np.testing.assert_array_equal(raw[1][location, begin:end],
                                                  alternate[1][location, begin-delta:end-delta])
                    for (nets, _, gains), reference in zip(model_data, references, strict=True):
                        factor = gains[record.task] / panel.gains[record.task]
                        values = torch.from_numpy(alternate[1][location][None, None] * factor)
                        keep = torch.from_numpy(support[1][location][None, None])
                        alt_codes.append(np.stack([v.numpy().ravel() for v in
                                                   view_codes(nets[1], masked_wave(values, keep, 1))[1]]))
                        fixed = (values.reshape(15, 20, 2) - reference).reshape_as(values)
                        alt_held.append(np.stack([v.numpy().ravel() for v in view_codes(nets[1], fixed)[1]]))
            for j, seed in enumerate(cfg["tensor"]["seeds"]):
                retained = ids[seed][index, 2:4, SITE]
                family = maps[seed][2] if seed == 17 else alignment[maps[seed][2]]
                for slot in range(begin, end - 2):
                    a, b = slice(slot, slot + 3), slice(slot - delta, slot - delta + 3)
                    old, now = retained[:, a], initial[j][:, a]
                    new = alt_codes[j][:, b] if full else None
                    fixed = alt_held[j][:, b] if full else None
                    rows.append(dict(
                        seed=seed, event_index=index, subject=record.subject, condition=record.condition,
                        time_sample=int(round(record.hb_start * 10)) + 20 * slot,
                        slot=slot, shift=shift, status="scored" if full else "unsupported",
                        atlas_motif=bool(np.array_equal(family[old[0]], motif)),
                        original_motif=bool(np.array_equal(family[now[0]], motif)),
                        original_exact=float((old[0] == now[0]).mean()),
                        shifted_has_motif=bool(np.array_equal(family[new[0]], motif)) if full else None,
                        same_family=float((family[now[0]] == family[new[0]]).mean()) if full else None,
                        same_exact=float((now[0] == new[0]).mean()) if full else None,
                        original_families=":".join(map(str, family[now[0]])),
                        shifted_families=":".join(map(str, family[new[0]])) if full else None,
                        held_has_motif=bool(np.array_equal(family[fixed[0]], motif)) if full else None,
                        held_same_family=float((family[now[0]] == family[fixed[0]]).mean()) if full else None,
                        held_same_exact=float((now[0] == fixed[0]).mean()) if full else None,
                    ))
    return pd.DataFrame(rows)


def draw_context_audit(context, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6), layout="constrained")
    scored = context[context.status.eq("scored")]
    member = scored[scored.original_motif & scored.atlas_motif]
    for row, (prefix, motif_prefix, mode) in enumerate([
        ("", "shifted", "reference recalculated"),
        ("held_", "held", "original reference held"),
    ]):
        for ax, seed in zip(axes[row], (17, 43)):
            view = scored[scored.seed.eq(seed)]
            fields = [prefix + "same_exact", prefix + "same_family"]
            by_person = view.groupby(["subject", "event_index"])[fields].mean().groupby(level=0).mean()
            same = member[member.seed.eq(seed)].groupby("subject")[motif_prefix + "_has_motif"].agg(["sum", "size"])
            count = same.reindex(by_person.index).fillna(0).astype(int)
            by_person["motif retention"] = count["sum"] / count["size"].replace(0, np.nan)
            by_person.index = [f"{person.removeprefix('subject_')}\n{n}/{d}"
                               for person, n, d in zip(by_person.index, count["sum"], count["size"])]
            by_person.plot.bar(ax=ax, rot=0, color=["#8b8b8b", "#297e8e", "#b35d31"])
            ax.set(title=f"Seed {seed} | {mode}", ylim=(0, 1.08),
                   xlabel="Development subject • motif retentions / eligible pairs", ylabel="Agreement")
            ax.get_legend().remove()
    fig.legend(axes[0, 0].containers, ["Exact ID", "Family", "6 s motif"],
               loc="outside lower center", ncols=3)
    fig.suptitle("Same physical Hb samples in shifted 30 s context windows")
    fig.savefig(out / "context_audit.png", dpi=235)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True, help="Completed atlas replay directory.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    started = time.monotonic()
    cfg = yaml.safe_load(CONFIG.read_text())
    native.check()
    if cfg["scope"] != dict(splits=["train", "validation"], test="forbidden", protected="forbidden"):
        raise ValueError("The motif contract requires the old public partitions")
    torch.set_num_threads(args.threads)
    out = args.output or Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    seeds, motif = cfg["tensor"]["seeds"], cfg["tensor"]["motif"]
    ids, maps = {}, {}
    for seed in seeds:
        meta, ids[seed], maps[seed] = roster(seed)
    complete = native.base.read(args.replay / "seed_17/complete.json")
    if complete["pilot"] or complete["seed"] != 17 or complete["seed_events"] != len(meta):
        raise ValueError("Expected full native waveform export for seed 17")
    site = cfg["panel"]["site"]
    expected = expanded.CFG["sites"][cfg["panel"]["task"]][1][SITE]
    if expected != site or native.PARENT != PARENT or cfg["panel"]["site_index"] != SITE:
        raise ValueError("Expected retained paired sites")
    mma = meta.task.eq(cfg["panel"]["task"]) & meta.dataset.eq(cfg["panel"]["dataset"])
    ma = meta.loc[mma]
    train = disjoint(meta, np.flatnonzero(mma & meta.split.eq("train")))
    dev = disjoint(meta, np.flatnonzero(mma & meta.split.eq("validation")))
    atlas = DEFAULT / "atlas_v2"
    members = pd.read_csv(atlas / "hb_family_motif_members.csv")
    retained_people = pd.read_csv(atlas / "hb_family_motif_people.csv")
    original = pd.read_csv(atlas / "hb_family_motif_shuffle.csv").set_index("seed")
    summary = native.base.read(PARENT / "summary.json")
    align = np.asarray(summary["family_training_alignment"][2]["mapping"])
    scale = np.load(args.replay / "seed_17/scale.npy", allow_pickle=False)
    measurement = np.load(args.replay / "seed_17/1x.npy", allow_pickle=False, mmap_mode="r")
    if scale.shape != (len(meta), 2, 4) or measurement.shape != (len(meta), 4, 15, 40):
        raise ValueError("Expected one native two-color scale and waveform per event and site")
    waves = []
    for s in (SITE, cfg["panel"]["contrast_site_index"]):
        wave = (measurement[:, s] * scale[:, 1, s, None, None]).reshape(len(meta), 300, 2)
        if not np.isfinite(wave[ma.index]).all():
            raise ValueError("Missing admitted Hb support")
        waves.append(wave)
    frames, nulls = [], []
    for seed in seeds:
        family = maps[seed][2][ids[seed][:, 2, SITE]]
        if seed == 43:
            family = align[family]
        hits = motif_mask(family, motif)
        frame = opportunities(meta, dev, hits, *waves, seed, "token")
        saved = members[members.seed.eq(seed)][["event", "person", "slot"]].to_numpy()
        np.testing.assert_array_equal(frame.loc[frame.hit, ["event_index", "subject", "slot"]], saved)
        old_weighting = frame[frame.hit].groupby("subject")[["HbO", "HbR"]].mean()
        expected = retained_people[retained_people.seed.eq(seed)].set_index("person")[["HbO", "HbR"]]
        np.testing.assert_allclose(old_weighting.loc[expected.index], expected, rtol=2e-6, atol=1e-9)
        frames.append(frame)
        nulls.append(recurrence_nulls(family, meta, dev, motif, seed, cfg["null_draws"]))
        if seed == 17:
            ref, epsilon, ref_motif = signed_continuous_reference(
                waves[0], train, hits, cfg["continuous_reference"]["gaussian_sd_seconds"] * 10,
                cfg["continuous_reference"]["train_flat_quantile"])
            frames.append(opportunities(meta, dev, ref, *waves, seed, "continuous"))
    frame = pd.concat(frames, ignore_index=True)
    by_person = person_summary(frame)
    null_data = pd.concat(nulls, ignore_index=True)
    frame.to_csv(out / "opportunities.csv", index=False)
    by_person.to_csv(out / "people.csv", index=False)
    null_data.to_csv(out / "null_draws.csv.gz", index=False)
    for selection in ("token", "continuous"):
        h = frame[frame.hit & frame.method.eq(selection)]
        save_npz_atomic(out / f"{selection}_trajectories.npz", seed=h.seed.to_numpy(), event=h.event_index.to_numpy(),
                        slot=h.slot.to_numpy(), values=slot_values(waves[0][h.event_index], h.slot.to_numpy()))
    draw_wave_audit(frame, waves[0], null_data, original, out)
    print(f"Completed motif trajectory and recurrence comparisons in {time.monotonic() - started:.1f}s", flush=True)
    context = recode_shifted_context(cfg, meta, dev, ids, maps, align, waves[0], scale[:, 1, SITE])
    context.to_csv(out / "same_coordinate_context.csv", index=False)
    draw_context_audit(context, out)
    result = dict(
        status="completed", config=cfg, site=site, replay=str(args.replay.resolve()),
        train_events=len(train), development_events=len(dev), development_people=int(meta.iloc[dev].subject.nunique()),
        continuous_sign_motif=[int(v) for v in ref_motif], continuous_epsilon=epsilon.tolist(),
        common_seed_hits=int(len(set(map(tuple, members[members.seed.eq(17)][["event", "slot"]].to_numpy()))
                                 & set(map(tuple, members[members.seed.eq(43)][["event", "slot"]].to_numpy())))),
        supervisor=os.environ.get("INVOCATION_ID"), threads=args.threads, seconds=time.monotonic() - started,
    )
    write_json(out / "summary.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
