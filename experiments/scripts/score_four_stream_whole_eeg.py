"""Training-person whole-EEG outage screen for WG in the fixed four-site panel."""

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
import torch
import yaml

import train_fixed_span_reader as fixed
from run_dual_component_tokenizer import owner_lock
from score_four_stream_reverse_physiology import (
    folds, hb_features, linear_kernel, predict_kernel, standardized,
)
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.foundation.typed_span import observed_view
from src.utils.io import file_sha256, save_npz_atomic


CONFIG = fixed.CONFIG.with_name("four_stream_whole_eeg_v2.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
TASK = CFG["task"]
SLOTS = CFG["support"]["slots"]
SITES = len(CFG["support"]["eeg_sites"])
SPATIAL = CFG["nulls"]["site_swap"]
DEPLOY = ("paired", "donor_input", "shift_minus_3", "shift_plus_3", "mirror_hb")
FIT_TYPES = ("paired", "hb_amplitude", "hb_bilateral", "donor_fit_and_input")
METHODS = ("paired", *CFG["references"])


def validate():
    shape = CFG["support"]
    if (CFG["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")
            or fixed.ROOT / CFG["panel"] != fixed.PANEL_DIR or TASK != "wg"
            or [shape["eeg_sites"], shape["hb_sites"]] != fixed.expanded.CFG["sites"][TASK]
            or shape["start_s"] != -5 or SLOTS != 15 or shape["seconds_per_slot"] != 2
            or SITES != 4 or shape["hb_colors"] != ["HbO", "HbR"]
            or CFG["target"]["band_hz"] != [8, 13]
            or SPATIAL != [1, 0, 3, 2] or CFG["nulls"]["time_shifts_slots"] != [-3, 3]
            or CFG["donor"]["match"] != ["dataset", "task", "split", "subject", "record", "condition"]
            or CFG["donor"]["min_seconds_each_clock"] != 30 or CFG["donor"]["max_seconds_each_clock"] != 120
            or set(METHODS) != {*DEPLOY, *FIT_TYPES, "phase_template", "condition_template"}):
        raise ValueError("whole-EEG public train support changed")


def near_pairs(meta):
    """Match the most legal events at the minimum sum of dual-clock separations."""
    settings = CFG["donor"]
    clocks = ["eeg_start", "hb_start"]
    if not meta.split.eq("train").all() or not meta.task.eq(TASK).all() or meta.id.duplicated().any():
        raise ValueError("expected the WG training events only")
    picked = []
    for _, raw in meta.groupby(settings["match"], sort=True):
        group = raw.sort_values([*clocks, "id"])
        clock = group[clocks].to_numpy()
        distance = abs(clock[:, None] - clock[None])
        eligible = ((distance >= settings["min_seconds_each_clock"]) &
                    (distance <= settings["max_seconds_each_clock"])).all(-1)
        mean_distance = distance.mean(-1)
        priority = len(group) * (settings["max_seconds_each_clock"] + 1)
        cost = np.where(eligible, mean_distance - priority, np.where(np.eye(len(group)), 0, priority ** 2))
        ai, bi = linear_sum_assignment(cost)
        moved = ai != bi
        ai, bi = ai[moved], bi[moved]
        if not eligible[ai, bi].all() or set(ai) != set(bi):
            raise ValueError("requiring a stable legal within-group permutation")
        used = group.iloc[ai].copy()
        used["near_donor_id"] = group.id.iloc[bi].to_numpy()
        used["eeg_separation_s"] = distance[ai, bi, 0]
        used["hb_separation_s"] = distance[ai, bi, 1]
        picked.append(used)
    paired = pd.concat(picked).sort_index()
    missing = meta.loc[~meta.id.isin(paired.id)].copy()
    paired = paired.reset_index().rename(columns={"index": "panel_index"})
    paired["donor_index"] = pd.Index(paired.id).get_indexer(paired.near_donor_id)
    if (paired.donor_index < 0).any() or not np.array_equal(np.sort(paired.donor_index), np.arange(len(paired))):
        raise ValueError("the near donor mapping changes the held source margins")
    return paired, missing


def measurements(eeg, hb, scales, gain):
    # EEG has only this scoring route. Source statistics are computed entirely from Hb.
    actual_eeg = eeg * scales[:, 0, :, None, None]
    alpha = 10 * eeg_residual_band_energy(actual_eeg, [tuple(CFG["target"]["band_hz"])]).squeeze(-1).clamp_min(1e-20).log10()
    source = observed_view(hb, torch.zeros(hb.shape[:-1], dtype=torch.bool), 1, hb.new_ones(SITES))
    raw = hb_features(source * (scales[:, 1] / gain)[:, :, None, None])
    return raw, alpha.numpy()


def designs(hb, donor):
    return {
        "paired": hb, "donor_input": hb[donor],
        "shift_minus_3": np.roll(hb, -3, axis=2),
        "shift_plus_3": np.roll(hb, 3, axis=2),
        "mirror_hb": hb[:, SPATIAL],
        "hb_amplitude": np.concatenate([hb.mean(2), hb.std(2)], -1),
        "hb_bilateral": (hb + hb[:, SPATIAL]) / 2,
    }


def estimate(source, target, condition, train, held, ridge):
    estimates = {}
    for method, basis, query in (
        ("paired", "paired", DEPLOY),
        ("hb_amplitude", "hb_amplitude", ("hb_amplitude",)),
        ("hb_bilateral", "hb_bilateral", ("hb_bilateral",)),
        ("donor_fit_and_input", "donor_input", ("donor_input",)),
    ):
        fit, *held_views = standardized(source[basis][train], *(source[arm][held] for arm in query))
        kernel, held_kernels = linear_kernel(fit, *held_views)
        pred = predict_kernel(kernel, np.concatenate(held_kernels), target[train], ridge)
        shifted = pred.reshape(len(ridge), len(query), len(held), SITES, SLOTS)
        for i, arm in enumerate(query):
            estimates[method if method == "donor_fit_and_input" else arm] = shifted[:, i]
    estimates["phase_template"] = target[train].mean(0)[None].repeat(len(held), axis=0)
    # This explicit reference alone sees the held condition labels.
    templates = {name: target[train][condition[train] == name].mean(0) for name in ("BL", "WG")}
    estimates["condition_template"] = np.stack([templates[name] for name in condition[held]])
    return estimates


def fit_oof(meta, hb, target):
    people, labels = meta.subject.to_numpy(), meta.condition.to_numpy()
    source = {name: array.reshape(len(meta), -1).astype(float)
              for name, array in designs(hb, meta.donor_index.to_numpy()).items()}
    target = target.astype(float)
    all_rows = np.arange(len(meta))
    penalties = CFG["fit"]["ridge"]
    forecast = np.full((len(meta), len(METHODS), SITES, SLOTS), np.nan)
    variance = np.full((len(meta), SITES, SLOTS), np.nan)
    tuning = []
    for fit, held in folds(all_rows, people, CFG["fit"]["outer_person_folds"]):
        scores = {arm: [] for arm in FIT_TYPES}
        for a, b in folds(fit, people, CFG["fit"]["tuning_person_folds"]):
            alt = estimate(source, target, labels, a, b, penalties)
            sd = target[a].std(0)
            for arm, score in scores.items():
                error = (((alt[arm] - target[b]) / sd) ** 2).mean((2, 3))
                score.extend(error[:, people[b] == name].mean(1) for name in np.unique(people[b]))
        mean = {arm: np.mean(loss, axis=0) for arm, loss in scores.items()}
        select = {arm: int(loss.argmin()) for arm, loss in mean.items()}
        alt = estimate(source, target, labels, fit, held, penalties)
        for arm in METHODS:
            current = alt[arm]
            if arm not in ("phase_template", "condition_template"):
                current = current[select["paired" if arm in DEPLOY else arm]]
            forecast[held, METHODS.index(arm)] = current
        variance[held] = target[fit].var(0)
        tuning.append(dict(people=sorted(set(people[held])), penalties={arm: penalties[i] for arm, i in select.items()},
                           train_score={arm: d.tolist() for arm, d in mean.items()}))
    if not np.isfinite(forecast).all() or not (np.isfinite(variance) & (variance > 0)).all():
        raise ValueError("full alpha labels and train person variances must be finite and positive")
    return forecast, variance, tuning


def assess(meta, trace, target, variance):
    errors = np.square(trace - target[:, None])
    scaled = errors / variance[:, None]
    donor = meta.donor_index.to_numpy()
    pair_target = target - target[donor]
    pair_pred = trace - trace[donor]
    pair_error = np.square(pair_pred - pair_target[:, None]) / (variance[:, None] + variance[donor, None])
    records = []
    for person, rows in meta.groupby("subject").indices.items():
        gain = scaled[rows].mean((0, 2, 3))
        for j, name in enumerate(METHODS):
            records.append(dict(subject=person, method=name, events=len(rows), nmse=gain[j],
                                delta_nmse=gain[j] - gain[0], rmse_db=np.sqrt(errors[rows, j].mean()),
                                near_pair_difference_nmse=pair_error[rows, j].mean()))
    people = pd.DataFrame(records)
    compare = people.groupby("method").agg(
        people=("subject", "size"), events=("events", "sum"), mean_nmse=("nmse", "mean"),
        mean_delta_nmse=("delta_nmse", "mean"), positive_people=("delta_nmse", lambda d: int((d > 1e-12).sum())),
        mean_pair_difference_nmse=("near_pair_difference_nmse", "mean"),
    ).reset_index()
    gate = CFG["gate"]
    compare["pass"] = compare.mean_delta_nmse.ge(gate["minimum_nmse_gain"]) & (
        compare.positive_people / compare.people >= gate["positive_people_fraction"]
    )
    passed = len(compare) == len(METHODS) and bool(compare.loc[compare.method.ne("paired"), "pass"].all())
    return people, compare, passed


def synthetic():
    rng = np.random.default_rng(726)
    n = 240
    ids = np.arange(n).reshape(-1, 12)
    donor = np.roll(ids.reshape(-1, 2, 6), 3, axis=2).reshape(-1)
    people = np.repeat([f"p{i:02d}" for i in range(n // 12)], 12)
    condition = np.tile(["BL"] * 6 + ["WG"] * 6, n // 12)
    meta = pd.DataFrame(dict(subject=people, condition=condition, donor_index=donor))
    hb = rng.normal(size=(n, SITES, SLOTS, 6))
    state = np.repeat(rng.normal(size=(n // 12, SITES, 1)), 12, axis=0)
    hb[..., :2] += state[..., None]
    common = rng.normal(0, .05, (n, SITES, SLOTS))
    positive = 8 * (hb[..., 0] - np.roll(hb[..., 0], 2, axis=2)) + common
    null = 8 * state + 3 * (condition == "WG")[:, None, None] + common
    checks = {}
    for name, target in (("positive", positive), ("state_only", null)):
        result, scale, _ = fit_oof(meta, hb, target)
        _, table, passed = assess(meta, result, target, scale)
        if passed != (name == "positive"):
            raise AssertionError(f"{name} did not yield its proper pairing outcome: {table.to_dict('records')}")
        checks[name] = table.to_dict("records")
    return dict(status="passed", **checks)


def cases(meta, hb, target, prediction):
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex="col", sharey="col", layout="constrained")
    relative = CFG["support"]["start_s"] + 2 * np.arange(SLOTS) + 1
    random = np.random.default_rng(726).integers(1, len(meta))
    loss = (prediction[:, 0] - target) ** 2
    difficult = next(i for i in np.argsort(-loss.mean((1, 2))) if i not in (0, random))
    selected = dict(fixed=0, random=int(random), difficult=int(difficult))
    site = 0
    for (name, ix), (left, right) in zip(selected.items(), axes, strict=True):
        left.plot(relative, target[ix, site], "k.-", label="Measured EEG")
        for arm, label in (("paired", "Paired Hb"), ("donor_input", "Same-condition donor"),
                           ("phase_template", "Time/site template"), ("hb_amplitude", "Orderless Hb")):
            left.plot(relative, prediction[ix, METHODS.index(arm), site], "--", label=label)
        donor = int(meta.donor_index.iloc[ix])
        for color, label in enumerate(CFG["support"]["hb_colors"]):
            line = right.plot(relative, hb[ix, site, :, color], label=label)[0]
            right.plot(relative, hb[donor, site, :, color], "--", color=line.get_color(), label=f"Donor {label}")
        left.set(title=f"{name} · {meta.subject.iloc[ix]} · {CFG['support']['eeg_sites'][site]}",
                 ylabel="EEG α power (dB)")
        right.set(title=f"Hb source · {CFG['support']['hb_sites'][site]}", ylabel="Mean Hb (µM)")
    axes[0, 0].legend(ncol=2, fontsize=8)
    axes[0, 1].legend(ncol=2, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Seconds relative to event marker")
    fig.savefig(OUT / "cases.png", dpi=180)
    plt.close(fig)
    return selected


def run():
    with owner_lock(OUT):
        begin = time.monotonic()
        if json.loads((OUT / "synthetic.json").read_text())["status"] != "passed":
            raise ValueError("whole EEG screen requires complete synthetic checks")
        record = fixed.base.read(fixed.PANEL_DIR / "panel.json")
        if record["status"] != "completed" or record["identity"] != fixed.panel_identity():
            raise ValueError("fixed WG panel lineage changed")
        wave_path = fixed.PANEL_DIR / "train.npz"
        identity = dict(cfg=file_sha256(CONFIG), panel=record["identity"], waveform_sha256=file_sha256(wave_path),
                        code={name: file_sha256(Path(__file__).with_name(name)) for name in
                              (Path(__file__).name, "score_four_stream_reverse_physiology.py", "train_fixed_span_reader.py")})
        resolved = OUT / "resolved.json"
        if resolved.exists() and json.loads(resolved.read_text()) != identity:
            raise ValueError("stored output has a different frozen identity")
        if (OUT / "summary.json").exists():
            return
        fixed.base.save(resolved, identity)
        ledger = fixed.ledger()
        train = ledger[ledger.split.eq("train")]
        events, missing = near_pairs(train.loc[train.task.eq(TASK)])
        gate = CFG["gate"]
        if len(events) != gate["expected_events"] or events.subject.nunique() != gate["expected_people"]:
            raise ValueError("WG near-donor train denominator changed")
        index = pd.Index(train.index).get_indexer(events.panel_index)
        with np.load(wave_path, allow_pickle=False) as store:
            np.testing.assert_array_equal(store["events"], train.id)
            eeg, hb, scale = [torch.from_numpy(store[name][index]) for name in ("eeg", "hb", "scale")]
        wave, measured = measurements(eeg, hb, scale, record["gains"][TASK])
        result, denom, detail = fit_oof(events, wave, measured)
        people, table, passed = assess(events, result, measured, denom)
        events.to_csv(OUT / "events.csv", index=False)
        missing.to_csv(OUT / "missing_near_donor.csv", index=False)
        people.to_csv(OUT / "people.csv", index=False)
        table.to_csv(OUT / "contrasts.csv", index=False)
        fixed.base.save(OUT / "tuning.json", detail)
        selection = cases(events, wave, measured, result)
        save_npz_atomic(OUT / "predictions.npz", measured=measured, prediction=result, train_variance=denom,
                        events=events.id.to_numpy(dtype=str), hb=wave, arms=np.asarray(METHODS))
        evidence = {name: {key: events[key].iloc[i] for key in ("id", "near_donor_id")}
                    for name, i in selection.items()}
        fixed.base.save(OUT / "summary.json", dict(status="completed", events=len(events), unmatched_events=len(missing),
                        people=events.subject.nunique(), cases=evidence, promoted=passed,
                        scope="training-person OOF screen only", elapsed_s=time.monotonic() - begin))
        print(f"WG people={events.subject.nunique()} events={len(events)} promoted={passed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "run"))
    args = parser.parse_args()
    validate()
    threads = CFG["resources"]["math_threads"]
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        if args.stage == "synthetic":
            result = synthetic()
            OUT.mkdir(exist_ok=True, parents=True)
            fixed.base.save(OUT / "synthetic.json", result)
            print("planted window pairing and person/state-only controls passed")
        else:
            run()
