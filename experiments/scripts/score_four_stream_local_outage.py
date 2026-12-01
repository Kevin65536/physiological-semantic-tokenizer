"""Training-person admission test for a missing whole central EEG electrode."""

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
from score_four_stream_masked_physiology import folds, ridge_predictions, scale_inputs, slope
from src.analysis.dual_component_tokenizer import eeg_residual_band_energy
from src.utils.io import file_sha256, save_npz_atomic, write_json


CONFIG = fixed.CONFIG.with_name("four_stream_local_outage_v2.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
SETTINGS = CFG["fit"]
SCORE = np.arange(*CFG["support"]["target_slots"])
OFF = np.delete(np.arange(15), SCORE)
REFS = tuple(CFG["controls"]["methods"])
METHODS = ("paired", *REFS, "visible_target_context")
DEPLOY = ("paired", "donor_input", "circular_minus_3", "circular_plus_3", "mirror_hb")
MODELS = ("paired", "eeg_only", "eeg_capacity", "bilateral_hb", "donor_fit_and_input", "visible_target_context")


def validate():
    s = CFG["support"]
    if (CFG["scope"] != dict(splits=["train"], validation="forbidden", test="forbidden", protected="forbidden")
            or fixed.ROOT / CFG["panel"] != fixed.PANEL_DIR
            or [s["eeg_sites"], s["hb_sites"]] != fixed.expanded.CFG["sites"][s["task"]]
            or s["task"] != "wg" or s["slots"] != 15 or s["anchor_s"] != -5 or s["slot_s"] != 2
            or not np.array_equal(SCORE, [3, 4, 5, 6]) or SETTINGS["rank"] != 1
            or SETTINGS["lag_slots_hb_after_eeg"] != [0, 1, 2, 3]
            or CFG["controls"]["circular_shifts"] != [-3, 3] or CFG["controls"]["donor_gap_s"] != 30
            or set(METHODS) != {*MODELS, *DEPLOY}):
        raise ValueError("whole-local-channel admission contract changed")


def beta(wave):
    return 10 * eeg_residual_band_energy(wave, [SETTINGS["beta_hz"]]).squeeze(-1).clamp_min(1e-20).log10()


def materialize(eeg, hb):
    """Encode visible observations while keeping the masked site for separate scoring."""
    context, measured, privileged = [], [], []
    for target, opposite, front in ((2, 3, [0, 1]), (3, 2, [1, 0])):
        # No target samples are reachable by the ordinary context computation.
        visible = beta(eeg[:, [*front, opposite]])
        context.append(visible.flatten(1))
        actual = beta(eeg[:, target])
        measured.append(actual[:, SCORE] - visible[:, -1, SCORE])
        privileged.append(actual[:, OFF])
    colors = hb[:, 2:].reshape(len(hb), 2, 15, 20, 2)
    features = torch.cat((colors.mean(-2), slope(colors, 10)), dim=-1)
    source = features - features.mean(dim=2, keepdim=True)
    return (np.column_stack([np.concatenate(context), np.repeat([0, 1], len(eeg))]),
            np.concatenate(measured), np.concatenate(privileged),
            np.concatenate([source.numpy(), source[:, [1, 0]].numpy()]))


def source_variants(source, donor):
    donor_rows = np.r_[donor, donor + len(donor)]
    averaged = source.mean(axis=1, keepdims=True).repeat(2, axis=1)
    return {
        "paired": source, "donor_input": source[donor_rows], "bilateral_hb": averaged,
        "mirror_hb": source[:, [1, 0]],
        **{name: np.roll(source, shift, axis=2) for name, shift in zip(
            ("circular_minus_3", "circular_plus_3"), CFG["controls"]["circular_shifts"], strict=True)},
    }


def lagged(source, lag):
    return source[:, :, SCORE + lag].reshape(len(source), -1).astype(np.float64)


def reduced_rank_ridge(fit, response, query, penalty):
    """Rank-one weighted ridge coefficient in the conditional source coordinate."""
    mu, response_mean = fit.mean(0), response.mean(0)
    x, y = fit - mu, response - response_mean
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += penalty * len(x)
    spectrum, vectors = np.linalg.eigh(gram)
    invroot = (vectors / np.sqrt(spectrum)) @ vectors.T
    u, d, v = np.linalg.svd(invroot @ x.T @ y, full_matrices=False)
    weight = invroot @ (u[:, :1] * d[:1]) @ v[:1]
    return (query - mu) @ weight + response_mean


def conditioned_source(context, trial_sources, y_residual, fit, held, penalty):
    """Learn the Hb residual direction without fitting on held EEG targets."""
    anchor = scale_inputs(trial_sources[0][fit], trial_sources[0][fit])
    query = np.concatenate([scale_inputs(trial_sources[0][fit], source[held]) for source in trial_sources])
    nuisance = ridge_predictions(context[fit], anchor, np.r_[context[fit], context[held]], [penalty])[0]
    query -= np.tile(nuisance[len(fit):], (len(trial_sources), 1))
    pred = reduced_rank_ridge(anchor - nuisance[:len(fit)], y_residual, query, penalty)
    return np.split(pred, len(trial_sources))


def same_width_capacity(context, width):
    n_squares = width // 2
    selected = np.linspace(0, context.shape[-1] - 2, n_squares, dtype=int)
    a, b = np.tril_indices(context.shape[-1] - 1, k=-1)
    pairs = np.linspace(0, len(a) - 1, width - n_squares, dtype=int)
    return np.c_[context[:, selected] ** 2, context[:, a[pairs]] * context[:, b[pairs]]]


def compute_grid(context, source, y, visible_target, fit, held):
    context = scale_inputs(context[fit], context)
    penalties = SETTINGS["ridge_fraction"]
    lags = SETTINGS["lag_slots_hb_after_eeg"]
    by_lag = {lag: {name: lagged(values, lag) for name, values in source.items()} for lag in lags}
    capacity = same_width_capacity(context, by_lag[lags[0]]["paired"].shape[1])
    expansion = np.c_[context, scale_inputs(capacity[fit], capacity)]
    oracle = np.c_[context, scale_inputs(visible_target[fit], visible_target)]
    core = ridge_predictions(context[fit], y[fit], np.r_[context[fit], context[held]], penalties)
    broad = ridge_predictions(expansion[fit], y[fit], expansion[held], penalties)
    upper = ridge_predictions(oracle[fit], y[fit], oracle[held], penalties)
    result = {}
    for lag, sources in by_lag.items():
        for i, penalty in enumerate(penalties):
            residual = y[fit] - core[i, :len(fit)]
            offset = core[i, len(fit):]
            paired = conditioned_source(context, [sources[name] for name in DEPLOY], residual, fit, held, penalty)
            row = dict(eeg_only=offset, eeg_capacity=broad[i], visible_target_context=upper[i])
            row.update({method: offset + delta for method, delta in zip(DEPLOY, paired, strict=True)})
            for fit_arm, source_arm in (("bilateral_hb", "bilateral_hb"), ("donor_fit_and_input", "donor_input")):
                row[fit_arm] = offset + conditioned_source(context, [sources[source_arm]], residual, fit, held, penalty)[0]
            result[lag, penalty] = row
    return result


def fit_fold(context, y, privileged, source, people, fit, held):
    nf = SETTINGS["person_folds"]
    evals = {m: {} for m in MODELS}
    for tr, va in folds(fit, people, nf):
        grid = compute_grid(context, source, y, privileged, tr, va)
        for key, waves in grid.items():
            for m in MODELS:
                error = (((waves[m] - y[va]) / y[tr].std()) ** 2).mean(1)
                evals[m].setdefault(key, []).extend(error[people[va] == s].mean() for s in np.unique(people[va]))
    choice = {arm: min(values, key=lambda key: np.mean(values[key])) for arm, values in evals.items()}
    pred = compute_grid(context, source, y, privileged, fit, held)
    prediction = np.stack([pred[choice["paired" if arm in DEPLOY else arm]][arm] for arm in METHODS], axis=1)
    return held, prediction, y[fit].std(), dict(held_people=sorted(set(people[held])), lag_ridge=choice)


def fit_oof(context, y, privileged, source, people):
    selected = []
    result = np.full((len(y), len(METHODS), len(SCORE)), np.nan)
    scales = np.empty(len(y))
    partitions = folds(np.arange(len(y)), people, SETTINGS["person_folds"])
    with ThreadPoolExecutor(max_workers=CFG["resources"]["workers"]) as executor:
        jobs = [executor.submit(fit_fold, context, y, privileged, source, people, fit, held) for fit, held in partitions]
        for job in jobs:
            held, prediction, sd, audit = job.result()
            result[held], scales[held] = prediction, sd
            selected.append(audit)
    if not (np.isfinite(result).all() and np.isfinite(scales).all() and (scales > 0).all()):
        raise ValueError("incomplete training held-person scoring")
    return result, scales, selected


def scores(prediction, measured, scales, people):
    error = prediction - measured[:, None]
    normalized = (error / scales[:, None, None]) ** 2
    side = np.repeat(["C3", "C4"], len(measured) // 2)
    values = []
    for person in np.unique(people):
        for scope in ("both", "C3", "C4"):
            rows = people == person
            if scope != "both":
                rows &= side == scope
            person_nmse = normalized[rows].mean(axis=(0, 2))
            for i, arm in enumerate(METHODS):
                residual = error[rows, i]
                values.append(dict(subject=person, scope=scope, method=arm, observations=int(rows.sum()),
                                   nmse=person_nmse[i], delta_nmse=person_nmse[i] - person_nmse[0],
                                   rmse_db=float(np.sqrt((residual**2).mean())), bias_db=float(residual.mean())))
    frame = pd.DataFrame(values)
    summary = frame.groupby(["scope", "method"], sort=False).agg(
        person_nmse=("nmse", "mean"), delta_nmse=("delta_nmse", "mean"), people=("subject", "size"),
        positive_people=("delta_nmse", lambda d: int((d > 0).sum())),
    ).reset_index()
    g = CFG["gate"]
    summary["passes"] = (summary.delta_nmse.ge(g["delta_nmse"]) &
                         (summary.positive_people / summary.people).ge(g["positive_person_fraction"]))
    return frame, summary


def passed(summary):
    required = summary[summary.scope.eq("both") & summary.method.isin(REFS)]
    return bool(len(required) == len(REFS) and required.passes.all())


def synthetic():
    rng = np.random.default_rng(20261201)
    persons, per_person = 12, 12
    n = persons * per_person
    people = np.tile(np.repeat(np.arange(persons).astype(str), per_person), 2)
    donor = np.arange(n).reshape(persons, per_person)[:, np.roll(np.arange(per_person), 6)].ravel()
    context = rng.normal(size=(2 * n, 45))
    x = rng.normal(size=(2 * n, 2, 15, 4))
    x -= x.mean(2, keepdims=True)
    source = source_variants(x, donor)
    y_base = context[:, :4] * 0.5 + rng.normal(0, .3, (2 * n, len(SCORE)))
    # One observable state drives a four-slot response, matching the specified rank.
    shape = np.array([.3, -1, .7, .4])
    planted = 3 * x[:, 0, 6, :1] * shape
    physical_context = rng.normal(size=(2 * n, 11))
    outcomes = {}
    for name, signal in [("planted", y_base + planted), ("independent_source", y_base)]:
        pred, scales, _ = fit_oof(context, signal, physical_context, source, people)
        _, summary = scores(pred, signal, scales, people)
        outcomes[name] = dict(advanced=passed(summary), contrasts=summary.query("scope == 'both'").to_dict("records"))
    if not outcomes["planted"]["advanced"] or outcomes["independent_source"]["advanced"]:
        raise AssertionError("planted or independent-source control has wrong decision")
    return outcomes


def training_only_panel():
    fixed.validate()
    ledger = fixed.ledger()
    train = ledger[ledger.split.eq("train")]
    admitted = train[train.task.eq(CFG["support"]["task"]) & train.donor.ge(0)].copy()
    partner = ledger.iloc[admitted.donor]
    cols = ["dataset", "record", "subject", "task", "split", "condition"]
    if (not np.array_equal(admitted[cols].to_numpy(), partner[cols].to_numpy())
            or not (np.abs(admitted[["eeg_start", "hb_start"]].to_numpy() -
                           partner[["eeg_start", "hb_start"]].to_numpy()) >= CFG["controls"]["donor_gap_s"]).all()):
        raise ValueError("source donor outside disjoint training event support")
    donor = admitted.index.get_indexer(admitted.donor)
    if (donor < 0).any() or len(set(donor)) != len(admitted):
        raise ValueError("donor must permute admitted trials")
    admitted["donor_id"] = partner.id.to_numpy()
    take = train.index.get_indexer(admitted.index)
    record = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    path = fixed.PANEL_DIR / "train.npz"
    if (record["status"] != "completed" or record["identity"]["schema"] != "fixed_expanded_four_site_v1"
            or record["identity"]["ledger_sha256"] != file_sha256(fixed.PARENT / "events.csv")):
        raise ValueError("training panel completion or event identity changed")
    with np.load(path, allow_pickle=False) as values:
        np.testing.assert_array_equal(values["events"], train.id)
        eeg, hb, scale = [torch.from_numpy(values[name][take]) for name in ("eeg", "hb", "scale")]
    observed = [(eeg * scale[:, 0, :, None, None]),
                (hb * (scale[:, 1, :, None, None] / record["gains"][CFG["support"]["task"]]))]
    if not all(torch.isfinite(v).all() for v in observed):
        raise ValueError("non-finite training sensor values")
    return observed, admitted.reset_index(drop=True), donor, dict(
        identity=record["identity"], hashes={"training_partition": file_sha256(path), "config": file_sha256(CONFIG),
                                            "source": file_sha256(Path(__file__))},
    )


def render(measured, prediction, source, meta, scales):
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(20261201)
    n = len(meta)
    random = int(rng.choice(np.arange(1, n)))
    err = ((prediction[:n, METHODS.index("eeg_only")] - measured[:n]) / scales[:n, None]) ** 2
    difficult = next(i for i in np.argsort(-err.mean(1), kind="stable") if i not in (0, random))
    choices = dict(fixed=0, random=random, difficult=int(difficult))
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
    colors = {"paired": "#0072b2", "eeg_only": "#e69f00", "donor_input": "#009e73",
              "visible_target_context": "#cc79a7"}
    for row, (kind, i) in enumerate(choices.items()):
        ref = meta.iloc[i]
        ax, right = axes[row]
        ax.plot(2 * SCORE - 4, measured[i], "ko-", label="Measured")
        for j, (arm, color) in enumerate(colors.items()):
            style = ("s--", "^:", "o-.", "D--")[j]
            ax.plot(2 * SCORE - 4, prediction[i, METHODS.index(arm)], style, color=color,
                    label=arm.replace("_", " "))
        ax.set(title=f"{kind} · {ref.subject}, event {ref.event} · C3−C4 β",
               xlabel="Held slot center (s)", ylabel="13–30 Hz difference (dB)")
        for j, chromophore in enumerate(("HbO", "HbR")):
            for k, arm in enumerate(("paired", "donor_input")):
                right.plot(2 * np.arange(15) - 4, source[arm][i, 0, :, j],
                           color=("#087e8b", "#ad523f")[j], ls=("-", "--")[k],
                           label=f"{chromophore}, {arm.replace('_', ' ')}")
        right.set(title=f"C3h source · {ref.subject}", xlabel="Source slot center (s)", ylabel="Event-centered µM")
        right.axvspan(1, 9, color="#a0a0a0", alpha=.16)
    axes[0, 0].legend(fontsize=8, ncol=2)
    axes[0, 1].legend(fontsize=8, ncol=2)
    fig.suptitle("WG single-electrode outage · frozen training-person folds")
    fig.savefig(OUT / "cases.png", dpi=205)
    plt.close(fig)
    return {name: meta.id.iloc[i] for name, i in choices.items()}


def run():
    with owner_lock(OUT):
        if (OUT / "summary.json").exists():
            raise ValueError("retain the completed admission in its dated run directory")
        started = time.monotonic()
        (eeg, hb), meta, donor, identity = training_only_panel()
        write_json(OUT / "resolved.json", dict(config=CFG, source=identity))
        context, y, privileged, source = materialize(eeg, hb)
        sources = source_variants(source, donor)
        people = np.tile(meta.subject.to_numpy(), 2)
        pred, scales, selected = fit_oof(context, y, privileged, sources, people)
        person_table, summary = scores(pred, y, scales, people)
        person_table.to_csv(OUT / "people.csv", index=False)
        summary.to_csv(OUT / "contrasts.csv", index=False)
        meta.to_csv(OUT / "events.csv", index=False)
        save_npz_atomic(OUT / "predictions.npz", prediction=pred, measured=y, scale=scales,
                        source=sources["paired"], donor=sources["donor_input"], methods=np.asarray(METHODS),
                        ids=np.tile(meta.id.to_numpy(dtype=str), 2), side=np.repeat(["C3", "C4"], len(meta)))
        write_json(OUT / "tuning.json", selected)
        result = dict(status="completed", training_events=len(meta), training_people=len(np.unique(people)),
                      advanced=passed(summary), cases=render(y, pred, sources, meta, scales),
                      elapsed_wall_seconds=time.monotonic() - started)
        write_json(OUT / "summary.json", result)
        print(json.dumps(result), flush=True)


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
