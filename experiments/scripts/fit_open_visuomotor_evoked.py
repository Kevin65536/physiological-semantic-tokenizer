"""Cross-person mirrored EEG readouts under the frozen v9 ERP design."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_open_cmx import atomic_json
from prepare_open_visuomotor_evoked import CONFIG_SHA, ROOT, load_contract, write_csv
from run_dual_component_tokenizer import owner_lock
from src.data.visuomotor_evoked import REGIONS
from src.foundation.mi_enrollment_order import binary_log_loss, fit_population
from src.utils.io import file_sha256, save_npz_atomic


RIDGES = (.001, .01, .1, 1.)
FOLD_SEED = 2409
SHUFFLE_SEED = 8429
BOOTSTRAP_SEED = 7132
OUTPUTS = ("predictions_local.csv", "cases_local.csv", "people_local.csv", "blocks_local.csv",
           "fits_local.json", "posterior_signed_averages.npz", "erp_diagnostics.png")
MAIN_CONTROLS = ("pre", "posterior_pooled", "frontal", "central", "task_history", "source_shuffled", "chance")


def person_weights(table):
    """Equal subjects, then available blocks, then trials."""
    person_blocks = table.groupby("subject").block.transform("nunique")
    trials = table.groupby(["subject", "block"]).trial_row.transform("size")
    return (1. / (person_blocks * trials)).to_numpy()


def design_folds(table):
    people = np.sort(table.subject.unique())
    if len(people) < 3:
        raise ValueError("source-only grouped CV needs at least three eligible participants")
    shuffled = np.random.default_rng(FOLD_SEED).permutation(people)
    return tuple(tuple(sorted(group)) for group in np.array_split(shuffled, 3))


def fit_selected(table, values, labels):
    groups = design_folds(table)
    risk = {}
    for ridge in RIDGES:
        parts = []
        for group in groups:
            valid = table.subject.isin(group).to_numpy()
            train = ~valid
            model = fit_population(values[train], labels[train], person_weights(table[train]), ridge)
            loss = binary_log_loss(labels[valid], model.predict(values[valid]))
            rows = table.loc[valid, ["subject", "block"]].assign(loss=loss)
            parts.append(rows.groupby(["subject", "block"]).loss.mean().groupby("subject").mean())
        risk[ridge] = float(pd.concat(parts).mean())
    chosen = min(RIDGES, key=lambda ridge: (risk[ridge], -ridge))
    model = fit_population(values, labels, person_weights(table), chosen)
    report = dict(ridge=chosen, cv_log_loss={str(k): v for k, v in risk.items()},
                  folds=groups, train_people=sorted(table.subject.unique().tolist()), trials=len(table),
                  scale=model.scale.tolist(), coefficients=model.population.tolist())
    return model, report


def shuffled_labels(table, truth):
    shuffled = truth.copy()
    rng = np.random.default_rng(SHUFFLE_SEED)
    for idx in table.groupby(["subject", "block", "mirror_height"], sort=True).indices.values():
        shuffled[idx] = rng.permutation(truth[idx])
    return shuffled


def task_history(table):
    """Only current schedule and sides of previous displayed targets enter this control."""
    known = table.left.map({True: 1., False: -1.})
    by = [table.subject, table.block]
    last = known.groupby(by).shift(1)
    second = known.groupby(by).shift(2)
    recent = last.groupby(by).transform(lambda r: r.rolling(4, min_periods=1).mean())
    soa = table.soa_s.where(table.soa_s.between(.1, 10.), np.nan)
    columns = (np.ones(len(table)), table.block.eq(5), table.phase, table.phase ** 2, soa.fillna(0.),
               soa.notna(), last.fillna(0.), second.fillna(0.), recent.fillna(0.), last.notna())
    return np.column_stack(columns), (
        "intercept", "block_5", "phase", "phase_squared", "known_current_delay_s", "delay_available",
        "previous_display_side", "second_previous_display_side", "last_four_mean_side", "previous_display_available")


def read_prepared(out):
    receipt = json.loads((out / "prepared_receipt.json").read_text())
    if receipt["config_sha256"] != CONFIG_SHA or receipt["status"] != "completed":
        raise ValueError("ERP input requires completed v9 preparation")
    for name, digest in receipt["files"].items():
        if file_sha256(out / name) != digest:
            raise ValueError(f"ERP prepared artifact changed: {name}")
    events = pd.read_csv(out / "events_local.csv")
    labels = pd.read_csv(out / "labels_local.csv")
    fields = ["trial_row", "subject", "split", "block", "trial"]
    if not events[fields].equals(labels[fields]):
        raise ValueError("direction rows lost their prepared identity")
    table = events.merge(labels, on=fields, validate="one_to_one")
    if (len(table) != 5676 or sorted(table.split.unique()) != ["assessment", "train"]
            or not table.trial.between(44, 172).all()):
        raise ValueError("incompatible formal ERP trial roster")
    with np.load(out / "erp_features_local.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["trial_row"], table.trial_row):
            raise ValueError("ERP arrays and planned rows disagree")
        values = {port: archive[port] for port in REGIONS}
        names = {port: tuple(archive[f"{port}_names"].tolist()) for port in REGIONS}
        masks = {port: archive[f"{port}_available"] for port in REGIONS}
    for port in REGIONS:
        if (values[port].shape != (len(table), 9)
                or not np.array_equal(masks[port], np.isfinite(values[port]).all(axis=1))
                or not np.array_equal(masks[port], table[f"{port}_available"])):
            raise ValueError("unexpected ERP feature shape or support")
    values["posterior_pooled"] = values["posterior"].mean(axis=1, keepdims=True)
    names["posterior_pooled"] = ("pooled_anatomical_left_minus_right_uv",)
    values["task_history"], names["task_history"] = task_history(table)
    common = np.logical_and.reduce(list(masks.values())) & table.left.notna().to_numpy()
    if int(common.sum()) != receipt["common_trials"]:
        raise ValueError("frozen common scientific support differs from preparation")
    return receipt, table, values, names, common


def prediction_frame(table, test, target, name, probabilities):
    ids = ["trial_row", "subject", "block", "trial", "target_tag", "mirror_height"]
    point = table.loc[test, ids].copy()
    correct = np.where(probabilities == .5, .5, (probabilities > .5) == target)
    return point.assign(arm=name, left=target, probability_left=probabilities,
                        log_loss=binary_log_loss(target, probabilities), correct=correct)


def evaluate(table, values, names, common):
    source = table.split.eq("train").to_numpy() & common
    held = table.split.eq("assessment").to_numpy() & common
    truth = table.left.fillna(False).to_numpy(dtype=bool)
    report, rows = {}, []
    max_flip = 0.0
    swap_count = 0
    for name in ("posterior", "posterior_pooled", "frontal", "central", "pre", "task_history", "source_shuffled",
                 "height_1", "height_2", "height_3"):
        learn, test = source.copy(), held.copy()
        if name.startswith("height_"):
            height = int(name[-1])
            learn &= table.mirror_height.ne(height).to_numpy()
            test &= table.mirror_height.eq(height).to_numpy()
        port = "posterior" if name == "source_shuffled" or name.startswith("height_") else name
        x = values[port]
        target = truth[learn]
        if name == "source_shuffled":
            target = shuffled_labels(table[learn], target)
        fit, notes = fit_selected(table[learn], x[learn], target)
        notes["feature_names"] = names[port]
        if name == "source_shuffled":
            notes["label_changes"] = int((target != truth[learn]).sum())
        report[name] = notes
        predicted = fit.predict(x[test])
        if port != "task_history":
            mirrored = fit.predict(-x[test])
            np.testing.assert_allclose(predicted + mirrored, 1., atol=2.e-14, rtol=0.)
            max_flip = max(max_flip, float(np.max(np.abs(predicted + mirrored - 1.))))
            swap_count += int(test.sum())
        rows.append(prediction_frame(table, test, truth[test], name, predicted))
    rows.append(prediction_frame(table, held, truth[held], "chance", np.full(held.sum(), .5)))
    return pd.concat(rows, ignore_index=True), report, dict(count=swap_count, maximum_absolute_error=max_flip)


def aggregate(pred):
    dims = ["arm", "subject", "block"]
    blocks = pred.groupby(dims).agg(log_loss=("log_loss", "mean"), accuracy=("correct", "mean"),
                                   scored_trials=("trial_row", "size")).reset_index()
    class_score = (pred.groupby(dims + ["left"]).correct.mean().unstack()
                   .reindex(columns=[False, True]).mean(axis=1, skipna=False)
                   .rename("balanced_accuracy").reset_index())
    blocks = blocks.merge(class_score, on=dims, validate="one_to_one")
    people = blocks.groupby(["subject", "arm"]).agg(log_loss=("log_loss", "mean"), accuracy=("accuracy", "mean"),
            balanced_accuracy=("balanced_accuracy", "mean"), scored_trials=("scored_trials", "sum")).reset_index()
    return blocks, people


def effects(people, arm="posterior", controls=MAIN_CONTROLS):
    wide = people.pivot(index="subject", columns="arm", values="log_loss")
    reference = wide[arm]
    output = {}
    for name in controls:
        delta = (wide[name] - reference).dropna().to_numpy()
        resampled = np.random.default_rng(BOOTSTRAP_SEED).integers(len(delta), size=(4000, len(delta)))
        output[name] = dict(people=len(delta), gain=float(delta.mean()),
                            ci95=np.quantile(delta[resampled].mean(axis=1), [.025, .975]).tolist(),
                            improved_people=int((delta > 0).sum()))
    return output


def subset_model_summary(pred):
    _, people = aggregate(pred)
    return {arm: dict(people=len(group), log_loss=float(group.log_loss.mean()),
                      balanced_accuracy=float(group.balanced_accuracy.mean()),
                      scored_trials=int(group.scored_trials.sum()))
            for arm, group in people.groupby("arm")}


def average_traces(out, table, common):
    with np.load(out / "posterior_traces_local.npz", allow_pickle=False) as rows:
        if not np.array_equal(rows["trial_row"], table.trial_row):
            raise ValueError("stored morphology has a different trial ledger")
        waves, ms = rows["trace_uv"], rows["ms"]
        pairs = rows["physical_pairs"]
    left = table.left.fillna(False).to_numpy(dtype=bool)
    split = ("train", "assessment")
    summary = []
    for role in split:
        good = common & table.split.eq(role).to_numpy()
        subject_waves = []
        for person in sorted(table.loc[good, "subject"].unique()):
            blocks = []
            for block in sorted(table.loc[good & table.subject.eq(person), "block"].unique()):
                rows = good & table.subject.eq(person).to_numpy() & table.block.eq(block).to_numpy()
                if rows.any():
                    # Correct only the display-signed descriptive trace; no target signs reach the classifier inputs.
                    signed = waves[rows] * (1. - 2. * left[rows, None, None])
                    blocks.append(signed.mean(axis=0))
            subject_waves.append(np.mean(blocks, axis=0))
        summary.append(np.stack(subject_waves))
    mean = np.stack([v.mean(axis=0) for v in summary])
    save_npz_atomic(out / "posterior_signed_averages.npz", mean_contra_minus_ipsi_uv=mean,
                    ms=ms, physical_pairs=pairs, split=np.asarray(split), people=np.asarray([len(v) for v in summary]))
    return ms, mean


def render(out, ms, wave, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.7, 3.8), gridspec_kw={"width_ratios": [1.15, 1.]})
    for i, label in enumerate(("Source people", "Held people")):
        a.plot(ms, wave[i].mean(axis=0), lw=2., color=("#237b97", "#b65332")[i], label=label)
    a.axhline(0., ls="--", c="#687983", lw=.9)
    a.set(xlabel="Milliseconds after the first display code", ylabel="Contra minus ipsi (µV)",
          title="Measured posterior signed mean")
    a.legend(frameon=False)
    names = ("posterior", "pre", "posterior_pooled", "frontal", "central", "task_history", "source_shuffled", "chance")
    title = ("Posterior", "Earlier posterior", "Pooled posterior", "Frontal", "Central", "Task/history",
             "Shuffled source labels", "Chance")
    vals = [metrics[n]["log_loss"] for n in names]
    b.scatter(vals, np.arange(len(names)), s=31, color=["#237b97"] + 7 * ["#7c8e98"], zorder=2)
    b.axvline(np.log(2), linestyle="--", lw=1., c="#687983")
    b.set_yticks(range(len(vals)), title)
    b.invert_yaxis()
    b.set(xlabel="Participant-equal log loss", title="Independent assessment people")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "erp_diagnostics.png", dpi=240)
    plt.close(fig)


def fit(cfg, out):
    receipt, table, values, names, common = read_prepared(out)
    paths = {name: out / name for name in OUTPUTS}
    authority = dict(config_sha256=CONFIG_SHA, prepared_sha256=file_sha256(out / "prepared_receipt.json"),
                     training_code_sha256=file_sha256(Path(__file__)))
    summary = out / "summary_public.json"
    if summary.exists():
        saved = json.loads(summary.read_text())
        if (any(saved[k] != v for k, v in authority.items())
                or any(file_sha256(out / f) != digest for f, digest in saved["files"].items())):
            raise ValueError("completed ERP fit does not match its inputs or code")
        print("Verified existing completed ERP fit", flush=True)
        return
    pred, models, flip = evaluate(table, values, names, common)
    blocks, people = aggregate(pred)
    metrics = subset_model_summary(pred)
    by_block = {str(b): effects(g.reset_index(drop=True)) for b, g in blocks.groupby("block")}
    heights = {}
    for h in (1, 2, 3):
        key = f"height_{h}"
        ids = pred.loc[pred.arm.eq(key), "trial_row"]
        rows = pred[pred.trial_row.isin(ids) & pred.arm.isin([key, "chance", "posterior", "pre"])]
        _, participants = aggregate(rows)
        heights[key] = dict(metrics=subset_model_summary(rows), comparisons=effects(
            participants, arm=key, controls=("chance", "posterior", "pre")))
    full_scores = pred.loc[pred.arm.eq("posterior_pooled")].sort_values("trial_row")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    picked = {name: int(trial) for name, trial in (
        ("fixed_first", full_scores.trial_row.iloc[0]), ("seeded", rng.choice(full_scores.trial_row)),
        ("difficult_pooled", full_scores.loc[full_scores.log_loss.idxmax(), "trial_row"]))}
    examples = pd.concat([pred[pred.trial_row.eq(trial)].assign(case=name) for name, trial in picked.items()])
    write_csv(paths["predictions_local.csv"], pred)
    write_csv(paths["cases_local.csv"], examples)
    write_csv(paths["people_local.csv"], people)
    write_csv(paths["blocks_local.csv"], blocks)
    atomic_json(paths["fits_local.json"], models)
    times, mean = average_traces(out, table, common)
    render(out, times, mean, metrics)
    report = dict(authority, status="completed", experiment_id=cfg["experiment_id"],
                  seeds=dict(source_folds=FOLD_SEED, source_shuffle=SHUFFLE_SEED, bootstrap=BOOTSTRAP_SEED),
                  planned_trials=receipt["planned_trials"], common_trials=receipt["common_trials"],
                  common_by_split=receipt["common_by_split"], event_status=receipt["event_status"],
                  arm_status=receipt["arm_status"], mirror_flip_check=flip, metrics=metrics,
                  paired=effects(people), by_block=by_block, held_mirror_height=heights,
                  files={name: file_sha256(path) for name, path in paths.items()})
    atomic_json(summary, report)
    print(f"ERP held log loss {metrics['posterior']['log_loss']:.6f}; pre {metrics['pre']['log_loss']:.6f}; "
          f"chance {metrics['chance']['log_loss']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_contract()
    if args.dry_run:
        people = pd.DataFrame({"subject": [f"p{i}" for i in range(9)]})
        folds = design_folds(people)
        assert len(folds) == 3 and sorted(sum(folds, ())) == people.subject.tolist()
        print("v9 source-only grouped reader dry-run, no retained measurements opened")
        return
    out = ROOT / cfg["output"]
    with owner_lock(out, name="erp_fit"):
        fit(cfg, out)


if __name__ == "__main__":
    main()
