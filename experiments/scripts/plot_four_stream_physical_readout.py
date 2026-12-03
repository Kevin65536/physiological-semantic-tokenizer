"""Render held physical analyses and paired frozen development decisions."""

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from probe_four_stream_decoded_hb_readout import OUT as DIAGNOSTIC
from score_four_stream_physical_modality import REPLAYS
from src.utils.io import file_sha256


TASKS = (("mental_arithmetic", "MA"), ("wg", "WG"))
REPLAYS_SELECTED = (("original", 1201), ("original", 1217), ("independent", 1201))
EEG = "#255980"
HB = "#A75034"
VECTOR = "#555561"
DISPLAY_REFERENCES = {
    "v4_8d": ("v4_8d", "v4 8D"),
    "v4_32d": ("v4_32d", "v4 32D"),
    "hard_id_fusion__full": ("exact_hard", "Exact-grid ridge"),
    "local_hard_id_fusion__full": ("exact_hard", "Exact-grid ridge"),
    "raw_ordered": ("raw_ordered", "Raw ordered"),
    "historical_8d_repeat": ("historical_8d_repeat", "8D design repeat"),
    "historical_32d_repeat": ("historical_32d_repeat", "32D design repeat"),
    "historical_8d_calibrated": ("historical_8d_calibrated", "Historical 8D · calibrated"),
    "historical_32d_calibrated": ("historical_32d_calibrated", "Historical 32D · calibrated"),
    "local_hard_id_fusion__full_calibrated": ("exact_hard_calibrated", "Exact-grid ridge · calibrated"),
    "raw_ordered_calibrated": ("raw_ordered_calibrated", "Raw ordered · calibrated"),
    "r10_primary": ("r10_primary", "R10 primary"),
    "r12_rotated": ("r12_rotated", "R12 rotated control"),
}
PERSON = ["parent", "task", "dataset", "subject"]
CLASS_REFERENCES = ("v4_8d", "v4_32d", "exact_hard", "raw_ordered")
PROBABILITY_REFERENCES = ("v4_8d", "v4_32d", "historical_8d_repeat", "historical_32d_repeat",
                          "historical_8d_calibrated", "historical_32d_calibrated", "exact_hard_calibrated",
                          "raw_ordered_calibrated", "r10_primary", "r12_rotated")


def paired_interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("one finite score is required per held person")
    draws = np.random.default_rng(61202).choice(values, size=(2_000, len(values)), replace=True)
    return values.mean(), np.quantile(draws.mean(axis=1), [.025, .975])


def measured_panel(axis, data):
    order = [(task, color) for task, _ in TASKS for color in ("hbo_slope", "hbr_slope")]
    labels = [f"{abbr}\n{color}" for _, abbr in TASKS for color in ["HbO", "HbR"]]
    heights = np.arange(len(order))
    width = .34
    for position, (method, caption, color) in enumerate((
        ("vector", "Codeword ridge", VECTOR),
        ("decoded_hb_affine", "Hard decode + affine", HB),
    )):
        frame = data.loc[data.method.eq(method)].set_index(["task", "descriptor"]).loc[order]
        bars = axis.bar(heights + (position - .5) * width, frame.nmse, width, color=color,
                        edgecolor="white", hatch="//" if position else None, label=caption)
        axis.bar_label(bars, fmt="%.2f", fontsize=7.6, padding=2)
    axis.set_xticks(heights, labels)
    axis.set_ylim(0, 1.18)
    axis.set_ylabel("Phase NMSE")
    axis.set_title("A  Recovery of measured Hb slopes", loc="left")
    axis.legend(loc="upper center", fontsize=8, frameon=False)


def removal_panel(axis, data, endpoint, factor, title, xlabel, show_rows):
    rows = []
    for task, short_task in TASKS:
        for parent, seed in REPLAYS_SELECTED:
            label = f"{short_task} / {'Original' if parent == 'original' else 'Independent'} {seed}"
            current = data.loc[data.task.eq(task) & data.parent.eq(parent) & data.seed.eq(seed)]
            rows.append((label, current))
    positions = np.arange(len(rows))
    for variant, label, color, marker, offset in (
        ("remove_eeg", "EEG residual removed", EEG, "o", -.13),
        ("remove_hb", "Hb residual removed", HB, "s", .13),
    ):
        for position, (_, current) in zip(positions, rows, strict=True):
            subset = current.loc[current.variant.eq(variant)]
            mean, (low, high) = paired_interval(subset[endpoint] * factor)
            axis.errorbar(mean, position + offset, xerr=[[mean - low], [high - mean]], fmt=marker,
                          ms=4, color=color, lw=1.4, capsize=2.3, label=label if position == 0 else None)
    axis.axvline(0, color="#537080", alpha=.7, linestyle="--", lw=1)
    axis.axhline(2.5, color="#758590", alpha=.5, lw=.7)
    axis.set_yticks(positions, [label if show_rows else "" for label, _ in rows])
    axis.invert_yaxis()
    axis.set_xlabel(xlabel)
    axis.set_title(title, loc="left")
    if show_rows:
        axis.legend(loc="lower center", bbox_to_anchor=(.5, -.28), ncol=2, fontsize=8, frameon=False)


def held_physical_figure():
    source_nmse = DIAGNOSTIC / "original" / "descriptor_summary.csv"
    sources = {parent: REPLAYS / parent / "modality_only" / "people.csv" for parent, _ in REPLAYS_SELECTED}
    print("Inputs", {path.name + str(path.parent): file_sha256(path) for path in [source_nmse, *sources.values()]})
    descriptors = pd.read_csv(source_nmse).query("support=='phase'")
    data = pd.concat([pd.read_csv(path).assign(parent=parent) for parent, path in sources.items()], ignore_index=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.7, 1.05]})
    fig.subplots_adjust(left=.06, right=.98, top=.87, bottom=.21, wspace=.68)
    measured_panel(axes[0], descriptors)
    removal_panel(axes[1], data, "ba_decrease", 100, "B  Change in task decisions", "BA lost after removal (pp)", True)
    removal_panel(axes[2], data, "nll_increase", 1, "C  Probabilistic error", "NLL increase after removal", False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    fig.suptitle("Hard-code physiological descriptors in held training participants", x=.06, ha="left", fontsize=15)
    figure = REPLAYS / "physical_phase_fidelity_and_ablation.png"
    fig.savefig(figure, dpi=250, facecolor="white")
    print(figure)


def confirmation_inputs(run, plan, freeze_sha, evaluation):
    display = plan["public_display"]
    candidate = display["candidate"]
    source = display["source"]
    if source == "evaluation":
        output = run / "evaluation"
        receipt = evaluation.prior.read_json(output / "summary.json")
        if receipt["status"] != "completed" or receipt["final_freeze_sha256"] != freeze_sha:
            raise ValueError("the ordinary development score is outside the frozen display")
        pairs = pd.read_csv(evaluation.prior.checked_file(output, "paired_people.csv",
                                                       receipt["outputs"]["paired_people.csv"]),
                            dtype=evaluation.DTYPES)
        wrong = pd.read_csv(evaluation.prior.checked_file(output, "misclassifications.csv",
                                                       receipt["outputs"]["misclassifications.csv"]),
                            dtype=evaluation.DTYPES)
        selected = pairs.loc[pairs.arm.eq(candidate) & pairs.seed.ne("within_person_mean")]
        wrong = wrong.loc[wrong.arm.eq(candidate) & wrong.output.eq("fused")]
        variants = display.get("variants", {})
        selected = selected.loc[selected.variant.eq(selected.task.map(variants).fillna("unadjusted"))]
        wrong = wrong.loc[wrong.variant.eq(wrong.task.map(variants).fillna("unadjusted"))]
        return output, selected.assign(candidate_role="primary", candidate_grid=candidate), wrong.assign(candidate_role="primary")
    if source == "theta_shared_deployment":
        output = run / "theta_shared_teacher" / "deployment" / "confirmation"
        method = "selected"
        fields = ("parent", "seed", "epoch", "mode", "family", "grid")
    elif source == "theta_deployment" and candidate == "theta":
        output = run / "theta_deployment" / "confirmation"
        method = "theta"
        fields = ("parent", "seed", "epoch", "mode", "family")
    else:
        raise ValueError("unknown frozen display source or candidate")
    jobs = {job["name"]: job for job in plan["theta_jobs"]}
    roles = {"primary": display["theta_jobs"], "secondary": display.get("secondary_theta_jobs", []),
             "rotated_control": display.get("rotated_theta_jobs", [])}
    names = [name for values in roles.values() for name in values]
    if (not roles["primary"] or (roles["rotated_control"] and not roles["secondary"])
            or len(names) != len(set(names)) or set(names) - set(jobs)):
        raise ValueError("theta display must select only its registered replay jobs")
    role_by_name = {name: role for role, values in roles.items() for name in values}
    people, errors, supports = {}, [], {}
    for name, role in role_by_name.items():
        evaluation.fit_label(name, "")
        folder = output / name
        job = jobs[name]
        if source == "theta_shared_deployment":
            expected_grid = {"primary": "theta", "secondary": "constrained", "rotated_control": "rotated_constrained"}[role]
            if job["grid"] != expected_grid or job["mode"] != "learned":
                raise ValueError("a replay job does not implement its frozen display role")
        receipt = evaluation.prior.read_json(folder / "summary.json")
        if (receipt["status"] != "completed" or receipt["final_freeze_sha256"] != freeze_sha
                or (source == "theta_shared_deployment" and candidate != job["family"])
                or any(receipt["key"][field] != job[field] for field in fields)):
            raise ValueError("a theta replay differs from the frozen display job")
        files = receipt["files"]
        pairs = pd.read_csv(evaluation.prior.checked_file(folder, "paired_people.csv", files["paired_people.csv"]),
                            dtype=evaluation.DTYPES)
        selected = pairs.loc[pairs.arm.eq(candidate)]
        if selected.empty or any(not selected[field].eq(job[field]).all() for field in ("parent", "seed", "epoch")):
            raise ValueError("paired participant table differs from the frozen replay job")
        key = role, job["parent"], job["seed"]
        if key in people:
            raise ValueError("a display role repeats a parent and reader start")
        people[key] = selected.assign(candidate_role=role, candidate_grid=job.get("grid", candidate))
        data = pd.read_csv(evaluation.prior.checked_file(folder, "predictions.csv.gz", files["predictions.csv.gz"]),
                           dtype=evaluation.DTYPES)
        predictions = data.loc[data.method.eq(method) & data.output.eq("fused")]
        if roles["secondary"]:
            supports[key] = predictions[evaluation.downstream.EVENT_COLUMNS].set_index("id").sort_index()
        wrong = predictions.loc[predictions.prediction.ne(predictions.condition)].copy()
        wrong["prob_predicted"] = np.where(wrong.prediction.eq("BL"), 1 - wrong.prob_active, wrong.prob_active)
        errors.append(wrong.assign(parent=job["parent"], seed=job["seed"], candidate_role=role))
    cross = paired_role_references(people, supports, evaluation) if roles["secondary"] else []
    return output, pd.concat([*people.values(), *cross], ignore_index=True), pd.concat(errors, ignore_index=True)


def paired_role_references(people, supports, evaluation):
    results = []
    roster = {role: {(parent, seed) for method, parent, seed in people if method == role}
              for role in ("primary", "secondary", "rotated_control")}
    if roster["primary"] != roster["secondary"] or (roster["rotated_control"] and roster["primary"] != roster["rotated_control"]):
        raise ValueError("primary and secondary development scores require the same starts per parent")
    fields = ["task", *evaluation.downstream.PERSON_COLUMNS, "events"]
    native = {f"{metric}_candidate": metric for metric in evaluation.METRICS}
    scores = {key: rows.loc[rows.reference.eq("raw_ordered"), [*fields, *native]].rename(columns=native)
              for key, rows in people.items()}
    margins = evaluation.statistics_margins()
    for parent, seed in sorted(roster["secondary"]):
        candidate = ("secondary", parent, seed)
        matched = [("primary", "r10_primary")]
        if roster["rotated_control"]:
            matched.append(("rotated_control", "r12_rotated"))
        for role, description in matched:
            reference = (role, parent, seed)
            pd.testing.assert_frame_equal(supports[candidate], supports[reference])
            for task, _ in TASKS:
                left = scores[candidate].loc[scores[candidate].task.eq(task)]
                right = scores[reference].loc[scores[reference].task.eq(task)]
                tags = dict(parent=parent, seed=seed, task=task, reference=description, candidate_role="secondary",
                            candidate_grid=people[candidate].candidate_grid.iloc[0])
                paired, _ = evaluation.compare(left, right, margins, tags)
                results.append(paired)
    return results


def compact_confirmation(paired, wrong):
    values = ["ba", "macro_f1", "nll"]
    candidates = [f"{metric}_candidate" for metric in values]
    deltas = [f"delta_{metric}" for metric in values]
    pairs = paired.loc[paired.reference.isin(DISPLAY_REFERENCES)].copy()
    pairs["display"] = pairs.reference.map({k: v[0] for k, v in DISPLAY_REFERENCES.items()})
    if pairs.duplicated([*PERSON, "display", "seed"]).any():
        raise ValueError("a reported person and reader start has multiple scores for one comparator")
    if (not np.isfinite(pairs[["events", *candidates, *deltas[:2]]]).all().all()
            or not pairs.events.gt(0).all() or not pairs.groupby(PERSON).events.nunique().eq(1).all()
            or pairs.groupby([*PERSON, "seed"])[candidates].nunique().gt(1).any().any()):
        raise ValueError("candidate scores or event support differ within a participant and reader start")
    proper = pairs.display.isin(PROBABILITY_REFERENCES)
    if (not np.isfinite(pairs.loc[proper, "delta_nll"]).all()
            or not pairs.loc[~proper, "delta_nll"].isna().all()):
        raise ValueError("NLL requires probabilities from a frozen inference route for both sides of a comparison")
    grouped = pairs.groupby([*PERSON, "display"], as_index=False).agg(
        events=("events", "first"), starts=("seed", "nunique"),
        **{field: (field, "mean") for field in [*candidates, *deltas]})
    raw = grouped.loc[grouped.display.eq("raw_ordered")].drop(columns=["display", *deltas])
    ids = raw[["task", "dataset", "subject"]].drop_duplicates()
    check = raw.groupby(["parent", "task"]).subject.size().unstack("task")
    if (check.empty or set(check) != {task for task, _ in TASKS}
            or not check.mental_arithmetic.eq(4).all() or not check.wg.eq(5).all()
            or len(ids) != 9 or not grouped.loc[grouped.display.isin(CLASS_REFERENCES)].groupby(PERSON)
            .display.nunique().reindex(pd.MultiIndex.from_frame(raw[PERSON])).eq(4).all()):
        raise ValueError("display requires the complete paired MA and WG public cohorts and four references")
    wide = grouped.pivot(index=PERSON, columns="display", values=["starts", *deltas])
    wide.columns = [f"{source}_{metric}" for metric, source in wide.columns]
    table = raw.merge(wide.reset_index(), on=PERSON, validate="one_to_one").rename(columns={"starts": "reader_starts"})
    support = pairs.loc[pairs.display.eq("raw_ordered"), [*PERSON, "seed", "events"]]
    wrong = wrong.merge(support, on=[*PERSON, "seed"], how="left", validate="many_to_one")
    if (wrong.duplicated([*PERSON, "seed", "id"]).any() or not wrong.events.notna().all()
            or not wrong.prob_predicted.between(.5, 1).all() or wrong.prediction.eq(wrong.condition).any()):
        raise ValueError("misclassification cases differ from the frozen paired score support")
    flags = wrong.assign(false_activation=wrong.condition.eq("BL"), missed_activation=wrong.prediction.eq("BL"))
    errors = flags.groupby(PERSON)[["false_activation", "missed_activation"]].sum()
    top = (wrong.sort_values(["prob_predicted", "id"], ascending=[False, True])
           .drop_duplicates(PERSON).set_index(PERSON)[["id", "condition", "prediction", "prob_predicted"]]
           .add_prefix("highest_confidence_error_"))
    table = table.join(errors, on=PERSON).join(top, on=PERSON)
    table[errors.columns] = table[errors.columns].fillna(0).astype(int)
    table["scored_decisions"] = table.reader_starts * table.events
    table["misclassification_rate"] = table[errors.columns].sum(axis=1) / table.scored_decisions
    if not table.misclassification_rate.between(0, 1).all():
        raise ValueError("misclassifications exceed scored events")
    return table, grouped


def public_confirmation():
    import score_four_stream_dynamics as evaluation

    run = evaluation.RUN
    freeze = run / "final_freeze.json"
    plan = evaluation.prior.read_json(freeze)
    if plan.get("schema") == "four_stream_final_confirmation_v5":
        script = "experiments/scripts/plot_four_stream_physical_readout.py"
        if plan["sources"][script] != file_sha256(__file__):
            raise ValueError("the final freeze specifies a different participant display implementation")
    output, people, errors = confirmation_inputs(run, plan, file_sha256(freeze), evaluation)
    compact_tables, groups = [], {}
    for role, rows in people.groupby("candidate_role"):
        compact, grouped = compact_confirmation(rows, errors.loc[errors.candidate_role.eq(role)])
        compact_tables.append(compact.assign(candidate_role=role, candidate_grid=rows.candidate_grid.iloc[0]))
        groups[role] = grouped
    caption = {values[0]: values[1] for values in DISPLAY_REFERENCES.values()}
    colors = {"original": EEG, "independent": HB}
    labeled = [(role, text) for role, text in (("primary", "R10 primary"), ("secondary", "R12 secondary")) if role in groups]
    panels = [(role, text, task, label) for role, text in labeled for task, label in TASKS]
    fig, axes = plt.subplots(len(panels), 2, figsize=(11.6, 4.3 * len(panels)), constrained_layout=True, squeeze=False)
    for row, (role, label, task, short_task) in enumerate(panels):
        task_rows = groups[role].loc[groups[role].task.eq(task)]
        for column, (metric, multiplier, title) in enumerate((
            ("ba", 100, "Balanced accuracy change (pp) · positive favors candidate"),
            ("nll", 1, "Negative log-likelihood change · negative favors candidate"),
        )):
            axis = axes[row, column]
            names = []
            controls = ("historical_8d_repeat", "historical_32d_repeat", "r10_primary", "r12_rotated")
            references = (*CLASS_REFERENCES, *controls) if metric == "ba" else PROBABILITY_REFERENCES
            plotted = task_rows.loc[task_rows.display.isin(references)]
            for (parent, ref), group in plotted.groupby(["parent", "display"], sort=False):
                vector = group[f"delta_{metric}"].to_numpy() * multiplier
                if not np.isfinite(vector).all():
                    continue
                y = len(names)
                mean, (lo, hi) = paired_interval(vector)
                axis.scatter(vector, y + np.linspace(-.14, .14, len(vector)), s=14,
                             color=colors[parent], alpha=.57, zorder=2)
                axis.plot([lo, hi], [y, y], color=colors[parent], lw=1.4, zorder=3)
                axis.scatter([mean], [y], marker="D", s=27, color=colors[parent], zorder=4)
                starts = int(group.starts.iloc[0])
                prefix = "Original" if parent == "original" else "Independent"
                names.append(f"{prefix} · {caption[ref]} · {starts} start{'s' if starts > 1 else ''}")
            role_title = f"{label} · " if len(labeled) > 1 else ""
            axis.set(yticks=np.arange(len(names)), yticklabels=names, xlabel=title,
                     title=f"{role_title}{short_task} · {4 if task == 'mental_arithmetic' else 5} people per parent")
            axis.axvline(0, color="#718190", ls="--", lw=1)
            axis.invert_yaxis()
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=8)
    fig.suptitle("Candidate minus reference on frozen public development", fontsize=15)
    fig.supxlabel("Dots show the same people across tokenizer parents, averaged over matched reader starts.\n"
                   "Diamonds show paired means and 95% participant bootstrap intervals. Ridge NLL uses training-only scaling.",
                   fontsize=9)
    figure = output / "confirmation_pairs.png"
    table = output / "confirmation_people.csv"
    with evaluation.owner_lock(output, "display"):
        if figure.exists() or table.exists():
            raise FileExistsError("the frozen paired display is already retained")
        partial = figure.with_suffix(".partial")
        fig.savefig(partial, format="png", dpi=250, facecolor="white")
        partial.replace(figure)
        evaluation.prior.save_csv(table, pd.concat(compact_tables, ignore_index=True))
    plt.close(fig)
    print(table)
    print(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    public_confirmation() if args.confirmation else held_physical_figure()
