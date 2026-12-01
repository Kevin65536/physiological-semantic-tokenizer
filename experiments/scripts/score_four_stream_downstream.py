"""Adjudicate the preregistered held-person MA/WG comparisons from event predictions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
import yaml

from src.utils.io import file_sha256, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/four_stream_continuation_v2.yaml"
SUITE = ROOT / "experiments/runs/physiology_semantic_tokenizer/four_stream_iteration"
TASK_LABELS = {"mental_arithmetic": ("BL", "MA"), "wg": ("BL", "WG")}
EVENT_COLUMNS = ["task", "dataset", "subject", "record", "event", "id", "condition"]
PREDICTION_COLUMNS = [*EVENT_COLUMNS, "scope", "method", "prediction"]
PERSON_COLUMNS = ["dataset", "subject"]
EPSILON = 1e-12


def validation_support(ledger):
    """Use the fixed complete public ledger as the denominator, independently of predictions."""
    required = [*EVENT_COLUMNS, "split", "status"]
    if (ledger[required].isna().any().any() or ledger.id.duplicated().any()
            or set(ledger.split) != {"train", "validation"}
            or not ledger.status.eq("complete").all()
            or ledger.groupby(PERSON_COLUMNS).split.nunique().gt(1).any()):
        raise ValueError("public ledger violates the event or split contract")
    support = ledger[ledger.split.eq("validation") & ledger.task.isin(TASK_LABELS)].copy()
    for task, labels in TASK_LABELS.items():
        groups = support[support.task.eq(task)].groupby(PERSON_COLUMNS).condition.agg(set)
        if len(groups) < 3 or not groups.map(lambda values: values == set(labels)).all():
            raise ValueError(f"incomplete validation persons or classes for {task}")
    return support[EVENT_COLUMNS].sort_values("id")


def event_scores(predictions, expected, task):
    """Validate exact identities, including truth labels, before scoring any person."""
    if predictions.id.duplicated().any():
        count = predictions.id.duplicated(keep=False).sum()
        raise ValueError(f"{count} rows have duplicate event IDs")
    ids = expected.id
    actual = predictions.set_index("id")
    missing = ids[~ids.isin(actual.index)]
    extra = actual.index[~actual.index.isin(ids)]
    if len(missing) or len(extra):
        raise ValueError(f"{len(missing)} missing and {len(extra)} extra events")
    actual = actual.reindex(ids)
    for field in (x for x in EVENT_COLUMNS if x != "id"):
        wrong = actual[field].isna() | actual[field].ne(expected[field].to_numpy())
        if wrong.any():
            raise ValueError(f"{wrong.sum()} event identity mismatches in {field}")
    labels = TASK_LABELS[task]
    if not actual.prediction.isin(labels).all():
        raise ValueError(f"{(~actual.prediction.isin(labels)).sum()} missing or invalid predicted classes")

    rows = []
    for (dataset, subject), group in actual.groupby(PERSON_COLUMNS, sort=True):
        truth, pred = group.condition, group.prediction
        rows.append(dict(dataset=dataset, subject=subject, events=len(group),
                         ba=balanced_accuracy_score(truth, pred),
                         macro_f1=f1_score(truth, pred, labels=labels, average="macro", zero_division=0)))
    return pd.DataFrame(rows).set_index(PERSON_COLUMNS)


def compare_people(candidate, reference, threshold):
    if not candidate.index.equals(reference.index) or not candidate.events.equals(reference.events):
        raise ValueError("candidate and reference have unequal person/event denominators")
    people = candidate.join(reference.drop(columns="events"), lsuffix="_candidate", rsuffix="_reference")
    people["delta_ba"] = people.ba_candidate - people.ba_reference
    people["delta_macro_f1"] = people.macro_f1_candidate - people.macro_f1_reference
    people["positive_ba"] = people.delta_ba.gt(EPSILON)
    people["declined_ba"] = people.delta_ba.lt(-EPSILON)
    stats = people.select_dtypes("floating").mean().to_dict()
    stats.update(events=int(people.events.sum()), people=len(people),
                 positive_people=int(people.positive_ba.sum()), declined_people=int(people.declined_ba.sum()),
                 positive_people_fraction=float(people.positive_ba.mean()))
    stats["ba_gain_pass"] = stats["delta_ba"] >= threshold["paired_mean_ba_increase"] - EPSILON
    stats["positive_people_pass"] = stats["positive_people_fraction"] >= threshold["paired_positive_people_fraction"]
    stats["macro_f1_pass"] = stats["delta_macro_f1"] >= -threshold["allowed_mean_f1_decrease"] - EPSILON
    stats["primary_pass"] = stats["ba_gain_pass"] and stats["positive_people_pass"] and stats["macro_f1_pass"]
    stats["noninferior"] = (
        stats["delta_ba"] >= -threshold["allowed_other_task_mean_ba_decrease"] - EPSILON
        and stats["macro_f1_pass"]
    )
    return people.reset_index(), stats


def passing_tasks(pairs, eligible_primary_tasks):
    """The same task must qualify in every seed, with the other task noninferior in every seed."""
    if pairs.empty or not pairs.status.eq("scored").all():
        return []
    tasks = []
    for task in eligible_primary_tasks:
        main = pairs[pairs.task.eq(task)]
        companion = pairs[pairs.task.ne(task)]
        if not main.empty and not companion.empty and main.primary_pass.all() and companion.noninferior.all():
            tasks.append(task)
    return tasks


def prediction_frame(path):
    frame = pd.read_csv(path, usecols=lambda key: key in PREDICTION_COLUMNS or key == "reader_seed")
    if missing := set(PREDICTION_COLUMNS) - set(frame):
        raise ValueError(f"prediction columns missing: {', '.join(sorted(missing))}")
    public = frame[frame.scope.eq("people") & frame.task.isin(TASK_LABELS)].copy()
    if "reader_seed" not in public:
        public["reader_seed"] = 0
    public.reader_seed = pd.to_numeric(public.reader_seed, errors="raise")
    return public


def selected_references(path, predictions, downstream):
    """Bind each strengthened baseline to its recorded held-training-person selection."""
    fields = ["task", "reader_seed", "method", "training_cv_ba", "selected"]
    trials = pd.read_csv(path, usecols=fields, dtype={"selected": bool})
    planned_cells = {(task, seed) for task in downstream["primary_tasks"] for seed in downstream["reader_seeds"]}
    if (trials[fields].isna().any().any() or trials.duplicated(["task", "reader_seed", "method"]).any()
            or not trials.training_cv_ba.between(0, 1).all() or not trials.selected.isin([True, False]).all()
            or set(zip(trials.task, trials.reader_seed)) != planned_cells):
        raise ValueError("the held-training-person reference selection is malformed")
    selected = []
    for (task, seed), group in trials.groupby(["task", "reader_seed"]):
        picked = group[group.selected]
        winner = group.loc[group.training_cv_ba.idxmax()]
        if len(picked) != 1 or picked.method.iloc[0] != winner.method:
            raise ValueError(f"{task}/{seed} baseline does not match its held-training-person BA selection")
        task_preds = predictions[predictions.task.eq(task)]
        name = f"capacity_reference_seed_{seed}"
        expected = task_preds[task_preds.method.eq(winner.method)].set_index("id").prediction.sort_index()
        actual = task_preds[task_preds.method.eq(name)].set_index("id").prediction.sort_index()
        if expected.empty or expected.index.has_duplicates or not actual.equals(expected):
            raise ValueError(f"{task}/{seed} selected reference predictions differ from {winner.method}")
        selected.append(winner[fields[:-1]].to_dict())
    return selected


def evaluate(support, predictions, plan, threshold):
    pairs, by_person = [], []
    cache = {}

    def score(task, identity):
        if (task, identity) not in cache:
            source, method, seed = identity
            frame = predictions[source]
            if isinstance(frame, str):
                cache[task, identity] = frame
            else:
                actual = frame[frame.task.eq(task) & frame.method.eq(method) & frame.reader_seed.eq(seed)]
                expected = support[support.task.eq(task)]
                try:
                    cache[task, identity] = event_scores(actual, expected, task)
                except ValueError as error:
                    cache[task, identity] = str(error)
        return cache[task, identity]

    for task, candidate, references in plan:
        actual = score(task, candidate)
        expected = support[support.task.eq(task)]
        denominator = dict(expected_events=len(expected),
                           expected_people=len(expected[PERSON_COLUMNS].drop_duplicates()))
        for reference in references:
            expected_scores = score(task, reference)
            identity = dict(task=task, reader_seed=candidate[2], candidate=candidate[1],
                            reference=reference[1], reference_source=reference[0], reference_seed=reference[2])
            row = {**identity, **denominator}
            if isinstance(actual, str) or isinstance(expected_scores, str):
                row.update(status="invalid", candidate_error=actual if isinstance(actual, str) else "",
                           reference_error=expected_scores if isinstance(expected_scores, str) else "")
            else:
                people, scores = compare_people(actual, expected_scores, threshold)
                by_person.append(people.assign(**identity))
                row.update(status="scored", **scores)
            pairs.append(row)
    return pd.DataFrame(pairs), (pd.concat(by_person, ignore_index=True) if by_person else pd.DataFrame())


def comparisons(contract):
    common = ("raw_ordered", "raw_eeg", "raw_hb", "raw_late_fusion", "historical_reader")
    existing = {
        ("mental_arithmetic", 1201): ("typed_long_reader", "no_cross_long_reader"),
        ("mental_arithmetic", 1217): ("typed_repeat_reader", "no_cross_repeat_reader"),
        ("wg", 1201): ("pooled_reader", "no_cross_reader"),
        ("wg", 1217): ("pooled_repeat_reader", "no_cross_repeat_short_reader"),
    }
    trained = (
        "pretrained_no_cross", "pretrained_no_cross_eeg", "pretrained_no_cross_hb",
        "fresh_cross", "fresh_no_cross", "fresh_no_cross_eeg", "fresh_no_cross_hb",
    )
    preregistered = []
    for task in contract["primary_tasks"]:
        for seed in contract["reader_seeds"]:
            references = [("previous", method, 0) for method in (*common, *existing[task, seed])]
            references.extend(("ordered_training", method, seed) for method in trained)
            references.append(("readout", f"capacity_reference_seed_{seed}", 0))
            preregistered.append((task, ("ordered_training", contract["primary_candidate"], seed), references))
    return preregistered


def load_contract(path):
    contract = yaml.safe_load(path.read_text())
    scope, downstream = contract["scope"], contract["downstream"]
    if (scope["splits"] != ["train", "validation"] or scope["test"] != "forbidden"
            or scope["protected"] != "forbidden" or set(downstream["primary_tasks"]) != set(TASK_LABELS)
            or len(downstream["primary_tasks"]) != len(TASK_LABELS)
            or downstream["reader_seeds"] != [1201, 1217]
            or downstream["primary_candidate"] != "pretrained_cross"):
        raise ValueError("the frozen public downstream scope, candidate or seed pair changed")
    threshold = downstream["engineering_threshold"]
    required = {"paired_mean_ba_increase", "paired_positive_people_fraction", "allowed_mean_f1_decrease",
                "allowed_other_task_mean_ba_decrease"}
    if set(threshold) != required or any(not 0 < value <= 1 for value in threshold.values()):
        raise ValueError("invalid preregistered downstream thresholds")
    old = (ROOT / contract["parent_cycle"]).resolve()
    new = (ROOT / contract["output"]).resolve()
    if old.parent != SUITE or new.parent != SUITE or old == new:
        raise ValueError("the downstream judge requires distinct versioned public run paths")
    return old, new, downstream


def strongest_observed(pairs):
    scored = pairs[pairs.status.eq("scored")]
    if scored.empty:
        return scored
    return (scored.sort_values(["ba_reference", "reference"], ascending=[False, True])
            .drop_duplicates(["task", "reader_seed"]))


def plot(pairs, people, output):
    strongest = strongest_observed(pairs)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex="col", layout="constrained")
    for task, row in zip(TASK_LABELS, axes, strict=True):
        local = strongest[strongest.task.eq(task)].sort_values("reader_seed")
        left, right = row
        for y, contrast in enumerate(local.itertuples()):
            raw = pairs[(pairs.task.eq(task)) & pairs.reader_seed.eq(contrast.reader_seed)
                        & pairs.reference.eq("raw_ordered")].iloc[0]
            left.scatter(raw.ba_reference, y, marker="s", color="#507c59", label="Ordered raw" if y == 0 else "")
            left.scatter(contrast.ba_reference, y - .16, marker="D", color="#8d5630",
                         label="Strongest fair reference" if y == 0 else "")
            left.scatter(contrast.ba_candidate, y + .16, marker="o", color="#295b8a",
                         label="Ordered candidate" if y == 0 else "")
            subset = people[people.task.eq(task) & people.reader_seed.eq(contrast.reader_seed)
                            & people.reference.eq(contrast.reference)]
            jitter = np.linspace(-0.14, 0.14, len(subset))
            right.scatter(subset.delta_ba, y + jitter, color="#295b8a", alpha=.8)
            right.scatter(contrast.delta_ba, y, marker="|", color="black", s=125)
        seeds = local.reader_seed.astype(str).tolist()
        left.set_yticks(range(len(seeds)), seeds)
        left.set_ylabel("Reader seed")
        left.set_title(f"{'Mental arithmetic' if task == 'mental_arithmetic' else 'Word generation'} · person-mean BA")
        right.set_yticks(range(len(seeds)), seeds)
        right.set_title("Person ΔBA against strongest fair reference")
        right.axvline(0, color="#5a5a5a", ls=":")
        left.grid(axis="x", alpha=.22)
        right.grid(axis="x", alpha=.22)
    axes[-1, 0].set_xlabel("Balanced accuracy (BA)")
    axes[-1, 1].set_xlabel("Candidate minus reference · bar is person mean")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def run(config, name):
    from run_dual_component_tokenizer import owner_lock

    old, version, downstream = load_contract(config)
    retained = old / "downstream/repeat"
    sources = {"previous": retained / "predictions.csv.gz",
               "ordered_training": version / "ordered_training/predictions.csv.gz",
               "readout": version / "readout/predictions.csv.gz"}
    output = (version / name).resolve()
    if output.parent != version or output.name in {"readout", "ordered_training", "physiology", "attribute_bridge"}:
        raise ValueError("use a fresh adjudication directory in the current cycle")
    ledger_path = retained / "events.csv"
    plan = comparisons(downstream)
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError(f"retain the finished adjudication at {output}; use a new output name to replay")
        support = validation_support(pd.read_csv(ledger_path, usecols=[*EVENT_COLUMNS, "split", "status"]))
        provenance = {"contract": file_sha256(config), "ledger": file_sha256(ledger_path),
                      "judging_code": file_sha256(Path(__file__))}
        frames, capacity_selection = {}, []
        for source, path in sources.items():
            try:
                completed = json.loads(path.with_name("summary.json").read_text())
                if completed["status"] != "completed":
                    raise ValueError("upstream result is incomplete")
                frames[source] = prediction_frame(path)
                provenance[source] = {"file": str(path.relative_to(ROOT)), "sha256": file_sha256(path)}
                if source == "readout":
                    selection = path.with_name("reference_selection.csv")
                    capacity_selection = selected_references(selection, frames[source], downstream)
                    provenance[source]["reference_selection_sha256"] = file_sha256(selection)
            except (OSError, KeyError, ValueError) as error:
                frames[source] = str(error)
        pairs, people = evaluate(support, frames, plan, downstream["engineering_threshold"])
        passing = passing_tasks(pairs, downstream["primary_tasks"])
        failures = pairs[pairs.status.ne("scored")]
        strongest = strongest_observed(pairs).drop(columns=["candidate_error", "reference_error"], errors="ignore")
        decisions = []
        for (task, seed), cells in pairs.groupby(["task", "reader_seed"], sort=False):
            scored = cells[cells.status.eq("scored")]
            decisions.append(dict(task=task, reader_seed=int(seed), planned=len(cells), scored=len(scored),
                                  primary_passed=int(scored.get("primary_pass", pd.Series(dtype=bool)).sum()),
                                  noninferiority_passed=int(scored.get("noninferior", pd.Series(dtype=bool)).sum())))
        pairs.to_csv(output / "paired_scores.csv", index=False)
        people.to_csv(output / "paired_people.csv", index=False)
        failures.to_csv(output / "failures.csv", index=False)
        support.groupby(["task", *PERSON_COLUMNS, "condition"]).size().rename("events").to_csv(output / "class_support.csv")
        if failures.empty:
            plot(pairs, people, output / "paired_accuracy.png")
        write_json(output / "summary.json", dict(
            status="completed" if failures.empty else "incomplete", analysis_intent="exploratory",
            candidate=downstream["primary_candidate"], passed_downstream_engineering_screen=bool(passing),
            qualifying_primary_tasks=passing, prespecified_primary_tasks=downstream["primary_tasks"],
            reader_seeds=downstream["reader_seeds"], engineering_threshold=downstream["engineering_threshold"],
            planned_comparisons=len(pairs), scored_comparisons=len(pairs) - len(failures), by_task_and_seed=decisions,
            strongest_observed_references=strongest.to_dict("records"),
            training_selected_capacity_references=capacity_selection, identity=provenance,
        ))
    return 0 if failures.empty else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--name", default="downstream_adjudication", help="fresh result directory within the cycle")
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    if args.check_config:
        _, _, downstream = load_contract(args.config)
        print(json.dumps(comparisons(downstream), indent=2))
        return 0
    return run(args.config, args.name)


if __name__ == "__main__":
    raise SystemExit(main())
