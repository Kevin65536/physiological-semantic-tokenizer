"""Small synthetic checks for the fixed MA/WG downstream decision."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "experiments/scripts/score_four_stream_downstream.py"
SPEC = importlib.util.spec_from_file_location("score_four_stream_downstream", SCRIPT)
JUDGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(JUDGE)
THRESHOLD = dict(paired_mean_ba_increase=.02, paired_positive_people_fraction=.75,
                 allowed_mean_f1_decrease=.01, allowed_other_task_mean_ba_decrease=.01)


@pytest.fixture
def ledger():
    rows = []
    for task, labels in JUDGE.TASK_LABELS.items():
        for person, count in enumerate((2, 3, 4, 5, 2)):
            for label in labels:
                for event in range(count):
                    rows.append(dict(task=task, dataset=task, subject=f"person_{person}",
                                     record="record", event=event, condition=label,
                                     id=f"{task}/{person}/{label}/{event}", status="complete",
                                     split="train" if person == 4 else "validation"))
    return pd.DataFrame(rows)


def test_metrics_equal_person_weight_with_exact_event_join(ledger):
    support = JUDGE.validation_support(ledger)
    ma = support[support.task.eq("mental_arithmetic")]
    predictions = ma.assign(prediction=ma.condition)
    ref = predictions.copy()
    ref.loc[ref.subject.eq("person_0"), "prediction"] = "BL"
    a = JUDGE.event_scores(predictions.sample(frac=1, random_state=1), ma, "mental_arithmetic")
    b = JUDGE.event_scores(ref, ma, "mental_arithmetic")
    people, stats = JUDGE.compare_people(a, b, THRESHOLD)
    assert list(people.events) == [4, 6, 8, 10]
    assert stats["positive_people"] == 1
    assert stats["delta_ba"] == pytest.approx(.5 / 4)
    assert stats["noninferior"] and not stats["primary_pass"]


@pytest.mark.parametrize("failure", ["missing", "duplicate", "wrong truth", "wrong label"])
def test_failed_event_support_is_retained(ledger, failure):
    support = JUDGE.validation_support(ledger)
    task = "mental_arithmetic"
    ma = support[support.task.eq(task)]
    good = ma.assign(prediction=ma.condition, method="candidate", reader_seed=1201)
    bad = good.assign(method="reference", reader_seed=0)
    if failure == "missing":
        bad = bad.iloc[1:]
    elif failure == "duplicate":
        bad = pd.concat([bad, bad.iloc[:1]], ignore_index=True)
    elif failure == "wrong truth":
        bad.loc[bad.index[0], "condition"] = "WG"
    else:
        bad.loc[bad.index[0], "prediction"] = "WG"
    plan = [(task, ("new", "candidate", 1201), [("old", "reference", 0)])]
    contrasts, people = JUDGE.evaluate(support, {"new": good, "old": bad}, plan, THRESHOLD)
    assert people.empty
    assert contrasts.loc[0, "status"] == "invalid"
    assert len(contrasts.loc[0, "reference_error"]) > 0
    assert contrasts.loc[0, "expected_events"] == len(ma)
    assert JUDGE.passing_tasks(contrasts, JUDGE.TASK_LABELS) == []


def test_threshold_boundaries_and_consistent_main_task():
    index = pd.MultiIndex.from_arrays([["d"] * 4, ["p1", "p2", "p3", "p4"]], names=JUDGE.PERSON_COLUMNS)
    ref = pd.DataFrame(dict(ba=.5, macro_f1=.5, events=10), index=index)
    candidate = ref.assign(ba=np.array([.02, .02, .04, 0]) + .5, macro_f1=.49)
    _, stats = JUDGE.compare_people(candidate, ref, THRESHOLD)
    assert stats["positive_people_fraction"] == .75 and stats["primary_pass"]

    cells = pd.DataFrame([
        dict(task=task, reader_seed=seed, status="scored", primary_pass=(task == main), noninferior=True)
        for seed, main in [(1201, "mental_arithmetic"), (1217, "wg")] for task in JUDGE.TASK_LABELS
    ])
    assert JUDGE.passing_tasks(cells, JUDGE.TASK_LABELS) == []
    cells.loc[cells.task.eq("mental_arithmetic"), "primary_pass"] = True
    assert JUDGE.passing_tasks(cells, JUDGE.TASK_LABELS) == ["mental_arithmetic"]
    cells.loc[cells.task.eq("wg") & cells.reader_seed.eq(1217), "noninferior"] = False
    assert JUDGE.passing_tasks(cells, JUDGE.TASK_LABELS) == []


def test_prediction_reader_excludes_diagnostics_and_ledger_rejects_missing_class(ledger, tmp_path):
    support = JUDGE.validation_support(ledger)
    dev = support.assign(method="fixed", scope="people", prediction=support.condition)
    path = tmp_path / "predictions.csv.gz"
    pd.concat([dev, dev.assign(scope="oracle"), dev.assign(scope="span_masked")]).to_csv(path, index=False)
    frame = JUDGE.prediction_frame(path)
    assert len(frame) == len(dev) and frame.reader_seed.eq(0).all()
    truncated = ledger[~(ledger.subject.eq("person_0") & ledger.condition.eq("MA"))]
    with pytest.raises(ValueError, match="validation persons or classes"):
        JUDGE.validation_support(truncated)


def test_capacity_reference_replays_training_selection(ledger, tmp_path):
    support = JUDGE.validation_support(ledger)
    best = support.assign(method="selected_width", prediction=support.condition)
    frames = [best, best.assign(method="four_coordinates")]
    trials = []
    downstream = dict(primary_tasks=list(JUDGE.TASK_LABELS), reader_seeds=[1201, 1217])
    for task in downstream["primary_tasks"]:
        for seed in downstream["reader_seeds"]:
            trials.extend([(task, seed, "four_coordinates", .6, False), (task, seed, "selected_width", .7, True)])
            frames.append(best[best.task.eq(task)].assign(method=f"capacity_reference_seed_{seed}"))
    path = tmp_path / "reference_selection.csv"
    pd.DataFrame(trials, columns=["task", "reader_seed", "method", "training_cv_ba", "selected"]).to_csv(path, index=False)
    predictions = pd.concat(frames, ignore_index=True)
    selection = JUDGE.selected_references(path, predictions, downstream)
    assert len(selection) == 4 and all(row["method"] == "selected_width" for row in selection)
    row = predictions[predictions.method.eq("capacity_reference_seed_1201")].index[0]
    predictions.loc[row, "prediction"] = "invalid"
    with pytest.raises(ValueError, match="predictions differ"):
        JUDGE.selected_references(path, predictions, downstream)


def test_completed_public_evidence_package(ledger, tmp_path, monkeypatch):
    old, version = tmp_path / "old", tmp_path / "new"
    config = tmp_path / "config.yaml"
    config.write_text("synthetic\n")
    contract = dict(primary_tasks=list(JUDGE.TASK_LABELS), reader_seeds=[1201, 1217],
                    primary_candidate="pretrained_cross", engineering_threshold=THRESHOLD)
    monkeypatch.setattr(JUDGE, "ROOT", tmp_path)
    monkeypatch.setattr(JUDGE, "load_contract", lambda path: (old, version, contract))
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    paths = {"previous": old / "downstream/repeat", "ordered_training": version / "ordered_training",
             "readout": version / "readout"}
    unique = {}
    for task, candidate, references in JUDGE.comparisons(contract):
        for identity in [candidate, *references]:
            unique[task, identity] = identity == candidate
    for task in contract["primary_tasks"]:
        unique[task, ("readout", "raw_selected", 0)] = False
    support = JUDGE.validation_support(ledger)
    for source, folder in paths.items():
        folder.mkdir(parents=True)
        prediction_blocks = []
        for (task, (origin, method, seed)), candidate in unique.items():
            if source == origin:
                rows = support[support.task.eq(task)].copy()
                rows["prediction"] = rows.condition if candidate else "BL"
                prediction_blocks.append(rows.assign(method=method, reader_seed=seed, scope="people"))
        pd.concat(prediction_blocks, ignore_index=True).to_csv(folder / "predictions.csv.gz", index=False)
        (folder / "summary.json").write_text(json.dumps({"status": "completed"}))
    ledger.to_csv(paths["previous"] / "events.csv", index=False)
    pd.DataFrame([
        (task, seed, "raw_selected", .5, True)
        for task in contract["primary_tasks"] for seed in contract["reader_seeds"]
    ], columns=["task", "reader_seed", "method", "training_cv_ba", "selected"]).to_csv(
        paths["readout"] / "reference_selection.csv", index=False,
    )
    name = "downstream_adjudication"
    assert JUDGE.run(config, name) == 0
    result = version / name
    summary = json.loads((result / "summary.json").read_text())
    assert summary["scored_comparisons"] == summary["planned_comparisons"] == 60
    assert summary["passed_downstream_engineering_screen"]
    assert summary["qualifying_primary_tasks"] == contract["primary_tasks"]
    assert (result / "paired_accuracy.png").stat().st_size > 0
    with pytest.raises(FileExistsError, match="retain the finished adjudication"):
        JUDGE.run(config, name)
