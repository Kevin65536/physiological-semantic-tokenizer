"""Check the three-round conclusions from retained public development scores."""

import json
from itertools import product
from pathlib import Path

import pandas as pd
import pytest


RUN = (Path(__file__).resolve().parents[1] / "experiments/runs/physiology_semantic_tokenizer"
       / "four_stream_iteration/20261201_v1")


@pytest.mark.parametrize("task,arm,n_people", [("mental_arithmetic", "typed", 4), ("wg", "pooled", 5)])
def test_task_gain_and_paired_intervention_verdict(task, arm, n_people):
    record = json.loads((RUN / "summary.json").read_text())
    thresholds = record["engineering_thresholds"]
    frontier = pd.read_csv(RUN / "pareto.csv").query("task == @task").set_index("reader_initialization")
    scores = pd.read_csv(RUN / "downstream/repeat/people.csv").query("task == @task and scope == 'people'")
    accuracy = scores.pivot(index="subject", columns="method", values="ba")
    f1 = scores.pivot(index="subject", columns="method", values="macro_f1")
    events = scores.pivot(index="subject", columns="method", values="events")

    cells = pd.read_csv(RUN / f"paths/repeat/{arm}/paired_seed_endpoints.csv")
    assert set(cells.task) == {task}
    grid = set(product((0, 1), ("donor", "early", "late", "spatial"), range(4)))
    assert len(cells) == len(grid) and set(zip(cells.target, cells.control, cells.path)) == grid
    assert list(frontier.index) == [1201, 1217]
    assert len(accuracy) == n_people
    passes = {}
    for seed, row in frontier.iterrows():
        methods = [row.candidate, "id_ordered", "raw_ordered"]
        assert accuracy[methods].notna().all().all() and f1[methods].notna().all().all()
        assert events[methods].gt(0).all().all() and events[methods].nunique(axis=1).eq(1).all()
        gain = accuracy[row.candidate] - accuracy.id_ordered
        rule = thresholds["downstream"]
        assert gain.mean() == pytest.approx(row.ba_over_ids)
        assert gain.mean() >= rule["paired_mean_ba_increase"]
        assert gain.gt(0).mean() >= rule["paired_positive_people_fraction"]
        assert (f1[row.candidate] - f1.id_ordered).mean() >= -rule["allowed_mean_f1_decrease"]
        assert accuracy[row.candidate].mean() == pytest.approx(row.mean_ba)
        assert row.mean_ba < accuracy.raw_ordered.mean()
        people = cells[f"people_{seed}"]
        passes[seed] = (people.ge(3)
                        & cells[f"delta_nll_bits_{seed}"].ge(thresholds["interventional_advantage_bits_per_id"])
                        & (cells[f"positive_people_{seed}"] / people).ge(thresholds["interventional_positive_person_fraction"]))
        assert passes[seed].sum() == row.source_intervention_pass
    best = record["current_best"][task]
    assert frontier.mean_ba.mean() == pytest.approx(best["shortlist_ba_mean_of_reader_seeds"])
    assert accuracy.raw_ordered.mean() == pytest.approx(best["reference_ba"])
    assert (passes[1201] & passes[1217]).sum() == record["replicated_intervention_cells"][task] == 0


@pytest.mark.parametrize("seed", [17, 43])
def test_hb_motif_direction_and_recurrence(seed):
    replay = RUN / "physiology/replay_v2"
    record = json.loads((replay / "summary.json").read_text())
    scores = pd.read_csv(replay / "people.csv").query(
        "seed == @seed and method == 'token' and condition == 'all' and phase == 'all'"
    )
    assert len(scores) == scores.subject.nunique() == record["development_people"]
    assert (scores.HbO.lt(0) & scores.HbR.gt(0)).all()
    null = pd.read_csv(replay / "null_hit_counts.csv").query("seed == @seed")
    assert null.draws.gt(0).all() and null.draws.sum() == record["config"]["null_draws"]
    assert null.hits.min() <= scores.hits.sum() <= null.hits.max()
