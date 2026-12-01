import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from verify_open_mind_direction import check_optimization, check_utility


def test_replay_counts_classes_then_people_and_rejects_corrupted_scores(tmp_path):
    predictions, scores = [], []
    for person in ("A", "B"):
        for session in (1, 2):
            # Predict the first class every time. Class frequencies differ, but balanced accuracy is .5.
            for label in (0, 0, 0, 1):
                predictions.append(dict(subject=person, run=3, session=session,
                                        value=4 + (session-1)*2 + label,
                                        task="known_pair", method="known", seed=-1,
                                        p_0=.8,p_1=.2,correct=label == 0,nll=-np.log((.8,.2)[label])))
        for pair in ("1", "2", "all"):
            scores.append(dict(subject=person, pair=pair, task="known_pair", method="known", seed=-1,
                               ba=.5, nll=-np.log([.8,.2]).mean()))
    pd.DataFrame(predictions).to_csv(tmp_path/"utility_predictions_local.csv", index=False)
    table = pd.DataFrame(scores)
    table.to_csv(tmp_path/"utility_people.csv", index=False)
    _, count = check_utility(tmp_path)
    assert count == 16
    table.loc[0,"ba"] = .75
    table.to_csv(tmp_path/"utility_people.csv", index=False)
    with pytest.raises(AssertionError):
        check_utility(tmp_path)


def test_budget_replay_checks_the_selected_near_minimum_and_final_jobs(tmp_path):
    selected, inner, final = {}, [], []
    for family, metric in (("mechanism", "held_nmse"), ("utility", "held_nll")):
        selected[family] = dict(epochs=5, cap_censored=False, held_training_person={"5": .5, "10": .498})
        job = dict(family=family, arm="joint", side="C3", seed=1)
        inner.append(dict(job, fold=0, curves=[{"epoch": 5, metric: .5}, {"epoch": 10, metric: .498}]))
        final.append(dict(job, landmarks=[5], parameters=12))
    (tmp_path / "fit_selection.json").write_text(json.dumps(dict(selection=selected, fits=inner)))
    end = tmp_path / "fits.json"
    end.write_text(json.dumps(dict(selected=selected, final=final)))
    assert check_optimization(tmp_path)["mechanism"]["selected_epochs"] == 5
    final[0]["landmarks"] = [10]
    end.write_text(json.dumps(dict(selected=selected, final=final)))
    with pytest.raises(ValueError, match="budget"):
        check_optimization(tmp_path)
