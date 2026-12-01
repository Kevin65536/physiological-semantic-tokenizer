"""Check chronological handedness, six-label isolation and paired inference."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.foundation import mi_enrollment_order as order

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import fit_open_mi_enrollment_order as run


def test_native_anatomical_feature_coordinates_and_label_neutral_pairing():
    t = np.arange(3600) / 200
    eeg = np.sin(2 * np.pi * 10 * t[:, None]) * np.linspace(1, 2, 6)
    eeg[(t >= 7) & (t < 9), 0] *= 2
    heo = np.zeros((len(t), 2))
    hb = np.zeros((180, 4, 2))
    hb[110:130, 0] = [2, -1]
    spec = dict(refer_s=[-5, -2], eeg_active_s=[[2, 4], [4, 6]], eeg_bands_hz=[[8, 13], [13, 30]],
                cue_s=[-2, 0], hb_late_s=[[6, 8], [8, 10], [10, 12]])
    measured = run.measurements(eeg, heo, hb, 5., 5., spec)
    np.testing.assert_allclose(measured["eeg"][0], 20 * np.log10(2), atol=1e-5)
    np.testing.assert_array_equal(measured["hb"], [2, -1, 0, 0, 0, 0])
    assert measured["eog"].shape == (24,) and measured["fusion"].shape == (10,)
    source = pd.DataFrame([("x", "session_00", 0, 0, "a", "LMI"), ("x", "session_00", 0, 1, "b", "RMI")],
                          columns=[*run.KEY, "order", "id", "condition"])
    features = {"a": measured, "b": {k: np.zeros_like(v) for k, v in measured.items()}}
    pair = run.chronological_pairs(source, features)
    relabelled = run.chronological_pairs(source.assign(condition=["RMI", "LMI"]), features)
    reordered = run.chronological_pairs(source.assign(order=[1, 0]), features)
    assert pair.table.first_left.iloc[0] and not relabelled.table.first_left.iloc[0]
    for arm in run.VIEWS:
        np.testing.assert_array_equal(pair.features[arm], relabelled.features[arm])
        np.testing.assert_array_equal(pair.features[arm], -reordered.features[arm])


def test_direction_reader_is_antisymmetric_and_enrollment_inverts():
    x = np.array([[2., -1.], [-2., -1.], [1., 2.], [-1., 2.]])
    y = np.array([True, False, True, False])
    pop = order.fit_population(x, y, np.ones(len(y)), .1)
    template = pop.template(x[:3], y[:3], 1.)
    flipped = pop.template(x[:3], ~y[:3], 1.)
    np.testing.assert_allclose(flipped, -template)
    pred = pop.predict(x, template, .5)
    np.testing.assert_allclose(pop.predict(-x, template, .5), 1 - pred)
    np.testing.assert_array_equal(pred > .5, y)


def test_held_later_labels_do_not_change_any_prediction_or_selection():
    people = tuple("ABCDE")
    rng = np.random.default_rng(47)
    rows, features = [], []
    for person in people:
        for record in run.RECORDS:
            for j in range(4):
                target = j % 2 == 0
                rows.append(dict(subject=person, record=record, block=j, first_left=target))
                features.append((2 * target - 1) * np.array([.8, .2]) + rng.normal(0, .4, 2))
    data = pd.DataFrame(rows)
    x = {arm: np.asarray(features) for arm in run.VIEWS}
    cfg = dict(selection=dict(ridge=[.1, 1], blend=[0, .5, 1], personal_ridge=1))
    calibration, evaluation = run.split_indices(data, people, 3)
    first, fitted = run.outer_evaluation("A", people, run.Pairs(data, x), calibration, evaluation, cfg)
    obscured = data.copy()
    obscured.loc[evaluation["A"], "first_left"] = ~obscured.loc[evaluation["A"], "first_left"]
    second, refitted = run.outer_evaluation("A", people, run.Pairs(obscured, x), calibration, evaluation, cfg)
    assert fitted == refitted and fitted["enrolled_labels"] == 6
    np.testing.assert_array_equal(first.probability_left, second.probability_left)
    assert first.loc[first.method.eq("fusion_other_person"), "donor_opportunities"].eq(4).all()
    assert not np.array_equal(first.log_loss, second.log_loss)
